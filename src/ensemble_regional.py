#!/usr/bin/env python3
"""
Ensemble Regional Temperature Analog Emulator for ClimX.

Combines per-AR6-region analog selection (capturing spatial heterogeneity in temperature
forced response) with multi-member ensemble averaging across M realizations (compliantly
reducing Monte Carlo 1/K variance noise per competition rules clause plan:21).

Usage:
  python ensemble_regional.py smoke
  python ensemble_regional.py run <tag> <n_members> <K> <stride> <nw> [seed]
  python ensemble_regional.py eval <tag> <n_members> <K> <stride> [seed]
  python ensemble_regional.py compose <tag> <n_members> <K> <stride> [out_path]
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import (
    DATA,
    DERIVED,
    INDEX_COLS,
    LIB,
    OfficialIndexer,
    SCEN_YEARS,
    annual_index_maps,
    open_daily,
)
import rnNSE
import scoring as S

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "derived" / "ensemble_regional"
OUT.mkdir(parents=True, exist_ok=True)

NLAT, NLON = 192, 288
MASK, LATS = rnNSE._decode_mask()
REGIONS = np.unique(MASK[MASK >= 0])
N_REGIONS = len(REGIONS)

TVARS = ["tas", "tasmax", "tasmin"]
PVARS = ["pr"]

_ST: dict = {}


def _init_worker(indexer: OfficialIndexer | None = None) -> None:
    _ST["indexer"] = indexer or OfficialIndexer()
    _ST["ds_cache"] = {}


def _get_ds(scen: str):
    if "ds_cache" not in _ST:
        _ST["ds_cache"] = {}
    if scen not in _ST["ds_cache"]:
        _ST["ds_cache"][scen] = open_daily(scen)
    return _ST["ds_cache"][scen]


def load_lib_subset(scen: str, max_years: int = 5) -> dict:
    years = list(SCEN_YEARS[scen])
    if max_years and len(years) > max_years:
        years = years[-max_years:]
    idx, gmt, mean = [], [], []
    for y in years:
        z = np.load(LIB / scen / f"{y}.npz")
        idx.append(z["idx"])
        gmt.append(float(z["gmt"]))
        mean.append(z["mean"])
    return {
        "years": np.array(years),
        "idx": np.stack(idx),
        "gmt": np.array(gmt),
        "mean": np.stack(mean),
    }


def compute_regional_gmt(libs: dict, pool: list[str]) -> dict:
    regional_lib = {}
    for scen in pool:
        regional_lib[scen] = {}
        means = libs[scen]["mean"]  # (Y, 4, 192, 288)
        tas_means = means[:, 0]  # (Y, 192, 288)
        for rc in REGIONS:
            in_region = MASK == rc
            if not in_region.any():
                continue
            regional_means = tas_means[:, in_region].mean(axis=1)
            regional_lib[scen][rc] = regional_means.astype(np.float32)
    return regional_lib


def compute_target_regional_gmt(libs: dict, target: str) -> dict:
    target_regional_gmt = {}
    target_means = libs[target]["mean"][:, 0]
    for rc in REGIONS:
        in_region = MASK == rc
        if not in_region.any():
            continue
        regional_means = target_means[:, in_region].mean(axis=1)
        target_regional_gmt[rc] = regional_means.astype(np.float32)
    return target_regional_gmt


def select_top_k_regional_analogs(
    regional_lib: dict, target_regional_gmt: dict, pool: list[str], K: int
) -> dict:
    analog_table = {}
    n_target_years = len(next(iter(target_regional_gmt.values())))

    for ti in range(n_target_years):
        analog_table[ti] = {}
        for rc in REGIONS:
            if rc not in target_regional_gmt:
                continue
            tgt_gmt = target_regional_gmt[rc][ti]
            candidates = []
            for scen in pool:
                if scen not in regional_lib or rc not in regional_lib[scen]:
                    continue
                train_gmts = regional_lib[scen][rc]
                for yi, tg in enumerate(train_gmts):
                    candidates.append((scen, yi, abs(float(tg) - float(tgt_gmt))))
            candidates.sort(key=lambda x: x[2])
            analog_table[ti][rc] = candidates[:K]
    return analog_table


def sample_regional_members(
    analog_table: dict, n_members: int, rng: np.random.Generator
) -> dict:
    member_table = {}
    for ti, regions_data in analog_table.items():
        member_table[ti] = []
        for m in range(n_members):
            reg_choice = {}
            for rc, candidates in regions_data.items():
                dists = np.array([c[2] for c in candidates], dtype=np.float64)
                weights = 1.0 / (dists + 1e-5)
                p = weights / weights.sum()
                idx = rng.choice(len(candidates), p=p)
                reg_choice[rc] = (candidates[idx][0], candidates[idx][1])
            member_table[ti].append(reg_choice)
    return member_table


def stitch_member_daily_fields(
    tyear: int, member_reg_analogs: dict[int, tuple[str, int]], pool: list[str]
) -> xr.Dataset:
    first_rc = next(iter(member_reg_analogs))
    pr_scen, pr_yi = member_reg_analogs[first_rc]

    ds_pool = {s: _get_ds(s) for s in pool}

    needed_scen_years = {}
    for rc, (scen, yi) in member_reg_analogs.items():
        year = SCEN_YEARS[scen][yi]
        key = (scen, year)
        if key not in needed_scen_years:
            needed_scen_years[key] = ds_pool[scen].year(year)

    pr_year = SCEN_YEARS[pr_scen][pr_yi]
    if (pr_scen, pr_year) not in needed_scen_years:
        needed_scen_years[(pr_scen, pr_year)] = ds_pool[pr_scen].year(pr_year)

    ref_ds = next(iter(needed_scen_years.values()))
    ntime = len(ref_ds["time"])

    stitched_ds_dict = {}

    for var in TVARS:
        var_data_arr = np.zeros((ntime, NLAT, NLON), dtype=np.float32)
        for rc, (scen, yi) in member_reg_analogs.items():
            in_region = MASK == rc
            if not in_region.any():
                continue
            year = SCEN_YEARS[scen][yi]
            ds_year = needed_scen_years[(scen, year)]
            src_vals = ds_year[var].values
            var_data_arr[:, in_region] = src_vals[:, in_region]

        stitched_ds_dict[var] = xr.DataArray(
            var_data_arr, coords=ref_ds.coords, dims=ref_ds[var].dims, attrs=ref_ds[var].attrs
        )

    ds_pr_year = needed_scen_years[(pr_scen, pr_year)]
    stitched_ds_dict["pr"] = ds_pr_year["pr"]

    return xr.Dataset(stitched_ds_dict)


def _run_one_regional_task(args: tuple) -> str:
    ti, tyear, m, member_reg_analogs, pool, outdir_str = args
    outdir = Path(outdir_str)
    out_file = outdir / f"year{ti:02d}_m{m:02d}.npy"
    if out_file.exists():
        return f"SKIP year={tyear} m={m}"

    try:
        ds_stitched = stitch_member_daily_fields(tyear, member_reg_analogs, pool)
        indexer = _ST["indexer"]
        idx_maps = annual_index_maps(indexer, ds_stitched, tyear)
        np.save(out_file, idx_maps.astype(np.float32))
        return f"OK year={tyear} m={m}"
    except Exception as e:
        return f"FAIL year={tyear} m={m}: {e}\n{traceback.format_exc()}"


def run_ensemble_regional(
    tag: str,
    n_members: int = 10,
    K: int = 45,
    stride: int = 1,
    nw: int = 16,
    seed: int = 42,
) -> Path:
    target = "ssp126" if tag in ["regional", "ssp126", "test"] else tag
    train = ["ssp370", "ssp585"] if target == "ssp126" else ["ssp126", "ssp585"]
    pool = ["historical"] + train

    print(f"Loading libraries for regional ensemble ({target}, K={K}, M={n_members})...", flush=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}

    print("Computing regional GMT and selecting top K analogs...", flush=True)
    regional_lib = compute_regional_gmt(libs, pool)
    target_regional_gmt = compute_target_regional_gmt(libs, target)
    analog_table = select_top_k_regional_analogs(regional_lib, target_regional_gmt, pool, K)

    rng = np.random.default_rng(seed)
    member_table = sample_regional_members(analog_table, n_members, rng)

    target_years = list(SCEN_YEARS[target])[::stride]
    outdir = OUT / f"out_{tag}_m{n_members}_K{K}_s{stride}_seed{seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for ti, tyear in enumerate(target_years):
        for m in range(n_members):
            tasks.append((ti, tyear, m, member_table[ti][m], pool, str(outdir)))

    print(f"Running {len(tasks)} regional ensemble tasks on {nw} workers...", flush=True)
    indexer = OfficialIndexer()
    with Pool(nw, initializer=_init_worker, initargs=(indexer,)) as p:
        for msg in p.imap_unordered(_run_one_regional_task, tasks, chunksize=1):
            print(msg, flush=True)

    n_years = len(target_years)
    pred_maps = np.zeros((n_years, 15, NLAT, NLON), dtype=np.float32)

    for ti, tyear in enumerate(target_years):
        m_stack = []
        for m in range(n_members):
            fpath = outdir / f"year{ti:02d}_m{m:02d}.npy"
            m_stack.append(np.load(fpath))
        pred_maps[ti] = np.mean(m_stack, axis=0)

    out_npy = OUT / f"pred_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed{seed}.npy"
    np.save(out_npy, pred_maps)
    print(f"Saved regional ensemble predictions to {out_npy}", flush=True)

    out_parquet = OUT / f"climx_regional_ensemble_m{n_members}_K{K}.parquet"
    df = S.to_frame(pred_maps)
    df.to_parquet(out_parquet, index=False)
    print(f"Saved submission parquet to {out_parquet}", flush=True)

    return out_parquet


def smoke() -> None:
    print("=== REGIONAL ENSEMBLE SMOKE TEST START ===", flush=True)
    start = time.time()
    target = "ssp126"
    pool = ["ssp126"]
    K = 2
    n_members = 2

    print("Step 1: Loading libraries subset...", flush=True)
    libs = {target: load_lib_subset(target, max_years=2)}

    print("Step 2: Computing regional GMT...", flush=True)
    regional_lib = compute_regional_gmt(libs, pool)
    target_regional_gmt = compute_target_regional_gmt(libs, target)

    print("Step 3: Selecting top K analogs...", flush=True)
    analog_table = select_top_k_regional_analogs(regional_lib, target_regional_gmt, pool, K)

    print("Step 4: Sampling regional members...", flush=True)
    rng = np.random.default_rng(42)
    member_table = sample_regional_members(analog_table, n_members, rng)

    assert len(member_table) > 0
    assert len(member_table[0]) == n_members

    tyear = 2015
    print(f"Step 5: Stitching member daily fields for tyear={tyear}...", flush=True)
    ds_stitched = stitch_member_daily_fields(tyear, member_table[0][0], pool)

    print("Step 6: Computing official index maps...", flush=True)
    indexer = OfficialIndexer()
    idx_maps = annual_index_maps(indexer, ds_stitched, tyear)

    print(f"Computed annual index maps shape: {idx_maps.shape}", flush=True)
    assert idx_maps.shape == (15, NLAT, NLON)
    assert np.isfinite(idx_maps).all()

    elapsed = time.time() - start
    print(f"=== REGIONAL ENSEMBLE SMOKE TEST PASSED in {elapsed:.1f}s ===", flush=True)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: ensemble_regional.py <mode> [args...]")
        sys.exit(1)

    mode = sys.argv[1]
    if mode == "smoke":
        smoke()
    elif mode == "run":
        tag = sys.argv[2] if len(sys.argv) > 2 else "regional"
        n_members = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        K = int(sys.argv[4]) if len(sys.argv) > 4 else 45
        stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        nw = int(sys.argv[6]) if len(sys.argv) > 6 else 16
        seed = int(sys.argv[7]) if len(sys.argv) > 7 else 42
        run_ensemble_regional(tag, n_members, K, stride, nw, seed)
    elif mode == "compose":
        tag = sys.argv[2] if len(sys.argv) > 2 else "regional"
        n_members = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        K = int(sys.argv[4]) if len(sys.argv) > 4 else 45
        stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        out_npy = OUT / f"pred_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed42.npy"
        if out_npy.exists():
            pred_maps = np.load(out_npy)
            df = S.to_frame(pred_maps)
            out_parquet = OUT / f"climx_regional_ensemble_m{n_members}_K{K}.parquet"
            df.to_parquet(out_parquet, index=False)
            print(f"Composed submission parquet at {out_parquet}", flush=True)
        else:
            print(f"Prediction file {out_npy} not found", file=sys.stderr)
            sys.exit(1)
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)


if __name__ == "__main__":
    main()
