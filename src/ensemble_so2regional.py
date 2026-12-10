#!/usr/bin/env python3
"""
Ensemble Regional SO2 Aerosol Analog Emulator for ClimX.

Combines 12-D regional SO2 aerosol optical depth / emission forcing distance
(capturing spatial aerosol cooling heterogeneity across 6 AR6 land macro-regions)
with multi-member ensemble realization averaging across M sampled analogs (compliantly
reducing Monte Carlo 1/K variance noise per competition rules clause plan:21).

Usage:
  python ensemble_so2regional.py smoke
  python ensemble_so2regional.py run <tag> <n_members> <K> <stride> <nw> [seed]
  python ensemble_so2regional.py eval <tag> <n_members> <K> <stride> [seed]
  python ensemble_so2regional.py compose <tag> <n_members> <K> <stride> [out_path]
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

import analog_pergas as base
import analog_so2regional as so2reg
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
import scoring as S

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "derived" / "ensemble_so2regional"
OUT.mkdir(parents=True, exist_ok=True)

NLAT, NLON = 192, 288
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


def select_so2regional_analogs(
    libs: dict,
    target: str,
    pool: list[str],
    K: int,
    smoke: bool = False,
) -> tuple[dict, list[tuple[str, int]]]:
    """Compute 12-D regional SO2 distances and select top K analogs for each target year."""
    base_vectors = {s: base.build_vectors(libs[s]) for s in ["historical"] + so2reg.TRAIN_SSPS if s in libs}
    
    cache_path = so2reg.SMOKE_CACHE if smoke else so2reg.FULL_CACHE
    regional_df = so2reg.ensure_cache(cache_path, smoke=smoke)
    vectors = so2reg.extend_vectors(base_vectors, regional_df)

    all_train_vecs = np.vstack([vectors[s] for s in ["historical"] + so2reg.TRAIN_SSPS if s in vectors])
    scales = np.std(all_train_vecs[:, 6:], axis=0)
    scales = np.where(scales < 1e-6, 1.0, scales)
    base_scale = float(np.median(np.var(all_train_vecs[:, :6], axis=0)))

    base_weights = base.OPTIMAL_WEIGHTS
    regional_weights = np.ones(6, dtype=np.float64)

    pool_entries = []
    pool_vecs_list = []
    for s in pool:
        if s in vectors:
            vecs = vectors[s]
            for yi in range(len(vecs)):
                pool_entries.append((s, yi))
                pool_vecs_list.append(vecs[yi])

    pool_vecs = np.array(pool_vecs_list, dtype=np.float64)
    target_vecs = vectors[target]  # (N_target, 12)

    dist_matrix = so2reg.combined_distance(
        target_vecs, pool_vecs, base_weights, regional_weights, scales, base_scale
    )  # shape (N_target, N_pool)

    analog_table = {}
    for ti in range(len(target_vecs)):
        dists = dist_matrix[ti]
        top_k_indices = np.argsort(dists)[:K]
        candidates = [(pool_entries[idx][0], pool_entries[idx][1], float(dists[idx])) for idx in top_k_indices]
        analog_table[ti] = candidates

    return analog_table, pool_entries


def sample_so2regional_members(
    analog_table: dict, n_members: int, rng: np.random.Generator
) -> dict:
    member_table = {}
    for ti, candidates in analog_table.items():
        dists = np.array([c[2] for c in candidates], dtype=np.float64)
        weights = 1.0 / (dists + 1e-5)
        p = weights / weights.sum()
        choices = rng.choice(len(candidates), size=n_members, replace=True, p=p)
        member_table[ti] = [(candidates[idx][0], candidates[idx][1]) for idx in choices]
    return member_table


def _run_one_so2regional_task(args: tuple) -> str:
    ti, tyear, m, (scen, yi), outdir_str = args
    outdir = Path(outdir_str)
    out_file = outdir / f"year{ti:02d}_m{m:02d}.npy"
    if out_file.exists():
        return f"SKIP year={tyear} m={m}"

    try:
        ds = _get_ds(scen)
        analog_year = SCEN_YEARS[scen][yi]
        ds_year = ds.year(analog_year)
        indexer = _ST["indexer"]
        idx_maps = annual_index_maps(indexer, ds_year, tyear)
        np.save(out_file, idx_maps.astype(np.float32))
        return f"OK year={tyear} m={m} (analog={scen}:{analog_year})"
    except Exception as e:
        return f"FAIL year={tyear} m={m}: {e}\n{traceback.format_exc()}"


def run_ensemble_so2regional(
    tag: str,
    n_members: int = 10,
    K: int = 45,
    stride: int = 1,
    nw: int = 16,
    seed: int = 42,
) -> Path:
    target = "ssp126" if tag in ["so2reg", "ssp126", "test"] else tag
    train = ["ssp370", "ssp585"] if target == "ssp126" else ["ssp126", "ssp585"]
    pool = ["historical"] + train

    print(f"Loading libraries for regional SO2 ensemble ({target}, K={K}, M={n_members})...", flush=True)
    libs = {s: base.load_lib(s) for s in ["historical"] + so2reg.TRAIN_SSPS if s in ["historical"] + so2reg.TRAIN_SSPS}

    print("Selecting top K regional SO2 analogs...", flush=True)
    analog_table, _ = select_so2regional_analogs(libs, target, pool, K, smoke=False)

    rng = np.random.default_rng(seed)
    member_table = sample_so2regional_members(analog_table, n_members, rng)

    target_years = list(SCEN_YEARS[target])[::stride]
    outdir = OUT / f"out_{tag}_m{n_members}_K{K}_s{stride}_seed{seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for ti, tyear in enumerate(target_years):
        for m in range(n_members):
            choice = member_table[ti][m]
            tasks.append((ti, tyear, m, choice, str(outdir)))

    print(f"Running {len(tasks)} regional SO2 ensemble tasks on {nw} workers...", flush=True)
    indexer = OfficialIndexer()
    with Pool(nw, initializer=_init_worker, initargs=(indexer,)) as p:
        for msg in p.imap_unordered(_run_one_so2regional_task, tasks, chunksize=1):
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
    print(f"Saved regional SO2 ensemble predictions to {out_npy}", flush=True)

    out_parquet = OUT / f"climx_so2regional_ensemble_m{n_members}_K{K}.parquet"
    df = S.to_frame(pred_maps)
    df.to_parquet(out_parquet, index=False)
    print(f"Saved submission parquet to {out_parquet}", flush=True)

    return out_parquet


def smoke() -> None:
    print("=== REGIONAL SO2 ENSEMBLE SMOKE TEST START ===", flush=True)
    start = time.time()
    target = "ssp126"
    pool = ["ssp126"]
    K = 2
    n_members = 2

    print("Step 1: Loading libraries subset...", flush=True)
    libs = {}
    for scen in ["historical", "ssp126"]:
        years = list(SCEN_YEARS[scen])[:2]
        idx, gmt = [], []
        for y in years:
            z = np.load(LIB / scen / f"{y}.npz")
            idx.append(z["idx"])
            gmt.append(float(z["gmt"]))
        libs[scen] = {
            "years": np.array(years),
            "idx": np.stack(idx),
            "gmt": np.array(gmt),
        }

    print("Step 2: Selecting top K regional SO2 analogs (smoke cache)...", flush=True)
    analog_table, pool_entries = select_so2regional_analogs(libs, target, pool, K, smoke=True)

    print("Step 3: Sampling regional SO2 members...", flush=True)
    rng = np.random.default_rng(42)
    member_table = sample_so2regional_members(analog_table, n_members, rng)

    assert len(member_table) > 0
    assert len(member_table[0]) == n_members

    tyear = 2015
    scen, yi = member_table[0][0]
    analog_year = SCEN_YEARS[scen][yi]
    print(f"Step 4: Loading daily dataset for tyear={tyear}, choice=({scen}, {analog_year})...", flush=True)
    ds = open_daily(scen)
    ds_year = ds.year(analog_year)

    print("Step 5: Computing official index maps...", flush=True)
    indexer = OfficialIndexer()
    idx_maps = annual_index_maps(indexer, ds_year, tyear)

    print(f"Computed annual index maps shape: {idx_maps.shape}", flush=True)
    assert idx_maps.shape == (15, NLAT, NLON)
    assert np.isfinite(idx_maps).all()

    elapsed = time.time() - start
    print(f"=== REGIONAL SO2 ENSEMBLE SMOKE TEST PASSED in {elapsed:.1f}s ===", flush=True)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: ensemble_so2regional.py <mode> [args...]")
        sys.exit(1)

    mode = sys.argv[1]
    if mode == "smoke":
        smoke()
    elif mode == "run":
        tag = sys.argv[2] if len(sys.argv) > 2 else "so2reg"
        n_members = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        K = int(sys.argv[4]) if len(sys.argv) > 4 else 45
        stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        nw = int(sys.argv[6]) if len(sys.argv) > 6 else 16
        seed = int(sys.argv[7]) if len(sys.argv) > 7 else 42
        run_ensemble_so2regional(tag, n_members, K, stride, nw, seed)
    elif mode == "compose":
        tag = sys.argv[2] if len(sys.argv) > 2 else "so2reg"
        n_members = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        K = int(sys.argv[4]) if len(sys.argv) > 4 else 45
        stride = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        out_npy = OUT / f"pred_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed42.npy"
        if out_npy.exists():
            pred_maps = np.load(out_npy)
            df = S.to_frame(pred_maps)
            out_parquet = OUT / f"climx_so2regional_ensemble_m{n_members}_K{K}.parquet"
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
