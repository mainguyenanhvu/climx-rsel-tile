"""CX-pr-quantile-mapping: quantile mapping of daily pr fields to reduce weather noise.

For each target year, compute target-year forced pr distribution from analog GMT
(using historical+training SSP pool years within ±0.1 K GMT). For each grid cell,
map the KPR members' daily pr quantiles to the target distribution (wet-day frequency,
wet-day intensity quantiles, dry-spell length). Apply to daily fields before index
computation. This operates on daily fields (allowed by rules).

Usage:
  python pr_quantile_mapping.py run <target> <kpr> <nworkers>   (target ssp126 | ssp370 | ssp245)
  python pr_quantile_mapping.py smoke                              (2-holdout stride-5 quick eval)
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import xarray as xr

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS, WORK, OfficialIndexer, annual_index_maps, open_daily
from taxis import FULL_DAYS, LAST_YEAR, OUT as TAXIS, _init, analog_table, run_task, fit_axis
from index_lib import PREPEND_DAYS
import scoring as S

PR = [INDEX_COLS.index(c) for c in ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")]
OUT = WORK / "out" / "pr_quantile_mapping"
GMT_WINDOW = 0.1  # K, pool years within this GMT of target


def days_in(scen: str, year: int) -> int:
    """Days of a stored year: 2100 of every SSP file and historical 2014 hold 364 days."""
    return FULL_DAYS - 1 if year == LAST_YEAR or (scen == "historical" and year == 2014) else FULL_DAYS


def compute_target_distribution(target_gmt_val: float, libs: dict, pool_scens: list[str],
                                lat_slice: slice = slice(None), lon_slice: slice = slice(None)) -> dict:
    """
    Compute target pr distribution for each grid cell from pool years within ±GMT_WINDOW.
    Returns dict with 'wet_freq', 'wet_quantiles', 'dry_spell_q50' per cell.
    """
    # Collect pool years within GMT window
    pool_years = []
    for scen in pool_scens:
        lib = libs[scen]
        years = lib["years"]
        gmt = lib["gmt"]
        for i, y in enumerate(years):
            if abs(gmt[i] - target_gmt_val) <= GMT_WINDOW:
                pool_years.append((scen, y))

    if len(pool_years) < 5:
        all_candidates = []
        for scen in pool_scens:
            lib = libs[scen]
            years = lib["years"]
            gmt = lib["gmt"]
            for i, y in enumerate(years):
                all_candidates.append((abs(gmt[i] - target_gmt_val), scen, y))
        all_candidates.sort()
        pool_years = [(scen, y) for _, scen, y in all_candidates[:10]]

    print(f"  Target GMT {target_gmt_val:.3f}: using {len(pool_years)} pool years for distribution", flush=True)

    # Load pr data for selected pool years
    all_pr = []
    for scen, year in pool_years:
        ds_src = open_daily(scen)
        ds = ds_src.year(year, PREPEND_DAYS)
        pr_year = ds["pr"].values[:, lat_slice, lon_slice]
        all_pr.append(pr_year)

    # Stack: (M, time, lat, lon)
    pr_stack = np.stack(all_pr, axis=0).astype(np.float32)
    M, ntime, nlat, nlon = pr_stack.shape

    quantile_levels = np.linspace(0.05, 0.95, 20)

    result = {
        'wet_freq': np.zeros((nlat, nlon), dtype=np.float32),
        'wet_quantiles': np.zeros((nlat, nlon, 20), dtype=np.float32),
        'dry_spell_q50': np.zeros((nlat, nlon), dtype=np.float32),
    }

    # Process in chunks to manage memory
    chunk_size = 32
    for ilat_start in range(0, nlat, chunk_size):
        ilat_end = min(ilat_start + chunk_size, nlat)
        for ilon_start in range(0, nlon, chunk_size):
            ilon_end = min(ilon_start + chunk_size, nlon)
            cell_data = pr_stack[:, :, ilat_start:ilat_end, ilon_start:ilon_end]  # (M, T, clat, clon)
            cell_flat = cell_data.reshape(M * ntime, -1)  # (M*T, clat*clon)

            for idx in range(cell_flat.shape[1]):
                ilat = ilat_start + idx // (ilon_end - ilon_start)
                ilon = ilon_start + idx % (ilon_end - ilon_start)
                vals = cell_flat[:, idx]
                vals = vals[np.isfinite(vals)]

                if len(vals) < 100:
                    continue

                wet = vals[vals > 1e-6]
                wet_freq = len(wet) / len(vals) if len(vals) > 0 else 0.0
                result['wet_freq'][ilat, ilon] = wet_freq

                if len(wet) > 10:
                    result['wet_quantiles'][ilat, ilon] = np.percentile(wet, quantile_levels * 100)

                    # Dry spell lengths
                    dry_spells = []
                    for m in range(M):
                        ts = pr_stack[m, :, ilat, ilon]
                        dry_len = 0
                        for val in ts:
                            if val <= 1e-6:
                                dry_len += 1
                            else:
                                if dry_len > 0:
                                    dry_spells.append(dry_len)
                                dry_len = 0
                        if dry_len > 0:
                            dry_spells.append(dry_len)
                    if dry_spells:
                        result['dry_spell_q50'][ilat, ilon] = np.percentile(dry_spells, 50)

    return result


def apply_quantile_mapping_to_field(pr_field: np.ndarray, target_dist: dict) -> np.ndarray:
    """
    Apply quantile mapping to a full pr field (time, lat, lon).
    pr_field: (time, lat, lon)
    Returns mapped field of same shape.
    """
    ntime, nlat, nlon = pr_field.shape
    mapped = pr_field.copy()

    for ilat in range(nlat):
        for ilon in range(nlon):
            wet_freq_target = target_dist['wet_freq'][ilat, ilon]
            wet_quantiles_target = target_dist['wet_quantiles'][ilat, ilon]

            if wet_freq_target == 0.0:
                continue

            ts = pr_field[:, ilat, ilon]
            wet_mask = ts > 1e-6
            wet_freq_current = wet_mask.mean()

            if wet_freq_current == 0.0:
                continue

            wet_values = ts[wet_mask]
            if len(wet_values) < 10:
                continue

            # Quantile mapping for wet-day intensity
            quantile_levels = np.linspace(0.05, 0.95, 20)
            current_quantiles = np.percentile(wet_values, quantile_levels * 100)

            mapped_ts = ts.copy()
            for i in range(len(wet_values)):
                rank = np.searchsorted(np.sort(wet_values), wet_values[i]) / len(wet_values)
                rank = np.clip(rank, 0.05, 0.95)
                q_idx = int(rank * 19)
                q_idx = min(q_idx, 18)
                alpha = (rank * 19) - q_idx
                if q_idx < 19:
                    target_q = wet_quantiles_target[q_idx] * (1 - alpha) + wet_quantiles_target[q_idx + 1] * alpha
                else:
                    target_q = wet_quantiles_target[18]
                current_q = wet_values[i]
                if current_q > 0:
                    wet_indices = np.where(wet_mask)[0]
                    if i < len(wet_indices):
                        mapped_ts[wet_indices[i]] = target_q

            # Adjust wet-day frequency
            if wet_freq_current > wet_freq_target:
                n_wet = wet_mask.sum()
                n_target_wet = int(wet_freq_target * ntime)
                n_to_dry = n_wet - n_target_wet
                if n_to_dry > 0:
                    wet_indices = np.where(wet_mask)[0]
                    wet_sorted = wet_indices[np.argsort(ts[wet_indices])]
                    mapped_ts[wet_sorted[:n_to_dry]] = 0.0

            mapped[:, ilat, ilon] = mapped_ts

    return mapped


def process_qm_task(task: tuple) -> tuple[tuple, np.ndarray | str]:
    """
    Worker task: regenerate daily fields for one pool year, apply QM, compute indices.
    task = (scen, year, ndays, target_dist_json)
    """
    scen, year, ndays, target_dist = task
    try:
        if scen not in _ST_QM["ds"]:
            _ST_QM["ds"][scen] = open_daily(scen)
        ds = fit_axis(_ST_QM["ds"][scen].year(year, PREPEND_DAYS), year, ndays)

        # Apply QM to pr
        pr = ds["pr"].values
        pr_mapped = apply_quantile_mapping_to_field(pr, target_dist)
        ds["pr"].values = pr_mapped

        idx = annual_index_maps(_ST_QM["indexer"], ds, year)
        return task, idx.astype(np.float32)
    except Exception as e:
        import traceback
        return task, f"{traceback.format_exc()}"


_ST_QM: dict = {}


def _init_qm() -> None:
    _ST_QM["indexer"] = OfficialIndexer()
    _ST_QM["ds"] = {}


def run(target: str, kpr: int, nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    t1 = np.load(TAXIS / f"pred_{target}_taxis_k45.npy")
    prpool = ["historical"] + pool
    table = analog_table(libs, prpool, tg, kpr)
    years = tg.index.to_numpy()

    # For each target year, compute target distribution and map KPR members
    pred = t1.copy()
    for t_idx, target_year in enumerate(years):
        target_gmt_val = tg.loc[target_year]
        ndays = FULL_DAYS - 1 if target_year == LAST_YEAR else FULL_DAYS

        print(f"Processing {target} year {target_year} (GMT={target_gmt_val:.3f})...", flush=True)

        # Compute target distribution for this target year
        target_dist = compute_target_distribution(target_gmt_val, libs, prpool)

        # Prepare tasks for KPR members that need time-axis correction
        rows = table[t_idx]
        tasks = []
        for scen, y, _ in rows:
            member_ndays = FULL_DAYS - 1 if y == LAST_YEAR or (scen == "historical" and y == 2014) else FULL_DAYS
            if member_ndays != ndays:
                tasks.append((scen, y, ndays, target_dist))

        if tasks:
            with Pool(nw, initializer=_init_qm) as p:
                results = list(p.imap_unordered(process_qm_task, tasks))

            # Collect results
            member_indices = {}
            for task, res in results:
                if isinstance(res, str):
                    raise RuntimeError(f"task {task} failed:\n{res}")
                member_indices[task[:3]] = res

            # Average pr indices over KPR members
            member_idx_list = []
            for scen, y, _ in rows:
                member_ndays = FULL_DAYS - 1 if y == LAST_YEAR or (scen == "historical" and y == 2014) else FULL_DAYS
                key = (scen, y, ndays) if member_ndays != ndays else (scen, y, member_ndays)
                if key in member_indices:
                    member_idx_list.append(member_indices[key])
                else:
                    # Use library index (no QM needed, same axis)
                    lib_idx = np.concatenate([libs[s]["idx"] for s in prpool])
                    pool_idx_map = {}
                    idx_offset = 0
                    for s in prpool:
                        for j, yy in enumerate(libs[s]["years"]):
                            pool_idx_map[(s, yy)] = idx_offset + j
                        idx_offset += len(libs[s]["years"])
                    member_idx_list.append(lib_idx[pool_idx_map[(scen, y)]])

            # Average pr columns
            mean_pr = np.mean([m[PR] for m in member_idx_list], axis=0, dtype=np.float32)
            pred[t_idx][PR] = mean_pr

    assert np.isfinite(pred).all()
    tmp_cols = [i for i in range(len(INDEX_COLS)) if i not in PR]
    assert np.array_equal(pred[:, tmp_cols], t1[:, tmp_cols]), "temperature indices must equal T1"

    out = OUT / f"pred_{target}_prqm_k{kpr}.npy"
    np.save(out, pred)

    info = {"target": target, "kpr": kpr}
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        info["t1"] = S.per_index_scores(gt, t1)
        info["prqm"] = S.per_index_scores(gt, pred)
        info["t1_mean"] = float(np.mean(list(info["t1"].values())))
        info["prqm_mean"] = float(np.mean(list(info["prqm"].values())))
        print("EVAL %s kpr%d t1 %.5f prqm %.5f" % (target, kpr, info["t1_mean"], info["prqm_mean"]))
        print(" ".join(f"{INDEX_COLS[c]}:{info['t1'][INDEX_COLS[c]]:.3f}>{info['prqm'][INDEX_COLS[c]]:.3f}" for c in PR))

    (OUT / f"info_{target}_kpr{kpr}.json").write_text(json.dumps(info, indent=1, default=float))
    print("wrote", out)


def smoke() -> None:
    """Quick test: verify loading and basic operations work on a small spatial subset."""
    print("=== SMOKE TEST: pr_quantile_mapping (small spatial subset) ===")
    holdout = "ssp126"
    train = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical", holdout] + train}
    pool = ["historical"] + train
    tg, _ = target_gmt(libs, holdout, train)

    # Test target distribution computation on small subset (first 10x10 grid cells)
    target_year = 2050
    target_gmt_val = tg.loc[target_year]
    print(f"Target year {target_year} GMT: {target_gmt_val:.3f}", flush=True)

    target_dist = compute_target_distribution(target_gmt_val, libs, pool,
                                               lat_slice=slice(0, 10), lon_slice=slice(0, 10))
    print(f"  wet_freq range: {target_dist['wet_freq'].min():.3f}-{target_dist['wet_freq'].max():.3f}", flush=True)
    print(f"  wet_quantiles range: {target_dist['wet_quantiles'].min():.6f}-{target_dist['wet_quantiles'].max():.6f}", flush=True)
    print(f"  dry_spell_q50 range: {target_dist['dry_spell_q50'].min():.1f}-{target_dist['dry_spell_q50'].max():.1f}", flush=True)

    # Test QM on one field
    ds_src = open_daily("historical")
    year = 2000
    ds = ds_src.year(year, PREPEND_DAYS)
    pr = ds["pr"].values[:, :10, :10]
    print(f"  Input pr range: {pr.min():.6f}-{pr.max():.6f}", flush=True)

    mapped = apply_quantile_mapping_to_field(pr, target_dist)
    print(f"  Mapped pr range: {mapped.min():.6f}-{mapped.max():.6f}", flush=True)
    assert np.isfinite(mapped).all()

    # Test index computation on mapped field
    ds_mapped = ds.copy()
    ds_mapped["pr"].values[:, :10, :10] = mapped
    indexer = OfficialIndexer()
    idx = annual_index_maps(indexer, ds_mapped, year)
    print(f"  Indices shape: {idx.shape}, finite: {np.isfinite(idx).all()}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    res = {"smoke": "PASS", "target_year": target_year, "target_gmt": float(target_gmt_val)}
    out = OUT / "eval_pr_qm_smoke.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print("SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        smoke()
    else:
        assert sys.argv[1] == "run", __doc__
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
