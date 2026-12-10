"""Full smoke test for pr_quantile_mapping: test the core functions on a small subset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import WORK, open_daily, OfficialIndexer, annual_index_maps
from taxis import fit_axis, FULL_DAYS, LAST_YEAR
from index_lib import PREPEND_DAYS

OUT = WORK / "out" / "pr_quantile_mapping"
GMT_WINDOW = 0.1


def compute_target_distribution(target_gmt_val: float, libs: dict, pool_scens: list[str]) -> dict:
    """Compute target pr distribution for each grid cell from pool years within ±GMT_WINDOW."""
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

    # Load pr data for selected pool years (only first 20 lat/lon for speed)
    all_pr = []
    for scen, year in pool_years:
        ds_src = open_daily(scen)
        ds = ds_src.year(year, PREPEND_DAYS)
        pr_year = ds["pr"].values[:, :20, :20]  # Small subset
        all_pr.append(pr_year)

    pr_stack = np.stack(all_pr, axis=0).astype(np.float32)
    M, ntime, nlat, nlon = pr_stack.shape

    quantile_levels = np.linspace(0.05, 0.95, 20)

    result = {
        'wet_freq': np.zeros((nlat, nlon), dtype=np.float32),
        'wet_quantiles': np.zeros((nlat, nlon, 20), dtype=np.float32),
        'dry_spell_q50': np.zeros((nlat, nlon), dtype=np.float32),
    }

    for ilat in range(nlat):
        for ilon in range(nlon):
            vals = pr_stack[:, :, ilat, ilon].flatten()
            vals = vals[np.isfinite(vals)]

            if len(vals) < 100:
                continue

            wet = vals[vals > 1e-6]
            wet_freq = len(wet) / len(vals) if len(vals) > 0 else 0.0
            result['wet_freq'][ilat, ilon] = wet_freq

            if len(wet) > 10:
                result['wet_quantiles'][ilat, ilon] = np.percentile(wet, quantile_levels * 100)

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
    """Apply quantile mapping to a full pr field (time, lat, lon)."""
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


def main():
    print("=== FULL SMOKE TEST: pr_quantile_mapping ===")
    holdout = "ssp126"
    train = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical", holdout] + train}
    pool = ["historical"] + train
    tg, _ = target_gmt(libs, holdout, train)

    # Test target distribution computation
    target_year = 2050
    target_gmt_val = tg.loc[target_year]
    print(f"Target year {target_year} GMT: {target_gmt_val:.3f}", flush=True)

    target_dist = compute_target_distribution(target_gmt_val, libs, pool)
    print(f"  wet_freq range: {target_dist['wet_freq'].min():.3f}-{target_dist['wet_freq'].max():.3f}", flush=True)
    print(f"  wet_quantiles range: {target_dist['wet_quantiles'].min():.3f}-{target_dist['wet_quantiles'].max():.3f}", flush=True)
    print(f"  dry_spell_q50 range: {target_dist['dry_spell_q50'].min():.3f}-{target_dist['dry_spell_q50'].max():.3f}", flush=True)

    # Test QM on one field
    ds_src = open_daily("historical")
    year = 2000
    ds = ds_src.year(year, PREPEND_DAYS)
    pr = ds["pr"].values[:, :20, :20]  # Small subset
    print(f"  Input pr range: {pr.min():.6f}-{pr.max():.6f}", flush=True)

    mapped = apply_quantile_mapping_to_field(pr, target_dist)
    print(f"  Mapped pr range: {mapped.min():.6f}-{mapped.max():.6f}", flush=True)
    assert np.isfinite(mapped).all()

    # Test index computation on mapped field
    ds_mapped = ds.copy()
    ds_mapped["pr"].values[:, :20, :20] = mapped
    indexer = OfficialIndexer()
    idx = annual_index_maps(indexer, ds_mapped, year)
    print(f"  Indices shape: {idx.shape}, finite: {np.isfinite(idx).all()}", flush=True)
    print(f"  Pr indices: Rx5day={idx[INDEX_COLS.index('Rx5day'), 0, 0]:.3f}, CDD={idx[INDEX_COLS.index('CDD'), 0, 0]:.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    res = {"smoke": "PASS", "target_year": target_year, "target_gmt": float(target_gmt_val)}
    out = OUT / "eval_pr_qm_full_smoke.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print("FULL SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
