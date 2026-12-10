"""Per-cell, per-index level correction from 1961-1990 baseline period.

Computes additive offsets = actual historical indices - analog predictions for 1961-1990,
applies them to the R1 carrier's test predictions (ssp245 2015-2100).
"""
from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analog import TRAIN_SSPS, load_lib, smoothed_gmt, analog_predict, target_gmt
from common import DERIVED, INDEX_COLS, LIB, WORK
import scoring as S

# Temperature indices (9) - from T1 K45 analog
TEMP_IDX = [INDEX_COLS.index(c) for c in ("TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL")]
# Precipitation indices (6) - from splitpr K135
PR_IDX = [INDEX_COLS.index(c) for c in ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")]

BASELINE_START = 1961
BASELINE_END = 1990
BASELINE_YEARS = list(range(BASELINE_START, BASELINE_END + 1))  # 30 years

K_TEMP = 45   # K45 for temperature (T1)
K_PR = 135    # K135 for precipitation (splitpr)

# Default output directory under workdir (writable)
DEFAULT_OUTDIR = WORK / "scratch" / "level_correct"


def load_all_libs():
    """Load index libraries for historical and all training SSPs."""
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    return libs


def get_historical_smoothed_gmt(libs):
    """Get smoothed GMT for historical period (1850-2014)."""
    return smoothed_gmt(libs, "historical")


def build_pool_for_historical_target(libs, target_years):
    """Build analog pool excluding target years from historical.
    
    Pool = historical (excluding target_years) + all training SSPs
    Returns concatenated indices, GMT, and years for the pool.
    """
    hist_years = libs["historical"]["years"]
    hist_idx = libs["historical"]["idx"]
    hist_gmt = libs["historical"]["gmt"]
    
    # Mask for non-target historical years
    mask = ~np.isin(hist_years, target_years)
    pool_years = hist_years[mask]
    pool_idx = hist_idx[mask]
    pool_gmt = hist_gmt[mask]
    
    # Add training SSPs
    for s in TRAIN_SSPS:
        pool_years = np.concatenate([pool_years, libs[s]["years"]])
        pool_idx = np.concatenate([pool_idx, libs[s]["idx"]])
        pool_gmt = np.concatenate([pool_gmt, libs[s]["gmt"]])
    
    return pool_years, pool_idx, pool_gmt


def analog_predict_custom(pool_idx, pool_gmt, target_gmt_vals, k, temp_only=False, pr_only=False):
    """Predict indices for target GMT values using analog pool.
    
    Args:
        pool_idx: (N_pool, 15, 192, 288) index library
        pool_gmt: (N_pool,) smoothed GMT of pool years
        target_gmt_vals: (N_target,) target GMT values
        k: number of analogs
        temp_only: if True, only return temperature indices (others zero)
        pr_only: if True, only return precipitation indices (others zero)
    
    Returns:
        pred: (N_target, 15, 192, 288) predicted indices
    """
    n_target = len(target_gmt_vals)
    pred = np.zeros((n_target, 15, 192, 288), dtype=np.float32)
    
    for i, tg in enumerate(target_gmt_vals):
        # Find k nearest by |pool_gmt - tg|
        dist = np.abs(pool_gmt - tg)
        nearest_idx = np.argpartition(dist, k)[:k]
        nearest_idx = nearest_idx[np.argsort(dist[nearest_idx])]
        
        # Average the k nearest
        member_idx = pool_idx[nearest_idx]
        if temp_only:
            member_idx = member_idx.copy()
            member_idx[:, PR_IDX] = 0
        elif pr_only:
            member_idx = member_idx.copy()
            member_idx[:, TEMP_IDX] = 0
        pred[i] = member_idx.mean(axis=0, dtype=np.float32)
    
    return pred


def compute_baseline_offsets(libs, baseline_years):
    """Compute per-cell, per-index offsets for baseline period.
    
    Returns:
        offsets: (15, 192, 288) float32 array of (actual - predicted)
    """
    print(f"Computing baseline offsets for {len(baseline_years)} years ({baseline_years[0]}-{baseline_years[-1]})", flush=True)
    
    # Get smoothed GMT for historical
    hist_smoothed_gmt = get_historical_smoothed_gmt(libs)
    hist_years = libs["historical"]["years"]
    hist_idx = libs["historical"]["idx"]
    
    # Target GMT for baseline years
    baseline_mask = np.isin(hist_years, baseline_years)
    target_gmt_vals = hist_smoothed_gmt[baseline_mask]
    target_actual_idx = hist_idx[baseline_mask]  # (30, 15, 192, 288)
    
    # Build pool excluding baseline years
    pool_years, pool_idx, pool_gmt = build_pool_for_historical_target(libs, baseline_years)
    print(f"Pool size: {len(pool_years)} years", flush=True)
    
    # Predict temperature indices (K45)
    print(f"Predicting temperature indices with K={K_TEMP}...", flush=True)
    pred_temp = analog_predict_custom(pool_idx, pool_gmt, target_gmt_vals, K_TEMP, temp_only=True)
    
    # Predict precipitation indices (K135)
    print(f"Predicting precipitation indices with K={K_PR}...", flush=True)
    pred_pr = analog_predict_custom(pool_idx, pool_gmt, target_gmt_vals, K_PR, pr_only=True)
    
    # Combine predictions (R1 carrier: temp from K45, pr from K135)
    pred_combined = pred_temp.copy()
    pred_combined[:, PR_IDX] = pred_pr[:, PR_IDX]
    
    # Compute offsets: actual - predicted
    offsets = target_actual_idx - pred_combined  # (30, 15, 192, 288)
    mean_offsets = offsets.mean(axis=0).astype(np.float32)  # (15, 192, 288)
    
    # Verify
    print(f"Offset stats: mean={mean_offsets.mean():.6f}, std={mean_offsets.std():.6f}, "
          f"min={mean_offsets.min():.6f}, max={mean_offsets.max():.6f}", flush=True)
    
    # Check per-index
    for k, name in enumerate(INDEX_COLS):
        off = mean_offsets[k]
        print(f"  {name}: mean={off.mean():.6f}, std={off.std():.6f}", flush=True)
    
    return mean_offsets


def apply_offsets_to_test(libs, offsets, target_scen="ssp245"):
    """Apply baseline offsets to R1 carrier's test predictions.
    
    Returns:
        corrected_pred: (86, 15, 192, 288) corrected predictions for target_scen
    """
    print(f"Applying offsets to {target_scen} test predictions...", flush=True)
    
    # Load R1 carrier's test predictions
    taxis_pred_path = DERIVED / "taxis" / f"pred_{target_scen}_taxis_k{K_TEMP}.npy"
    splitpr_pred_path = DERIVED / "splitpr" / f"pred_{target_scen}_splitpr_k{K_PR}.npy"
    
    if not taxis_pred_path.exists():
        raise FileNotFoundError(f"Taxis prediction not found: {taxis_pred_path}")
    if not splitpr_pred_path.exists():
        raise FileNotFoundError(f"Splitpr prediction not found: {splitpr_pred_path}")
    
    taxis_pred = np.load(taxis_pred_path)  # (86, 15, 192, 288)
    splitpr_pred = np.load(splitpr_pred_path)  # (86, 15, 192, 288)
    
    # R1 carrier: temp from taxis (K45), pr from splitpr (K135)
    r1_pred = taxis_pred.copy()
    r1_pred[:, PR_IDX] = splitpr_pred[:, PR_IDX]
    
    # Apply offsets (broadcast over time dimension)
    corrected = r1_pred + offsets[None, ...]  # (86, 15, 192, 288)
    
    # Verify finite
    assert np.isfinite(corrected).all(), "Corrected predictions contain non-finite values"
    
    print(f"Correction applied. Stats: mean diff={np.mean(corrected - r1_pred):.6f}", flush=True)
    
    return corrected


def smoke_test(libs, offsets):
    """Run smoke test on 2 years (ssp126 middle years)."""
    print("Running smoke test on 2 years...", flush=True)
    
    # Use ssp126 as smoke test (it's a training scenario, so we have ground truth)
    scen = "ssp126"
    lib = libs[scen]
    years = lib["years"]
    gt_idx = lib["idx"]
    
    # Pick 2 middle years
    test_years = [years[len(years)//2], years[len(years)//2 + 1]]
    print(f"Smoke test years: {test_years}", flush=True)
    
    # Get target GMT for these years
    pool = [s for s in TRAIN_SSPS if s != scen]
    tg, _ = target_gmt(libs, scen, pool)
    tg_vals = tg.loc[test_years].values
    
    # Build pool for this target (historical + other SSPs)
    pool_years, pool_idx, pool_gmt = [], [], []
    for s in ["historical"] + pool:
        pool_years.append(libs[s]["years"])
        pool_idx.append(libs[s]["idx"])
        pool_gmt.append(libs[s]["gmt"])
    pool_years = np.concatenate(pool_years)
    pool_idx = np.concatenate(pool_idx)
    pool_gmt = np.concatenate(pool_gmt)
    
    # Predict
    pred_temp = analog_predict_custom(pool_idx, pool_gmt, tg_vals, K_TEMP, temp_only=True)
    pred_pr = analog_predict_custom(pool_idx, pool_gmt, tg_vals, K_PR, pr_only=True)
    pred = pred_temp.copy()
    pred[:, PR_IDX] = pred_pr[:, PR_IDX]
    
    # Apply offsets
    pred_corrected = pred + offsets[None, ...]
    
    # Ground truth
    year_to_idx = {y: i for i, y in enumerate(years)}
    gt = np.stack([gt_idx[year_to_idx[y]] for y in test_years])
    
    # Score
    from scoring import per_index_scores
    scores_before = per_index_scores(gt, pred)
    scores_after = per_index_scores(gt, pred_corrected)
    
    print("Smoke test results (per-index nNSE):", flush=True)
    for name in INDEX_COLS:
        b = scores_before.get(name, np.nan)
        a = scores_after.get(name, np.nan)
        print(f"  {name}: before={b:.5f}, after={a:.5f}, delta={a-b:.5f}", flush=True)
    
    mean_before = np.nanmean(list(scores_before.values()))
    mean_after = np.nanmean(list(scores_after.values()))
    print(f"Mean 15-index: before={mean_before:.5f}, after={mean_after:.5f}, delta={mean_after-mean_before:.5f}", flush=True)
    
    return mean_after > mean_before


def main():
    parser = argparse.ArgumentParser(description="Level correction for R1 carrier")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test only")
    parser.add_argument("--carrier", default="r1", help="Carrier to correct (only r1 supported)")
    parser.add_argument("--out", default=str(DEFAULT_OUTDIR / "smoke.parquet"), help="Output parquet path")
    parser.add_argument("--offsets-out", default=str(DEFAULT_OUTDIR / "offsets.npy"), help="Offsets output path")
    args = parser.parse_args()
    
    print("Loading libraries...", flush=True)
    libs = load_all_libs()
    
    # Compute or load offsets
    offsets_path = Path(args.offsets_out)
    if offsets_path.exists():
        print(f"Loading offsets from {offsets_path}", flush=True)
        offsets = np.load(offsets_path)
    else:
        print("Computing baseline offsets...", flush=True)
        offsets = compute_baseline_offsets(libs, BASELINE_YEARS)
        offsets_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(offsets_path, offsets)
        print(f"Saved offsets to {offsets_path}", flush=True)
    
    if args.smoke:
        print("Running smoke test...", flush=True)
        ok = smoke_test(libs, offsets)
        print(f"Smoke test {'PASSED' if ok else 'FAILED'}", flush=True)
        sys.exit(0 if ok else 1)
    
    # Full correction for ssp245 (test scenario)
    corrected = apply_offsets_to_test(libs, offsets, "ssp245")
    
    # Write submission
    from write_submission import to_frame
    df = to_frame(corrected)
    
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    
    # Validate
    from validate_sub import check
    errors = check(str(out_path))
    if errors:
        for e in errors:
            print(f"FAIL: {e}", flush=True)
        sys.exit(1)
    else:
        print(f"PASS: {out_path}", flush=True)
    
    # Also save corrected array for cand.sh
    arr_out = out_path.with_suffix(".npy")
    np.save(arr_out, corrected)
    print(f"Saved corrected array to {arr_out}", flush=True)


if __name__ == "__main__":
    main()
