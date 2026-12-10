#!/usr/bin/env python3
"""
Daily-level correction for DFLS-GSPAN predictions.

Fits per-cell, per-index additive correction on training scenarios (ssp126, ssp370)
and applies to ssp245.

Usage:
  python daily_level_correction.py smoke    # Quick test with DFLS20R1 proxy
  python daily_level_correction.py full     # Full run with DFLS-GSPAN (requires pre-computed .npy)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Use the climx conda env python
PY = sys.executable

WORK = Path(__file__).resolve().parents[1]
SRC = WORK / "src"
DFLS_DIR = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls")
OUT_DIR = WORK / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INDEX_COLS = [
    "TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
    "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"
]

# Years for smoke test
SMOKE_YEARS = [2050, 2100]
TRAIN_SSPS = ["ssp126", "ssp370"]
TARGET_SSP = "ssp245"

# DFLS stems
GSPAN_STEM = "s20_pool45_gspan"
S20_STEM = "s20"  # DFLS20R1


def load_dfls_prediction(target: str, stem: str, years: list[int] | None = None) -> np.ndarray:
    """Load DFLS prediction from .npy file, optionally subset years."""
    npy_path = DFLS_DIR / f"pred_{target}_{stem}.npy"
    if not npy_path.exists():
        raise FileNotFoundError(f"Prediction file not found: {npy_path}")
    pred = np.load(npy_path)
    if years is not None:
        # Years are 2015-2100 (86 years), index = year - 2015
        idx = [y - 2015 for y in years]
        pred = pred[idx]
    return pred


def load_target_indices(target: str, years: list[int]) -> np.ndarray:
    """Load target indices from index library for given years."""
    lib_dir = WORK / "data" / "derived" / "indexlib" / target
    pred = np.zeros((len(years), 15, 192, 288), dtype=np.float32)
    for i, year in enumerate(years):
        npz_path = lib_dir / f"{year}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Index library file not found: {npz_path}")
        data = np.load(npz_path)
        pred[i] = data['idx']
    return pred


def compute_correction(dfls_pred: np.ndarray, target_pred: np.ndarray) -> np.ndarray:
    """Compute per-cell, per-index mean correction over training years.
    
    dfls_pred: (n_years, 15, 192, 288)
    target_pred: (n_years, 15, 192, 288)
    Returns: (15, 192, 288) correction to add to DFLS predictions
    """
    correction = np.mean(target_pred - dfls_pred, axis=0)
    print(f"Correction stats: mean={correction.mean():.4f}, std={correction.std():.4f}, "
          f"min={correction.min():.4f}, max={correction.max():.4f}", flush=True)
    return correction.astype(np.float32)


def apply_correction(dfls_pred: np.ndarray, correction: np.ndarray) -> np.ndarray:
    """Apply correction to DFLS predictions."""
    return dfls_pred + correction


def write_parquet(pred: np.ndarray, out_path: Path) -> None:
    """Write prediction array to parquet in submission format."""
    n_years, n_indices, nlat, nlon = pred.shape
    assert n_years == 86 and n_indices == 15 and nlat == 192 and nlon == 288
    
    flat = pred.transpose(0, 2, 3, 1).reshape(-1, n_indices)
    
    df = pd.DataFrame(flat, columns=INDEX_COLS)
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    
    for col in INDEX_COLS:
        if col in ["SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL", "CDD", "CWD", "R10mm"]:
            df[col] = df[col].astype(np.int64)
        else:
            df[col] = df[col].astype(np.float64)
    
    df.to_parquet(out_path, index=False)
    print(f"Wrote {out_path} shape={df.shape}", flush=True)


def validate_submission(path: Path) -> bool:
    """Validate submission using validate_sub.py."""
    cmd = [PY, str(SRC / "validate_sub.py"), str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout.strip(), flush=True)
    if result.stderr:
        print(result.stderr.strip(), flush=True)
    return result.returncode == 0


def run_smoke():
    """Smoke test using DFLS20R1 as proxy for DFLS-GSPAN on training scenarios."""
    print("=" * 60, flush=True)
    print("SMOKE TEST: Daily Level Correction (DFLS20R1 proxy)", flush=True)
    print("=" * 60, flush=True)
    
    # Step 1: Load DFLS20R1 predictions for training scenarios (smoke years)
    print("\n[1/5] Loading DFLS20R1 predictions for training scenarios...", flush=True)
    dfls_train = {}
    for ssp in TRAIN_SSPS:
        pred = load_dfls_prediction(ssp, S20_STEM, SMOKE_YEARS)
        dfls_train[ssp] = pred
        print(f"  {ssp}: shape={pred.shape}", flush=True)
    
    # Step 2: Load target indices from index library
    print("\n[2/5] Loading target indices from index library...", flush=True)
    target_train = {}
    for ssp in TRAIN_SSPS:
        pred = load_target_indices(ssp, SMOKE_YEARS)
        target_train[ssp] = pred
        print(f"  {ssp}: shape={pred.shape}", flush=True)
    
    # Step 3: Compute correction
    print("\n[3/5] Computing per-cell, per-index correction...", flush=True)
    all_dfls = np.concatenate([dfls_train[ssp] for ssp in TRAIN_SSPS], axis=0)
    all_target = np.concatenate([target_train[ssp] for ssp in TRAIN_SSPS], axis=0)
    correction = compute_correction(all_dfls, all_target)
    
    # Step 4: Load ssp245 DFLS-GSPAN prediction (full 86 years)
    print("\n[4/5] Loading ssp245 DFLS-GSPAN prediction...", flush=True)
    dfls_ssp245 = load_dfls_prediction(TARGET_SSP, GSPAN_STEM)
    print(f"  shape={dfls_ssp245.shape}", flush=True)
    
    # Step 5: Apply correction and write parquet
    print("\n[5/5] Applying correction and writing parquet...", flush=True)
    corrected = apply_correction(dfls_ssp245, correction)
    out_path = OUT_DIR / "climx_dfls_gspan_daily_corrected_smoke.parquet"
    write_parquet(corrected, out_path)
    
    # Validate
    print("\n[Validation]", flush=True)
    if validate_submission(out_path):
        print("VALIDATION PASSED", flush=True)
    else:
        print("VALIDATION FAILED", flush=True)
        sys.exit(1)
    
    print("\nSmoke test completed successfully!", flush=True)


def run_full():
    """Full run using actual DFLS-GSPAN predictions for training scenarios."""
    print("=" * 60, flush=True)
    print("FULL RUN: Daily Level Correction (DFLS-GSPAN)", flush=True)
    print("=" * 60, flush=True)
    
    # Check if DFLS-GSPAN predictions exist for training scenarios
    for ssp in TRAIN_SSPS:
        npy_path = DFLS_DIR / f"pred_{ssp}_{GSPAN_STEM}.npy"
        if not npy_path.exists():
            print(f"ERROR: {npy_path} not found. Run dfls_span.py for {ssp} first.", flush=True)
            sys.exit(1)
    
    # Step 1: Load DFLS-GSPAN predictions for training scenarios (full 86 years)
    print("\n[1/5] Loading DFLS-GSPAN predictions for training scenarios...", flush=True)
    dfls_train = {}
    for ssp in TRAIN_SSPS:
        pred = load_dfls_prediction(ssp, GSPAN_STEM)
        dfls_train[ssp] = pred
        print(f"  {ssp}: shape={pred.shape}", flush=True)
    
    # Step 2: Load target indices from index library (full 86 years)
    print("\n[2/5] Loading target indices from index library...", flush=True)
    train_years = list(range(2015, 2101))
    target_train = {}
    for ssp in TRAIN_SSPS:
        pred = load_target_indices(ssp, train_years)
        target_train[ssp] = pred
        print(f"  {ssp}: shape={pred.shape}", flush=True)
    
    # Step 3: Compute correction
    print("\n[3/5] Computing per-cell, per-index correction...", flush=True)
    all_dfls = np.concatenate([dfls_train[ssp] for ssp in TRAIN_SSPS], axis=0)
    all_target = np.concatenate([target_train[ssp] for ssp in TRAIN_SSPS], axis=0)
    correction = compute_correction(all_dfls, all_target)
    
    # Save correction for inspection
    corr_path = DFLS_DIR / "daily_level_correction.npy"
    np.save(corr_path, correction)
    print(f"Saved correction to {corr_path}", flush=True)
    
    # Step 4: Load ssp245 DFLS-GSPAN prediction
    print("\n[4/5] Loading ssp245 DFLS-GSPAN prediction...", flush=True)
    dfls_ssp245 = load_dfls_prediction(TARGET_SSP, GSPAN_STEM)
    print(f"  shape={dfls_ssp245.shape}", flush=True)
    
    # Step 5: Apply correction and write parquet
    print("\n[5/5] Applying correction and writing parquet...", flush=True)
    corrected = apply_correction(dfls_ssp245, correction)
    out_path = OUT_DIR / "climx_dfls_gspan_daily_corrected.parquet"
    write_parquet(corrected, out_path)
    
    # Validate
    print("\n[Validation]", flush=True)
    if validate_submission(out_path):
        print("VALIDATION PASSED", flush=True)
    else:
        print("VALIDATION FAILED", flush=True)
        sys.exit(1)
    
    print("\nFull run completed successfully!", flush=True)


def main():
    if len(sys.argv) < 2:
        print("Usage: python daily_level_correction.py [smoke|full]", flush=True)
        sys.exit(1)
    
    mode = sys.argv[1]
    if mode == "smoke":
        run_smoke()
    elif mode == "full":
        run_full()
    else:
        print(f"Unknown mode: {mode}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
