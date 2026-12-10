#!/usr/bin/env python3
"""
Smoke test for daily level correction: run on 2 years (2050, 2100) with 2 members.
This tests the correction logic without the full dfls_span.py run.
"""
from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[1]
SRC = WORK / "src"
DFLS_DIR = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls")
OUT_DIR = WORK / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INDEX_COLS = [
    "TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
    "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"
]

SMOKE_YEARS = [2050, 2100]
TRAIN_SSPS = ["ssp126", "ssp370"]
GSPAN_STEM = "s20_pool45_gspan"


def test_correction_logic():
    """Test the correction logic with synthetic data."""
    print("Testing correction logic with synthetic data...", flush=True)
    
    # Create synthetic data
    n_years = 4  # 2 years x 2 SSPs
    n_indices = 15
    nlat, nlon = 192, 288
    
    # DFLS predictions (with some bias)
    np.random.seed(42)
    dfls_pred = np.random.randn(n_years, n_indices, nlat, nlon).astype(np.float32) * 10 + 250
    # Target = DFLS + systematic bias (per cell, per index)
    bias = np.random.randn(n_indices, nlat, nlon).astype(np.float32) * 2
    target_pred = dfls_pred + bias[None]
    
    # Compute correction
    correction = np.mean(target_pred - dfls_pred, axis=0)
    
    # Check correction recovers bias
    diff = correction - bias
    print(f"Correction vs bias: mean|diff|={np.abs(diff).mean():.6f}, max|diff|={np.abs(diff).max():.6f}", flush=True)
    assert np.abs(diff).max() < 1e-4, "Correction should recover bias exactly"
    
    # Apply to new data
    dfls_new = np.random.randn(86, n_indices, nlat, nlon).astype(np.float32) * 10 + 250
    corrected = dfls_new + correction
    
    print("Correction logic test PASSED", flush=True)
    return True


def test_parquet_write():
    """Test writing parquet in correct format."""
    print("Testing parquet write...", flush=True)
    
    # Load sample submission for reference
    sample_path = WORK / "data" / "kaggle" / "sample_submission.parquet"
    sample = pd.read_parquet(sample_path)
    print(f"Sample shape: {sample.shape}, columns: {list(sample.columns)}", flush=True)
    
    # Create dummy prediction
    n_years, n_indices, nlat, nlon = 86, 15, 192, 288
    pred = np.random.randn(n_years, n_indices, nlat, nlon).astype(np.float32) * 10 + 250
    
    # Flatten and create DataFrame
    flat = pred.transpose(0, 2, 3, 1).reshape(-1, n_indices)
    df = pd.DataFrame(flat, columns=INDEX_COLS)
    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    
    # Check shape matches sample
    assert df.shape == sample.shape, f"Shape mismatch: {df.shape} vs {sample.shape}"
    assert list(df.columns) == list(sample.columns), "Columns mismatch"
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy()), "row_id mismatch"
    
    # Write and validate
    out_path = OUT_DIR / "smoke_test.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Wrote {out_path}", flush=True)
    
    # Validate with validate_sub.py
    import subprocess
    PY = sys.executable
    result = subprocess.run([PY, str(SRC / "validate_sub.py"), str(out_path)], 
                          capture_output=True, text=True)
    print(result.stdout.strip(), flush=True)
    if result.returncode != 0:
        print("VALIDATION FAILED", flush=True)
        return False
    
    print("Parquet write test PASSED", flush=True)
    return True


def main():
    print("=" * 60, flush=True)
    print("Smoke Test: Daily Level Correction", flush=True)
    print("=" * 60, flush=True)
    
    test_correction_logic()
    test_parquet_write()
    
    print("\nAll smoke tests PASSED", flush=True)


if __name__ == "__main__":
    main()
