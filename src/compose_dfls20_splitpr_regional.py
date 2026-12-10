"""Compose DFLS20R1 temperature (9 indices) with splitpr_regional precipitation (6 indices)."""
from __future__ import annotations

import os
import sys
import hashlib

import numpy as np
import pandas as pd

TEMP_IDX = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL"]
PR_IDX = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
ALL_IDX = ["row_id"] + TEMP_IDX + PR_IDX

DFLS20_PATH = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls/climx_dfls20_r1.parquet"
SPLITPR_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out/splitpr_regional/pred_ssp245_splitpr_regional_k135.npy"
OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out"
OUT_PATH = os.path.join(OUT_DIR, "climx_dfls20_splitpr_regional.parquet")

def to_frame(arr: np.ndarray) -> pd.DataFrame:
    """Convert (86, 15, 192, 288) index array to submission frame."""
    # Index order in the array matches INDEX_COLS from scoring.py
    # We need to know the order. From scoring.py: INDEX_COLS = [...]
    # Let's use the same order as the submission
    index_cols = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
                  "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
    n_year, n_idx, n_lat, n_lon = arr.shape
    assert n_year == 86 and n_idx == 15 and n_lat == 192 and n_lon == 288
    # Flatten to (86*192*288, 15) in time-lat-lon order
    flat = arr.transpose(0, 2, 3, 1).reshape(-1, 15)
    # Generate row_id: time-lat-lon order, 0-indexed
    row_id = np.arange(flat.shape[0], dtype=np.int64)
    df = pd.DataFrame(flat, columns=index_cols)
    df.insert(0, "row_id", row_id)
    return df

def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    
    print(f"Loading DFLS20R1 from {DFLS20_PATH}...")
    df_dfls = pd.read_parquet(DFLS20_PATH)
    print(f"  shape={df_dfls.shape}, columns={list(df_dfls.columns)}")
    
    print(f"Loading splitpr_regional from {SPLITPR_PATH}...")
    splitpr_arr = np.load(SPLITPR_PATH)
    print(f"  shape={splitpr_arr.shape}")
    
    # Convert splitpr_regional array to submission frame
    splitpr_df = to_frame(splitpr_arr)
    print(f"  splitpr_df shape={splitpr_df.shape}")
    
    # Verify row_id matches
    if not np.array_equal(df_dfls["row_id"].to_numpy(), splitpr_df["row_id"].to_numpy()):
        print("FAIL: row_id mismatch")
        sys.exit(1)
    print("OK: row_id matches")
    
    # Compose: temperature from DFLS20R1, precipitation from splitpr_regional
    out_df = df_dfls[["row_id"] + TEMP_IDX].copy()
    for col in PR_IDX:
        out_df[col] = splitpr_df[col].to_numpy()
    
    # Reorder columns to standard submission order
    out_df = out_df[ALL_IDX]
    
    # Validate
    assert len(out_df) == 4_755_456, f"Row count: {len(out_df)}"
    vals = out_df[TEMP_IDX + PR_IDX].to_numpy()
    assert np.isfinite(vals).all(), "Composed has NaN"
    print(f"OK: Composed shape={out_df.shape}, all finite")
    
    # Write
    out_df.to_parquet(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH}")
    
    # Verify
    back = pd.read_parquet(OUT_PATH)
    assert back.shape == out_df.shape
    assert np.isfinite(back[TEMP_IDX + PR_IDX].to_numpy()).all()
    sha = hashlib.sha256(open(OUT_PATH, "rb").read()).hexdigest()
    print(f"sha256={sha}")

if __name__ == "__main__":
    main()
