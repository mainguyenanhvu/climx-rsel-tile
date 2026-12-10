"""Smoke test for compose_dfls20_splitpr_regional: verify inputs exist, shapes, no NaN (lightweight)."""
from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TEMP_IDX = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL"]
PR_IDX = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
ALL_IDX = TEMP_IDX + PR_IDX

DFLS20_PATH = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls/climx_dfls20_r1.parquet")
SPLITPR_PATH = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out/splitpr_regional/pred_ssp245_splitpr_regional_k135.npy")

def main() -> int:
    # Check inputs exist
    for p, name in [(DFLS20_PATH, "DFLS20R1"), (SPLITPR_PATH, "splitpr_regional")]:
        if not p.exists():
            print(f"FAIL: {name} not found at {p}")
            return 1
        print(f"OK: {name} exists ({p.stat().st_size / 1e6:.1f} MB)")
    
    # Check splitpr_regional shape (fast, no pandas)
    splitpr_arr = np.load(SPLITPR_PATH, mmap_mode='r')
    assert splitpr_arr.shape == (86, 15, 192, 288), f"splitpr shape: {splitpr_arr.shape}"
    # Check a few random slices for NaN
    for _ in range(10):
        i, j, k, l = np.random.randint(0, 86), np.random.randint(0, 15), np.random.randint(0, 192), np.random.randint(0, 288)
        assert np.isfinite(splitpr_arr[i, j, k, l]), f"NaN at {i},{j},{k},{l}"
    print(f"OK: splitpr_regional shape={splitpr_arr.shape}, sampled finite")
    
    # Check DFLS20R1 with pandas - read only row_id to verify count and columns
    dfls20_df = pd.read_parquet(DFLS20_PATH, columns=["row_id"])
    assert len(dfls20_df) == 4_755_456, f"DFLS20R1 rows: {len(dfls20_df)}"
    # Read columns from metadata
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(DFLS20_PATH)
    cols = pf.schema_arrow.names
    for c in ALL_IDX:
        assert c in cols, f"Missing column {c} in DFLS20R1"
    print(f"OK: DFLS20R1 rows={len(dfls20_df)}, all columns present")
    
    # Verify row_id generation matches (first 100)
    row_id_expected = np.arange(100, dtype=np.int64)
    row_id_actual = dfls20_df["row_id"].to_numpy()[:100]
    assert np.array_equal(row_id_expected, row_id_actual), "row_id mismatch (first 100)"
    print("OK: row_id generation matches (first 100)")
    
    print("SMOKE PASS")
    return 0

if __name__ == "__main__":
    sys.exit(main())
