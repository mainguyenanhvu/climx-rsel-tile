"""Host-format check for a ClimX main-track submission parquet: exit 0 = sendable, 1 = not.

Checks against data/kaggle/sample_submission.parquet: same columns in the same order, identical
row_id sequence, every index value finite.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "kaggle" / "sample_submission.parquet"


def check(path: str) -> list[str]:
    try:
        sub = pd.read_parquet(path)
    except Exception as e:  # unreadable or truncated parquet is a host reject
        return [f"unreadable parquet: {e}"]
    ref = pd.read_parquet(SAMPLE)
    errs = []
    if list(sub.columns) != list(ref.columns):
        errs.append(f"columns {list(sub.columns)} != sample {list(ref.columns)}")
    if len(sub) != len(ref):
        errs.append(f"rows {len(sub)} != sample {len(ref)}")
    elif "row_id" in sub and not np.array_equal(sub["row_id"].to_numpy(), ref["row_id"].to_numpy()):
        errs.append("row_id differs from sample order")
    vals = sub.drop(columns=["row_id"], errors="ignore")
    if not all(np.issubdtype(t, np.number) for t in vals.dtypes):
        errs.append("non-numeric index column")
    elif not np.isfinite(vals.to_numpy(dtype=float)).all():
        errs.append(f"{int((~np.isfinite(vals.to_numpy(dtype=float))).sum())} non-finite values")
    return errs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: validate_sub.py <submission.parquet>")
    errors = check(sys.argv[1])
    for e in errors:
        print("FAIL", e)
    if not errors:
        print("PASS", sys.argv[1])
    sys.exit(1 if errors else 0)
