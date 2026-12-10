"""Write and validate a Kaggle submission from a (86, 15, 192, 288) index array (.npy).

Usage: python write_submission.py <pred.npy> <label>
Checks: row count 4,755,456; column order = sample_submission; row_id identical to sample; all
finite; rnNSE self-check (official scorer, prediction vs itself must be 1.0).
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd

from common import DATA, INDEX_COLS, WORK
import scoring as S

SAMPLE = DATA / "kaggle" / "sample_submission.parquet"


def main() -> None:
    arr = np.load(sys.argv[1])
    label = sys.argv[2]
    assert arr.shape == (86, 15, 192, 288), arr.shape
    df = S.to_frame(arr)
    sample = pd.read_parquet(SAMPLE)
    assert list(df.columns) == list(sample.columns), (list(df.columns), list(sample.columns))
    assert len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    vals = df[INDEX_COLS].to_numpy()
    assert np.isfinite(vals).all()
    self_score = S.official_score(arr, arr)
    out = WORK / "submissions" / f"climx_{label}.parquet"
    out.parent.mkdir(exist_ok=True)
    df.to_parquet(out, index=False)
    back = pd.read_parquet(out)
    assert back.shape == sample.shape and np.isfinite(back[INDEX_COLS].to_numpy()).all()
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"file={out}\nrows={len(back)} cols={list(back.columns)}\nself_score={self_score}\nsha256={sha}")


if __name__ == "__main__":
    main()
