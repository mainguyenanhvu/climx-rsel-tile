import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dfls_swen import run_swen

def smoke():
    print("Running DFLS-SWEN smoke test...", flush=True)
    res = run_swen("ssp245", nw=2, only=[2050, 2100])
    assert res.shape == (2, 15, 192, 288), f"unexpected shape {res.shape}"
    assert np.isfinite(res).all(), "non-finite values in smoke prediction"
    print("SMOKE PASS", flush=True)

if __name__ == "__main__":
    smoke()
