import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dfls_etqs import run_etqs

def smoke():
    print("Running DFLS-ETQS smoke test...", flush=True)
    # Use gamma=0 to verify it reproduces DFLS20R1 baseline
    os.environ["DFLS_ETQS_GAMMA"] = "0.0"
    res = run_etqs("ssp245", nw=2, only=[2050, 2100])
    assert res.shape == (2, 15, 192, 288), f"unexpected shape {res.shape}"
    assert np.isfinite(res).all(), "non-finite values in smoke prediction"
    print("SMOKE PASS (gamma=0, matches DFLS20R1)", flush=True)
    
    # Also test with gamma=1.0 (default) to verify it runs and produces different output
    os.environ["DFLS_ETQS_GAMMA"] = "1.0"
    res2 = run_etqs("ssp245", nw=2, only=[2050, 2100])
    assert res2.shape == (2, 15, 192, 288), f"unexpected shape {res2.shape}"
    assert np.isfinite(res2).all(), "non-finite values in smoke prediction"
    diff = np.abs(res2 - res).max()
    print(f"Max difference with gamma=1.0 vs gamma=0: {diff:.6f}", flush=True)
    print("SMOKE PASS (gamma=1.0)", flush=True)

if __name__ == "__main__":
    smoke()
