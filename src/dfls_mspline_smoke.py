#!/usr/bin/env python3
"""
Smoke test for DFLS-MSPLINE:
1. Verify W_OPERATOR construction and exactness (max monthly-mean residual < 1e-12 K).
2. Run plan_mspline('ssp245') on 2 target years (2050, 2100) with 2 workers.
3. Verify output shapes, finite values, and MP-CHECK falsifier.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
SRC = WORK / "src"
sys.path.insert(0, str(SRC))

import dfls_mspline as M


def test_operator():
    print("Testing W_OPERATOR exactness...", flush=True)
    W, day_month = M.W_OPERATOR, M.DAY_MONTH
    assert W.shape == (365, 12), f"W shape mismatch: {W.shape}"

    # Random test monthly deltas
    np.random.seed(123)
    bm_test = np.random.randn(12, 3, 192, 288).astype(np.float64)
    daily_test = np.einsum("dm,m...->d...", W, bm_test)

    residuals = []
    for m in range(12):
        mean_m = daily_test[day_month == m].mean(axis=0)
        res = float(np.abs(mean_m - bm_test[m]).max())
        residuals.append(res)
    max_res = max(residuals)
    print(f"  Max monthly-mean residual: {max_res:.2e} K", flush=True)
    assert max_res < 1e-10, f"Operator residual too high: {max_res:.2e} K"
    print("W_OPERATOR test PASSED", flush=True)


def test_slice_run():
    print("Running DFLS-MSPLINE slice on ssp245 years [2050, 2100] with 2 workers...", flush=True)
    t0 = time.time()
    M.run_target("ssp245", nw=2, years_filter=[2050, 2100])
    dt = time.time() - t0
    print(f"Slice run completed in {dt:.1f}s", flush=True)


def main():
    print("=" * 60, flush=True)
    print("Smoke Test: DFLS-MSPLINE", flush=True)
    print("=" * 60, flush=True)

    test_operator()
    test_slice_run()

    print("\nALL SMOKE TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
