"""Smoke test for taxis_tsmooth: 2 years of ssp126, 2 members each, verify code runs and smoothing changes fields."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

import numpy as np
import time

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import INDEX_COLS
from taxis_tsmooth import fit_axis, smooth_daily_fields, run_task, analog_table, FULL_DAYS, LAST_YEAR, OUT, SMOOTH_SIGMA
from common import open_daily
import scoring as S

def smoke(nw: int = 2) -> None:
    print(f"SMOKE taxis_tsmooth sigma={SMOOTH_SIGMA} on {nw} workers", flush=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    target = "ssp126"
    tg, _ = target_gmt(libs, target, [s for s in TRAIN_SSPS if s != target])
    # Test years: 2050 (365d) and 2100 (364d)
    test_years = [2050, 2100]
    k = 2
    table = analog_table(libs, ["historical"] + [s for s in TRAIN_SSPS if s != target], tg, k)
    years = tg.index.to_numpy()
    # Filter to test years
    table = [table[i] for i, y in enumerate(years) if y in test_years]
    years = [y for y in years if y in test_years]
    
    want = {}
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for scen, y, _ in rows:
            have = FULL_DAYS - 1 if y == LAST_YEAR else FULL_DAYS
            if have != nd:
                want[(scen, y, nd)] = None
    
    print(f"SMOKE: {len(want)} template-years to regenerate", flush=True)
    
    # Run tasks sequentially for smoke
    results = {}
    for task in sorted(want):
        res = run_task(task)
        if isinstance(res[1], str):
            raise RuntimeError(f"task {task} failed:\n{res[1]}")
        results[task] = res[1]
        # Verify output is finite and correct shape
        idx = res[1]
        assert idx.shape == (15, 192, 288), f"Wrong shape: {idx.shape}"
        assert np.isfinite(idx).all(), f"Non-finite values in output"
        print(f"  {task}: shape={idx.shape}, finite={np.isfinite(idx).all()}", flush=True)
    
    # Verify smoothing actually changes temperature fields
    # Load a raw dataset and smoothed dataset for comparison
    ds_raw = open_daily("ssp370").year(2052, 15)  # 15 prepend days
    ds_raw = fit_axis(ds_raw, 2052, 364)
    ds_smooth = smooth_daily_fields(ds_raw)
    
    for var in ["tas", "tasmax", "tasmin"]:
        raw_vals = ds_raw[var].values
        smooth_vals = ds_smooth[var].values
        diff = np.abs(raw_vals - smooth_vals).max()
        print(f"  SMOKE smoothing check {var}: max|diff| = {diff:.3f}", flush=True)
        assert diff > 0.01, f"Smoothing did not change {var} (diff={diff})"
    
    # pr should be unchanged
    pr_diff = np.abs(ds_raw["pr"].values - ds_smooth["pr"].values).max()
    print(f"  SMOKE smoothing check pr: max|diff| = {pr_diff:.3f}", flush=True)
    assert pr_diff < 1e-10, f"pr was changed by smoothing (diff={pr_diff})"
    
    print("SMOKE PASS", flush=True)

if __name__ == "__main__":
    smoke(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
