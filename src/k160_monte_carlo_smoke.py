#!/usr/bin/env python3
"""Smoke test for CX-k160-monte-carlo (k160_monte_carlo.py)."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/src')

import k160_monte_carlo as k160

print("Testing K160 Monte Carlo Analog imports...", flush=True)

# 1. Test load_lib and pool building (need all scenarios for target_gmt)
print("Testing load_lib and pool building...", flush=True)
scens = ["historical"] + k160.TRAIN_SSPS
libs = {s: k160.load_lib(s) for s in scens}
print(f"Loaded libs: historical={len(libs['historical']['gmt'])} years, ssp126={len(libs['ssp126']['gmt'])} years, ssp370={len(libs['ssp370']['gmt'])} years, ssp585={len(libs['ssp585']['gmt'])} years", flush=True)

# 2. Test smoothed_gmt
hist_smoothed = k160.smoothed_gmt(libs, "historical")
print(f"Historical smoothed GMT shape: {hist_smoothed.shape}", flush=True)
assert len(hist_smoothed) == len(libs["historical"]["gmt"]), "Smoothed GMT length mismatch"

# 3. Test target_gmt
tgmt, info = k160.target_gmt(libs, "ssp126", ["ssp370", "ssp585"])
print(f"Target GMT (ssp126) shape: {tgmt.shape}, taus: {info['taus']}", flush=True)
assert len(tgmt) == 86, "Target GMT should have 86 years (2015-2100)"

# 4. Test analog_predict with small K on a small slice
pool = ["historical", "ssp370", "ssp585"]
pred = k160.analog_predict(libs, pool, tgmt.iloc[:5], k=10)
print(f"Prediction shape (5 target years, K=10): {pred.shape}", flush=True)
assert pred.shape == (5, 15, 192, 288), f"Expected (5, 15, 192, 288), got {pred.shape}"
assert np.isfinite(pred).all(), "Prediction contains non-finite values"

# 5. Test pool size
pool_vecs = np.concatenate([k160.smoothed_gmt(libs, s) for s in pool])
print(f"Pool size (historical + ssp370 + ssp585): {len(pool_vecs)} years", flush=True)

# Full pool with all 3 SSPs
full_pool = ["historical", "ssp126", "ssp370", "ssp585"]
full_pool_vecs = np.concatenate([k160.smoothed_gmt(libs, s) for s in full_pool])
print(f"Full pool size (historical + 3 SSPs): {len(full_pool_vecs)} years", flush=True)
# Expected: 165 (hist) + 86*3 = 423 years

# 6. Quick 2-year mini-evaluation (2-holdout stride-5, but only first 2 years per holdout)
print("Running 2-year mini 2-holdout evaluation...", flush=True)
for holdout in ["ssp126", "ssp370"]:
    train = [s for s in k160.TRAIN_SSPS if s != holdout]
    tgmt_full, _ = k160.target_gmt(libs, holdout, train)
    pool_full = ["historical"] + train
    pred_mini = k160.analog_predict(libs, pool_full, tgmt_full.iloc[:2], k=160)
    gt_mini = libs[holdout]["idx"][:2]
    per_idx = k160.S.per_index_scores(gt_mini, pred_mini)
    mean_score = k160.S.score(gt_mini, pred_mini)
    print(f"  {holdout} (2 years, K=160): mean nNSE = {mean_score:.5f}", flush=True)

print("\n=== SMOKE TEST PASSED ===", flush=True)
