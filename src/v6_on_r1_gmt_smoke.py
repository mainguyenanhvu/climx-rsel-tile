"""Smoke test for CX-v6-on-r1-gmt (2-holdout stride-5, K=5, 2 target years)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

import numpy as np
import pandas as pd

import v6_on_r1_gmt as V6
import scoring as S
from common import INDEX_COLS

print("=== SMOKE TEST: CX-v6-on-r1-gmt ===")

# Test 1: Load libraries (ssp245 not in SCEN_YEARS, so skip)
print("\n1. Loading libraries...")
libs = {s: V6.load_lib(s) for s in ["historical", "ssp126", "ssp370", "ssp585"]}
for s in libs:
    print(f"  {s}: {len(libs[s]['years'])} years, idx shape {libs[s]['idx'].shape}")

# Test 2: Forcing vectors (fixed Myhre constants)
print("\n2. Computing forcing vectors (fixed Myhre)...")
import gmt_model as G
df = G.load_forcings()
vecs = V6.forcing_vectors_fixed(df, libs)
for s in vecs:
    print(f"  {s}: {vecs[s].shape}")
print(f"  Column means: {np.mean(vecs['historical'], axis=0).round(4)}")

# Test 3: R1 GMT trajectory for a holdout
print("\n3. R1 GMT trajectory for ssp126 (holdout ssp370, ssp585)...")
tg, info = V6.target_gmt(libs, "ssp126", ["ssp370", "ssp585"])
print(f"  taus: {info['taus']}, cv: {info['cv']:.4f}")
print(f"  Target years: {len(tg)}, range: {tg.index[0]}-{tg.index[-1]}")
print(f"  GMT sample: {tg.iloc[0]:.4f}, {tg.iloc[43]:.4f}, {tg.iloc[-1]:.4f}")

# Test 4: Learn metric
print("\n4. Learning Mahalanobis weights (2-holdout stride-5)...")
weights = V6.learn_metric(libs, vecs, "ssp126", ["ssp370", "ssp585"])
print(f"  Weights: {weights.round(4)}")

# Test 5: Mini prediction (K=5, 2 target years: 2050, 2100)
print("\n5. Mini prediction (K=5, years 2050 & 2100)...")
pool = ["historical", "ssp370", "ssp585"]
tg_mini = tg.loc[[2050, 2100]]
pred = V6.analog_predict_v6(libs, vecs, weights, pool, tg_mini, k=5)
print(f"  Pred shape: {pred.shape}")
print(f"  Finite: {np.isfinite(pred).all()}")

# Test 6: Score against ground truth for the 2 years
print("\n6. Scoring against ground truth (2 years, 15 indices)...")
gt = libs["ssp126"]["idx"]
# Find indices of 2050 and 2100 in the holdout library
y2050 = np.where(libs["ssp126"]["years"] == 2050)[0][0]
y2100 = np.where(libs["ssp126"]["years"] == 2100)[0][0]
gt_mini = gt[[y2050, y2100]]
pi = S.per_index_scores(gt_mini, pred)
official = S.official_score(gt_mini, pred)
print(f"  Per-index scores:")
for idx_name in INDEX_COLS:
    print(f"    {idx_name}: {pi[idx_name]:.5f}")
print(f"  Official (mean): {official:.5f}")

# Test 7: Compare with R1 baseline (analog.py K=45 on same 2 years)
print("\n7. Comparison with R1 baseline (analog.py K=45)...")
import analog as A
tg_r1, _ = A.target_gmt(libs, "ssp126", ["ssp370", "ssp585"])
pred_r1 = A.analog_predict(libs, pool, tg_mini, k=45)
pi_r1 = S.per_index_scores(gt_mini, pred_r1)
official_r1 = S.official_score(gt_mini, pred_r1)
print(f"  R1 Official: {official_r1:.5f}")
print(f"  V6-on-R1 Official: {official:.5f}")
print(f"  Delta: {official - official_r1:+.5f}")

print("\n=== SMOKE TEST COMPLETE ===")
