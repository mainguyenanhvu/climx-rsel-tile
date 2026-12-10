"""Smoke test for pergas_taxis: verify per-gas forcing vectors and basic structure."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

import numpy as np
import pandas as pd
from common import DERIVED, INDEX_COLS
import pergas_taxis as PT
from analog import load_lib
import gmt_model as G

# Load minimal libraries
print("Loading libraries...")
libs = {s: load_lib(s) for s in ["historical", "ssp126", "ssp370", "ssp585"]}
df = G.load_forcings()
vecs = PT.forcing_vectors(df, libs)

print("Forcing vector shapes:")
for s, v in vecs.items():
    print(f"  {s}: {v.shape}")

# Verify forcing vectors have 6 components
for s, v in vecs.items():
    assert v.shape[1] == 6, f"{s} has {v.shape[1]} components, expected 6"
print("All forcing vectors have 6 components ✓")

# Verify forcing component names
assert PT.FORCING_NAMES == ["GMT_smoothed", "ERF_CO2", "ERF_CH4", "ERF_N2O", "ERF_CFC", "SO2_global"]
print("Forcing component names verified ✓")

# Verify temperature indices are 0-8, pr indices 9-14
assert PT.TEMP_IDX == [0, 1, 2, 3, 4, 5, 6, 7, 8]
assert PT.PR_IDX == [9, 10, 11, 12, 13, 14]
print("Index mapping verified: TEMP_IDX=0-8, PR_IDX=9-14 ✓")

# Verify splitpr K135 file exists for ssp245 (test target)
splitpr_path = DERIVED / "splitpr" / "pred_ssp245_splitpr_k135.npy"
assert splitpr_path.exists(), f"R1 splitpr K135 file not found: {splitpr_path}"
splitpr = np.load(splitpr_path)
assert splitpr.shape == (86, 15, 192, 288), f"Unexpected shape: {splitpr.shape}"
assert np.isfinite(splitpr).all(), "splitpr contains non-finite values"
print(f"R1 splitpr K135 (ssp245) verified: shape {splitpr.shape}, all finite ✓")

# Verify splitpr K135 files exist for training scenarios (ssp126, ssp370)
for scen in ["ssp126", "ssp370"]:
    p = DERIVED / "splitpr" / f"pred_{scen}_splitpr_k135.npy"
    assert p.exists(), f"R1 splitpr K135 file not found for {scen}: {p}"
    arr = np.load(p)
    assert arr.shape == (86, 15, 192, 288), f"Unexpected shape for {scen}: {arr.shape}"
    assert np.isfinite(arr).all(), f"splitpr for {scen} contains non-finite values"
print("R1 splitpr K135 verified for training scenarios ✓")

# Test that analog_table function can be imported and called (structure only)
print("\nVerifying analog_table function structure...")
import inspect
sig = inspect.signature(PT.analog_table)
print(f"analog_table signature: {sig}")
assert 'libs' in sig.parameters
assert 'pool' in sig.parameters
assert 'tg' in sig.parameters
assert 'k' in sig.parameters
print("analog_table signature verified ✓")

# Test that run function signature is correct
sig = inspect.signature(PT.run)
print(f"run signature: {sig}")
assert 'target' in sig.parameters
assert 'k_temp' in sig.parameters
assert 'nw' in sig.parameters
print("run signature verified ✓")

# Test that loso function signature is correct
sig = inspect.signature(PT.loso)
print(f"loso signature: {sig}")
assert 'holdout' in sig.parameters
print("loso signature verified ✓")

# Test that write_submission function signature is correct
sig = inspect.signature(PT.write_submission)
print(f"write_submission signature: {sig}")
assert 'k_temp' in sig.parameters
print("write_submission signature verified ✓")

# Verify OUT directory can be created
PT.OUT.mkdir(parents=True, exist_ok=True)
print(f"Output directory verified: {PT.OUT} ✓")

print("\n=== ALL SMOKE TESTS PASSED ===")
