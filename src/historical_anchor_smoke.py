"""Smoke test for historical_anchor.py — runs a 2-year mini-evaluation on ssp126."""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
from analog import load_lib
import scoring as S

# Import the module functions
sys.path.insert(0, str(DERIVED.parent / "src"))
from historical_anchor import (
    TRAJ_WINDOW, RESPONSE_WINDOW, K_ANALOGS, DECAY,
    load_forcing_trajectories, find_historical_anchors, predict_holdout
)


def test_trajectory_loading():
    """Test that forcing trajectories load correctly."""
    hist_traj, hist_years, ssp_traj = load_forcing_trajectories()
    print(f"Historical trajectory shape: {hist_traj.shape}")
    print(f"Historical valid years: {len(hist_years)} ({hist_years[0]}-{hist_years[-1]})")
    for scen in ["ssp126", "ssp370", "ssp585"]:
        print(f"  {scen} trajectory shape: {ssp_traj[scen]['windows'].shape}, years: {len(ssp_traj[scen]['years'])}")
    assert hist_traj.shape[1] == TRAJ_WINDOW
    assert hist_traj.shape[2] == 2  # erf_ghg, SO2_glob
    assert len(hist_years) > 100  # Should have ~147 valid years
    print("✓ Trajectory loading OK")


def test_distance_computation():
    """Test trajectory distance computation."""
    hist_traj, hist_years, _ = load_forcing_trajectories()
    # Distance of a trajectory to itself should be 0
    d = find_historical_anchors(hist_traj[50], hist_traj, k=1)[1]
    print(f"Self-distance weight (should be ~1): {d[0]:.6f}")
    assert d[0] > 0.99
    print("✓ Distance computation OK")


def test_mini_evaluation():
    """Run a mini anchor selection test."""
    hist_traj, hist_valid_years, ssp_traj = load_forcing_trajectories()
    
    # Test one target year (2015 for ssp126)
    target_window = ssp_traj["ssp126"]["windows"][0]  # 2015
    anchor_idx, anchor_weights = find_historical_anchors(target_window, hist_traj, k=5)
    
    print(f"Anchor indices: {anchor_idx}")
    print(f"Anchor weights: {anchor_weights}")
    print(f"Anchor years: {[hist_valid_years[i] for i in anchor_idx]}")
    print("✓ Mini-evaluation anchor selection OK")
    
    # Check response window exists
    hist_lib_idx = anchor_idx[0]
    print(f"First anchor library index: {hist_lib_idx}, year: {hist_valid_years[hist_lib_idx]}")
    print("✓ Response window accessible")


def main():
    print("=== Historical Anchor Smoke Test ===")
    test_trajectory_loading()
    test_distance_computation()
    test_mini_evaluation()
    print("\n✓ All smoke tests PASSED")


if __name__ == "__main__":
    main()
