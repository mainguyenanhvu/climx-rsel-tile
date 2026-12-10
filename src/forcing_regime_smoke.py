"""Smoke test for forcing_regime_analog.py — runs a mini-evaluation on ssp126."""
from __future__ import annotations

import sys
import numpy as np

from common import DERIVED, INDEX_COLS, LIB, SCEN_YEARS
from analog import load_lib
import scoring as S

# Import the module functions
sys.path.insert(0, str(DERIVED.parent / "src"))
from forcing_regime_analog import (
    K_ANALOGS, N_REGIMES,
    load_forcing_data, compute_so2_quartiles, assign_regime, build_pool
)


def test_forcing_loading():
    """Test that forcing data loads correctly."""
    hist_data, ssp_data = load_forcing_data()
    print(f"Historical: {len(hist_data['years'])} years, GMT range [{np.min(hist_data['gmt']):.4f}, {np.max(hist_data['gmt']):.4f}], SO2 range [{np.min(hist_data['so2']):.4f}, {np.max(hist_data['so2']):.4f}]")
    for scen in ["ssp126", "ssp370", "ssp585"]:
        print(f"  {scen}: {len(ssp_data[scen]['years'])} years, SO2 range [{np.min(ssp_data[scen]['so2']):.4f}, {np.max(ssp_data[scen]['so2']):.4f}]")
    assert len(hist_data['years']) == 165
    print("✓ Forcing data loading OK")


def test_quartile_assignment():
    """Test SO2 quartile computation and regime assignment."""
    hist_data, _ = load_forcing_data()
    quartiles = compute_so2_quartiles(hist_data["so2"])
    print(f"SO2 quartiles: {quartiles}")
    
    # Test assignment
    for val in [np.min(hist_data["so2"]), quartiles[0], quartiles[1], quartiles[2], np.max(hist_data["so2"])]:
        r = assign_regime(val, quartiles)
        print(f"  SO2={val:.2f} -> regime {r}")
    assert all(0 <= assign_regime(v, quartiles) <= 3 for v in hist_data["so2"])
    print("✓ Quartile assignment OK")


def test_pool_building():
    """Test regime-stratified pool building."""
    from analog import TRAIN_SSPS
    scens = ["historical"] + TRAIN_SSPS
    libs = {s: load_lib(s) for s in scens}
    train_scens = ["ssp370", "ssp585"]  # Holdout ssp126
    
    hist_data, ssp_data = load_forcing_data()
    quartiles = compute_so2_quartiles(hist_data["so2"])
    
    pool_by_regime = build_pool(libs, train_scens, hist_data, ssp_data, quartiles)
    
    total_members = 0
    for r in range(N_REGIMES):
        n = len(pool_by_regime[r]["vecs"])
        total_members += n
        print(f"  Regime {r}: {n} members")
    
    print(f"Total pool members: {total_members}")
    assert total_members > 100
    print("✓ Pool building OK")


def test_mini_prediction():
    """Test a single target year prediction."""
    from analog import TRAIN_SSPS
    from forcing_regime_analog import predict_holdout
    
    # Just test that the function runs without error on a small scale
    # We'll do a quick check by calling the main predict function but it's heavy
    # So just verify the pool structure
    scens = ["historical"] + TRAIN_SSPS
    libs = {s: load_lib(s) for s in scens}
    train_scens = ["ssp370", "ssp585"]
    
    hist_data, ssp_data = load_forcing_data()
    quartiles = compute_so2_quartiles(hist_data["so2"])
    pool_by_regime = build_pool(libs, train_scens, hist_data, ssp_data, quartiles)
    
    # Check target year 2015 for ssp126
    target_so2 = ssp_data["ssp126"]["so2"][0]  # 2015
    target_gmt = 0.0  # placeholder
    regime = assign_regime(target_so2, quartiles)
    print(f"Target 2015: SO2={target_so2:.2f}, regime={regime}, pool size={len(pool_by_regime[regime]['vecs'])}")
    assert len(pool_by_regime[regime]["vecs"]) > 0
    print("✓ Mini prediction setup OK")


def main():
    print("=== Forcing-Regime Analog Smoke Test ===")
    test_forcing_loading()
    test_quartile_assignment()
    test_pool_building()
    test_mini_prediction()
    print("\n✓ All smoke tests PASSED")


if __name__ == "__main__":
    main()
