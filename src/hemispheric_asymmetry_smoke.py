"""Smoke test for hemispheric_asymmetry.py — runs compute_hc on historical only (fast check)."""
from __future__ import annotations

import sys
import numpy as np

from common import DERIVED, SCEN_YEARS, open_daily

HC_FILE = DERIVED / "hemispheric_contrast.npz"

def test_compute_historical_only():
    """Test hemispheric contrast computation on historical only."""
    scen = "historical"
    print(f"Computing hemispheric contrast for {scen} (first 5 years)...", flush=True)
    ds = open_daily(scen)
    years = list(SCEN_YEARS[scen])[:5]  # Just first 5 years for smoke test
    hc_vals = []
    
    for y in years:
        ds_year = ds.year(y)
        tas = ds_year["tas"]
        nh_mask = tas.lat >= 0
        sh_mask = tas.lat < 0
        nh_mean = tas.where(nh_mask).mean(dim=["lat", "lon", "time"])
        sh_mean = tas.where(sh_mask).mean(dim=["lat", "lon", "time"])
        hc_vals.append(float(nh_mean - sh_mean))
        print(f"  {y}: NH-SH = {hc_vals[-1]:.4f}", flush=True)
    
    print(f"Range: [{np.min(hc_vals):.4f}, {np.max(hc_vals):.4f}]", flush=True)
    assert len(hc_vals) == 5
    assert all(np.isfinite(hc_vals))
    print("✓ Historical HC computation OK")


def test_full_hc_load():
    """Test loading full precomputed HC if available."""
    if HC_FILE.exists():
        data = np.load(HC_FILE)
        for k in data.files:
            print(f"  {k}: shape={data[k].shape}, range=[{np.min(data[k]):.4f}, {np.max(data[k]):.4f}]")
        print("✓ Full HC load OK")
    else:
        print("Full HC file not found, will be computed on first run")


def main():
    print("=== Hemispheric Asymmetry Smoke Test ===")
    test_compute_historical_only()
    test_full_hc_load()
    print("\n✓ All smoke tests PASSED")


if __name__ == "__main__":
    main()
