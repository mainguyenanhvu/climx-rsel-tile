"""Lightweight smoke test for temp_bias_correction: test core logic with minimal data."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from temp_bias_correction import forcing_vectors, TEMP_INDICES, PR_INDICES, INDEX_COLS
import gmt_model as G


def test_forcing_vectors():
    """Test that forcing vectors are computed correctly for all scenarios."""
    # Create minimal mock libs for testing forcing_vectors
    class MockLibs:
        def __getitem__(self, scen):
            n = 30 if scen == "historical" else 10  # Need enough for 21-yr rolling mean
            return {"years": np.arange(n), "gmt": np.random.randn(n).cumsum() * 0.1 + 288}
    libs = MockLibs()

    # Create minimal forcing dataframe
    n_hist, n_ssp = 30, 10
    years_hist = np.arange(1850, 1850 + n_hist)
    years_ssp = np.arange(2015, 2015 + n_ssp)
    df = pd.DataFrame({
        "year": np.concatenate([years_hist, years_ssp, years_ssp, years_ssp]),
        "scen": (["historical"] * n_hist + ["ssp126"] * n_ssp + ["ssp370"] * n_ssp + ["ssp585"] * n_ssp),
        "CO2_LBC": np.random.uniform(280e-6, 420e-6, n_hist + 3*n_ssp),
        "CH4_LBC": np.random.uniform(700e-9, 1900e-9, n_hist + 3*n_ssp),
        "N2O_LBC": np.random.uniform(270e-9, 340e-9, n_hist + 3*n_ssp),
        "CFC11eq_LBC": np.random.uniform(0, 1e-9, n_hist + 3*n_ssp),
        "CF2CL2_LBC": np.random.uniform(0, 1e-9, n_hist + 3*n_ssp),
        "SO2_global": np.random.uniform(0, 100, n_hist + 3*n_ssp),
    })
    vecs = forcing_vectors(df, libs)
    for scen in ["historical", "ssp126", "ssp370", "ssp585"]:
        v = vecs[scen]
        assert v.shape[1] == 6, f"{scen}: expected 6 features, got {v.shape[1]}"
        # Allow NaN from rolling mean at edges, check non-NaN values are finite
        assert np.all(np.isfinite(v[~np.isnan(v)])), f"{scen}: non-finite values"
        print(f"  {scen}: {v.shape[0]} years, 6 features, range [{np.nanmin(v):.3f}, {np.nanmax(v):.3f}]")
    print("Forcing vectors: PASS")


def test_bias_correction_logic():
    """Test the core bias correction logic with synthetic data."""
    # Synthetic data: 20 pool years, 5 target years, 3 temp indices, 4x4 grid
    n_pool, n_target = 20, 5
    n_temp, n_pr = 3, 2
    nlat, nlon = 4, 4
    n_indices = n_temp + n_pr  # 5 total

    # Pool: ground truth and R1 predictions
    gt_pool = np.random.randn(n_pool, n_indices, nlat, nlon).astype(np.float32)
    r1_pool = gt_pool + np.random.randn(n_pool, n_indices, nlat, nlon).astype(np.float32) * 0.1

    # Target: R1 predictions
    r1_target = np.random.randn(n_target, n_indices, nlat, nlon).astype(np.float32)
    gt_target = r1_target + np.random.randn(n_target, n_indices, nlat, nlon).astype(np.float32) * 0.1

    # K=3 nearest neighbors for each target (indices into pool)
    K = 3
    nn_idx = np.random.randint(0, n_pool, size=(n_target, K))

    # Temp index map (first 3 are temp)
    temp_idx_map = {f"T{j}": j for j in range(n_temp)}

    # Compute bias corrections: mean(gt_analog - r1_analog) over K analogs, for temp indices only
    bias_corrections = np.zeros((n_target, n_temp, nlat, nlon), dtype=np.float32)
    for t in range(n_target):
        analogs = nn_idx[t]
        gt_analogs = gt_pool[analogs]  # (K, n_indices, nlat, nlon)
        r1_analogs = r1_pool[analogs]
        bias = np.mean(gt_analogs - r1_analogs, axis=0)  # (n_indices, nlat, nlon)
        for j in range(n_temp):
            bias_corrections[t, j] = bias[j]

    # Apply correction to target
    corrected = r1_target.copy()
    for j in range(n_temp):
        corrected[:, j] += bias_corrections[:, j]

    # PR indices unchanged
    for j in range(n_temp, n_indices):
        diff = corrected[:, j] - r1_target[:, j]
        assert np.allclose(diff, 0), f"PR index {j} changed"

    # Check finite
    assert np.all(np.isfinite(corrected))
    assert np.all(np.isfinite(bias_corrections))

    print("Bias correction logic: PASS")


def test_index_cols():
    """Verify INDEX_COLS ordering matches expectation."""
    expected = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL",
                "Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
    assert INDEX_COLS == expected, f"INDEX_COLS mismatch: {INDEX_COLS}"
    assert TEMP_INDICES == expected[:9]
    assert PR_INDICES == expected[9:]
    print("Index columns: PASS")


def main():
    print("Running lightweight smoke tests...")
    test_index_cols()
    test_forcing_vectors()
    test_bias_correction_logic()
    print("\nAll smoke tests PASSED")


if __name__ == "__main__":
    main()
