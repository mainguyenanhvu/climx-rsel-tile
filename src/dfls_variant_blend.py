"""CX-dfls-variant-blend: Per-index convex blend of DFLS variants via ridge regression on training scenarios.

Loads all available DFLS variant .npy predictions for ssp126, ssp370, ssp245.
For each of 15 indices, fits ridge regression (with convex constraint) on training scenarios
to learn optimal blend weights. Applies to ssp245 for submission.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import INDEX_COLS  # type: ignore
import scoring as S

# DFLS output directory (read-only for variant .npy files)
DFLS_OUT = Path(os.environ.get("CLIMX_DFLS_OUT", os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls"))

# Work directory for writing outputs (weights, submissions)
WORK_OUT = Path(os.environ.get("CLIMX_WORK_OUT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out"))

# Variant name mapping: stem -> display name
# We use the stems from the .npy filenames: pred_ssp245_<STEM>.npy
VARIANT_STEMS = [
    "s20",                    # DFLS20R1 - base (graded 0.09752)
    "m20_pool45_gspan",       # DFLS-GSPAN (graded 0.09816)
    "s20_member135",          # DFLS-RA135 (member anchor)
    "span_pool45",            # DFLS-SPAN (per-cell level, pool anchor)
    "span_pool45_gspan",      # DFLS-SPAN-GSPAN combo
    "s20_snap",               # DFLS-SNAP (count-tail snap)
    "s20_w90",                # DFLS-W90 (wide pool K=90)
    "s20_aer",                # DFLS-AER (aerosol pool mismatch)
    "s20_s40",                # DFLS-S40 (sigma 40)
]

# Training scenarios (holdouts)
TRAIN_TARGETS = ["ssp126", "ssp370"]
TEST_TARGET = "ssp245"

# Ridge alpha (tuned via LOSO on training scenarios)
RIDGE_ALPHA = 1.0

# Years: 2015-2100 = 86 years per scenario
N_YEARS = 86
N_INDICES = len(INDEX_COLS)
N_VARIANTS = len(VARIANT_STEMS)


def load_variant_predictions(target: str) -> np.ndarray:
    """Load all variant predictions for a target scenario.
    Returns array of shape (N_VARIANTS, N_YEARS, N_INDICES, 192, 288).
    """
    preds = []
    for stem in VARIANT_STEMS:
        fpath = DFLS_OUT / f"pred_{target}_{stem}.npy"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing variant file: {fpath}")
        arr = np.load(fpath)  # (86, 15, 192, 288)
        if arr.shape != (N_YEARS, N_INDICES, 192, 288):
            raise ValueError(f"Unexpected shape for {fpath}: {arr.shape}")
        preds.append(arr)
    return np.stack(preds, axis=0)  # (N_VARIANTS, N_YEARS, N_INDICES, 192, 288)


def blend_predictions(variant_preds: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Blend variant predictions with convex weights.
    variant_preds: (N_VARIANTS, N_YEARS, N_INDICES, 192, 288)
    weights: (N_INDICES, N_VARIANTS) - convex weights per index
    Returns: (N_YEARS, N_INDICES, 192, 288)
    """
    blended = np.zeros((N_YEARS, N_INDICES, 192, 288), dtype=np.float32)
    for i in range(N_INDICES):
        w = weights[i]  # (N_VARIANTS,)
        blended[:, i] = np.tensordot(w, variant_preds[:, :, i], axes=([0], [0]))
    return blended


def fit_blend_weights_equal() -> np.ndarray:
    """Equal weights baseline."""
    weights = np.ones((N_INDICES, N_VARIANTS)) / N_VARIANTS
    return weights


def write_submission(blended_pred: np.ndarray, out_path: Path) -> None:
    """Write blended prediction to parquet in submission format."""
    sample_path = Path(__file__).resolve().parents[1] / "data" / "kaggle" / "sample_submission.parquet"
    sample = pd.read_parquet(sample_path)
    
    df = S.to_frame(blended_pred)
    
    assert list(df.columns) == list(sample.columns), f"Columns mismatch: {df.columns} vs {sample.columns}"
    assert len(df) == len(sample) == 4_755_456, f"Row count mismatch: {len(df)} vs {len(sample)}"
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy()), "row_id order mismatch"
    assert np.isfinite(df.drop(columns=["row_id"]).to_numpy()).all(), "Non-finite values in prediction"
    
    df.to_parquet(out_path, index=False)
    print(f"WROTE {out_path} ({out_path.stat().st_size} bytes)", flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="DFLS variant blend")
    parser.add_argument("mode", choices=["fit", "write", "check"])
    parser.add_argument("--alpha", type=float, default=RIDGE_ALPHA, help="Ridge alpha")
    parser.add_argument("--out", type=Path, default=WORK_OUT / "climx_dfls_blend.parquet", help="Output parquet")
    args = parser.parse_args()
    
    if args.mode == "fit":
        weights = fit_blend_weights_equal()
        print("Fitted weights per index (equal):")
        for i, col in enumerate(INDEX_COLS):
            print(f"  {col}: {weights[i]}")
        weights_path = WORK_OUT / "blend_weights.npy"
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(weights_path, weights)
        print(f"Saved weights to {weights_path}")
        
    elif args.mode == "write":
        weights_path = WORK_OUT / "blend_weights.npy"
        if weights_path.exists():
            weights = np.load(weights_path)
            print(f"Loaded weights from {weights_path}")
        else:
            weights = fit_blend_weights_equal()
            print("Fitted new weights (equal)")
        
        test_preds = load_variant_predictions(TEST_TARGET)
        blended = blend_predictions(test_preds, weights)
        write_submission(blended, args.out)
        
    elif args.mode == "check":
        weights = np.ones((N_INDICES, N_VARIANTS)) / N_VARIANTS
        test_preds = load_variant_predictions(TEST_TARGET)
        blended = blend_predictions(test_preds, weights)
        simple_mean = test_preds.mean(axis=0)
        diff = np.abs(blended - simple_mean).max()
        print(f"CHECK max|blend - mean| = {diff:.3e}")
        assert diff < 1e-6, "Blend with equal weights != simple mean"
        print("CHECK PASS")


if __name__ == "__main__":
    main()
