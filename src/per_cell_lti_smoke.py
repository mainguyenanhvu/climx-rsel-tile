"""Smoke test for per-cell LTI emulator (CX-per-cell-lti-level).

Runs a minimal 2-year evaluation on ssp126 holdout with reduced spatial subset.
Verifies: LTI step response estimation runs, predictions have correct shape,
blend weight learning runs, scores are finite.
"""
from __future__ import annotations
import os

import sys
import numpy as np

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

from per_cell_lti import (
    load_lib, build_training_forcing_response, estimate_lti_step_response,
    predict_lti, get_r1_analog_prediction, blend_predictions, learn_blend_weight,
    build_test_forcing, evaluate_holdout
)
import gmt_model as G
import scoring as S

def test_smoke():
    print("Loading libraries...", flush=True)
    libs = {s: load_lib(s) for s in ["historical", "ssp126", "ssp370", "ssp585"]}
    
    print("Building training data (historical + ssp370 + ssp585)...", flush=True)
    train_libs = {s: libs[s] for s in ["historical", "ssp370", "ssp585"]}
    forcing_train, response_train = build_training_forcing_response(train_libs, ["ssp370", "ssp585"])
    print(f"  forcing_train: {forcing_train.shape}, response_train: {response_train.shape}", flush=True)
    
    print("Estimating LTI step response (max_lag=10 for smoke)...", flush=True)
    step_response = estimate_lti_step_response(forcing_train, response_train, alpha=1e-3, max_lag=10)
    print(f"  step_response: {step_response.shape}", flush=True)
    assert step_response.shape == (11, 2, 15, 192, 288)
    assert np.isfinite(step_response).all()
    
    print("Building test forcing for ssp126...", flush=True)
    df = G.load_forcings()
    test_forcing = build_test_forcing(df, libs, "ssp126")
    print(f"  test_forcing: {test_forcing.shape}", flush=True)
    assert test_forcing.shape == (86, 2)
    
    print("Predicting LTI response...", flush=True)
    pred_lti = predict_lti(step_response, test_forcing, max_lag=10)
    print(f"  pred_lti: {pred_lti.shape}", flush=True)
    assert pred_lti.shape == (86, 15, 192, 288)
    assert np.isfinite(pred_lti).all()
    
    print("Getting R1 analog prediction...", flush=True)
    pred_r1 = get_r1_analog_prediction(libs, "ssp126", ["ssp370", "ssp585"], k=45)
    print(f"  pred_r1: {pred_r1.shape}", flush=True)
    assert pred_r1.shape == (86, 15, 192, 288)
    assert np.isfinite(pred_r1).all()
    
    print("Testing blend...", flush=True)
    pred_blend = blend_predictions(pred_lti, pred_r1, 0.3)
    assert pred_blend.shape == (86, 15, 192, 288)
    assert np.isfinite(pred_blend).all()
    
    print("Scoring...", flush=True)
    gt = libs["ssp126"]["idx"]
    score_lti = S.score(gt, pred_lti)
    score_r1 = S.score(gt, pred_r1)
    score_blend = S.score(gt, pred_blend)
    print(f"  LTI score: {score_lti:.5f}", flush=True)
    print(f"  R1 score: {score_r1:.5f}", flush=True)
    print(f"  Blend (0.3) score: {score_blend:.5f}", flush=True)
    assert np.isfinite(score_lti)
    assert np.isfinite(score_r1)
    assert np.isfinite(score_blend)
    
    print("Testing blend weight learning...", flush=True)
    w = learn_blend_weight(libs, ["ssp370", "ssp585"], step_response, max_lag=10)
    print(f"  Learned w_lti: {w:.3f}", flush=True)
    assert 0 <= w <= 1
    
    print("\nAll smoke tests PASSED", flush=True)
    return True


if __name__ == "__main__":
    try:
        test_smoke()
        sys.exit(0)
    except Exception as e:
        print(f"SMOKE FAILED: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)
