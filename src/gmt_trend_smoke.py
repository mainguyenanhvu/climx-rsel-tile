"""Smoke test for gmt_trend_analog.py: run on one holdout year."""
from __future__ import annotations

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))

from gmt_trend_analog import load_lib, target_gmt, gmt_trend_vectors, learn_metric, analog_predict_trend, _compute_gmt_trend_vectors
from common import SCEN_YEARS
import scoring as S

def main():
    holdout = "ssp126"
    train = [s for s in ["ssp126", "ssp370", "ssp585"] if s != holdout]
    libs = {s: load_lib(s) for s in ["historical", holdout] + train}
    
    tg, info = target_gmt(libs, holdout, train)
    print(f"Target GMT series: {len(tg)} years, {tg.index[0]}-{tg.index[-1]}")
    
    pool_vecs, pool_years, pool_labels = _compute_gmt_trend_vectors(libs, ["historical"] + ["ssp126", "ssp370", "ssp585"])
    target_vecs = gmt_trend_vectors(libs, tg)[1]
    print(f"Pool vecs: {pool_vecs.shape}, Target vecs: {target_vecs.shape}")
    print(f"Pool vecs range: GMT [{pool_vecs[:,0].min():.3f}, {pool_vecs[:,0].max():.3f}], dG5 [{pool_vecs[:,1].min():.3f}, {pool_vecs[:,1].max():.3f}]")
    print(f"Target vecs range: GMT [{target_vecs[:,0].min():.3f}, {target_vecs[:,0].max():.3f}], dG5 [{target_vecs[:,1].min():.3f}, {target_vecs[:,1].max():.3f}]")
    
    weights = learn_metric(libs, holdout, train)
    print(f"Learned weights: {weights}")
    
    pool = ["historical"] + train
    pred = analog_predict_trend(libs, pool, tg, weights, k=45)
    print(f"Prediction shape: {pred.shape}")
    
    gt = libs[holdout]["idx"]
    # Evaluate on stride-5 years
    stride_years = [y for y in libs[holdout]["years"] if y % 5 == 0 or y == libs[holdout]["years"][-1]]
    stride_idx = [np.where(libs[holdout]["years"] == y)[0][0] for y in stride_years]
    gt_stride = gt[stride_idx]
    pred_stride = pred[stride_idx]
    
    pi = S.per_index_scores(gt_stride, pred_stride)
    official = S.official_score(gt_stride, pred_stride)
    print(f"Stride-5 official score: {official:.5f}")
    print("Per-index:", {k: f"{v:.4f}" for k, v in pi.items()})
    
    # Also evaluate full
    pi_full = S.per_index_scores(gt, pred)
    official_full = S.official_score(gt, pred)
    print(f"Full official score: {official_full:.5f}")
    
    return 0

if __name__ == "__main__":
    import numpy as np
    sys.exit(main())
