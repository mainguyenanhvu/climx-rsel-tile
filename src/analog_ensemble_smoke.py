"""Minimal smoke test for analog_ensemble: verify blending works on tiny subset."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
import scoring as S

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
SMOOTH = 21


def load_lib_tiny(scen: str, n_years: int = 5) -> dict:
    """Load only first n_years of library."""
    years = list(SCEN_YEARS[scen])[:n_years]
    idx, gmt, mean = [], [], []
    for y in years:
        z = np.load(LIB / scen / f"{y}.npz")
        idx.append(z["idx"])
        gmt.append(float(z["gmt"]))
        mean.append(z["mean"])
    return {"years": np.array(years), "idx": np.stack(idx), "gmt": np.array(gmt), "mean": np.stack(mean)}


def smoothed_gmt(libs: dict, scen: str) -> np.ndarray:
    if scen == "historical":
        rec = pd.Series(libs["historical"]["gmt"])
        return rec.rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy()
    rec = pd.Series(np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]]))
    sm = rec.rolling(SMOOTH, center=True, min_periods=1).mean().to_numpy()
    return sm[-len(libs[scen]["gmt"]):]


def analog_predict_gmt(libs: dict, pool: list[str], target_gmt_series: pd.Series, k: int) -> np.ndarray:
    pool_vecs = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])
    target_years = target_gmt_series.index.to_numpy()
    tgt_vecs = np.array([target_gmt_series.loc[y] for y in target_years])
    diff = tgt_vecs[:, np.newaxis] - pool_vecs[np.newaxis, :]
    dist = np.abs(diff)
    nn_idx = np.argpartition(dist, k, axis=1)[:, :k]
    pred = np.mean(pool_idx[nn_idx], axis=1)
    return pred


def main():
    # Test with tiny data - 5 years per scenario
    holdout = "ssp126"
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {}
    for s in need:
        libs[s] = load_lib_tiny(s, n_years=5)

    # Use smoothed GMT of holdout as "target GMT" for smoke test (oracle)
    tg = pd.Series(smoothed_gmt(libs, holdout), index=libs[holdout]["years"])
    print(f"Target GMT (oracle) shape: {tg.shape}", flush=True)

    # Test GMT variant
    pool = ["historical"] + train
    pred_gmt = analog_predict_gmt(libs, pool, tg, 2)  # K=2 for smoke
    print(f"GMT pred shape: {pred_gmt.shape}", flush=True)
    assert np.isfinite(pred_gmt).all(), "Non-finite in GMT pred"
    print("GMT variant: PASS", flush=True)

    # Test blending with equal weights
    pred_pergas = pred_gmt.copy()  # Placeholder for smoke
    pred_so2reg = pred_gmt.copy()  # Placeholder for smoke

    weights = np.array([1/3, 1/3, 1/3])
    pred_blend = sum(w * p for w, p in zip(weights, [pred_gmt, pred_pergas, pred_so2reg]))
    print(f"Blended pred shape: {pred_blend.shape}", flush=True)
    assert np.isfinite(pred_blend).all(), "Non-finite in blended pred"
    print("Blending: PASS", flush=True)

    # Test scoring
    gt = libs[holdout]["idx"]
    score = S.score(gt, pred_blend)
    print(f"Score on 5-year subset: {score:.5f}", flush=True)
    assert np.isfinite(score), "Non-finite score"
    print("Scoring: PASS", flush=True)

    # Write to workdir out folder
    out_dir = Path(__file__).resolve().parents[1] / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"smoke": "PASS", "blend_weights": weights.tolist(), "score_sample": float(score)}
    out = out_dir / "eval_ensemble_smoke_minimal.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print("SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
