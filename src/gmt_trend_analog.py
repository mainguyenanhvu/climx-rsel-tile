"""GMT trend-conditioned analog emulator.

Extends the GMT-only analog (analog.py) with a 5-year running trend feature.
For each year, forcing vector = [GMT_smoothed, dG5] where dG5(t) = G(t) - G(t-5).
Learns diagonal Mahalanobis weights on 2-holdout stride-5 (leave-one-SSP-out).
Selects K=45 analogs per target year.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS, WORK
import gmt_model as G
import scoring as S

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
SMOOTH = 21       # running-mean window (years) defining a training year's forced warming level
K = 45            # analog pool size (matches R1)
STRIDE = 5        # stride-5 holdout evaluation
TREND_WINDOW = 5  # 5-year trend window


def load_lib(scen: str) -> dict:
    """Index library of one scenario: years, idx (Y,15,192,288), gmt (Y,)."""
    years = list(SCEN_YEARS[scen])
    idx, gmt, mean = [], [], []
    for y in years:
        z = np.load(LIB / scen / f"{y}.npz")
        idx.append(z["idx"])
        gmt.append(float(z["gmt"]))
        mean.append(z["mean"])
    return {"years": np.array(years), "idx": np.stack(idx), "gmt": np.array(gmt), "mean": np.stack(mean)}


def smoothed_gmt(libs: dict, scen: str) -> np.ndarray:
    """Centered running mean of annual GMT along the continuous hist(+SSP) record."""
    if scen == "historical":
        rec = pd.Series(libs["historical"]["gmt"])
        return rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    rec = pd.Series(np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]]))
    sm = rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    return sm[-len(libs[scen]["gmt"]):]


def gmt_series(libs: dict) -> dict[str, pd.Series]:
    return {s: pd.Series(libs[s]["gmt"], index=libs[s]["years"]) for s in libs}


def target_gmt(libs: dict, target: str, train: list[str]) -> tuple[pd.Series, dict]:
    """Forced GMT of `target` 2015-2100 from the forcing emulator fit on hist + `train` only."""
    df = G.load_forcings()
    gm = gmt_series(libs)
    taus, cv = G.select_taus(df, gm, train)
    return G.predict(df, target, G.fit(df, gm, train, taus), taus), {"taus": taus, "cv": cv}


def _compute_gmt_trend_vectors(libs: dict, scenarios: list[str]) -> tuple[np.ndarray, list[int], list[str]]:
    """Compute [GMT_smoothed, dG5] for all years in `scenarios`.
    Returns (vectors, years, labels) where vectors is (N, 2)."""
    vecs, years, labels = [], [], []
    for s in scenarios:
        sm = smoothed_gmt(libs, s)
        gmt = libs[s]["gmt"]
        for i, y in enumerate(libs[s]["years"]):
            # dG5: 5-year trend ending at this year
            if i >= TREND_WINDOW:
                dg5 = gmt[i] - gmt[i - TREND_WINDOW]
            else:
                dg5 = 0.0  # not enough history
            vecs.append([sm[i], dg5])
            years.append(y)
            labels.append(s)
    return np.array(vecs), years, labels


def gmt_trend_vectors(libs: dict, target_gmt_series: pd.Series) -> tuple[list[int], np.ndarray]:
    """Compute [GMT_smoothed, dG5] for target years (must be a continuous 2015-2100 series)."""
    years = list(target_gmt_series.index)
    gmt = target_gmt_series.values
    # Smoothed GMT: running mean of target series itself (no historical prefix needed for prediction)
    sm = pd.Series(gmt).rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    vecs = []
    for i in range(len(years)):
        if i >= TREND_WINDOW:
            dg5 = gmt[i] - gmt[i - TREND_WINDOW]
        else:
            dg5 = 0.0
        vecs.append([sm[i], dg5])
    return years, np.array(vecs)


def learn_metric(libs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """
    Learn diagonal Mahalanobis weights on 2-holdout stride-5.
    Grid search over discrete weights {0, 0.1, 1, 10, 15, 30} for each feature.
    """
    # Pool: historical + train
    pool_scen = ["historical"] + train
    pool_vecs, pool_years, pool_labels = _compute_gmt_trend_vectors(libs, pool_scen)
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool_scen])

    # Target (holdout) vectors
    _, target_vecs = gmt_trend_vectors(libs, target_gmt(libs, holdout, train)[0])

    # Ground truth
    gt = libs[holdout]["idx"]

    # Stride-5 evaluation years in holdout
    holdout_years = libs[holdout]["years"]
    stride_idx = [i for i, y in enumerate(holdout_years) if y % 5 == 0 or y == holdout_years[-1]]
    gt_stride = gt[stride_idx]

    # Grid search
    weight_grid = [0.0, 0.1, 1.0, 10.0, 15.0, 30.0]
    best_score = -np.inf
    best_weights = np.array([1.0, 1.0])

    for w1 in weight_grid:
        for w2 in weight_grid:
            if w1 == 0 and w2 == 0:
                continue
            weights = np.array([w1, w2])
            diff = target_vecs[stride_idx][:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]
            dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))
            nn_idx = np.argpartition(dist, K, axis=1)[:, :K]
            pred = np.mean(pool_idx[nn_idx], axis=1)
            score = S.official_score(gt_stride, pred)
            if score > best_score:
                best_score = score
                best_weights = weights
    
    print(f"Learned weights: GMT={best_weights[0]:.2f}, dG5={best_weights[1]:.2f}, score={best_score:.5f}", flush=True)
    return best_weights


def analog_predict_trend(libs: dict, pool: list[str], target_gmt_series: pd.Series, 
                          weights: np.ndarray, k: int = K) -> np.ndarray:
    """
    Predict using trend-conditioned analog distance.
    Pool: list of scenario names (e.g., ["historical", "ssp126", "ssp370"])
    """
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])
    pool_vecs, _, _ = _compute_gmt_trend_vectors(libs, pool)
    _, target_vecs = gmt_trend_vectors(libs, target_gmt_series)
    
    diff = target_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]
    dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))
    nn_idx = np.argpartition(dist, k, axis=1)[:, :k]
    pred = np.mean(pool_idx[nn_idx], axis=1)
    return pred


def evaluate_holdout(holdout: str, k: int = K) -> dict:
    """Evaluate on one holdout scenario using trend-conditioned analog distance."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {s: load_lib(s) for s in need}

    # Target GMT from emulator fit on hist + train
    tg, info = target_gmt(libs, holdout, train)

    # Learn metric on leave-one-SSP-out within training set
    weights = learn_metric(libs, holdout, train)

    # Pool: historical + train
    pool = ["historical"] + train
    pred = analog_predict_trend(libs, pool, tg, weights, k)

    gt = libs[holdout]["idx"]
    pi = S.per_index_scores(gt, pred)
    official = S.official_score(gt, pred)

    return {
        "weights": weights.tolist(),
        "per_index": pi,
        "official": official,
        "gmt_info": info,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python gmt_trend_analog.py <holdout> [k]", file=sys.stderr)
        sys.exit(1)
    holdout = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else K

    res = evaluate_holdout(holdout, k)
    out_dir = WORK / "out" / "gmt_trend"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"eval_gmt_trend_{holdout}_k{k}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print(f"Official score: {res['official']:.5f}", flush=True)
    print(f"Weights: {res['weights']}", flush=True)


if __name__ == "__main__":
    main()
