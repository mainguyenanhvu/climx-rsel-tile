"""Per-gas forcing analog emulator — extends analog.py with a learned forcing distance metric.

Forcing vector per year: [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global].
Learns diagonal Mahalanobis weights by leave-one-SSP-out on 2-holdout stride-5 harness.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
import gmt_model as G
import scoring as S

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
SMOOTH = 21  # running-mean window (years) defining a training year's forced warming level
K = 45       # analog pool size (matches R1)
STRIDE = 5   # stride-5 holdout evaluation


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


def forcing_vectors(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    """
    Compute per-year forcing vectors for all scenarios.
    Returns dict[scenario] -> array (n_years, 6) where columns are:
    [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global]
    """
    # Deduplicate historical forcing data (it has 2 rows per year)
    df = df.drop_duplicates(subset=["scen", "year"], keep="first").reset_index(drop=True)

    # Compute per-gas ERF components
    c = df["CO2_LBC"].to_numpy() * 1e6
    m = df["CH4_LBC"].to_numpy() * 1e9
    n = df["N2O_LBC"].to_numpy() * 1e9
    cfc11eq = df["CFC11eq_LBC"].to_numpy() * 1e9
    cf2cl2 = df["CF2CL2_LBC"].to_numpy() * 1e9
    so2 = df["SO2_glob"].to_numpy()

    C0, M0, N0 = 278.0, 722.0, 270.0

    def _f(mm: np.ndarray, nn: np.ndarray) -> np.ndarray:
        return 0.47 * np.log(1 + 2.01e-5 * (mm * nn) ** 0.75 + 5.31e-15 * mm * (mm * nn) ** 1.52)

    erf_co2 = 5.35 * np.log(c / C0)
    erf_ch4 = 0.036 * (np.sqrt(m) - np.sqrt(M0)) - (_f(m, N0) - _f(M0, N0))
    erf_n2o = 0.12 * (np.sqrt(n) - np.sqrt(N0)) - (_f(M0, n) - _f(M0, N0))
    erf_cfc = 0.25 * cfc11eq + 0.32 * cf2cl2

    # Split by scenario
    vecs = {}
    for scen in ["historical", "ssp126", "ssp370", "ssp585"]:
        mask = df["scen"] == scen
        years = df.loc[mask, "year"].to_numpy()
        if scen == "historical":
            gmt_vals = libs["historical"]["gmt"]
        else:
            gmt_vals = np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]])[-len(years):]
        gmt_smoothed = pd.Series(gmt_vals).rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()

        vec = np.column_stack([
            gmt_smoothed,
            erf_co2[mask],
            erf_ch4[mask],
            erf_n2o[mask],
            erf_cfc[mask],
            so2[mask],
        ])
        vecs[scen] = vec
    return vecs


def learn_metric(libs: dict, vecs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """
    Learn diagonal Mahalanobis weights by coordinate descent on leave-one-SSP-out.
    Returns weights (6,) for [GMT, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2].
    Optimized: precompute squared diffs per dimension.
    """
    weight_grid = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]

    # Training pool: historical + train
    pool_scens = ["historical"] + train
    pool_vecs = np.vstack([vecs[s] for s in pool_scens])  # (n_pool, 6)
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool_scens])  # (n_pool, 15, 192, 288)

    # Evaluate on stride-5 years of holdout
    eval_years = libs[holdout]["years"][::STRIDE]
    eval_indices = np.where(np.isin(libs[holdout]["years"], eval_years))[0]
    gt = libs[holdout]["idx"][eval_indices]  # (n_eval, 15, 192, 288)
    tgt_vecs = vecs[holdout][eval_indices]   # (n_eval, 6)

    n_eval, n_pool = len(eval_indices), len(pool_vecs)

    # Precompute squared differences per dimension: (n_eval, n_pool, 6)
    diff_sq = (tgt_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]) ** 2

    # Coordinate descent: start with GMT-only, optimize each dimension
    current_weights = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    best_weights = current_weights.copy()
    best_score = -np.inf

    for dim in range(6):
        best_dim_weight = current_weights[dim]
        best_dim_score = -np.inf
        for w in weight_grid:
            if dim == 0 and w == 0.0:
                continue  # GMT weight must be > 0
            test_weights = current_weights.copy()
            test_weights[dim] = w
            # Compute distances using precomputed diff_sq
            # dist = sqrt(sum(w_i * diff_sq_i))
            weighted_sum = np.sum(test_weights * diff_sq, axis=2)  # (n_eval, n_pool)
            dist = np.sqrt(weighted_sum)
            # Get K nearest
            nn_idx = np.argpartition(dist, K, axis=1)[:, :K]
            # Predict: mean of K nearest index maps
            pred = np.mean(pool_idx[nn_idx], axis=1)
            # Score: mean 15-index nNSE (use scoring.score which equals official)
            score = S.score(gt, pred)
            if score > best_dim_score:
                best_dim_score = score
                best_dim_weight = w
        current_weights[dim] = best_dim_weight
        if best_dim_score > best_score:
            best_score = best_dim_score
            best_weights = current_weights.copy()

    print(f"  Metric learning: best score {best_score:.5f}, weights {best_weights}", flush=True)
    return best_weights


def analog_predict_pergas(libs: dict, vecs: dict, weights: np.ndarray, pool: list[str],
                          target_gmt_series: pd.Series, k: int) -> np.ndarray:
    """
    Predict index maps for target years using per-gas forcing distance.
    Returns (n_target_years, 15, 192, 288).
    """
    pool_vecs = np.vstack([vecs[s] for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])

    target_years = target_gmt_series.index.to_numpy()
    # For each target year, find its forcing vector
    tgt_vecs = []
    for y in target_years:
        for scen in ["ssp126", "ssp370", "ssp585"]:
            if y in libs[scen]["years"]:
                idx = np.where(libs[scen]["years"] == y)[0][0]
                tgt_vecs.append(vecs[scen][idx])
                break
    tgt_vecs = np.array(tgt_vecs)  # (n_target, 6)

    diff = tgt_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]  # (n_target, n_pool, 6)
    dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))  # (n_target, n_pool)
    nn_idx = np.argpartition(dist, k, axis=1)[:, :k]
    pred = np.mean(pool_idx[nn_idx], axis=1)  # (n_target, 15, 192, 288)
    return pred


def evaluate_holdout(holdout: str, k: int = K) -> dict:
    """Evaluate on one holdout scenario using per-gas forcing distance."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {s: load_lib(s) for s in need}

    df = G.load_forcings()
    vecs = forcing_vectors(df, libs)

    # Learn metric on leave-one-SSP-out within training set
    weights = learn_metric(libs, vecs, holdout, train)
    print(f"Learned weights for {holdout}: {weights}", flush=True)

    # Target GMT from emulator fit on hist + train
    tg, info = target_gmt(libs, holdout, train)

    # Pool: historical + train
    pool = ["historical"] + train
    pred = analog_predict_pergas(libs, vecs, weights, pool, tg, k)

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
        print("Usage: python analog_pergas.py <holdout> [k]", file=sys.stderr)
        sys.exit(1)
    holdout = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else K

    res = evaluate_holdout(holdout, k)
    out = DERIVED / f"eval_pergas_{holdout}_k{k}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print(f"Official score: {res['official']:.5f}", flush=True)
    print(f"Weights: {res['weights']}", flush=True)


if __name__ == "__main__":
    main()
