"""CX-v6-on-r1-gmt: Public v6 forcing vectors on R1's GMT trajectory.

Re-implements the public v6 6-dim forcing vector [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O,
ERF_CFC11eq, SO2_global] with fixed Myhre constants, but uses R1's superior GMT trajectory
(from gmt_model.py linear kernel) for the GMT_smoothed component. Learns Mahalanobis diagonal
weights on 2-holdout stride-5. K=45 pool (historical + 2 train SSPs). Composes with GSL floor
+ splitpr K135 from R1.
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

# Myhre et al. 1998 constants (public v6 "fixed" mode)
C0, M0, N0 = 278.0, 722.0, 270.0  # pre-industrial ppm, ppb, ppb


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
    """Forced GMT of `target` 2015-2100 from R1's gmt_model.py linear kernel fit on hist + `train` only."""
    df = G.load_forcings()
    gm = gmt_series(libs)
    taus, cv = G.select_taus(df, gm, train)
    return G.predict(df, target, G.fit(df, gm, train, taus), taus), {"taus": taus, "cv": cv}


def forcing_vectors_fixed(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    """
    Compute per-year forcing vectors for all scenarios using FIXED Myhre constants (public v6).
    6 columns: [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC11eq, SO2_global]
    Only computes for scenarios present in libs.
    """
    # Deduplicate historical forcing data (it has 2 rows per year)
    df = df.drop_duplicates(subset=["scen", "year"], keep="first").reset_index(drop=True)

    # Compute per-gas ERF components with FIXED Myhre constants
    c = df["CO2_LBC"].to_numpy() * 1e6
    m = df["CH4_LBC"].to_numpy() * 1e9
    n = df["N2O_LBC"].to_numpy() * 1e9
    cfc11eq = df["CFC11eq_LBC"].to_numpy() * 1e9
    cf2cl2 = df["CF2CL2_LBC"].to_numpy() * 1e9
    so2_glob = df["SO2_glob"].to_numpy() / 1e9

    erf_co2 = 5.35 * np.log(c / C0)
    erf_ch4 = 0.036 * (np.sqrt(m) - np.sqrt(M0))
    erf_n2o = 0.12 * (np.sqrt(n) - np.sqrt(N0))
    erf_cfc = 0.25 * cfc11eq + 0.32 * cf2cl2

    # Split by scenario - only for scenarios in libs
    vecs = {}
    all_scenarios = ["historical"] + TRAIN_SSPS + ["ssp245"]
    for scen in all_scenarios:
        if scen not in libs:
            continue
        mask = df["scen"] == scen
        years = df.loc[mask, "year"].to_numpy()
        if len(years) == 0:
            continue
        if scen == "historical":
            gmt_vals = libs["historical"]["gmt"]
        else:
            gmt_vals = np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]])[-len(years):]
        gmt_smoothed = pd.Series(gmt_vals).rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()

        scen_mask = mask.to_numpy()
        vecs[scen] = np.column_stack([
            gmt_smoothed,
            erf_co2[scen_mask],
            erf_ch4[scen_mask],
            erf_n2o[scen_mask],
            erf_cfc[scen_mask],
            so2_glob[scen_mask]
        ])
    return vecs


def learn_metric(libs: dict, vecs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """
    Learn diagonal Mahalanobis weights on 2-holdout stride-5 within the training set.
    The metric is learned on the training scenarios only (leave-one-SSP-out).
    """
    # Build training pool (historical + train SSPs)
    pool_scenarios = ["historical"] + train
    pool_vecs = np.concatenate([vecs[s] for s in pool_scenarios])
    pool_years = np.concatenate([libs[s]["years"] for s in pool_scenarios])

    # For each training SSP, evaluate on stride-5 holdout years
    all_diffs = []

    for ho in train:
        train_rest = [s for s in train if s != ho]
        # Pool for this fold: historical + train_rest
        fold_pool = ["historical"] + train_rest
        fold_pool_vecs = np.concatenate([vecs[s] for s in fold_pool])
        fold_pool_years = np.concatenate([libs[s]["years"] for s in fold_pool])

        # Target GMT from emulator fit on hist + train_rest
        tg, _ = target_gmt(libs, ho, train_rest)
        tgt_years = tg.index.to_numpy()
        tgt_vecs = []
        for y in tgt_years:
            if y in libs[ho]["years"]:
                idx = np.where(libs[ho]["years"] == y)[0][0]
                tgt_vecs.append(vecs[ho][idx])
        tgt_vecs = np.array(tgt_vecs)

        # Stride-5 holdout
        mask = np.arange(len(tgt_years)) % STRIDE == 0
        if mask.sum() < 2:
            continue

        # For each holdout target year, find analog in fold_pool
        diff = tgt_vecs[mask][:, np.newaxis, :] - fold_pool_vecs[np.newaxis, :, :]  # (n_ho, n_pool, 6)
        all_diffs.append(diff)

    if not all_diffs:
        return np.ones(6)

    # Learn weights by inverse variance of differences across training pairs
    all_diff = np.concatenate(all_diffs, axis=0)  # (N, n_pool, 6)
    # For each dimension, compute mean squared difference across all pairs
    msd = np.mean(all_diff ** 2, axis=(0, 1))
    weights = 1.0 / np.maximum(msd, 1e-8)
    weights = weights / weights.sum() * 6  # normalize to sum to 6 (number of dims)
    return weights


def analog_predict_v6(libs: dict, vecs: dict, weights: np.ndarray,
                      pool: list[str], target_gmt_series: pd.Series, k: int = K) -> np.ndarray:
    """Predict using v6 forcing vectors with learned weights."""
    # Pool vectors
    pool_vecs = np.concatenate([vecs[s] for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])

    target_years = target_gmt_series.index.to_numpy()
    # For each target year, find its forcing vector
    tgt_vecs = []
    for y in target_years:
        for scen in ["ssp126", "ssp370", "ssp585", "ssp245"]:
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
    """Evaluate on one holdout scenario using v6 forcing distance on R1 GMT."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {s: load_lib(s) for s in need}

    df = G.load_forcings()
    vecs = forcing_vectors_fixed(df, libs)

    # Learn metric on leave-one-SSP-out within training set
    weights = learn_metric(libs, vecs, holdout, train)
    print(f"Learned weights for {holdout}: {weights}", flush=True)

    # Target GMT from R1 emulator fit on hist + train
    tg, info = target_gmt(libs, holdout, train)

    # Pool: historical + train
    pool = ["historical"] + train
    pred = analog_predict_v6(libs, vecs, weights, pool, tg, k)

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
        print("Usage: python v6_on_r1_gmt.py <holdout> [k]", file=sys.stderr)
        sys.exit(1)
    holdout = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else K

    res = evaluate_holdout(holdout, k)
    out = DERIVED / f"eval_v6r1gmt_{holdout}_k{k}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print(f"Official score: {res['official']:.5f}", flush=True)
    print(f"Weights: {res['weights']}", flush=True)


if __name__ == "__main__":
    main()
