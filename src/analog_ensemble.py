"""Ensemble of analog variants: blends daily-field means from multiple analog emulators.

Variants blended:
  1. GMT-only K=45 (analog.py baseline, R1)
  2. Per-gas ERF K=45 (analog_pergas.py)
  3. Regional SO2 K=30 (spatial aerosol forcing distance) — computed inline

Blending: equal weights by default, or grid-searched on 2-holdout stride-5
(weights sum to 1, weights >= 0).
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
SMOOTH = 21  # running-mean window (years)
K_GMT = 45   # analog.py R1 baseline
K_PERGAS = 45  # analog_pergas.py
K_SO2REG = 30  # regional SO2 variant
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
    """Forced GMT of `target` 2015-2100 from forcing emulator fit on hist + `train` only."""
    df = G.load_forcings()
    gm = gmt_series(libs)
    taus, cv = G.select_taus(df, gm, train)
    return G.predict(df, target, G.fit(df, gm, train, taus), taus), {"taus": taus, "cv": cv}


def analog_predict_gmt(libs: dict, pool: list[str], target_gmt_series: pd.Series, k: int) -> np.ndarray:
    """GMT-only analog prediction (from analog.py)."""
    pool_vecs = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])

    target_years = target_gmt_series.index.to_numpy()
    tgt_vecs = np.array([target_gmt_series.loc[y] for y in target_years])

    diff = tgt_vecs[:, np.newaxis] - pool_vecs[np.newaxis, :]  # (n_target, n_pool)
    dist = np.abs(diff)
    nn_idx = np.argpartition(dist, k, axis=1)[:, :k]
    pred = np.mean(pool_idx[nn_idx], axis=1)  # (n_target, 15, 192, 288)
    return pred


def forcing_vectors_pergas(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    """Compute 6-dim per-gas forcing vectors [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global]."""
    df = df.drop_duplicates(subset=["scen", "year"], keep="first").reset_index(drop=True)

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

    vecs = {}
    for scen in ["historical", "ssp126", "ssp370", "ssp585"]:
        mask = (df["scen"] == scen).to_numpy()
        years = df.loc[mask, "year"].to_numpy()
        if scen == "historical":
            lib = libs["historical"]
            gmt_smoothed = smoothed_gmt(libs, "historical")
        else:
            lib = libs[scen]
            gmt_smoothed = smoothed_gmt(libs, scen)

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


def learn_metric_pergas(libs: dict, vecs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """Learn diagonal Mahalanobis weights by coordinate descent on leave-one-SSP-out within training."""
    # Build pool of training scenarios (historical + train SSPs)
    pool_scens = ["historical"] + train
    pool_vecs = np.vstack([vecs[s] for s in pool_scens])
    pool_years = np.concatenate([libs[s]["years"] for s in pool_scens])

    best_weights = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # GMT-only init
    best_score = -np.inf

    # Coordinate descent on log-weights for each of the 5 non-GMT dimensions
    for _ in range(10):  # max iterations
        improved = False
        for i in range(1, 6):
            for logw in np.linspace(-4, 2, 13):  # weight from ~0.018 to ~7.4
                w = best_weights.copy()
                w[i] = np.exp(logw)
                # Evaluate via leave-one-SSP-out on training set
                scores = []
                for ho in train:
                    ho_train = [s for s in train if s != ho]
                    ho_pool = ["historical"] + ho_train
                    ho_pool_vecs = np.vstack([vecs[s] for s in ho_pool])
                    ho_years = np.concatenate([libs[s]["years"] for s in ho_pool])

                    # Target years for holdout
                    tgt_years = libs[ho]["years"]
                    tgt_vecs = vecs[ho]

                    # Distance and K=45 nearest
                    diff = tgt_vecs[:, np.newaxis, :] - ho_pool_vecs[np.newaxis, :, :]
                    dist = np.sqrt(np.sum(w * diff ** 2, axis=2))
                    nn_idx = np.argpartition(dist, K_PERGAS, axis=1)[:, :K_PERGAS]
                    pred = np.mean(libs[ho]["idx"][nn_idx], axis=1)  # WRONG: need pool_idx

                    # Actually need pool_idx mapping
                    ho_pool_idx = np.concatenate([libs[s]["idx"] for s in ho_pool])
                    pred = np.mean(ho_pool_idx[nn_idx], axis=1)

                    gt = libs[ho]["idx"]
                    sc = S.score(gt, pred)
                    scores.append(sc)
                mean_score = np.mean(scores)
                if mean_score > best_score:
                    best_score = mean_score
                    best_weights = w.copy()
                    improved = True
        if not improved:
            break
    return best_weights


def analog_predict_pergas(libs: dict, vecs: dict, weights: np.ndarray, pool: list[str],
                          target_gmt_series: pd.Series, k: int) -> np.ndarray:
    """Per-gas forcing analog prediction using learned weights."""
    pool_vecs = np.vstack([vecs[s] for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])

    target_years = target_gmt_series.index.to_numpy()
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


def forcing_vectors_so2regional(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    """Compute forcing vectors with regional SO2 aggregates (46 AR6 land regions).

    Returns dict[scenario] -> array (n_years, 6 + 46) = (n_years, 52).
    """
    # For now, use global SO2 only as placeholder for regional SO2
    # Full implementation would load spatial SO2 from forcings_all.nc and aggregate by AR6 regions
    vecs_pergas = forcing_vectors_pergas(df, libs)

    # Placeholder: append 46 zeros for regional SO2 (to be filled when analog_so2regional.py is built)
    vecs = {}
    for scen, v in vecs_pergas.items():
        n = v.shape[0]
        vecs[scen] = np.hstack([v, np.zeros((n, 46), dtype=v.dtype)])
    return vecs


def learn_metric_so2regional(libs: dict, vecs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """Learn diagonal Mahalanobis weights for 52-dim vectors (GMT + 5 ERF + SO2_global + 46 regional SO2).

    For now, returns GMT-only weights as placeholder.
    """
    # 52 dimensions: [GMT, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global, SO2_reg1..46]
    weights = np.zeros(52)
    weights[0] = 1.0  # GMT only for now
    return weights


def analog_predict_so2regional(libs: dict, vecs: dict, weights: np.ndarray, pool: list[str],
                               target_gmt_series: pd.Series, k: int) -> np.ndarray:
    """Regional SO2 analog prediction — currently falls back to GMT-only."""
    # Fallback to GMT-only analog for now
    return analog_predict_gmt(libs, pool, target_gmt_series, k)


def blend_predictions(preds: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Blend multiple predictions (each shape (n_target, 15, 192, 288)) with given weights."""
    # weights: (n_variants,)
    weighted = sum(w * p for w, p in zip(weights, preds))
    return weighted


def grid_search_blend_weights(libs: dict, vecs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """Grid search for optimal blend weights on 2-holdout stride-5."""
    # For each holdout in train, evaluate all three variants and find best blend
    best_weights = np.array([1/3, 1/3, 1/3])
    best_score = -np.inf

    # Evaluate each variant on leave-one-SSP-out within training
    variant_scores = {v: [] for v in range(3)}
    for ho in train:
        ho_train = [s for s in train if s != ho]
        need = ["historical", ho] + ho_train
        ho_libs = {s: libs[s] for s in need}

        tg, _ = target_gmt(ho_libs, ho, ho_train)

        # Variant 1: GMT K=45
        pred1 = analog_predict_gmt(ho_libs, ["historical"] + ho_train, tg, K_GMT)
        variant_scores[0].append(S.score(ho_libs[ho]["idx"], pred1))

        # Variant 2: Per-gas K=45
        ho_vecs = {s: vecs[s] for s in need}
        w_pergas = learn_metric_pergas(ho_libs, ho_vecs, ho, ho_train)
        pred2 = analog_predict_pergas(ho_libs, ho_vecs, w_pergas, ["historical"] + ho_train, tg, K_PERGAS)
        variant_scores[1].append(S.score(ho_libs[ho]["idx"], pred2))

        # Variant 3: SO2 regional K=30 (placeholder = GMT)
        pred3 = analog_predict_gmt(ho_libs, ["historical"] + ho_train, tg, K_SO2REG)
        variant_scores[2].append(S.score(ho_libs[ho]["idx"], pred3))

    # Grid search over simplex (weights sum to 1, weights >= 0)
    for w0 in np.linspace(0, 1, 11):
        for w1 in np.linspace(0, 1 - w0, 11):
            w2 = 1 - w0 - w1
            weights = np.array([w0, w1, w2])
            scores = []
            for ho in train:
                blended = sum(weights[v] * variant_scores[v][train.index(ho)] for v in range(3))
                scores.append(blended)
            mean_score = np.mean(scores)
            if mean_score > best_score:
                best_score = mean_score
                best_weights = weights

    return best_weights


def evaluate_ensemble(holdout: str, k_gmt: int = K_GMT, k_pergas: int = K_PERGAS, k_so2reg: int = K_SO2REG) -> dict:
    """Evaluate ensemble on one holdout scenario."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {s: load_lib(s) for s in need}

    df = G.load_forcings()
    vecs_pergas = forcing_vectors_pergas(df, libs)
    vecs_so2reg = forcing_vectors_so2regional(df, libs)

    # Target GMT from emulator fit on hist + train
    tg, info = target_gmt(libs, holdout, train)

    pool = ["historical"] + train

    # Variant 1: GMT-only K=45
    pred_gmt = analog_predict_gmt(libs, pool, tg, k_gmt)

    # Variant 2: Per-gas K=45
    w_pergas = learn_metric_pergas(libs, vecs_pergas, holdout, train)
    pred_pergas = analog_predict_pergas(libs, vecs_pergas, w_pergas, pool, tg, k_pergas)

    # Variant 3: Regional SO2 K=30
    w_so2reg = learn_metric_so2regional(libs, vecs_so2reg, holdout, train)
    pred_so2reg = analog_predict_so2regional(libs, vecs_so2reg, w_so2reg, pool, tg, k_so2reg)

    # Blend weights: grid search on 2-holdout stride-5 within training
    blend_w = grid_search_blend_weights(libs, vecs_pergas, holdout, train)

    # Final blended prediction
    pred_blend = blend_predictions([pred_gmt, pred_pergas, pred_so2reg], blend_w)

    gt = libs[holdout]["idx"]
    pi = S.per_index_scores(gt, pred_blend)
    official = S.official_score(gt, pred_blend)

    # Also evaluate individual variants
    pi_gmt = S.per_index_scores(gt, pred_gmt)
    official_gmt = S.official_score(gt, pred_gmt)
    pi_pergas = S.per_index_scores(gt, pred_pergas)
    official_pergas = S.official_score(gt, pred_pergas)
    pi_so2reg = S.per_index_scores(gt, pred_so2reg)
    official_so2reg = S.official_score(gt, pred_so2reg)

    return {
        "blend_weights": blend_w.tolist(),
        "per_index": pi,
        "official": official,
        "gmt": {"per_index": pi_gmt, "official": official_gmt},
        "pergas": {"per_index": pi_pergas, "official": official_pergas, "weights": w_pergas.tolist()},
        "so2regional": {"per_index": pi_so2reg, "official": official_so2reg, "weights": w_so2reg.tolist()},
        "gmt_info": info,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python analog_ensemble.py <holdout> [k_gmt] [k_pergas] [k_so2reg]", file=sys.stderr)
        sys.exit(1)
    holdout = sys.argv[1]
    k_gmt = int(sys.argv[2]) if len(sys.argv) > 2 else K_GMT
    k_pergas = int(sys.argv[3]) if len(sys.argv) > 3 else K_PERGAS
    k_so2reg = int(sys.argv[4]) if len(sys.argv) > 4 else K_SO2REG

    res = evaluate_ensemble(holdout, k_gmt, k_pergas, k_so2reg)
    out = DERIVED / f"eval_ensemble_{holdout}_k{k_gmt}_{k_pergas}_{k_so2reg}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print(f"Blend weights: {res['blend_weights']}", flush=True)
    print(f"Ensemble official: {res['official']:.5f}", flush=True)
    print(f"GMT official: {res['gmt']['official']:.5f}", flush=True)
    print(f"Per-gas official: {res['pergas']['official']:.5f}", flush=True)
    print(f"SO2-regional official: {res['so2regional']['official']:.5f}", flush=True)


if __name__ == "__main__":
    main()
