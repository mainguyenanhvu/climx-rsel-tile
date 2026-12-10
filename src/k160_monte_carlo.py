"""K=160 Monte Carlo Analog Emulator (CX-k160-monte-carlo).

Extends the R1 GMT-only analog carrier (analog.py) to K=160 using the full
historical + 3 training SSP pool (615 years). The 1/K law (brief GAP axis b)
shows K30 -> K45 gained +0.00499. Extrapolating c = 0.449 from the graded
K30/K45 pair, K45 -> K160 is worth +0.0072 if the law holds and the wider
pool adds no level bias.

Usage:
  python k160_monte_carlo.py eval <holdout: ssp126|ssp370|ssp585> [--k K]
  python k160_monte_carlo.py 2holdout [--k K]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
import gmt_model as G
import scoring as S

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
SMOOTH = 21  # running-mean window (years) defining a training year's forced warming level
K_DEFAULT = 160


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


def analog_predict(libs: dict, pool: list[str], target_gmt_series: pd.Series, k: int) -> np.ndarray:
    """GMT-only analog prediction: average indices of K nearest pool years by |GMT_target - GMT_pool|.

    Parameters
    ----------
    libs : dict
        Loaded index libraries for all scenarios.
    pool : list[str]
        List of scenario names to use as analog pool.
    target_gmt_series : pd.Series
        Forced GMT for target years (index = years 2015-2100).
    k : int
        Number of nearest analogs to average.

    Returns
    -------
    np.ndarray
        Predicted indices of shape (n_target, 15, 192, 288), float32.
    """
    # Build pooled GMT vectors and index arrays
    pool_vecs = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])

    target_years = target_gmt_series.index.to_numpy()
    tgt_vecs = np.array([target_gmt_series.loc[y] for y in target_years])

    # Absolute distance in forced GMT space
    diff = tgt_vecs[:, np.newaxis] - pool_vecs[np.newaxis, :]  # (n_target, n_pool)
    dist = np.abs(diff)

    # Select K nearest for each target year
    nn_idx = np.argpartition(dist, k, axis=1)[:, :k]
    # Sort the K nearest by distance for stability
    nn_idx = np.array([row[np.argsort(dist[i, row])] for i, row in enumerate(nn_idx)])

    # Average the K nearest index arrays
    pred = np.mean(pool_idx[nn_idx], axis=1).astype(np.float32)  # (n_target, 15, 192, 288)
    return pred


def predict_holdout(holdout: str, k: int = K_DEFAULT) -> tuple[float, dict[str, float], dict]:
    """Evaluate K=160 analog emulator on a holdout scenario."""
    scens = ["historical"] + TRAIN_SSPS
    libs = {s: load_lib(s) for s in scens}
    train_scens = [s for s in TRAIN_SSPS if s != holdout]

    # Target forced GMT
    tgmt_series, info = target_gmt(libs, holdout, train_scens)

    # Full pool: historical + all training SSPs
    pool = ["historical"] + train_scens

    # Predict
    pred_idx = analog_predict(libs, pool, tgmt_series, k)

    # Score against ground truth
    gt_idx = libs[holdout]["idx"]
    per_index = S.per_index_scores(gt_idx, pred_idx)
    mean_score = S.score(gt_idx, pred_idx)

    return mean_score, per_index, info


def evaluate_2holdout(k: int = K_DEFAULT) -> dict:
    """Evaluate on both ssp126 and ssp370 holdouts (2-holdout)."""
    s126_score, s126_per, s126_info = predict_holdout("ssp126", k)
    s370_score, s370_per, s370_info = predict_holdout("ssp370", k)
    mean2 = (s126_score + s370_score) / 2.0

    summary = {
        "k": k,
        "pool": "historical + ssp126 + ssp370 + ssp585 (minus holdout)",
        "ssp126": {"mean_nNSE": s126_score, "per_index": s126_per, "gmt_info": s126_info},
        "ssp370": {"mean_nNSE": s370_score, "per_index": s370_per, "gmt_info": s370_info},
        "2holdout_mean_nNSE": mean2,
    }
    return summary


def main():
    if len(sys.argv) < 2:
        print("Usage: python k160_monte_carlo.py [eval <holdout> | 2holdout] [--k K]")
        sys.exit(1)

    cmd = sys.argv[1]
    k = K_DEFAULT
    if "--k" in sys.argv:
        k = int(sys.argv[sys.argv.index("--k") + 1])

    if cmd == "eval":
        holdout = sys.argv[2] if len(sys.argv) > 2 else "ssp126"
        score, per_idx, info = predict_holdout(holdout, k)
        print(f"Holdout {holdout} K={k} mean nNSE: {score:.5f}")
        for col, val in per_idx.items():
            print(f"  {col:8s}: {val:.5f}")
    elif cmd == "2holdout":
        summary = evaluate_2holdout(k)
        out = DERIVED / f"eval_k160_2holdout_k{k}.json"
        out.write_text(json.dumps(summary, indent=1, default=float))
        print(f"Results written to {out}", flush=True)
        print(f"K={k} 2-Holdout Mean nNSE: {summary['2holdout_mean_nNSE']:.5f} (ssp126: {summary['ssp126']['mean_nNSE']:.5f}, ssp370: {summary['ssp370']['mean_nNSE']:.5f})")
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
