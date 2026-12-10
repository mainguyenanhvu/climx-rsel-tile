"""Warming-level analog emulator, evaluated on held-out training scenarios.

Emulator (daily-field generator): for target year y with forced GMT g(y), realization r (r=1..K)
is the true daily tas/tasmax/tasmin/pr record of the r-th nearest training year, where nearness is
|smoothed GMT(training year) - g(y)|. Indices of each realization are the official indices of
that year's daily fields (index library, computed by index_lib.py with the official code), and the
submitted value is their unweighted mean across the K realizations (rule: the only allowed
operation on computed indices).

Usage: python analog.py eval <holdout> | python analog.py floor <holdout>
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
    beta = G.fit(df, gm, train, taus)
    pred = G.predict(df, target, beta, taus)
    return pred, {"taus": taus, "cv_rmse": cv, "beta": beta.tolist()}


def analog_predict(libs: dict, pool: list[str], tg: pd.Series, k: int) -> np.ndarray:
    """Mean of the official indices of the K nearest-warming-level pool years for each target year."""
    p_idx = np.concatenate([libs[s]["idx"] for s in pool])
    p_lvl = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    out = np.empty((len(tg),) + p_idx.shape[1:], dtype=np.float32)
    for t, g in enumerate(tg.to_numpy()):
        nn = np.argsort(np.abs(p_lvl - g), kind="stable")[:k]
        out[t] = p_idx[nn].mean(axis=0)
    return out


def pattern_slopes(libs: dict, pool: list[str]) -> np.ndarray:
    """Per-cell OLS slopes of annual means on smoothed GMT over the pool years:
    tas, tasmax, tasmin [K/K] and log annual-mean pr [1/K]. Returns float32 (4, 192, 288)."""
    lvl = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    means = np.concatenate([libs[s]["mean"] for s in pool]).astype(np.float64)
    means[:, 3] = np.log(np.maximum(means[:, 3], 1e-12))
    x = lvl - lvl.mean()
    y = means - means.mean(axis=0)
    return (np.tensordot(x, y, axes=(0, 0)) / (x ** 2).sum()).astype(np.float32)


def analog_plan(libs: dict, pool: list[str], tg: pd.Series, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Task table for gen_shift.py: rows [t, target_year, pool_scen_id, pool_year] and deltas."""
    sid = np.concatenate([np.full(len(libs[s]["years"]), i) for i, s in enumerate(pool)])
    yrs = np.concatenate([libs[s]["years"] for s in pool])
    lvl = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    rows, deltas = [], []
    for t, (ty, g) in enumerate(zip(tg.index, tg.to_numpy())):
        for j in np.argsort(np.abs(lvl - g), kind="stable")[:k]:
            rows.append([t, ty, sid[j], yrs[j]])
            deltas.append(g - lvl[j])
    return np.array(rows, dtype=np.int64), np.array(deltas)


def main() -> None:
    mode, holdout = sys.argv[1], sys.argv[2]
    if mode == "predict":  # python analog.py predict ssp245 <pool: ssp|ssp+hist> <k>
        pool_name, k = sys.argv[3], int(sys.argv[4])
        libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
        tg, info = target_gmt(libs, "ssp245", TRAIN_SSPS)
        pool = TRAIN_SSPS if pool_name == "ssp" else ["historical"] + TRAIN_SSPS
        pred = analog_predict(libs, pool, tg, k)
        out = DERIVED / f"pred_ssp245_analog_{pool_name}_k{k}.npy"
        np.save(out, pred)
        info["target_gmt"] = tg.round(4).to_dict()
        (DERIVED / f"pred_ssp245_analog_{pool_name}_k{k}.json").write_text(json.dumps(info, indent=1, default=float))
        print("wrote", out, pred.shape, "gmt 2015/2050/2100:", tg.loc[[2015, 2050, 2100]].round(3).tolist())
        return
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] if mode == "floor" else ["historical"] + TRAIN_SSPS
    libs = {s: load_lib(s) for s in need}
    gt = libs[holdout]["idx"]
    res = {}
    if mode == "floor":
        clim = libs["historical"]["idx"][-30:].mean(axis=0)  # 1985-2014 per-cell index climatology
        pred = np.broadcast_to(clim, gt.shape).astype(np.float32)
        res["floor_hist_clim"] = S.per_index_scores(gt, pred)
        res["floor_hist_clim_official"] = S.official_score(gt, pred)
        smp = pd.read_parquet(DATA / "kaggle" / "sample_submission.parquet")[INDEX_COLS].to_numpy(np.float32)
        smp = smp.reshape(86, 192, 288, 15).transpose(0, 3, 1, 2)
        res["floor_sample_submission"] = S.per_index_scores(gt, smp)
        res["floor_sample_submission_official"] = S.official_score(gt, smp)
    else:
        tg, info = target_gmt(libs, holdout, train)
        obs = pd.Series(libs[holdout]["gmt"], index=libs[holdout]["years"])
        info["gmt_rmse_vs_obs_annual"] = float(np.sqrt(np.mean((tg - obs) ** 2)))
        res["gmt"] = info
        for pool_name, pool in [("ssp", train), ("ssp+hist", ["historical"] + train)]:
            for k in [5, 10, 20, 30, 45, 60, 90]:
                pred = analog_predict(libs, pool, tg, k)
                pi = S.per_index_scores(gt, pred)
                res[f"{pool_name}_k{k}"] = pi
                print(pool_name, k, round(float(np.nanmean(list(pi.values()))), 5), flush=True)
        # oracle warming level (true smoothed GMT of the holdout) isolates GMT-emulator error
        tg_or = pd.Series(smoothed_gmt(libs, holdout), index=libs[holdout]["years"])
        for k in [20, 45]:
            pi = S.per_index_scores(gt, analog_predict(libs, ["historical"] + train, tg_or, k))
            res[f"oracle_ssp+hist_k{k}"] = pi
            print("oracle", k, round(float(np.nanmean(list(pi.values()))), 5), flush=True)
    out = DERIVED / f"eval_{mode}_{holdout}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    rows = {k: v for k, v in res.items() if isinstance(v, dict) and set(INDEX_COLS) <= set(v)}
    tab = pd.DataFrame(rows).T[INDEX_COLS]
    tab["mean"] = tab.mean(axis=1)
    tab.to_csv(DERIVED / f"eval_{mode}_{holdout}.csv", float_format="%.4f")
    print(tab["mean"].sort_values().to_string())


if __name__ == "__main__":
    main()
