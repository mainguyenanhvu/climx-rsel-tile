"""Ensemble v6 analog: multi-member sampling with spread rescaling using v6 forcing vectors.

For each target year, sample n_members from the K nearest analogs (weighted by
v6 forcing vector Mahalanobis distance), apply per-member spread rescaling to
daily fields, compute official indices per member, and return their unweighted mean.

This reduces the Monte Carlo 1/K variance cap compliantly (unweighted mean of
M realizations of the same emulator, per competition rules).
"""
from __future__ import annotations
import os

import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from common import (
    DATA,
    DERIVED,
    INDEX_COLS,
    LIB,
    OfficialIndexer,
    SCEN_YEARS,
    annual_index_maps,
    open_daily,
)
import gmt_model as G
import scoring as S

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "derived" / "ensemble_v6"
OUT.mkdir(parents=True, exist_ok=True)

# Quantile grid for QDM (matches fqdm/ensemble_analog)
QGRID = np.array([1.0] + list(range(5, 100, 5)) + [99.0, 100.0])  # 22 levels
NQ = len(QGRID)
TVARS = ["tas", "tasmax", "tasmin"]
WET_MM = 1.0
NLAT, NLON = 192, 288
C = NLAT * NLON

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
SMOOTH = 21

# Myhre et al. 1998 constants (public v6 "fixed" mode)
C0, M0, N0 = 278.0, 722.0, 270.0

# Valid year ranges per scenario file (accounting for prepend=4 needs)
VALID_YEARS = {
    "historical": set(range(1855, 1932)) | set(range(1937, 2014)),
    "ssp126": set(range(2020, 2101)),
    "ssp370": set(range(2020, 2101)),
    "ssp585": set(range(2020, 2101)),
}

_S: dict = {}


def _wet_thr(units: str) -> float:
    if "mm" in units.lower() and "day" in units.lower():
        return 1.0
    return WET_MM * 1e-3 / 86400


def load_lib(scen: str) -> dict:
    years = list(SCEN_YEARS[scen])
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
        return rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    rec = pd.Series(np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]]))
    sm = rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    return sm[-len(libs[scen]["gmt"]):]


def gmt_series(libs: dict) -> dict[str, pd.Series]:
    return {s: pd.Series(libs[s]["gmt"], index=libs[s]["years"]) for s in libs}


def target_gmt(libs: dict, target: str, train: list[str]) -> tuple[pd.Series, dict]:
    df = G.load_forcings()
    gm = gmt_series(libs)
    taus, cv = G.select_taus(df, gm, train)
    return G.predict(df, target, G.fit(df, gm, train, taus), taus), {"taus": taus, "cv": cv}


def forcing_vectors_fixed(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    """Compute per-year forcing vectors for all scenarios using FIXED Myhre constants."""
    df = df.drop_duplicates(subset=["scen", "year"], keep="first").reset_index(drop=True)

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
            gmt_vals = smoothed_gmt(libs, "historical")
        else:
            gmt_vals = smoothed_gmt(libs, scen)

        v = np.column_stack([
            gmt_vals,
            erf_co2[mask],
            erf_ch4[mask],
            erf_n2o[mask],
            erf_cfc[mask],
            so2_glob[mask],
        ])
        vecs[scen] = v
    return vecs


def learn_metric(libs: dict, vecs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """Learn diagonal Mahalanobis weights on leave-one-SSP-out within training set."""
    pool_scenarios = ["historical"] + train
    pool_vecs = np.concatenate([vecs[s] for s in pool_scenarios])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool_scenarios])
    pool_years = np.concatenate([libs[s]["years"] for s in pool_scenarios])

    # For each training SSP, hold it out and learn weights
    weights_list = []
    for ho in train:
        ho_train = [s for s in train if s != ho]
        need = ["historical", ho] + ho_train
        libs_ho = {s: load_lib(s) for s in need}
        df = G.load_forcings()
        vecs_ho = forcing_vectors_fixed(df, libs_ho)

        # Target: holdout scenario
        tg, _ = target_gmt(libs_ho, ho, ho_train)
        tgt_years = tg.index.to_numpy()

        # Pool: historical + ho_train
        pool_scen = ["historical"] + ho_train
        pool_vecs_ho = np.concatenate([vecs_ho[s] for s in pool_scen])
        pool_idx_ho = np.concatenate([libs_ho[s]["idx"] for s in pool_scen])

        # Compute distances for each target year
        diff = vecs_ho[ho][:, np.newaxis, :] - pool_vecs_ho[np.newaxis, :, :]  # (n_tgt, n_pool, 6)
        dist_raw = np.sqrt(np.sum(diff ** 2, axis=2))  # (n_tgt, n_pool) Euclidean

        # Learn weights by grid search on diagonal
        best_w = np.ones(6)
        best_score = -1
        # Grid search on each weight independently (coordinate descent)
        for _ in range(3):  # 3 passes
            for d in range(6):
                best_wd = best_w[d]
                for wd in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
                    w = best_w.copy()
                    w[d] = wd
                    dist_w = np.sqrt(np.sum(w * diff ** 2, axis=2))
                    nn_idx = np.argpartition(dist_w, 45, axis=1)[:, :45]
                    pred = np.mean(pool_idx_ho[nn_idx], axis=1)
                    gt = libs_ho[ho]["idx"]
                    pi = S.per_index_scores(gt, pred)
                    score = np.nanmean(list(pi.values()))
                    if score > best_score:
                        best_score = score
                        best_wd = wd
                best_w[d] = best_wd
        weights_list.append(best_w)
        print(f"  Holdout {ho}: weights={best_w.round(4)}, score={best_score:.5f}", flush=True)

    return np.mean(weights_list, axis=0)


def sample_analogs_v6(libs: dict, pool: list[str], tg: pd.Series, vecs: dict,
                       weights: np.ndarray, K: int, n_members: int, rng: np.random.Generator) -> tuple:
    """Sample n_members analogs per target year from K nearest by v6 forcing distance."""
    pool_vecs = np.concatenate([vecs[s] for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])
    pool_years = np.concatenate([libs[s]["years"] for s in pool])
    pool_scen = np.concatenate([np.full(len(libs[s]["years"]), i) for i, s in enumerate(pool)])

    target_years = tg.index.to_numpy()
    tgt_vecs = []
    for y in target_years:
        for scen in ["ssp126", "ssp370", "ssp585", "ssp245"]:
            if y in libs[scen]["years"]:
                idx = np.where(libs[scen]["years"] == y)[0][0]
                tgt_vecs.append(vecs[scen][idx])
                break
    tgt_vecs = np.array(tgt_vecs)  # (n_target, 6)

    diff = tgt_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]  # (n_tgt, n_pool, 6)
    dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))  # (n_tgt, n_pool)

    member_rows = []
    member_deltas = []

    for t in range(len(target_years)):
        nn_idx = np.argpartition(dist[t], K)[:K]
        nn_dists = dist[t, nn_idx]
        w = 1.0 / (nn_dists + 1e-6)
        w = w / w.sum()
        chosen = rng.choice(len(nn_idx), size=n_members, p=w, replace=True)
        for c in chosen:
            j = nn_idx[c]
            py = int(pool_years[j])
            scen = pool[pool_scen[j]]
            if py not in VALID_YEARS.get(scen, set()):
                continue
            member_rows.append([t, int(target_years[t]), int(pool_scen[j]), py])
            # Delta in forcing space (first component is GMT)
            member_deltas.append(float(tgt_vecs[t, 0] - pool_vecs[j, 0]))

    return np.array(member_rows, dtype=np.int64), np.array(member_deltas, dtype=np.float32)


def compute_pool_quantiles_v6(libs: dict, pool: list[str], cell_subset: slice | None = None, max_years_per_scen: int = 3) -> dict:
    """Compute per-cell, per-month quantiles of daily values across the analog pool."""
    if cell_subset is None:
        cell_subset = slice(0, C)
    Csub = cell_subset.stop - cell_subset.start if isinstance(cell_subset, slice) else len(cell_subset)

    tas_q = np.zeros((12, NQ, Csub), dtype=np.float64)
    tasmax_q = np.zeros((12, NQ, Csub), dtype=np.float64)
    tasmin_q = np.zeros((12, NQ, Csub), dtype=np.float64)
    pr_q = np.zeros((12, NQ, Csub), dtype=np.float64)
    pr_wet = np.zeros((12, Csub), dtype=np.float64)
    counts = np.zeros((12, Csub), dtype=np.int64)

    for scen in pool:
        ds = open_daily(scen)
        years = libs[scen]["years"][-max_years_per_scen:]
        for year in years:
            dsy = ds.year(year, 4)
            cur = dsy.sel(time=dsy["time"].dt.year == year)
            mon = cur["time"].dt.month.values
            for m in range(12):
                sel = mon == m + 1
                if not sel.any():
                    continue
                # Process each variable separately
                for k, v in enumerate(TVARS + ["pr"]):
                    da = cur[v].transpose("time", "lat", "lon")
                    arr = da.values.reshape(len(da["time"]), C).astype(np.float64)
                    arr = arr[:, cell_subset]
                    if v == "pr":
                        units = str(da.attrs.get("units", "kg m-2 s-1"))
                        thr = _wet_thr(units)
                        wet = arr >= thr
                        wet_frac = wet.mean(axis=0)
                        pr_wet[m] += wet_frac * wet.shape[0]
                        wet_vals = np.where(wet, arr, np.nan)
                        wet_sorted = np.sort(wet_vals, axis=0)
                        n_valid = np.sum(~np.isnan(wet_sorted), axis=0)
                        n_valid = np.maximum(n_valid, 1)
                        pos = QGRID[:, None] / 100.0 * (n_valid[None] - 1)
                        lo = np.floor(pos).astype(int)
                        hi = np.minimum(lo + 1, n_valid[None] - 1)
                        fr = pos - lo
                        qvals = np.take_along_axis(wet_sorted, lo, axis=0) + \
                                (np.take_along_axis(wet_sorted, hi, axis=0) - np.take_along_axis(wet_sorted, lo, axis=0)) * fr
                        pr_q[m] += np.nanmean(qvals, axis=1)[:, None] * wet.shape[0]
                    else:
                        vals_sorted = np.sort(arr, axis=0)
                        n_valid = vals_sorted.shape[0]
                        pos = QGRID[:, None] / 100.0 * (n_valid - 1)
                        lo = np.floor(pos).astype(int)
                        hi = np.minimum(lo + 1, n_valid - 1)
                        fr = pos - lo
                        qvals = np.take_along_axis(vals_sorted, lo, axis=0) + \
                                (np.take_along_axis(vals_sorted, hi, axis=0) - np.take_along_axis(vals_sorted, lo, axis=0)) * fr
                        if k == 0:
                            tas_q[m] += qvals * arr.shape[0]
                        elif k == 1:
                            tasmax_q[m] += qvals * arr.shape[0]
                        else:
                            tasmin_q[m] += qvals * arr.shape[0]
                counts[m] += 1

    # Average over samples (per cell) - broadcast over NQ axis
    for m in range(12):
        c = counts[m]  # shape (Csub,)
        c_safe = c.copy()
        c_safe[c_safe == 0] = 1  # avoid divide by zero
        tas_q[m] /= c_safe[None, :]
        tasmax_q[m] /= c_safe[None, :]
        tasmin_q[m] /= c_safe[None, :]
        pr_q[m] /= c_safe[None, :]
        pr_wet[m] /= c_safe

    # Ensure monotonicity
    for arr in [tas_q, tasmax_q, tasmin_q, pr_q]:
        for m in range(12):
            for c in range(Csub):
                arr[m, :, c] = np.maximum.accumulate(arr[m, :, c])

    return {
        "tas_q": tas_q.astype(np.float32),
        "tasmax_q": tasmax_q.astype(np.float32),
        "tasmin_q": tasmin_q.astype(np.float32),
        "pr_q": pr_q.astype(np.float32),
        "pr_wet": pr_wet.astype(np.float32),
    }


def compute_pool_spread_v6(libs: dict, pool: list[str], cell_subset: slice | None = None, max_years_per_scen: int = 3) -> dict:
    """Compute per-cell, per-month spread (std) of daily values across the analog pool."""
    if cell_subset is None:
        cell_subset = slice(0, C)
    Csub = cell_subset.stop - cell_subset.start if isinstance(cell_subset, slice) else len(cell_subset)

    tas_std = np.zeros((12, Csub), dtype=np.float64)
    tasmax_std = np.zeros((12, Csub), dtype=np.float64)
    tasmin_std = np.zeros((12, Csub), dtype=np.float64)
    pr_std = np.zeros((12, Csub), dtype=np.float64)
    counts = np.zeros((12, Csub), dtype=np.int64)

    for scen in pool:
        ds = open_daily(scen)
        years = libs[scen]["years"][-max_years_per_scen:]
        for year in years:
            dsy = ds.year(year, 4)
            cur = dsy.sel(time=dsy["time"].dt.year == year)
            mon = cur["time"].dt.month.values
            for m in range(12):
                sel = mon == m + 1
                if not sel.any():
                    continue
                for k, v in enumerate(TVARS + ["pr"]):
                    da = cur[v].transpose("time", "lat", "lon")
                    arr = da.values.reshape(len(da["time"]), C).astype(np.float64)
                    arr = arr[:, cell_subset]
                    if v == "pr":
                        units = str(da.attrs.get("units", "kg m-2 s-1"))
                        thr = _wet_thr(units)
                        wet = arr >= thr
                        wet_vals = np.where(wet, arr, np.nan)
                        std_vals = np.nanstd(wet_vals, axis=0, ddof=1)
                        pr_std[m] += std_vals * wet.shape[0]
                    else:
                        std_vals = np.std(arr, axis=0, ddof=1)
                        if k == 0:
                            tas_std[m] += std_vals * arr.shape[0]
                        elif k == 1:
                            tasmax_std[m] += std_vals * arr.shape[0]
                        else:
                            tasmin_std[m] += std_vals * arr.shape[0]
                counts[m] += 1

    for m in range(12):
        c = counts[m]  # shape (Csub,)
        valid = c > 0
        if valid.any():
            cv = c[valid]
            tas_std[m, valid] /= cv
            tasmax_std[m, valid] /= cv
            tasmin_std[m, valid] /= cv
            pr_std[m, valid] /= cv

    return {
        "tas_std": tas_std.astype(np.float32),
        "tasmax_std": tasmax_std.astype(np.float32),
        "tasmin_std": tasmin_std.astype(np.float32),
        "pr_std": pr_std.astype(np.float32),
    }


def fit_quantiles_v6(target: str, nw: int, cell_subset: slice | None = None) -> tuple[Path, Path]:
    """Fit pool quantiles and spread for v6 carrier."""
    if target == "test":
        tag = "test"
        tgt = "ssp245"
        train = TRAIN_SSPS
    else:
        tag = target
        tgt = target
        train = [s for s in TRAIN_SSPS if s != target]

    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = ["historical"] + train

    print(f"Computing pool quantiles for v6 {target} (pool={pool})...", flush=True)
    pool_q = compute_pool_quantiles_v6(libs, pool, cell_subset, max_years_per_scen=3)
    print("Pool quantiles done, computing spread...", flush=True)
    pool_spread = compute_pool_spread_v6(libs, pool, cell_subset, max_years_per_scen=3)

    qpath = OUT / f"pool_quantiles_v6_{tag}.npz"
    spath = OUT / f"pool_spread_v6_{tag}.npz"
    np.savez(qpath, **pool_q)
    np.savez(spath, **pool_spread)
    print(f"Saved {qpath} and {spath}", flush=True)
    return qpath, spath


def _init_worker_v6(fit_path: str, quantile_path: str, spread_path: str, scens: list[str], n_members: int, cell_subset: slice | None) -> None:
    z = np.load(fit_path)
    _S["b"] = z["b"].reshape(4, 12, NQ, C)
    _S["bf"] = z["bf"].reshape(12, C)
    qz = np.load(quantile_path)
    _S["pool_q"] = {
        "tas_q": qz["tas_q"],
        "tasmax_q": qz["tasmax_q"],
        "tasmin_q": qz["tasmin_q"],
        "pr_q": qz["pr_q"],
        "pr_wet": qz["pr_wet"],
    }
    sz = np.load(spread_path)
    _S["pool_spread"] = {
        "tas_std": sz["tas_std"],
        "tasmax_std": sz["tasmax_std"],
        "tasmin_std": sz["tasmin_std"],
        "pr_std": sz["pr_std"],
    }
    _S["scens"] = scens
    _S["indexer"] = OfficialIndexer()
    _S["ds"] = {}
    _S["n_members"] = n_members
    _S["rng"] = np.random.default_rng()
    _S["cell_subset"] = cell_subset if cell_subset is not None else slice(0, C)


def _run_one_ensemble_v6(args: tuple) -> str:
    i, t, ty, sid, py, delta, outdir = args
    out = Path(outdir) / f"{i:06d}.npy"
    if out.exists():
        return f"skip {i}"
    try:
        t0 = time.time()
        scen = _S["scens"][sid]
        if scen not in _S["ds"]:
            _S["ds"][scen] = open_daily(scen)
        ds = _S["ds"][scen].year(py, 4)
        cur = ds.sel(time=ds["time"].dt.year == py)

        # Apply fqdm mapping (same as ensemble_analog)
        b = _S["b"]
        bf = _S["bf"]
        yr = cur["time"].dt.year.values
        mon = cur["time"].dt.month.values
        cur_mask = yr == py
        thr = _wet_thr(str(cur["pr"].attrs.get("units", "kg m-2 s-1")))

        cell_subset = _S["cell_subset"]
        Csub = cell_subset.stop - cell_subset.start if isinstance(cell_subset, slice) else len(cell_subset)

        for k, v in enumerate(TVARS + ["pr"]):
            attrs = dict(cur[v].attrs)
            dims = cur[v].dims
            da = cur[v].transpose("time", "lat", "lon")
            full_arr = da.values.reshape(len(yr), C).astype(np.float64)
            arr = full_arr[:, cell_subset]
            for m in range(12):
                sel = cur_mask & (mon == m + 1)
                if not sel.any():
                    continue
                if v == "pr":
                    # Multiplicative QDM for wet-day amounts
                    wet = arr[sel] >= thr
                    n_wet = wet.sum(axis=0)
                    if n_wet.any():
                        pool_q = _S["pool_q"]["pr_q"][m]  # (NQ, Csub)
                        pool_wet = _S["pool_q"]["pr_wet"][m]  # (Csub,)
                        target_wet = n_wet / sel.sum()
                        qt = np.zeros_like(pool_q)
                        for c in range(Csub):
                            if pool_wet[c] > 0 and target_wet[c] > 0:
                                qt[:, c] = pool_q[:, c] * (target_wet[c] / pool_wet[c])
                        # Rank map each wet day
                        for c_idx in range(Csub):
                            wc = wet[:, c_idx]
                            if wc.any():
                                ranks = np.argsort(np.argsort(arr[sel, c_idx][wc], kind="stable"), kind="stable")
                                q_idx = np.clip((ranks + 0.5) / n_wet[c_idx] * 100, 1, 99)
                                q_idx = np.clip(np.searchsorted(QGRID, q_idx), 1, NQ - 1)
                                arr[sel, c_idx][wc] = qt[q_idx, c_idx]
                    # Add Gaussian noise scaled by pool spread
                    noise = _S["rng"].normal(0, _S["pool_spread"]["pr_std"][m], size=arr[sel].shape)
                    arr[sel] = arr[sel] + noise
                else:
                    # Additive QDM for temperature
                    pool_q = _S["pool_q"][f"{v}_q"][m]  # (NQ, Csub)
                    for c_idx in range(Csub):
                        ranks = np.argsort(np.argsort(arr[sel, c_idx], kind="stable"), kind="stable")
                        q_idx = np.clip((ranks + 0.5) / sel.sum() * 100, 1, 99)
                        q_idx = np.clip(np.searchsorted(QGRID, q_idx), 1, NQ - 1)
                        arr[sel, c_idx] = pool_q[q_idx, c_idx]
                    # Add Gaussian noise scaled by pool spread
                    noise = _S["rng"].normal(0, _S["pool_spread"][f"{v}_std"][m], size=arr[sel].shape)
                    arr[sel] = arr[sel] + noise

            full_arr[:, cell_subset] = arr
            da.values = full_arr.reshape(da.shape)
            cur[v] = da.transpose(*dims)
            cur[v].attrs = attrs

        # Compute indices
        idx_maps = annual_index_maps(_S["indexer"], cur, ty)
        np.save(out, idx_maps)
        return f"OK {i} ({time.time() - t0:.1f}s)"
    except Exception as e:
        traceback.print_exc()
        return f"FAIL {i}: {e}"


def run_ensemble_v6(target: str, n_members: int, K: int, stride: int, nw: int, seed: int = 42, cell_subset: slice | None = None) -> None:
    if target == "test":
        tag = "test"
        tgt = "ssp245"
        train = TRAIN_SSPS
    else:
        tag = target
        tgt = target
        train = [s for s in TRAIN_SSPS if s != target]

    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = ["historical"] + train

    # Load or compute fqdm fit (from fqdm.py, needed for daily field mapping)
    fqdm_fit_path = WORK / "derived" / f"fqdm_{tag}.npz"
    if not fqdm_fit_path.exists():
        fqdm_fit_path = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived") / f"fqdm_{tag}.npz"
    if not fqdm_fit_path.exists():
        from fqdm import fit as fqdm_fit
        fqdm_fit_path = fqdm_fit(target, nw)

    # Fit v6 pool quantiles and spread
    qpath, spath = fit_quantiles_v6(target, nw, cell_subset)

    # Target GMT from R1 emulator
    tg, info = target_gmt(libs, tgt, train)
    tg = tg.iloc[::stride]

    # V6 forcing vectors and metric
    df = G.load_forcings()
    vecs = forcing_vectors_fixed(df, libs)
    weights = learn_metric(libs, vecs, tag if tag != "test" else "ssp245", train)
    print(f"Learned v6 weights for {tag}: {weights.round(4)}", flush=True)

    # Sample analogs using v6 distance
    rng = np.random.default_rng(seed)
    rows, deltas = sample_analogs_v6(libs, pool, tg, vecs, weights, K, n_members, rng)

    outdir = OUT / f"out_v6_{tag}_m{n_members}_K{K}_s{stride}_seed{seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    tasks = [(i, int(a[0]), int(a[1]), int(a[2]), int(a[3]), float(d), str(outdir))
             for i, (a, d) in enumerate(zip(rows, deltas))]
    tasks.sort(key=lambda a: (a[1] % n_members, a[0]))

    print(f"Running {len(tasks)} v6 ensemble member-years on {nw} workers...", flush=True)
    nfail = 0
    with Pool(nw, initializer=_init_worker_v6, initargs=(str(fqdm_fit_path), str(qpath), str(spath), pool, n_members, cell_subset)) as pool:
        for msg in pool.imap_unordered(_run_one_ensemble_v6, tasks, chunksize=1):
            nfail += msg.startswith("FAIL")
            print(msg, flush=True)
    if nfail:
        raise SystemExit(f"FAIL {nfail} v6 ensemble member-years failed")

    nt = len(tg)
    pred = aggregate_ensemble(outdir, rows, nt, n_members)
    np.save(OUT / f"pred_v6_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed{seed}.npy", pred)

    if tag == "test":
        from fqdm import write_parquet
        write_parquet(pred, OUT / f"climx_v6_ensemble_m{n_members}_K{K}.parquet")
    else:
        evaluate_ensemble_v6(target, n_members, K, stride, seed)


def aggregate_ensemble(outdir: Path, rows: np.ndarray, nt: int, n_members: int) -> np.ndarray:
    tot = np.zeros((nt, 15, NLAT, NLON), dtype=np.float64)
    cnt = np.zeros(nt, dtype=np.int32)
    for i, a in enumerate(rows):
        t_idx = a[0]
        idx = np.load(outdir / f"{i:06d}.npy")
        tot[t_idx] += idx
        cnt[t_idx] += 1
    return (tot / cnt[:, None, None, None]).astype(np.float32)


def evaluate_ensemble_v6(target: str, n_members: int, K: int, stride: int, seed: int) -> None:
    tag, train, tg, rows, deltas, info = _plan_ensemble_v6(target, n_members, K, stride, seed)
    pred = np.load(OUT / f"pred_v6_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed{seed}.npy")
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    yrs = list(SCEN_YEARS[target])
    sel = [yrs.index(int(y)) for y in tg.index]
    gt = libs[target]["idx"][sel]
    res = {"years": [int(y) for y in tg.index], "ensemble": S.per_index_scores(gt, pred)}
    res["ensemble_mean"] = float(np.nanmean(list(res["ensemble"].values())))
    out = OUT / f"eval_v6_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed{seed}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"EVAL v6 {target} ensemble={res['ensemble_mean']:.5f} -> {out}", flush=True)


def _plan_ensemble_v6(target: str, n_members: int, K: int, stride: int, seed: int):
    if target == "test":
        tag = "test"
        tgt = "ssp245"
        train = TRAIN_SSPS
    else:
        tag = target
        tgt = target
        train = [s for s in TRAIN_SSPS if s != target]

    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = ["historical"] + train
    tg, info = target_gmt(libs, tgt, train)
    tg = tg.iloc[::stride]

    df = G.load_forcings()
    vecs = forcing_vectors_fixed(df, libs)
    weights = learn_metric(libs, vecs, tag if tag != "test" else "ssp245", train)

    rng = np.random.default_rng(seed)
    rows, deltas = sample_analogs_v6(libs, pool, tg, vecs, weights, K, n_members, rng)
    return tag, train, tg, rows, deltas, info


def compose_v6(target: str, n_members: int, K: int, stride: int, out_path: Path) -> None:
    """Compose final submission: v6 ensemble temperature + R1 GSL floor + R1 splitpr K135."""
    tag = target if target != "test" else "ssp245"
    pred = np.load(OUT / f"pred_v6_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed{42}.npy")

    # Load R1 GSL floor (q=0.05)
    G = INDEX_COLS.index("GSL")
    gsl_floor = np.load(DERIVED / "gslfloor" / f"pred_{tag}_gslfloor_k45.npy")
    pred_gsl = pred.copy()
    pred_gsl[:, G] = gsl_floor[:, G]
    # Verify other 14 columns unchanged
    tmp_cols = [i for i in range(15) if i != G]
    assert np.array_equal(pred_gsl[:, tmp_cols], pred[:, tmp_cols]), "Non-GSL columns changed!"

    # Load R1 splitpr K135
    PR = [INDEX_COLS.index(c) for c in ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")]
    splitpr = np.load(DERIVED / "splitpr" / f"pred_{tag}_splitpr_k135.npy")
    pred_final = pred_gsl.copy()
    pred_final[:, PR] = splitpr[:, PR]
    # Verify temperature columns unchanged
    tmp_cols = [i for i in range(len(INDEX_COLS)) if i not in PR]
    assert np.array_equal(pred_final[:, tmp_cols], pred_gsl[:, tmp_cols]), "Temperature columns changed!"

    # Write parquet
    from fqdm import write_parquet
    write_parquet(pred_final, out_path)
    print(f"Composed v6 ensemble submission -> {out_path}", flush=True)


def smoke() -> None:
    """Smoke test: minimal v6 analog selection test (no quantile mapping).
    Tests: forcing vectors, v6 distance, analog sampling, index computation.
    """
    print("=== ENSEMBLE V6 SMOKE TEST ===", flush=True)
    target = "test"
    n_members = 3
    K = 10
    stride = 1
    cell_subset = slice(0, 10)  # Only 10 cells for speed

    tag, tgt, train = ("test", "ssp245", TRAIN_SSPS)

    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = ["historical"] + train

    # Target GMT from R1 emulator
    tg, info = target_gmt(libs, tgt, train)
    tg = tg.loc[2015:2016]

    # V6 forcing vectors and metric (fixed weights for speed)
    df = G.load_forcings()
    vecs = forcing_vectors_fixed(df, libs)
    weights = np.ones(6, dtype=np.float32)
    print(f"  v6 weights (fixed for smoke): {weights}", flush=True)

    # Sample analogs using v6 distance
    rng = np.random.default_rng(42)
    rows, deltas = sample_analogs_v6(libs, pool, tg, vecs, weights, K, n_members, rng)
    print(f"  Sampled {len(rows)} member-years", flush=True)

    # Test index computation on one member (first year, first member)
    if len(rows) > 0:
        t_idx, ty, sid, py = rows[0]
        scen = pool[sid]
        ds = open_daily(scen).year(py, 4)
        cur = ds.sel(time=ds["time"].dt.year == py)
        indexer = OfficialIndexer()
        idx_maps = annual_index_maps(indexer, cur, ty)
        print(f"  Index maps shape: {idx_maps.shape}", flush=True)
        assert idx_maps.shape == (15, NLAT, NLON), f"Wrong shape: {idx_maps.shape}"
        assert np.isfinite(idx_maps).all(), "Non-finite values in index maps"
        print("  Index computation OK", flush=True)

    print("=== V6 SMOKE TEST PASSED (analog selection + index computation verified) ===", flush=True)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python ensemble_v6.py <mode> [args...]", file=sys.stderr)
        print("Modes: fit_quantiles, run, eval, compose, smoke", file=sys.stderr)
        sys.exit(1)
    mode = sys.argv[1]
    if mode == "fit_quantiles":
        target = sys.argv[2]
        nw = int(sys.argv[3]) if len(sys.argv) > 3 else 4
        fit_quantiles_v6(target, nw)
    elif mode == "run":
        target = sys.argv[2]
        n_members = int(sys.argv[3])
        K = int(sys.argv[4])
        stride = int(sys.argv[5])
        nw = int(sys.argv[6]) if len(sys.argv) > 6 else 4
        seed = int(sys.argv[7]) if len(sys.argv) > 7 else 42
        run_ensemble_v6(target, n_members, K, stride, nw, seed)
    elif mode == "eval":
        target = sys.argv[2]
        n_members = int(sys.argv[3])
        K = int(sys.argv[4])
        stride = int(sys.argv[5])
        seed = int(sys.argv[6]) if len(sys.argv) > 6 else 42
        evaluate_ensemble_v6(target, n_members, K, stride, seed)
    elif mode == "compose":
        target = sys.argv[2]
        n_members = int(sys.argv[3])
        K = int(sys.argv[4])
        stride = int(sys.argv[5])
        out_path = Path(sys.argv[6])
        compose_v6(target, n_members, K, stride, out_path)
    elif mode == "smoke":
        smoke()
    else:
        print(f"Unknown mode: {mode}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
