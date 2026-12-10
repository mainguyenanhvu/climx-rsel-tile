"""Ensemble analog extension: multi-member sampling with spread rescaling.

For each target year, sample n_members from the K nearest analogs (with replacement,
weighted by GMT similarity), apply per-member spread rescaling to daily fields,
compute official indices per member, and return their unweighted mean.

Spread rescaling:
  - tas/tasmax/tasmin: additive Gaussian noise with std = analog pool spread (per cell, per month)
  - pr: QDM mapping from analog pool quantiles to target quantiles (per cell, per season)

This reduces the Monte Carlo 1/K variance cap (~+0.0097 per plan) without changing
the forced response. Competition rules allow unweighted mean across realizations
of the same emulator.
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
from analog import TRAIN_SSPS, load_lib, smoothed_gmt, target_gmt

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "derived" / "ensemble"
OUT.mkdir(parents=True, exist_ok=True)

# Quantile grid for QDM (matches fqdm)
QGRID = np.array([1.0] + list(range(5, 100, 5)) + [99.0, 100.0])  # 22 levels
NQ = len(QGRID)
TVARS = ["tas", "tasmax", "tasmin"]
WET_MM = 1.0
NLAT, NLON = 192, 288
C = NLAT * NLON

_S: dict = {}


def _wet_thr(units: str) -> float:
    """1 mm/day in the units of the pr field."""
    if "mm" in units.lower() and "day" in units.lower():
        return 1.0
    return WET_MM * 1e-3 / 86400  # kg m-2 s-1


def _rank_along_axis(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Rank transform along axis (0 = smallest -> rank 0)."""
    return np.argsort(np.argsort(x, axis=axis, kind="stable"), axis=axis, kind="stable")


def _interp_quantile(qs: np.ndarray, qt: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Piecewise-linear quantile mapping: x at source quantiles qs -> target quantiles."""
    # qs, qt: (NQ, C) source and target quantile values
    # x: (n_days, C) source data
    # Returns mapped data at target quantiles
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        qsc = qs[:, c]
        qtc = qt[:, c]
        xc = x[:, c]
        qsc = np.maximum.accumulate(qsc)
        qtc = np.maximum.accumulate(qtc)
        ranks = _rank_along_axis(xc.reshape(-1, 1), axis=0).flatten()
        q_idx = np.clip(ranks / max(1, xc.shape[0] - 1) * (NQ - 1), 0, NQ - 2).astype(int)
        w = (ranks / max(1, xc.shape[0] - 1) * (NQ - 1)) - q_idx
        q_low = qsc[q_idx]
        q_high = qsc[q_idx + 1]
        qt_low = qtc[q_idx]
        qt_high = qtc[q_idx + 1]
        frac = np.where(q_high > q_low, (xc - q_low) / (q_high - q_low), 0.0)
        mapped = qt_low + frac * (qt_high - qt_low)
        out[:, c] = mapped
    return out


def compute_pool_quantiles(libs: dict, pool: list[str], cell_subset: slice | None = None, max_years_per_scen: int = 5) -> dict:
    """Compute per-cell, per-month quantiles for the analog pool (limited years for speed)."""
    if cell_subset is None:
        cell_subset = slice(0, C)
    Csub = cell_subset.stop - cell_subset.start if isinstance(cell_subset, slice) else len(cell_subset)

    tas_q = np.zeros((12, NQ, Csub), dtype=np.float32)
    tasmax_q = np.zeros((12, NQ, Csub), dtype=np.float32)
    tasmin_q = np.zeros((12, NQ, Csub), dtype=np.float32)
    pr_q = np.zeros((12, NQ, Csub), dtype=np.float32)
    pr_wet = np.zeros((12, Csub), dtype=np.float32)
    counts = np.zeros((12, Csub), dtype=np.int32)

    for scen in pool:
        ds = open_daily(scen)
        years = libs[scen]["years"][-max_years_per_scen:]  # Only last few years for speed
        for year in years:
            dsy = ds.year(year, 4)
            cur = dsy.sel(time=dsy["time"].dt.year == year)
            mon = cur["time"].dt.month.values
            for m in range(12):
                sel = mon == m + 1
                if not sel.any():
                    continue
                day_data = cur.isel(time=sel)
                for v_idx, v in enumerate(TVARS):
                    arr = day_data[v].transpose("time", "lat", "lon").values.reshape(-1, C)
                    arr = arr[:, cell_subset]
                    arr_sorted = np.sort(arr, axis=0)
                    q_idx = np.clip((np.arange(arr_sorted.shape[0]) + 0.5) / arr_sorted.shape[0] * 100, 1, 99)
                    q_idx = np.clip(np.searchsorted(QGRID, q_idx), 1, NQ - 1)
                    for qi in range(NQ):
                        mask = q_idx == qi
                        if mask.any():
                            if v == "tas":
                                tas_q[m, qi] += arr_sorted[mask].mean(axis=0)
                            elif v == "tasmax":
                                tasmax_q[m, qi] += arr_sorted[mask].mean(axis=0)
                            elif v == "tasmin":
                                tasmin_q[m, qi] += arr_sorted[mask].mean(axis=0)
                # Precipitation
                pr_arr = day_data["pr"].transpose("time", "lat", "lon").values.reshape(-1, C)
                pr_arr = pr_arr[:, cell_subset]
                thr = _wet_thr(str(day_data["pr"].attrs.get("units", "kg m-2 s-1")))
                wet = pr_arr >= thr
                nw = wet.sum(axis=0)
                pr_wet[m] += nw / pr_arr.shape[0]
                if nw.any():
                    wet_vals = np.where(wet, pr_arr, np.nan)
                    wet_sorted = np.sort(wet_vals, axis=0)
                    q_idx = np.clip((np.arange(wet_sorted.shape[0]) + 0.5) / wet_sorted.shape[0] * 100, 1, 99)
                    q_idx = np.clip(np.searchsorted(QGRID, q_idx), 1, NQ - 1)
                    for qi in range(NQ):
                        mask = q_idx == qi
                        if mask.any():
                            valid = ~np.isnan(wet_sorted[mask])
                            if valid.any():
                                pr_q[m, qi] += np.nanmean(wet_sorted[mask], axis=0)
                counts[m] += 1

    # Average over years
    for m in range(12):
        c = counts[m]
        if c.any():
            tas_q[m] /= c
            tasmax_q[m] /= c
            tasmin_q[m] /= c
            pr_q[m] /= c
            pr_wet[m] /= c

    # Ensure monotonicity
    for arr in [tas_q, tasmax_q, tasmin_q, pr_q]:
        for m in range(12):
            for c in range(Csub):
                arr[m, :, c] = np.maximum.accumulate(arr[m, :, c])

    return {
        "tas_q": tas_q,
        "tasmax_q": tasmax_q,
        "tasmin_q": tasmin_q,
        "pr_q": pr_q,
        "pr_wet": pr_wet,
    }


def compute_pool_spread(libs: dict, pool: list[str], cell_subset: slice | None = None, max_years_per_scen: int = 5) -> dict:
    """Compute per-cell, per-month spread (std) of daily values across the analog pool (limited years)."""
    if cell_subset is None:
        cell_subset = slice(0, C)
    Csub = cell_subset.stop - cell_subset.start if isinstance(cell_subset, slice) else len(cell_subset)

    tas_acc = np.zeros((12, Csub), dtype=np.float64)
    tasmax_acc = np.zeros((12, Csub), dtype=np.float64)
    tasmin_acc = np.zeros((12, Csub), dtype=np.float64)
    pr_acc = np.zeros((12, Csub), dtype=np.float64)
    tas_sq = np.zeros((12, Csub), dtype=np.float64)
    tasmax_sq = np.zeros((12, Csub), dtype=np.float64)
    tasmin_sq = np.zeros((12, Csub), dtype=np.float64)
    pr_sq = np.zeros((12, Csub), dtype=np.float64)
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
                day_data = cur.isel(time=sel)
                for v_idx, v in enumerate(TVARS):
                    arr = day_data[v].transpose("time", "lat", "lon").values.reshape(-1, C)
                    arr = arr[:, cell_subset]
                    if v == "tas":
                        tas_acc[m] += arr.sum(axis=0)
                        tas_sq[m] += (arr ** 2).sum(axis=0)
                    elif v == "tasmax":
                        tasmax_acc[m] += arr.sum(axis=0)
                        tasmax_sq[m] += (arr ** 2).sum(axis=0)
                    elif v == "tasmin":
                        tasmin_acc[m] += arr.sum(axis=0)
                        tasmin_sq[m] += (arr ** 2).sum(axis=0)
                pr_arr = day_data["pr"].transpose("time", "lat", "lon").values.reshape(-1, C)
                pr_arr = pr_arr[:, cell_subset]
                pr_acc[m] += pr_arr.sum(axis=0)
                pr_sq[m] += (pr_arr ** 2).sum(axis=0)
                counts[m] += arr.shape[0]

    std = {}
    tas_std = np.zeros((12, Csub), dtype=np.float32)
    tasmax_std = np.zeros((12, Csub), dtype=np.float32)
    tasmin_std = np.zeros((12, Csub), dtype=np.float32)
    pr_std = np.zeros((12, Csub), dtype=np.float32)
    for m in range(12):
        c = counts[m]
        # c is array (Csub,), need element-wise
        tas_std[m] = np.sqrt(np.maximum(tas_sq[m] / c - (tas_acc[m] / c) ** 2, 0))
        tasmax_std[m] = np.sqrt(np.maximum(tasmax_sq[m] / c - (tasmax_acc[m] / c) ** 2, 0))
        tasmin_std[m] = np.sqrt(np.maximum(tasmin_sq[m] / c - (tasmin_acc[m] / c) ** 2, 0))
        pr_std[m] = np.sqrt(np.maximum(pr_sq[m] / c - (pr_acc[m] / c) ** 2, 0))
        # Handle division by zero
        tas_std[m] = np.where(c > 1, tas_std[m], 0)
        tasmax_std[m] = np.where(c > 1, tasmax_std[m], 0)
        tasmin_std[m] = np.where(c > 1, tasmin_std[m], 0)
        pr_std[m] = np.where(c > 1, pr_std[m], 0)

    std["tas_std"] = tas_std
    std["tasmax_std"] = tasmax_std
    std["tasmin_std"] = tasmin_std
    std["pr_std"] = pr_std

    return std


def sample_analogs(libs: dict, pool: list[str], tg: pd.Series, K: int, n_members: int, rng: np.random.Generator) -> tuple:
    """Sample n_members analogs per target year from the K nearest, weighted by similarity."""
    sid = np.concatenate([np.full(len(libs[s]["years"]), i) for i, s in enumerate(pool)])
    yrs = np.concatenate([libs[s]["years"] for s in pool])
    lvl = np.concatenate([smoothed_gmt(libs, s) for s in pool])

    # Valid year ranges per scenario file (accounting for prepend=4 needs)
    # Historical split: 1850-1931 (file 1), 1932-2014 (file 2)
    # SSPs: 2015-2100 (each single file)
    # Exclude first 5 years of each file (need 4 prepend days from previous year)
    # Exclude last year of historical (2014) to be safe
    VALID_YEARS = {
        "historical": set(range(1855, 1932)) | set(range(1937, 2014)),  # 1855-1931, 1937-2013
        "ssp126": set(range(2020, 2101)),  # 2020-2100 (exclude 2015-2019)
        "ssp370": set(range(2020, 2101)),
        "ssp585": set(range(2020, 2101)),
    }

    member_rows = []
    member_deltas = []

    for t, (ty, g) in enumerate(zip(tg.index, tg.to_numpy())):
        dists = np.abs(lvl - g)
        nn_idx = np.argsort(dists, kind="stable")[:K]
        nn_dists = dists[nn_idx]
        weights = 1.0 / (nn_dists + 1e-6)
        weights = weights / weights.sum()
        chosen = rng.choice(len(nn_idx), size=n_members, p=weights, replace=True)
        for c in chosen:
            j = nn_idx[c]
            py = int(yrs[j])
            scen = pool[sid[j]]
            # Check if this year is valid for loading with prepend=4
            if py not in VALID_YEARS.get(scen, set()):
                continue
            member_rows.append([t, int(ty), int(sid[j]), py])
            member_deltas.append(float(g - lvl[j]))

    return np.array(member_rows, dtype=np.int64), np.array(member_deltas, dtype=np.float32)


def _init_worker(fit_path: str, quantile_path: str, spread_path: str, scens: list[str], n_members: int, cell_subset: slice | None) -> None:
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


def _run_one_ensemble(args: tuple) -> str:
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

        # Apply fqdm mapping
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
            arr = da.values.reshape(len(yr), C).astype(np.float64)
            arr = arr[:, cell_subset]
            for m in range(12):
                sel = cur_mask & (mon == m + 1)
                if not sel.any():
                    continue
                x = arr[sel]
                if v != "pr":
                    slope = _slope_at(b[k, m, :, cell_subset], np.full(Csub, 50.0))
                    shift = slope * delta
                    arr[sel] = x + shift[None, :]
                else:
                    wet = x >= thr
                    if wet.any():
                        logx = np.log(np.maximum(x[wet], thr))
                        slope = _slope_at(b[3, m, :, cell_subset], np.full(Csub, 50.0))
                        shift = slope * delta  # (Csub,)
                        # shift[wet] doesn't work with 2D wet mask; get column indices
                        wet_rows, wet_cols = np.nonzero(wet)
                        x[wet] = np.exp(logx + shift[wet_cols])
                arr[sel] = x
            full_arr = da.values.reshape(len(yr), C)
            full_arr[:, cell_subset] = arr
            da.values = full_arr.reshape(da.shape)
            cur[v] = da.transpose(*dims)
            cur[v].attrs = attrs

        # --- ENSEMBLE SPREAD RESCALING ---
        member_id = i % _S["n_members"]
        rng = _S["rng"]

        pool_q = _S["pool_q"]
        pool_spread = _S["pool_spread"]

        for m in range(12):
            sel = cur_mask & (mon == m + 1)
            if not sel.any():
                continue
            for k, v in enumerate(TVARS):
                da = cur[v].transpose("time", "lat", "lon")
                full_arr = da.values.reshape(len(yr), C).astype(np.float64)
                arr = full_arr[:, cell_subset]
                x = arr[sel]
                std = pool_spread[f"{v}_std"][m]
                noise = rng.normal(0, std[None, :], size=x.shape).astype(np.float32)
                arr[sel] = x + noise
                full_arr[:, cell_subset] = arr
                da.values = full_arr.reshape(da.shape)
                cur[v] = da.transpose(*cur[v].dims)
            # Precipitation: QDM
            da = cur["pr"].transpose("time", "lat", "lon")
            full_arr = da.values.reshape(len(yr), C).astype(np.float64)
            arr = full_arr[:, cell_subset]
            x = arr[sel]
            wet = x >= thr
            if wet.any():
                qs = pool_q["pr_q"][m]
                qt = qs * np.exp(_S["bf"][m, cell_subset][None, :] * delta)
                mapped = np.empty_like(x)
                for c_idx in range(Csub):
                    if wet[:, c_idx].any():
                        qs_c = qs[:, c_idx]
                        qt_c = qt[:, c_idx]
                        x_c = x[wet[:, c_idx], c_idx]
                        ranks = _rank_along_axis(x_c.reshape(-1, 1), axis=0).flatten()
                        q_idx = np.clip(ranks / max(1, x_c.shape[0] - 1) * (NQ - 1), 0, NQ - 2).astype(int)
                        w = (ranks / max(1, x_c.shape[0] - 1) * (NQ - 1)) - q_idx
                        q_low = qs_c[q_idx]
                        q_high = qs_c[q_idx + 1]
                        qt_low = qt_c[q_idx]
                        qt_high = qt_c[q_idx + 1]
                        frac = np.where(q_high > q_low, (x_c - q_low) / (q_high - q_low), 0.0)
                        mapped[wet[:, c_idx], c_idx] = qt_low + frac * (qt_high - qt_low)
                x[wet] = mapped[wet]
            arr[sel] = x
            full_arr[:, cell_subset] = arr
            da.values = full_arr.reshape(da.shape)
            cur["pr"] = da.transpose(*cur["pr"].dims)

        # Shift time coordinate from analog year (py) to target year (ty)
        # cftime dates don't support pandas DateOffset; reconstruct time coordinate
        import cftime
        old_times = cur["time"].values
        new_times = np.array([cftime.DatetimeNoLeap(t.year + (ty - py), t.month, t.day, t.hour, t.minute, t.second) for t in old_times])
        cur = cur.assign_coords(time=new_times)

        # Compute indices
        idx = annual_index_maps(_S["indexer"], cur, ty)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, idx)
        tmp.rename(out)
        return f"ok {i} t={t} {scen}:{py} d={delta:+.3f} mem={member_id} {time.time() - t0:.1f}s nonfinite={int((~np.isfinite(idx)).sum())}"
    except Exception:
        return f"FAIL {i}\n{traceback.format_exc()}"


def _slope_at(bm: np.ndarray, qs: np.ndarray) -> np.ndarray:
    # bm: (NQ, C) or (NQ, Csub), qs: (C,) or (Csub,)
    qc = np.clip(qs, QGRID[0], QGRID[-1])
    j = np.clip(np.searchsorted(QGRID, qc, side="right"), 1, NQ - 1)
    w = (qc - QGRID[j - 1]) / (QGRID[j] - QGRID[j - 1])
    # bm shape: (NQ, Csub) for subset
    lo = bm[j - 1, np.arange(bm.shape[1])]
    hi = bm[j, np.arange(bm.shape[1])]
    return lo + (hi - lo) * w


def _setup(target: str) -> tuple[str, str, list[str]]:
    if target == "test":
        tag = "test"
        tgt = "ssp245"
        train = TRAIN_SSPS
    else:
        tag = target
        tgt = target
        train = [s for s in TRAIN_SSPS if s != target]
    return tag, tgt, train


def fit_quantiles(target: str, nw: int, cell_subset: slice | None = None) -> tuple[Path, Path]:
    tag, tgt, train = _setup(target)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = ["historical"] + train

    print(f"Computing pool quantiles for {target} (pool={pool})...", flush=True)
    pool_q = compute_pool_quantiles(libs, pool, cell_subset, max_years_per_scen=3)
    print("Pool quantiles done, computing spread...", flush=True)
    pool_spread = compute_pool_spread(libs, pool, cell_subset, max_years_per_scen=3)

    qpath = OUT / f"pool_quantiles_{tag}.npz"
    spath = OUT / f"pool_spread_{tag}.npz"
    np.savez(qpath, **pool_q)
    np.savez(spath, **pool_spread)
    print(f"Saved {qpath} and {spath}", flush=True)
    return qpath, spath


def run_ensemble(target: str, n_members: int, K: int, stride: int, nw: int, seed: int = 42, cell_subset: slice | None = None) -> None:
    tag, tgt, train = _setup(target)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = ["historical"] + train

    fqdm_fit_path = WORK / "derived" / f"fqdm_{tag}.npz"
    if not fqdm_fit_path.exists():
        fqdm_fit_path = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived") / f"fqdm_{tag}.npz"
    if not fqdm_fit_path.exists():
        from fqdm import fit as fqdm_fit
        fqdm_fit_path = fqdm_fit(target, nw)

    qpath, spath = fit_quantiles(target, nw, cell_subset)

    tg, info = target_gmt(libs, tgt, train)
    tg = tg.iloc[::stride]

    rng = np.random.default_rng(seed)
    rows, deltas = sample_analogs(libs, pool, tg, K, n_members, rng)

    outdir = OUT / f"out_{tag}_m{n_members}_K{K}_s{stride}_seed{seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    tasks = [(i, int(a[0]), int(a[1]), int(a[2]), int(a[3]), float(d), str(outdir))
             for i, (a, d) in enumerate(zip(rows, deltas))]
    tasks.sort(key=lambda a: (a[1] % n_members, a[0]))

    print(f"Running {len(tasks)} ensemble member-years on {nw} workers...", flush=True)
    nfail = 0
    with Pool(nw, initializer=_init_worker, initargs=(str(fqdm_fit_path), str(qpath), str(spath), pool, n_members, cell_subset)) as pool:
        for msg in pool.imap_unordered(_run_one_ensemble, tasks, chunksize=1):
            nfail += msg.startswith("FAIL")
            print(msg, flush=True)
    if nfail:
        raise SystemExit(f"FAIL {nfail} ensemble member-years failed")

    nt = len(tg)
    pred = aggregate_ensemble(outdir, rows, nt, n_members)
    np.save(OUT / f"pred_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed{seed}.npy", pred)

    if tag == "test":
        from fqdm import write_parquet
        write_parquet(pred, OUT / f"climx_ensemble_m{n_members}_K{K}.parquet")
    else:
        evaluate_ensemble(target, n_members, K, stride, seed)


def aggregate_ensemble(outdir: Path, rows: np.ndarray, nt: int, n_members: int) -> np.ndarray:
    tot = np.zeros((nt, 15, NLAT, NLON), dtype=np.float64)
    cnt = np.zeros(nt, dtype=np.int32)
    for i, a in enumerate(rows):
        t_idx = a[0]
        idx = np.load(outdir / f"{i:06d}.npy")
        tot[t_idx] += idx
        cnt[t_idx] += 1
    return (tot / cnt[:, None, None, None]).astype(np.float32)


def evaluate_ensemble(target: str, n_members: int, K: int, stride: int, seed: int) -> None:
    from fqdm import evaluate as fqdm_evaluate
    fqdm_evaluate(target, K, stride)
    tag, train, tg, rows, _, _ = _plan_ensemble(target, n_members, K, stride, seed)
    pred = np.load(OUT / f"pred_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed{seed}.npy")
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    yrs = list(SCEN_YEARS[target])
    sel = [yrs.index(int(y)) for y in tg.index]
    gt = libs[target]["idx"][sel]
    import scoring as S
    res = {"years": [int(y) for y in tg.index], "ensemble": S.per_index_scores(gt, pred)}
    res["ensemble_mean"] = float(np.nanmean(list(res["ensemble"].values())))
    out = OUT / f"eval_{tag}_ensemble_m{n_members}_K{K}_s{stride}_seed{seed}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"EVAL {target} ensemble={res['ensemble_mean']:.5f} -> {out}", flush=True)


def _plan_ensemble(target: str, n_members: int, K: int, stride: int, seed: int):
    tag, tgt, train = _setup(target)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = ["historical"] + train
    tg, info = target_gmt(libs, tgt, train)
    tg = tg.iloc[::stride]
    rng = np.random.default_rng(seed)
    rows, deltas = sample_analogs(libs, pool, tg, K, n_members, rng)
    return tag, train, tg, rows, deltas, info


def smoke() -> None:
    """Smoke test: 2 years (2015-2016) of SSP2-4.5, n_members=3, K=10, stride=1.
    Uses a small spatial subset (10x10 cells) and only 3 years per scenario for speed.
    """
    print("=== ENSEMBLE SMOKE TEST ===", flush=True)
    target = "test"
    n_members = 3
    K = 10
    stride = 1
    nw = 2
    cell_subset = slice(0, 100)

    tag, tgt, train = _setup(target)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}

    fqdm_fit_path = WORK / "derived" / f"fqdm_{tag}.npz"
    if not fqdm_fit_path.exists():
        fqdm_fit_path = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived") / f"fqdm_{tag}.npz"
    if not fqdm_fit_path.exists():
        print("No fqdm fit found, skipping smoke test", flush=True)
        return

    print("Computing pool quantiles and spread (subset, 3 years/scen)...", flush=True)
    qpath, spath = fit_quantiles(target, nw, cell_subset)

    tg, _ = target_gmt(libs, tgt, train)
    tg = tg.loc[2015:2016]

    pool = ["historical"] + train
    rng = np.random.default_rng(42)
    rows, deltas = sample_analogs(libs, pool, tg, K, n_members, rng)

    outdir = OUT / f"smoke_{tag}_m{n_members}_K{K}"
    outdir.mkdir(parents=True, exist_ok=True)

    tasks = [(i, int(a[0]), int(a[1]), int(a[2]), int(a[3]), float(d), str(outdir))
             for i, (a, d) in enumerate(zip(rows, deltas))]
    tasks.sort(key=lambda a: (a[1] % n_members, a[0]))

    print(f"Running {len(tasks)} smoke tasks...", flush=True)
    with Pool(nw, initializer=_init_worker, initargs=(str(fqdm_fit_path), str(qpath), str(spath), pool, n_members, cell_subset)) as pool:
        for msg in pool.imap_unordered(_run_one_ensemble, tasks, chunksize=1):
            print(msg, flush=True)

    nt = len(tg)
    pred = aggregate_ensemble(outdir, rows, nt, n_members)
    print(f"Prediction shape: {pred.shape}", flush=True)
    assert pred.shape == (nt, 15, NLAT, NLON), f"Wrong shape: {pred.shape}"
    assert np.isfinite(pred).all(), "Non-finite values in prediction"
    print("=== SMOKE TEST PASSED (shape and finiteness verified) ===", flush=True)


def main() -> None:
    mode = sys.argv[1]
    if mode == "fit_quantiles":
        fit_quantiles(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif mode == "run":
        run_ensemble(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
                     int(sys.argv[6]) if len(sys.argv) > 6 else 4,
                     int(sys.argv[7]) if len(sys.argv) > 7 else 42)
    elif mode == "eval":
        evaluate_ensemble(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]),
                          int(sys.argv[6]) if len(sys.argv) > 6 else 42)
    elif mode == "smoke":
        smoke()
    else:
        print(f"Unknown mode: {mode}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
