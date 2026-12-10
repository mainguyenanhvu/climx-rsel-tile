"""CX-dfls-pattern: forced day-of-year response on the DFLS-M carrier.

The implementation fits a through-origin per-cell, per-day response on
ssp126/ssp370, applies it to every DFLS-M member before official indices,
and leaves the six precipitation columns on the DFLS-M parent.  It never
registers or submits a candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter

os.environ["DFLS_LEVEL"] = "s20"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ["DFLS_KT"] = "45"
os.environ["DFLS_GMT"] = "span"
os.environ.setdefault("PYTHONNOUSERSITE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dfls_span as D  # noqa: E402
import dfls_month as M  # noqa: E402
import scoring as S  # noqa: E402

OUT = ROOT / "out"
WORK = OUT / "dfls_pattern"
CACHE = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/arsen_v5/cache")
PARENT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls")
STEM = "pattern_m20_pool45_gspan"
NAME = f"climx_dfls_{STEM}_r1.parquet"
TVARS = ["tas", "tasmax", "tasmin"]
TEMP = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI"]
PRI = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
TIME_SIGMA = 20.0
SPACE_SIGMA = 1.5
PREPEND = 4
FIRST_SSP = 2015
LAST_YEAR = 2100
LAT = np.linspace(-90.0, 90.0, 192)
LON = np.arange(288, dtype=np.float64) * 1.25
MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH_START = np.r_[0, np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[:-1]]
_DOY_CACHE: dict[tuple, np.ndarray] = {}
_ST: dict = {}
_CTX: dict = {}


def _cache(scen: str, var: str) -> np.ndarray:
    key = (scen, var)
    if key not in _ST.setdefault("cache", {}):
        _ST[key] = np.load(CACHE / f"{scen}_{var}.npy", mmap_mode="r")
    return _ST[key]


def _grid_slice(cell_slice: tuple[int, int, int, int] | None):
    if cell_slice is None:
        return (slice(None), slice(None)), LAT.copy(), LON.copy()
    a, b, c, d = cell_slice
    return (slice(a, b), slice(c, d)), LAT[a:b].copy(), LON[c:d].copy()


def _doy(times: np.ndarray) -> np.ndarray:
    key = (len(times), str(times[0]), str(times[-1]))
    if key not in _DOY_CACHE:
        ts = pd.DatetimeIndex(times)
        month = ts.month.to_numpy() - 1
        day = ts.day.to_numpy() - 1
        _DOY_CACHE[key] = MONTH_START[month] + day
    return _DOY_CACHE[key]


def _fit_axis(ds: xr.Dataset, year: int, ndays: int) -> xr.Dataset:
    n = int((ds["time"].dt.year == year).sum())
    if n == ndays:
        return ds
    if n == ndays + 1:
        return ds.isel(time=slice(0, -1))
    if n == ndays - 1:
        last = ds.isel(time=[-1])
        return xr.concat(
            [ds, last.assign_coords(time=last["time"] + pd.Timedelta(days=1))],
            dim="time",
        )
    raise ValueError(f"year {year}: {n} days cannot become {ndays}")


def cache_year(scen: str, year: int, ndays: int | None = None,
               cell_slice: tuple[int, int, int, int] | None = None) -> xr.Dataset:
    """Read one no-leap cache year, with four preceding days when available."""
    if year < FIRST_SSP:
        raise ValueError(f"cache reader supports SSP years only: {year}")
    n_year = 364 if year == LAST_YEAR else 365
    prepend = PREPEND if year > FIRST_SSP else 0
    base = (year - FIRST_SSP) * 365
    start, stop = base - prepend, base + n_year
    sl, lat, lon = _grid_slice(cell_slice)
    data = {}
    for var in TVARS:
        arr = _cache(scen, var)
        if cell_slice is None:
            block = np.asarray(arr[start:stop]).reshape(n_year + prepend, 192, 288)
        else:
            a, b, c, d = cell_slice
            block = np.asarray(arr[start:stop].reshape(n_year + prepend, 192, 288)[:, a:b, c:d])
        data[var] = (("time", "lat", "lon"), np.array(block, dtype=np.float32, copy=True))
    dates = pd.date_range(f"{year}-01-01", periods=n_year, freq="D")
    if prepend:
        prev = pd.date_range(dates[0] - pd.Timedelta(days=prepend), periods=prepend, freq="D")
        dates = prev.append(dates)
    ds = xr.Dataset(
        data,
        coords={"time": dates, "lat": lat, "lon": lon},
        attrs={"Conventions": "CF-1.8"},
    )
    for var in TVARS:
        ds[var].attrs.update({"standard_name": "air_temperature", "units": "K"})
    if ndays is not None:
        ds = _fit_axis(ds, year, ndays)
    return ds


def _cache_day(scen: str, var: str, year: int, day: int,
               cell_slice: tuple[int, int, int, int] | None = None) -> np.ndarray:
    if day < 1 or day > 365:
        raise ValueError(f"invalid no-leap day {day}")
    d = day - 1
    if year == LAST_YEAR:
        d = min(d, 363)
    offset = (year - FIRST_SSP) * 365 + d
    block = np.asarray(_cache(scen, var)[offset]).reshape(192, 288)
    if cell_slice is None:
        return np.asarray(block, dtype=np.float64)
    a, b, c, d = cell_slice
    return np.asarray(block[a:b, c:d], dtype=np.float64)


_LIB_CACHE: dict = {}
_ORIGINAL_LOAD_LIB = D.load_lib


def _cached_load_lib(scen: str) -> dict:
    if scen not in _LIB_CACHE:
        _LIB_CACHE[scen] = _ORIGINAL_LOAD_LIB(scen)
    return _LIB_CACHE[scen]


D.load_lib = _cached_load_lib


def _baseline_gmt(libs: dict) -> float:
    years = libs["historical"]["years"]
    gmt = libs["historical"]["gmt"]
    return float(gmt[(years >= 1995) & (years <= 2014)].mean())


def training_dgmt(libs: dict, scen: str) -> np.ndarray:
    """Sigma-20 smoothed historical+SSP GMT relative to 1995-2014."""
    rec = np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]]).astype(np.float64)
    sm = D.smoother(len(rec), TIME_SIGMA) @ rec
    return sm[-86:] - _baseline_gmt(libs)


def span_dgmt(libs: dict, target: str = "ssp245") -> np.ndarray:
    """Predicted span GMT trajectory relative to the historical baseline."""
    pool = list(D.TRAIN_SSPS)
    levels, gs, base, gb = D.scen_levels(libs, pool)
    _, _, gspan = D.span_level(libs, target, pool, levels, gs, base, gb)
    return np.asarray(gspan, dtype=np.float64) - gb


def target_dgmt(libs: dict, target: str) -> np.ndarray:
    if target == "ssp245":
        return span_dgmt(libs, target)
    return training_dgmt(libs, target)


def pattern_plan(scen: str, cell_slice: tuple[int, int, int, int] | None = None):
    """Return DFLS-M plan and the monthly shift used by every member."""
    libs, years, ttm, _annual, info = D.plan(scen)
    years = np.asarray(years)
    monthly: dict[tuple[str, int], np.ndarray] = {}
    a, b, c, d = cell_slice if cell_slice is not None else (0, 192, 0, 288)
    mk = np.empty((len(years), 12, 3, b - a, d - c), dtype=np.float64)
    for ti, rows in enumerate(ttm):
        vals = []
        for src, year, _ in rows:
            key = (src, int(year))
            if key not in monthly:
                path = M.MDIR / f"{src}_{int(year)}.npy"
                arr = np.load(path, mmap_mode="r")
                monthly[key] = np.asarray(arr[:, :, a:b, c:d], dtype=np.float64)
            vals.append(monthly[key])
        mk[ti] = np.mean(vals, axis=0)
    sm = D.smoother(len(years), TIME_SIGMA)
    lm = (sm @ mk.reshape(len(years), -1)).reshape(mk.shape)
    bm = (lm - mk).astype(np.float32)
    info.update(stem=STEM, pattern_target=scen, sigma_time=TIME_SIGMA,
                sigma_space=SPACE_SIGMA, members=len(ttm[0]))
    return libs, years, ttm, bm, info


def _fit_day(task: tuple[int, int]) -> tuple[int, np.ndarray, float]:
    """Fit one fixed-day residual series against dGMT through the origin."""
    day, feature_slice = task
    try:
        ctx = _CTX
        years = ctx["years"]
        rows_by_year = ctx["ttm"]
        bm = ctx["bm"]
        gmt = ctx["gmt"]
        cell_slice = ctx["cell_slice"]
        a, b, c, d = cell_slice if cell_slice is not None else (0, 192, 0, 288)
        nyears = len(years) if day <= 364 else len(years) - 1
        nfeature = 3 * (b - a) * (d - c)
        residual = np.empty((nyears, nfeature), dtype=np.float64)
        for ti in range(nyears):
            truth = np.stack([_cache_day(ctx["target"], var, int(years[ti]), day, cell_slice)
                              for var in TVARS])
            member_sum = np.zeros_like(truth)
            for src, source_year, _ in rows_by_year[ti]:
                for vi, var in enumerate(TVARS):
                    member_sum[vi] += _cache_day(src, var, int(source_year), day, cell_slice)
            member_sum /= len(rows_by_year[ti])
            month = int(MONTH[day - 1])
            shift = np.asarray(bm[ti, month], dtype=np.float64)
            residual[ti] = (truth - member_sum - shift).ravel()
        smoother = D.smoother(nyears, TIME_SIGMA)
        smoothed = smoother @ residual
        g = np.asarray(gmt[:nyears], dtype=np.float64)
        coef = (smoothed.T @ g) / float(g @ g)
        land = np.tile(S.MASK[a:b, c:d] >= 0, 3)
        fit = g[:, None] * coef[land][None, :]
        err = smoothed[:, land] - fit
        fit_rms = float(np.sqrt(np.mean(err * err)))
        return day, coef.astype(np.float32), fit_rms
    except Exception:
        return day, np.full(3 * 192 * 288, np.nan, dtype=np.float32), float("nan")


def fit_pattern(scen: str, nw: int, output: Path,
                cell_slice: tuple[int, int, int, int] | None = None) -> dict:
    """Fit and save one scenario's raw per-day pattern."""
    libs, years, ttm, bm, info = pattern_plan(scen, cell_slice)
    a, b, c, d = cell_slice if cell_slice is not None else (0, 192, 0, 288)
    shape = (365, 3, b - a, d - c)
    _CTX.clear()
    _CTX.update(target=scen, years=years, ttm=ttm, bm=bm,
                gmt=training_dgmt(libs, scen), cell_slice=cell_slice)
    tasks = [(day, (a, b, c, d)) for day in range(1, 366)]
    pattern = np.full(shape, np.nan, dtype=np.float32)
    rms_by_day = np.full(365, np.nan, dtype=np.float64)
    with mp.get_context("fork").Pool(min(nw, 8), maxtasksperchild=8) as pool:
        for day, coef, rms in pool.imap_unordered(_fit_day, tasks, chunksize=1):
            if not np.isfinite(coef).all():
                raise RuntimeError(f"pattern fit failed for {scen} day {day}")
            pattern[day - 1] = coef.reshape(shape[1:])
            rms_by_day[day - 1] = rms
            if day % 30 == 0:
                print(f"PATTERN {scen} day {day}/365 rms {rms:.6f}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, pattern)
    land = S.MASK[a:b, c:d] >= 0
    per_var = []
    for vi in range(3):
        vals = []
        for day in range(365):
            land3 = np.tile(land, 3)
            vals.append(float(rms_by_day[day]))
        per_var.append(float(np.mean(vals)))
    result = dict(info)
    result.update(scenario=scen, output=str(output), shape=list(shape),
                  fit_residual_rms_land_mean=float(np.nanmean(rms_by_day)),
                  fit_residual_rms_land_max=float(np.nanmax(rms_by_day)),
                  fit_residual_rms_by_day=rms_by_day.tolist(),
                  dgmt_min=float(_CTX["gmt"].min()), dgmt_max=float(_CTX["gmt"].max()))
    output.with_suffix(".json").write_text(json.dumps(result, indent=1))
    print(f"PATTERN-DONE {scen} {output} fit_rms {result['fit_residual_rms_land_mean']:.6f}", flush=True)
    return result


def spatial_smooth(pattern: np.ndarray) -> np.ndarray:
    """Land-only normalized Gaussian convolution, applied once to raw patterns."""
    if pattern.ndim != 4 or pattern.shape[1] != 3:
        raise ValueError(f"expected (365,3,lat,lon), got {pattern.shape}")
    lat, lon = pattern.shape[2:]
    land = S.MASK[:lat, :lon] >= 0
    denom = gaussian_filter(land.astype(np.float64), sigma=SPACE_SIGMA,
                            mode=("nearest", "wrap"))
    out = np.zeros_like(pattern, dtype=np.float32)
    for day in range(pattern.shape[0]):
        for var in range(3):
            raw = np.where(land, pattern[day, var], 0.0).astype(np.float64)
            num = gaussian_filter(raw, sigma=SPACE_SIGMA, mode=("nearest", "wrap"))
            smooth = np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-8)
            out[day, var] = smooth.astype(np.float32)
        if (day + 1) % 30 == 0:
            print(f"SPATIAL day {day + 1}/365", flush=True)
    out[:, :, ~land] = 0.0
    return out


def cmd_fit(nw: int) -> None:
    """Fit both training patterns, then combine raw and smooth spatially once."""
    WORK.mkdir(parents=True, exist_ok=True)
    reports = {}
    raw = []
    for scen in ("ssp126", "ssp370"):
        out = WORK / f"raw_pattern_{scen}.npy"
        reports[scen] = fit_pattern(scen, nw, out)
        raw.append(np.load(out, mmap_mode="r"))
    combined = (np.asarray(raw[0], dtype=np.float32) + np.asarray(raw[1], dtype=np.float32)) * 0.5
    final = spatial_smooth(combined)
    np.save(WORK / "pattern.npy", final)
    report = {
        "training_scenarios": reports,
        "combination": "equal-weight raw scenario mean, then one land-only normalized Gaussian convolution",
        "time_sigma_years": TIME_SIGMA,
        "space_sigma_cells": SPACE_SIGMA,
        "fit_gate_residual_rms_max": max(float(reports[s]["fit_residual_rms_land_max"]) for s in reports),
        "pattern": str(WORK / "pattern.npy"),
    }
    (WORK / "fit_report.json").write_text(json.dumps(report, indent=1))
    print("FIT-DONE", json.dumps({k: v for k, v in report.items() if k != "training_scenarios"}), flush=True)


def _worker_init() -> None:
    if "ix" not in _ST:
        D._init()


def _corrected_dataset(src: str, source_year: int, target_year: int, ndays: int) -> xr.Dataset:
    """One member's DFLS-M daily field plus the common pattern correction."""
    ctx = _CTX
    ti = int(np.nonzero(ctx["years"] == target_year)[0][0])
    ds = cache_year(src, source_year, ndays=ndays, cell_slice=ctx["cell_slice"])
    times = ds["time"].values
    month = ds["time"].dt.month.values - 1
    doy = _doy(times)
    pattern = ctx["pattern"]
    for vi, var in enumerate(TVARS):
        delta = np.asarray(ctx["bm"][ti, month, vi], dtype=np.float32)
        delta = delta + pattern[doy, vi] * np.float32(ctx["gmt"][ti])
        ds[var].values = (ds[var].values + delta).astype(np.float32)
    return ds


def _year_slice(ds: xr.Dataset, year: int):
    da = ds["tas"]
    ys = np.nonzero(da["time"].dt.year.values == year)[0]
    if len(ys) == 0:
        raise RuntimeError(f"no target-year days for {year}")
    return ys


def _eval_year(task: int):
    """Official indices for one target year, averaged over corrected members."""
    ti = task
    try:
        t0 = time.time()
        ctx = _CTX
        year = int(ctx["years"][ti])
        ndays = 364 if year == LAST_YEAR else 365
        rows = ctx["ttm"][ti]
        acc = {name: np.zeros(ctx["grid_shape"], dtype=np.float64) for name in TEMP}
        tas_keep = []
        collect = bool(ctx["collect_residual"])
        raw_sum = None
        if collect:
            raw_sum = np.zeros((3, ndays) + ctx["grid_shape"], dtype=np.float32)
        mon0 = None
        for src, source_year, _ in rows:
            ds = _corrected_dataset(src, int(source_year), year, ndays)
            source_year = int(source_year)
            result = D._official(ds, TEMP, source_year)
            for name in TEMP:
                acc[name] += result[name]
            da = ds["tas"]
            ys = _year_slice(ds, source_year)
            if len(ys) != ndays:
                raise RuntimeError(f"{src} {source_year} -> {year}: {len(ys)} days")
            mon = da["time"].dt.month.values[ys]
            if mon0 is None:
                mon0 = mon
            elif not np.array_equal(mon, mon0):
                raise RuntimeError("member target-day layouts differ")
            tas_keep.append((da, ys, source_year))
            if collect:
                for vi, var in enumerate(TVARS):
                    raw_sum[vi] += ds[var].values[ys]
            del ds
        floor = np.empty((12,) + ctx["grid_shape"], dtype=np.float32)
        for month in range(1, 13):
            dm = np.nonzero(mon0 == month)[0]
            pool = np.concatenate([da.values[ys[dm]] for da, ys, _sy in tas_keep], axis=0)
            floor[month - 1] = np.quantile(pool, D.QFLOOR, axis=0).astype(np.float32)
            del pool
        gsl = np.zeros(ctx["grid_shape"], dtype=np.float64)
        for da, ys, source_year in tas_keep:
            values = da.values.copy()
            for month in range(1, 13):
                dm = np.nonzero(mon0 == month)[0]
                values[ys[dm]] = np.maximum(values[ys[dm]], floor[month - 1])
            one = D._official(xr.Dataset({"tas": da.copy(data=values)}), ["GSL"], source_year)["GSL"]
            gsl += one
        count = len(rows)
        out = {name: (acc[name] / count).astype(np.float32) for name in TEMP}
        out["GSL"] = (gsl / count).astype(np.float32)
        residual = None
        if collect:
            truth_ds = cache_year(ctx["target"], year, ndays=ndays, cell_slice=ctx["cell_slice"])
            tys = _year_slice(truth_ds, year)
            month = truth_ds["time"].dt.month.values[tys] - 1
            doy = _doy(truth_ds["time"].values[tys])
            before = []
            after = []
            for vi, var in enumerate(TVARS):
                truth = np.asarray(truth_ds[var].values[tys], dtype=np.float64)
                raw_mean = raw_sum[vi].astype(np.float64) / count
                shift = np.asarray(ctx["bm"][ti, month, vi], dtype=np.float64)
                rb = truth - raw_mean - shift
                ra = rb - np.asarray(ctx["pattern"][doy, vi], dtype=np.float64) * ctx["gmt"][ti]
                land = ctx["land"]
                before.append(float(np.sqrt(np.mean((rb[:, land]) ** 2))))
                after.append(float(np.sqrt(np.mean((ra[:, land]) ** 2))))
            residual = {"before_rms": before, "after_rms": after}
        print(f"EVAL {ctx['target']} {year} members {count} {time.time() - t0:.0f}s", flush=True)
        return ti, out, residual
    except Exception:
        return ti, traceback.format_exc(), None


def evaluate_target(target: str, pattern: np.ndarray, nw: int,
                    collect_residual: bool = False,
                    cell_slice: tuple[int, int, int, int] | None = None,
                    output: Path | None = None):
    """Evaluate corrected daily members and return an official index map."""
    libs, years, ttm, bm, info = pattern_plan(target, cell_slice)
    a, b, c, d = cell_slice if cell_slice is not None else (0, 192, 0, 288)
    if pattern.shape[2:] != (b - a, d - c):
        raise ValueError(f"pattern grid {pattern.shape[2:]} does not match plan")
    _CTX.clear()
    _CTX.update(target=target, years=years, ttm=ttm, bm=bm,
                gmt=target_dgmt(libs, target), pattern=pattern,
                cell_slice=cell_slice, grid_shape=(b - a, d - c),
                land=S.MASK[a:b, c:d] >= 0, collect_residual=collect_residual)
    D._init()
    pred = np.full((len(years), 15, b - a, d - c), np.nan, dtype=np.float32)
    residual_rows = []
    with mp.get_context("fork").Pool(min(nw, 8), initializer=_worker_init,
                                     maxtasksperchild=4) as pool:
        for ti, result, residual in pool.imap_unordered(_eval_year, range(len(years)), chunksize=1):
            if isinstance(result, str):
                raise RuntimeError(f"evaluation failed for {target} year {int(years[ti])}:\n{result}")
            for name, values in result.items():
                pred[ti, D.INDEX_COLS.index(name)] = values
            if residual is not None:
                residual_rows.append((int(years[ti]), residual))
    parent = np.load(PARENT / f"pred_{target}_m20_pool45_gspan.npy", mmap_mode="r")
    for name in PRI:
        pred[:, D.INDEX_COLS.index(name)] = parent[:, D.INDEX_COLS.index(name)]
    if not np.isfinite(pred).all():
        raise RuntimeError(f"non-finite prediction for {target}")
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        np.save(output, pred)
    return pred, libs, info, residual_rows


def cmd_loso(nw: int) -> None:
    """Two-fold LOSO: each held-out scenario uses the other fitted pattern."""
    folds = []
    for target, source in (("ssp126", "ssp370"), ("ssp370", "ssp126")):
        raw = np.load(WORK / f"raw_pattern_{source}.npy", mmap_mode="r")
        pattern = spatial_smooth(np.asarray(raw, dtype=np.float32))
        pred, libs, _info, residual = evaluate_target(
            target, pattern, nw, collect_residual=True,
            output=WORK / f"pred_{target}_{STEM}.npy")
        parent = np.load(PARENT / f"pred_{target}_m20_pool45_gspan.npy", mmap_mode="r")
        new_scores = S.per_index_scores(libs[target]["idx"], pred)
        parent_scores = S.per_index_scores(libs[target]["idx"], parent)
        new_mean = float(np.nanmean(list(new_scores.values())))
        parent_mean = float(np.nanmean(list(parent_scores.values())))
        fit_json = json.loads((WORK / f"raw_pattern_{source}.json").read_text())
        before = np.asarray([r["before_rms"] for _y, r in residual], dtype=np.float64)
        after = np.asarray([r["after_rms"] for _y, r in residual], dtype=np.float64)
        folds.append({
            "target": target, "pattern_source": source,
            "new_mean15": new_mean, "parent_mean15": parent_mean,
            "delta_mean15": new_mean - parent_mean,
            "new_per_index": new_scores, "parent_per_index": parent_scores,
            "fit_residual_rms_land_mean": fit_json["fit_residual_rms_land_mean"],
            "fit_residual_rms_land_max": fit_json["fit_residual_rms_land_max"],
            "truth_member_rms_before": before.mean(axis=0).tolist(),
            "truth_member_rms_after": after.mean(axis=0).tolist(),
        })
        print(f"LOSO {target} parent {parent_mean:.8f} new {new_mean:.8f} delta {new_mean-parent_mean:+.8f}", flush=True)
    new_mean = float(np.mean([f["new_mean15"] for f in folds]))
    parent_mean = float(np.mean([f["parent_mean15"] for f in folds]))
    fit_rms = float(np.max([f["fit_residual_rms_land_mean"] for f in folds]))
    passed = new_mean > parent_mean and fit_rms < 0.05
    report = {"folds": folds, "two_fold_new_mean15": new_mean,
              "two_fold_parent_mean15": parent_mean,
              "two_fold_delta_mean15": new_mean - parent_mean,
              "training_fit_residual_rms_land_max_mean": fit_rms,
              "gate_strictly_better": new_mean > parent_mean,
              "gate_residual_rms_lt_0.05": fit_rms < 0.05,
              "passed": passed,
              "falsifier": "kill if two-fold mean15 <= DFLS-M or fit residual RMS >= 0.05 K"}
    (WORK / "loso_report.json").write_text(json.dumps(report, indent=1))
    print("LOSO-REPORT", json.dumps({k: v for k, v in report.items() if k != "folds"}), flush=True)
    if not passed:
        raise SystemExit(4)


def cmd_write(nw: int) -> None:
    """Evaluate ssp245, save the full prediction, and write host-format parquet."""
    pattern = np.load(WORK / "pattern.npy", mmap_mode="r")
    pred, _libs, _info, _residual = evaluate_target(
        "ssp245", pattern, nw, output=OUT / f"pred_ssp245_{STEM}.npy")
    frame = S.to_frame(pred)
    out = OUT / NAME
    frame.to_parquet(out, index=False)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"WROTE {out} sha256 {digest}", flush=True)


def _smoke_year_metrics(target: str, year: int, pattern: np.ndarray) -> dict:
    """Daily truth-vs-member-mean metrics on a small grid, without official indices."""
    ctx = _CTX
    ti = int(np.nonzero(ctx["years"] == year)[0][0])
    ndays = 364 if year == LAST_YEAR else 365
    rows = ctx["ttm"][ti]
    shape = ctx["grid_shape"]
    raw_sum = np.zeros((3, ndays) + shape, dtype=np.float32)
    for src, source_year, _ in rows:
        ds = cache_year(src, int(source_year), ndays=ndays, cell_slice=ctx["cell_slice"])
        ys = _year_slice(ds, int(source_year))
        if len(ys) != ndays:
            raise RuntimeError(f"smoke day mismatch {src} {source_year} -> {year}")
        for vi, var in enumerate(TVARS):
            raw_sum[vi] += ds[var].values[ys]
    truth_ds = cache_year(target, year, ndays=ndays, cell_slice=ctx["cell_slice"])
    tys = _year_slice(truth_ds, year)
    month = truth_ds["time"].dt.month.values[tys] - 1
    doy = _doy(truth_ds["time"].values[tys])
    land = ctx["land"]
    before, after, correction = [], [], []
    for vi, var in enumerate(TVARS):
        truth = np.asarray(truth_ds[var].values[tys], dtype=np.float64)
        raw_mean = raw_sum[vi].astype(np.float64) / len(rows)
        shift = np.asarray(ctx["bm"][ti, month, vi], dtype=np.float64)
        pat = np.asarray(pattern[doy, vi], dtype=np.float64) * ctx["gmt"][ti]
        rb = truth - raw_mean - shift
        ra = rb - pat
        before.append(float(np.sqrt(np.mean(rb[:, land] ** 2))))
        after.append(float(np.sqrt(np.mean(ra[:, land] ** 2))))
        correction.append(float(np.sqrt(np.mean(pat[:, land] ** 2))))
    return {"year": year, "days": ndays, "members": len(rows),
            "rms_before": before, "rms_after": after, "correction_rms": correction}


def _set_smoke_context(target: str, pattern: np.ndarray,
                       cell_slice: tuple[int, int, int, int]) -> None:
    libs, years, ttm, bm, _info = pattern_plan(target, cell_slice)
    a, b, c, d = cell_slice
    _CTX.clear()
    _CTX.update(target=target, years=years, ttm=ttm, bm=bm,
                gmt=target_dgmt(libs, target), pattern=pattern,
                cell_slice=cell_slice, grid_shape=(b - a, d - c),
                land=S.MASK[a:b, c:d] >= 0, collect_residual=False)


def cmd_smoke(nw: int) -> None:
    """Small-grid fit on ssp370 plus 2050/2100 reconstruction checks."""
    WORK.mkdir(parents=True, exist_ok=True)
    cell_slice = (40, 56, 0, 16)
    raw_path = WORK / "smoke_raw_pattern_ssp370.npy"
    fit_pattern("ssp370", nw, raw_path, cell_slice=cell_slice)
    raw = np.load(raw_path, mmap_mode="r")
    _set_smoke_context("ssp370", raw, cell_slice)
    train_metrics = [_smoke_year_metrics("ssp370", y, raw) for y in (2050, 2100)]
    _set_smoke_context("ssp245", raw, cell_slice)
    final_metrics = [_smoke_year_metrics("ssp245", y, raw) for y in (2050, 2100)]
    edge_a = cache_year("ssp126", 2100, ndays=365, cell_slice=cell_slice)
    edge_b = cache_year("ssp126", 2049, ndays=364, cell_slice=cell_slice)
    edge_days = [int((edge_a["time"].dt.year == 2100).sum()),
                 int((edge_b["time"].dt.year == 2049).sum())]
    if edge_days != [365, 364]:
        raise RuntimeError(f"2100 edge handling failed: {edge_days}")
    if [m["days"] for m in train_metrics + final_metrics] != [365, 364, 365, 364]:
        raise RuntimeError("target-day count check failed")
    report = {"train_ssp370": train_metrics, "final_ssp245": final_metrics,
              "edge_days": edge_days, "cell_slice": cell_slice}
    (WORK / "smoke_report.json").write_text(json.dumps(report, indent=1))
    print("SMOKE-METRICS", json.dumps(report), flush=True)
    print("SMOKE PASS", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("fit", "loso", "write", "smoke"))
    parser.add_argument("workers", nargs="?", type=int, default=8)
    args = parser.parse_args()
    if args.mode == "fit":
        cmd_fit(args.workers)
    elif args.mode == "loso":
        cmd_loso(args.workers)
    elif args.mode == "write":
        cmd_write(args.workers)
    else:
        cmd_smoke(args.workers)


if __name__ == "__main__":
    main()
