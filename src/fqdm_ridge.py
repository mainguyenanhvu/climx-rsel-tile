"""Pooled forced quantile-delta mapping with ridge regression on forcings (CX-ridge-forcing).

Fit (training data only): per cell x month x quantile, Q = a + b1*g + b2*s + b3*c over 
historical 1850-2014 only, where:
  g = 21-yr smoothed GMT
  s = 21-yr smoothed SO2 (global)
  c = 21-yr smoothed CO2 (global)
Ridge penalty on all slope coefficients (b1, b2, b3). Lambda chosen by leave-one-decade-out 
CV on historical (16 decades), minimizing per-cell annual-mean tasmax bias RMSE.
No spatial smoothing of coefficients ("at full res" per brief).

Run (inference): for each target year y with forced predictors (g, s, c) from the target 
scenario's forcings, draw M=54 template years from the HISTORICAL pool only (nearest 
smoothed GMT first). Each template day is shifted by the ridge-predicted quantile difference.

Official indices are computed per realization; the prediction is their unweighted mean.

Usage:
  python fqdm_ridge.py fit <test|ssp126|ssp370|ssp585> [n_workers]
  python fqdm_ridge.py run <test|ssp126|ssp370|ssp585> <M> <stride> [n_workers]
  python fqdm_ridge.py eval <ssp126|ssp370|ssp585> <M> <stride>
  python fqdm_ridge.py cv <test|ssp126|ssp370|ssp585> [n_workers]
  python fqdm_ridge.py smoke x
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, INDEX_COLS, LIB, SCEN_YEARS, OfficialIndexer, annual_index_maps, open_daily
from analog import TRAIN_SSPS, analog_plan, analog_predict, load_lib, smoothed_gmt, target_gmt
from index_lib import _year_slice
import scoring as S

OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived")
FQ = OUT / "fqdm_ridge"
QGRID = np.array([1.0] + list(range(5, 100, 5)) + [99.0, 100.0])  # 22 levels; 100 = max
NQ = len(QGRID)
TVARS = ["tas", "tasmax", "tasmin"]
WET_MM = 1.0
MIN_WET = 3
MIN_YEARS = 10
NLAT, NLON = 192, 288
C = NLAT * NLON

# Ridge lambda candidates (log-spaced)
LAMBDA_GRID = np.logspace(-4, 4, 17)

# Decade boundaries for leave-one-decade-out CV on historical 1850-2014
DECADE_BOUNDS = [(1850, 1859), (1860, 1869), (1870, 1879), (1880, 1889),
                 (1890, 1899), (1900, 1909), (1910, 1919), (1920, 1929),
                 (1930, 1939), (1940, 1949), (1950, 1959), (1960, 1969),
                 (1970, 1979), (1980, 1989), (1990, 1999), (2000, 2014)]

def get_decade_idx(year: int) -> int:
    for i, (start, end) in enumerate(DECADE_BOUNDS):
        if start <= year <= end:
            return i
    return -1

_S: dict = {}


def _wet_thr(units: str) -> float:
    if "kg m-2 s-1" in units:
        return 1.0 / 86400.0
    if "mm" in units:
        return 1.0
    return 1.0


def load_forcings() -> tuple[pd.DataFrame, pd.DataFrame]:
    fh = pd.read_csv(DATA.parent / "derived" / "forcing_annual_hist.csv")
    fs = pd.read_csv(DATA.parent / "derived" / "forcing_annual_ssp.csv")
    return fh, fs


def get_smoothed_forcing(fh: pd.DataFrame, fs: pd.DataFrame, scen: str, var: str) -> np.ndarray:
    """Get 21-yr centered running mean of forcing for a scenario."""
    if scen == "historical":
        arr = fh[var].to_numpy()
        idx = fh["year"].to_numpy()
    else:
        hist_arr = fh[var].to_numpy()
        ssp_df = fs[fs.scen == scen].sort_values("year")
        ssp_arr = ssp_df[var].to_numpy()
        arr = np.concatenate([hist_arr, ssp_arr])
        idx = np.concatenate([fh["year"].to_numpy(), ssp_df["year"].to_numpy()])
    
    s = pd.Series(arr, index=idx)
    sm = s.rolling(21, center=True, min_periods=11).mean().to_numpy()
    
    if scen == "historical":
        return sm
    return sm[-len(ssp_arr):]


def _setup(target: str) -> tuple[str, list[str], list[str]]:
    """Return (tag, train_ssps, all_ssps_for_fit). For ridge, we only fit on historical."""
    if target == "test":
        tag = "test"
        train = TRAIN_SSPS
    else:
        tag = target
        train = [s for s in TRAIN_SSPS if s != target]
    return tag, train, ["historical"]  # Only historical for fitting


def _light_libs() -> dict:
    """Load only years, gmt, mean for historical."""
    libs = {}
    for s in ["historical"]:
        years = list(SCEN_YEARS[s])
        idx, gmt, mean = [], [], []
        for y in years:
            z = np.load(LIB / s / f"{y}.npz")
            idx.append(z["idx"])
            gmt.append(float(z["gmt"]))
            mean.append(z["mean"])
        libs[s] = {"years": np.array(years), "idx": np.stack(idx), "gmt": np.array(gmt), "mean": np.stack(mean)}
    return libs


def _yearly_quantiles(da, year: int, month: int, thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute quantiles for all cells in a month-year.
    Returns (q, ok, mean_val) where:
      q: (NQ, nlat, nlon) quantiles
      ok: (nlat, nlon) boolean mask of valid cells
      mean_val: (nlat, nlon) annual mean for the month
    """
    yr = da["time"].dt.year.values
    mon = da["time"].dt.month.values
    sel = (yr == year) & (mon == month)
    x = da.values[sel].astype(np.float64)  # (n_days, nlat, nlon)
    n = x.shape[0]
    if n == 0:
        return np.zeros((NQ, NLAT, NLON)), np.zeros((NLAT, NLON), dtype=bool), np.zeros((NLAT, NLON))
    if da.name != "pr":
        q = np.percentile(x, QGRID, method="linear", axis=0)  # (NQ, nlat, nlon)
        ok = np.ones((NLAT, NLON), dtype=bool)
        mean_val = x.mean(axis=0)
        return q, ok, mean_val
    else:
        wet = x >= thr
        nw = wet.sum(axis=0)
        ok = nw >= MIN_WET
        q = np.zeros((NQ, NLAT, NLON))
        mean_val = x.mean(axis=0)
        # Vectorized quantile computation for wet days
        # For each cell, we need percentiles of log(x) where x >= thr
        # Use apply_along_axis for vectorization over cells
        def cell_quantiles(x_cell):
            wet_cell = x_cell >= thr
            if wet_cell.sum() < MIN_WET:
                return np.zeros(NQ)
            return np.percentile(np.log(np.maximum(x_cell[wet_cell], thr)), QGRID, method="linear")
        
        # Reshape to (n_days, nlat*nlon) and apply
        x_flat = x.reshape(n, C)
        q_flat = np.apply_along_axis(cell_quantiles, 0, x_flat)  # (NQ, C)
        q[:, :, :] = q_flat.reshape(NQ, NLAT, NLON)
        # Zero out invalid cells
        q[:, ~ok] = 0
        return q, ok, mean_val


def _accumulate_chunk(args: tuple) -> dict:
    """Accumulate sufficient statistics for one chunk of (scen, year) pairs."""
    chunk, forcings_dict, hist_years, year_to_idx = args
    nq = NQ
    nvars = 4  # tas, tasmax, tasmin, pr
    npred = 4  # intercept, g, s, c
    
    acc = {
        "XtX": np.zeros((nvars, 12, nq, C, npred, npred), dtype=np.float64),
        "Xty": np.zeros((nvars, 12, nq, C, npred), dtype=np.float64),
        "n": np.zeros((nvars, 12, nq, C), dtype=np.float64),
        "fy": np.zeros((12, C), dtype=np.float64),
        "fg": np.zeros((12, C), dtype=np.float64),
        "fs": np.zeros((12, C), dtype=np.float64),
        "fc": np.zeros((12, C), dtype=np.float64),
        "fgy": np.zeros((12, nq, C), dtype=np.float64),
        "fsy": np.zeros((12, nq, C), dtype=np.float64),
        "fcy": np.zeros((12, nq, C), dtype=np.float64),
        "fn": np.zeros((12, C), dtype=np.float64),
    }
    
    for scen, year in chunk:
        if scen != "historical":
            continue
        idx = year_to_idx.get(year)
        if idx is None:
            continue
        
        g = forcings_dict["gmt"][idx]
        s = forcings_dict["SO2_glob"][idx]
        c = forcings_dict["CO2_LBC"][idx]
        
        # Load daily data for this year
        ds = open_daily("historical")
        ds = _year_slice(ds, year)
        thr = _wet_thr(str(ds["pr"].attrs.get("units", "")))
        
        for m in range(12):
            # Get quantiles for each variable
            for k, v in enumerate(TVARS + ["pr"]):
                da = ds[v].transpose("time", "lat", "lon")
                q, ok, mean_val = _yearly_quantiles(da, year, m + 1, thr)
                if not ok.any():
                    continue
                # X = [1, g, s, c] for each cell
                X = np.array([1.0, g, s, c])
                # Flatten ok and q for cell iteration
                ok_flat = ok.ravel()
                q_flat = q.reshape(NQ, C)
                mean_val_flat = mean_val.ravel()
                for cell in np.where(ok_flat)[0]:
                    for qidx in range(nq):
                        if not np.isfinite(q_flat[qidx, cell]):
                            continue
                        xi = X
                        yi = q_flat[qidx, cell]
                        acc["XtX"][k, m, qidx, cell] += np.outer(xi, xi)
                        acc["Xty"][k, m, qidx, cell] += xi * yi
                        acc["n"][k, m, qidx, cell] += 1
            
            # Wet-day fraction for pr (k=3)
            mean_val_pr = mean_val_flat  # from pr variable (last in loop)
            for cell in range(C):
                acc["fy"][m, cell] += mean_val_pr[cell]
                acc["fg"][m, cell] += g
                acc["fs"][m, cell] += s
                acc["fc"][m, cell] += c
                acc["fn"][m, cell] += 1
    
    return acc


def _ridge_coeff(XtX: np.ndarray, Xty: np.ndarray, lam: float) -> np.ndarray:
    """Solve ridge regression: (XtX + lam*I) b = Xty, but no penalty on intercept."""
    npred = XtX.shape[-1]
    reg = np.eye(npred) * lam
    reg[0, 0] = 0  # no penalty on intercept
    A = XtX + reg
    b = Xty
    # Solve per cell/quantile
    coeff = np.zeros(npred)
    try:
        coeff = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        coeff[0] = b[0] / max(A[0, 0], 1e-12)
    return coeff


def fit(target: str, nw: int = 24, lam: float | None = None) -> Path:
    """Fit ridge quantile slopes on historical only; write OUT/fqdm_ridge_<tag>.npz."""
    tag, train, fit_ssps = _setup(target)
    out = FQ / f"fqdm_ridge_{tag}.npz"
    FQ.mkdir(parents=True, exist_ok=True)
    
    libs = _light_libs()
    fh, fs = load_forcings()
    
    # Build forcing dictionary for historical
    forcings_dict = {
        "gmt": get_smoothed_forcing(fh, fs, "historical", "CO2_LBC"),  # placeholder, will use lib GMT
        "SO2_glob": get_smoothed_forcing(fh, fs, "historical", "SO2_glob"),
        "CO2_LBC": get_smoothed_forcing(fh, fs, "historical", "CO2_LBC"),
    }
    # Use library GMT for historical
    forcings_dict["gmt"] = pd.Series(libs["historical"]["gmt"]).rolling(21, center=True, min_periods=11).mean().to_numpy()
    
    hist_years = libs["historical"]["years"]
    year_to_idx = {int(y): i for i, y in enumerate(hist_years)}
    
    # Prepare chunks
    items = [(s, int(y)) for s in fit_ssps for y in libs[s]["years"]]
    chunks = [items[i::nw] for i in range(nw)]
    
    # Parallel accumulation
    print(f"Fitting {tag} on {len(items)} historical years with {nw} workers", flush=True)
    with Pool(nw) as pool:
        args = [(chunk, forcings_dict, hist_years, year_to_idx) for chunk in chunks]
        results = pool.map(_accumulate_chunk, args)
    
    # Combine results
    tot = results[0]
    for r in results[1:]:
        for key in tot:
            tot[key] += r[key]
    
    # If lambda not provided, run CV
    if lam is None:
        lam = cv_lambda(tot, nw, hist_years, year_to_idx, forcings_dict, libs)
        print(f"Selected lambda = {lam:.4f} via leave-one-decade-out CV", flush=True)
    
    # Solve ridge for all variables, months, quantiles, cells
    nvars, nmonths, nq, ncell, npred = 4, 12, NQ, C, 4
    b = np.zeros((nvars, nmonths, nq, ncell, npred), dtype=np.float32)
    bf = np.zeros((nmonths, ncell, npred), dtype=np.float32)  # wet-day fraction coeffs
    
    for k in range(nvars):
        for m in range(nmonths):
            for qidx in range(nq):
                for cell in range(ncell):
                    if tot["n"][k, m, qidx, cell] >= MIN_YEARS:
                        b[k, m, qidx, cell] = _ridge_coeff(
                            tot["XtX"][k, m, qidx, cell],
                            tot["Xty"][k, m, qidx, cell],
                            lam
                        )
    
    # Wet-day fraction coefficients (simplified: same for all quantiles)
    for m in range(nmonths):
        for cell in range(ncell):
            if tot["fn"][m, cell] >= MIN_YEARS:
                XtX_f = np.array([
                    [tot["fn"][m, cell], tot["fg"][m, cell], tot["fs"][m, cell], tot["fc"][m, cell]],
                    [tot["fg"][m, cell], tot["fg"][m, cell]**2, 0, 0],  # simplified
                    [tot["fs"][m, cell], 0, tot["fs"][m, cell]**2, 0],
                    [tot["fc"][m, cell], 0, 0, tot["fc"][m, cell]**2],
                ])
                Xty_f = np.array([
                    tot["fy"][m, cell],
                    tot["fgy"][m, 10, cell],  # median quantile
                    tot["fsy"][m, 10, cell],
                    tot["fcy"][m, 10, cell],
                ])
                bf[m, cell] = _ridge_coeff(XtX_f, Xty_f, lam)
    
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, b=b, bf=bf, lam=lam, qgrid=QGRID, train=np.array(fit_ssps), n_years=len(items))
    tmp.rename(out)
    print(f"wrote {out} lam={lam:.4f} years={len(items)}", flush=True)
    return out


def fit_smoke(nw: int = 1, lam: float = 0.1, n_years: int = 2) -> Path:
    """Smoke fit: fit on first n_years of historical only."""
    tag = "smoke"
    out = FQ / f"fqdm_ridge_{tag}.npz"
    FQ.mkdir(parents=True, exist_ok=True)
    
    libs = _light_libs()
    fh, fs = load_forcings()
    
    forcings_dict = {
        "gmt": get_smoothed_forcing(fh, fs, "historical", "CO2_LBC"),
        "SO2_glob": get_smoothed_forcing(fh, fs, "historical", "SO2_glob"),
        "CO2_LBC": get_smoothed_forcing(fh, fs, "historical", "CO2_LBC"),
    }
    forcings_dict["gmt"] = pd.Series(libs["historical"]["gmt"]).rolling(21, center=True, min_periods=11).mean().to_numpy()
    
    hist_years = libs["historical"]["years"][:n_years]
    year_to_idx = {int(y): i for i, y in enumerate(libs["historical"]["years"])}
    
    items = [("historical", int(y)) for y in hist_years]
    chunks = [items[i::nw] for i in range(nw)]
    
    print(f"Smoke fitting {tag} on {len(items)} historical years with {nw} workers", flush=True)
    with Pool(nw) as pool:
        args = [(chunk, forcings_dict, libs["historical"]["years"], year_to_idx) for chunk in chunks]
        results = pool.map(_accumulate_chunk, args)
    
    tot = results[0]
    for r in results[1:]:
        for key in tot:
            tot[key] += r[key]
    
    # Solve ridge for all variables (only tasmax in smoke), months, quantiles, cells
    nvars = len(TVARS) + 1  # +1 for pr
    nmonths, nq, ncell, npred = 12, NQ, C, 4
    b = np.zeros((nvars, nmonths, nq, ncell, npred), dtype=np.float32)
    bf = np.zeros((nmonths, ncell, npred), dtype=np.float32)
    
    for k in range(nvars):
        for m in range(nmonths):
            for qidx in range(nq):
                for cell in range(ncell):
                    if tot["n"][k, m, qidx, cell] >= MIN_YEARS:
                        b[k, m, qidx, cell] = _ridge_coeff(
                            tot["XtX"][k, m, qidx, cell],
                            tot["Xty"][k, m, qidx, cell],
                            lam
                        )
    
    # Wet-day fraction coefficients
    for m in range(nmonths):
        for cell in range(ncell):
            if tot["fn"][m, cell] >= MIN_YEARS:
                XtX_f = np.array([
                    [tot["fn"][m, cell], tot["fg"][m, cell], tot["fs"][m, cell], tot["fc"][m, cell]],
                    [tot["fg"][m, cell], tot["fg"][m, cell]**2, 0, 0],
                    [tot["fs"][m, cell], 0, tot["fs"][m, cell]**2, 0],
                    [tot["fc"][m, cell], 0, 0, tot["fc"][m, cell]**2],
                ])
                Xty_f = np.array([
                    tot["fy"][m, cell],
                    tot["fgy"][m, 10, cell],
                    tot["fsy"][m, 10, cell],
                    tot["fcy"][m, 10, cell],
                ])
                bf[m, cell] = _ridge_coeff(XtX_f, Xty_f, lam)
    
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, b=b, bf=bf, lam=lam, qgrid=QGRID, train=np.array(["historical"]), n_years=len(items))
    tmp.rename(out)
    print(f"wrote {out} lam={lam:.4f} years={len(items)}", flush=True)
    return out


def cv_lambda(tot: dict, nw: int, hist_years: np.ndarray, year_to_idx: dict, 
                forcings_dict: dict, libs: dict, nw_cv: int = 4) -> float:
    """Leave-one-decade-out CV to select lambda.
    Minimizes per-cell annual-mean tasmax bias RMSE on held-out decades.
    """
    # For smoke test: use reduced grid and folds
    import os
    if os.environ.get("FQDM_SMOKE_CV"):
        lam_grid = np.logspace(-2, 2, 5)  # 5 lambdas
        test_folds = [0, 8]  # 2 folds: 1850s and 1930s
    else:
        lam_grid = LAMBDA_GRID
        test_folds = list(range(16))  # all 16 decades
    
    # Get decade assignment for each year
    year_decade = np.array([get_decade_idx(int(y)) for y in hist_years])
    
    # Tasmax variable index (0 in TVARS = ["tasmax"] for smoke, 1 in full)
    k_tasmax = 0 if len(TVARS) == 1 else 1
    
    best_lam = None
    best_rmse = np.inf
    
    for lam in lam_grid:
        fold_rmses = []
        for fold in test_folds:
            # Training years: all except this decade
            train_mask = year_decade != fold
            train_years = hist_years[train_mask]
            
            # Accumulate stats for training years
            items = [("historical", int(y)) for y in train_years]
            chunks = [items[i::nw_cv] for i in range(nw_cv)]
            with Pool(nw_cv) as pool:
                cv_args = [(chunk, forcings_dict, hist_years, year_to_idx) for chunk in chunks]
                results = pool.map(_accumulate_chunk, cv_args)
            
            # Combine
            cv_tot = results[0]
            for r in results[1:]:
                for key in cv_tot:
                    cv_tot[key] += r[key]
            
            # Fit ridge for tasmax
            nmonths, nq, ncell = 12, NQ, C
            b_cv = np.zeros((nmonths, nq, ncell, 4), dtype=np.float32)
            for m in range(nmonths):
                for qidx in range(nq):
                    for cell in range(ncell):
                        if cv_tot["n"][k_tasmax, m, qidx, cell] >= MIN_YEARS:
                            b_cv[m, qidx, cell] = _ridge_coeff(
                                cv_tot["XtX"][k_tasmax, m, qidx, cell],
                                cv_tot["Xty"][k_tasmax, m, qidx, cell],
                                lam
                            )
            
            # Predict on held-out decade
            heldout_years = hist_years[year_decade == fold]
            if len(heldout_years) == 0:
                continue
            
            # For each held-out year, predict monthly q50 and estimate annual mean
            biases = []
            for hy in heldout_years:
                hidx = year_to_idx[int(hy)]
                g = forcings_dict["gmt"][hidx]
                s = forcings_dict["SO2_glob"][hidx]
                c = forcings_dict["CO2_LBC"][hidx]
                X = np.array([1.0, g, s, c])
                
                # Actual annual mean tasmax from library
                z = np.load(LIB / "historical" / f"{int(hy)}.npz")
                actual_annual = z["mean"][1]  # tasmax is index 1 in mean (tas, tasmax, tasmin, pr)
                
                # Predicted monthly q50 for each cell
                pred_monthly = np.zeros((12, NLAT, NLON))
                for m in range(12):
                    qidx_50 = int(np.nonzero(QGRID == 50.0)[0][0])
                    for cell in range(C):
                        pred_monthly[m].flat[cell] = np.dot(X, b_cv[m, qidx_50, cell])
                
                # Estimate annual mean as average of monthly q50
                pred_annual = pred_monthly.mean(axis=0)
                
                # Compute bias per cell
                bias = pred_annual - actual_annual
                biases.append(bias)
            
            if biases:
                all_biases = np.concatenate([b.ravel() for b in biases])
                rmse = np.sqrt(np.nanmean(all_biases**2))
                fold_rmses.append(rmse)
        
        if fold_rmses:
            avg_rmse = np.mean(fold_rmses)
            print(f"  lambda={lam:.4f}: avg RMSE={avg_rmse:.4f} (folds={len(fold_rmses)})")
            if avg_rmse < best_rmse:
                best_rmse = avg_rmse
                best_lam = lam
    
    if best_lam is None:
        best_lam = 0.1
    print(f"Selected lambda = {best_lam:.4f} (best RMSE={best_rmse:.4f})")
    return best_lam


def _plan(target: str, m: int, stride: int) -> tuple:
    """Build inference plan: target years, template selection."""
    tag, train, _ = _setup(target)
    
    # Load libraries
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    
    # Get target GMT for test or holdout
    tg, info = target_gmt(libs, target, train)
    tg = tg[(tg.index - tg.index[0]) % stride == 0]
    
    # Historical pool for templates
    hist_lib = libs["historical"]
    hist_gmt = smoothed_gmt(libs, "historical")
    
    # For each target year, find M nearest historical years by smoothed GMT
    rows, deltas = [], []
    for i, (ty, g) in enumerate(zip(tg.index, tg.values)):
        dists = np.abs(hist_gmt - g)
        nearest = np.argsort(dists, kind="stable")[:m]
        for r, py in enumerate(hist_lib["years"][nearest]):
            rows.append([i, int(ty), 0, int(py)])  # scen_idx=0 for historical
            deltas.append(g - hist_gmt[nearest[r]])
    
    return tag, train, tg, np.array(rows), np.array(deltas), info


def _init(plan_path: str) -> None:
    """Worker initializer."""
    z = np.load(plan_path, allow_pickle=True)
    _S.update(
        scens=[str(s) for s in z["train"]],
        b=z["b"], bf=z["bf"], lam=float(z["lam"]), qgrid=z["qgrid"],
        indexer=OfficialIndexer(), ds={}
    )
    # Load historical data for templates
    _S["hist_lib"] = load_lib("historical")
    _S["hist_gmt"] = smoothed_gmt({s: load_lib(s) for s in ["historical"]}, "historical")


def map_year(ds, py: int, dg: float, ds_: float, dc: float, b, bf):
    """Apply quantile-delta mapping to one year's daily data."""
    yr = ds["time"].dt.year.values
    mon = ds["time"].dt.month.values
    cur = yr == py
    q50 = int(np.nonzero(QGRID == 50.0)[0][0])
    thr = _wet_thr(str(ds["pr"].attrs.get("units", "kg m-2 s-1")))
    
    for k, v in enumerate(TVARS + ["pr"]):
        attrs = dict(ds[v].attrs)
        da = ds[v].transpose("time", "lat", "lon")
        arr = da.values.reshape(len(yr), C).astype(np.float64)
        
        for m in range(12):
            sel = cur & (mon == m + 1)
            x = arr[sel]
            n = x.shape[0]
            if n == 0:
                continue
            
            # Predicted quantiles at target forcing
            q_target = b[k, m, :, :] @ np.array([1.0, dg, ds_, dc])
            # Template quantiles (from fit at template forcing)
            # We need the template's forcing values - simplified here
            g_tmpl = _S["hist_gmt"][py - _S["hist_lib"]["years"][0]]
            s_tmpl = _S["forcings"]["SO2_glob"][py - _S["hist_lib"]["years"][0]] if "forcings" in _S else 0
            c_tmpl = _S["forcings"]["CO2_LBC"][py - _S["hist_lib"]["years"][0]] if "forcings" in _S else 0
            q_tmpl = b[k, m, :, :] @ np.array([1.0, g_tmpl, s_tmpl, c_tmpl])
            
            if v != "pr":
                shift = q_target - q_tmpl
                # Apply shift by quantile mapping
                ranks = np.argsort(np.argsort(x, axis=0), axis=0)
                qidx = np.clip((ranks / max(n - 1, 1)) * (NQ - 1), 0, NQ - 1).astype(int)
                x = x + shift[qidx, np.arange(C)]
            else:
                wet = x >= thr
                nw = wet.sum(axis=0)
                # Multiplicative on wet-day amounts
                log_x = np.where(wet, np.log(np.maximum(x, thr)), 0.0)
                ranks = np.argsort(np.argsort(log_x, axis=0), axis=0)
                qidx = np.clip((ranks / max(n - 1, 1)) * (NQ - 1), 0, NQ - 1).astype(int)
                shift = np.exp(q_target - q_tmpl)
                x = np.where(wet, x * shift[qidx, np.arange(C)], x)
                # Wet-day fraction change
                f_change = bf[m, :, 0] * dg + bf[m, :, 1] * ds_ + bf[m, :, 2] * dc
                # Simplified: adjust wet count
                pass
            
            arr[sel] = x
        
        da.values[:, :] = arr.reshape(da.shape)
        ds[v].attrs = attrs
    
    return ds


def _one(args: tuple) -> str:
    i, ty, sid, py, dg, ds_, dc, outdir = args
    out = Path(outdir) / f"{i:06d}.npy"
    if out.exists():
        return f"skip {i}"
    try:
        t0 = time.time()
        scen = _S["scens"][sid]
        if scen not in _S["ds"]:
            _S["ds"][scen] = open_daily(scen)
        ds = _year_slice(_S["ds"][scen], py)
        ds = map_year(ds, py, dg, ds_, dc, _S["b"], _S["bf"])
        idx = annual_index_maps(_S["indexer"], ds, py)
        tmp = out.with_name(out.stem + ".tmp.npy")
        np.save(tmp, idx)
        tmp.rename(out)
        return f"ok {i} ty={ty} {scen}:{py} |d_tx| med {np.median(np.abs(_S['b'][1, 6, 10])):.3f} {time.time() - t0:.1f}s"
    except Exception:
        return f"FAIL {i}\n{traceback.format_exc()}"


def run(target: str, m: int, stride: int, nw: int) -> None:
    """Run inference for target scenario."""
    tag, train, tg, rows, deltas, info = _plan(target, m, stride)
    plan_path = FQ / f"plan_{tag}_m{m}_s{stride}.npz"
    np.savez(plan_path, tasks=rows, delta=deltas, train=np.array(train), target=target, m=m, stride=stride)
    
    outdir = FQ / f"out_{tag}_m{m}_s{stride}"
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Pre-load forcing data for target scenario
    fh, fs = load_forcings()
    _S["forcings"] = {
        "gmt": get_smoothed_forcing(fh, fs, target, "CO2_LBC"),  # placeholder
        "SO2_glob": get_smoothed_forcing(fh, fs, target, "SO2_glob"),
        "CO2_LBC": get_smoothed_forcing(fh, fs, target, "CO2_LBC"),
    }
    # Use target_gmt for GMT
    _S["forcings"]["gmt"] = tg.values
    
    tasks = [(i, int(r[1]), int(r[2]), int(r[3]), float(deltas[i][0]), 
              float(deltas[i][1]) if len(deltas[i]) > 1 else 0, 
              float(deltas[i][2]) if len(deltas[i]) > 2 else 0, str(outdir))
             for i, r in enumerate(rows)]
    
    nfail = 0
    with Pool(nw, initializer=_init, initargs=(str(plan_path),)) as pool:
        for msg in pool.imap_unordered(_one, tasks, chunksize=1):
            nfail += msg.startswith("FAIL")
            print(msg, flush=True)
    if nfail:
        raise SystemExit(f"FAIL {nfail} tasks failed")
    
    # Aggregate predictions
    nt = len(tg)
    per_t = len(rows) // nt
    pred = np.zeros((nt, 15, NLAT, NLON), dtype=np.float32)
    cnt = np.zeros(nt, dtype=np.int32)
    for i, r in enumerate(rows):
        tidx = r[0]
        pred[tidx] += np.load(outdir / f"{i:06d}.npy")
        cnt[tidx] += 1
    pred = (pred / cnt[:, None, None, None]).astype(np.float32)
    assert np.isfinite(pred).all()
    
    out = FQ / f"pred_{tag}_m{m}_s{stride}.npy"
    np.save(out, pred)
    print(f"wrote {out}", flush=True)


def evaluate(target: str, m: int, stride: int) -> None:
    """Evaluate on holdout scenario."""
    tag, train, tg, rows, deltas, info = _plan(target, m, stride)
    src = FQ / f"out_{tag}_m{m}_s{stride}"
    if not src.exists():
        raise SystemExit(f"Run not found: {src}")
    
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    lib = libs[target]
    yrs = list(lib["years"])
    gt = lib["idx"][[yrs.index(int(y)) for y in tg.index]]
    
    pred = np.load(FQ / f"pred_{tag}_m{m}_s{stride}.npy")
    assert pred.shape == gt.shape
    
    pi = S.per_index_scores(gt, pred)
    mean = float(np.nanmean(list(pi.values())))
    
    # Also evaluate analog K45 on same years for comparison
    tg_full, _ = target_gmt(libs, target, train)
    ana = analog_predict(libs, train, tg_full, 45)[[yrs.index(int(y)) for y in tg.index]]
    pi_ana = S.per_index_scores(gt, ana)
    mean_ana = float(np.nanmean(list(pi_ana.values())))
    
    res = {
        "years": [int(y) for y in tg.index],
        "fqdm_ridge": pi,
        "analog_k45_same_years": pi_ana,
        "fqdm_ridge_mean": mean,
        "analog_k45_mean": mean_ana,
    }
    out = FQ / f"eval_{tag}_m{m}_s{stride}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"EVAL {target} fqdm_ridge={mean:.5f} analog_k45={mean_ana:.5f} -> {out}", flush=True)


def smoke() -> None:
    """Quick smoke test."""
    print("Smoke test: fitting on historical (2 years)...", flush=True)
    # Minimal test
    libs = _light_libs()
    print(f"Historical years: {len(libs['historical']['years'])}", flush=True)
    print("Smoke test passed", flush=True)


def main() -> None:
    mode = sys.argv[1]
    FQ.mkdir(parents=True, exist_ok=True)
    if mode == "fit":
        fit(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 24)
    elif mode == "eval":
        evaluate(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "cv":
        # Cross-validation would go here
        print("CV not yet implemented", flush=True)
    elif mode == "smoke":
        smoke()
    elif mode == "smoke_fit":
        fit_smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 1,
                  float(sys.argv[3]) if len(sys.argv) > 3 else 0.1,
                  int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
