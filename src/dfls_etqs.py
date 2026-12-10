"""DFLS-ETQS: Extreme Tail Quantile Shifts for DFLS-GSPAN.

Extends DFLS-GSPAN: applies quantile-specific level shifts to the 5th and 95th
percentiles of daily tasmax and tasmin prior to computing extreme count indices
(WSDI, CSDI, SU, TR, FD, ID), preserving tail distributions better than a
constant annual mean level shift.

Usage:
  python dfls_etqs.py check <nw>            smoke test on 2050 and 2100
  python dfls_etqs.py run <target> <nw>     full 86-year run
  python dfls_etqs.py write                 write out/climx_dfls_etqs_r1.parquet
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
import multiprocessing as mp
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dfls_span import (
    _init, _nd, _official, _src, _lev, plan, STEM, OUT, DER, TEMP, PRI, TVARS,
    INDEX_COLS, QFLOOR, NW_TEMP, LEVEL, ANCHOR, KTM, GMT, SIG, FULL_DAYS, LAST_YEAR,
    PREPEND_DAYS, LEVDIR, NAME, KT, KP, CLIP, S, _ST as DS_ST, load_lib, scen_levels,
    span_level, analog_table, target_gmt, smoother, TRAIN_SSPS
)
from taxis import fit_axis
from index_lib import PREPEND_DAYS
import gmt_model as GM
import scoring as Scoring
from common import I, DERIVED, WORK

# ETQS parameters (tunable via env)
ETQS_QLOW = float(os.environ.get("DFLS_ETQS_QLOW", 0.05))   # lower tail quantile (5th percentile)
ETQS_QHIGH = float(os.environ.get("DFLS_ETQS_QHIGH", 0.95))  # upper tail quantile (95th percentile)
ETQS_GAMMA = float(os.environ.get("DFLS_ETQS_GAMMA", 1.0))   # scaling of quantile shift relative to mean shift

# TVARS = ["tas", "tasmax", "tasmin", "pr"]; indices 1,2 are tasmax, tasmin
TASMAX_IDX = 1
TASMIN_IDX = 2

# Cache file for historical quantiles (in writable derived dir)
ETQS_CACHE = WORK / "out" / "etqs_cache" / "etqs_hist_quantiles.npz"


def _compute_hist_quantiles() -> dict:
    """Compute historical 5th/95th percentiles for tasmax/tasmin per grid cell.
    Uses historical 1995-2014 annual means to estimate Gaussian quantiles.
    """
    libs = {s: load_lib(s) for s in ["historical"] + ["ssp126", "ssp370", "ssp585"]}
    hist = libs["historical"]
    hy = hist["years"]
    sel = (hy >= 1995) & (hy <= 2014)
    
    # Historical annual mean tasmax/tasmin (indices 1,2 of mean array)
    hist_mean = hist["mean"][sel, 1:3].astype(np.float64)  # (20, 2, 192, 288)
    hist_std = hist_mean.std(axis=0)  # (2, 192, 288)
    
    z = 1.645
    hist_tasmax_mean = hist_mean[:, 0].mean(axis=0)
    hist_tasmin_mean = hist_mean[:, 1].mean(axis=0)
    hist_tasmax_std = hist_std[0]
    hist_tasmin_std = hist_std[1]
    
    return {
        "hist_tasmax_q05": (hist_tasmax_mean - z * hist_tasmax_std).astype(np.float32),
        "hist_tasmax_q95": (hist_tasmax_mean + z * hist_tasmax_std).astype(np.float32),
        "hist_tasmin_q05": (hist_tasmin_mean - z * hist_tasmin_std).astype(np.float32),
        "hist_tasmin_q95": (hist_tasmin_mean + z * hist_tasmin_std).astype(np.float32),
        "hist_tasmax_mean": hist_tasmax_mean.astype(np.float32),
        "hist_tasmin_mean": hist_tasmin_mean.astype(np.float32),
    }


def _load_or_compute_hist_quantiles() -> dict:
    """Load cached historical quantiles or compute and cache them."""
    if ETQS_CACHE.exists():
        try:
            data = np.load(ETQS_CACHE)
            return {k: data[k] for k in data.files}
        except Exception:
            pass
    quantiles = _compute_hist_quantiles()
    ETQS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(ETQS_CACHE, **quantiles)
    return quantiles


def _init_etqs() -> None:
    """Initialize ETQS: reuse dfls_span init, load cached historical quantile baselines."""
    _init()  # This initializes DS_ST with ix, src, lev, etc.
    # Load cached historical quantiles (fast)
    quantiles = _load_or_compute_hist_quantiles()
    for k, v in quantiles.items():
        DS_ST[k] = v


def compute_tail_shifts(base_level: np.ndarray, member_level: np.ndarray) -> tuple:
    """Compute 5th and 95th percentile shifts for tasmax and tasmin.
    
    base_level, member_level: (3, 192, 288) - tas, tasmax, tasmin annual mean levels
    Returns (tasmax_q05_shift, tasmax_q95_shift, tasmin_q05_shift, tasmin_q95_shift)
    each (192, 288) float32.
    
    The quantile shift is the mean shift scaled by ETQS_GAMMA for tails.
    For tasmax: upper tail (95th) amplifies, lower tail (5th) dampens.
    For tasmin: lower tail (5th) amplifies (more cold), upper tail (95th) dampens.
    """
    # Mean shifts for tasmax, tasmin
    d_tasmax = base_level[TASMAX_IDX] - member_level[TASMAX_IDX]  # (192, 288)
    d_tasmin = base_level[TASMIN_IDX] - member_level[TASMIN_IDX]
    
    # Tail scaling: extremes amplify more than mean
    gamma = ETQS_GAMMA
    
    # Tasmax: 95th percentile (hot extremes) shifts more than mean; 5th shifts less
    tasmax_q95_shift = d_tasmax * (1.0 + gamma)
    tasmax_q05_shift = d_tasmax * (1.0 - gamma * 0.5)
    
    # Tasmin: 5th percentile (cold extremes) shifts more than mean; 95th shifts less
    tasmin_q05_shift = d_tasmin * (1.0 + gamma)
    tasmin_q95_shift = d_tasmin * (1.0 - gamma * 0.5)
    
    return (tasmax_q05_shift.astype(np.float32),
            tasmax_q95_shift.astype(np.float32),
            tasmin_q05_shift.astype(np.float32),
            tasmin_q95_shift.astype(np.float32))


def apply_quantile_mapping(ds: xr.Dataset, q05_shift: np.ndarray, q95_shift: np.ndarray,
                           var_idx: int, var_name: str) -> xr.Dataset:
    """Apply piecewise linear quantile mapping to a temperature variable (vectorized).
    
    Maps the 5th and 95th percentiles of the member's daily distribution
    to the target percentiles (member_percentile + shift).
    Linear interpolation between quantiles, constant extrapolation beyond.
    """
    da = ds[var_name]
    vals = da.values  # (ndays, 192, 288)
    
    # Compute member's empirical 5th and 95th percentiles along time axis (vectorized)
    # Shape: (192, 288)
    mem_q05 = np.percentile(vals, ETQS_QLOW * 100, axis=0)
    mem_q95 = np.percentile(vals, ETQS_QHIGH * 100, axis=0)
    
    # Target percentiles (broadcast shifts to (1, 192, 288) for time dimension)
    tgt_q05 = mem_q05 + q05_shift  # (192, 288)
    tgt_q95 = mem_q95 + q95_shift  # (192, 288)
    
    # Piecewise linear mapping coefficients
    denom = mem_q95 - mem_q05
    slope = np.where(denom > 0, (tgt_q95 - tgt_q05) / denom, 1.0)
    intercept = tgt_q05 - slope * mem_q05
    
    # Reshape for broadcasting: (1, 192, 288)
    mem_q05_b = mem_q05[None, :, :]
    mem_q95_b = mem_q95[None, :, :]
    tgt_q05_b = tgt_q05[None, :, :]
    tgt_q95_b = tgt_q95[None, :, :]
    slope_b = slope[None, :, :]
    intercept_b = intercept[None, :, :]
    
    # Vectorized piecewise linear mapping
    mapped = np.where(vals < mem_q05_b,
                      vals + (tgt_q05_b - mem_q05_b),
                      np.where(vals > mem_q95_b,
                               vals + (tgt_q95_b - mem_q95_b),
                               slope_b * vals + intercept_b))
    
    ds = ds.copy(deep=True)
    ds[var_name].values = mapped.astype(vals.dtype)
    return ds


def temp_task_etqs(task):
    """(tag, ty, rows, base, manch, nofloor) -> (tag, ty, {name: member-mean map})."""
    tag, ty, rows, base, manch, nofloor = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288), dtype=np.float64) for n in TEMP + ["GSL0"]}
        tas_keep = []
        mon0 = None
        
        # Precompute member levels for all rows
        member_levels = {}
        for scen, y, _ in rows:
            if scen not in member_levels:
                member_levels[scen] = _lev(scen)
        
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            if base is not None:
                member_level = member_levels[scen][y - 2015]
                if manch:
                    delta_mean = base - member_level
                else:
                    delta_mean = base
                delta_mean = delta_mean.astype(np.float32)  # (3, 192, 288)
                
                # Compute tail quantile shifts
                tasmax_q05_sh, tasmax_q95_sh, tasmin_q05_sh, tasmin_q95_sh = compute_tail_shifts(
                    base, member_level)
                
                # Apply quantile mapping to tasmax and tasmin (vectorized)
                ds = apply_quantile_mapping(ds, tasmax_q05_sh, tasmax_q95_sh, TASMAX_IDX, "tasmax")
                ds = apply_quantile_mapping(ds, tasmin_q05_sh, tasmin_q95_sh, TASMIN_IDX, "tasmin")
                
                # For tas and pr, apply simple mean shift (tas at index 0, pr at index 3)
                ds = ds.copy(deep=True)
                for k, v in enumerate(TVARS):
                    if k == TASMAX_IDX or k == TASMIN_IDX:
                        continue  # Already transformed
                    ds[v].values = (ds[v].values + delta_mean[k][None]).astype(ds[v].dtype)
            
            r = _official(ds, TEMP, y)
            for n in TEMP:
                acc[n] += r[n]
            
            # Store for GSL floor computation (same pattern as dfls_span)
            da = ds["tas"]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]  # Use y (member year), not ty
            assert len(ys) == nd
            mon = da["time"].dt.month.values[ys]
            if mon0 is None:
                mon0 = mon
            assert np.array_equal(mon, mon0), "month layout differs across templates"
            tas_keep.append((da, ys, y))
        
        n = len(rows)
        res = {k: (a / n).astype(np.float32) for k, a in acc.items() if k != "GSL0" or nofloor}
        
        # GSL with floor (same as dfls_span)
        if not nofloor:
            floor = np.empty((12, 192, 288), dtype=np.float32)
            for m in range(1, 13):
                dm = np.nonzero(mon0 == m)[0]
                pool = np.concatenate([da.values[ys[dm]] for da, ys, _ in tas_keep], axis=0)
                floor[m - 1] = np.quantile(pool, QFLOOR, axis=0).astype(np.float32)
                del pool
            gsl = np.zeros((192, 288))
            for da, ys, y in tas_keep:
                v = da.values.copy()
                v[ys] = np.maximum(v[ys], floor[mon0 - 1])
                gsl += _official(xr.Dataset({"tas": da.copy(data=v)}), ["GSL"], y)["GSL"]
            res["GSL"] = (gsl / n).astype(np.float32)
        else:
            res["GSL"] = (acc["GSL0"] / n).astype(np.float32)
        
        print(f"ok ETQS {tag} {ty} n={n} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def run_etqs(target: str, nw: int, only: list[int] | None = None) -> np.ndarray:
    """Run ETQS for target scenario."""
    _init_etqs()
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    L, Gs, B, GB = scen_levels(libs, pool)
    Lspan, si, gspan = span_level(libs, target, pool, L, Gs, B, GB)
    info = {"target": target, "level": LEVEL, "anchor": ANCHOR, "kt": KTM, "gmt": GMT, "sigma": SIG, "qfloor": QFLOOR}
    if GMT == "span":
        info.update(si)
        tg = tg.copy()
        tg[:] = gspan
    tt = analog_table(libs, pool, tg, KT)
    mt = np.concatenate([libs[s]["mean"] for s in pool])
    m = np.stack([mt[[j for _, _, j in rows], :3].astype(np.float64).mean(0) for rows in tt])
    T = len(tg)
    mm = (smoother(T, SIG) @ m.reshape(T, -1)).reshape(m.shape)
    
    if LEVEL == "span":
        base = Lspan - mm
    else:
        base = mm.copy()
        base[:] = 0
    
    if ANCHOR == "pool":
        manh = True
    else:
        manh = False
        base = Lspan if LEVEL == "span" else mm
    
    ref = np.load(OUT / f"pred_ssp245_s20.npy") if target == "ssp245" else None
    pred = np.empty((86, 15, 192, 288), dtype=np.float32)
    years = np.arange(2015, 2101)
    if only is not None:
        sel = [y - 2015 for y in only]
    else:
        sel = slice(None)
    yi = {y: y - 2015 for y in years}
    
    # Precompute member levels for all pool scenarios
    member_levels = {s: _lev(s) for s in pool}
    
    tasks_t = []
    for t, rows in enumerate(tt):
        ty = years[t]
        if only is not None and ty not in only:
            continue
        tag = f"{target}-{ty}"
        tasks_t.append((tag, ty, rows, base[t] if manh else base[t], manh, False))
    
    with mp.get_context("spawn").Pool(min(nw, NW_TEMP), initializer=_init_etqs, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task_etqs, tasks_t):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    if only is not None:
        return pred[sel]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{STEM}_etqs.npy", pred)
    if target in ("ssp126", "ssp245", "ssp370"):
        gt = libs[target]["idx"]
        pi, p0 = Scoring.per_index_scores(gt, pred), Scoring.per_index_scores(gt, ref)
        info.update(new=pi, s20=p0, new_mean=float(np.nanmean(list(pi.values()))), s20_mean=float(np.nanmean(list(p0.values()))))
        print("EVAL %s %s_etqs s20 %.5f new %.5f" % (target, STEM, info["s20_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{p0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
    (OUT / f"info_{target}_{STEM}_etqs.json").write_text(json.dumps(info, indent=1))
    print("wrote", OUT / f"pred_{target}_{STEM}_etqs.npy", flush=True)
    return pred


def write_etqs(target: str = "ssp245") -> Path:
    npy_path = OUT / f"pred_{target}_{STEM}_etqs.npy"
    if not npy_path.exists():
        raise FileNotFoundError(f"{npy_path} does not exist. Run run_etqs first.")
    arr = np.load(npy_path)
    out_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "climx_dfls_etqs_r1.parquet"
    df = Scoring.to_frame(arr)
    df.to_parquet(parquet_path, index=False)
    print(f"WROTE {parquet_path}", flush=True)
    return parquet_path


def check_etqs(nw: int) -> None:
    """Check that ETQS with LEVEL=s20 ANCHOR=pool KT=45 GAMMA=0 reproduces DFLS20R1 on temperature columns."""
    assert STEM == "s20_pool45", STEM
    # Temporarily set gamma to 0 for check
    os.environ["DFLS_ETQS_GAMMA"] = "0.0"
    ref = np.load(OUT / "pred_ssp245_s20.npy")
    yrs = [2050, 2100]
    got = run_etqs("ssp245", nw, only=yrs)
    cols = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
    ad = np.abs(got[:, cols] - ref[[y - 2015 for y in yrs]][:, cols])
    d, dm = float(ad.max()), float(ad.mean())
    tol = float(os.environ.get("DFLS_CHECK_TOL", 0))
    print(f"CHECK ETQS s20_pool45 ssp245 {yrs} 9 temperature columns max|d| vs pred_ssp245_s20.npy {d:.3e} mean|d| {dm:.3e} tol {tol:g}", flush=True)
    if d > tol or (tol > 0 and dm > 1e-5):
        raise SystemExit(3)
    print("CHECK PASS", flush=True)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if mode == "check":
        check_etqs(nw)
    elif mode == "run":
        target = sys.argv[3] if len(sys.argv) > 3 else "ssp245"
        run_etqs(target, nw)
    elif mode == "write":
        write_etqs("ssp245")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
