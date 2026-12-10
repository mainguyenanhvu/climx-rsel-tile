"""DFLS-GSPAN-M (brief 20261204 I3): Monthly level shift on the GSPAN pool.

Combines DFLS-GSPAN's span GMT trajectory (member selection + level target)
with DFLS-M's monthly shift resolution. Uses DFLS_LEVEL=span for the target
level L~_t, resolves it by calendar month using pool monthly means.

Members: 45 GMT-nearest pool years of the span trajectory (same as DFLS-GSPAN).
Level target: span level L~_t (constant-coefficient span of pool scenarios' sigma-20 levels).
Monthly delta: delta[t, m] = (span monthly climatology of month m) - (pool monthly-mean level of year t, month m)
for tas, tasmax, tasmin; each daily value gets the delta of its calendar month.

Env: DFLS_LEVEL=span, DFLS_ANCHOR=pool, DFLS_KT=45, DFLS_GMT=span (all fixed).
Usage:
  python dfls_gspan_monthly.py monlib <nw>             monthly means of three SSP pools -> derived/monthly_mean
  python dfls_gspan_monthly.py check <nw>              evaluate monthly method on ssp245 (2050, 2100) vs parent
  python dfls_gspan_monthly.py run <target> <nw> [y1,y2,..]
  python dfls_gspan_monthly.py loso | write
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

os.environ["DFLS_LEVEL"] = "span"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ.setdefault("DFLS_KT", "45")
os.environ.setdefault("DFLS_GMT", "span")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfls_span as D  # noqa: E402
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, PRI, fit_axis, _src, _init, _official, _nd  # noqa: E402
from tsmooth_lib import smoother  # noqa: E402
import scoring as S  # noqa: E402
from common import annual_index_maps, OfficialIndexer  # noqa: E402

PARENT_STEM = "s20_pool45_gspan"  # DFLS-GSPAN annual-shift prediction with same members
STEM = "mgspan20_pool%d%s" % (D.KTM, "_gspan" if D.GMT == "span" else "")
NAME = f"climx_dfls_{STEM}_r1.parquet"
D.STEM, D.NAME = STEM, NAME  # D.loso() and D.write() read these at call time
MDIR = D.DER / "monthly_mean"
OUT = D.OUT

# S20 smoothing sigma (years) for monthly climatology
SIG = 20.0

# Global for worker functions
_MCLIM = None
_TVARS = TVARS
_INDEXER = None


def _rebase_year(ds: xr.Dataset, target_year: int, prepend: int, ndays: int) -> xr.Dataset:
    """Replace time coordinate with target_year calendar, preserving daily values and prepend days."""
    import pandas as pd
    # Use actual length of loaded data (may be less than prepend+ndays for first year of SSP)
    total_days = ds.sizes["time"]
    actual_prepend = total_days - ndays
    if actual_prepend > 0:
        # Start in previous year
        start_day = 32 - actual_prepend
        start_str = f"{target_year-1}-12-{start_day}"
    else:
        # No prepend days, start at target year Jan 1
        start_str = f"{target_year}-01-01"
    new_time = pd.date_range(start_str, periods=total_days, freq="D")
    ds = ds.assign_coords(time=new_time)
    return ds


def _temp_task_init(mclim):
    global _MCLIM, _INDEXER
    _MCLIM = mclim
    _INDEXER = OfficialIndexer()
    # Also initialize dfls_span's cache
    _init()


def _member_task(task):
    """Compute annual indices for one member year with monthly deltas applied."""
    tag, member_year, target_year = task
    target_year = int(target_year)
    member_year = int(member_year)
    try:
        ndays = _nd(target_year)
        
        # Load daily data for temperature variables (member year)
        ds_t = _src(tag, "t").year(member_year, PREPEND_DAYS)
        # Rebase time coordinate to target year (preserve daily sequence, adapt calendar)
        ds_t = _rebase_year(ds_t, target_year, PREPEND_DAYS, ndays)
        # Fit axis to target year (handle leap year day count)
        ds_t = fit_axis(ds_t, target_year, ndays)
        
        # Load daily data for precipitation (member year)
        ds_p = _src(tag, "pr").year(member_year, PREPEND_DAYS)
        # Rebase time coordinate to target year
        ds_p = _rebase_year(ds_p, target_year, PREPEND_DAYS, ndays)
        ds_p = fit_axis(ds_p, target_year, ndays)
        
        mi = ds_t["time"].dt.month.values
        
        # Apply monthly deltas to temperature variables
        for v_idx, var in enumerate(_TVARS):
            arr = ds_t[var].values
            for m in range(1, 13):
                sel = mi == m
                if sel.any():
                    arr[sel] += _MCLIM[m - 1, v_idx]
            ds_t[var].values = arr
        
        # Combine temperature and precipitation
        ds_combined = xr.merge([ds_t, ds_p["pr"]])
        
        # Compute all 15 indices for this target year
        maps = annual_index_maps(_INDEXER, ds_combined, target_year)  # (15, 192, 288)
        
        return tag, member_year, target_year, maps
    except Exception:
        return tag, member_year, target_year, traceback.format_exc()


def mon_task(task):
    scen, y = task
    try:
        f = MDIR / f"{scen}_{y}.npy"
        if f.exists():
            return scen, y, "skip"
        ds = D._src(scen, "t").year(y, 0)
        mi = ds["time"].dt.month.values
        assert (ds["time"].dt.year.values == y).all()
        arr = np.zeros((12, 3, 192, 288), np.float32)
        for m in range(1, 13):
            sel = mi == m
            if sel.any():
                arr[m - 1] = ds.isel(time=sel).mean("time").values[:3].astype(np.float32)
        np.save(f, arr)
        return scen, y, "ok"
    except Exception:
        return scen, y, traceback.format_exc()


def monlib(nw: int) -> None:
    """Build monthly means for all three pool scenarios, all 86 years."""
    MDIR.mkdir(parents=True, exist_ok=True)
    tasks = [(s, y) for s in TRAIN_SSPS + ["historical"] for y in range(2015, 2101)]
    with mp.Pool(nw) as pool:
        for res in pool.imap_unordered(mon_task, tasks, chunksize=4):
            if isinstance(res, tuple) and res[2] != "ok" and res[2] != "skip":
                raise RuntimeError(f"monlib {res[0]} {res[1]} failed:\n{res[2]}")
    print("monlib DONE", flush=True)


def load_monthly(scen: str) -> dict[int, np.ndarray]:
    """Load monthly means for a scenario: {year: (12,3,192,288)}."""
    out = {}
    for y in range(2015, 2101):
        f = MDIR / f"{scen}_{y}.npy"
        if f.exists():
            out[y] = np.load(f)
        else:
            raise FileNotFoundError(f"Missing monthly mean: {f}")
    return out


def run(target: str, nw: int, years_filter: list[int] | None = None):
    """Run prediction for target scenario using monthly delta path.
    years_filter: list of target years (2015-2100) to compute.
    """
    # Use D.plan to get member list (ttm) and other info
    libs, years, ttm, base, info = D.plan(target)
    # ttm is list of 86 lists of (scen, member_year, idx) tuples
    # years is array of 86 target years [2015, 2016, ..., 2100]

    # Filter by target year if years_filter provided (smoke test)
    if years_filter is not None:
        year_set = set(years_filter)
        # Keep only rows where target year is in filter
        rows = []
        full_indices = []
        for ti, (target_year, row) in enumerate(zip(years, ttm)):
            if target_year in year_set:
                rows.append(row)
                full_indices.append(ti)
        if not rows:
            raise ValueError(f"No target years match years_filter {years_filter}")
    else:
        rows = ttm
        full_indices = list(range(86))

    # Load monthly means for pool scenarios
    monthly_by_scen = {s: load_monthly(s) for s in TRAIN_SSPS}

    # Monthly climatology: S20 over t of pool monthly means for each month
    # Shape: (12, 3, 192, 288)
    # Cache in workdir (writable) not OUT (may be read-only)
    workdir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    mclim_path = workdir / f"mclim_{STEM}.npy"
    if mclim_path.exists():
        print(f"Loading cached monthly climatology from {mclim_path}", flush=True)
        mclim = np.load(mclim_path)
    else:
        print("Computing monthly climatology...", flush=True)
        mclim = np.zeros((12, 3, 192, 288), np.float32)
        for m in range(12):
            pool = []
            for scen in TRAIN_SSPS:
                for y in range(2015, 2101):
                    pool.append(monthly_by_scen[scen][y][m])
            pool = np.stack(pool, axis=0)  # (86*3, 3, 192, 288)
            n = pool.shape[0]
            # S20 smoothing over the concatenated time axis
            ker = smoother(n, SIG)  # (n, n)
            # Apply smoothing: (n, n) @ (n, 3*192*288) -> (n, 3*192*288) -> take mean over time
            smoothed = ker @ pool.reshape(n, -1)  # (n, 3*192*288)
            mclim[m] = smoothed.mean(axis=0).reshape(3, 192, 288).astype(np.float32)
            del pool, smoothed
        # Cache for future runs
        np.save(mclim_path, mclim)
        print(f"Cached monthly climatology to {mclim_path}", flush=True)

    # Reference prediction: DFLS-GSPAN annual shift (for PR columns and eval)
    # Only load if target is ssp245 (eval target)
    ref = None
    ref_path = OUT / f"pred_{target}_{PARENT_STEM}.npy"
    if ref_path.exists():
        ref = np.load(ref_path)
    elif target in TRAIN_SSPS:
        # Need ref for PR copy and eval
        raise FileNotFoundError(f"Reference prediction not found: {ref_path}")

    # Output prediction array
    n_rows = len(rows)
    pred = np.zeros((n_rows, 15, 192, 288), np.float32)

    # Monthly delta path: the new DFLS-GSPAN-M behavior
    # For each member, compute indices with monthly deltas applied

    # Parallel per-member computation
    tasks = [(scen, y, target_year) for target_year, row in zip(years, rows) for (scen, y, _) in row]
    ctx = mp.get_context("spawn")
    with ctx.Pool(nw, initializer=_temp_task_init, initargs=(mclim,)) as pool:
        for res in pool.imap_unordered(_member_task, tasks, chunksize=1):
            if isinstance(res, tuple) and isinstance(res[3], str):
                raise RuntimeError(f"member task {res[0]} {res[1]} {res[2]} failed:\n{res[3]}")
            tag, member_year, target_year, maps = res
            # Find yi (index in rows for this target_year)
            yi = next(i for i, (tyear, row) in enumerate(zip(years, rows)) if tyear == target_year and any(r[0] == tag and r[1] == member_year for r in row))
            pred[yi] += maps
    
    # Average over members (each row has KTM members)
    for yi in range(n_rows):
        pred[yi] /= len(rows[yi])

    # PR columns: copy from parent
    if ref is not None:
        for k in PRI:
            pred[:, INDEX_COLS.index(k)] = ref[full_indices, INDEX_COLS.index(k)]

    if years_filter is not None:
        return pred

    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{STEM}.npy", pred)

    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        pi, p0 = S.per_index_scores(gt, pred), S.per_index_scores(gt, ref)
        info = {
            "new": pi,
            "parent": p0,
            "new_mean": float(np.nanmean(list(pi.values()))),
            "parent_mean": float(np.nanmean(list(p0.values()))),
        }
        print("EVAL %s %s parent %.5f new %.5f" % (target, STEM, info["parent_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{p0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
        (OUT / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1))

    print("wrote", OUT / f"pred_{target}_{STEM}.npy", flush=True)
    return pred


def check(nw: int) -> None:
    """Evaluate monthly method on ssp245 for 2050, 2100 and compare to parent DFLS-GSPAN."""
    ref = np.load(OUT / f"pred_ssp245_{PARENT_STEM}.npy")
    yrs = [2050, 2100]
    got = run("ssp245", nw, years_filter=yrs)
    cols = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
    ad = np.abs(got[:, cols] - ref[[y - 2015 for y in yrs]][:, cols])
    d, dm = float(ad.max()), float(ad.mean())
    print(f"CHECK {STEM} monthly-path ssp245 {yrs} max|d| vs pred_ssp245_{PARENT_STEM}.npy {d:.3e} mean|d| {dm:.3e}", flush=True)
    # Score comparison
    libs, _, _, _, _ = D.plan("ssp245")
    gt = libs["ssp245"]["idx"]
    pi, p0 = S.per_index_scores(gt[[y - 2015 for y in yrs]], got), S.per_index_scores(gt[[y - 2015 for y in yrs]], ref[[y - 2015 for y in yrs]])
    print(f"  2-yr scores: monthly {np.nanmean(list(pi.values())):.5f} vs parent {np.nanmean(list(p0.values())):.5f}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "monlib":
        monlib(int(sys.argv[2]))
    elif mode == "check":
        check(int(sys.argv[2]))
    elif mode == "run":
        target = sys.argv[2]
        nw = int(sys.argv[3])
        yf = [int(y) for y in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
        run(target, nw, yf)
    elif mode == "loso":
        D.loso()
    elif mode == "write":
        D.write()
    else:
        raise SystemExit(__doc__)
