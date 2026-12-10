"""DFLS-EBM-M: EBM-GMT member selection + span level target + monthly resolution.

Replaces the GSPAN GMT trajectory (span) with a two-layer EBM fitted on sigma-20
smoothed ClimX simulated GMT (ebm_gmt.py). Keeps the span level target L~_t and
monthly delta resolution from DFLS-M (dfls_gspan_monthly.py).

This implements Reserve R2 from brief 2026-12-06: "a two-layer energy-balance GMT
with the standard published forcing expressions (now ruled legal, O2), fitted on
ClimX only. It would replace the GSPAN GMT trajectory behind member selection."

Member selection: 45 GMT-nearest pool years using EBM-GMT trajectory for ssp245.
Level target: span level L~_t (constant-coefficient span of pool scenarios' sigma-20 levels).
Monthly delta: per calendar month from pool monthly climatology (same as DFLS-M).
pr: copied from DFLS20R1 (s20 pool, annual shift).

Output: climx_dfls_ebm_monthly_pool45_r1.parquet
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
# Use EBM-GMT for member selection (not "emu" or "span")
os.environ["DFLS_GMT"] = "ebm"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfls_span as D  # noqa: E402
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, PRI, fit_axis, _src, _init, _official, _nd  # noqa: E402
from tsmooth_lib import smoother  # noqa: E402
import scoring as S  # noqa: E402
from common import annual_index_maps, OfficialIndexer  # noqa: E402
import ebm_gmt  # noqa: E402

PARENT_STEM = "s20_pool45_gspan"  # DFLS-GSPAN annual-shift prediction with same members
STEM = "ebm_monthly_pool%d" % D.KTM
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
_EBM_TG = None  # EBM-GMT trajectory for ssp245


def _rebase_year(ds: xr.Dataset, target_year: int, prepend: int, ndays: int) -> xr.Dataset:
    """Replace time coordinate with target_year calendar, preserving daily values and prepend days."""
    new_time = xr.cftime_range(str(target_year), periods=ndays, freq="D", calendar="noleap")
    ds = ds.copy()
    ds = ds.assign_coords(time=new_time)
    return ds


def _member_indices(ds_t: xr.Dataset, ds_p: xr.Dataset, tag: str, member_year: int,
                    target_year: int) -> tuple[str, int, int, np.ndarray | str]:
    """Compute annual indices for one member year with monthly deltas applied."""
    try:
        ndays = ds_t.sizes["time"]
        # Rebase member daily data to target year calendar
        ds_t = _rebase_year(ds_t, target_year, PREPEND_DAYS, ndays)
        ds_p = _rebase_year(ds_p, target_year, PREPEND_DAYS, ndays)

        # Apply monthly deltas to temperature variables
        mi = ds_t["time"].dt.month.values
        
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
    """Build monthly means for all three pool scenarios (SSPs), all 86 years."""
    _init()
    MDIR.mkdir(parents=True, exist_ok=True)
    tasks = [(s, y) for s in TRAIN_SSPS for y in range(2015, 2101)]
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
        yr_idx = [i for i, y in enumerate(years) if y in years_filter]
        ttm = [ttm[i] for i in yr_idx]
        years = np.array([years[i] for i in yr_idx])
        print(f"RUN {target} {STEM} filtered to years {years_filter}", flush=True)
    else:
        print(f"RUN {target} {STEM} all {len(years)} years", flush=True)

    # Load monthly means for pool scenarios
    monthly_by_scen = {s: load_monthly(s) for s in TRAIN_SSPS}

    # Monthly climatology: S20 over t of pool monthly means for each month
    # Cache in workdir (writable) not OUT (may be read-only)
    workdir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    mclim_path = workdir / f"mclim_{STEM}.npy"
    if mclim_path.exists():
        print(f"Loading cached monthly climatology from {mclim_path}", flush=True)
        monthly_clim = np.load(mclim_path)
    else:
        print("Computing monthly climatology...", flush=True)
        monthly_clim = np.zeros((12, 3, 192, 288), np.float32)
        for m in range(12):
            pool = []
            for scen in TRAIN_SSPS:
                for y in range(2015, 2101):
                    pool.append(monthly_by_scen[scen][y][m])
            pool = np.stack(pool, axis=0)  # (258, 3, 192, 288)
            T = pool.shape[0]
            sm = smoother(T, SIG)
            smoothed = sm @ pool.reshape(T, -1)  # (T, 3*192*288)
            monthly_clim[m] = smoothed.mean(axis=0).reshape(3, 192, 288).astype(np.float32)
        np.save(mclim_path, monthly_clim)
        print(f"Cached monthly climatology to {mclim_path}", flush=True)

    global _MCLIM, _INDEXER
    _MCLIM = monthly_clim
    _INDEXER = OfficialIndexer()

    # For each member, compute indices with monthly deltas applied
    tasks = []
    for t, rows in enumerate(ttm):
        target_year = years[t]
        for (scen, member_year, idx) in rows:
            tag = f"{target_year}_{scen}_{member_year}"
            ds_t = D._src(scen, "t").year(member_year, idx)
            ds_p = D._src(scen, "p").year(member_year, idx)
            tasks.append((ds_t, ds_p, tag, member_year, target_year))

    with mp.Pool(nw) as pool:
        results = pool.map(_member_indices, tasks, chunksize=1)

    # Aggregate per target year
    pred = np.zeros((len(years), 15, 192, 288), np.float32)
    for res in results:
        tag, member_year, target_year, maps = res
        if isinstance(maps, str):
            raise RuntimeError(f"Member {tag} failed:\n{maps}")
        t_idx = np.where(years == target_year)[0][0]
        pred[t_idx] += maps
    pred /= len(ttm[0])  # divide by KTM

    # Save prediction
    if years_filter is None:
        np.save(OUT / f"pred_{target}_{STEM}.npy", pred)
        print(f"wrote {OUT / f'pred_{target}_{STEM}.npy'}", flush=True)
    else:
        # Save to a temp file for smoke check
        np.save(OUT / f"pred_{target}_{STEM}_smoke.npy", pred)
        print(f"wrote smoke {OUT / f'pred_{target}_{STEM}_smoke.npy'}", flush=True)

    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        pi, p0 = S.per_index_scores(gt, pred), S.per_index_scores(gt, ref_pr)
        info = {
            "new": pi,
            "parent": p0,
            "new_mean": float(np.nanmean(list(pi.values()))),
            "parent_mean": float(np.nanmean(list(p0.values()))),
        }
        print("EVAL %s %s parent %.5f new %.5f" % (target, STEM, info["parent_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{p0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
        (OUT / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1))

    return pred


# Reference PR prediction from DFLS20R1 (s20 pool, annual shift)
ref_pr = np.load(OUT / f"pred_ssp245_{PARENT_STEM}.npy")


def loso() -> None:
    """2-holdout LOSO evaluation."""
    D.loso()


def write() -> None:
    """Write ssp245 prediction to parquet."""
    D.write()


def check(nw: int) -> None:
    """Evaluate monthly method on ssp245 for 2050, 2100 and compare to parent DFLS-GSPAN."""
    ref = np.load(OUT / f"pred_ssp245_{PARENT_STEM}.npy")
    yrs = [2050, 2100]
    got = run("ssp245", nw, years_filter=yrs)
    cols = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
    ad = np.abs(got[:, cols] - ref[[y - 2015 for y in yrs]][:, cols])
    d, dm = float(ad.max()), float(ad.mean())
    print(f"CHECK {STEM} monthly-path ssp245 {yrs} max|d| vs pred_ssp245_{PARENT_STEM}.npy {d:.3e} mean|d| {dm:.3e}", flush=True)
    libs = {s: D.load_lib(s) for s in ["historical"] + TRAIN_SSPS}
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
        loso()
    elif mode == "write":
        write()
    else:
        raise SystemExit(__doc__)
