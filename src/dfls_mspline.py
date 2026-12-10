"""DFLS-MSPLINE (brief 20261203 CX-dfls-mspline): continuous monthly-mean-preserving cubic spline daily level shift.

Graded parent DFLS-M (59323335, 0.09920): monthly level shifts bm[t, m] = (S20 pool level) - (pool level t, month m).
Instead of a step function at month boundaries (which creates step artifacts in daily threshold indices like WSDI/CSDI/GSL),
DFLS-MSPLINE constructs a smooth periodic cubic spline daily shift s_y(d) for d in 0..364 such that:
  (1/L_m) * sum_{d in month m} s_y(d) = bm[t, m]   for all m=0..11
The monthly-mean-preserving linear operator W in R^{365 x 12} is computed via CubicSpline basis inversion.
The monthly averages of s_y(d) match bm[t, m] to machine precision (< 1e-12 K residual).

Usage:
  python dfls_mspline.py check <nw>
  python dfls_mspline.py run <target> <nw> [y1,y2..]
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
from scipy.interpolate import CubicSpline

os.environ["DFLS_LEVEL"] = "s20"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ.setdefault("DFLS_KT", "45")
os.environ.setdefault("DFLS_GMT", "span")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfls_span as D  # noqa: E402
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, PRI, fit_axis  # noqa: E402
import dfls_month as M  # noqa: E402
import scoring as S  # noqa: E402

STEM = "mspline20_pool%d%s" % (D.KTM, "_gspan" if D.GMT == "span" else "")
NAME = f"climx_dfls_{STEM}_r1.parquet"
D.STEM, D.NAME = STEM, NAME
OUT = D.OUT

L_MONTHS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
STARTS = np.insert(np.cumsum(L_MONTHS)[:-1], 0, 0)
M_MID = STARTS + (L_MONTHS - 1) / 2.0
DAY_MONTH = np.concatenate([np.full(l, m) for m, l in enumerate(L_MONTHS)])


def compute_mspline_operator() -> tuple[np.ndarray, np.ndarray]:
    """Returns (W in R^{365 x 12}, DAY_MONTH in R^{365})."""
    x_nodes = np.append(M_MID, M_MID[0] + 365)
    B_full = np.zeros((365, 12))

    for j in range(12):
        y_nodes = np.zeros(13)
        y_nodes[j] = 1.0
        if j == 0:
            y_nodes[12] = 1.0
        cs = CubicSpline(x_nodes, y_nodes, bc_type="periodic")
        B_full[:, j] = cs(np.arange(365))

    A = np.zeros((12, 12))
    for m in range(12):
        A[m, :] = B_full[DAY_MONTH == m, :].mean(axis=0)

    W = B_full @ np.linalg.inv(A)
    return W, DAY_MONTH


W_OPERATOR, _ = compute_mspline_operator()


def plan_mspline(target: str):
    """Returns libs, years, ttm, daily_bm (T,365,3,lat,lon) float32, info."""
    libs, years, ttm, bm, info = M.plan_m(target)
    T = len(years)
    info["stem"] = STEM
    
    # Map (T, 12, 3, 192, 288) to (T, 365, 3, 192, 288)
    daily_bm = np.einsum("dm,tmk...->tdk...", W_OPERATOR, bm).astype(np.float32)

    # Offline MP-CHECK falsifier: verify monthly-mean residual is < 0.01 K
    residuals = []
    for m in range(12):
        daily_m_mean = daily_bm[:, DAY_MONTH == m].mean(axis=1)
        res = float(np.abs(daily_m_mean - bm[:, m]).max())
        residuals.append(res)
    max_res = max(residuals)
    info["mp_check_max_residual_k"] = max_res
    if max_res > 0.01:
        raise ValueError(f"MP-CHECK FALSIFIED: max monthly-mean residual {max_res:.4e} K > 0.01 K")

    return libs, years, ttm, daily_bm, info


def temp_task_mspline(task):
    """dfls_month.temp_task_m with continuous daily spline deltas daily_base (365,3,lat,lon)."""
    tag, ty, rows, daily_base, nofloor = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP}
        tas_keep, mon0 = [], None
        for scen, y, _ in rows:
            ds = fit_axis(D._src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            dof = ds["time"].dt.dayofyear.values - 1
            mon = ds["time"].dt.month.values
            ds = ds.copy(deep=True)
            for k, v in enumerate(TVARS):
                assert ds[v].dims[0] == "time"
                ds[v].values = (ds[v].values + daily_base[dof, k]).astype(ds[v].dtype)
            r = D._official(ds, TEMP, y)
            for n in TEMP:
                acc[n] += r[n]
            da = ds["tas"]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]
            assert len(ys) == nd
            mon_y = mon[ys]
            if mon0 is None:
                mon0 = mon_y
            assert np.array_equal(mon_y, mon0), "month layout differs across templates"
            tas_keep.append((da, ys, y))
        
        floor = np.empty((12, 192, 288), dtype=np.float32)
        for m in range(1, 13):
            dm = np.nonzero(mon0 == m)[0]
            pool = np.concatenate([da.values[ys[dm]] for da, ys, _ in tas_keep], axis=0)
            floor[m - 1] = np.quantile(pool, D.QFLOOR, axis=0).astype(np.float32)
            del pool
        
        gsl = np.zeros((192, 288))
        for da, ys, y in tas_keep:
            v = da.values.copy()
            v[ys] = np.maximum(v[ys], floor[mon0 - 1])
            gsl += D._official(xr.Dataset({"tas": da.copy(data=v)}), ["GSL"], y)["GSL"]
        n = len(rows)
        res = {k: (a / n).astype(np.float32) for k, a in acc.items() if k != "GSL"}
        res["GSL"] = (gsl / n).astype(np.float32)
        out_f = OUT / f"temp_{STEM}_{tag}_{ty}.npz"
        np.savez_compressed(out_f, **res)
        return tag, ty, "ok", time.time() - t0
    except Exception:
        return tag, ty, traceback.format_exc(), 0.0


def run_target(target: str, nw: int, years_filter: list[int] | None = None) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    M.monlib(nw)
    libs, years, ttm, daily_bm, info = plan_mspline(target)
    if years_filter is not None:
        idx = [i for i, y in enumerate(years) if y in years_filter]
        years = [years[i] for i in idx]
        ttm = [ttm[i] for i in idx]
        daily_bm = daily_bm[idx]
    
    tasks = [(target, y, ttm[i], daily_bm[i], False) for i, y in enumerate(years)]
    print(f"MSPLINE-RUN target={target} years={len(years)} workers={nw}", flush=True)
    with mp.get_context("spawn").Pool(nw, initializer=D._init, maxtasksperchild=10) as p:
        for tag, ty, status, dt in p.imap_unordered(temp_task_mspline, tasks):
            if status != "ok":
                raise RuntimeError(f"temp_task_mspline failed on {tag} {ty}:\n{status}")
            print(f"  DONE {tag} {ty} in {dt:.1f}s", flush=True)
    
    # Assemble the per-year npz files into pred_<target>_<STEM>.npy and info_<target>_<STEM>.json,
    # the files D.write() and D.loso() read (same layout as dfls_month.run).
    if years_filter is not None:
        print(f"MSPLINE-TARGET-DONE {target} (years filter: no assembly)", flush=True)
        return OUT
    ref = np.load(OUT / f"pred_{target}_s20.npy")
    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    for t, y in enumerate(years):
        z = np.load(OUT / f"temp_{STEM}_{target}_{int(y)}.npz")
        for n in TEMP + ["GSL"]:
            pred[t, INDEX_COLS.index(n)] = z[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{STEM}.npy", pred)
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        pi, p0 = S.per_index_scores(gt, pred), S.per_index_scores(gt, ref)
        info.update(new=pi, s20=p0, new_mean=float(np.nanmean(list(pi.values()))),
                    s20_mean=float(np.nanmean(list(p0.values()))))
        print("EVAL %s %s s20 %.5f new %.5f" % (target, STEM, info["s20_mean"], info["new_mean"]))
    (OUT / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1, default=str))
    print(f"MSPLINE-TARGET-DONE {target} wrote {OUT / f'pred_{target}_{STEM}.npy'}", flush=True)
    return OUT


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if cmd == "check":
        M.monlib(nw)
        libs, years, ttm, daily_bm, info = plan_mspline("ssp245")
        print(f"CHECK PASS: stem={info['stem']} max_res={info['mp_check_max_residual_k']:.4e} K")
    elif cmd == "run":
        target = sys.argv[3] if len(sys.argv) > 3 else "ssp245"
        yf = [int(y) for y in sys.argv[4:]] if len(sys.argv) > 4 else None
        run_target(target, nw, yf)
    elif cmd == "write":
        D.write()
    elif cmd == "loso":
        D.loso()
    else:
        raise ValueError(f"Unknown cmd {cmd}")


if __name__ == "__main__":
    main()
