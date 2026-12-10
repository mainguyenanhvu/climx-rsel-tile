"""DFLS-MH (deep round 20261204, bold): continuous mean-preserving day-of-year level on DFLS-M; dfls_month.py untouched.

Graded parent DFLS-M (59323335): each member day gets the delta bm[t, m] of its calendar month (a step at every
month boundary). Here, per target year, cell and variable, the 12 monthly deltas are expanded in harmonics
k = 0..KMAX (DFT at month centres (m+0.5)/12), each k >= 1 coefficient is divided by the box-car attenuation
sinc(pi k / 12) so the monthly means of the continuous curve stay those of bm, and the curve is evaluated at each
day's phase (doy - 0.5) / 365 (noleap calendar; prepended December days use their own doy). Members, GSPAN
selection, the sigma-20 level, the monthly GSL floor, the 6 pr columns and the unweighted member mean are the
parent's. The change acts on daily fields only (plan:21).

Env: DFLS_MH_KMAX (default 4); DFLS_MH_MODE=step reproduces the parent's monthly step (identity path).
Usage:
  python dfls_mh.py check <nw>        step-mode identity vs pred_ssp245_m20_pool45_gspan.npy (2050, 2100; exit 3)
                                      + MP-CHECK: monthly means of the harmonic delta vs bm (exit 4 above 0.01 K)
  python dfls_mh.py run <target> <nw> [y1,y2,..]
  python dfls_mh.py loso | write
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
import dfls_month as M  # noqa: E402  (sets DFLS_LEVEL/ANCHOR and D.STEM to the m20 stem)

D = M.D
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, PRI, fit_axis  # noqa: E402
import scoring as S  # noqa: E402

KMAX = int(os.environ.get("DFLS_MH_KMAX", "4"))
MODE = os.environ.get("DFLS_MH_MODE", "harm")
PARENT_STEM = M.STEM  # m20_pool45_gspan
STEM = "mh20_pool%d%s" % (D.KTM, "_gspan" if D.GMT == "span" else "")
if KMAX != 4:
    STEM = STEM.replace("mh20", "mh%dk20" % KMAX)
NAME = f"climx_dfls_{STEM}_r1.parquet"
D.STEM, D.NAME = STEM, NAME  # D.loso() and D.write() read these at call time
OUT = D.OUT
NYD = 365  # noleap calendar (checked per day in temp_task_mh)
MLEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def harm_coef(bm12: np.ndarray, kmax: int = KMAX) -> np.ndarray:
    """(12, ...) monthly deltas -> (2*kmax+1, ...) float64 coefficients [a0, A1, B1, .., Ak, Bk], sinc-corrected."""
    x = np.asarray(bm12, dtype=np.float64)
    c = (np.arange(12) + 0.5) / 12.0
    out = [x.mean(0)]
    for k in range(1, kmax + 1):
        w = (1.0 if k == 6 else 2.0) / 12.0
        s = np.sinc(k / 12.0)  # sin(pi k/12) / (pi k/12)
        out.append(w * np.tensordot(np.cos(2 * np.pi * k * c), x, 1) / s)
        out.append(w * np.tensordot(np.sin(2 * np.pi * k * c), x, 1) / s)
    return np.stack(out)


def harm_basis(doy: np.ndarray, kmax: int = KMAX) -> np.ndarray:
    p = (np.asarray(doy, dtype=np.float64) - 0.5) / NYD
    cols = [np.ones_like(p)]
    for k in range(1, kmax + 1):
        cols += [np.cos(2 * np.pi * k * p), np.sin(2 * np.pi * k * p)]
    return np.stack(cols, 1)  # (ndays, 2k+1)


def harm_daily(bm12: np.ndarray, doy: np.ndarray, kmax: int = KMAX) -> np.ndarray:
    """(12, ...) monthly deltas, day-of-year array -> (ndays, ...) float32 continuous daily delta."""
    co = harm_coef(bm12, kmax)
    sh = co.shape[1:]
    return (harm_basis(doy, kmax) @ co.reshape(co.shape[0], -1)).reshape((len(doy),) + sh).astype(np.float32)


def mp_residual(bm12: np.ndarray, kmax: int = KMAX) -> np.ndarray:
    """|monthly mean over the noleap calendar days of the harmonic delta - bm| -> (12, ...)."""
    doy = np.arange(1, NYD + 1)
    mon = np.repeat(np.arange(12), MLEN)
    f = harm_daily(bm12, doy, kmax).astype(np.float64)
    mm = np.stack([f[mon == m].mean(0) for m in range(12)])
    return np.abs(mm - np.asarray(bm12, dtype=np.float64))


def temp_task_mh(task):
    """dfls_month.temp_task_m with the per-day delta base[mi, k] replaced by the continuous harmonic delta."""
    tag, ty, rows, base, nofloor = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP}
        tas_keep, mon0 = [], None
        dd_cache: dict = {}
        for scen, y, _ in rows:
            ds = fit_axis(D._src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            mi = ds["time"].dt.month.values - 1
            ds = ds.copy(deep=True)
            if MODE != "step":
                doy = ds["time"].dt.dayofyear.values
                assert doy.max() <= NYD, "calendar is not noleap"
                key = doy.tobytes()
                if key not in dd_cache:
                    dd_cache[key] = harm_daily(base, doy)  # (ndays, 3, lat, lon)
                dd = dd_cache[key]
            for k, v in enumerate(TVARS):
                assert ds[v].dims[0] == "time"
                if MODE == "step":
                    ds[v].values = (ds[v].values + base[mi, k]).astype(ds[v].dtype)
                else:
                    ds[v].values = (ds[v].values + dd[:, k]).astype(ds[v].dtype)
            r = D._official(ds, TEMP, y)
            for n in TEMP:
                acc[n] += r[n]
            da = ds["tas"]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]
            assert len(ys) == nd
            mon = da["time"].dt.month.values[ys]
            if mon0 is None:
                mon0 = mon
            assert np.array_equal(mon, mon0), "month layout differs across templates"
            tas_keep.append((da, ys, y))
        dd_cache.clear()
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
        res = {k: (a / n).astype(np.float32) for k, a in acc.items()}
        res["GSL"] = (gsl / n).astype(np.float32)
        print(f"ok T {tag} {ty} n={n} {MODE} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def run(target: str, nw: int, only=None, bm_out: list | None = None) -> np.ndarray:
    ref = np.load(OUT / f"pred_{target}_s20.npy")  # DFLS20R1 prediction of the same target: pr columns + read-out
    libs, years, tt, bm, info = M.plan_m(target)
    info.update(stem=STEM, mh_kmax=KMAX, mh_mode=MODE)
    if bm_out is not None:
        bm_out.append(bm)
    print("PLAN", json.dumps(info), flush=True)
    sel = [t for t in range(len(years)) if only is None or int(years[t]) in only]
    tasks = [(target, int(years[t]), tt[t], bm[t], False) for t in sel]
    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    yi = {int(y): t for t, y in enumerate(years)}
    with mp.get_context("spawn").Pool(min(nw, D.NW_TEMP), initializer=D._init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task_mh, tasks):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    if only is not None:
        return pred[sel]
    assert MODE != "step", "step mode is for the identity check only"
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{STEM}.npy", pred)
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        par = OUT / f"pred_{target}_{PARENT_STEM}.npy"
        pm = np.load(par) if par.exists() else ref
        pi, p0 = S.per_index_scores(gt, pred), S.per_index_scores(gt, pm)
        info.update(new=pi, parent=p0, new_mean=float(np.nanmean(list(pi.values()))),
                    parent_mean=float(np.nanmean(list(p0.values()))))
        print("EVAL %s %s parent(%s) %.5f new %.5f" % (target, STEM, par.name if par.exists() else "s20",
                                                     info["parent_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{p0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
    (OUT / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1))
    print("wrote", OUT / f"pred_{target}_{STEM}.npy", flush=True)
    return pred


def check(nw: int) -> None:
    """Step mode must reproduce the graded DFLS-M prediction; the harmonic delta must keep the monthly means."""
    global MODE
    ref = np.load(OUT / f"pred_ssp245_{PARENT_STEM}.npy")
    yrs = [2050, 2100]
    MODE = "step"
    os.environ["DFLS_MH_MODE"] = "step"  # spawn workers re-import this module and read MODE from the env
    bms: list = []
    got = run("ssp245", nw, only=yrs, bm_out=bms)
    os.environ["DFLS_MH_MODE"] = "harm"
    MODE = "harm"
    cols = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
    ad = np.abs(got[:, cols] - ref[[y - 2015 for y in yrs]][:, cols])
    d, dm = float(ad.max()), float(ad.mean())
    print(f"CHECK {STEM} step-path ssp245 {yrs} max|d| vs pred_ssp245_{PARENT_STEM}.npy {d:.3e} mean|d| {dm:.3e} tol 0", flush=True)
    if d > 0:
        raise SystemExit(3)
    bm = bms[0]
    land = S.MASK >= 0
    li = np.argwhere(land)
    cells = [tuple(li[i]) for i in (len(li) // 7, len(li) // 2, 6 * len(li) // 7)]
    worst3, worst_all, p99 = 0.0, 0.0, 0.0
    for t in (0, 35, 85):
        r = mp_residual(bm[t])  # (12, 3, lat, lon)
        worst3 = max(worst3, max(float(r[:, :, a, b].max()) for a, b in cells))
        rl = r.max(axis=(0, 1))[land]
        worst_all = max(worst_all, float(rl.max()))
        p99 = max(p99, float(np.percentile(rl, 99)))
    tol = 0.01
    print(f"MP-CHECK kmax {KMAX} years 2015,2050,2100 cells {cells} max|monthly mean - bm| {worst3:.4f} K "
          f"(all land cells: max {worst_all:.4f} p99 {p99:.4f}) tol {tol}", flush=True)
    if worst3 > tol:
        raise SystemExit(4)
    print("CHECK PASS", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        check(int(sys.argv[2]))
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]), [int(y) for y in sys.argv[4].split(",")] if len(sys.argv) > 4 else None)
    elif mode == "loso":
        D.loso()
    elif mode == "write":
        D.write()
    else:
        raise SystemExit(__doc__)
