"""DFLS-M (brief 20261203 I2): seasonal form of the DFLS daily-field level shift; dfls_span.py stays untouched.

Graded parent DFLS-GSPAN (59227690): every member of target year t gets one annual shift per cell and variable,
L~_t - (member-mean annual level of year t), L~ = S20 @ pool level. Here the shift is resolved by calendar month:
  delta[t, m] = (S20 over t of the pool's monthly-mean level of month m) - (pool monthly-mean level of year t, month m)
for tas, tasmax, tasmin; each daily value of a member gets the delta of its own calendar month (prepended days
included). Members (45 GMT-nearest pool years of the span trajectory), GSL floor rule, the 6 pr columns and the
unweighted member mean are those of the parent. No operation touches a computed index map except that mean.

Env: DFLS_GMT (default span), DFLS_KT (default 45); DFLS_LEVEL=s20 and DFLS_ANCHOR=pool are fixed.
Usage:
  python dfls_month.py monlib <nw>             monthly means of the three SSP pools -> derived/monthly_mean
  python dfls_month.py check <nw>              annual delta through the monthly code path == parent pred (2050, 2100)
  python dfls_month.py run <target> <nw> [y1,y2,..]
  python dfls_month.py loso | write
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

os.environ["DFLS_LEVEL"] = "s20"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ.setdefault("DFLS_KT", "45")
os.environ.setdefault("DFLS_GMT", "span")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfls_span as D  # noqa: E402
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, PRI, fit_axis  # noqa: E402
import scoring as S  # noqa: E402

PARENT_STEM = D.STEM  # s20_pool45_gspan: the annual-shift prediction with the same members
STEM = "m20_pool%d%s" % (D.KTM, "_gspan" if D.GMT == "span" else "")
NAME = f"climx_dfls_{STEM}_r1.parquet"
D.STEM, D.NAME = STEM, NAME  # D.loso() and D.write() read these at call time
MDIR = D.DER / "monthly_mean"
OUT = D.OUT


def mon_task(task):
    scen, y = task
    try:
        f = MDIR / f"{scen}_{y}.npy"
        if f.exists():
            return scen, y, "skip"
        ds = D._src(scen, "t").year(y, 0)
        mi = ds["time"].dt.month.values
        assert (ds["time"].dt.year.values == y).all()
        arr = np.empty((12, 3, 192, 288), dtype=np.float32)
        for k, v in enumerate(TVARS):
            x = np.asarray(ds[v].transpose("time", "lat", "lon").values, dtype=np.float64)
            for m in range(12):
                arr[m, k] = x[mi == m + 1].mean(0)
        assert np.isfinite(arr).all()
        tmp = MDIR / f".{scen}_{y}.{os.getpid()}.npy"
        np.save(tmp, arr)
        os.replace(tmp, f)
        return scen, y, "ok"
    except Exception:
        return scen, y, traceback.format_exc()


def monlib(nw: int) -> None:
    MDIR.mkdir(parents=True, exist_ok=True)
    tasks = [(s, y) for s in TRAIN_SSPS for y in range(2015, 2101)]
    with mp.get_context("spawn").Pool(nw, initializer=D._init, maxtasksperchild=20) as p:
        for scen, y, res in p.imap_unordered(mon_task, tasks):
            if res not in ("ok", "skip"):
                raise RuntimeError(f"monlib {scen} {y} failed:\n{res}")
    print(f"MONLIB-DONE {len(tasks)} files in {MDIR}", flush=True)


def _mon(cache: dict, scen: str, y: int) -> np.ndarray:
    if (scen, y) not in cache:
        cache[(scen, y)] = np.load(MDIR / f"{scen}_{y}.npy")
    return cache[(scen, y)]


def plan_m(target: str, annual: bool = False):
    """-> libs, years, ttm, bm (T,12,3,lat,lon) float32, info. annual=True broadcasts the parent's annual delta."""
    libs, years, ttm, base, info = D.plan(target)
    T = len(years)
    info["stem"] = STEM
    if annual:
        bm = np.repeat(base[:, None].astype(np.float32), 12, axis=1)
        return libs, years, ttm, bm, info
    cache: dict = {}
    mk = np.stack([np.mean([_mon(cache, s, int(y)).astype(np.float64) for s, y, _ in rows], axis=0) for rows in ttm])
    Sm = D.smoother(T, D.SIG)
    Lm = (Sm @ mk.reshape(T, -1)).reshape(mk.shape)
    bm = (Lm - mk).astype(np.float32)
    land = S.MASK >= 0

    def rms(a):
        return float(np.sqrt((a[..., land] ** 2).mean()))

    for t in (0, 43, 85):  # member-mean monthly level after the shift equals the smoothed monthly level
        assert float(np.abs(mk[t] + bm[t] - Lm[t]).max()) < 1e-3
    res_ann = mk + base[:, None] - Lm  # monthly level error that the annual shift leaves in the pool mean
    info.update(annual_shift_rms_land=[rms(base[:, k]) for k in range(3)],
                monthly_shift_rms_land=[rms(bm[:, :, k]) for k in range(3)],
                monthly_residual_after_annual_rms_land=[rms(res_ann[:, :, k]) for k in range(3)])
    if target in TRAIN_SSPS:
        tr = np.stack([_mon(cache, target, int(y)).astype(np.float64) for y in years])
        ts = (Sm @ tr.reshape(T, -1)).reshape(tr.shape)
        info.update(level_rmse_vs_truth_s20_raw=[rms(mk[:, :, k] - ts[:, :, k]) for k in range(3)],
                    level_rmse_vs_truth_s20_annual=[rms(res_ann[:, :, k] + Lm[:, :, k] - ts[:, :, k]) for k in range(3)],
                    level_rmse_vs_truth_s20_monthly=[rms(Lm[:, :, k] - ts[:, :, k]) for k in range(3)])
    return libs, years, ttm, bm, info


def temp_task_m(task):
    """dfls_span.temp_task with a (12,3,lat,lon) delta indexed by the calendar month of each day."""
    tag, ty, rows, base, nofloor = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP}
        tas_keep, mon0 = [], None
        for scen, y, _ in rows:
            ds = fit_axis(D._src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            mi = ds["time"].dt.month.values - 1
            ds = ds.copy(deep=True)
            for k, v in enumerate(TVARS):
                assert ds[v].dims[0] == "time"
                ds[v].values = (ds[v].values + base[mi, k]).astype(ds[v].dtype)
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
        print(f"ok T {tag} {ty} n={n} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def run(target: str, nw: int, only=None, annual: bool = False) -> np.ndarray:
    ref = np.load(OUT / f"pred_{target}_s20.npy")  # DFLS20R1 prediction of the same target: pr columns + read-out
    libs, years, tt, bm, info = plan_m(target, annual)
    print("PLAN", json.dumps(info), flush=True)
    sel = [t for t in range(len(years)) if only is None or int(years[t]) in only]
    tasks = [(target, int(years[t]), tt[t], bm[t], False) for t in sel]
    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    yi = {int(y): t for t, y in enumerate(years)}
    with mp.get_context("spawn").Pool(min(nw, D.NW_TEMP), initializer=D._init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task_m, tasks):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    if only is not None:
        return pred[sel]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{STEM}.npy", pred)
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        pi, p0 = S.per_index_scores(gt, pred), S.per_index_scores(gt, ref)
        info.update(new=pi, s20=p0, new_mean=float(np.nanmean(list(pi.values()))), s20_mean=float(np.nanmean(list(p0.values()))))
        print("EVAL %s %s s20 %.5f new %.5f" % (target, STEM, info["s20_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{p0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
    (OUT / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1))
    print("wrote", OUT / f"pred_{target}_{STEM}.npy", flush=True)
    return pred


def check(nw: int) -> None:
    """The parent's annual delta sent through the monthly code path must reproduce the parent prediction."""
    ref = np.load(OUT / f"pred_ssp245_{PARENT_STEM}.npy")
    yrs = [2050, 2100]
    got = run("ssp245", nw, only=yrs, annual=True)
    cols = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
    ad = np.abs(got[:, cols] - ref[[y - 2015 for y in yrs]][:, cols])
    d, dm = float(ad.max()), float(ad.mean())
    tol = float(os.environ.get("DFLS_CHECK_TOL", 0))
    print(f"CHECK {STEM} annual-path ssp245 {yrs} max|d| vs pred_ssp245_{PARENT_STEM}.npy {d:.3e} mean|d| {dm:.3e} tol {tol:g}", flush=True)
    if d > tol or (tol > 0 and dm > 1e-5):
        raise SystemExit(3)
    print("CHECK PASS", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "monlib":
        monlib(int(sys.argv[2]))
    elif mode == "check":
        check(int(sys.argv[2]))
    elif mode == "plan":
        print("PLAN", json.dumps(plan_m(sys.argv[2])[-1]), flush=True)
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]), [int(y) for y in sys.argv[4].split(",")] if len(sys.argv) > 4 else None)
    elif mode == "loso":
        D.loso()
    elif mode == "write":
        D.write()
    else:
        raise SystemExit(__doc__)
