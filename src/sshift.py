"""sshift: per-cell x month GMT-linear shift of daily tasmax/tasmin on the T1 analog lineage (B1, 2026-11-18).

Emulator = taxis.py (T1, analog K nearest-warming-level pool years on the test time axis). Before the
official index code, every analog realization of target year t gets
    tasmax += d_max[c, m](g_t),  tasmin += d_min[c, m](g_t),  tas += (d_max + d_min) / 2
with d[c, m](g) = a[c, m] + b[c, m] * g and g_t the emulated smoothed GMT of the target year (same as T1).
tas is moved by the mean of the two shifts so that it stays the official tas = (tasmax + tasmin) / 2
definition up to the original residual (GSL reads tas). pr is untouched.

a, b are least squares on residuals r = truth monthly mean - emulated K-mean monthly mean of
leave-one-SSP-out analog runs INSIDE the target's training pool (nested, no holdout used):
  ssp126 holdout <- LOSO residuals of {ssp370 from ssp585, ssp585 from ssp370}
  ssp370 holdout <- LOSO residuals of {ssp126 from ssp585, ssp585 from ssp126}
  ssp245 test    <- LOSO residuals of {each training SSP from the other two}
A ridge on b (c * Sxx, c in RIDGE_C) and a box smoothing of a, b over neighbouring cells (half-width in
SMOOTH_W; topic 759538 allows pooling fitted parameters) are chosen by leave-one-residual-set-out MSE
inside the pool. The indices are the official ones on the shifted daily fields; the prediction is the
unweighted mean over the K realizations.

Usage:
  python sshift.py fit <target> <k>          monthly library (if missing), fit, task plan
  python sshift.py run <target> <k> <nw>     official indices of every shifted realization (resumable)
  python sshift.py collect <target> <k>      K-mean prediction; holdouts scored vs truth and T1
  python sshift.py summary <k>               2-holdout mean vs T1
"""
from __future__ import annotations

import json
import shutil
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS, OfficialIndexer, annual_index_maps, open_daily
from index_lib import PREPEND_DAYS
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

OUT = DERIVED / "sshift"
MON = OUT / "mon"
Y0 = 2015
RIDGE_C = [0.0, 0.25, 1.0, 4.0, np.inf]
SMOOTH_W = [0, 1, 2]
T1_2HOLDOUT = 0.0850  # plan:198
_ST: dict = {}


# ------------------------------------------------------------------ monthly-mean library
def _mon_task(task: tuple[str, int]) -> tuple[tuple[str, int], np.ndarray | str]:
    """Monthly means of tasmax, tasmin of one (scenario, year).

    Parameters
    ----------
    task : (scenario, year)

    Returns
    -------
    (task, float32 (2, 12, lat, lon)) or (task, traceback text)
    """
    scen, year = task
    try:
        if scen not in _ST:
            _ST[scen] = open_daily(scen)
        ds = _ST[scen].year(year, 0)
        mon = ds[["tasmax", "tasmin"]].groupby("time.month").mean("time")
        arr = np.stack([mon[v].transpose("month", "lat", "lon").values for v in ["tasmax", "tasmin"]])
        assert arr.shape[1] == 12
        return task, arr.astype(np.float32)
    except Exception:
        return task, traceback.format_exc()


def monthly_lib(scens: list[str], nw: int) -> dict[str, np.ndarray]:
    """Load (building when missing) the monthly-mean library (86, 2, 12, lat, lon) per scenario.

    Parameters
    ----------
    scens : training SSPs needed
    nw : worker processes

    Returns
    -------
    dict scenario -> float32 array
    """
    MON.mkdir(parents=True, exist_ok=True)
    todo = [s for s in scens if not (MON / f"{s}.npy").exists()]
    if todo:
        tasks = [(s, y) for s in todo for y in range(Y0, LAST_YEAR + 1)]
        res: dict = {}
        with Pool(nw) as p:
            for task, arr in p.imap_unordered(_mon_task, tasks):
                if isinstance(arr, str):
                    raise RuntimeError(f"monthly {task} failed:\n{arr}")
                res[task] = arr
        for s in todo:
            arr = np.stack([res[(s, y)] for y in range(Y0, LAST_YEAR + 1)])
            tmp = MON / f"{s}.{time.time_ns()}.tmp.npy"
            np.save(tmp, arr)
            tmp.rename(MON / f"{s}.npy")
            print(f"monthly lib {s} {arr.shape}", flush=True)
    return {s: np.load(MON / f"{s}.npy", mmap_mode="r") for s in scens}


# ------------------------------------------------------------------ fitting
def loso_residual(libs: dict, mon: dict, s: str, pool: list[str], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Residual of the analog emulator for training SSP `s` emulated from `pool` (s not in pool).

    Parameters
    ----------
    libs : index libraries (historical + training SSPs)
    mon : monthly-mean libraries
    s : emulated training SSP
    pool : template SSPs
    k : analog count

    Returns
    -------
    r : float32 (86, 2, 12, lat, lon) truth minus emulated K-mean monthly mean
    g : float64 (86,) emulated smoothed GMT of s (forcing emulator fit on hist + pool)
    """
    tg, _ = target_gmt(libs, s, pool)
    table = analog_table(libs, pool, tg, k)
    r = np.empty(mon[s].shape, dtype=np.float32)
    for t, rows in enumerate(table):
        acc = np.zeros(mon[s].shape[1:], dtype=np.float64)
        for scen, y, _ in rows:
            acc += mon[scen][y - Y0]
        r[t] = mon[s][t] - (acc / len(rows)).astype(np.float32)
    return r, tg.to_numpy()


def fit_ab(sets: list[tuple[np.ndarray, np.ndarray]], c: float, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Pooled per-cell x month least squares r = a + b g with ridge c * Sxx on b, then box smoothing.

    Parameters
    ----------
    sets : list of (r, g) residual sets
    c : ridge factor (np.inf -> b = 0)
    w : box half-width in cells (lat clipped, lon periodic)

    Returns
    -------
    a, b : float32 (2, 12, lat, lon)
    """
    g = np.concatenate([x[1] for x in sets])
    gbar = g.mean()
    sxx = float(((g - gbar) ** 2).sum())
    n = len(g)
    rbar = sum(x[0].astype(np.float64).sum(0) for x in sets) / n
    if np.isinf(c):
        b = np.zeros_like(rbar)
    else:
        sxr = sum(np.tensordot(x[1] - gbar, x[0].astype(np.float64), axes=(0, 0)) for x in sets)
        b = sxr / (sxx * (1.0 + c))
    a = rbar - b * gbar
    if w:
        size = (1, 1, 2 * w + 1, 2 * w + 1)
        mode = ("nearest", "nearest", "nearest", "wrap")
        a = uniform_filter(a, size=size, mode=mode)
        b = uniform_filter(b, size=size, mode=mode)
    return a.astype(np.float32), b.astype(np.float32)


def _mse(r: np.ndarray, g: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    err = 0.0
    for t in range(len(g)):
        err += float(((r[t] - (a + b * g[t])) ** 2).mean())
    return err / len(g)


def fit(target: str, k: int, nw: int) -> None:
    """Nested LOSO fit of a, b for `target` and its task plan (writes OUT/fit_<target>_k<k>.npz)."""
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    mon = monthly_lib(pool, nw)
    sets = {s: loso_residual(libs, mon, s, [x for x in pool if x != s], k) for s in pool}
    for s, (r, g) in sets.items():
        print(f"LOSO {s} from {[x for x in pool if x != s]}: g {g.min():.2f}..{g.max():.2f} "
              f"|r| mean tasmax {np.abs(r[:, 0]).mean():.3f} tasmin {np.abs(r[:, 1]).mean():.3f}", flush=True)
    grid = {}
    zero = sum(_mse(r, g, 0.0, 0.0) for r, g in sets.values())
    for c in RIDGE_C:
        for w in SMOOTH_W:
            e = 0.0
            for s in pool:
                a, b = fit_ab([sets[x] for x in pool if x != s], c, w)
                e += _mse(*sets[s], a, b)
            grid[f"c={c} w={w}"] = e
            print(f"select c={c} w={w} cv_mse {e:.5f} (no shift {zero:.5f})", flush=True)
    best = min(grid, key=grid.get)
    c = float(best.split()[0][2:])
    w = int(best.split()[1][2:])
    a, b = fit_ab(list(sets.values()), c, w)
    tg, ginfo = target_gmt(libs, target, pool)
    table = analog_table(libs, pool, tg, k)
    years = tg.index.to_numpy()
    tasks = []
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for scen, y, _ in rows:
            tasks.append((t, TRAIN_SSPS.index(scen), y, nd))
    np.savez(OUT / f"fit_{target}_k{k}.npz", a=a, b=b, g=tg.to_numpy(), years=years,
             tasks=np.array(tasks, dtype=np.int64), target=target, k=k)
    d = a[None] + b[None] * tg.to_numpy()[:, None, None, None, None]
    info = {"target": target, "pool": pool, "k": k, "chosen": best, "grid_cv_mse": grid, "no_shift_cv_mse": zero,
            "gmt": ginfo, "d_abs_mean": [float(np.abs(d[:, 0]).mean()), float(np.abs(d[:, 1]).mean())]}
    (OUT / f"fitinfo_{target}_k{k}.json").write_text(json.dumps(info, indent=1, default=float))
    print(f"FIT {target} chosen {best}; |d| tasmax {info['d_abs_mean'][0]:.3f} tasmin {info['d_abs_mean'][1]:.3f}; "
          f"{len(tasks)} tasks", flush=True)


# ------------------------------------------------------------------ shifted realizations
def _init(fit_path: str) -> None:
    z = np.load(fit_path)
    _ST.update(a=z["a"], b=z["b"], g=z["g"], indexer=OfficialIndexer(), ds={})


def run_one(args: tuple) -> str:
    """Official indices of one shifted analog realization (saved as <outdir>/<i>.npy)."""
    i, t, sid, y, nd, outdir = args
    out = Path(outdir) / f"{i:06d}.npy"
    if out.exists():
        return f"skip {i}"
    try:
        t0 = time.time()
        scen = TRAIN_SSPS[sid]
        if scen not in _ST["ds"]:
            _ST["ds"][scen] = open_daily(scen)
        ds = fit_axis(_ST["ds"][scen].year(y, PREPEND_DAYS), y, nd)
        d = _ST["a"] + _ST["b"] * _ST["g"][t]  # (2, 12, lat, lon)
        m = ds["time"].dt.month.values - 1
        dmax, dmin = d[0][m], d[1][m]
        for v, dv in (("tasmax", dmax), ("tasmin", dmin), ("tas", 0.5 * (dmax + dmin))):
            da = ds[v].transpose("time", "lat", "lon")
            ds[v] = da.copy(data=(da.values + dv).astype(da.dtype))
        idx = annual_index_maps(_ST["indexer"], ds, y)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, idx)
        tmp.rename(out)
        return f"ok {i} t={t} {scen}:{y} {nd}d {time.time() - t0:.1f}s nonfinite={int((~np.isfinite(idx)).sum())}"
    except Exception:
        return f"FAIL {i}\n{traceback.format_exc()}"


def run(target: str, k: int, nw: int, limit: int | None = None) -> None:
    fp = OUT / f"fit_{target}_k{k}.npz"
    outdir = OUT / f"out_{target}_k{k}"
    outdir.mkdir(parents=True, exist_ok=True)
    z = np.load(fp)
    tasks = [(i, int(t), int(s), int(y), int(nd), str(outdir)) for i, (t, s, y, nd) in enumerate(z["tasks"])]
    if limit:
        tasks = tasks[:limit]
    nfail = 0
    with Pool(nw, initializer=_init, initargs=(str(fp),)) as p:
        for msg in p.imap_unordered(run_one, tasks, chunksize=1):
            if msg.startswith("FAIL"):
                nfail += 1
                print(msg, flush=True)
            elif limit:
                print(msg, flush=True)
    if nfail:
        raise SystemExit(f"{nfail} tasks failed")


def collect(target: str, k: int) -> None:
    z = np.load(OUT / f"fit_{target}_k{k}.npz")
    outdir = OUT / f"out_{target}_k{k}"
    tasks = z["tasks"]
    nt = len(z["years"])
    missing = [i for i in range(len(tasks)) if not (outdir / f"{i:06d}.npy").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(tasks)} outputs missing")
    pred = np.zeros((nt, 15, 192, 288), dtype=np.float64)
    cnt = np.zeros(nt)
    for i, row in enumerate(tasks):
        pred[row[0]] += np.load(outdir / f"{i:06d}.npy")
        cnt[row[0]] += 1
    assert (cnt == k).all(), cnt
    pred = (pred / cnt[:, None, None, None]).astype(np.float32)
    assert np.isfinite(pred).all()
    out = OUT / f"pred_{target}_sshift_k{k}.npy"
    np.save(out, pred)
    info = {"target": target, "k": k}
    if target in TRAIN_SSPS:
        gt = load_lib(target)["idx"]
        t1 = np.load(DERIVED / "taxis" / f"pred_{target}_taxis_k{k}.npy")
        info["t1"] = S.per_index_scores(gt, t1)
        info["sshift"] = S.per_index_scores(gt, pred)
        info["t1_mean"] = float(np.mean(list(info["t1"].values())))
        info["sshift_mean"] = float(np.mean(list(info["sshift"].values())))
        print("EVAL %s k%d t1 %.5f sshift %.5f" % (target, k, info["t1_mean"], info["sshift_mean"]))
        print(" ".join(f"{c}:{info['t1'][c]:.3f}>{info['sshift'][c]:.3f}" for c in INDEX_COLS))
    (OUT / f"info_{target}_k{k}.json").write_text(json.dumps(info, indent=1))
    print("wrote", out, flush=True)
    shutil.rmtree(outdir)  # 3.3 MB per realization; the K-mean is the only artifact used


def summary(k: int) -> None:
    infos = [OUT / f"info_{h}_k{k}.json" for h in ("ssp126", "ssp370")]
    if not all(p.exists() for p in infos):
        print("SUMMARY pending:", [p.name for p in infos if not p.exists()])
        return
    d = [json.loads(p.read_text()) for p in infos]
    m = float(np.mean([x["sshift_mean"] for x in d]))
    t1 = float(np.mean([x["t1_mean"] for x in d]))
    per = {c: round(float(np.mean([x["sshift"][c] - x["t1"][c] for x in d])), 4) for c in INDEX_COLS}
    verdict = "FALSIFIED" if m <= T1_2HOLDOUT else "PASS"
    line = (f"SUMMARY 2-holdout sshift {m:.5f} vs T1 {t1:.5f} (gate {T1_2HOLDOUT}, plan:198) delta {m - t1:+.5f} "
            f"ssp126 {d[0]['sshift_mean']:.5f} ssp370 {d[1]['sshift_mean']:.5f} -> {verdict}; per-index delta {per}")
    print(line)
    (OUT / f"summary_k{k}.txt").write_text(line + "\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fit":
        fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif mode == "collect":
        collect(sys.argv[2], int(sys.argv[3]))
    elif mode == "summary":
        summary(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
