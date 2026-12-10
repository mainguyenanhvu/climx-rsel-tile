"""Re-anchored analog emulator (brief 20261118 I1/I3, BREAKTHROUGH).

A realization uses a nearest-warming-level analog year j, replacing its forced state with a
pooled per-cell GMT regression.  Annual mode fits annual levels; monthly mode fits 12 separate
calendar-month levels and applies the correction to each day by its calendar month:

    tas, tasmax, tasmin += [a_m + b_m*g(y)] - m_j,m
    pr                  *= exp([a'_m + b'_m*g(y)] - log(m_j,m^pr))

The regression uses historical plus training SSPs only.  The template level is the centered
21-year running mean on the continuous historical+SSP record.  Official indices are computed on
the corrected daily fields and the submitted value is the unweighted mean across realizations.

plan:    python reanchor.py plan <target> <k> <year_step> <out.npz> [--monthly]
run:     python reanchor.py run <plan.npz> <outdir> <n_workers> [--monthly]
collect: python shift_plan.py collect <plan.npz> <outdir> <k_list>
"""
from __future__ import annotations

import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from analog import SMOOTH, TRAIN_SSPS, analog_plan, load_lib, smoothed_gmt, target_gmt
from common import OfficialIndexer, annual_index_maps, open_daily
from index_lib import _year_slice, load_monthly_lib

MONTHS = 12
VARS = 4
CHUNK_CELLS = 50_000


def _level(means: np.ndarray) -> np.ndarray:
    """(Y,4,...) annual means -> per-cell levels: tas/tasmax/tasmin as is, pr as log."""
    out = means.astype(np.float64).copy()
    out[:, 3] = np.log(np.maximum(out[:, 3], 1e-12))
    return out


def _running(rec: np.ndarray) -> np.ndarray:
    """Centered 21-year running mean along axis 0, chunked over cells."""
    shp = rec.shape
    flat = rec.reshape(shp[0], -1)
    out = np.empty(flat.shape, dtype=np.float32)
    half = SMOOTH // 2
    min_periods = SMOOTH // 2 + 1
    for lo in range(0, flat.shape[1], CHUNK_CELLS):
        hi = min(lo + CHUNK_CELLS, flat.shape[1])
        values = flat[:, lo:hi].astype(np.float64)
        valid = np.isfinite(values)
        filled = np.where(valid, values, 0.0)
        count_prefix = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(valid, axis=0)])
        sum_prefix = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(filled, axis=0)])
        rows = np.arange(values.shape[0])
        left = np.maximum(rows - half, 0)
        right = np.minimum(rows + half + 1, values.shape[0])
        counts = count_prefix[right] - count_prefix[left]
        sums = sum_prefix[right] - sum_prefix[left]
        rolled = np.full(values.shape, np.nan, dtype=np.float64)
        np.divide(sums, counts, out=rolled, where=counts >= min_periods)
        out[:, lo:hi] = rolled.astype(np.float32)
    return out.reshape(shp)


def _monthly_fit(monthly_libs: dict, reg: list[str], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit OLS level=a+b*GMT independently for every flattened month/variable/cell."""
    y = np.concatenate([monthly_libs[s] for s in reg], axis=0)
    if y.ndim != 5 or y.shape[1:3] != (MONTHS, VARS):
        raise RuntimeError(f"expected monthly library (Y,{MONTHS},{VARS},lat,lon), got {y.shape}")
    n = y.shape[0]
    spatial_shape = y.shape[3:]
    c = MONTHS * VARS * int(np.prod(spatial_shape))
    if len(x) != n:
        raise RuntimeError(f"monthly GMT length {len(x)} != library years {n}")
    flat = y.reshape(n, c)
    valid = np.isfinite(x)
    xv = x[valid].astype(np.float64)
    xm = xv.mean()
    sxx = float(((xv - xm) ** 2).sum())
    if sxx <= 0:
        raise RuntimeError("monthly regression has zero GMT variance")
    pr_mask = np.zeros(c, dtype=bool)
    cell_count = int(np.prod(spatial_shape))
    for month in range(MONTHS):
        start = month * VARS * cell_count + 3 * cell_count
        pr_mask[start : start + cell_count] = True
    a_flat = np.empty(c, dtype=np.float64)
    b_flat = np.empty(c, dtype=np.float64)
    for lo in range(0, c, CHUNK_CELLS):
        hi = min(lo + CHUNK_CELLS, c)
        vals = flat[valid, lo:hi].astype(np.float64)
        local_pr = pr_mask[lo:hi]
        if local_pr.any():
            vals[:, local_pr] = np.log(np.maximum(vals[:, local_pr], 1e-12))
        xc = xv - xm
        slope = (xc[:, None] * vals).sum(axis=0) / sxx
        a_flat[lo:hi] = vals.mean(axis=0) - slope * xm
        b_flat[lo:hi] = slope
    shape = (MONTHS, VARS, *spatial_shape)
    return a_flat.reshape(shape).astype(np.float32), b_flat.reshape(shape).astype(np.float32)


def _monthly_template_levels(monthly_libs: dict, train: list[str]) -> np.ndarray:
    """Continuous historical+SSP levels -> (train,86,12,4,lat,lon) running means."""
    hist = monthly_libs["historical"]
    template_shape = monthly_libs[train[0]].shape[1:]
    sm = np.empty((len(train), len(monthly_libs[train[0]]), *template_shape), dtype=np.float32)
    for i, scen in enumerate(train):
        rec = np.concatenate([hist, monthly_libs[scen]], axis=0)
        rec[:, :, 3, :, :] = np.log(np.maximum(rec[:, :, 3, :, :], 1e-12))
        sm[i] = _running(rec)[-len(monthly_libs[scen]):]
    return sm


def plan(target: str, k: int, step: int, out: Path, monthly: bool = False) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    train = [s for s in TRAIN_SSPS if s != target]
    tg, info = target_gmt(libs, target, train)
    tg = tg[(tg.index - tg.index[0]) % step == 0]
    reg = ["historical"] + train
    x = np.concatenate([smoothed_gmt(libs, s) for s in reg])
    rows, _ = analog_plan(libs, train, tg, k)
    gt = tg.to_numpy()[rows[:, 0]]
    if monthly:
        monthly_libs = {s: load_monthly_lib(s) for s in reg}
        a, b = _monthly_fit(monthly_libs, reg, x)
        sm = _monthly_template_levels(monthly_libs, train)
        sm_path = out.with_name(out.stem + "_sm.npy")
        np.save(sm_path, sm)
        np.savez(
            out,
            tasks=rows,
            delta=gt,
            scens=np.array(train),
            a=a,
            b=b,
            sm_path=str(sm_path.resolve()),
            sm_y0=2015,
            years=tg.index.to_numpy(),
            target=target,
            k=k,
            mode="monthly",
        )
        print(f"monthly plan: {len(rows)} tasks; taus {info['taus']}; sm {sm_path}")
        return
    y = np.concatenate([_level(libs[s]["mean"]) for s in reg])
    ok = ~np.isnan(x)
    xm = x[ok].mean()
    b = np.tensordot(x[ok] - xm, y[ok] - y[ok].mean(0), axes=(0, 0)) / ((x[ok] - xm) ** 2).sum()
    a = y[ok].mean(0) - b * xm
    hist_lvl = _level(libs["historical"]["mean"])
    sm = {s: _running(np.concatenate([hist_lvl, _level(libs[s]["mean"])]))[-86:].astype(np.float32) for s in train}
    np.savez(
        out,
        tasks=rows,
        delta=gt,
        scens=np.array(train),
        a=a.astype(np.float32),
        b=b.astype(np.float32),
        sm=np.stack([sm[s] for s in train]),
        sm_y0=2015,
        years=tg.index.to_numpy(),
        target=target,
        k=k,
        mode="annual",
    )
    print(f"{len(rows)} tasks; taus {info['taus']}")


_S: dict = {}


def _init(plan_path: str) -> None:
    z = np.load(plan_path, allow_pickle=True)
    mode = str(z["mode"]) if "mode" in z.files else "annual"
    if mode == "monthly":
        sm = np.load(str(z["sm_path"]), mmap_mode="r")
    else:
        sm = z["sm"]
    _S.update(
        scens=[str(s) for s in z["scens"]],
        a=z["a"],
        b=z["b"],
        sm=sm,
        y0=int(z["sm_y0"]),
        monthly=mode == "monthly",
        indexer=OfficialIndexer(),
        ds={},
    )
    z.close()


def _apply_monthly(ds, d: np.ndarray) -> None:
    """Apply (12,4,lat,lon) corrections by each day's calendar month."""
    months = ds["time"].dt.month.values - 1
    day = d[months]
    for kk, var in enumerate(["tas", "tasmax", "tasmin"]):
        da = ds[var].transpose("time", "lat", "lon")
        attrs = dict(da.attrs)
        attrs["units"] = "K"
        ds[var] = da.copy(data=(da.values + day[:, kk]).astype(da.dtype))
        ds[var].attrs = attrs
    da = ds["pr"].transpose("time", "lat", "lon")
    attrs = dict(da.attrs)
    ds["pr"] = da.copy(data=(da.values * np.exp(day[:, 3])).astype(da.dtype))
    ds["pr"].attrs = attrs


def _apply_annual(ds, d: np.ndarray) -> None:
    """Apply (4,lat,lon) annual corrections to every day."""
    for kk, var in enumerate(["tas", "tasmax", "tasmin"]):
        da = ds[var].transpose("time", "lat", "lon")
        attrs = dict(da.attrs)
        attrs["units"] = "K"
        ds[var] = da.copy(data=(da.values + d[kk][None, :, :]).astype(da.dtype))
        ds[var].attrs = attrs
    da = ds["pr"].transpose("time", "lat", "lon")
    attrs = dict(da.attrs)
    ds["pr"] = da.copy(data=(da.values * np.exp(d[3])[None, :, :]).astype(da.dtype))
    ds["pr"].attrs = attrs


def run_one(args: tuple) -> str:
    i, t, ty, sid, py, g, outdir = args
    out = Path(outdir) / f"{i:06d}.npy"
    if out.exists():
        return f"skip {i}"
    try:
        t0 = time.time()
        scen = _S["scens"][sid]
        if scen not in _S["ds"]:
            _S["ds"][scen] = open_daily(scen)
        ds = _year_slice(_S["ds"][scen], py)
        d = _S["a"] + _S["b"] * g - _S["sm"][sid, py - _S["y0"]]
        if _S["monthly"]:
            _apply_monthly(ds, d)
        else:
            _apply_annual(ds, d)
        idx = annual_index_maps(_S["indexer"], ds, py)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, idx)
        tmp.rename(out)
        return (
            f"ok {i} t={t} {scen}:{py} g={g:.3f} |d_tx| med "
            f"{np.median(np.abs(d[1])):.3f} {time.time() - t0:.1f}s"
        )
    except Exception:
        return f"FAIL {i}\n{traceback.format_exc()}"


def run(plan_path: str, outdir: str, nw: int, monthly: bool = False) -> None:
    Path(outdir).mkdir(parents=True, exist_ok=True)
    z = np.load(plan_path, allow_pickle=True)
    mode = str(z["mode"]) if "mode" in z.files else "annual"
    z.close()
    if monthly != (mode == "monthly"):
        raise ValueError(f"--monthly={monthly} does not match plan mode {mode}")
    z = np.load(plan_path, allow_pickle=True)
    tasks = [
        (i, int(r[0]), int(r[1]), int(r[2]), int(r[3]), float(g), outdir)
        for i, (r, g) in enumerate(zip(z["tasks"], z["delta"]))
    ]
    z.close()
    per_t = len(tasks) // len(set(t[1] for t in tasks))
    tasks.sort(key=lambda a: (a[0] % per_t, a[1]))
    failures = 0
    with Pool(nw, initializer=_init, initargs=(plan_path,)) as pool:
        for msg in pool.imap_unordered(run_one, tasks, chunksize=1):
            print(msg, flush=True)
            failures += int(msg.startswith("FAIL"))
    if failures:
        raise SystemExit(f"{failures} tasks failed")


def _parse_flag(args: list[str]) -> tuple[list[str], bool]:
    monthly = "--monthly" in args
    if monthly:
        args.remove("--monthly")
    return args, monthly


if __name__ == "__main__":
    command = sys.argv[1]
    args, monthly = _parse_flag(sys.argv[2:])
    if command == "plan":
        if len(args) != 4:
            raise SystemExit("usage: reanchor.py plan <target> <k> <year_step> <out.npz> [--monthly]")
        plan(args[0], int(args[1]), int(args[2]), Path(args[3]), monthly=monthly)
    elif command == "run":
        if len(args) != 3:
            raise SystemExit("usage: reanchor.py run <plan.npz> <outdir> <n_workers> [--monthly]")
        run(args[0], args[1], int(args[2]), monthly=monthly)
    else:
        raise SystemExit("usage: reanchor.py {plan|run} ...")
