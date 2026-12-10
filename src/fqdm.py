"""Pooled forced quantile-delta mapping (fqdm) of daily fields on analog template weather.

Fit (training data only): per cell x month, the daily quantiles Q(q), q in QGRID (1, 5..95, 99,
max), of every training year are regressed on the year's 21-yr smoothed GMT (intercept + slope),
over hist 1850-2014 plus the training SSPs (the 2 non-holdout SSPs in validation).
tas, tasmax, tasmin: additive quantiles. pr: log of wet-day (>= 1 mm/day) amounts, plus the
wet-day fraction (linear in GMT). Slopes are pooled across neighbouring cells (3x3 box, periodic
in lon) -- fitted-parameter smoothing, allowed (topic 759538, plan:113).

Run (inference): for each target year y with forced GMT g(y) (gmt_model fit on the training
scenarios), draw M template years from the training SSP pool, nearest smoothed GMT first (as
analog.py). Each template day is shifted by Q_fit(g(y), q*) - Q_fit(g_template, q*) =
slope(q*) * (g(y) - g_template), q* = the day's rank within its template cell-month (pr:
multiplicative on wet-day amounts, then the wet-day count moves by the fitted fraction change).
Official indices are computed per realization; the prediction is their unweighted mean.

Usage:
  python fqdm.py fit <test|ssp126|ssp370|ssp585> [n_workers]
  python fqdm.py run <test|ssp126|ssp370|ssp585> <M> <stride> [n_workers]
  python fqdm.py eval <ssp126|ssp370|ssp585> <M> <stride>
  python fqdm.py premise <ssp126|ssp370|ssp585>
  python fqdm.py smoke x
"""
from __future__ import annotations
import os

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
FQ = OUT / "fqdm"
QGRID = np.array([1.0] + list(range(5, 100, 5)) + [99.0, 100.0])  # 22 levels; 100 = max
NQ = len(QGRID)
TVARS = ["tas", "tasmax", "tasmin"]
WET_MM = 1.0
MIN_WET = 3      # wet days needed for a cell-month-year to enter the pr quantile fit
MIN_YEARS = 10   # fitted years needed for a pr slope (else 0)
NLAT, NLON = 192, 288
C = NLAT * NLON

_S: dict = {}


def _wet_thr(units: str) -> float:
    """1 mm/day in the units of the pr field.

    Parameters
    ----------
    units : str
        Units attribute of pr.

    Returns
    -------
    float
        Wet-day threshold in those units.
    """
    u = units.replace(" ", "")
    if u in ("mm/day", "mmd-1", "mm/d", "mmday-1"):
        return WET_MM
    return WET_MM / 86400.0  # kg m-2 s-1


def _qsorted(srt: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Linear-interpolated quantiles (numpy 'linear') at QGRID from per-column sorted data.

    Parameters
    ----------
    srt : np.ndarray
        (T, C) sorted ascending, valid values first (NaN after `n`).
    n : np.ndarray
        (C,) number of valid values per column.

    Returns
    -------
    np.ndarray
        (NQ, C) quantiles.
    """
    nn = np.maximum(n, 1).astype(np.float64)
    pos = QGRID[:, None] / 100.0 * (nn[None] - 1.0)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, (nn - 1).astype(np.int64)[None])
    fr = pos - lo
    a = np.take_along_axis(srt, lo, axis=0)
    b = np.take_along_axis(srt, hi, axis=0)
    return a + (b - a) * fr


def _levels(libs: dict, scens: list[str]) -> list[tuple[str, int, float]]:
    """(scenario, year, 21-yr smoothed GMT) for every year of `scens`."""
    out = []
    for s in scens:
        for y, g in zip(libs[s]["years"], smoothed_gmt(libs, s)):
            out.append((s, int(y), float(g)))
    return out


def _light_libs() -> dict:
    """Years and annual GMT of every scenario (no index arrays)."""
    libs = {}
    for s in ["historical"] + TRAIN_SSPS:
        yrs = list(SCEN_YEARS[s])
        g = [float(np.load(LIB / s / f"{y}.npz")["gmt"]) for y in yrs]
        libs[s] = {"years": np.array(yrs), "gmt": np.array(g)}
    return libs


def _setup(target: str) -> tuple[str, str, list[str]]:
    """(tag, target scenario, training SSPs) for 'test' or a holdout SSP."""
    if target == "test":
        return "test", "ssp245", list(TRAIN_SSPS)
    return target, target, [s for s in TRAIN_SSPS if s != target]


def _fit_chunk(chunk: list[tuple[str, int, float]]) -> dict:
    """Accumulate quantile-on-GMT regression sums over a chunk of (scen, year, level)."""
    acc = {
        "sy": np.zeros((4, 12, NQ, C)), "sgy": np.zeros((4, 12, NQ, C)),
        "n": np.zeros((4, 12, C)), "sg": np.zeros((4, 12, C)), "sgg": np.zeros((4, 12, C)),
        "fy": np.zeros((12, C)), "fgy": np.zeros((12, C)), "fn": 0.0, "fg": 0.0, "fgg": 0.0,
    }
    srcs: dict = {}
    for scen, year, g in chunk:
        t0 = time.time()
        if scen not in srcs:
            srcs[scen] = open_daily(scen)
        ds = srcs[scen].year(year, 0)
        mon = ds["time"].dt.month.values
        thr = _wet_thr(str(ds["pr"].attrs.get("units", "kg m-2 s-1")))
        for k, v in enumerate(TVARS + ["pr"]):
            arr = ds[v].transpose("time", "lat", "lon").values.reshape(len(mon), C)
            for m in range(12):
                x = arr[mon == m + 1].astype(np.float64)
                if v != "pr":
                    q = _qsorted(np.sort(x, axis=0), np.full(C, x.shape[0]))
                    ok = np.ones(C)
                else:
                    wet = x >= thr
                    nw = wet.sum(axis=0)
                    q = _qsorted(np.sort(np.where(wet, np.log(np.maximum(x, thr)), np.nan), axis=0), nw)
                    ok = (nw >= MIN_WET).astype(np.float64)
                    f = nw / x.shape[0]
                    acc["fy"][m] += f
                    acc["fgy"][m] += g * f
                    q = np.where(ok[None] > 0, q, 0.0)
                acc["sy"][k, m] += q * ok[None]
                acc["sgy"][k, m] += g * q * ok[None]
                acc["n"][k, m] += ok
                acc["sg"][k, m] += g * ok
                acc["sgg"][k, m] += g * g * ok
        acc["fn"] += 1.0
        acc["fg"] += g
        acc["fgg"] += g * g
        print(f"fit {scen} {year} g={g:.3f} {time.time() - t0:.1f}s", flush=True)
    return acc


def _box3(a: np.ndarray) -> np.ndarray:
    """3x3 neighbourhood mean over the last two axes (lat, lon), periodic in lon, edge in lat."""
    p = np.concatenate([a[..., -1:], a, a[..., :1]], axis=-1)
    p = np.concatenate([p[..., :1, :], p, p[..., -1:, :]], axis=-2)
    out = np.zeros_like(a)
    for di in range(3):
        for dj in range(3):
            out += p[..., di:di + a.shape[-2], dj:dj + a.shape[-1]]
    return out / 9.0


def fit(target: str, nw: int) -> Path:
    """Fit pooled quantile slopes on hist + training SSPs; write OUT/fqdm_<tag>.npz."""
    tag, _, train = _setup(target)
    out = OUT / f"fqdm_{tag}.npz"
    libs = _light_libs()
    items = _levels(libs, ["historical"] + train)
    chunks = [items[i::nw] for i in range(nw)]
    tot = None
    with Pool(nw) as pool:
        for acc in pool.imap_unordered(_fit_chunk, chunks):
            if tot is None:
                tot = acc
            else:
                for key in tot:
                    tot[key] += acc[key]
    den = tot["n"] * tot["sgg"] - tot["sg"] ** 2
    b = (tot["n"][:, :, None] * tot["sgy"] - tot["sg"][:, :, None] * tot["sy"]) / np.where(den > 0, den, np.inf)[:, :, None]
    b[3] = np.where((tot["n"][3] >= MIN_YEARS)[:, None], b[3], 0.0)
    fden = tot["fn"] * tot["fgg"] - tot["fg"] ** 2
    bf = (tot["fn"] * tot["fgy"] - tot["fg"] * tot["fy"]) / fden
    b = _box3(b.reshape(4, 12, NQ, NLAT, NLON)).astype(np.float32)
    bf = _box3(bf.reshape(12, NLAT, NLON)).astype(np.float32)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, b=b, bf=bf, qgrid=QGRID, train=np.array(["historical"] + train), n_years=len(items))
    tmp.rename(out)
    print(f"wrote {out} years={len(items)} b(tasmax,jul,q50) mean={float(b[1, 6, 10].mean()):.3f} "
          f"pr q50 jul={float(b[3, 6, 10].mean()):.4f} bf jul={float(bf[6].mean()):.4f}", flush=True)
    return out


def _init(fit_path: str, scens: list[str]) -> None:
    z = np.load(fit_path)
    _S["b"] = z["b"].reshape(4, 12, NQ, C)
    _S["bf"] = z["bf"].reshape(12, C)
    _S["scens"] = scens
    _S["indexer"] = OfficialIndexer()
    _S["ds"] = {}


def _slope_at(bm: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """Interpolate per-cell slopes bm (NQ, C) at per-day quantile levels qs (n, C) in [0, 100]."""
    qc = np.clip(qs, QGRID[0], QGRID[-1])
    j = np.clip(np.searchsorted(QGRID, qc, side="right"), 1, NQ - 1)
    w = (qc - QGRID[j - 1]) / (QGRID[j] - QGRID[j - 1])
    lo = np.take_along_axis(bm, j - 1, axis=0)
    hi = np.take_along_axis(bm, j, axis=0)
    return lo + (hi - lo) * w


def _rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x, axis=0, kind="stable"), axis=0, kind="stable")


def map_year(ds, py: int, delta: float, b: np.ndarray, bf: np.ndarray):
    """Apply the forced quantile-delta shift for GMT gap `delta` to one template year.

    Parameters
    ----------
    ds : xr.Dataset
        Daily fields of template year `py` (optionally preceded by days of py-1).
    py : int
        Template year.
    delta : float
        Target forced GMT minus template smoothed GMT [K].
    b, bf : np.ndarray
        Slopes (4, 12, NQ, C) and wet-fraction slopes (12, C).

    Returns
    -------
    xr.Dataset
        The mapped dataset.
    """
    yr = ds["time"].dt.year.values
    mon = ds["time"].dt.month.values
    cur = yr == py
    q50 = int(np.nonzero(QGRID == 50.0)[0][0])
    thr = _wet_thr(str(ds["pr"].attrs.get("units", "kg m-2 s-1")))
    for k, v in enumerate(TVARS + ["pr"]):
        attrs = dict(ds[v].attrs)
        dims = ds[v].dims
        da = ds[v].transpose("time", "lat", "lon")
        arr = da.values.reshape(len(yr), C).astype(np.float64)
        for m in range(12):
            sel = cur & (mon == m + 1)
            x = arr[sel]
            n = x.shape[0]
            if n == 0:
                continue
            r = _rank(x)
            if v != "pr":
                qs = r / max(n - 1, 1) * 100.0
                arr[sel] = x + _slope_at(b[k, m], qs) * delta
                continue
            wet = x >= thr
            nwet = wet.sum(axis=0)
            rw = r - (n - nwet)[None]
            qs = np.where(nwet[None] > 1, rw / np.maximum(nwet - 1, 1)[None] * 100.0, 50.0)
            fac = np.exp(_slope_at(b[k, m], qs) * delta)
            y = np.where(wet, np.maximum(x * fac, thr), x)
            dn = np.clip(np.rint(n * bf[m] * delta).astype(np.int64), -nwet, n - nwet)
            drop = wet & (rw < -dn[None])  # smallest wet days become dry
            add = (~wet) & (r >= (n - nwet - dn)[None]) & (dn[None] > 0)  # wettest dry days become wet
            y = np.where(drop, 0.0, y)
            y = np.where(add, thr, y)
            arr[sel] = y
        pre = ~cur  # prepended December days of py-1: median-quantile shift
        if pre.any():
            s = b[k, 11, q50][None]
            if v != "pr":
                arr[pre] = arr[pre] + s * delta
            else:
                x = arr[pre]
                arr[pre] = np.where(x >= thr, x * np.exp(s * delta), x)
        new = arr.reshape(da.shape).astype(np.float32)
        ds[v] = (("time", "lat", "lon"), new)
        ds[v] = ds[v].transpose(*dims)
        ds[v].attrs = attrs
    return ds


def _run_one(args: tuple) -> str:
    i, t, ty, sid, py, delta, outdir = args
    out = Path(outdir) / f"{i:06d}.npy"
    if out.exists():
        return f"skip {i}"
    try:
        t0 = time.time()
        scen = _S["scens"][sid]
        if scen not in _S["ds"]:
            _S["ds"][scen] = open_daily(scen)
        ds = _year_slice(_S["ds"][scen], py)
        ds = map_year(ds, py, delta, _S["b"], _S["bf"])
        idx = annual_index_maps(_S["indexer"], ds, py)
        tmp = out.with_name(out.stem + ".tmp.npy")
        np.save(tmp, idx)
        tmp.rename(out)
        return f"ok {i} t={t} {scen}:{py} d={delta:+.3f} {time.time() - t0:.1f}s nonfinite={int((~np.isfinite(idx)).sum())}"
    except Exception:
        return f"FAIL {i}\n{traceback.format_exc()}"


def _plan(target: str, m: int, stride: int) -> tuple:
    tag, tgt, train = _setup(target)
    libs = _light_libs()
    tg, info = target_gmt(libs, tgt, train)
    tg = tg.iloc[::stride]
    rows, deltas = analog_plan(libs, train, tg, m)
    return tag, train, tg, rows, deltas, info


def run(target: str, m: int, stride: int, nw: int) -> None:
    """Fit if needed, map M templates per target year, compute official indices, aggregate."""
    tag, train, tg, rows, deltas, _ = _plan(target, m, stride)
    fit_path = OUT / f"fqdm_{tag}.npz"
    if not fit_path.exists():
        fit(target, nw)
    outdir = FQ / f"out_{tag}_m{m}_s{stride}"
    outdir.mkdir(parents=True, exist_ok=True)
    tasks = [(i, int(a[0]), int(a[1]), int(a[2]), int(a[3]), float(d), str(outdir))
             for i, (a, d) in enumerate(zip(rows, deltas))]
    tasks.sort(key=lambda a: (a[0] % m, a[1]))  # rank-major: nearest templates first
    nfail = 0
    with Pool(nw, initializer=_init, initargs=(str(fit_path), train)) as pool:
        for msg in pool.imap_unordered(_run_one, tasks, chunksize=1):
            nfail += msg.startswith("FAIL")
            print(msg, flush=True)
    if nfail:
        raise SystemExit(f"FAIL {nfail} realization-years failed")
    pred = aggregate(outdir, rows, len(tg))
    np.save(FQ / f"pred_{tag}_m{m}_s{stride}.npy", pred)
    if tag == "test":
        write_parquet(pred, FQ / f"climx_fqdm_m{m}.parquet")
    else:
        evaluate(target, m, stride)


def aggregate(outdir: Path, rows: np.ndarray, nt: int) -> np.ndarray:
    """Unweighted mean of realization indices per target year (the only operation on indices)."""
    tot = np.zeros((nt, 15, NLAT, NLON))
    cnt = np.zeros(nt)
    for i, a in enumerate(rows):
        tot[a[0]] += np.load(outdir / f"{i:06d}.npy")
        cnt[a[0]] += 1
    return (tot / cnt[:, None, None, None]).astype(np.float32)


def write_parquet(pred: np.ndarray, out: Path) -> None:
    """Write a submission parquet to a scratch path with the write_submission.py checks."""
    assert pred.shape == (86, 15, NLAT, NLON), pred.shape
    df = S.to_frame(pred)
    sample = pd.read_parquet(DATA / "kaggle" / "sample_submission.parquet")
    assert list(df.columns) == list(sample.columns)
    assert len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    assert np.isfinite(df[INDEX_COLS].to_numpy()).all()
    df.to_parquet(out, index=False)
    print(f"file={out} sha256={hashlib.sha256(out.read_bytes()).hexdigest()}", flush=True)


def premise(holdout: str) -> dict:
    """Per-cell bias RMSE of annual-mean tasmax: K=45 analog mean vs pooled GMT regression."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    tg, _ = target_gmt(libs, holdout, train)
    truth = libs[holdout]["mean"][:, 1].astype(np.float64)
    lvl = np.concatenate([smoothed_gmt(libs, s) for s in train])
    pm = np.concatenate([libs[s]["mean"][:, 1] for s in train]).astype(np.float64)
    ana = np.stack([pm[np.argsort(np.abs(lvl - g), kind="stable")[:45]].mean(axis=0) for g in tg.to_numpy()])
    rl = np.concatenate([smoothed_gmt(libs, s) for s in ["historical"] + train])
    rm = np.concatenate([libs[s]["mean"][:, 1] for s in ["historical"] + train]).astype(np.float64)
    x = rl - rl.mean()
    sl = _box3(np.tensordot(x, rm - rm.mean(axis=0), axes=(0, 0)) / (x ** 2).sum())
    reg = rm.mean(axis=0)[None] + sl[None] * (tg.to_numpy() - rl.mean())[:, None, None]
    w = np.broadcast_to(np.cos(np.deg2rad(S.LATS))[:, None], truth.shape[1:])
    res = {}
    for name, p in [("analog_k45", ana), ("gmt_regression", reg)]:
        bias = (p - truth).mean(axis=0)
        res[name] = float(np.sqrt((w * bias ** 2).sum() / w.sum()))
    res["premise_holds"] = bool(res["gmt_regression"] < res["analog_k45"])
    print("premise", holdout, res, flush=True)
    return res


def evaluate(holdout: str, m: int, stride: int) -> None:
    """Score fqdm vs K=45 analog on the same holdout years; add the premise read."""
    tag, train, tg, rows, _, info = _plan(holdout, m, stride)
    pred = np.load(FQ / f"pred_{tag}_m{m}_s{stride}.npy")
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    yrs = list(SCEN_YEARS[holdout])
    sel = [yrs.index(int(y)) for y in tg.index]
    gt = libs[holdout]["idx"][sel]
    tg_full, _ = target_gmt(libs, holdout, train)
    ana = analog_predict(libs, train, tg_full, 45)[sel]
    res = {"years": [int(y) for y in tg.index], "fqdm": S.per_index_scores(gt, pred),
           "analog_k45_same_years": S.per_index_scores(gt, ana)}
    for k in ("fqdm", "analog_k45_same_years"):
        res[k + "_mean"] = float(np.nanmean(list(res[k].values())))
    res["premise"] = premise(holdout)
    out = FQ / f"eval_{tag}_m{m}_s{stride}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"EVAL {holdout} fqdm={res['fqdm_mean']:.5f} analog_k45={res['analog_k45_same_years_mean']:.5f} -> {out}", flush=True)


def smoke() -> None:
    """One template year through the fit accumulator, the mapping and the official indices."""
    libs = _light_libs()
    it = _levels(libs, ["ssp370"])[35]
    acc = _fit_chunk([it])
    print("fit chunk ok", float(acc["sy"][1, 6, 10].mean()), flush=True)
    rng = np.random.default_rng(0)
    b = (rng.normal(0, 0.1, (4, 12, NQ, C)) + np.array([1, 1, 1, 0.02])[:, None, None, None]).astype(np.float32)
    bf = np.full((12, C), -0.01, np.float32)
    ds = _year_slice(open_daily(it[0]), it[1])
    before = float(ds["tasmax"].mean())
    wet0 = int((ds["pr"] >= _wet_thr(str(ds["pr"].attrs.get("units", "")))).sum())
    ds = map_year(ds, it[1], 1.0, b, bf)
    wet1 = int((ds["pr"] >= _wet_thr(str(ds["pr"].attrs.get("units", "")))).sum())
    idx = annual_index_maps(OfficialIndexer(), ds, it[1])
    print("map ok tasmax mean", before, "->", float(ds["tasmax"].mean()), "wet days", wet0, "->", wet1,
          "pr units", ds["pr"].attrs.get("units"), "idx", idx.shape,
          "nonfinite", int((~np.isfinite(idx)).sum()), flush=True)


def main() -> None:
    mode = sys.argv[1]
    FQ.mkdir(parents=True, exist_ok=True)
    if mode == "fit":
        fit(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 24)
    elif mode == "eval":
        evaluate(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "premise":
        premise(sys.argv[2])
    elif mode == "smoke":
        smoke()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
