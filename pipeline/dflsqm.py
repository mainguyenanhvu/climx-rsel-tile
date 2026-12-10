"""DFLSQ-M (brief climx.20261205 I2; bt 20261204 a00211): quantile-resolved monthly level on the GSPAN pool.

Graded parent DFLS-M (59323335, 0.09920): the 45 span-GMT pool members of target year t get, per cell, variable
and calendar month m, one additive delta  S20_t(pool monthly mean level) - (pool monthly mean of year t).
Here the delta is resolved by quantile as well: per (t, variable, m, cell) the pooled member-day quantiles q_t at
P = 0.005 .. 0.995 (11 levels, the DFLSQ set) are smoothed over target years with the same sigma-20 smoother
(level order restored by a running max), and every member day x of month m is mapped
    x -> x + interp(x; q_t[m], q~_t[m] - q_t[m])   (piecewise linear, flat outside the end levels; dflsq.qmap).
Members (dfls_span.plan with DFLS_GMT=span, KT=45), GSL floor rule, the 6 pr columns (DFLS20R1 pr path) and the
unweighted member mean are those of the parent. No operation touches a computed index map except that mean.

Identity check: with the quantile delta forced to the parent's monthly delta at every level, the code path must
reproduce the parent prediction pred_ssp245_m20_pool45_gspan.npy on 2050 and 2100 (max|d| = 0, else exit 3).

Usage (scratch dir on the data disk, output parquet path):
  python dflsqm.py job <scratch> <out.parquet> <nw> [nwq]     check -> ssp245 -> write -> validate -> holdouts -> loso
  python dflsqm.py smoke <scratch> <year> <nmembers>            zero map == unshifted; constant map == monthly shift
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ["DFLS_LEVEL"] = "s20"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ["DFLS_KT"] = "45"
os.environ["DFLS_GMT"] = "span"

import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import dfls_span as D  # noqa: E402
import dfls_month as M  # noqa: E402  (monthly pool level plan_m and the parent temp task)
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, PRI, fit_axis  # noqa: E402
from dflsq import P, qmap  # noqa: E402
import scoring as S  # noqa: E402

PY = sys.executable
PARENT = "m20_pool45_gspan"  # graded DFLS-M 59323335
STEM = "qm20_pool45_gspan"
TCOLS = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
_ST: dict = {}


def _apply(ds: xr.Dataset, q: np.ndarray, d: np.ndarray) -> xr.Dataset:
    """q, d (3,12,L,lat,lon): map every day of the slice by its calendar month."""
    ds = ds.copy(deep=True)
    mon = ds["time"].dt.month.values
    for k, v in enumerate(TVARS):
        assert ds[v].dims[0] == "time"
        a = ds[v].values
        for m in np.unique(mon):
            s = mon == m
            a[s] = qmap(a[s], q[k, m - 1], d[k, m - 1])
        ds[v].values = a
    return ds


def qd_task(task):
    """(tag, ty, rows) -> (tag, ty, q (3,12,L,lat,lon)): pooled member-day quantiles per month of target year ty."""
    tag, ty, rows = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        q = np.empty((3, 12, len(P), 192, 288), dtype=np.float32)
        mon0 = None
        for k, v in enumerate(TVARS):  # one variable at a time: 45 x 365 days float32 ~ 3.6 GB
            buf = None
            for i, (scen, y, _) in enumerate(rows):
                ds = fit_axis(D._src(scen, "t").year(y, PREPEND_DAYS), y, nd)
                ys = np.nonzero(ds["time"].dt.year.values == y)[0]
                assert len(ys) == nd
                mon = ds["time"].dt.month.values[ys]
                if mon0 is None:
                    mon0 = mon
                assert np.array_equal(mon, mon0), "month layout differs across templates"
                if buf is None:
                    buf = np.empty((nd, len(rows), 192, 288), dtype=np.float32)
                buf[:, i] = ds[v].values[ys]
            for m in range(1, 13):
                pool = buf[mon0 == m].reshape(-1, 192, 288)
                q[k, m - 1] = np.quantile(pool, P, axis=0).astype(np.float32)
                del pool
            del buf
        assert np.isfinite(q).all()
        print(f"ok Q {tag} {ty} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, q
    except Exception:
        return tag, ty, traceback.format_exc()


def temp_task(task):
    """(tag, ty, rows, spec) -> member-mean TEMP + GSL maps; spec = ("q", fq, fs, t) | ("arr", q, d) | ("mon", bm) | None."""
    tag, ty, rows, spec = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP}
        tas_keep, mon0 = [], None
        qd = None
        if spec is not None and spec[0] == "q":
            q = np.load(spec[1], mmap_mode="r")[spec[3]].astype(np.float32)
            qd = (q, np.load(spec[2], mmap_mode="r")[spec[3]].astype(np.float32) - q)
        elif spec is not None and spec[0] == "arr":
            qd = (spec[1], spec[2])
        for scen, y, _ in rows:
            ds = fit_axis(D._src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            if qd is not None:
                ds = _apply(ds, *qd)
            elif spec is not None and spec[0] == "mon":  # the parent's monthly additive shift (dfls_month.temp_task_m)
                mi = ds["time"].dt.month.values - 1
                ds = ds.copy(deep=True)
                for k, v in enumerate(TVARS):
                    ds[v].values = (ds[v].values + spec[1][mi, k]).astype(ds[v].dtype)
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


def qd_build(scr: Path, target: str, years, tt, nwq: int):
    """Pass 1 (resumable per year) -> scr/qd_<target>.npy and the year-smoothed scr/qs_<target>.npy."""
    fq, fs = scr / f"qd_{target}.npy", scr / f"qs_{target}.npy"
    if fq.exists() and fs.exists():
        return fq, fs
    tmp = scr / f"qd_{target}"
    tmp.mkdir(parents=True, exist_ok=True)
    todo = [(target, int(years[t]), tt[t]) for t in range(len(years)) if not (tmp / f"y{int(years[t])}.npy").exists()]
    if todo:
        with mp.get_context("spawn").Pool(nwq, initializer=D._init, maxtasksperchild=1) as p:
            for tag, ty, q in p.imap_unordered(qd_task, todo):
                if isinstance(q, str):
                    raise RuntimeError(f"qd task {tag} {ty} failed:\n{q}")
                np.save(tmp / f"y{ty}.npy", q)
    T = len(years)
    qd = np.lib.format.open_memmap(fq.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32, shape=(T, 3, 12, len(P), 192, 288))
    for t in range(T):
        qd[t] = np.load(tmp / f"y{int(years[t])}.npy")
    qd.flush()
    Sm = D.smoother(T, D.SIG).astype(np.float32)
    qs = np.lib.format.open_memmap(fs.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32, shape=qd.shape)
    for k in range(3):
        for m in range(12):
            blk = np.asarray(qd[:, k, m], dtype=np.float32)  # (T,L,lat,lon)
            sm = (Sm @ blk.reshape(T, -1)).reshape(blk.shape)
            qs[:, k, m] = np.maximum.accumulate(sm, axis=1)
    qs.flush()
    land = S.MASK >= 0
    md = [float(np.mean([np.abs(np.asarray(qs[:, k, m]) - np.asarray(qd[:, k, m]))[..., land].mean() for m in range(12)]))
          for k in range(3)]
    print(f"QD {target} land mean|q~-q| tas {md[0]:.4f} tasmax {md[1]:.4f} tasmin {md[2]:.4f}", flush=True)
    del qd, qs
    os.replace(fq.with_suffix(".tmp.npy"), fq)
    os.replace(fs.with_suffix(".tmp.npy"), fs)
    for f in tmp.glob("y*.npy"):
        f.unlink()
    tmp.rmdir()
    return fq, fs


def run(scr: Path, target: str, nw: int, nwq: int) -> None:
    fp = scr / f"pred_{target}_{STEM}.npy"
    if fp.exists():
        print(f"skip {target} (pred exists)", flush=True)
        return
    ref = np.load(D.OUT / f"pred_{target}_s20.npy")  # DFLS20R1 pr columns, as in the parent
    par = np.load(D.OUT / f"pred_{target}_{PARENT}.npy")
    libs, years, tt, base, info = D.plan(target)
    info["stem"] = STEM
    print("PLAN", json.dumps(info), flush=True)
    fq, fs = qd_build(scr, target, years, tt, nwq)
    tasks = [(target, int(years[t]), tt[t], ("q", str(fq), str(fs), t)) for t in range(len(years))]
    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    yi = {int(y): t for t, y in enumerate(years)}
    with mp.get_context("spawn").Pool(min(nw, D.NW_TEMP), initializer=D._init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task, tasks):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    land = S.MASK >= 0
    for k, c in enumerate(INDEX_COLS):
        d = np.abs(pred[:, k] - par[:, k])[:, land]
        print(f"DIFF-vs-DFLS-M {target} {c} land mean|d| {float(d.mean()):.5f} max {float(d.max()):.4f}", flush=True)
        if c in PRI:
            assert float(d.max()) == 0.0, f"{c}: pr column must equal the parent"
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        pi, p0 = S.per_index_scores(gt, pred), S.per_index_scores(gt, par)
        info.update(new=pi, parent=p0, new_mean=float(np.nanmean(list(pi.values()))), parent_mean=float(np.nanmean(list(p0.values()))))
        print("EVAL %s %s parent(DFLS-M) %.5f new %.5f" % (target, STEM, info["parent_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{p0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
    (scr / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1))
    np.save(scr / f".{fp.name}", pred)
    os.replace(scr / f".{fp.name}", fp)
    print("wrote", fp, flush=True)


def check(scr: Path, nw: int, nwq: int) -> None:
    """Quantile delta forced to the parent's monthly delta at every level must reproduce pred_ssp245_<PARENT>."""
    f = scr / "check_pass.txt"
    if f.exists():
        print("skip identity check (PASS on file)", flush=True)
        return
    par = np.load(D.OUT / f"pred_ssp245_{PARENT}.npy")
    libs, years, tt, bm, info = M.plan_m("ssp245")
    yrs = [2050, 2100]
    sel = [int(np.nonzero(years == y)[0][0]) for y in yrs]
    with mp.get_context("spawn").Pool(min(nwq, 2), initializer=D._init, maxtasksperchild=1) as p:
        qs = {ty: q for _, ty, q in p.imap_unordered(qd_task, [("chk", yrs[i], tt[t]) for i, t in enumerate(sel)])}
    for ty, q in qs.items():
        if isinstance(q, str):
            raise RuntimeError(f"check qd {ty} failed:\n{q}")
    tasks = []
    for i, t in enumerate(sel):
        q = qs[yrs[i]]
        d = np.broadcast_to(np.moveaxis(bm[t], 0, 1)[:, :, None], q.shape).astype(np.float32).copy()  # (3,12,L,lat,lon)
        tasks.append(("chk", yrs[i], tt[t], ("arr", q, d)))
    got = {}
    with mp.get_context("spawn").Pool(min(nw, 2), initializer=D._init, maxtasksperchild=1) as p:
        for tag, ty, res in p.imap_unordered(temp_task, tasks):
            if isinstance(res, str):
                raise RuntimeError(f"check temp {ty} failed:\n{res}")
            got[ty] = res
    dm = 0.0
    for y in yrs:
        for n in TEMP + ["GSL"]:
            dm = max(dm, float(np.abs(got[y][n] - par[y - 2015, INDEX_COLS.index(n)]).max()))
    line = f"CHECK {STEM} constant-quantile path ssp245 {yrs} max|d| vs pred_ssp245_{PARENT}.npy {dm:.3e}"
    print(line, flush=True)
    if dm > float(os.environ.get("DFLSQM_CHECK_TOL", 0)):
        raise SystemExit(3)
    f.write_text(line + "\nCHECK PASS\n")
    print("CHECK PASS", flush=True)


def write(scr: Path, out: Path) -> None:
    import pandas as pd
    arr = np.load(scr / f"pred_ssp245_{STEM}.npy")
    assert arr.shape == (86, 15, 192, 288) and np.isfinite(arr).all()
    df = S.to_frame(arr)
    sample = pd.read_parquet(next((ROOT / "data").glob("*/sample_submission.parquet")))
    assert list(df.columns) == list(sample.columns) and len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    b = out.read_bytes()
    print(f"WROTE {out} sha256 {hashlib.sha256(b).hexdigest()[:12]} md5 {hashlib.md5(b).hexdigest()[:8]}", flush=True)


def loso(scr: Path) -> None:
    a = [json.loads((scr / f"info_{t}_{STEM}.json").read_text()) for t in ("ssp126", "ssp370")]
    x, r = np.mean([i["new_mean"] for i in a]), np.mean([i["parent_mean"] for i in a])
    lines = [f"EVAL {STEM} 2-holdout {x:.5f} (DFLS-M {r:.5f}; 126 {a[0]['new_mean']:.5f} vs {a[0]['parent_mean']:.5f}; "
             f"370 {a[1]['new_mean']:.5f} vs {a[1]['parent_mean']:.5f})"]
    for c in INDEX_COLS:
        lines.append(f"EVAL-IDX {c} DFLS-M {np.mean([i['parent'][c] for i in a]):.5f} new {np.mean([i['new'][c] for i in a]):.5f}")
    lines.append(f"FALSIFIER {'FIRED' if x <= r else 'NOT-FIRED'} (read-out, no gate): 2-holdout mean15 {x:.5f} vs DFLS-M {r:.5f} ({x - r:+.5f})")
    txt = "\n".join(lines)
    print(txt, flush=True)
    (scr / f"loso_{STEM}.txt").write_text(txt + "\n")


def job(scr: Path, out: Path, nw: int, nwq: int) -> None:
    scr.mkdir(parents=True, exist_ok=True)
    check(scr, nw, nwq)
    run(scr, "ssp245", nw, nwq)
    write(scr, out)
    rc = subprocess.run([PY, "-I", str(SRC / "validate_sub.py"), str(out)]).returncode
    print(f"VALIDATE rc={rc}", flush=True)
    if rc != 0:
        raise SystemExit(4)
    print(f"TEST-FILE-DONE {out}", flush=True)
    for t in ("ssp370", "ssp126"):  # read-out only: the file above is final whatever these say
        run(scr, t, nw, nwq)
    loso(scr)
    print("BUILD-DONE", flush=True)


def smoke(scr: Path, ty: int, nm: int) -> None:
    """nm members of ssp245 year ty: zero map == unshifted; constant map == monthly additive shift; real map moves TXx."""
    libs, years, tt, bm, info = M.plan_m("ssp245")
    D._init()
    t = int(np.nonzero(years == ty)[0][0])
    rows = tt[t][:nm]
    t0 = time.time()
    _, _, q = qd_task(("smk", ty, rows))
    assert not isinstance(q, str), q
    print(f"SMOKE qd {q.shape} finite {bool(np.isfinite(q).all())} ordered {bool((np.diff(q, axis=2) >= 0).all())} {time.time() - t0:.0f}s", flush=True)
    dmon = np.broadcast_to(np.moveaxis(bm[t], 0, 1)[:, :, None], q.shape).astype(np.float32).copy()
    stretch = ((q - q[:, :, 5:6]) * 0.1).astype(np.float32)
    out = {}
    for name, spec in (("none", None), ("zero", ("arr", q, np.zeros_like(q))), ("mon", ("mon", bm[t])),
                       ("const", ("arr", q, dmon)), ("stretch", ("arr", q, stretch))):
        _, _, r = temp_task(("smk", ty, rows, spec))
        assert not isinstance(r, str), r
        out[name] = r
    keys = TEMP + ["GSL"]
    z = max(float(np.abs(out["zero"][n] - out["none"][n]).max()) for n in keys)
    c = max(float(np.abs(out["const"][n] - out["mon"][n]).max()) for n in keys)
    s = float(np.mean(out["stretch"]["TXx"] - out["none"]["TXx"]))
    lines = [f"SMOKE ssp245 {ty} members {nm}: zero-map max|d| vs unshifted {z:.3e}; constant-map max|d| vs monthly shift {c:.3e}",
             f"SMOKE stretch TXx mean change {s:+.4f}; TNn {float(np.mean(out['stretch']['TNn'] - out['none']['TNn'])):+.4f} {time.time() - t0:.0f}s",
             "SMOKE " + ("PASS" if z == 0.0 and c == 0.0 and s > 0 else "FAIL")]
    print("\n".join(lines), flush=True)
    scr.mkdir(parents=True, exist_ok=True)
    (scr / "smoke.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "job":
        nw = int(sys.argv[4]) if len(sys.argv) > 4 else 8
        job(Path(sys.argv[2]), Path(sys.argv[3]), nw, int(sys.argv[5]) if len(sys.argv) > 5 else 3)
    elif mode == "smoke":
        smoke(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        raise SystemExit(__doc__)
