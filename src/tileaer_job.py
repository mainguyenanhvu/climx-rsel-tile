"""TILE-AER (deep round 20261210.164207, BOLD): RSEL-TILE copy with env RSEL_AER (empty = RSEL-TILE bit for bit).
With RSEL_AER set, each tile ranks pool years by |dL_tile| + |c_tile| |dA_tile| (dflsrsel._aer_sets): c_tile from OLS of
the tile DTR on tile level and sigma-20 log tile SO2 over the training scenarios. Everything else as RSEL-TILE.
After validate, the 6 pr columns are compared with the graded parent file 59626821 (max|d| must be 0, exit 6).

RSEL-TILE (deep round 20261208, BOLD): RSEL-Q12 with regions generalised from lat bands to lat-lon tiles
(r0, r1, c0, c1): RSEL_EDGES lat bands x RSEL_LON_EDGES lon sectors (default 0,72,144,216,288; "0,288" reproduces
RSEL-Q12). Each tile selects its own 45 members by its land level; a tile with no scored land uses its lat band's
land weights. Each cell averages its own tile's 45 members with equal weight (host #3564242).

RSEL-Q (brief climx.20261208 I2, BREAKTHROUGH; bt 20261207 a00261): regional member selection + per-band quantile map.

Two legs, each measured on its own, are combined here for the first time:
- RSEL (dflsrsel.py, bt 20261206 a06131, built as RSEL-FIX): per latitude band (six bands of 32 rows) the 45 pool
  years whose sigma-20 regional land tas level is nearest to the target band level (regressed on the GSPAN span GMT).
  2-holdout 0.09817 against DFLS-M 0.09491; gains on TXx SU TR WSDI.
- Q (dflsqm.py, bt 20261204 a00211, graded 59464075 DFLSQ-M 0.10056): per (target year, variable, calendar month,
  cell) the pooled member-day quantiles q_t at the 11 DFLSQ levels P, smoothed over target years with the sigma-20
  smoother (order restored by a running max), and every member day x mapped x -> x + interp(x; q_t, q~_t - q_t).
  Gains on FD ID CSDI.
RSEL-Q: the quantiles of band b are pooled over the band's own 45-member set, so every cell's map is built from the
members that cell averages. The map replaces RSEL's additive monthly shift (as DFLSQ-M replaced DFLS-M's). The GSL
floor pool, K = 45 members per cell with equal weight (host reply #3564242), the unweighted member mean and the 6 pr
columns (DFLS20R1 pr path, equal to DFLSQ-M's) are unchanged. No operation touches a computed index map except that
mean. qmap is per cell, so mapping a band slice equals mapping the full grid and slicing it.

Identity check (job step 1): with every band given the global GSPAN set, (a) the band-pooled quantiles of 2050 must
equal DFLSQ-M's qd_ssp245 row, and (b) the band-split temp path fed DFLSQ-M's qd/qs must reproduce DFLSQ-M's
pred_ssp245_qm20_pool45_gspan.npy on 2017, 2050, 2100 (exit 3 otherwise).

Usage:
  python rselq.py job <scratch> <out.parquet> <nw> [nwq]   check -> ssp245 -> write -> validate -> holdouts -> loso
  python rselq.py smoke <scratch> <year> <nmembers>        band path == DFLSQ-M full-grid path on shared members
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("TMPDIR", os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/tmp")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))  # dflsqm.py of the graded DFLSQ-M
sys.path.insert(0, str(HERE))  # dflsrsel_aer.py, aer.py
import dflsrsel_aer as R  # noqa: E402  (sets DFLS_* env exactly as dflsqm does; plan_r, BANDS, _runs)
import dflsqm as Q  # noqa: E402  (_apply, qd_task, temp_task of the graded DFLSQ-M)

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from dflsrsel_aer import D, S, INDEX_COLS, PREPEND_DAYS, TEMP, TVARS, PRI, fit_axis, BANDS, NB, NLAT, NLON, TCOLS  # noqa: E402
from dflsq import P  # noqa: E402

PY = sys.executable
ROOT = R.ROOT
SRC = R.SRC
STEM = "rselq20_pool45_gspan" + os.environ.get("RSEL_TAG", "")
PARENT = "qm20_pool45_gspan"  # graded DFLSQ-M 59464075
PARENT_DIR = Path(os.environ.get("CLIMX_PARENT_DIR") or os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dflsqm_a00211")  # its preds and its qd/qs arrays
RSEL_DIR = ROOT / ".cx/bt/20261206/a06131/scratch"  # RSEL-FIX preds (read-out only)
K = 45
TILE_PARENT = Path(os.environ.get("CLIMX_TILE_PARENT") or os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/rseltile/climx_rselq20t12x4_pool45_gspan_r1.parquet")  # RSEL-TILE file of stage 5 (graded 59626821)


def qd_task_band(task):
    """(tag, ty, sets (NB lists of K rows)) -> (tag, ty, q (3,12,L,lat,lon)): band b's rows pooled over band b's set."""
    tag, ty, sets = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        order, where = [], {}
        for b in range(NB):
            for s, y, _ in sets[b]:
                if (s, y) not in where:
                    where[(s, y)] = []
                    order.append((s, y))
                where[(s, y)].append(b)
        kk = len(sets[0])
        assert all(len(sets[b]) == kk for b in range(NB))
        q = np.empty((3, 12, len(P), NLAT, 288), dtype=np.float32)
        mon0 = None
        for k, v in enumerate(TVARS):  # one variable at a time, as in DFLSQ-M (same memory per worker)
            buf = [None] * NB
            fill = [0] * NB
            for s, y in order:
                ds = fit_axis(D._src(s, "t").year(y, PREPEND_DAYS), y, nd)
                ys = np.nonzero(ds["time"].dt.year.values == y)[0]
                assert len(ys) == nd
                mon = ds["time"].dt.month.values[ys]
                if mon0 is None:
                    mon0 = mon
                assert np.array_equal(mon, mon0), "month layout differs across templates"
                a = ds[v].values[ys]
                for b in where[(s, y)]:
                    r0, r1, c0, c1 = BANDS[b]
                    if buf[b] is None:
                        buf[b] = np.empty((nd, kk, r1 - r0, c1 - c0), dtype=np.float32)
                    buf[b][:, fill[b]] = a[:, r0:r1, c0:c1]
                    fill[b] += 1
                del ds, a
            assert fill == [kk] * NB, fill
            for b, (r0, r1, c0, c1) in enumerate(BANDS):
                for m in range(1, 13):
                    pool = buf[b][mon0 == m].reshape(-1, r1 - r0, c1 - c0)
                    q[k, m - 1, :, r0:r1, c0:c1] = np.quantile(pool, P, axis=0).astype(np.float32)
                    del pool
                buf[b] = None
        assert np.isfinite(q).all()
        print(f"ok Q {tag} {ty} union={len(order)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, q
    except Exception:
        return tag, ty, traceback.format_exc()


def temp_task(task):
    """(tag, ty, sets, spec, split) -> (tag, ty, {name: per-cell member mean}); spec ("q", fq, fs, t) | ("arr", q, d)."""
    tag, ty, sets, spec, split = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        if spec[0] == "q":
            q = np.load(spec[1], mmap_mode="r")[spec[3]].astype(np.float32)
            d = np.load(spec[2], mmap_mode="r")[spec[3]].astype(np.float32) - q
        else:
            q, d = spec[1], spec[2]
        kk = len(sets[0])
        order, where = [], {}
        for b in range(NB):
            for s, y, _ in sets[b]:
                if (s, y) not in where:
                    where[(s, y)] = []
                    order.append((s, y))
                where[(s, y)].append(b)
        acc = {n: np.zeros((NLAT, 288)) for n in TEMP}
        cnt = np.zeros((NLAT, NLON), dtype=np.int64)
        keep, mon0 = {}, None
        for s, y in order:
            ds = fit_axis(D._src(s, "t").year(y, PREPEND_DAYS), y, nd)
            ys = np.nonzero(ds["time"].dt.year.values == y)[0]
            assert len(ys) == nd
            mon = ds["time"].dt.month.values[ys]
            if mon0 is None:
                mon0 = mon
            assert np.array_equal(mon, mon0), "month layout differs across templates"
            keep[(s, y)] = []
            for r0, r1, c0, c1, bl in R._runs(where[(s, y)], split):
                for v in TVARS:
                    assert ds[v].dims[0] == "time" and ds[v].dims[1] == "lat" and ds[v].dims[2] == "lon"
                sub = Q._apply(ds.isel(lat=slice(r0, r1), lon=slice(c0, c1)), q[:, :, :, r0:r1, c0:c1], d[:, :, :, r0:r1, c0:c1])
                r = D._official(sub, TEMP, y)
                for n in TEMP:
                    acc[n][r0:r1, c0:c1] += r[n]
                cnt[r0:r1, c0:c1] += 1
                keep[(s, y)].append((r0, r1, c0, c1, sub["tas"].copy(deep=True), ys))
                del sub
            del ds
        assert (cnt == kk).all(), f"every cell must take exactly {kk} members: {np.unique(cnt)}"

        def tas_rows(s, y, a0, a1, b0, b1):
            for r0, r1, c0, c1, da, yk in keep[(s, y)]:
                if r0 <= a0 and a1 <= r1 and c0 <= b0 and b1 <= c1:
                    return da.values[yk, a0 - r0:a1 - r0, b0 - c0:b1 - c0]
            raise RuntimeError(f"tile {a0}:{a1},{b0}:{b1} not kept for {s} {y}")

        floor = np.empty((12, NLAT, 288), dtype=np.float32)
        for b, (a0, a1, b0, b1) in enumerate(BANDS):
            for m in range(1, 13):
                dm = np.nonzero(mon0 == m)[0]
                pool = np.concatenate([tas_rows(s, y, a0, a1, b0, b1)[dm] for s, y, _ in sets[b]], axis=0)
                floor[m - 1, a0:a1, b0:b1] = np.quantile(pool, D.QFLOOR, axis=0).astype(np.float32)
                del pool
        gsl = np.zeros((NLAT, 288))
        for s, y in order:
            for r0, r1, c0, c1, da, yk in keep[(s, y)]:
                v = da.values.copy()
                v[yk] = np.maximum(v[yk], floor[mon0 - 1][:, r0:r1, c0:c1])
                gsl[r0:r1, c0:c1] += D._official(xr.Dataset({"tas": da.copy(data=v)}), ["GSL"], y)["GSL"]
        res = {n: (a / kk).astype(np.float32) for n, a in acc.items()}
        res["GSL"] = (gsl / kk).astype(np.float32)
        print(f"ok T {tag} {ty} union={len(order)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def qd_build(scr: Path, target: str, years, sets, nwq: int):
    """Pass 1 (resumable per year) -> scr/qd_<target>.npy and the year-smoothed scr/qs_<target>.npy (DFLSQ-M rule)."""
    fq, fs = scr / f"qd_{target}.npy", scr / f"qs_{target}.npy"
    if fq.exists() and fs.exists():
        return fq, fs
    tmp = scr / f"qd_{target}"
    tmp.mkdir(parents=True, exist_ok=True)
    todo = [(target, int(years[t]), sets[t]) for t in range(len(years)) if not (tmp / f"y{int(years[t])}.npy").exists()]
    if todo:
        with mp.get_context("spawn").Pool(nwq, initializer=D._init, maxtasksperchild=1) as p:
            for tag, ty, q in p.imap_unordered(qd_task_band, todo):
                if isinstance(q, str):
                    raise RuntimeError(f"qd task {tag} {ty} failed:\n{q}")
                np.save(tmp / f"y{ty}.npy", q)
    T = len(years)
    qd = np.lib.format.open_memmap(fq.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32, shape=(T, 3, 12, len(P), NLAT, 288))
    for t in range(T):
        qd[t] = np.load(tmp / f"y{int(years[t])}.npy")
    qd.flush()
    Sm = D.smoother(T, D.SIG).astype(np.float32)
    qs = np.lib.format.open_memmap(fs.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32, shape=qd.shape)
    for k in range(3):
        for m in range(12):
            blk = np.asarray(qd[:, k, m], dtype=np.float32)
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


def _score(target, libs, pred, ref_files):
    gt = libs[target]["idx"]
    out = {"new": S.per_index_scores(gt, pred)}
    for name, f in ref_files.items():
        if f.exists():
            out[name] = S.per_index_scores(gt, np.load(f))
    return out


def run(scr: Path, target: str, nw: int, nwq: int) -> None:
    fp = scr / f"pred_{target}_{STEM}.npy"
    if fp.exists():
        print(f"skip {target} (pred exists)", flush=True)
        return
    ref = np.load(D.OUT / f"pred_{target}_s20.npy")  # DFLS20R1 pr columns, as in the parent
    libs, years, sets, bm, info = R.plan_r(target, "regional")
    del bm
    info["stem"] = STEM
    print("PLAN", json.dumps({k: v for k, v in info.items() if k != "premise"}), flush=True)
    fq, fs = qd_build(scr, target, years, sets, nwq)
    tasks = [(target, int(years[t]), sets[t], ("q", str(fq), str(fs), t), False) for t in range(len(years))]
    pred = np.full((len(years), 15, NLAT, 288), np.nan, dtype=np.float32)
    yi = {int(y): t for t, y in enumerate(years)}
    with mp.get_context("spawn").Pool(min(nw, D.NW_TEMP), initializer=D._init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task, tasks):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, NLAT, 288)
    land = S.MASK >= 0
    pf = PARENT_DIR / f"pred_{target}_{PARENT}.npy"
    if pf.exists():
        par = np.load(pf)
        for k, c in enumerate(INDEX_COLS):
            dd = np.abs(pred[:, k] - par[:, k])[:, land]
            print(f"DIFF-vs-DFLSQ-M {target} {c} land mean|d| {float(dd.mean()):.5f} max {float(dd.max()):.4f}", flush=True)
            if c in PRI:
                assert float(dd.max()) == 0.0, f"{c}: pr column must equal the parent"
    if target in R.TRAIN_SSPS:
        sc = _score(target, libs, pred, {"parent": pf, "rsel": RSEL_DIR / f"pred_{target}_rsel20_pool45_gspan.npy",
                                         "dflsm": D.OUT / f"pred_{target}_m20_pool45_gspan.npy"})
        for k2, v2 in sc.items():
            info[k2] = v2
            info[f"{k2}_mean"] = float(np.nanmean(list(v2.values())))
        print("EVAL %s %s new %.5f | " % (target, STEM, info["new_mean"])
              + " ".join(f"{k2} {info[k2 + '_mean']:.5f}" for k2 in sc if k2 != "new"), flush=True)
    (scr / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1, default=str))
    np.save(scr / f".{fp.name}", pred)
    os.replace(scr / f".{fp.name}", fp)
    print("wrote", fp, flush=True)


def check(scr: Path, nw: int, nwq: int) -> None:
    """Global set in every band: band quantiles == DFLSQ-M qd row; band-split temp path == DFLSQ-M prediction."""
    ok = scr / "check_pass.txt"
    if ok.exists():
        print("skip CHECK (PASS on file)", flush=True)
        return
    libs, years, sets, bm, info = R.plan_r("ssp245", "global")
    del bm
    fq, fs = PARENT_DIR / "qd_ssp245.npy", PARENT_DIR / "qs_ssp245.npy"
    par = np.load(PARENT_DIR / f"pred_ssp245_{PARENT}.npy")
    t50 = int(np.nonzero(years == 2050)[0][0])
    with mp.get_context("spawn").Pool(1, initializer=D._init, maxtasksperchild=1) as p:
        (_, _, q50), = list(p.imap_unordered(qd_task_band, [("chkq", 2050, sets[t50])]))
    if isinstance(q50, str):
        raise RuntimeError(f"check qd failed:\n{q50}")
    dq = float(np.abs(q50 - np.load(fq, mmap_mode="r")[t50]).max())
    yrs = [2017, 2050, 2100]
    tasks = [("chk", y, sets[int(np.nonzero(years == y)[0][0])], ("q", str(fq), str(fs), int(np.nonzero(years == y)[0][0])), True)
             for y in yrs]
    got = {}
    with mp.get_context("spawn").Pool(min(nw, 3), initializer=D._init, maxtasksperchild=1) as p:
        for tag, ty, res in p.imap_unordered(temp_task, tasks):
            if isinstance(res, str):
                raise RuntimeError(f"check temp {ty} failed:\n{res}")
            got[ty] = res
    ad = np.stack([np.stack([np.abs(got[y][n] - par[y - 2015, INDEX_COLS.index(n)]) for n in TEMP + ["GSL"]]) for y in yrs])
    frac = float((ad > 0).mean())
    line = (f"CHECK {STEM} global-set band path: qd 2050 max|d| vs DFLSQ-M qd {dq:.3e}; temp {yrs} max|d| vs "
            f"pred_ssp245_{PARENT}.npy {float(ad.max()):.3e} mean|d| {float(ad.mean()):.3e} differing-cell fraction {frac:.2e}")
    print(line, flush=True)
    # bit-exact expected; a last-bit BLAS difference across hosts may flip a day count in isolated cells (RSEL-FIX rule)
    if dq != 0.0 or (float(ad.max()) != 0.0 and not (frac < 1e-4 and float(ad.mean()) < 1e-5)):
        raise SystemExit(3)
    ok.write_text(line + "\nCHECK PASS\n")
    print("CHECK PASS", flush=True)


def write(scr: Path, out: Path) -> None:
    import pandas as pd
    arr = np.load(scr / f"pred_ssp245_{STEM}.npy")
    assert arr.shape == (86, 15, NLAT, 288) and np.isfinite(arr).all()
    par = np.load(PARENT_DIR / f"pred_ssp245_{PARENT}.npy")
    for k, c in enumerate(INDEX_COLS):
        same = bool(np.array_equal(arr[:, k], par[:, k]))
        assert (c in PRI) == same, f"{c}: pr columns must equal the parent, temperature columns must differ"
    df = S.to_frame(arr)
    sample = pd.read_parquet(R.SAMPLE)
    assert list(df.columns) == list(sample.columns) and len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    b = out.read_bytes()
    print(f"WROTE {out} sha256 {hashlib.sha256(b).hexdigest()[:12]} md5 {hashlib.md5(b).hexdigest()[:8]}", flush=True)


def loso(scr: Path) -> None:
    a = [json.loads((scr / f"info_{t}_{STEM}.json").read_text()) for t in ("ssp126", "ssp370")]
    refs = [k for k in ("parent", "rsel", "dflsm") if all(f"{k}_mean" in i for i in a)]
    x = float(np.mean([i["new_mean"] for i in a]))
    m = {k: float(np.mean([i[f"{k}_mean"] for i in a])) for k in refs}
    lines = [f"EVAL {STEM} 2-holdout {x:.5f} (" + "; ".join(f"{k} {v:.5f}" for k, v in m.items()) + ")"]
    for c in INDEX_COLS:
        lines.append(f"EVAL-IDX {c} new {np.mean([i['new'][c] for i in a]):.5f} "
                     + " ".join(f"{k} {np.mean([i[k][c] for i in a]):.5f}" for k in refs))
    bar = max(m.get("parent", -1e9), m.get("rsel", -1e9))
    lines.append(f"FALSIFIER {'FIRED' if x <= bar else 'not fired'} (read-out, no gate): 2-holdout mean15 {x:.5f} vs "
                 f"max(DFLSQ-M, RSEL-FIX) {bar:.5f} ({x - bar:+.5f})")
    txt = "\n".join(lines)
    print(txt, flush=True)
    (scr / f"loso_{STEM}.txt").write_text(txt + "\n")


def job(scr: Path, out: Path, nw: int, nwq: int) -> None:
    scr.mkdir(parents=True, exist_ok=True)
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    check(scr, nw, nwq)
    run(scr, "ssp245", nw, nwq)
    write(scr, out)
    rc = subprocess.run([PY, "-I", str(SRC / "validate_sub.py"), str(out)]).returncode
    print(f"VALIDATE rc={rc}", flush=True)
    if rc != 0:
        raise SystemExit(4)
    import pandas as pd
    pcols = [c for c in pd.read_parquet(R.SAMPLE).columns if c in PRI]
    a = pd.read_parquet(out, columns=["row_id"] + pcols)
    b = pd.read_parquet(TILE_PARENT, columns=["row_id"] + pcols)
    assert np.array_equal(a["row_id"].to_numpy(), b["row_id"].to_numpy())
    dpr = max(float(np.abs(a[c].to_numpy(np.float64) - b[c].to_numpy(np.float64)).max()) for c in pcols)
    print(f"PR-CHECK {len(pcols)} pr columns max|d| vs RSEL-TILE 59626821 file {dpr:.3e}", flush=True)
    if dpr != 0.0:
        raise SystemExit(6)
    print(f"TEST-FILE-DONE {out}", flush=True)
    for t in ("ssp370", "ssp126"):  # read-out only: the file above is final whatever these say
        run(scr, t, nw, nwq)
    loso(scr)
    print("BUILD-DONE", flush=True)


def smoke(scr: Path, ty: int, nm: int) -> None:
    """nm members, ssp245 year ty.
    1. same members in every band: band quantiles == DFLSQ-M full-grid qd_task (bit for bit);
    2. same members, band-split temp path with a real quantile map == DFLSQ-M temp_task ("arr") (bit for bit);
    3. regional sets truncated to nm: per-band quantiles and temp path run, finite, differ from the shared-member run."""
    libs, years, sets, bm, info = R.plan_r("ssp245", "regional")
    del bm
    D._init()
    t = int(np.nonzero(years == ty)[0][0])
    t0 = time.time()
    shared = [sets[t][0][i] for i in range(nm)]
    sm = [list(shared) for _ in range(NB)]
    _, _, qb = qd_task_band(("smk-band", ty, sm))
    assert not isinstance(qb, str), qb
    _, _, qf = Q.qd_task(("smk-full", ty, shared))
    assert not isinstance(qf, str), qf
    dq = float(np.abs(qb - qf).max())
    dmap = ((qf - qf[:, :, 5:6]) * 0.1 + 0.3).astype(np.float32)  # spread stretch plus a warm offset
    _, _, rb = temp_task(("smk-band", ty, sm, ("arr", qf, dmap), True))
    assert not isinstance(rb, str), rb
    _, _, rf = Q.temp_task(("smk-full", ty, shared, ("arr", qf, dmap)))
    assert not isinstance(rf, str), rf
    keys = TEMP + ["GSL"]
    dt = max(float(np.abs(rb[n] - rf[n]).max()) for n in keys)
    reg = [sets[t][b][:nm] for b in range(NB)]
    _, _, qr = qd_task_band(("smk-reg", ty, reg))
    assert not isinstance(qr, str), qr
    _, _, rr = temp_task(("smk-reg", ty, reg, ("arr", qr, dmap), False))
    assert not isinstance(rr, str), rr
    fin = bool(np.isfinite(qr).all()) and all(bool(np.isfinite(rr[n]).all()) for n in keys)
    ordered = bool((np.diff(qr, axis=2) >= 0).all())
    dreg = float(np.mean(np.abs(qr - qf)))
    lines = [f"SMOKE ssp245 {ty} members {nm}: band-vs-full quantiles max|d| {dq:.3e}; band-split temp vs DFLSQ-M temp max|d| {dt:.3e}",
             f"SMOKE regional sets: finite {fin} ordered {ordered} mean|q_reg - q_shared| {dreg:.4f} K; union "
             f"{len({(s, y) for b in reg for s, y, _ in b})}; TXx mean reg-shared {float(np.mean(rr['TXx'] - rb['TXx'])):+.4f} "
             f"({time.time() - t0:.0f}s)",
             "SMOKE " + ("PASS" if dq == 0.0 and dt == 0.0 and fin and ordered else "FAIL")]
    print("\n".join(lines), flush=True)
    scr.mkdir(parents=True, exist_ok=True)
    (scr / "smoke.txt").write_text("\n".join(lines) + "\n")
    if not (dq == 0.0 and dt == 0.0 and fin and ordered):
        raise SystemExit(5)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "job":
        nw = int(sys.argv[4]) if len(sys.argv) > 4 else 8
        job(Path(sys.argv[2]), Path(sys.argv[3]), nw, int(sys.argv[5]) if len(sys.argv) > 5 else 6)
    elif mode == "smoke":
        smoke(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        raise SystemExit(__doc__)
