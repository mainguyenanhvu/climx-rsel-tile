"""DFLSQ-PR (BT-DFLSQ-PR, deep round 20261206 bold): year-smoothed per-quantile multiplicative mapping of pr wet-day
amounts on the graded DFLSQ-T245 file (59426946, 0.09988). Built on src/dflsq.py (functions imported, its OUT
redirected here); basis name q20pr. The temperature path is not run: the 9 temperature columns of the output are
copied byte for byte from the parent parquet, with an assert.

Pass 1 (pqd): per target year t, pool the wet days (pr > THR = 1 mm/day) of the 135 R1 pr members per calendar
month and cell; quantiles q_t at the 11 dflsq.P levels; NaN where the pool has < 30 wet days. Resumable per year.
Pass 1b: q~ = smoother(86, 20) over years per (month, level) on cells finite in all years (else NaN); level order
restored by np.maximum.accumulate. R = clip(q~/q, 0.5, 2.0).
Pass 2: every member day of month m: wet x -> max(x * interp(x; q_t[m], R_t[m]), floor just above THR) (flat outside
the end levels; wet-day counts unchanged), dry days unchanged; a cell with NaN ratio for month m uses the DFLS annual
fac (pr * fac) for every day of that month. Official indices per member, unweighted mean over the 135 members.

Usage:
  python dflsq_pr.py smoke                 ssp126 2050, 2 members: ratio 1 == unmapped (max|d| 0); real-ish ratio finite,
                                           wet-day count unchanged
  python dflsq_pr.py run <target> <nw>     -> OUT/pred_<target>_q20pr.npy (+ info json for training SSPs)
  python dflsq_pr.py write                 parent parquet with the 6 pr columns replaced -> OUT/climx_dflsqpr20_r1.parquet
  python dflsq_pr.py loso                  pr6 2-holdout vs the q20 parent -> OUT/loso_q20pr.txt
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dflsq as D  # noqa: E402
from dflsq import P, PRI, KP, SIG, CLIP, _src, _official, _nd, _init, fit_axis, PREPEND_DAYS, smoother, INDEX_COLS, S  # noqa: E402

OUT = Path(os.environ.get("DFLSQPR_OUT", os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dflsq_pr"))
D.OUT = OUT  # dflsq.plan() writes m_<target>.npy into OUT: keep the parent folder untouched
PARENT_DIR = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dflsq")
PARENT = PARENT_DIR / "climx_dflsq20_r1.parquet"
BASIS = "q20pr"
NAME = "climx_dflsqpr20_r1.parquet"
THR = np.float32(1.0 / 86400.0)
FLOOR = np.float32(1.0001 / 86400.0)
MINWET = 30
NW_PQ = int(os.environ.get("DFLSQPR_NWQ", "3"))  # ~11 GB per worker (135 members x 365 d float32 buffer)
L = len(P)


def wet_quantiles(pool: np.ndarray) -> np.ndarray:
    """pool (n, lat, lon) float32 -> (L, lat, lon) quantiles (numpy 'linear') of values > THR; NaN if < MINWET wet."""
    a = np.where(pool > THR, pool, np.nan).astype(np.float32)
    n = np.isfinite(a).sum(0)
    a.sort(axis=0)  # NaN last
    out = np.full((L,) + a.shape[1:], np.nan, dtype=np.float32)
    ok = n >= MINWET
    nn = np.maximum(n, 1).astype(np.float64)
    for k, p in enumerate(P):
        pos = p * (nn - 1)
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, nn.astype(np.int64) - 1)
        w = (pos - i0).astype(np.float32)
        lo = np.take_along_axis(a, i0[None], 0)[0]
        hi = np.take_along_axis(a, i1[None], 0)[0]
        out[k] = np.where(ok, lo + w * (hi - lo), np.nan)
    return out


def ratio_interp(x: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """x (n,lat,lon); q, r (L,lat,lon), q ascending -> piecewise-linear r(x), flat outside q[0], q[-1]."""
    idx = (x[:, None] >= q[None]).sum(1)
    i0 = np.clip(idx - 1, 0, L - 2)
    lo = np.take_along_axis(q, i0, 0)
    hi = np.take_along_axis(q, i0 + 1, 0)
    rlo = np.take_along_axis(r, i0, 0)
    rhi = np.take_along_axis(r, i0 + 1, 0)
    den = hi - lo
    w = np.clip(np.where(den > 0, (x - lo) / np.where(den > 0, den, 1), 0.0), 0.0, 1.0)
    return (rlo + w * (rhi - rlo)).astype(np.float32)


def map_pr(a: np.ndarray, mon: np.ndarray, q: np.ndarray, R: np.ndarray, fac) -> tuple[np.ndarray, int]:
    """a (days,lat,lon) pr; q, R (12,L,lat,lon) (NaN = fallback); fac (lat,lon) or None -> (mapped copy,
    |wet-day count change| over the quantile-mapped cells; the annual-fac fallback cells may change it)."""
    out = a.copy()
    wd = 0
    for m in np.unique(mon):
        s = mon == m
        x = a[s]
        qm, rm = q[m - 1], R[m - 1]
        bad = ~np.isfinite(rm).all(0) | ~np.isfinite(qm).all(0)  # (lat,lon)
        qv = np.where(bad[None], np.arange(L, dtype=np.float32)[:, None, None], qm).astype(np.float32)
        rv = np.where(bad[None], np.float32(1.0), rm).astype(np.float32)
        y = x * ratio_interp(x, qv, rv)
        y = np.where(y > THR, y, FLOOR)
        y = np.where(x > THR, y, x)
        fb = x * fac[None] if fac is not None else x
        out[s] = np.where(bad[None], fb, y).astype(a.dtype)
        wd += abs(int(((x > THR) & ~bad[None]).sum()) - int(((out[s] > THR) & ~bad[None]).sum()))
    return out, wd


def pqd_task(task):
    """(tag, ty, rows135) -> (tag, ty, q (12, L, lat, lon)) wet-day pooled quantiles per month of the target year."""
    tag, ty, rows = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        buf, mon0 = None, None
        for i, (scen, y, _) in enumerate(rows):
            ds = fit_axis(_src(scen, "p").year(y, PREPEND_DAYS), y, nd)
            ys = np.nonzero(ds["time"].dt.year.values == y)[0]
            assert len(ys) == nd
            mon = ds["time"].dt.month.values[ys]
            if buf is None:
                buf = np.empty((nd, len(rows), 192, 288), dtype=np.float32)
                mon0 = mon
            assert np.array_equal(mon, mon0), "month layout differs across templates"
            buf[:, i] = ds["pr"].values[ys]
        q = np.empty((12, L, 192, 288), dtype=np.float32)
        for m in range(1, 13):
            q[m - 1] = wet_quantiles(buf[mon0 == m].reshape(-1, 192, 288))
        print(f"ok PQ {tag} {ty} n={len(rows)} nanfrac {float(np.isnan(q[:, 0]).mean()):.4f} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, q
    except Exception:
        return tag, ty, traceback.format_exc()


def pqd_build(target: str, years, tp, nw: int):
    fq, fs = OUT / f"pqd_{target}.npy", OUT / f"pqs_{target}.npy"
    if fq.exists() and fs.exists():
        return fq, fs
    tmp = OUT / f"pqd_{target}"
    tmp.mkdir(parents=True, exist_ok=True)
    todo = [(target, int(years[t]), tp[t]) for t in range(len(years)) if not (tmp / f"y{int(years[t])}.npy").exists()]
    if todo:
        with mp.get_context("spawn").Pool(min(nw, NW_PQ), initializer=_init, maxtasksperchild=1) as p:
            for tag, ty, q in p.imap_unordered(pqd_task, todo):
                if isinstance(q, str):
                    raise RuntimeError(f"pqd task {tag} {ty} failed:\n{q}")
                np.save(tmp / f"y{ty}.npy", q)
    T = len(years)
    qd = np.stack([np.load(tmp / f"y{int(years[t])}.npy") for t in range(T)])  # (T,12,L,lat,lon) ~2.5 GB
    Sm = smoother(T, SIG).astype(np.float32)
    qs = np.full_like(qd, np.nan)
    for m in range(12):
        blk = qd[:, m]  # (T,L,lat,lon)
        ok = np.isfinite(blk).all(axis=(0, 1))  # cells finite in every year and level
        sm = (Sm @ np.where(ok[None, None], blk, 0.0).reshape(T, -1)).reshape(blk.shape)
        sm = np.maximum.accumulate(sm, axis=1)
        qs[:, m] = np.where(ok[None, None], sm, np.nan)
    fin = np.isfinite(qs)
    print(f"PQD {target} finite cell-months {float(fin[:, :, 0].mean()):.4f} mean|q~/q-1| "
          f"{float(np.nanmean(np.abs(qs[fin] / qd[fin] - 1))):.4f}", flush=True)
    np.save(fq.with_suffix(".tmp.npy"), qd)
    np.save(fs.with_suffix(".tmp.npy"), qs)
    os.replace(fq.with_suffix(".tmp.npy"), fq)
    os.replace(fs.with_suffix(".tmp.npy"), fs)
    for f in tmp.glob("y*.npy"):
        f.unlink()
    tmp.rmdir()
    return fq, fs


def ratio(q: np.ndarray, qs: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.isfinite(q) & np.isfinite(qs) & (q > 0), np.clip(qs / np.where(q > 0, q, 1), *CLIP), np.nan)
    return r.astype(np.float32)


def prq_task(task):
    """(tag, ty, chunk, rows, fac, (fq, fs, t) or ("const", q, R)) -> (tag, ty, chunk, {name: member sum}, n, wetdiff)."""
    tag, ty, ch, rows, fac, qr = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        if qr[0] == "const":
            q, R = qr[1], qr[2]
        else:
            q = np.load(qr[0], mmap_mode="r")[qr[2]].astype(np.float32)
            R = ratio(q, np.load(qr[1], mmap_mode="r")[qr[2]].astype(np.float32))
        acc = {n: np.zeros((192, 288)) for n in PRI}
        wd = 0
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "p").year(y, PREPEND_DAYS), y, nd).copy(deep=True)
            a = ds["pr"].values
            b, w = map_pr(a, ds["time"].dt.month.values, q, R, fac)
            wd += w
            assert np.isfinite(b).all()
            ds["pr"].values = b
            r = _official(ds, PRI, y)
            for n in PRI:
                acc[n] += r[n]
        print(f"ok PR {tag} {ty} c{ch} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, ch, acc, len(rows), wd
    except Exception:
        return tag, ty, ch, traceback.format_exc(), 0, 0


def run(target: str, nw: int) -> np.ndarray:
    OUT.mkdir(parents=True, exist_ok=True)
    libs, years, tt, tp, delta, fac, info = D.plan(target, "q20")
    info["basis"] = BASIS
    print("PLAN", json.dumps(info), flush=True)
    fq, fs = pqd_build(target, years, tp, nw)
    nch = 5
    tasks = [(target, int(years[t]), c, tp[t][c::nch], fac[t], (str(fq), str(fs), t)) for t in range(len(years)) for c in range(nch)]
    psum = {int(y): {n: np.zeros((192, 288)) for n in PRI} for y in years}
    pcnt = {int(y): 0 for y in years}
    wdt = 0
    with mp.get_context("spawn").Pool(nw, initializer=_init, maxtasksperchild=40) as p:
        for tag, ty, ch, acc, n, wd in p.imap_unordered(prq_task, tasks):
            if isinstance(acc, str):
                raise RuntimeError(f"pr task {tag} {ty} c{ch} failed:\n{acc}")
            for k in PRI:
                psum[ty][k] += acc[k]
            pcnt[ty] += n
            wdt += wd
    assert wdt == 0, f"wet-day count changed by {wdt}"
    pred = np.load(PARENT_DIR / f"pred_{target}_q20.npy").astype(np.float32)  # parent: temperature columns kept
    assert pred.shape == (86, 15, 192, 288)
    for t, y in enumerate(years):
        assert pcnt[int(y)] == KP, (y, pcnt[int(y)])
        for k in PRI:
            pred[t, INDEX_COLS.index(k)] = (psum[int(y)][k] / KP).astype(np.float32)
    assert np.isfinite(pred).all()
    np.save(OUT / f"pred_{target}_{BASIS}.npy", pred)
    if target in D.TRAIN_SSPS:
        pi = S.per_index_scores(libs[target]["idx"], pred)
        par = json.loads((PARENT_DIR / f"info_{target}_q20.json").read_text())["dfls"]
        info.update(dfls=pi, parent=par, pr6=float(np.mean([pi[c] for c in PRI])), parent_pr6=float(np.mean([par[c] for c in PRI])))
        print("EVAL %s pr6 parent %.5f new %.5f" % (target, info["parent_pr6"], info["pr6"]), flush=True)
        print(" ".join(f"{c}:{par[c]:.4f}>{pi[c]:.4f}" for c in PRI), flush=True)
    (OUT / f"info_{target}_{BASIS}.json").write_text(json.dumps(info, indent=1))
    print("wrote", OUT / f"pred_{target}_{BASIS}.npy", flush=True)
    return pred


def loso() -> None:
    a = [json.loads((OUT / f"info_{t}_{BASIS}.json").read_text()) for t in ("ssp126", "ssp370")]
    lines = []
    for c in PRI:
        lines.append(f"EVAL-IDX {c} parent {np.mean([i['parent'][c] for i in a]):.5f} new {np.mean([i['dfls'][c] for i in a]):.5f}")
    pa = float(np.mean([i["parent_pr6"] for i in a]))
    pb = float(np.mean([i["pr6"] for i in a]))
    lines.append(f"PR6 2-holdout parent {pa:.5f} new {pb:.5f} (126 {a[0]['parent_pr6']:.5f}>{a[0]['pr6']:.5f} 370 {a[1]['parent_pr6']:.5f}>{a[1]['pr6']:.5f})")
    lines.append(f"FALSIFIER {'FIRED' if pb <= pa else 'not fired'}: pr6 2-holdout new {pb:.5f} vs parent {pa:.5f}")
    txt = "\n".join(lines)
    print(txt, flush=True)
    (OUT / f"loso_{BASIS}.txt").write_text(txt + "\n")


def write() -> None:
    import hashlib
    import pandas as pd
    arr = np.load(OUT / f"pred_ssp245_{BASIS}.npy")
    assert arr.shape == (86, 15, 192, 288) and np.isfinite(arr).all()
    new = S.to_frame(arr)
    df = pd.read_parquet(PARENT)
    ref = pd.read_parquet(PARENT)
    for c in PRI:
        df[c] = new[c].to_numpy().astype(df[c].dtype)
    assert np.array_equal(df["row_id"].to_numpy(), ref["row_id"].to_numpy())
    for c in [c for c in INDEX_COLS if c not in PRI]:
        assert np.array_equal(df[c].to_numpy(), ref[c].to_numpy()), c
    assert all(np.isfinite(df[c].to_numpy()).all() for c in INDEX_COLS)
    d = {c: float(np.abs(df[c].to_numpy() - ref[c].to_numpy()).mean()) for c in PRI}
    print("PR mean|new-parent|", " ".join(f"{c}:{v:.4g}" for c, v in d.items()), flush=True)
    out = OUT / NAME
    df.to_parquet(out.with_suffix(".tmp.parquet"), index=False)
    os.replace(out.with_suffix(".tmp.parquet"), out)
    b = out.read_bytes()
    print(f"WROTE {out} sha256 {hashlib.sha256(b).hexdigest()[:12]} md5 {hashlib.md5(b).hexdigest()[:8]}", flush=True)


def smoke(ty: int = 2050, nm: int = 2) -> None:
    libs, years, tt, tp, delta, fac, info = D.plan("ssp126", "q20")
    _init()
    t = int(np.nonzero(years == ty)[0][0])
    rows = tp[t][:nm]
    t0 = time.time()
    _, _, q = pqd_task(("smk", ty, rows))
    assert not isinstance(q, str), q
    fin = np.isfinite(q[:, 0])
    print(f"SMOKE pqd {q.shape} finite cell-months {float(fin.mean()):.4f} ordered "
          f"{bool((np.diff(q, axis=1)[np.isfinite(np.diff(q, axis=1))] >= 0).all())} q50 median mm/d "
          f"{float(np.nanmedian(q[:, 5]) * 86400):.2f} {time.time() - t0:.0f}s", flush=True)
    # (i) ratio 1 everywhere finite, fac None -> must equal the unmapped member exactly
    r1 = np.where(np.isfinite(q), np.float32(1.0), np.nan).astype(np.float32)
    _, _, _, a0, n0 = D.pr_task(("smk", ty, 0, rows, None))
    _, _, _, a1, n1, w1 = prq_task(("smk", ty, 0, rows, None, ("const", q, r1)))
    assert not isinstance(a0, str) and not isinstance(a1, str), (a0, a1)
    d1 = max(float(np.abs(a1[n] - a0[n]).max()) for n in PRI)
    print(f"SMOKE ratio1 max|d| vs unmapped {d1:.3e} wetdiff {w1}", flush=True)
    assert d1 == 0.0 and w1 == 0
    # (ii) non-trivial ratio (0.8 at the low end -> 1.25 at the top), fallback cells on the annual fac
    rr = np.where(np.isfinite(q), np.geomspace(0.8, 1.25, L, dtype=np.float32)[None, :, None, None], np.nan).astype(np.float32)
    t0 = time.time()
    _, _, _, a2, n2, w2 = prq_task(("smk", ty, 0, rows, fac[t], ("const", q, rr)))
    assert not isinstance(a2, str), a2
    finite = all(np.isfinite(a2[n]).all() for n in PRI)
    print(f"SMOKE ratio-ramp finite {finite} wetdiff {w2} mean|Rx5day change| {float(np.abs(a2['Rx5day'] - a0['Rx5day']).mean() / n0):.4g} "
          f"R95p mean change {float((a2['R95p'] - a0['R95p']).mean() / n0):+.4g} SDII {float((a2['SDII'] - a0['SDII']).mean() / n0):+.4g} "
          f"CDD {float((a2['CDD'] - a0['CDD']).mean() / n0):+.4g} {time.time() - t0:.0f}s", flush=True)
    assert finite and w2 == 0
    print("SMOKE PASS", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smoke":
        smoke()
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]))
    elif mode == "write":
        write()
    elif mode == "loso":
        loso()
    else:
        raise SystemExit(__doc__)
