"""DFLSQ-PRLHS (BT-PRLHS, deep round 20261206 bold): Latin-hypercube stratified per-member wet-day intensity on the
135 pr templates of the graded DFLSQ-T245 file (59426946, 0.09988). Built on src/dflsq.py (functions imported, its OUT
redirected here); basis name q20prlhs. The temperature path is not run: the 9 temperature columns of the output are
copied byte for byte from the parent parquet, with an assert.

Pass A, per target year: x = pr * fac (the parent path, dflsq.pr_task). Per member m and cell over the target-year
days: n_m = #days x > THR (THR = 1/86400), I_m = mean(x - THR | x > THR), L_m = log I_m; valid if n_m >= MINWET (30).
mu_y, sd_y (ddof=1) of L over valid members; NaN where < KMIN (68) valid. Resumable per year.
Pass A smoothing: mu, sd smoothed over the 86 years with dflsq.smoother(86, 20) on cells finite in every year (else NaN
-> g = 1 for every member of that cell).
Pass B: rank the valid members by L (ties by member index), z = Phi^-1((rank + 0.5)/Kv), g = clip(exp(mu_s + sd_s z - L),
0.5, 2); g = 1 for invalid members and NaN cells. Every day of the member (prepended days included):
x' = max(THR + (x - THR) g, FLOOR) where x >= FLOOR (FLOOR = 1.0001/86400), else x' = x, so the official wet/dry set
(1 mm/day) is unchanged and g = 1 reproduces x exactly. Official indices per member, unweighted mean over the 135.

Usage:
  python dflsq_prlhs.py smoke                 ssp126 2050, 2 members: g = 1 == dflsq.pr_task (max|d| 0); LHS on:
                                              CDD/CWD unchanged, g finite in [0.5, 2]
  python dflsq_prlhs.py run <target> <nw>     -> OUT/pred_<target>_q20prlhs.npy (+ info json)
  python dflsq_prlhs.py write                 parent parquet with the 6 pr columns replaced -> OUT/climx_dflsqprlhs20_r1.parquet
  python dflsq_prlhs.py loso                  pr6 2-holdout vs the q20 parent -> OUT/loso_q20prlhs.txt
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
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dflsq as D  # noqa: E402
from dflsq import PRI, KP, SIG, CLIP, _src, _official, _nd, _init, fit_axis, PREPEND_DAYS, smoother, INDEX_COLS, S  # noqa: E402

OUT = Path(os.environ.get("DFLSQPRLHS_OUT", os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dflsq_prlhs"))
D.OUT = OUT  # dflsq.plan() writes m_<target>.npy into OUT: keep the parent folder untouched
PARENT_DIR = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dflsq")
PARENT = PARENT_DIR / "climx_dflsq20_r1.parquet"
BASIS = "q20prlhs"
NAME = "climx_dflsqprlhs20_r1.parquet"
THR = np.float32(1.0 / 86400.0)
FLOOR = np.float32(1.0001 / 86400.0)
MINWET = 30
KMIN = 68
GCLIP = (0.5, 2.0)


def _member(scen, y, nd, fac):
    """Parent pr path exactly as dflsq.pr_task: (ds deep copy, x = pr*fac array, target-year day index)."""
    ds = fit_axis(_src(scen, "p").year(y, PREPEND_DAYS), y, nd).copy(deep=True)
    if fac is not None:
        ds["pr"].values = (ds["pr"].values * fac[None]).astype(ds["pr"].dtype)
    ys = np.nonzero(ds["time"].dt.year.values == y)[0]
    assert len(ys) == nd
    return ds, ys


def logint(x: np.ndarray) -> np.ndarray:
    """x (days,lat,lon) -> L = log mean(x - THR | x > THR), NaN where < MINWET wet days."""
    w = x > THR
    n = w.sum(0)
    s = np.where(w, x.astype(np.float64) - np.float64(THR), 0.0).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        L = np.where(n >= MINWET, np.log(s / np.maximum(n, 1)), np.nan)
    return L.astype(np.float32)


def apply_g(a: np.ndarray, g: np.ndarray) -> np.ndarray:
    """a (days,lat,lon) pr*fac; g (lat,lon) -> x' (same dtype). g == 1 returns a exactly."""
    x = a.astype(np.float64)
    y = np.float64(THR) + (x - np.float64(THR)) * g[None].astype(np.float64)
    y = np.maximum(y, np.float64(FLOOR))
    return np.where(a >= FLOOR, y, x).astype(a.dtype)


def la_task(task):
    """(tag, ty, rows, fac) -> (tag, ty, L (n,lat,lon) float32, NaN = invalid member)."""
    tag, ty, rows, fac = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        out = np.empty((len(rows), 192, 288), dtype=np.float32)
        for i, (scen, y, _) in enumerate(rows):
            ds, ys = _member(scen, y, nd, fac)
            out[i] = logint(ds["pr"].values[ys])
        print(f"ok LA {tag} {ty} n={len(rows)} valid {float(np.isfinite(out).mean()):.4f} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, out
    except Exception:
        return tag, ty, traceback.format_exc()


def gfac(L: np.ndarray, mu: np.ndarray, sd: np.ndarray, kmin: int = KMIN) -> np.ndarray:
    """L (K,lat,lon) NaN = invalid; mu, sd (lat,lon) smoothed (NaN = off) -> g (K,lat,lon) float32."""
    val = np.isfinite(L)
    kv = val.sum(0)
    order = np.argsort(np.where(val, L, np.inf), axis=0, kind="stable")  # invalid last, ties by member index
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(L.shape[0])[:, None, None] * np.ones_like(order), axis=0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        z = ndtri((rank + 0.5) / np.maximum(kv, 1)[None])
        g = np.clip(np.exp(mu[None].astype(np.float64) + sd[None].astype(np.float64) * z - L), *GCLIP)
    on = val & (kv >= kmin)[None] & np.isfinite(mu)[None] & np.isfinite(sd)[None]
    return np.where(on & np.isfinite(g), g, 1.0).astype(np.float32)


def la_build(target: str, years, tp, fac, nw: int):
    """-> path of g (T, KP, lat, lon) float32 and info dict."""
    fg = OUT / f"g_{target}.npy"
    if fg.exists():
        return fg, json.loads((OUT / f"g_{target}.json").read_text())
    tmp = OUT / f"la_{target}"
    tmp.mkdir(parents=True, exist_ok=True)
    todo = [(target, int(years[t]), tp[t], fac[t]) for t in range(len(years)) if not (tmp / f"y{int(years[t])}.npy").exists()]
    if todo:
        with mp.get_context("spawn").Pool(nw, initializer=_init, maxtasksperchild=4) as p:
            for tag, ty, L in p.imap_unordered(la_task, todo):
                if isinstance(L, str):
                    raise RuntimeError(f"la task {tag} {ty} failed:\n{L}")
                np.save(tmp / f"y{ty}.npy", L)
    T = len(years)
    mu = np.full((T, 192, 288), np.nan)
    sd = np.full((T, 192, 288), np.nan)
    for t in range(T):
        L = np.load(tmp / f"y{int(years[t])}.npy").astype(np.float64)
        kv = np.isfinite(L).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.nanmean(L, 0)
            s = np.nanstd(L, 0, ddof=1)
        ok = kv >= KMIN
        mu[t] = np.where(ok, m, np.nan)
        sd[t] = np.where(ok, s, np.nan)
    Sm = smoother(T, SIG)
    ok = np.isfinite(mu).all(0) & np.isfinite(sd).all(0)
    mus = np.where(ok[None], (Sm @ np.where(ok[None], mu, 0.0).reshape(T, -1)).reshape(mu.shape), np.nan)
    sds = np.where(ok[None], (Sm @ np.where(ok[None], sd, 0.0).reshape(T, -1)).reshape(sd.shape), np.nan)
    sds = np.where(np.isfinite(sds), np.maximum(sds, 0.0), np.nan)
    g = np.lib.format.open_memmap(fg.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32, shape=(T, KP, 192, 288))
    for t in range(T):
        g[t] = gfac(np.load(tmp / f"y{int(years[t])}.npy"), mus[t], sds[t])
    g.flush()
    info = {"cells_on": float(ok.mean()), "g_ne1_frac": float(np.mean([(g[t] != 1).mean() for t in range(0, T, 5)])),
            "g_clip_frac": float(np.mean([((g[t] <= GCLIP[0]) | (g[t] >= GCLIP[1])).mean() for t in range(0, T, 5)])),
            "mean_abs_log_g": float(np.mean([np.abs(np.log(g[t])).mean() for t in range(0, T, 5)])),
            "sd_s_median": float(np.nanmedian(sds))}
    assert np.isfinite(g[::5]).all()
    del g
    os.replace(fg.with_suffix(".tmp.npy"), fg)
    (OUT / f"g_{target}.json").write_text(json.dumps(info, indent=1))
    print(f"LA {target}", json.dumps(info), flush=True)
    return fg, info


def prl_task(task):
    """(tag, ty, chunk, rows, fac, (gpath, t, chunk, nch) or ("const", g (n,lat,lon))) -> (tag, ty, chunk, sums, n)."""
    tag, ty, ch, rows, fac, gs = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        if gs[0] == "const":
            g = gs[1]
        else:
            g = np.asarray(np.load(gs[0], mmap_mode="r")[gs[1], gs[2]::gs[3]], dtype=np.float32)
        assert g.shape[0] == len(rows)
        acc = {n: np.zeros((192, 288)) for n in PRI}
        for i, (scen, y, _) in enumerate(rows):
            ds, _ = _member(scen, y, nd, fac)
            b = apply_g(ds["pr"].values, g[i])
            assert np.isfinite(b).all()
            ds["pr"].values = b
            r = _official(ds, PRI, y)
            for n in PRI:
                acc[n] += r[n]
        print(f"ok PL {tag} {ty} c{ch} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, ch, acc, len(rows)
    except Exception:
        return tag, ty, ch, traceback.format_exc(), 0


def run(target: str, nw: int) -> np.ndarray:
    OUT.mkdir(parents=True, exist_ok=True)
    libs, years, tt, tp, delta, fac, info = D.plan(target, "q20")
    info["basis"] = BASIS
    print("PLAN", json.dumps(info), flush=True)
    fg, ginfo = la_build(target, years, tp, fac, nw)
    info["lhs"] = ginfo
    nch = 5
    tasks = [(target, int(years[t]), c, tp[t][c::nch], fac[t], (str(fg), t, c, nch)) for t in range(len(years)) for c in range(nch)]
    psum = {int(y): {n: np.zeros((192, 288)) for n in PRI} for y in years}
    pcnt = {int(y): 0 for y in years}
    with mp.get_context("spawn").Pool(nw, initializer=_init, maxtasksperchild=40) as p:
        for tag, ty, ch, acc, n in p.imap_unordered(prl_task, tasks):
            if isinstance(acc, str):
                raise RuntimeError(f"pr task {tag} {ty} c{ch} failed:\n{acc}")
            for k in PRI:
                psum[ty][k] += acc[k]
            pcnt[ty] += n
    pred = np.load(PARENT_DIR / f"pred_{target}_q20.npy").astype(np.float32)  # parent: temperature columns kept
    assert pred.shape == (86, 15, 192, 288)
    par = pred.copy()
    for t, y in enumerate(years):
        assert pcnt[int(y)] == KP, (y, pcnt[int(y)])
        for k in PRI:
            pred[t, INDEX_COLS.index(k)] = (psum[int(y)][k] / KP).astype(np.float32)
    assert np.isfinite(pred).all()
    for k in ("CDD", "CWD"):
        j = INDEX_COLS.index(k)
        dmax = float(np.abs(pred[:, j] - par[:, j]).max())
        print(f"CHECK {target} {k} max|new-parent| {dmax:.3e}", flush=True)
        assert dmax <= 1e-6, (k, dmax)
    np.save(OUT / f"pred_{target}_{BASIS}.npy", pred)
    if target in D.TRAIN_SSPS:
        pi = S.per_index_scores(libs[target]["idx"], pred)
        pj = json.loads((PARENT_DIR / f"info_{target}_q20.json").read_text())["dfls"]
        info.update(dfls=pi, parent=pj, pr6=float(np.mean([pi[c] for c in PRI])), parent_pr6=float(np.mean([pj[c] for c in PRI])))
        print("EVAL %s pr6 parent %.5f new %.5f" % (target, info["parent_pr6"], info["pr6"]), flush=True)
        print(" ".join(f"{c}:{pj[c]:.4f}>{pi[c]:.4f}" for c in PRI), flush=True)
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
    lines.append(f"EVAL prlhs pr6 2-holdout {pb:.5f} vs parent {pa:.5f} (126 {a[0]['parent_pr6']:.5f}>{a[0]['pr6']:.5f} 370 {a[1]['parent_pr6']:.5f}>{a[1]['pr6']:.5f})")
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
    for c in ("CDD", "CWD"):
        dm = float(np.abs(df[c].to_numpy().astype(np.float64) - ref[c].to_numpy().astype(np.float64)).max())
        assert dm <= 1e-6, (c, dm)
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
    _, _, _, a0, n0 = D.pr_task(("smk", ty, 0, rows, fac[t]))
    g1 = np.ones((nm, 192, 288), dtype=np.float32)
    _, _, _, a1, n1 = prl_task(("smk", ty, 0, rows, fac[t], ("const", g1)))
    assert not isinstance(a0, str) and not isinstance(a1, str), (a0, a1)
    d1 = max(float(np.abs(a1[n] - a0[n]).max()) for n in PRI)
    print(f"SMOKE g=1 max|d| vs dflsq.pr_task {d1:.3e} {time.time() - t0:.0f}s", flush=True)
    assert d1 == 0.0
    _, _, L = la_task(("smk", ty, rows, fac[t]))
    assert not isinstance(L, str), L
    with np.errstate(invalid="ignore"):
        mu, sd = np.nanmean(L, 0), np.nanstd(L, 0, ddof=1)
    g = gfac(L, mu, sd, kmin=nm)
    print(f"SMOKE g finite {bool(np.isfinite(g).all())} range [{g.min():.3f},{g.max():.3f}] ne1 {float((g != 1).mean()):.4f} "
          f"valid {float(np.isfinite(L).mean()):.4f}", flush=True)
    assert np.isfinite(g).all() and g.min() >= GCLIP[0] and g.max() <= GCLIP[1] and (g != 1).any()
    _, _, _, a2, n2 = prl_task(("smk", ty, 0, rows, fac[t], ("const", g)))
    assert not isinstance(a2, str), a2
    dc = {k: float(np.abs(a2[k] - a0[k]).max()) for k in ("CDD", "CWD")}
    print("SMOKE LHS CDD/CWD max|d| " + " ".join(f"{k}:{v:.3e}" for k, v in dc.items()) + " | mean change "
          + " ".join(f"{k}:{float((a2[k] - a0[k]).mean() / n0):+.4g}" for k in PRI), flush=True)
    assert all(np.isfinite(a2[k]).all() for k in PRI) and max(dc.values()) <= 1e-6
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
