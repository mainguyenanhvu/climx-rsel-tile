"""DFLSQ: daily quantile-trajectory smoothing on the R1 lineage (copy of dfls.py + basis q20; brief climx.20261201 I1).

Basis q20 (new): pass 1a pools the 45 R1 temperature members of every target year per calendar month and stores
per-cell quantiles q_t at P (11 levels) of tas/tasmax/tasmin in OUT/qd_<target>.npy (86,3,12,11,192,288);
q~ = smoother(86, 20) over years (level order restored by a running max). Pass 2 maps every member day x of
month m additively: x + interp(x, q_t[m], q~_t[m] - q_t[m]) (flat outside the end levels). pr keeps the DFLS
s20 ratio path; GSL keeps gslfloor on the mapped tas. Everything below is the dfls.py text it was copied from.

DFLS: daily-field level smoothing on the R1 lineage (brief climx.20261128 I2 + I5; plan:21, plan:754).

R1 (graded 58640709) = taxis K45 temperature members + gslfloor q=0.05 GSL + splitpr K135 pr members.
The live index-space smoothing of R1 (58971411, ineligible) measured a year-to-year Monte Carlo noise
term of about +0.006. This module moves that operation to the daily fields, before the official code:

Pass 1, per target year t and cell, from the index library annual means of the members:
  m_t = member-and-day mean of tas / tasmax / tasmin over the 45 R1 temperature members,
  r_t = member mean of the daily pr rate over the 135 R1 pr members (annual total normalised to 365 d).
Basis s20:     m~ = S @ m, r~ = S @ r with S = tsmooth_lib.smoother(86, 20.0).
Basis forcing: m~ = per-cell least-squares projection of m_t on [1, GMT_r1(t), local SO2(t)]; r~ = S @ r.
Pass 2: every member's daily tas / tasmax / tasmin of year t get + (m~_t - m_t) (all days of the slice);
daily pr is multiplied by clip(r~_t / r_t, 0.5, 2.0). The official indices (external/ClimX, through
common.OfficialIndexer) are computed per member on those daily fields; GSL follows the R1 gslfloor rule
(q = gslfloor pick.json q_build, floor from the pooled 45 shifted members of the target year). The
prediction is the unweighted mean over members. No operation touches a computed index map except
that mean.

Usage:
  python dfls.py smoke <nw>                         2 years of ssp126 (2050, 2100), 2+2 members: zero
                                                    shift reproduces the library; timings
  python dfls.py run <target> <s20|forcing> <nw> [y1,y2,..]   -> OUT/pred_<target>_<basis>.npy (+ eval)
  python dfls.py loso <s20|forcing>                 2-holdout read-out: EVAL dfls 2-holdout x
  python dfls.py write <s20|forcing>                ssp245 pred -> OUT/climx_dfls20_r1.parquet (or dflsproj)
"""
from __future__ import annotations

import inspect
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
from analog import TRAIN_SSPS, load_lib, target_gmt
from common import FULL, INDEX_COLS, I, OfficialIndexer, open_daily
from index_lib import PREPEND_DAYS
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsmooth_lib import smoother  # noqa: E402

OUT = Path(os.environ.get("DFLSQ_OUT", os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dflsq"))
DER = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived")
KT, KP, SIG, CLIP = 45, 135, 20.0, (0.5, 2.0)
QFLOOR = float(json.loads((DER / "gslfloor" / "pick.json").read_text())["q_build"])
TEMP = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI"]
PRI = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
TVARS = ["tas", "tasmax", "tasmin"]
G = INDEX_COLS.index("GSL")
NAMES = {"s20": "climx_dfls20_r1.parquet", "forcing": "climx_dflsproj_r1.parquet", "q20": "climx_dflsq20_r1.parquet"}
P = np.array([0.005, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 0.995])
NW_Q = int(os.environ.get("DFLSQ_NWQ", "6"))  # memory bound: 45 members x 3 vars x 365 days float32 ~ 11 GB per quantile worker (ssp245 OOM at 6 workers x 160 GB: env cap)
NW_TEMP = 12  # memory bound: ~7 GB per temperature worker
_ST: dict = {}


def _init() -> None:
    _ST["ix"] = OfficialIndexer()
    _ST["src"] = {}


def _src(scen: str, kind: str):
    key = (scen, kind)
    if key not in _ST["src"]:
        d = open_daily(scen)
        keep = TVARS if kind == "t" else ["pr"]
        d.parts = [p[keep] for p in d.parts]
        _ST["src"][key] = d
    return _ST["src"][key]


def _official(ds: xr.Dataset, names: list[str], year: int) -> dict[str, np.ndarray]:
    """Official index functions (annualised exactly as common.OfficialIndexer.compute) for `year`."""
    out = {}
    for name in names:
        func = I.SELECTED_INDICES[name]
        kw = {"historical_data_path": _ST["ix"].hist_token} if "historical_data_path" in inspect.signature(func).parameters else {}
        da = func(ds, **kw)
        if name in ("TXx", "Rx5day"):
            da = da.resample(time="YS").max()
        elif name == "TNn":
            da = da.resample(time="YS").min()
        sel = np.nonzero(da["time"].dt.year.values == year)[0]
        if len(sel) != 1:
            raise RuntimeError(f"{name}: expected one value for {year}")
        out[name] = np.asarray(da.isel(time=int(sel[0])).transpose("lat", "lon").values, dtype=np.float32)
    return out


def _nd(year: int) -> int:
    return FULL_DAYS - 1 if year == LAST_YEAR else FULL_DAYS


def qmap(x: np.ndarray, q: np.ndarray, d: np.ndarray) -> np.ndarray:
    """x (n,lat,lon); q, d (L,lat,lon), q ascending per cell -> x + piecewise-linear d(x), flat outside q[0], q[-1]."""
    L = q.shape[0]
    idx = (x[:, None] >= q[None]).sum(1)
    i0 = np.clip(idx - 1, 0, L - 2)
    lo = np.take_along_axis(q, i0, 0)
    hi = np.take_along_axis(q, i0 + 1, 0)
    dlo = np.take_along_axis(d, i0, 0)
    dhi = np.take_along_axis(d, i0 + 1, 0)
    den = hi - lo
    w = np.clip(np.where(den > 0, (x - lo) / np.where(den > 0, den, 1), 0.0), 0.0, 1.0)
    return (x + dlo + w * (dhi - dlo)).astype(x.dtype)


def _qmaps(ds: xr.Dataset, q: np.ndarray, d: np.ndarray) -> xr.Dataset:
    """Apply qmap per variable and calendar month (q, d (3,12,L,lat,lon)) to every day of the slice."""
    ds = ds.copy(deep=True)
    mon = ds["time"].dt.month.values
    for k, v in enumerate(TVARS):
        a = ds[v].values
        for m in np.unique(mon):
            s = mon == m
            a[s] = qmap(a[s], q[k, m - 1], d[k, m - 1])
        ds[v].values = a
    return ds


def qd_task(task):
    """(tag, ty, rows45) -> (tag, ty, q (3,12,L,lat,lon)): pooled member-day quantiles per month of the target year."""
    tag, ty, rows = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        buf, mon0 = None, None
        for i, (scen, y, _) in enumerate(rows):
            ds = fit_axis(_src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            ys = np.nonzero(ds["time"].dt.year.values == y)[0]
            assert len(ys) == nd
            mon = ds["time"].dt.month.values[ys]
            if buf is None:
                buf = np.empty((3, nd, len(rows), 192, 288), dtype=np.float32)
                mon0 = mon
            assert np.array_equal(mon, mon0), "month layout differs across templates"
            for k, v in enumerate(TVARS):
                buf[k, :, i] = ds[v].values[ys]
        q = np.empty((3, 12, len(P), 192, 288), dtype=np.float32)
        for k in range(3):
            for m in range(1, 13):
                pool = buf[k, mon0 == m].reshape(-1, 192, 288)
                q[k, m - 1] = np.quantile(pool, P, axis=0).astype(np.float32)
                del pool
        print(f"ok Q {tag} {ty} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, q
    except Exception:
        return tag, ty, traceback.format_exc()


def qd_build(target: str, years, tt, nw: int):
    """Pass 1a (resumable per year) -> OUT/qd_<target>.npy and the year-smoothed OUT/qs_<target>.npy."""
    fq, fs = OUT / f"qd_{target}.npy", OUT / f"qs_{target}.npy"
    if fq.exists() and fs.exists():
        return fq, fs
    tmp = OUT / f"qd_{target}"
    tmp.mkdir(parents=True, exist_ok=True)
    todo = [(target, int(years[t]), tt[t]) for t in range(len(years)) if not (tmp / f"y{int(years[t])}.npy").exists()]
    if todo:
        with mp.get_context("spawn").Pool(min(nw, NW_Q), initializer=_init, maxtasksperchild=1) as p:
            for tag, ty, q in p.imap_unordered(qd_task, todo):
                if isinstance(q, str):
                    raise RuntimeError(f"qd task {tag} {ty} failed:\n{q}")
                np.save(tmp / f"y{ty}.npy", q)
    T = len(years)
    qd = np.lib.format.open_memmap(fq.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32, shape=(T, 3, 12, len(P), 192, 288))
    for t in range(T):
        qd[t] = np.load(tmp / f"y{int(years[t])}.npy")
    qd.flush()
    Sm = smoother(T, SIG).astype(np.float32)
    qs = np.lib.format.open_memmap(fs.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32, shape=qd.shape)
    for k in range(3):
        for m in range(12):
            blk = np.asarray(qd[:, k, m], dtype=np.float32)  # (T,L,lat,lon)
            sm = (Sm @ blk.reshape(T, -1)).reshape(blk.shape)
            qs[:, k, m] = np.maximum.accumulate(sm, axis=1)  # keep levels ordered (local-linear edge weights)
    qs.flush()
    md = [float(np.mean([np.abs(np.asarray(qs[:, k, m]) - np.asarray(qd[:, k, m])).mean() for m in range(12)])) for k in range(3)]
    print(f"QD {target} mean|q~-q| tas {md[0]:.4f} tasmax {md[1]:.4f} tasmin {md[2]:.4f}", flush=True)
    del qd, qs
    os.replace(fq.with_suffix(".tmp.npy"), fq)
    os.replace(fs.with_suffix(".tmp.npy"), fs)
    for f in tmp.glob("y*.npy"):
        f.unlink()
    tmp.rmdir()
    return fq, fs


def temp_task(task):
    """(tag, ty, rows45, delta (3,lat,lon) or None, nofloor) -> (tag, ty, {name: member-mean map})."""
    tag, ty, rows, delta, nofloor = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP + ["GSL0"]}
        tas_keep, ys0, mon0, qq = [], None, None, None
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            if isinstance(delta, tuple):  # basis q20: ("q", qd path, qs path, year index)
                if qq is None:
                    q = np.load(delta[1], mmap_mode="r")[delta[3]].astype(np.float32)
                    qq = (q, np.load(delta[2], mmap_mode="r")[delta[3]].astype(np.float32) - q)
                ds = _qmaps(ds, *qq)
            elif delta is not None:
                ds = ds.copy(deep=True)
                for k, v in enumerate(TVARS):
                    ds[v].values = (ds[v].values + delta[k][None]).astype(ds[v].dtype)
            r = _official(ds, TEMP, y)
            for n in TEMP:
                acc[n] += r[n]
            if nofloor:
                acc["GSL0"] += _official(ds[["tas"]], ["GSL"], y)["GSL"]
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
            floor[m - 1] = np.quantile(pool, QFLOOR, axis=0).astype(np.float32)
            del pool
        gsl = np.zeros((192, 288))
        for da, ys, y in tas_keep:
            v = da.values.copy()
            v[ys] = np.maximum(v[ys], floor[mon0 - 1])
            gsl += _official(xr.Dataset({"tas": da.copy(data=v)}), ["GSL"], y)["GSL"]
        n = len(rows)
        res = {k: (a / n).astype(np.float32) for k, a in acc.items() if k != "GSL0" or nofloor}
        res["GSL"] = (gsl / n).astype(np.float32)
        print(f"ok T {tag} {ty} n={n} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def pr_task(task):
    """(tag, ty, chunk, rows, fac (lat,lon) or None) -> (tag, ty, chunk, {name: member sum}, n)."""
    tag, ty, ch, rows, fac = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288)) for n in PRI}
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "p").year(y, PREPEND_DAYS), y, nd)
            if fac is not None:
                ds = ds.copy(deep=True)
                ds["pr"].values = (ds["pr"].values * fac[None]).astype(ds["pr"].dtype)
            r = _official(ds, PRI, y)
            for n in PRI:
                acc[n] += r[n]
        print(f"ok P {tag} {ty} c{ch} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, ch, acc, len(rows)
    except Exception:
        return tag, ty, ch, traceback.format_exc(), 0


def so2_local(target: str) -> np.ndarray:
    """Annual mean of the organiser SO2 field per cell, (86, lat, lon), for an SSP of forcings_all."""
    ds = xr.open_dataset(FULL / "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc", decode_times=False)
    k = list(ds["forcing_scenario"].values).index(target)
    a = np.asarray(ds["SO2"].isel(forcing_scenario=k).values, dtype=np.float64)
    assert a.shape == (86 * 12, 192, 288), a.shape
    return a.reshape(86, 12, 192, 288).mean(1)


def plan(target: str, basis: str):
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    tt = analog_table(libs, pool, tg, KT)
    prpool = ["historical"] + pool
    tp = analog_table(libs, prpool, tg, KP)
    mt = np.concatenate([libs[s]["mean"] for s in pool])
    mp = np.concatenate([libs[s]["mean"] for s in prpool])
    m = np.stack([mt[[j for _, _, j in rows], :3].astype(np.float64).mean(0) for rows in tt])  # (86,3,lat,lon)
    r = np.stack([mp[[j for _, _, j in rows], 3].astype(np.float64).mean(0) for rows in tp])  # (86,lat,lon)
    T = len(tg)
    Sm = smoother(T, SIG)
    if basis in ("s20", "q20"):
        mm = (Sm @ m.reshape(T, -1)).reshape(m.shape)
    elif basis == "forcing":
        so2 = so2_local(target)
        gmt = tg.to_numpy().astype(np.float64)
        g = (gmt - gmt.mean()) / gmt.std()
        sd = so2.std(0)
        z = np.where(sd > 0, (so2 - so2.mean(0)) / np.where(sd > 0, sd, 1.0), 0.0)  # (T,lat,lon)
        X = np.stack([np.ones_like(z), np.broadcast_to(g[:, None, None], z.shape), z], -1)  # (T,lat,lon,3)
        A = np.einsum("tyxi,tyxj->yxij", X, X) + 1e-9 * np.eye(3)
        mm = np.empty_like(m)
        for k in range(3):
            b = np.einsum("tyxi,tyx->yxi", X, m[:, k])
            coef = np.linalg.solve(A, b[..., None])[..., 0]
            mm[:, k] = np.einsum("tyxi,yxi->tyx", X, coef)
    else:
        raise SystemExit(f"basis {basis}")
    rr = (Sm @ r.reshape(T, -1)).reshape(r.shape)
    delta = (mm - m).astype(np.float32)
    fac = np.where(r > 0, np.clip(rr / np.where(r > 0, r, 1.0), *CLIP), 1.0).astype(np.float32)
    years = tg.index.to_numpy()
    info = {"target": target, "basis": basis, "sigma": SIG, "clip": CLIP, "qfloor": QFLOOR,
            "delta_abs_mean_tas": float(np.abs(delta[:, 0]).mean()), "delta_abs_max_tas": float(np.abs(delta[:, 0]).max()),
            "fac_abs_dev_mean": float(np.abs(fac - 1).mean()), "fac_clipped_frac": float(((fac <= CLIP[0]) | (fac >= CLIP[1])).mean())}
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"m_{target}.npy", m.astype(np.float32))  # member-day mean levels (PREMISE share read-out)
    return libs, years, tt, tp, delta, fac, info


def run(target: str, basis: str, nw: int, only=None, nofloor=None) -> np.ndarray:
    OUT.mkdir(parents=True, exist_ok=True)
    libs, years, tt, tp, delta, fac, info = plan(target, basis)
    print("PLAN", json.dumps(info), flush=True)
    sel = [t for t in range(len(years)) if only is None or int(years[t]) in only]
    nofloor = target in TRAIN_SSPS if nofloor is None else nofloor
    nch = 5
    tasks_p = [(target, int(years[t]), c, tp[t][c::nch], fac[t]) for t in sel for c in range(nch)]
    if basis == "q20":
        if only is not None:
            raise SystemExit("q20 run needs all 86 years (the year smoother); use smokeq for a subset")
        fq, fs = qd_build(target, years, tt, nw)
        tasks_t = [(target, int(years[t]), tt[t], ("q", str(fq), str(fs), t), nofloor) for t in sel]
    else:
        tasks_t = [(target, int(years[t]), tt[t], delta[t], nofloor) for t in sel]
    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    gsl0 = np.full((len(years), 192, 288), np.nan, dtype=np.float32)
    psum = {int(years[t]): {n: np.zeros((192, 288)) for n in PRI} for t in sel}
    pcnt = {int(years[t]): 0 for t in sel}
    yi = {int(y): t for t, y in enumerate(years)}
    # temperature tasks hold 45 x (days, lat, lon) float32 tas for the floor pool (~3.7 GB each): fewer workers
    with mp.get_context("spawn").Pool(min(nw, NW_TEMP), initializer=_init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task, tasks_t):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
            if "GSL0" in res:
                gsl0[yi[ty]] = res["GSL0"]
    with mp.get_context("spawn").Pool(nw, initializer=_init, maxtasksperchild=40) as p:
        for tag, ty, ch, acc, n in p.imap_unordered(pr_task, tasks_p):
            if isinstance(acc, str):
                raise RuntimeError(f"pr task {tag} {ty} c{ch} failed:\n{acc}")
            for k in PRI:
                psum[ty][k] += acc[k]
            pcnt[ty] += n
    for ty in psum:
        assert pcnt[ty] == KP, (ty, pcnt[ty])
        for k in PRI:
            pred[yi[ty], INDEX_COLS.index(k)] = (psum[ty][k] / KP).astype(np.float32)
    if only is not None:
        return pred[sel]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{basis}.npy", pred)
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        pi = S.per_index_scores(gt, pred)
        p0 = pred.copy()
        p0[:, G] = gsl0
        pi0 = S.per_index_scores(gt, p0)
        tx = np.load(DER / "taxis" / f"pred_{target}_taxis_k45.npy")
        sp = np.load(DER / "splitpr" / f"pred_{target}_splitpr_k135.npy")
        raw = np.concatenate([tx[:, :9], sp[:, 9:]], 1)
        pr0 = S.per_index_scores(gt, raw)
        info.update(dfls=pi, dfls_nofloor=pi0, raw=pr0, dfls_mean=float(np.nanmean(list(pi.values()))),
                    dfls_nofloor_mean=float(np.nanmean(list(pi0.values()))), raw_mean=float(np.nanmean(list(pr0.values()))))
        print("EVAL %s %s raw %.5f dfls %.5f dfls_nofloor %.5f" % (target, basis, info["raw_mean"], info["dfls_mean"], info["dfls_nofloor_mean"]))
        print(" ".join(f"{c}:{pr0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
    (OUT / f"info_{target}_{basis}.json").write_text(json.dumps(info, indent=1))
    print("wrote", OUT / f"pred_{target}_{basis}.npy", flush=True)
    return pred


def loso(basis: str) -> None:
    a = [json.loads((OUT / f"info_{t}_{basis}.json").read_text()) for t in ("ssp126", "ssp370")]
    x = np.mean([i["dfls_mean"] for i in a])
    x0 = np.mean([i["dfls_nofloor_mean"] for i in a])
    r = np.mean([i["raw_mean"] for i in a])
    lines = [f"EVAL dfls 2-holdout {x:.5f} (basis {basis}; raw R1-lineage {r:.5f}; dfls with GSL unfloored {x0:.5f}; "
             f"126 {a[0]['dfls_mean']:.5f} 370 {a[1]['dfls_mean']:.5f})"]
    for c in INDEX_COLS:
        lines.append(f"EVAL-IDX {c} raw {np.mean([i['raw'][c] for i in a]):.5f} dfls {np.mean([i['dfls'][c] for i in a]):.5f}")
    if basis == "q20":
        fired = x <= 0.09234
        lines.append(f"FALSIFIER {'FIRED' if fired else 'not fired'}: 2-holdout mean15 {x:.5f} vs DFLS s20 0.09234 (plan:793)")
        lines.append(premise())
    else:
        fired = x <= 0.08683 + 0.0005
        lines.append(f"FALSIFIER {'FIRED' if fired else 'not fired'}: 2-holdout mean15 {x:.5f} vs 0.08683 + 0.0005")
    txt = "\n".join(lines)
    print(txt, flush=True)
    with open(OUT / f"loso_{basis}.txt", "w") as f:
        f.write(txt + "\n")


def premise() -> str:
    """ssp370 land cells: var_t(q_t(0.98) tasmax - m_t tasmax) / var_t(q_t(0.98) tasmax), month-averaged q."""
    qd = np.load(OUT / "qd_ssp370.npy", mmap_mode="r")
    j = int(np.nonzero(np.isclose(P, 0.98))[0][0])
    a = np.stack([np.asarray(qd[t, 1, :, j], dtype=np.float64).mean(0) for t in range(qd.shape[0])])  # (T,lat,lon)
    b = np.load(OUT / "m_ssp370.npy")[:, 1].astype(np.float64)
    land = S.MASK >= 0
    va, vr = a.var(0), (a - b).var(0)
    share = float(np.mean((vr / np.where(va > 0, va, np.nan))[land]))
    Sm = smoother(a.shape[0], SIG)
    hp = lambda z: z - (Sm @ z.reshape(z.shape[0], -1)).reshape(z.shape)
    ha, hr = hp(a).var(0), hp(a - b).var(0)
    noise = float(np.nanmean((hr / np.where(ha > 0, ha, np.nan))[land]))
    return f"PREMISE share {share:.4f} (noise-share after s20 detrend {noise:.4f}; ssp370 tasmax q0.98 vs mean shift, land mean)"


def write(basis: str) -> None:
    import hashlib
    import pandas as pd
    arr = np.load(OUT / f"pred_ssp245_{basis}.npy")
    assert arr.shape == (86, 15, 192, 288) and np.isfinite(arr).all()
    df = S.to_frame(arr)
    sample = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "kaggle" / "sample_submission.parquet")
    assert list(df.columns) == list(sample.columns) and len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    out = OUT / NAMES[basis]
    df.to_parquet(out, index=False)
    print(f"WROTE {out} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:12]} md5 {hashlib.md5(out.read_bytes()).hexdigest()[:8]}", flush=True)


def smoke(nw: int) -> None:
    """Zero shift reproduces the library on 2 temp + 2 pr members of ssp126 2050 and 2100; real shift timings."""
    libs, years, tt, tp, delta, fac, info = plan("ssp126", "s20")
    print("PLAN", json.dumps(info), flush=True)
    _init()
    for ty in (2050, 2100):
        t = int(np.nonzero(years == ty)[0][0])
        mt_ = [r for r in tt[t] if (r[1] == LAST_YEAR) == (ty == LAST_YEAR)]
        mp_ = [r for r in tp[t] if (r[1] == LAST_YEAR or (r[0] == "historical" and r[1] == 2014)) == (ty == LAST_YEAR)]
        exact_t, exact_p = len(mt_) >= 2, len(mp_) >= 2  # else axis-adjusted templates: no library reference
        rows_t = (mt_ if exact_t else tt[t])[:2]
        rows_p = (mp_ if exact_p else tp[t])[:2]
        print(f"SMOKE {ty} library-exact members: temp {exact_t} pr {exact_p}", flush=True)
        lib_t = np.concatenate([libs[s]["idx"] for s in TRAIN_SSPS if s != "ssp126"])
        lib_p = np.concatenate([libs[s]["idx"] for s in ["historical"] + [s for s in TRAIN_SSPS if s != "ssp126"]])
        t0 = time.time()
        _, _, r0 = temp_task(("smk", ty, rows_t, None, True))
        assert not isinstance(r0, str), r0
        ref = lib_t[[j for _, _, j in rows_t]].mean(0)
        d = max(float(np.abs(r0[n] - ref[INDEX_COLS.index(n)]).max()) for n in TEMP)
        dg = float(np.abs(r0["GSL0"] - ref[G]).max())
        print(f"SMOKE {ty} temp zero-shift max|diff| vs library {d:.2e} (GSL unfloored {dg:.2e}) {time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        _, _, _, a0, n0 = pr_task(("smk", ty, 0, rows_p, None))
        assert not isinstance(a0, str), a0
        refp = lib_p[[j for _, _, j in rows_p]].mean(0)
        dp = max(float(np.abs(a0[n] / n0 - refp[INDEX_COLS.index(n)]).max()) for n in PRI)
        print(f"SMOKE {ty} pr zero-shift max|diff| vs library {dp:.2e} {time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        _, _, r1 = temp_task(("smk", ty, rows_t, delta[t], False))
        _, _, _, a1, _ = pr_task(("smk", ty, 0, rows_p, fac[t]))
        assert not isinstance(r1, str) and not isinstance(a1, str)
        print(f"SMOKE {ty} shifted: TXx mean change {float(np.mean(r1['TXx'] - r0['TXx'])):+.4f} (delta tas mean {float(delta[t, 1].mean()):+.4f}) "
              f"Rx5day ratio {float(np.nanmean(a1['Rx5day'] / np.maximum(a0['Rx5day'], 1e-6))):.4f} {time.time() - t0:.0f}s", flush=True)


def smokeq(nw: int, ty: int = 2050, nm: int = 4) -> None:
    """q20 machinery on nm members of ssp126 year ty: zero map == no shift; map with d = DFLS delta == DFLS shift."""
    libs, years, tt, tp, delta, fac, info = plan("ssp126", "q20")
    _init()
    t = int(np.nonzero(years == ty)[0][0])
    rows = tt[t][:nm]
    t0 = time.time()
    _, _, q = qd_task(("smk", ty, rows))
    assert not isinstance(q, str), q
    print(f"SMOKEQ qd {q.shape} finite {bool(np.isfinite(q).all())} ordered {bool((np.diff(q, axis=2) >= 0).all())} {time.time() - t0:.0f}s", flush=True)
    d0 = np.zeros_like(q)
    dl = np.broadcast_to(delta[t][:, None, None], q.shape).copy()
    shape = (q - q[:, :, 5:6]) * 0.1  # stretch the spread 10 % about the median
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, d in (("zero", d0), ("level", dl), ("stretch", shape)):
        fq, fs = OUT / "smk_q.npy", OUT / "smk_s.npy"
        np.save(fq, q[None]); np.save(fs, (q + d)[None])
        _, _, r = temp_task(("smk", ty, rows, ("q", str(fq), str(fs), 0), False))
        assert not isinstance(r, str), r
        out[name] = r
    _, _, rn = temp_task(("smk", ty, rows, None, False))
    _, _, rd = temp_task(("smk", ty, rows, delta[t], False))
    assert not isinstance(rn, str) and not isinstance(rd, str)
    z = max(float(np.abs(out["zero"][n] - rn[n]).max()) for n in TEMP)
    lv = max(float(np.abs(out["level"]["TXx"] - rd["TXx"]).max()), float(np.abs(out["level"]["TNn"] - rd["TNn"]).max()))
    print(f"SMOKEQ zero-map max|diff| vs unshifted {z:.2e}; level-map TXx/TNn max|diff| vs DFLS shift {lv:.2e}", flush=True)
    print(f"SMOKEQ TXx mean change: level {float(np.mean(out['level']['TXx'] - rn['TXx'])):+.4f} "
          f"stretch {float(np.mean(out['stretch']['TXx'] - rn['TXx'])):+.4f}; TNn stretch {float(np.mean(out['stretch']['TNn'] - rn['TNn'])):+.4f}; "
          f"GSL level {float(np.mean(out['level']['GSL'] - rn['GSL'])):+.4f} {time.time() - t0:.0f}s", flush=True)
    for f in (OUT / "smk_q.npy", OUT / "smk_s.npy"):
        f.unlink()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smokeq":
        smokeq(int(sys.argv[2]), *(int(a) for a in sys.argv[3:5]))
    elif mode == "smoke":
        smoke(int(sys.argv[2]))
    elif mode == "run":
        only = [int(y) for y in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), only)
    elif mode == "loso":
        loso(sys.argv[2])
    elif mode == "write":
        write(sys.argv[2])
    else:
        raise SystemExit(__doc__)
