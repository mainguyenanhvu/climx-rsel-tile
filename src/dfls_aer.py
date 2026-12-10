"""DFLS20 x AER (deep round climx 20261201 I6-AER, breakthrough): copy of dfls.py (sigma 20 only). In plan() for
basis s20 a per-cell level term for the SO2 gap between the template pool and the target is added to the DFLS shift:
  Z_s = gaussian_filter(annual SO2 of s, sigma (0,3,3), lon wrap), standardised with the pool's per-cell mean/sd;
  per cell and variable OLS of the pool years' annual tas/tasmax/tasmin on [1, g, g^2, Z] (g = pooled-standardised
  smoothed GMT); beta = Z coefficient smoothed sigma (0,2,2); d_t = KAPPA * beta * (Z_target,t - mean Z of the 45
  templates of t), smoothed over years with the sigma-20 kernel, clipped to +/-1 K; delta = mm - m + d.
KAPPA = env DFLS_AER (default 1.0; 0 skips the term). The 6 pr columns are copied from pred_<target>_s20.npy (the pr
pool is unchanged by construction). GSL keeps the gslfloor rule on the shifted tas. Stems carry _aer.
Extra mode: python dfls_aer.py check <nw> -> KAPPA 0 on ssp245 years 2050, 2100 must reproduce the 9 temperature
columns of pred_ssp245_s20.npy (max|d| 0), else exit 3.
Original docstring follows.

DFLS: daily-field level smoothing on the R1 lineage (brief climx.20261128 I2 + I5; plan:21, plan:754).

R1 (graded 58640709) = taxis K45 temperature members + gslfloor q=0.05 GSL + splitpr K135 pr members.
The live index-space smoothing of R1 (58971411, ineligible) measured a year-to-year Monte Carlo noise
term of about +0.006. This module moves that operation to the daily fields, before the official code:

Pass 1, per target year t and cell, from the index library annual means of the members:
  m_t = member-and-day mean of tas / tasmax / tasmin over the 45 R1 temperature members,
  r_t = member mean of the daily pr rate over the 135 R1 pr members (annual total normalised to 365 d).
Basis s20:     m~ = S @ m, r~ = S @ r with S = tsmooth_lib.smoother(86, SIG), SIG = env DFLS_SIG (default 20.0;
               SIG != 20 suffixes pred/info/loso stems with _s<SIG> and writes climx_dfls<SIG>_r1.parquet).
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
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analog import TRAIN_SSPS, load_lib, smoothed_gmt, target_gmt
from common import FULL, INDEX_COLS, I, OfficialIndexer, open_daily
from index_lib import PREPEND_DAYS
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsmooth_lib import smoother  # noqa: E402

OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls")
DER = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived")
KT, KP, CLIP = 45, 135, (0.5, 2.0)
SIG = float(os.environ.get("DFLS_SIG", 20))  # DFLS-S40: env dose; unset -> s20 names unchanged
QFLOOR = float(json.loads((DER / "gslfloor" / "pick.json").read_text())["q_build"])
TEMP = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI"]
PRI = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
TVARS = ["tas", "tasmax", "tasmin"]
G = INDEX_COLS.index("GSL")
NAMES = {"s20": "climx_dfls20_r1.parquet", "forcing": "climx_dflsproj_r1.parquet"}
SFX = "" if SIG == 20 else f"_s{int(SIG)}"
assert SIG == 20, "dfls_aer runs at sigma 20 only"
KAPPA = float(os.environ.get("DFLS_AER", 1.0))
AER_CLIP = 1.0
SFX = "_aer"
NAMES = {"s20": "climx_dfls20aer_r1.parquet"}


def _stem(basis: str) -> str:
    return basis + SFX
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


def temp_task(task):
    """(tag, ty, rows45, delta (3,lat,lon) or None, nofloor) -> (tag, ty, {name: member-mean map})."""
    tag, ty, rows, delta, nofloor = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP + ["GSL0"]}
        tas_keep, ys0, mon0 = [], None, None
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            if delta is not None:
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


def _zfilt(a: np.ndarray, sigma: float) -> np.ndarray:
    """Spatial gaussian smoothing of (n, lat, lon): nearest at the poles, wrap in longitude.

    Parameters
    ----------
    a : np.ndarray
        Array (n, lat, lon).
    sigma : float
        Spatial sigma in cells.

    Returns
    -------
    np.ndarray
        Smoothed array, same shape.
    """
    return gaussian_filter(a, sigma=(0, sigma, sigma), mode=("nearest", "nearest", "wrap"))


def aer_term(libs: dict, target: str, pool: list, tt: list, m: np.ndarray, mm: np.ndarray, Sm: np.ndarray,
             kappa: float) -> tuple[np.ndarray, dict]:
    """Pool-vs-target SO2 level term d (T,3,lat,lon) fitted on the pool scenarios only.

    Parameters
    ----------
    libs : dict
        Index libraries (analog.load_lib) of historical + training SSPs.
    target : str
        Target scenario.
    pool : list
        Pool scenarios in the stacking order of mt (positions j of tt rows address them).
    tt : list
        Analog table: per target year, 45 (scen, year, j).
    m, mm : np.ndarray
        Template mean level (T,3,lat,lon) and its sigma-20 smooth.
    Sm : np.ndarray
        (T,T) smoother.
    kappa : float
        Dose of the term (0 -> zeros).

    Returns
    -------
    tuple[np.ndarray, dict]
        d (T,3,lat,lon) float64 and diagnostics.
    """
    T = m.shape[0]
    if kappa == 0:
        return np.zeros_like(m), {"aer_kappa": 0.0}
    Zp = np.concatenate([_zfilt(so2_local(s), 3.0) for s in pool])  # (N,lat,lon), order of mt
    Zt = _zfilt(so2_local(target), 3.0)
    mu, sd = Zp.mean(0), Zp.std(0)
    ok = sd > 0
    sdd = np.where(ok, sd, 1.0)
    Zp = np.where(ok, (Zp - mu) / sdd, 0.0)
    Zt = np.where(ok, (Zt - mu) / sdd, 0.0)
    G_ = np.concatenate([smoothed_gmt(libs, s) for s in pool]).astype(np.float64)
    assert np.isfinite(G_).all() and len(G_) == Zp.shape[0]
    g = (G_ - G_.mean()) / G_.std()
    Y = np.concatenate([libs[s]["mean"][:, :3] for s in pool]).astype(np.float64)  # (N,3,lat,lon)
    assert Y.shape[0] == Zp.shape[0]
    N = len(g)
    one = np.ones_like(Zp)
    gb = np.broadcast_to(g[:, None, None], Zp.shape)
    X = np.stack([one, gb, gb * gb, Zp], -1)  # (N,lat,lon,4)
    A = np.einsum("tyxi,tyxj->yxij", X, X) + 1e-6 * np.eye(4)
    beta = np.empty((3,) + Zp.shape[1:])
    for k in range(3):
        b = np.einsum("tyxi,tyx->yxi", X, Y[:, k])
        beta[k] = np.linalg.solve(A, b[..., None])[..., 0][..., 3]
    del X, A, Y
    beta = _zfilt(beta, 2.0)
    Zbar = np.stack([Zp[[j for _, _, j in rows]].mean(0) for rows in tt])  # (T,lat,lon)
    d = kappa * beta[None] * (Zt - Zbar)[:, None]
    d = (Sm @ d.reshape(T, -1)).reshape(d.shape)
    clipped = float((np.abs(d) > AER_CLIP).mean())
    d = np.clip(d, -AER_CLIP, AER_CLIP)
    info = {"aer_kappa": kappa, "aer_n_pool_years": int(N), "aer_abs_mean_tas": float(np.abs(d[:, 0]).mean()),
            "aer_abs_max_tas": float(np.abs(d[:, 0]).max()), "aer_clipped_frac": clipped,
            "beta_abs_mean": float(np.abs(beta).mean())}
    if target in TRAIN_SSPS:  # PREMISE (flag only): land-mean level RMSE of tasmax vs the smoothed truth
        land = S.MASK >= 0
        tr = (Sm @ libs[target]["mean"][:, 1].astype(np.float64).reshape(T, -1)).reshape(T, *Zp.shape[1:])
        rb = float(np.sqrt(np.mean(((tr - mm[:, 1])[:, land]) ** 2)))
        ra = float(np.sqrt(np.mean(((tr - mm[:, 1] - d[:, 1])[:, land]) ** 2)))
        info.update(premise_rmse_tasmax_base=rb, premise_rmse_tasmax_aer=ra)
        print(f"PREMISE aer level-rmse tasmax base {rb:.4f} aer {ra:.4f} ({target}; {'better' if ra < rb else 'NOT better'})", flush=True)
    return d, info


def plan(target: str, basis: str, kappa: float = KAPPA):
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
    if basis == "s20":
        mm = (Sm @ m.reshape(T, -1)).reshape(m.shape)
        d_aer, aer_info = aer_term(libs, target, pool, tt, m, mm, Sm, kappa)
    elif False:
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
    delta = (mm - m + d_aer).astype(np.float32)
    fac = np.where(r > 0, np.clip(rr / np.where(r > 0, r, 1.0), *CLIP), 1.0).astype(np.float32)
    years = tg.index.to_numpy()
    info = {"target": target, "basis": basis, "sigma": SIG, "clip": CLIP, "qfloor": QFLOOR,
            "delta_abs_mean_tas": float(np.abs(delta[:, 0]).mean()), "delta_abs_max_tas": float(np.abs(delta[:, 0]).max()),
            "fac_abs_dev_mean": float(np.abs(fac - 1).mean()), "fac_clipped_frac": float(((fac <= CLIP[0]) | (fac >= CLIP[1])).mean())}
    info.update(aer_info)
    return libs, years, tt, tp, delta, fac, info


def run(target: str, basis: str, nw: int, only=None, nofloor=None, kappa: float = KAPPA) -> np.ndarray:
    OUT.mkdir(parents=True, exist_ok=True)
    assert basis == "s20", basis
    libs, years, tt, tp, delta, fac, info = plan(target, basis, kappa)
    print("PLAN", json.dumps(info), flush=True)
    sel = [t for t in range(len(years)) if only is None or int(years[t]) in only]
    nofloor = target in TRAIN_SSPS if nofloor is None else nofloor
    nch = 5
    tasks_p = [(target, int(years[t]), c, tp[t][c::nch], fac[t]) for t in sel for c in range(nch)]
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
    # pr: the pr pool and fac are unchanged by the AER term -> copy the 6 pr columns of the DFLS s20 prediction
    del tasks_p, psum, pcnt
    src_pr = OUT / f"pred_{target}_s20.npy"
    assert src_pr.exists(), src_pr
    ref = np.load(src_pr, mmap_mode="r")
    assert ref.shape == (86, 15, 192, 288)
    for t in sel:
        for k in PRI:
            c = INDEX_COLS.index(k)
            pred[t, c] = ref[t, c]
    assert np.isfinite(pred[sel][:, [INDEX_COLS.index(k) for k in PRI]]).all()
    if only is not None:
        return pred[sel]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{_stem(basis)}.npy", pred)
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
    (OUT / f"info_{target}_{_stem(basis)}.json").write_text(json.dumps(info, indent=1))
    print("wrote", OUT / f"pred_{target}_{_stem(basis)}.npy", flush=True)
    return pred


def loso(basis: str) -> None:
    a = [json.loads((OUT / f"info_{t}_{_stem(basis)}.json").read_text()) for t in ("ssp126", "ssp370")]
    x = np.mean([i["dfls_mean"] for i in a])
    x0 = np.mean([i["dfls_nofloor_mean"] for i in a])
    r = np.mean([i["raw_mean"] for i in a])
    lines = [f"EVAL dfls 2-holdout {x:.5f} (basis {basis}{SFX}; raw R1-lineage {r:.5f}; dfls with GSL unfloored {x0:.5f}; "
             f"126 {a[0]['dfls_mean']:.5f} 370 {a[1]['dfls_mean']:.5f})"]
    for c in INDEX_COLS:
        lines.append(f"EVAL-IDX {c} raw {np.mean([i['raw'][c] for i in a]):.5f} dfls {np.mean([i['dfls'][c] for i in a]):.5f}")
    b = [json.loads((OUT / f"info_{t}_s20.json").read_text()) for t in ("ssp126", "ssp370")]
    for c in TEMP:
        lines.append(f"AER-IDX {c} aer {np.mean([i['dfls'][c] for i in a]):.5f} dfls_s20 {np.mean([i['dfls'][c] for i in b]):.5f}")
    for i in a:
        if "premise_rmse_tasmax_base" in i:
            lines.append(f"PREMISE {i['target']} aer level-rmse tasmax base {i['premise_rmse_tasmax_base']:.4f} aer {i['premise_rmse_tasmax_aer']:.4f}")
    fired = x <= 0.09234
    lines.append(f"AER-FLAG {'FIRED' if fired else 'not fired'}: 2-holdout mean15 {x:.5f} vs DFLS s20 0.09234 (flag only)")
    txt = "\n".join(lines)
    print(txt, flush=True)
    with open(OUT / f"loso_{_stem(basis)}.txt", "w") as f:
        f.write(txt + "\n")


def write(basis: str) -> None:
    import hashlib
    import pandas as pd
    arr = np.load(OUT / f"pred_ssp245_{_stem(basis)}.npy")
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


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smoke":
        smoke(int(sys.argv[2]))
    elif mode == "run":
        only = [int(y) for y in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), only)
    elif mode == "loso":
        loso(sys.argv[2])
    elif mode == "write":
        write(sys.argv[2])
    elif mode == "check":
        nw = int(sys.argv[2])
        ref = np.load(OUT / "pred_ssp245_s20.npy")
        libs_ = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
        yrs = target_gmt(libs_, "ssp245", list(TRAIN_SSPS))[0].index.to_numpy()
        del libs_
        got = run("ssp245", "s20", nw, [2050, 2100], kappa=0.0)
        idx = [int(np.nonzero(yrs == y)[0][0]) for y in (2050, 2100)]
        cols = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
        d = float(np.nanmax(np.abs(got[:, cols] - ref[idx][:, cols])))
        print(f"CHECK DFLS_AER=0 ssp245 2050,2100 9 temperature columns max|d| vs pred_ssp245_s20.npy {d:.3e}", flush=True)
        if not (d == 0.0 and np.isfinite(got).all()):
            print("CHECK FAIL", flush=True)
            sys.exit(3)
        print("CHECK PASS", flush=True)
    else:
        raise SystemExit(__doc__)
