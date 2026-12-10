"""BT-wgpr: GMT-conditioned Markov-gamma daily precipitation weather generator (deep round 20261121).

Replaces the nearest-year pr template pool of R1 (splitpr K135) with a fitted stochastic generator.
Model per cell c and calendar month m, fitted on the daily pr of hist 1850-2014 plus the training SSPs
(the held-out SSP left out; all three SSPs for the ssp245 test):
  wet day       pr [mm/day] >= 1 (official CDD/CWD/SDII wet-day threshold; kg m-2 s-1 * 86400 as in
                indices_xclim._precip_da_mm_day)
  occurrence    first-order Markov chain, logit p01 and logit p11 linear in the forced GMT
                (training years: analog.smoothed_gmt; target years: analog.target_gmt, as R1)
  wet amounts   1 mm + gamma excess, log-mean linear in GMT, shape pooled over years (Minka MLE),
                lag-1 Gaussian copula between consecutive wet amounts (rho from log-excess pairs)
  dry days      uniform drizzle on [0, 2 c) with c the mean dry-day pr (kept below 1 mm)
Sufficient statistics are pooled over the 3x3 neighbourhood with cos-lat weights before fitting
(fitted-parameter pooling, host topic 759538). M=135 realizations per target year (member seeds 0..134),
on the test axis (2100 = 364 days, 4 Dec spin-up days prepended); the six pr indices come from the
official index functions and the prediction is their unweighted mean over realizations.

usage:
  python wgpr.py stats <nw>                         per-year sufficient statistics (all scenarios)
  python wgpr.py fit <target>                       parameters + gamma quantile tables
  python wgpr.py gen <target> <stride> <nw> [--smoke]  generate + official indices -> pr6 array
  python wgpr.py eval                               2-holdout stride-5 read vs splitpr K135 (T1 temperature)
  python wgpr.py compose                            duckdb: R1 parquet with the 6 pr columns from wgpr
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from common import DERIVED, INDEX_COLS, LIB, SCEN_FILES, SCEN_YEARS, THRESH_NC, WORK, I

OUT = DERIVED / "wgpr"
STATS = OUT / "stats"
TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
PR_NAMES = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
PR = [INDEX_COLS.index(c) for c in PR_NAMES]
M = 135
NS = 15  # n0 k01 n1 k11 N S L Ndry Sdry np sx sy sxx syy sxy
ZG = np.linspace(-5.5, 5.5, 221).astype(np.float32)
SPIN = 4
FIT_ROWS = 16
GEN_ROWS = 8
NLAT, NLON = 192, 288
R1_PARQUET = WORK / "submissions" / "climx_gslfloor_splitpr_k135.parquet"
SUB_OUT = WORK / "submissions" / "climx_gslfloor_wgpr_m135.parquet"


# ------------------------------------------------------------------ statistics
def _year_pr(scen: str, year: int) -> tuple[np.ndarray, np.ndarray]:
    """Daily pr of one stored year in mm/day (float32, official conversion) and its month per day."""
    for path in SCEN_FILES[scen]:
        ds = xr.open_dataset(path)
        yrs = ds["time"].dt.year.values
        sel = np.nonzero(yrs == year)[0]
        if len(sel):
            da = ds["pr"]
            if "forcing_scenario" in da.dims:
                da = da.isel(forcing_scenario=0)
            da = da.isel(time=slice(int(sel[0]), int(sel[-1]) + 1))
            mon = da["time"].dt.month.values
            arr = np.asarray(da.transpose("time", "lat", "lon").values, dtype=np.float32)
            ds.close()
            return arr * np.float32(I.KG_M2_S_TO_MM_DAY), mon
        ds.close()
    raise KeyError((scen, year))


def stats_task(task: tuple[str, int]) -> str:
    scen, year = task
    out = STATS / scen / f"{year}.npy"
    if out.exists():
        return f"skip {scen} {year}"
    try:
        t0 = time.time()
        mm, mon = _year_pr(scen, year)
        wet = mm >= np.float32(1.0)
        exc = np.where(wet, mm - np.float32(1.0), 0).astype(np.float32)
        lx = np.log(np.maximum(exc, np.float32(1e-3)))
        st = np.zeros((NS, 12, NLAT, NLON), np.float32)
        prev, cur = wet[:-1], wet[1:]
        for m in range(1, 13):
            d = mon == m
            dt = d[1:]
            p, c = prev[dt], cur[dt]
            st[0, m - 1] = (~p).sum(0)
            st[1, m - 1] = ((~p) & c).sum(0)
            st[2, m - 1] = p.sum(0)
            st[3, m - 1] = (p & c).sum(0)
            w = wet[d]
            st[4, m - 1] = w.sum(0)
            st[5, m - 1] = np.where(w, exc[d], 0).sum(0, dtype=np.float64)
            st[6, m - 1] = np.where(w, lx[d], 0).sum(0, dtype=np.float64)
            st[7, m - 1] = (~w).sum(0)
            st[8, m - 1] = np.where(~w, mm[d], 0).sum(0, dtype=np.float64)
            pair = p & c
            x, y = lx[:-1][dt], lx[1:][dt]
            st[9, m - 1] = pair.sum(0)
            st[10, m - 1] = np.where(pair, x, 0).sum(0, dtype=np.float64)
            st[11, m - 1] = np.where(pair, y, 0).sum(0, dtype=np.float64)
            st[12, m - 1] = np.where(pair, x * x, 0).sum(0, dtype=np.float64)
            st[13, m - 1] = np.where(pair, y * y, 0).sum(0, dtype=np.float64)
            st[14, m - 1] = np.where(pair, x * y, 0).sum(0, dtype=np.float64)
        assert np.isfinite(st).all()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, st)
        tmp.rename(out)
        return f"ok {scen} {year} {len(mon)}d {time.time() - t0:.1f}s"
    except Exception:
        return f"FAIL {scen} {year}\n{traceback.format_exc()}"


def run_stats(nw: int) -> None:
    tasks = [(s, y) for s in ["historical"] + TRAIN_SSPS for y in SCEN_YEARS[s]]
    fails = 0
    with Pool(nw) as p:
        for msg in p.imap_unordered(stats_task, tasks):
            print(msg, flush=True)
            fails += msg.startswith("FAIL")
    if fails:
        raise SystemExit(f"{fails} stats tasks failed")


# ------------------------------------------------------------------ GMT
def light_libs() -> dict:
    libs = {}
    for s in ["historical"] + TRAIN_SSPS:
        years = np.array(list(SCEN_YEARS[s]))
        libs[s] = {"years": years, "gmt": np.array([float(np.load(LIB / s / f"{y}.npz")["gmt"]) for y in years])}
    return libs


def pool_of(target: str) -> list[str]:
    return [s for s in TRAIN_SSPS if s != target]


def train_gmt(libs: dict, pool: list[str]) -> list[tuple[str, int, float]]:
    from analog import smoothed_gmt
    rows = []
    for s in ["historical"] + pool:
        for y, g in zip(libs[s]["years"], smoothed_gmt(libs, s)):
            rows.append((s, int(y), float(g)))
    return rows


# ------------------------------------------------------------------ fit
def _pool3x3(a: np.ndarray, lo: int, lat_w: np.ndarray, r0: int, r1: int) -> np.ndarray:
    """Pool rows r0:r1 over the 3x3 neighbourhood with cos-lat weights (lon periodic, lat truncated).

    Parameters
    ----------
    a : np.ndarray
        (..., h, NLON) block holding grid rows lo:lo+h (r0-1..r1 where they exist).
    lo : int
        First grid row held in `a`.
    lat_w, r0, r1
        cos(lat) weights of all rows; output rows.

    Returns
    -------
    np.ndarray
        (..., r1-r0, NLON) float64 pooled sums.
    """
    hi_all = lo + a.shape[-2]
    out = np.zeros(a.shape[:-2] + (r1 - r0, NLON), np.float64)
    for di in (-1, 0, 1):
        src_lo, src_hi = max(r0 + di, lo), min(r1 + di, hi_all)
        dst_lo = src_lo - (r0 + di)
        dst_hi = dst_lo + (src_hi - src_lo)
        blk = a[..., src_lo - lo:src_hi - lo, :].astype(np.float64) * lat_w[src_lo:src_hi, None]
        out[..., dst_lo:dst_hi, :] += blk + np.roll(blk, 1, axis=-1) + np.roll(blk, -1, axis=-1)
    return out


def _logit_fit(n: np.ndarray, k: np.ndarray, x: np.ndarray, iters: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Binomial logistic regression per cell, logit p = a + b x (x standardized), weak ridge prior.
    n, k: (Y, ...); x: (Y,). Returns a, b with shape n.shape[1:]."""
    shp = n.shape[1:]
    xr_ = x.reshape((-1,) + (1,) * len(shp))
    tot_n, tot_k = n.sum(0), k.sum(0)
    a0 = np.log((tot_k + 0.5) / (tot_n - tot_k + 0.5))
    a, b = a0.copy(), np.zeros(shp)
    lam = 1.0
    for _ in range(iters):
        eta = a + b * xr_
        p = 1.0 / (1.0 + np.exp(-eta))
        r = k - n * p
        w = n * p * (1 - p)
        g0 = r.sum(0) - lam * (a - a0)
        g1 = (r * xr_).sum(0) - lam * b
        h00 = w.sum(0) + lam
        h01 = (w * xr_).sum(0)
        h11 = (w * xr_ * xr_).sum(0) + lam
        det = h00 * h11 - h01 * h01
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        a = a + np.clip(da, -5, 5)
        b = b + np.clip(db, -5, 5)
    return a, b


def _gamma_fit(N: np.ndarray, S: np.ndarray, L: np.ndarray, x: np.ndarray, iters: int = 15):
    """Gamma excess amounts, log mu = a + b x, pooled shape (Minka). Returns a, b, shape."""
    shp = N.shape[1:]
    xr_ = x.reshape((-1,) + (1,) * len(shp))
    tN, tS = N.sum(0), S.sum(0)
    a0 = np.log(np.maximum(tS, 1e-6) / np.maximum(tN, 1e-6))
    a0 = np.where(tN > 0, a0, 0.0)
    a, b = a0.copy(), np.zeros(shp)
    lam = 1.0
    for _ in range(iters):
        mu = np.exp(np.clip(a + b * xr_, -20, 20))
        r = S / mu - N
        g0 = r.sum(0) - lam * (a - a0)
        g1 = (r * xr_).sum(0) - lam * b
        h00 = tN + lam
        h01 = (N * xr_).sum(0)
        h11 = (N * xr_ * xr_).sum(0) + lam
        det = h00 * h11 - h01 * h01
        a = a + np.clip((h11 * g0 - h01 * g1) / det, -3, 3)
        b = b + np.clip((h00 * g1 - h01 * g0) / det, -3, 3)
    lmu = np.clip(a + b * xr_, -20, 20)
    D = (N * lmu - L + S / np.exp(lmu) - N).sum(0) / np.maximum(tN, 1e-9)
    D = np.maximum(D, 1e-4)
    shape = (3 - D + np.sqrt((D - 3) ** 2 + 24 * D)) / (12 * D)
    shape = np.where(tN > 5, np.clip(shape, 0.2, 20.0), 1.0)
    return a, b, shape


def run_fit(target: str) -> None:
    from scipy.special import gammaincinv, ndtr
    libs = light_libs()
    pool = pool_of(target)
    rows = train_gmt(libs, pool)
    g = np.array([r[2] for r in rows])
    gbar, gsd = float(g.mean()), float(g.std())
    x = (g - gbar) / gsd
    mm = [np.load(STATS / s / f"{y}.npy", mmap_mode="r") for s, y, _ in rows]
    lat = xr.open_dataset(THRESH_NC)["lat"].values
    lat_w = np.cos(np.deg2rad(lat))
    names = ["a01", "b01", "a11", "b11", "ag", "bg", "shape", "rho", "cdry"]
    par = np.zeros((len(names), 12, NLAT, NLON), np.float32)
    qtab = np.lib.format.open_memmap(OUT / f"qtab_{target}.tmp.npy", mode="w+", dtype=np.float32,
                                     shape=(12, NLAT, NLON, len(ZG)))
    u = ndtr(ZG.astype(np.float64))
    for r0 in range(0, NLAT, FIT_ROWS):
        t0 = time.time()
        r1 = min(r0 + FIT_ROWS, NLAT)
        lo, hi = max(r0 - 1, 0), min(r1 + 1, NLAT)
        raw = np.stack([np.asarray(a[:, :, lo:hi, :]) for a in mm])  # (Y, NS, 12, h, NLON)
        st = _pool3x3(raw, lo, lat_w, r0, r1)  # (Y, NS, 12, nb, NLON) float64
        del raw
        a01, b01 = _logit_fit(st[:, 0], st[:, 1], x)
        a11, b11 = _logit_fit(st[:, 2], st[:, 3], x)
        ag, bg, shape = _gamma_fit(st[:, 4], st[:, 5], st[:, 6], x)
        tot = st.sum(0)
        npair = tot[9]
        mx, my = tot[10] / np.maximum(npair, 1), tot[11] / np.maximum(npair, 1)
        vx = tot[12] / np.maximum(npair, 1) - mx * mx
        vy = tot[13] / np.maximum(npair, 1) - my * my
        cxy = tot[14] / np.maximum(npair, 1) - mx * my
        rho = np.where(npair >= 20, cxy / np.sqrt(np.maximum(vx * vy, 1e-12)), 0.0)
        rho = np.clip(np.nan_to_num(rho), 0.0, 0.9)
        cdry = np.clip(tot[8] / np.maximum(tot[7], 1), 0.0, 0.4995)
        for i, v in enumerate([a01, b01, a11, b11, ag, bg, shape, rho, cdry]):
            par[i, :, r0:r1] = v
        qtab[:, r0:r1] = gammaincinv(shape[..., None], u).astype(np.float32)
        print(f"fit {target} rows {r0}-{r1} {time.time() - t0:.1f}s shape med {np.median(shape):.2f} "
              f"rho med {np.median(rho):.2f} b01 med {np.median(b01):.3f}", flush=True)
    assert np.isfinite(par).all() and np.isfinite(qtab).all()
    qtab.flush()
    del qtab
    (OUT / f"qtab_{target}.tmp.npy").rename(OUT / f"qtab_{target}.npy")
    np.savez(OUT / f"params_{target}.npz", par=par, names=np.array(names), gbar=gbar, gsd=gsd,
             pool=np.array(["historical"] + pool))
    print("wrote", OUT / f"params_{target}.npz", "gbar", gbar, "gsd", gsd, "years", len(rows))


# ------------------------------------------------------------------ generate
_G: dict = {}


def _template_time(nd: int) -> tuple[np.ndarray, int, dict]:
    """Time coordinate (SPIN Dec days + target-year days) copied from the organiser ssp126 file."""
    ty = 2100 if nd == 364 else 2050
    ds = xr.open_dataset(SCEN_FILES["ssp126"][0])
    yrs = ds["time"].dt.year.values
    sel = np.nonzero(yrs == ty)[0]
    assert len(sel) == nd, (ty, len(sel), nd)
    t = ds["time"].values[int(sel[0]) - SPIN:int(sel[-1]) + 1]
    attrs = dict(ds["pr"].attrs)
    ds.close()
    return t, ty, attrs


def _ginit(target: str) -> None:
    z = np.load(OUT / f"params_{target}.npz")
    _G["par"] = z["par"]
    _G["gbar"], _G["gsd"] = float(z["gbar"]), float(z["gsd"])
    _G["qtab"] = np.load(OUT / f"qtab_{target}.npy", mmap_mode="r")
    th = xr.open_dataset(THRESH_NC)["pr_p95"].load()
    _G["th"] = th
    _G["lat"], _G["lon"] = th["lat"].values, th["lon"].values
    _G["tpl"] = {nd: _template_time(nd) for nd in (364, 365)}


def simulate(par: np.ndarray, qtab: np.ndarray, gx: float, months: np.ndarray, year: int, band: int) -> np.ndarray:
    """par (9, 12, nb, NLON), qtab (12, nb, NLON, NZ); months per day (SPIN+nd). -> mm/day (T, M, nb, NLON)."""
    nb = par.shape[2]
    C = nb * NLON
    P = par.reshape(par.shape[0], 12, C).astype(np.float64)
    p01 = 1 / (1 + np.exp(-(P[0] + P[1] * gx)))
    p11 = 1 / (1 + np.exp(-(P[2] + P[3] * gx)))
    mu = np.exp(np.clip(P[4] + P[5] * gx, -20, 20))
    theta = (mu / P[6]).astype(np.float32)
    rho = P[7].astype(np.float32)
    srho = np.sqrt(1 - rho * rho).astype(np.float32)
    cd2 = (2 * P[8]).astype(np.float32)
    Q = np.ascontiguousarray(qtab.reshape(12, C, len(ZG)))
    T = len(months)
    rngs = [np.random.default_rng(np.random.SeedSequence([m, year, band])) for m in range(M)]
    U = np.stack([r.random((T, 2, C), dtype=np.float32) for r in rngs], axis=1)  # (T, M, 2, C)
    E = np.stack([r.standard_normal((T, C), dtype=np.float32) for r in rngs], axis=1)  # (T, M, C)
    m0 = months[0] - 1
    pi = p01[m0] / (1 - p11[m0] + p01[m0])
    state = rngs[0].random((M, C)) < pi  # stationary start (member 0 stream after its draws)
    zprev = np.zeros((M, C), np.float32)
    out = np.empty((T, M, C), np.float32)
    cidx = np.arange(C)
    dz = float(ZG[1] - ZG[0])
    for t in range(T):
        mi = months[t] - 1
        pw = np.where(state, p11[mi], p01[mi]).astype(np.float32)
        wet = U[t, :, 0] < pw
        z = np.where(state, rho[mi] * zprev + srho[mi] * E[t], E[t])
        z = np.clip(z, ZG[0], ZG[-1] - 1e-4)
        f = (z - ZG[0]) / dz
        j = f.astype(np.int64)
        w = (f - j).astype(np.float32)
        q = Q[mi][cidx, j] * (1 - w) + Q[mi][cidx, j + 1] * w
        amt = np.float32(1.0) + theta[mi] * q
        out[t] = np.where(wet, amt, U[t, :, 1] * cd2[mi])
        zprev = np.where(wet, z, 0).astype(np.float32)
        state = wet
    return out.reshape(T, M, nb, NLON)


def gen_task(task: tuple[int, int, float]) -> tuple[tuple, np.ndarray | str]:
    year, band, gval = task
    try:
        t0 = time.time()
        nd = 364 if year == 2100 else 365
        tcoord, ty, attrs = _G["tpl"][nd]
        r0, r1 = band * GEN_ROWS, min((band + 1) * GEN_ROWS, NLAT)
        months = np.array([d.month for d in tcoord])
        gx = (gval - _G["gbar"]) / _G["gsd"]
        mm = simulate(_G["par"][:, :, r0:r1], np.asarray(_G["qtab"][:, r0:r1]), gx, months, year, band)
        assert np.isfinite(mm).all()
        a = dict(attrs)
        a["units"] = "mm/day"
        da = xr.DataArray(mm, dims=("time", "member", "lat", "lon"),
                          coords={"time": tcoord, "member": np.arange(M), "lat": _G["lat"][r0:r1],
                                  "lon": _G["lon"]}, attrs=a, name="pr")
        ds = xr.Dataset({"pr": da})
        token = xr.Dataset()
        key = I._baseline_source_key(token)
        thb = _G["th"].isel(lat=slice(r0, r1))
        I._PERCENTILE_CACHE[(key, "pr", 95.0, I.DEFAULT_BASE_PERIOD, 5)] = thb
        res = []
        for name in PR_NAMES:
            func = I.SELECTED_INDICES[name]
            kw = {"historical_data_path": token} if name == "R95p" else {}
            v = func(ds, **kw)
            if name == "Rx5day":
                v = v.resample(time="YS").max()
            sel = np.nonzero(v["time"].dt.year.values == ty)[0]
            assert len(sel) == 1, (name, v["time"].dt.year.values)
            v = v.isel(time=int(sel[0])).transpose("member", "lat", "lon").values.astype(np.float64)
            res.append(v.mean(axis=0))
        I._PERCENTILE_CACHE.pop((key, "pr", 95.0, I.DEFAULT_BASE_PERIOD, 5), None)
        arr = np.stack(res).astype(np.float32)
        assert arr.shape == (6, r1 - r0, NLON) and np.isfinite(arr).all()
        print(f"ok {year} band {band} {time.time() - t0:.1f}s", flush=True)
        return task, arr
    except Exception:
        return task, traceback.format_exc()


def target_years(target: str) -> pd.Series:
    from analog import target_gmt
    libs = light_libs()
    tg, _ = target_gmt(libs, target, pool_of(target))
    return tg


def run_gen(target: str, stride: int, nw: int, smoke: bool = False) -> None:
    tg = target_years(target)
    years = [int(y) for y in tg.index.to_numpy()]
    sel = [y for y in years if (y - years[0]) % stride == 0 or y == 2100]
    nbands = (NLAT + GEN_ROWS - 1) // GEN_ROWS
    tasks = [(y, b, float(tg.loc[y])) for y in sel for b in range(nbands)]
    if smoke:
        tasks = [(2100, 12, float(tg.loc[2100])), (sel[0], 12, float(tg.loc[sel[0]]))]
    outp = OUT / f"pr6_{target}_s{stride}.npy"
    part = OUT / f"pr6_{target}_s{stride}.partial"
    part.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (part / f"{t[0]}_{t[1]}.npy").exists()]
    print(f"gen {target} stride {stride}: {len(sel)} years x {nbands} bands, {len(todo)} tasks to run", flush=True)
    if smoke:
        _ginit(target)
        for t in tasks:
            task, res = gen_task(t)
            if isinstance(res, str):
                raise RuntimeError(res)
            print("smoke", task[:2], res.shape, [float(np.nanmean(r)) for r in res])
        return
    with Pool(nw, initializer=_ginit, initargs=(target,)) as p:
        for task, res in p.imap_unordered(gen_task, todo):
            if isinstance(res, str):
                raise RuntimeError(f"task {task[:2]} failed:\n{res}")
            np.save(part / f"{task[0]}_{task[1]}.npy", res)
    arr = np.empty((len(sel), 6, NLAT, NLON), np.float32)
    for i, y in enumerate(sel):
        for b in range(nbands):
            arr[i, :, b * GEN_ROWS:min((b + 1) * GEN_ROWS, NLAT)] = np.load(part / f"{y}_{b}.npy")
    assert np.isfinite(arr).all()
    np.save(outp, arr)
    (OUT / f"years_{target}_s{stride}.json").write_text(json.dumps(sel))
    print("wrote", outp, arr.shape)


# ------------------------------------------------------------------ eval / compose
def run_eval() -> None:
    import scoring as S
    from analog import load_lib
    res = {}
    for target in ["ssp126", "ssp370"]:
        sel = json.loads((OUT / f"years_{target}_s5.json").read_text())
        pr6 = np.load(OUT / f"pr6_{target}_s5.npy")
        years = list(SCEN_YEARS[target])
        ii = [years.index(y) for y in sel]
        gt = load_lib(target)["idx"][ii]
        t1 = np.load(DERIVED / "taxis" / f"pred_{target}_taxis_k45.npy")[ii]
        sp = np.load(DERIVED / "splitpr" / f"pred_{target}_splitpr_k135.npy")[ii]
        wg = t1.copy()
        wg[:, PR] = pr6
        r = {}
        for lab, pred in [("t1", t1), ("splitpr_k135", sp), ("wgpr", wg)]:
            pi = S.per_index_scores(gt, pred)
            r[lab] = {"mean15": float(np.nanmean(list(pi.values()))),
                      "pr6": float(np.nanmean([pi[c] for c in PR_NAMES])),
                      "per_pr": {c: pi[c] for c in PR_NAMES}}
        res[target] = r
        print(target, json.dumps({k: (v["mean15"], v["pr6"]) for k, v in r.items()}))
    two = {lab: float(np.mean([res[t][lab]["mean15"] for t in res])) for lab in ["t1", "splitpr_k135", "wgpr"]}
    res["two_holdout_mean15"] = two
    res["falsified"] = bool(two["wgpr"] <= 0.08688)
    (OUT / "eval.json").write_text(json.dumps(res, indent=1))
    line = ("2-holdout stride-5 mean15 wgpr %.5f vs splitpr K135 %.5f (same years) and T1 %.5f; "
            "ssp126 %.5f/%.5f ssp370 %.5f/%.5f (wgpr/splitpr); pr6 2-holdout wgpr %.5f splitpr %.5f; falsified=%s"
            % (two["wgpr"], two["splitpr_k135"], two["t1"],
               res["ssp126"]["wgpr"]["mean15"], res["ssp126"]["splitpr_k135"]["mean15"],
               res["ssp370"]["wgpr"]["mean15"], res["ssp370"]["splitpr_k135"]["mean15"],
               np.mean([res[t]["wgpr"]["pr6"] for t in ("ssp126", "ssp370")]),
               np.mean([res[t]["splitpr_k135"]["pr6"] for t in ("ssp126", "ssp370")]), res["falsified"]))
    (OUT / "summary.txt").write_text("EVAL " + line + "\n")
    print("EVAL", line)


DUCKDB = Path.home() / ".local" / "bin" / "duckdb"


def _duck(sql: str) -> list[list[str]]:
    """Run SQL in the duckdb CLI (not in the climx env); returns CSV rows without the header."""
    import subprocess
    r = subprocess.run([str(DUCKDB), "-csv", "-noheader", "-c", sql], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"duckdb rc={r.returncode}: {r.stderr}")
    return [ln.split(",") for ln in r.stdout.strip().splitlines() if ln]


def run_compose() -> None:
    """R1 parquet with its 6 pr columns replaced by wgpr (duckdb join on row_id); checks mismatch 0 and the
    9 GSL/temperature columns byte-equal (IS DISTINCT FROM count 0)."""
    import scoring as S
    pr6 = np.load(OUT / "pr6_ssp245_s1.npy")
    assert pr6.shape == (86, 6, NLAT, NLON) and np.isfinite(pr6).all()
    full = np.zeros((86, 15, NLAT, NLON), np.float32)
    full[:, PR] = pr6
    df = S.to_frame(full)[["row_id"] + PR_NAMES]
    wpq = OUT / "wgpr_pr6_ssp245.parquet"
    df.to_parquet(wpq, index=False)
    del df, full
    r1 = f"read_parquet('{R1_PARQUET}')"
    cols = [r[0] for r in _duck(f"SELECT column_name FROM (DESCRIBE SELECT * FROM {r1})")]
    assert cols[0] == "row_id" and set(PR_NAMES) <= set(cols), cols
    sel = ", ".join(f'w."{c}"' if c in PR_NAMES else f'r."{c}"' for c in cols)
    tmp = OUT / "climx_gslfloor_wgpr_m135.parquet"
    _duck(f"COPY (SELECT {sel} FROM {r1} r JOIN read_parquet('{wpq}') w USING (row_id) ORDER BY row_id) "
          f"TO '{tmp}' (FORMAT PARQUET)")
    nt = f"read_parquet('{tmp}')"
    keep = [c for c in cols if c != "row_id" and c not in PR_NAMES]
    ck = " OR ".join(f'r."{c}" IS DISTINCT FROM n."{c}"' for c in keep)
    cp = " OR ".join(f'r."{c}" IS DISTINCT FROM n."{c}"' for c in PR_NAMES)
    q = (f"SELECT (SELECT count(*) FROM {r1}), (SELECT count(*) FROM {nt}), "
         f"(SELECT count(*) FROM {r1} r FULL OUTER JOIN {nt} n ON r.row_id = n.row_id "
         f"WHERE r.row_id IS NULL OR n.row_id IS NULL), "
         f"(SELECT count(*) FROM {r1} r JOIN {nt} n USING (row_id) WHERE {ck}), "
         f"(SELECT count(*) FROM {r1} r JOIN {nt} n USING (row_id) WHERE {cp})")
    nr1, nn, mism, diff, prd = (int(v) for v in _duck(q)[0])
    info = {"rows_r1": nr1, "rows_new": nn, "row_id_mismatch": mism, "kept_cols": keep,
            "kept_cols_rows_differing": diff, "pr_rows_differing": prd, "columns": cols}
    (OUT / "compose.json").write_text(json.dumps(info, indent=1))
    print("COMPOSE", json.dumps(info))
    assert nr1 == nn == 4_755_456 and mism == 0 and diff == 0 and len(keep) == 9, info
    print("wrote", tmp)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    if a[0] == "stats":
        run_stats(int(a[1]))
    elif a[0] == "fit":
        run_fit(a[1])
    elif a[0] == "gen":
        run_gen(a[1], int(a[2]), int(a[3]), smoke="--smoke" in a)
    elif a[0] == "eval":
        run_eval()
    elif a[0] == "compose":
        run_compose()
    else:
        sys.exit(__doc__)
