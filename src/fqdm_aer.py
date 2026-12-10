"""Aerosol-aware forced quantile-delta mapping (BT-fqdm-aer); extends fqdm.py without editing it.

Fit (training data only): per cell x month x quantile, Q = a + b*g + c*s over hist 1850-2014 plus the
training SSPs, g = 21-yr smoothed GMT, s = 21-yr smoothed annual SO2 emission at the cell after a
Gaussian spatial smoothing (sigma 15 deg, periodic in lon) of the organiser's spatial SO2 forcing.
Ridge penalty on c only: c-normal-equation term Sss*(1+lam). lam is chosen by leave-one-SSP-out
inside the training pool (never the holdout) on per-cell annual-mean tasmax bias RMSE. b and c are
pooled over 3x3 cells (fitted-parameter smoothing, topic 759538). pr as fqdm.py (log wet-day amounts;
wet-day fraction linear in g and s).

Run (inference): as fqdm.py (M nearest-GMT templates from the training SSPs); a template day of rank
q* is shifted by b(q*)(g(y)-g_tmpl) + c(q*)(s(y)-s_tmpl); s(y) of the target comes from the target
scenario's forcing (an input). Indices per realization, unweighted mean.

Usage:
  python fqdm_aer.py so2
  python fqdm_aer.py premise <ssp126|ssp370>
  python fqdm_aer.py fit <test|ssp126|ssp370> [n_workers]
  python fqdm_aer.py run <test|ssp126|ssp370> <M> <stride> [n_workers]
  python fqdm_aer.py eval <ssp126|ssp370> <M> <stride>
  python fqdm_aer.py smoke x
"""
from __future__ import annotations
import os

import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import fqdm as F
import scoring as S
from analog import SMOOTH, TRAIN_SSPS, analog_predict, load_lib, smoothed_gmt, target_gmt
from common import FULL, PFX, SCEN_FILES, SCEN_YEARS, OfficialIndexer, annual_index_maps, open_daily
from index_lib import _year_slice

FA = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/fqdm_aer")
SO2 = FA / "so2_s.npz"
SIGMA_DEG = 15.0
LAMS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, np.inf]
NQ, C, NLAT, NLON, QGRID = F.NQ, F.C, F.NLAT, F.NLON, F.QGRID
_S: dict = {}


# ---------------------------------------------------------------- SO2 predictor
def _annual_so2(da) -> np.ndarray:
    """(years, lat, lon) annual-mean SO2 from a monthly (time_month, lat, lon) field."""
    a = da.transpose("time_month", "lat", "lon").values.astype(np.float64)
    return a.reshape(-1, 12, NLAT, NLON).mean(axis=1)


def build_so2() -> Path:
    """Gaussian-smoothed (space) + 21-yr smoothed (time) SO2 per scenario, scaled by one global constant."""
    import xarray as xr
    from scipy.ndimage import gaussian_filter

    hds = xr.open_dataset(SCEN_FILES["historical"][0])
    yh = hds["time_month"].dt.year.values[::12]
    hist = _annual_so2(hds["SO2"].isel(forcing_scenario=0))
    hist = hist[(yh >= 1850) & (yh <= 2014)]
    assert hist.shape[0] == 165, hist.shape
    ds = xr.open_dataset(FULL / f"{PFX}forcings_all.nc")
    raw = {"historical": hist}
    for s in ds["forcing_scenario"].values:
        raw[str(s)] = _annual_so2(ds["SO2"].sel(forcing_scenario=s))
        assert raw[str(s)].shape[0] == 86, raw[str(s)].shape
    lat = hds["lat"].values
    sig = (SIGMA_DEG / float(np.diff(lat).mean()), SIGMA_DEG / 1.25)
    sp = {k: np.stack([gaussian_filter(f, sig, mode=("nearest", "wrap")) for f in v]) for k, v in raw.items()}
    out = {}
    for k, v in sp.items():
        rec = v if k == "historical" else np.concatenate([sp["historical"], v])
        sm = pd.DataFrame(rec.reshape(rec.shape[0], -1)).rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
        out[k] = sm if k == "historical" else sm[-86:]
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (NLAT, NLON)).ravel()
    h = out["historical"]
    scale = float(np.sqrt((w[None] * (h - h.mean(axis=0)) ** 2).sum() / (w.sum() * h.shape[0])))
    FA.mkdir(parents=True, exist_ok=True)
    np.savez(SO2, scale=scale, **{k: (v / scale).astype(np.float32) for k, v in out.items()})
    print(f"wrote {SO2} scale={scale:.4g} " + " ".join(f"{k}:{v.shape}" for k, v in out.items()), flush=True)
    return SO2


def so2() -> dict:
    if not SO2.exists():
        build_so2()
    z = np.load(SO2)
    return {k: z[k].astype(np.float64) for k in z.files if k != "scale"}


def s_of(sd: dict, scen: str, year: int) -> np.ndarray:
    base = 1850 if scen == "historical" else 2015
    return sd[scen][year - base]


# ---------------------------------------------------------------- ridge solve
def ridge_bc(sgg, sgs, sss, sgy, ssy, lam):
    """Centred 2-predictor solve with ridge lam*Sss on c only. Shapes broadcast; returns (b, c)."""
    if not np.isfinite(lam):
        return sgy / np.where(sgg > 0, sgg, np.inf), np.zeros_like(ssy)
    s2 = sss * (1.0 + lam)
    det = sgg * s2 - sgs ** 2
    det = np.where(det > 1e-12 * np.maximum(sgg * s2, 1e-300), det, np.inf)
    return (sgy * s2 - sgs * ssy) / det, (sgg * ssy - sgs * sgy) / det


def _annual_fit(y: np.ndarray, g: np.ndarray, s: np.ndarray, lam: float):
    """Per-cell fit of y (N, lat, lon) on g (N,) and s (N, C); pooled 3x3. Returns (ybar, gbar, sbar, b, c)."""
    n = y.shape[0]
    yf = y.reshape(n, -1)
    yb, gb, sb = yf.mean(axis=0), g.mean(), s.mean(axis=0)
    yc, gc, sc = yf - yb, g - gb, s - sb
    b, c = ridge_bc((gc ** 2).sum(), gc @ sc, (sc ** 2).sum(axis=0), gc @ yc, (sc * yc).sum(axis=0), lam)
    b = F._box3(b.reshape(NLAT, NLON)).ravel()
    c = F._box3(c.reshape(NLAT, NLON)).ravel()
    return yb, gb, sb, b, c


def _bias_rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    w = np.broadcast_to(np.cos(np.deg2rad(S.LATS))[:, None], truth.shape[1:])
    bias = (pred - truth).mean(axis=0)
    return float(np.sqrt((w * bias ** 2).sum() / w.sum()))


def _pool(libs, sd, scens):
    g = np.concatenate([smoothed_gmt(libs, s) for s in scens])
    s = np.concatenate([sd[x] for x in scens])
    y = np.concatenate([libs[x]["mean"][:, 1] for x in scens]).astype(np.float64)
    return y, g, s


def choose_lam(libs: dict, sd: dict, train: list[str]) -> tuple[float, dict]:
    """Leave-one-SSP-out inside the training pool on annual-mean tasmax bias RMSE."""
    tab = {}
    for lam in LAMS:
        errs = []
        for f in train:
            y, g, s = _pool(libs, sd, ["historical"] + [x for x in train if x != f])
            yb, gb, sb, b, c = _annual_fit(y, g, s, lam)
            gf = smoothed_gmt(libs, f)
            p = yb[None] + b[None] * (gf - gb)[:, None] + c[None] * (sd[f] - sb[None])
            errs.append(_bias_rmse(p.reshape(-1, NLAT, NLON), libs[f]["mean"][:, 1].astype(np.float64)))
        tab[str(lam)] = float(np.mean(errs))
        print(f"loso train={train} lam={lam} rmse={tab[str(lam)]:.4f} folds={[round(e, 4) for e in errs]}", flush=True)
    best = min(LAMS, key=lambda l: tab[str(l)])
    return float(best), tab


def premise(holdout: str) -> dict:
    """Area-weighted per-cell bias RMSE of annual-mean tasmax 2015-2100: GMT+aer vs GMT-only regression."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    sd = so2()
    tg, _ = target_gmt(libs, holdout, train)
    truth = libs[holdout]["mean"][:, 1].astype(np.float64)
    lam, tab = choose_lam(libs, sd, train)
    y, g, s = _pool(libs, sd, ["historical"] + train)
    res = {"holdout": holdout, "lam_loso": lam, "loso": tab}
    for name, l in [("gmt_only", np.inf), ("gmt_aer", lam)]:
        yb, gb, sb, b, c = _annual_fit(y, g, s, l)
        p = yb[None] + b[None] * (tg.to_numpy() - gb)[:, None] + c[None] * (sd[holdout] - sb[None])
        res[name] = _bias_rmse(p.reshape(-1, NLAT, NLON), truth)
    res["premise_holds"] = bool(res["gmt_aer"] < res["gmt_only"])
    FA.mkdir(parents=True, exist_ok=True)
    (FA / f"premise_{holdout}.json").write_text(json.dumps(res, indent=1))
    print("PREMISE", holdout, f"gmt_only={res['gmt_only']:.4f} gmt_aer={res['gmt_aer']:.4f} lam={lam} holds={res['premise_holds']}", flush=True)
    return res


# ---------------------------------------------------------------- daily quantile fit
def _fit_chunk(chunk: list) -> dict:
    sd = so2()
    z3 = lambda: np.zeros((4, 12, NQ, C))  # noqa: E731
    z2 = lambda: np.zeros((4, 12, C))  # noqa: E731
    acc = {"sy": z3(), "sgy": z3(), "ssy": z3(), "n": z2(), "sg": z2(), "ss": z2(), "sgg": z2(),
           "sgs": z2(), "sss": z2(), "fy": np.zeros((12, C)), "fgy": np.zeros((12, C)), "fsy": np.zeros((12, C)),
           "fn": 0.0, "fg": 0.0, "fgg": 0.0, "fs": np.zeros(C), "fgs": np.zeros(C), "fss": np.zeros(C)}
    srcs: dict = {}
    for scen, year, g in chunk:
        t0 = time.time()
        sv = s_of(sd, scen, year)
        if scen not in srcs:
            srcs[scen] = open_daily(scen)
        ds = srcs[scen].year(year, 0)
        mon = ds["time"].dt.month.values
        thr = F._wet_thr(str(ds["pr"].attrs.get("units", "kg m-2 s-1")))
        for k, v in enumerate(F.TVARS + ["pr"]):
            arr = ds[v].transpose("time", "lat", "lon").values.reshape(len(mon), C)
            for m in range(12):
                x = arr[mon == m + 1].astype(np.float64)
                if v != "pr":
                    q = F._qsorted(np.sort(x, axis=0), np.full(C, x.shape[0]))
                    ok = np.ones(C)
                else:
                    wet = x >= thr
                    nw = wet.sum(axis=0)
                    q = F._qsorted(np.sort(np.where(wet, np.log(np.maximum(x, thr)), np.nan), axis=0), nw)
                    ok = (nw >= F.MIN_WET).astype(np.float64)
                    f = nw / x.shape[0]
                    acc["fy"][m] += f
                    acc["fgy"][m] += g * f
                    acc["fsy"][m] += sv * f
                    q = np.where(ok[None] > 0, q, 0.0)
                qo = q * ok[None]
                acc["sy"][k, m] += qo
                acc["sgy"][k, m] += g * qo
                acc["ssy"][k, m] += sv[None] * qo
                acc["n"][k, m] += ok
                acc["sg"][k, m] += g * ok
                acc["ss"][k, m] += sv * ok
                acc["sgg"][k, m] += g * g * ok
                acc["sgs"][k, m] += g * sv * ok
                acc["sss"][k, m] += sv * sv * ok
        acc["fn"] += 1.0
        acc["fg"] += g
        acc["fgg"] += g * g
        acc["fs"] += sv
        acc["fgs"] += g * sv
        acc["fss"] += sv * sv
        print(f"fit {scen} {year} g={g:.3f} {time.time() - t0:.1f}s", flush=True)
    return acc


def fit(target: str, nw: int) -> Path:
    tag, _, train = F._setup(target)
    out = FA / f"fit_{tag}.npz"
    lam = json.loads((FA / f"lam_{tag}.json").read_text())["lam"] if (FA / f"lam_{tag}.json").exists() else None
    if lam is None:
        libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
        lam, tab = choose_lam(libs, so2(), train)
        (FA / f"lam_{tag}.json").write_text(json.dumps({"lam": lam, "train": train, "loso": tab}))
        del libs
    so2()
    libs = F._light_libs()
    items = F._levels(libs, ["historical"] + train)
    chunks = [items[i::nw] for i in range(nw)]
    tot = None
    with Pool(nw) as pool:
        for acc in pool.imap_unordered(_fit_chunk, chunks):
            if tot is None:
                tot = acc
            else:
                for key in tot:
                    tot[key] += acc[key]
    n = np.maximum(tot["n"], 1.0)
    cgg = tot["sgg"] - tot["sg"] ** 2 / n
    cgs = tot["sgs"] - tot["sg"] * tot["ss"] / n
    css = tot["sss"] - tot["ss"] ** 2 / n
    cgy = tot["sgy"] - tot["sg"][:, :, None] * tot["sy"] / n[:, :, None]
    csy = tot["ssy"] - tot["ss"][:, :, None] * tot["sy"] / n[:, :, None]
    b, c = ridge_bc(cgg[:, :, None], cgs[:, :, None], css[:, :, None], cgy, csy, lam)
    bad = (tot["n"][3] < F.MIN_YEARS)[:, None]
    b[3] = np.where(bad, 0.0, b[3])
    c[3] = np.where(bad, 0.0, c[3])
    b[~np.isfinite(b)] = 0.0
    c[~np.isfinite(c)] = 0.0
    fn = tot["fn"]
    fgg = tot["fgg"] - tot["fg"] ** 2 / fn
    fgs = tot["fgs"] - tot["fg"] * tot["fs"] / fn
    fss = tot["fss"] - tot["fs"] ** 2 / fn
    fgy = tot["fgy"] - tot["fg"] * tot["fy"] / fn
    fsy = tot["fsy"] - tot["fs"][None] * tot["fy"] / fn
    bf, cf = ridge_bc(fgg, fgs[None], fss[None], fgy, fsy, lam)
    bf[~np.isfinite(bf)] = 0.0
    cf[~np.isfinite(cf)] = 0.0
    b = F._box3(b.reshape(4, 12, NQ, NLAT, NLON)).astype(np.float32)
    c = F._box3(c.reshape(4, 12, NQ, NLAT, NLON)).astype(np.float32)
    bf = F._box3(bf.reshape(12, NLAT, NLON)).astype(np.float32)
    cf = F._box3(cf.reshape(12, NLAT, NLON)).astype(np.float32)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, b=b, c=c, bf=bf, cf=cf, lam=lam, qgrid=QGRID, train=np.array(["historical"] + train), n_years=len(items))
    tmp.rename(out)
    print(f"wrote {out} lam={lam} years={len(items)} b(tasmax,jul,q50)={float(b[1, 6, 10].mean()):.3f} "
          f"c(tasmax,jul,q50) mean={float(c[1, 6, 10].mean()):.4f} absmax={float(np.abs(c[1, 6, 10]).max()):.4f}", flush=True)
    return out


# ---------------------------------------------------------------- mapping
def map_year(ds, py: int, dg: float, dsv: np.ndarray, b, c, bf, cf):
    """fqdm.map_year with the extra per-cell aerosol term c(q*) * (s(y) - s_tmpl)."""
    yr = ds["time"].dt.year.values
    mon = ds["time"].dt.month.values
    cur = yr == py
    q50 = int(np.nonzero(QGRID == 50.0)[0][0])
    thr = F._wet_thr(str(ds["pr"].attrs.get("units", "kg m-2 s-1")))
    for k, v in enumerate(F.TVARS + ["pr"]):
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
            r = F._rank(x)
            if v != "pr":
                qs = r / max(n - 1, 1) * 100.0
                arr[sel] = x + F._slope_at(b[k, m], qs) * dg + F._slope_at(c[k, m], qs) * dsv[None]
                continue
            wet = x >= thr
            nwet = wet.sum(axis=0)
            rw = r - (n - nwet)[None]
            qs = np.where(nwet[None] > 1, rw / np.maximum(nwet - 1, 1)[None] * 100.0, 50.0)
            fac = np.exp(F._slope_at(b[k, m], qs) * dg + F._slope_at(c[k, m], qs) * dsv[None])
            y = np.where(wet, np.maximum(x * fac, thr), x)
            dn = np.clip(np.rint(n * (bf[m] * dg + cf[m] * dsv)).astype(np.int64), -nwet, n - nwet)
            drop = wet & (rw < -dn[None])
            add = (~wet) & (r >= (n - nwet - dn)[None]) & (dn[None] > 0)
            y = np.where(drop, 0.0, y)
            y = np.where(add, thr, y)
            arr[sel] = y
        pre = ~cur
        if pre.any():
            sh = (b[k, 11, q50] * dg + c[k, 11, q50] * dsv)[None]
            if v != "pr":
                arr[pre] = arr[pre] + sh
            else:
                x = arr[pre]
                arr[pre] = np.where(x >= thr, x * np.exp(sh), x)
        new = arr.reshape(da.shape).astype(np.float32)
        ds[v] = (("time", "lat", "lon"), new)
        ds[v] = ds[v].transpose(*dims)
        ds[v].attrs = attrs
    return ds


def _init(fit_path: str, scens: list[str], tgt: str) -> None:
    z = np.load(fit_path)
    _S["b"] = z["b"].reshape(4, 12, NQ, C)
    _S["c"] = z["c"].reshape(4, 12, NQ, C)
    _S["bf"] = z["bf"].reshape(12, C)
    _S["cf"] = z["cf"].reshape(12, C)
    _S["scens"] = scens
    _S["tgt"] = tgt
    _S["sd"] = so2()
    _S["indexer"] = OfficialIndexer()
    _S["ds"] = {}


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
        dsv = s_of(_S["sd"], _S["tgt"], ty) - s_of(_S["sd"], scen, py)
        ds = _year_slice(_S["ds"][scen], py)
        ds = map_year(ds, py, delta, dsv, _S["b"], _S["c"], _S["bf"], _S["cf"])
        idx = annual_index_maps(_S["indexer"], ds, py)
        tmp = out.with_name(out.stem + ".tmp.npy")
        np.save(tmp, idx)
        tmp.rename(out)
        return f"ok {i} t={t} {scen}:{py} dg={delta:+.3f} ds={float(np.abs(dsv).max()):.2f} {time.time() - t0:.1f}s nonfinite={int((~np.isfinite(idx)).sum())}"
    except Exception:
        return f"FAIL {i}\n{traceback.format_exc()}"


def run(target: str, m: int, stride: int, nw: int) -> None:
    tag, train, tg, rows, deltas, _ = F._plan(target, m, stride)
    _, tgt, _ = F._setup(target)
    fit_path = FA / f"fit_{tag}.npz"
    if not fit_path.exists():
        fit(target, nw)
    outdir = FA / f"out_{tag}_m{m}_s{stride}"
    outdir.mkdir(parents=True, exist_ok=True)
    tasks = [(i, int(a[0]), int(a[1]), int(a[2]), int(a[3]), float(d), str(outdir))
             for i, (a, d) in enumerate(zip(rows, deltas))]
    tasks.sort(key=lambda a: (a[0] % m, a[1]))
    nfail = 0
    with Pool(nw, initializer=_init, initargs=(str(fit_path), train, tgt)) as pool:
        for msg in pool.imap_unordered(_run_one, tasks, chunksize=1):
            nfail += msg.startswith("FAIL")
            if not msg.startswith(("ok", "skip")) or int(msg.split()[1]) % 500 == 0:
                print(msg, flush=True)
    if nfail:
        raise SystemExit(f"FAIL {nfail} realization-years failed")
    pred = F.aggregate(outdir, rows, len(tg))
    np.save(FA / f"pred_{tag}_m{m}_s{stride}.npy", pred)
    if tag == "test":
        F.write_parquet(pred, FA / f"climx_fqdm_aer_m{m}.parquet")
    else:
        evaluate(target, m, stride)


def evaluate(holdout: str, m: int, stride: int) -> None:
    tag, train, tg, rows, _, _ = F._plan(holdout, m, stride)
    pred = np.load(FA / f"pred_{tag}_m{m}_s{stride}.npy")
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    yrs = list(SCEN_YEARS[holdout])
    sel = [yrs.index(int(y)) for y in tg.index]
    gt = libs[holdout]["idx"][sel]
    tg_full, _ = target_gmt(libs, holdout, train)
    ana = analog_predict(libs, train, tg_full, 45)[sel]
    res = {"years": [int(y) for y in tg.index], "fqdm_aer": S.per_index_scores(gt, pred),
           "analog_k45_same_years": S.per_index_scores(gt, ana)}
    fq = F.FQ / f"pred_{tag}_m{m}_s{stride}.npy"
    if fq.exists():
        res["fqdm_gmt_only"] = S.per_index_scores(gt, np.load(fq))
    for k in [x for x in ("fqdm_aer", "analog_k45_same_years", "fqdm_gmt_only") if x in res]:
        res[k + "_mean"] = float(np.nanmean(list(res[k].values())))
    out = FA / f"eval_{tag}_m{m}_s{stride}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"EVAL {holdout} fqdm_aer={res['fqdm_aer_mean']:.5f} analog_k45={res['analog_k45_same_years_mean']:.5f} "
          f"fqdm_gmt_only={res.get('fqdm_gmt_only_mean', float('nan')):.5f} -> {out}", flush=True)


def smoke() -> None:
    """One year through the fit accumulator, the aerosol mapping and the official indices."""
    sd = so2()
    libs = F._light_libs()
    it = F._levels(libs, ["ssp370"])[35]
    acc = _fit_chunk([it])
    print("fit chunk ok", float(acc["ssy"][1, 6, 10].mean()), flush=True)
    rng = np.random.default_rng(0)
    b = (rng.normal(0, 0.1, (4, 12, NQ, C)) + np.array([1, 1, 1, 0.02])[:, None, None, None]).astype(np.float32)
    c = rng.normal(0, 0.05, (4, 12, NQ, C)).astype(np.float32)
    bf = np.full((12, C), -0.01, np.float32)
    cf = np.full((12, C), 0.001, np.float32)
    dsv = s_of(sd, "ssp245", 2060) - s_of(sd, it[0], it[1])
    ds = _year_slice(open_daily(it[0]), it[1])
    before = float(ds["tasmax"].mean())
    ds = map_year(ds, it[1], 1.0, dsv, b, c, bf, cf)
    idx = annual_index_maps(OfficialIndexer(), ds, it[1])
    print("map ok tasmax", before, "->", float(ds["tasmax"].mean()), "dsv absmax", float(np.abs(dsv).max()),
          "idx", idx.shape, "nonfinite", int((~np.isfinite(idx)).sum()), flush=True)


def main() -> None:
    mode = sys.argv[1]
    FA.mkdir(parents=True, exist_ok=True)
    if mode == "so2":
        build_so2()
    elif mode == "premise":
        premise(sys.argv[2])
    elif mode == "fit":
        fit(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 24)
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 24)
    elif mode == "eval":
        evaluate(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "smoke":
        smoke()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
