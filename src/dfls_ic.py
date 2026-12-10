"""DFLS-IC (deep round 20261202, card shared-initial-state-anomaly-shift): year-2015 initial-condition anomaly shift.

Parent DFLS-GSPAN (59227690): every member of target year t gets one annual shift per cell and variable
(dfls_span.py, DFLS_LEVEL=s20 DFLS_ANCHOR=pool DFLS_KT=45 DFLS_GMT=span). Historical and the three training SSPs are
one realisation (NorESM2-MM r1i1p1f1), so every SSP run starts from the same 2015-01-01 state. Here, for the target
year 2015 (and 2016 in months whose own 2016 correlation passes the test), every in-year daily tas/tasmax/tasmin value
of each member additionally gets beta[m, k] * (mean 2015 monthly-mean anomaly of the sibling SSPs), m = calendar month.
  forced level  per scenario, month, variable, cell: Gaussian-weighted (sigma 10 y, centre 2015) linear fit in year
                over historical 1995-2014 plus the scenario's own 2016-2035 (2015 excluded); anomaly = mean - fit
  rho[y,m,k]    cos-lat land mean of the mean pairwise anomaly product / same mean of the mean squared anomaly
  beta          K*rho/(1+(K-1)*rho) clipped to [0,1] where rho[y] > 2 null sd (sd of rho over 2020-2035), else 0;
                IC_BETA variant 'region' uses the same statistic per scorer region (failing regions take global)
Siblings: ssp126/370/585 (K=3) for ssp245; the two other SSPs (K=2) for a fold. Prepended December days get only the
annual base shift. The 6 pr columns, members, GSL floor rule and the unweighted member mean are the parent's.
dfls_span.py and dfls_month.py stay untouched.

Usage:
  python dfls_ic.py iclib <nw>                 monthly means hist 1995-2014 + SSPs 2015-2035 -> derived/monthly_mean
  python dfls_ic.py smoke                      rho/beta code path on monthly_ext (TXx/TNn/Rx5day monthly) - no tasks
  python dfls_ic.py test <nw> [global|region]  ssp245 rows (beta 0, global, region) -> CHECK-IC -> file -> DIFF
  python dfls_ic.py fold <target> <nw>         paired fold read-out (run with DFLS_GMT=emu)
  python dfls_ic.py readout                    READ-OUT IC line + variant pick -> derived/icmem/pick.txt
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
import multiprocessing as mp
from itertools import combinations
from pathlib import Path
from typing import Callable

import numpy as np
import xarray as xr

os.environ["DFLS_LEVEL"] = "s20"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ["DFLS_KT"] = "45"
os.environ.setdefault("DFLS_GMT", "span")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfls_span as D  # noqa: E402
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, fit_axis  # noqa: E402
import scoring as S  # noqa: E402

PARENT_STEM = "s20_pool45_gspan"
STEM = "ic_pool45_gspan"
NAME = f"climx_dfls_{STEM}_r1.parquet"
MDIR = D.DER / "monthly_mean"
MEXT = D.DER / "monthly_ext"
ICDIR = D.DER / "icmem"
OUT = D.OUT
HYEARS = list(range(1995, 2015))
SYEARS = list(range(2015, 2036))
NULL_YEARS = list(range(2020, 2036))
SIG_FIT = 10.0
COLS = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
LAND = S.MASK >= 0


# ----------------------------------------------------------------------------------------------- monthly library
def mon_task(task: tuple[str, int]) -> tuple[str, int, str]:
    """Monthly means (12, 3, lat, lon) of tas/tasmax/tasmin for (scen, year) -> MDIR/<scen>_<year>.npy (copied from dfls_month).

    Parameters
    ----------
    task : tuple
        (scenario, year).

    Returns
    -------
    tuple
        (scenario, year, 'ok' | 'skip' | traceback text).
    """
    scen, y = task
    try:
        f = MDIR / f"{scen}_{y}.npy"
        if f.exists():
            return scen, y, "skip"
        ds = D._src(scen, "t").year(y, 0)
        mi = ds["time"].dt.month.values
        assert (ds["time"].dt.year.values == y).all()
        arr = np.empty((12, 3, 192, 288), dtype=np.float32)
        for k, v in enumerate(TVARS):
            x = np.asarray(ds[v].transpose("time", "lat", "lon").values, dtype=np.float64)
            for m in range(12):
                arr[m, k] = x[mi == m + 1].mean(0)
        assert np.isfinite(arr).all()
        tmp = MDIR / f".{scen}_{y}.{os.getpid()}.npy"
        np.save(tmp, arr)
        os.replace(tmp, f)
        return scen, y, "ok"
    except Exception:
        return scen, y, traceback.format_exc()


def iclib(nw: int) -> None:
    """Build the 83 monthly-mean files this idea needs (existing files are skipped).

    Parameters
    ----------
    nw : int
        Worker processes.
    """
    MDIR.mkdir(parents=True, exist_ok=True)
    tasks = [("historical", y) for y in HYEARS] + [(s, y) for s in TRAIN_SSPS for y in SYEARS]
    with mp.get_context("spawn").Pool(nw, initializer=D._init, maxtasksperchild=20) as p:
        for scen, y, res in p.imap_unordered(mon_task, tasks):
            if res not in ("ok", "skip"):
                raise RuntimeError(f"iclib {scen} {y} failed:\n{res}")
    print(f"ICLIB-DONE {len(tasks)} files in {MDIR}", flush=True)


def load_mean(scen: str, y: int) -> np.ndarray:
    """Monthly-mean library entry (12, 3, lat, lon) float32."""
    return np.load(MDIR / f"{scen}_{y}.npy")


def load_ext(scen: str, y: int) -> np.ndarray:
    """Smoke-only loader: monthly official TXx/TNn/Rx5day (12, 3, lat, lon) from monthly_ext."""
    return np.load(MEXT / f"{scen}_{y}.npz")["monthly"]


# ----------------------------------------------------------------------------------------------- anomalies and rho
def anomalies(load: Callable[[str, int], np.ndarray], scens: list[str]) -> dict[str, np.ndarray]:
    """Anomaly of each scenario's monthly mean about its Gaussian-weighted linear forced level, years 2015-2035.

    Parameters
    ----------
    load : callable
        (scen, year) -> (12, 3, lat, lon) array.
    scens : list of str
        Scenarios.

    Returns
    -------
    dict
        scen -> float32 (21, 12, 3, lat, lon), index 0 = 2015.
    """
    hist = np.stack([load("historical", y) for y in HYEARS]).astype(np.float64)
    x = np.array(HYEARS + SYEARS[1:], dtype=np.float64) - 2015.0
    w = np.exp(-0.5 * (x / SIG_FIT) ** 2)
    sw, sx, sxx = w.sum(), (w * x).sum(), (w * x * x).sum()
    det = sw * sxx - sx * sx
    ys = np.array(SYEARS, dtype=np.float64) - 2015.0
    out = {}
    for s in scens:
        own = np.stack([load(s, y) for y in SYEARS]).astype(np.float64)
        X = np.concatenate([hist, own[1:]])
        sy = np.tensordot(w, X, axes=1)
        sxy = np.tensordot(w * x, X, axes=1)
        b = (sw * sxy - sx * sy) / det
        a = (sy - b * sx) / sw  # fit value at 2015
        out[s] = (own - (a[None] + ys[:, None, None, None, None] * b[None])).astype(np.float32)
        del X, own, sy, sxy
    return out


def rho_stats(an: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Global and per-region rho[y, m, k] (y index 0 = 2015) from the pairwise anomaly products.

    Parameters
    ----------
    an : dict
        scen -> (21, 12, 3, lat, lon) anomalies.

    Returns
    -------
    (rho_global (21, 12, 3), {region: rho (21, 12, 3)})
    """
    sc = list(an)
    prod = np.mean([an[a].astype(np.float64) * an[b] for a, b in combinations(sc, 2)], axis=0)
    sq = np.mean([an[a].astype(np.float64) ** 2 for a in sc], axis=0)

    def wr(sel: np.ndarray) -> np.ndarray:
        W = (S.COSW[:, None] * sel)
        return np.tensordot(prod, W, axes=([-2, -1], [0, 1])) / np.tensordot(sq, W, axes=([-2, -1], [0, 1]))

    g = wr(LAND)
    reg = {int(r): wr(S.MASK == r) for r in S.REGIONS}
    return g, reg


def beta_of(rho: np.ndarray, null_sd: np.ndarray, K: int) -> np.ndarray:
    """beta = K rho / (1 + (K-1) rho), clipped to [0, 1], where rho > 2 null sd, else 0."""
    b = np.clip(K * rho / (1.0 + (K - 1) * np.maximum(rho, 0.0)), 0.0, 1.0)
    return np.where(rho > 2.0 * null_sd, b, 0.0)


def beta_maps(an: dict[str, np.ndarray], K: int, target: str) -> dict:
    """Per-variant (global, region) beta maps (12, 3, lat, lon) for 2015 and 2016, plus the sibling mean anomaly.

    Writes ICDIR/rho_<target>.json and prints IC-RHO lines.
    """
    g, reg = rho_stats(an)
    iy = [SYEARS.index(y) for y in NULL_YEARS]
    gsd = g[iy].std(axis=0, ddof=1)
    rec = {"target": target, "siblings": list(an), "K": K, "null_sd": gsd.tolist(), "rho": {}, "beta_global": {},
           "regions_pass": {}}
    maps = {}
    for yi, y in ((0, 2015), (1, 2016)):
        bg = beta_of(g[yi], gsd, K)  # (12, 3)
        mg = np.broadcast_to(bg[:, :, None, None], (12, 3, 192, 288)).astype(np.float32).copy()
        mr = mg.copy()
        npass = 0
        for r, rr in reg.items():
            rsd = rr[iy].std(axis=0, ddof=1)
            br = beta_of(rr[yi], rsd, K)
            ok = rr[yi] > 2.0 * rsd
            sel = S.MASK == r
            for m in range(12):
                for k in range(3):
                    if ok[m, k]:
                        mr[m, k][sel] = br[m, k]
                        npass += 1
        maps[("global", y)] = mg
        maps[("region", y)] = mr
        rec["rho"][str(y)] = g[yi].tolist()
        rec["beta_global"][str(y)] = bg.tolist()
        rec["regions_pass"][str(y)] = npass
        for k, v in enumerate(TVARS):
            print(f"IC-RHO {target} {y} {v} rho " + " ".join(f"{x:.3f}" for x in g[yi][:, k])
                  + " | 2sd " + " ".join(f"{2 * x:.3f}" for x in gsd[:, k])
                  + " | beta " + " ".join(f"{x:.3f}" for x in bg[:, k]), flush=True)
        print(f"IC-RHO {target} {y} region-month-var cells passing their own 2-sd test: {npass}", flush=True)
    sib = np.mean([an[s][:2].astype(np.float64) for s in an], axis=0).astype(np.float32)  # (2, 12, 3, lat, lon)
    ICDIR.mkdir(parents=True, exist_ok=True)
    (ICDIR / f"rho_{target}.json").write_text(json.dumps(rec, indent=1))
    return {"maps": maps, "sib": sib, "rec": rec}


# ----------------------------------------------------------------------------------------------- daily-field task
def temp_task_ic(task):
    """dfls_month.temp_task_m with a per-month delta applied only to in-year days; other days get the annual base.

    Parameters
    ----------
    task : tuple
        (tag, ty, rows, bm (12, 3, lat, lon) float32, base (3, lat, lon) float32).

    Returns
    -------
    tuple
        (tag, ty, {index: member-mean map} or traceback text).
    """
    tag, ty, rows, bm, base = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP}
        tas_keep, mon0 = [], None
        for scen, y, _ in rows:
            ds = fit_axis(D._src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            mi = ds["time"].dt.month.values - 1
            iny = ds["time"].dt.year.values == y
            ds = ds.copy(deep=True)
            for k, v in enumerate(TVARS):
                assert ds[v].dims[0] == "time"
                add = np.where(iny[:, None, None], bm[mi, k], base[k][None]).astype(np.float32)
                ds[v].values = (ds[v].values + add).astype(ds[v].dtype)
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


def rows_for(target: str, nw: int, need_base_2016: bool) -> tuple[dict, dict]:
    """Compute (cached) member-mean TEMP+GSL rows for every (variant, year) of target.

    Returns
    -------
    (rows {(variant, year): (9, lat, lon)}, context {libs, years, bm info})
    """
    libs, years, ttm, base, info = D.plan(target)
    assert int(years[0]) == 2015 and int(years[1]) == 2016
    sibs = [s for s in TRAIN_SSPS if s != target]
    bmx = beta_maps(anomalies(load_mean, sibs), len(sibs), target)
    if not any(bool(np.any(bmx["maps"][(v, 2015)] > 0)) for v in ("global", "region")):
        print(f"FALSIFIER (bug class): every beta is 0 for {target} 2015: {json.dumps(bmx['rec']['rho']['2015'])}", flush=True)
        raise SystemExit(4)
    want = [("base", 2015), ("global", 2015), ("region", 2015)]
    shifted16 = [v for v in ("global", "region") if bool(np.any(bmx["maps"][(v, 2016)] > 0))]
    want += [(v, 2016) for v in shifted16]
    if shifted16 and need_base_2016:
        want.append(("base", 2016))
    print(f"IC-TASKS {target} {want}", flush=True)
    tag = f"{target}_{D.GMT}"
    out, tasks = {}, []
    for v, y in want:
        f = ICDIR / f"rows_{tag}_{v}_{y}.npy"
        if f.exists():
            out[(v, y)] = np.load(f)
            continue
        t = y - 2015
        b = base[t].astype(np.float32)
        bm = np.repeat(b[None], 12, axis=0)
        if v != "base":
            bm = (bm + bmx["maps"][(v, y)] * bmx["sib"][t]).astype(np.float32)
        tasks.append(((v, y, str(f)), y, ttm[t], bm, b))
    if tasks:
        with mp.get_context("spawn").Pool(min(nw, D.NW_TEMP, len(tasks)), initializer=D._init, maxtasksperchild=20) as p:
            for tg, ty, res in p.imap_unordered(temp_task_ic, tasks):
                if isinstance(res, str):
                    raise RuntimeError(f"temp task {tg} {ty} failed:\n{res}")
                arr = np.stack([res[n] for n in TEMP + ["GSL"]])
                tmp = Path(tg[2]).with_name(f".{Path(tg[2]).stem}.{os.getpid()}.npy")
                np.save(tmp, arr)
                os.replace(tmp, tg[2])
                out[(tg[0], tg[1])] = arr
    return out, {"libs": libs, "shifted16": shifted16}


def splice(ref: np.ndarray, rows: dict, variant: str, shifted16: list[str]) -> np.ndarray:
    """Copy of ref with row 0 (and row 1 when 2016 is shifted for variant) of TEMP+GSL replaced."""
    a = ref.copy()
    a[0][COLS] = rows[(variant, 2015)]
    if variant in shifted16 or (variant == "base" and ("base", 2016) in rows):
        a[1][COLS] = rows[(variant, 2016)]
    return a


# ----------------------------------------------------------------------------------------------- modes
def test(nw: int, variant: str) -> None:
    """ssp245: identity check, test file for `variant`, write, parquet asserts and DIFF lines."""
    import pandas as pd
    assert D.GMT == "span", D.GMT
    parent = np.load(OUT / f"pred_ssp245_{PARENT_STEM}.npy")
    rows, ctx = rows_for("ssp245", nw, need_base_2016=False)
    ad = np.abs(rows[("base", 2015)] - parent[0][COLS])
    d = float(ad.max())
    print(f"CHECK-IC max|d| {d:.3e} mean|d| {float(ad.mean()):.3e} (beta 0 vs pred_ssp245_{PARENT_STEM}.npy row 2015, 9 cols)", flush=True)
    if d > 1e-4:
        raise SystemExit(3)
    sh16 = ctx["shifted16"]
    pred = parent.copy()
    pred[0][COLS] = rows[(variant, 2015)]
    if variant in sh16:
        pred[1][COLS] = rows[(variant, 2016)]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_ssp245_{STEM}.npy", pred)
    D.STEM, D.NAME = STEM, NAME
    D.write()
    nshift = 2 if variant in sh16 else 1
    new = pd.read_parquet(OUT / NAME)
    old = pd.read_parquet(OUT / f"climx_dfls_{PARENT_STEM}_r1.parquet")
    n0 = 192 * 288
    assert list(new.columns) == list(old.columns) and len(new) == len(old)
    for c in ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]:
        assert np.array_equal(new[c].to_numpy(), old[c].to_numpy()), c
    assert new.iloc[nshift * n0:].equals(old.iloc[nshift * n0:]), "rows after the shifted years differ"
    tot = 0.0
    for c in TEMP + ["GSL"]:
        x = float(np.abs(new[c].to_numpy()[:n0] - old[c].to_numpy()[:n0]).mean())
        tot += x
        print(f"DIFF col {c} mean|d| {x:.6f}", flush=True)
    print(f"IC-FILE variant {variant} shifted years {2015}{' 2016' if nshift == 2 else ''}", flush=True)
    if tot == 0.0:
        print("FALSIFIER (bug class): DIFF col mean|d| = 0 on all 9 temperature columns", flush=True)
        raise SystemExit(5)


def fold(target: str, nw: int) -> None:
    """Paired fold read-out: base vs global / region shifted 2015 (and 2016) rows on pred_<fold>_s20.npy."""
    assert D.GMT == "emu" and target in TRAIN_SSPS
    rows, ctx = rows_for(target, nw, need_base_2016=True)
    ref = np.load(OUT / f"pred_{target}_s20.npy")
    gt = ctx["libs"][target]["idx"]
    A = splice(ref, rows, "base", ctx["shifted16"])
    sa, pa = S.score(gt, A), S.per_index_scores(gt, A)
    rec = {"target": target, "base": sa, "base_idx": pa, "shifted16": ctx["shifted16"],
           "base_vs_s20_row0_max": float(np.abs(rows[("base", 2015)] - ref[0][COLS]).max())}
    for v in ("global", "region"):
        B = splice(A, rows, v, ctx["shifted16"])
        sb, pb = S.score(gt, B), S.per_index_scores(gt, B)
        rec[v], rec[v + "_idx"] = sb, pb
        print(f"EVAL-IC {target} {v} base {sa:.6f} new {sb:.6f} d {sb - sa:+.6f}", flush=True)
        print(" ".join(f"{c}:{pa[c]:.5f}>{pb[c]:.5f}" for c in INDEX_COLS), flush=True)
    (ICDIR / f"eval_{target}.json").write_text(json.dumps(rec, indent=1))


def readout() -> None:
    """READ-OUT line over the two folds and the pre-registered variant pick."""
    a = [json.loads((ICDIR / f"eval_{t}.json").read_text()) for t in ("ssp370", "ssp126")]
    dg = float(np.mean([r["global"] - r["base"] for r in a]))
    dr = float(np.mean([r["region"] - r["base"] for r in a]))
    print(f"READ-OUT IC 2-holdout mean15 d global {dg:+.6f} region {dr:+.6f}", flush=True)
    pick = "region" if dr - dg >= 0.00002 else "global"
    print(f"IC-PICK {pick}", flush=True)
    if dg <= 0 and dr <= 0:
        print(f"FALSIFIER FIRED: 2-holdout mean15 d {max(dg, dr):+.6f} <= 0", flush=True)
    (ICDIR / "pick.txt").write_text(f"{pick} global {dg:+.6f} region {dr:+.6f}\n")


def smoke() -> None:
    """Rho/beta code path on monthly_ext channels (TXx, TNn, Rx5day monthly) for the ssp245 sibling set."""
    an = anomalies(load_ext, list(TRAIN_SSPS))
    global TVARS
    TVARS = ["TXx_m", "TNn_m", "Rx5d_m"]
    bm = beta_maps(an, 3, "smoke_ext")
    n = {key: int((bm["maps"][key] > 0).any(axis=(-2, -1)).sum()) for key in bm["maps"]}
    print(f"SMOKE month-var cells with beta > 0: {n}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "iclib":
        iclib(int(sys.argv[2]))
    elif mode == "smoke":
        smoke()
    elif mode == "test":
        test(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "global")
    elif mode == "fold":
        fold(sys.argv[2], int(sys.argv[3]))
    elif mode == "readout":
        readout()
    else:
        raise SystemExit(__doc__)
