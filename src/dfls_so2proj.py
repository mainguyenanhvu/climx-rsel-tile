"""DFLS forcing-basis projection for ssp245 (CX-dfls-so2proj).

Projects R1 temperature member means on [1, GMT, local_SO2] per cell;
applies temporal smoothing (sigma=20) to precipitation member means.
Uses R1 analog tables: KT=45 temperature, KP=135 precipitation.
Outputs candidate parquet to out/climx_dfls20_so2proj.parquet.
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
import pandas as pd
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "src"))
from analog import TRAIN_SSPS, load_lib, target_gmt, smoothed_gmt, gmt_series
from taxis import analog_table, FULL_DAYS, LAST_YEAR
from common import FULL, INDEX_COLS, LIB, DAILY_VARS, PFX, SCEN_FILES, SCEN_YEARS, OfficialIndexer, annual_index_maps
import gmt_model as G
import scoring as S

OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls")

# R1 parameters
KT = 45
KP = 135
SIG = 20.0
CLIP = (0.5, 2.0)
QFLOOR = 0.05
TEMP = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL"]
PRI = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
NW_TEMP = 8

OUT.mkdir(parents=True, exist_ok=OUT)


def _init():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(v, "1")


def smoother(T: int, sigma: float) -> np.ndarray:
    """Gaussian smoother matrix S (T,T) with given sigma (years)."""
    t = np.arange(T)
    d2 = (t[:, None] - t[None, :]) ** 2
    S = np.exp(-d2 / (2 * sigma * sigma))
    S /= S.sum(axis=1, keepdims=True)
    return S.astype(np.float64)


def so2_local(target: str) -> np.ndarray:
    """Annual mean of organiser SO2 field per cell, (86, lat, lon), for an SSP of forcings_all."""
    ds = xr.open_dataset(FULL / "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc", decode_times=False)
    k = list(ds["forcing_scenario"].values).index(target)
    a = np.asarray(ds["SO2"].isel(forcing_scenario=k).values, dtype=np.float64)
    assert a.shape == (86 * 12, 192, 288), a.shape
    return a.reshape(86, 12, 192, 288).mean(1)


def plan(target: str):
    """Compute delta (temp shift) and fac (pr ratio) for forcing basis."""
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
    # Forcing basis: project m on [1, GMT, local_SO2]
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
    # Precipitation: temporal smoothing only
    rr = (Sm @ r.reshape(T, -1)).reshape(r.shape)
    delta = (mm - m).astype(np.float32)
    fac = np.where(r > 0, np.clip(rr / np.where(r > 0, r, 1.0), *CLIP), 1.0).astype(np.float32)
    years = tg.index.to_numpy()
    info = {"target": target, "basis": "forcing", "sigma": SIG, "clip": CLIP, "qfloor": QFLOOR,
            "delta_abs_mean_tas": float(np.abs(delta[:, 0]).mean()), "delta_abs_max_tas": float(np.abs(delta[:, 0]).max()),
            "fac_abs_dev_mean": float(np.abs(fac - 1).mean()), "fac_clipped_frac": float(((fac <= CLIP[0]) | (fac >= CLIP[1])).mean())}
    return libs, years, tt, tp, delta, fac, info


def open_daily(scen: str):
    """Return a DailySource-like object for the scenario."""
    parts = SCEN_FILES[scen]
    years = list(SCEN_YEARS[scen])
    class DailySource:
        def __init__(self, parts, years):
            self.parts = parts
            self.years = years
            self.dss = [xr.open_dataset(p, decode_times=True)[DAILY_VARS] for p in parts]
            for i, ds in enumerate(self.dss):
                if "forcing_scenario" in ds.dims:
                    self.dss[i] = ds.isel(forcing_scenario=0, drop=True)
                if "forcing_scenario" in ds.coords:
                    self.dss[i] = ds.drop_vars("forcing_scenario")
        def get_year(self, year: int) -> xr.Dataset:
            idx = year - self.years[0]
            if idx < 0 or idx >= len(self.years):
                raise IndexError(f"year {year} not in {self.years[0]}-{self.years[-1]}")
            part_idx = 0
            while part_idx < len(self.parts) - 1 and year >= SCEN_YEARS[scen][self.parts.index(self.parts[part_idx + 1])]:
                part_idx += 1
            ds = self.dss[part_idx]
            return ds.sel(time=str(year)).load()
    return DailySource(parts, years)


def temp_task(args):
    tag, ty, rows, delta_t, nofloor = args
    try:
        src = open_daily("ssp245" if ty >= 2015 else "historical")
        idx = OfficialIndexer()
        gsl_pool = []
        res = {n: np.zeros((192, 288), dtype=np.float32) for n in TEMP}
        for scen, yr, j in rows:
            if scen == "historical" and yr == 2014:
                ds = open_daily("historical").get_year(yr)
            else:
                ds = open_daily(scen).get_year(yr)
            idx_maps = annual_index_maps(idx, ds, yr)
            for n in TEMP:
                res[n] += idx_maps[INDEX_COLS.index(n)]
            gsl_pool.append(idx_maps[INDEX_COLS.index("GSL")])
        for n in TEMP:
            res[n] /= len(rows)
        if delta_t is not None:
            for n in TEMP:
                res[n] += delta_t[INDEX_COLS.index(n)]
        if "GSL" in res and not nofloor:
            pool_arr = np.stack(gsl_pool)
            q = np.nanquantile(pool_arr, QFLOOR, axis=0)
            res["GSL0"] = res["GSL"].copy()
            res["GSL"] = np.maximum(res["GSL"], q)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def pr_task(args):
    tag, ty, ch, rows, fac_t = args
    try:
        src = open_daily("ssp245" if ty >= 2015 else "historical")
        idx = OfficialIndexer()
        acc = {n: np.zeros((192, 288), dtype=np.float64) for n in PRI}
        ntot = 0
        for scen, yr, j in rows:
            if scen == "historical" and yr == 2014:
                ds = open_daily("historical").get_year(yr)
            else:
                ds = open_daily(scen).get_year(yr)
            idx_maps = annual_index_maps(idx, ds, yr)
            for n in PRI:
                acc[n] += idx_maps[INDEX_COLS.index(n)]
            ntot += 1
        for n in PRI:
            acc[n] /= ntot
            acc[n] *= fac_t[INDEX_COLS.index(n)]
        return tag, ty, ch, acc, ntot
    except Exception:
        return tag, ty, ch, traceback.format_exc(), 0


def run_smoke(nw: int = 2):
    """Zero shift reproduces the library on 2 years of ssp245, 2+2 members."""
    libs, years, tt, tp, delta, fac, info = plan("ssp245")
    print("PLAN", json.dumps(info), flush=True)
    _init()
    for ty in (2050, 2100):
        t = int(np.nonzero(years == ty)[0][0])
        mt_ = [r for r in tt[t] if (r[1] == LAST_YEAR) == (ty == LAST_YEAR)]
        mp_ = [r for r in tp[t] if (r[1] == LAST_YEAR or (r[0] == "historical" and r[1] == 2014)) == (ty == LAST_YEAR)]
        exact_t, exact_p = len(mt_) >= 2, len(mp_) >= 2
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
        dg = float(np.abs(r0.get("GSL0", r0["GSL"]) - ref[G]).max())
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


def run_full(target: str = "ssp245", nw: int = 16):
    """Full run for target scenario, writes pred_<target>_forcing.npy."""
    libs, years, tt, tp, delta, fac, info = plan(target)
    print("PLAN", json.dumps(info), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    gsl0 = np.full((len(years), 192, 288), np.nan, dtype=np.float32)
    nch = 5
    tasks_p = [(target, int(years[t]), c, tp[t][c::nch], fac[t]) for t in range(len(years)) for c in range(nch)]
    tasks_t = [(target, int(years[t]), tt[t], delta[t], target in TRAIN_SSPS) for t in range(len(years))]
    yi = {int(y): t for t, y in enumerate(years)}
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(nw, NW_TEMP), initializer=_init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task, tasks_t):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
            if "GSL0" in res:
                gsl0[yi[ty]] = res["GSL0"]
    print(f"TEMP DONE {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(nw, initializer=_init, maxtasksperchild=40) as p:
        for tag, ty, ch, acc, n in p.imap_unordered(pr_task, tasks_p):
            if isinstance(acc, str):
                raise RuntimeError(f"pr task {tag} {ty} c{ch} failed:\n{acc}")
            for n in PRI:
                pred[yi[ty], INDEX_COLS.index(n)] += acc[n]
    print(f"PR DONE {time.time() - t0:.0f}s", flush=True)
    np.save(OUT / f"pred_{target}_forcing.npy", pred)
    print(f"SAVED pred_{target}_forcing.npy", flush=True)


def write_parquet(target: str = "ssp245"):
    import hashlib
    arr = np.load(OUT / f"pred_{target}_forcing.npy")
    assert arr.shape == (86, 15, 192, 288) and np.isfinite(arr).all()
    df = S.to_frame(arr)
    sample = pd.read_parquet(WORK / "data" / "kaggle" / "sample_submission.parquet")
    assert list(df.columns) == list(sample.columns) and len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    out = WORK / "out" / "climx_dfls20_so2proj.parquet"
    df.to_parquet(out, index=False)
    print(f"WROTE {out} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:12]} md5 {hashlib.md5(out.read_bytes()).hexdigest()[:8]}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smoke":
        run_smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif mode == "run":
        run_full(sys.argv[2] if len(sys.argv) > 2 else "ssp245", int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    elif mode == "write":
        write_parquet(sys.argv[2] if len(sys.argv) > 2 else "ssp245")
    else:
        print(__doc__)
        sys.exit(1)
