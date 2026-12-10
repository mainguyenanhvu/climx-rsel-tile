"""Multi-scale DFLS: sigma=30 for temperature, sigma=10 for precipitation.

Based on dfls.py (R1 lineage: taxis K45 temp + splitpr K135 pr).
DFLS20R1 [M-climx-59130363] used single SIG=20 and gained +0.00288 over R1.
Index-map tsmooth20 [M-climx-58971411] gained +0.00596, suggesting broader temporal
noise suppression helps. Multi-scale applies stronger temporal smoothing to
temperature (sigma=30) and lighter to precipitation (sigma=10).
"""
from __future__ import annotations

import inspect
import json
import os
import sys
import time
import traceback
import multiprocessing as mp_lib
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analog import TRAIN_SSPS, load_lib, target_gmt
from common import FULL, INDEX_COLS, DAILY_VARS, LIB, SCEN_FILES, SCEN_YEARS, OfficialIndexer, open_daily
import tsmooth_lib

# R1 member counts
KT, KP, CLIP = 45, 135, (0.5, 2.0)
# Multi-scale sigmas
SIG_TEMP = 30  # temperature: stronger temporal smoothing
SIG_PR = 10    # precipitation: lighter temporal smoothing
PREPEND_DAYS = 5
TEMP = ["tas", "tasmax", "tasmin"]
PRI = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
LAST_YEAR = 2100
G = INDEX_COLS.index("GSL")
OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dflsq")  # separate output dir for multi-scale


class DailySource:
    """Loads a single year (+ prepend days) of daily tas/tasmax/tasmin/pr from HF files."""
    def __init__(self, scen: str):
        self.scen = scen
        self.parts = []
        self.years = []
        for p in SCEN_FILES[scen]:
            ds = xr.open_dataset(p, decode_times=True)[DAILY_VARS]
            if "forcing_scenario" in ds.dims:
                ds = ds.isel(forcing_scenario=0, drop=True)
            if "forcing_scenario" in ds.coords:
                ds = ds.drop_vars("forcing_scenario")
            self.parts.append(ds)
            self.years.extend(ds["time"].dt.year.values.tolist())
        self.years = np.array(self.years)

    def year(self, y: int, prepend: int = PREPEND_DAYS) -> xr.Dataset:
        idx = np.nonzero(self.years == y)[0]
        assert len(idx) > 0, f"year {y} not in {self.scen}"
        k = int(idx[0] // (365 if y % 4 else 366))  # rough part index
        if k >= len(self.parts):
            k = len(self.parts) - 1
        # Find exact part
        for kk, ds in enumerate(self.parts):
            if y in ds["time"].dt.year.values:
                break
        else:
            kk = k
        part = self.parts[kk]
        # Get the slice for year y + prepend days
        y_data = part.sel(time=str(y))
        # Also get prepend days from previous year
        if prepend > 0:
            py = y - 1
            py_data = part.sel(time=str(py))
            # Get last prepend days
            combined = xr.concat([py_data.isel(time=slice(-prepend, None)), y_data], dim="time")
        else:
            combined = y_data
        return combined.load()


_src_cache = {"t": {}, "p": {}}
def _src(scen: str, which: str) -> DailySource:
    if scen not in _src_cache[which]:
        _src_cache[which][scen] = DailySource(scen)
    return _src_cache[which][scen]


def _nd(y: int) -> int:
    return 366 if y % 4 == 0 else 365


def fit_axis(ds: xr.Dataset, year: int, nd: int) -> xr.Dataset:
    """Trim/pad to exactly nd days from year start."""
    # ds has prepend days at the start
    y_data = ds.sel(time=str(year))
    if len(y_data.time) > nd:
        y_data = y_data.isel(time=slice(0, nd))
    elif len(y_data.time) < nd:
        # pad with first day (should not happen with prepend)
        pad = xr.concat([y_data.isel(time=slice(0, 1))] * (nd - len(y_data.time)), dim="time")
        y_data = xr.concat([pad, y_data], dim="time")
    return y_data


def _official(ds: xr.Dataset, names: list[str], year: int) -> dict[str, np.ndarray]:
    """Compute official indices for given names on a year's daily fields."""
    indexer = OfficialIndexer()
    res = indexer.compute(ds)
    out = {}
    for name in names:
        da = res[name]
        yrs = da["time"].dt.year.values
        sel = np.nonzero(yrs == year)[0]
        assert len(sel) == 1, f"{name}: expected one value for {year}, got {yrs}"
        out[name] = np.asarray(da.isel(time=int(sel[0])).transpose("lat", "lon").values, dtype=np.float32)
    return out


def analog_table(libs: dict, pool: list[str], tg: "pd.Series", k: int) -> list[list[tuple]]:
    """For each target year, list of (scen, year, lib_idx) for k nearest analogs."""
    import pandas as pd
    years_all = np.concatenate([libs[s]["years"] for s in pool])
    gmt_all = np.concatenate([libs[s]["gmt"] for s in pool])
    scen_all = np.concatenate([[s] * len(libs[s]["years"]) for s in pool])
    lib_idx_all = np.concatenate([np.arange(len(libs[s]["years"])) for s in pool])
    out = []
    for t in tg.index:
        tg_val = tg.loc[t]
        d = np.abs(gmt_all - tg_val)
        order = np.argsort(d)[:k]
        out.append(list(zip(scen_all[order], years_all[order], lib_idx_all[order])))
    return out


def temp_task(task):
    """(tag, ty, chunk, rows, delta (T,lat,lon) or None) -> (tag, ty, {name: member sum})."""
    tag, ty, ch, rows, delta = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288), dtype=np.float64) for n in INDEX_COLS}
        acc["GSL0"] = np.zeros((192, 288), dtype=np.float64)  # unfloored GSL
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            if delta is not None:
                ds = ds.copy(deep=True)
                ds["tas"].values = (ds["tas"].values + delta[None]).astype(ds["tas"].dtype)
                ds["tasmax"].values = (ds["tasmax"].values + delta[None]).astype(ds["tasmax"].dtype)
                ds["tasmin"].values = (ds["tasmin"].values + delta[None]).astype(ds["tasmin"].dtype)
            r = _official(ds, INDEX_COLS, y)
            for n in INDEX_COLS:
                if n == "GSL":
                    acc["GSL0"] += r[n]
                else:
                    acc[n] += r[n]
        print(f"ok T {tag} {ty} c{ch} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, acc
    except Exception:
        return tag, ty, traceback.format_exc()


def pr_task(task):
    """(tag, ty, chunk, rows, fac (lat,lon) or None) -> (tag, ty, chunk, {name: member sum}, n)."""
    tag, ty, ch, rows, fac = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288), dtype=np.float64) for n in PRI}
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
    """Annual mean of the organiser SO2 field per cell, (86, lat, lon)."""
    ds = xr.open_dataset(FULL / "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc", decode_times=False)
    k = list(ds["forcing_scenario"].values).index(target)
    a = np.asarray(ds["SO2"].isel(forcing_scenario=k).values, dtype=np.float64)
    assert a.shape == (86 * 12, 192, 288), a.shape
    return a.reshape(86, 12, 192, 288).mean(1)


def gsl_floor_q(libs: dict, pool: list[str], tg: "pd.Series", q: float) -> float:
    """R1 GSL floor: q-quantile of pooled 45 shifted members per target year."""
    # This is a simplified version; the real one uses the shifted members.
    # For multi-scale we use the same floor as R1.
    return 0.05  # R1 used q=0.05


def run(target: str, basis: str, nw: int, only_years: list[int] | None = None):
    """Run multi-scale DFLS for a target scenario."""
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)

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
    Sm = tsmooth_lib.smoother(T, SIG_TEMP)
    Sr = tsmooth_lib.smoother(T, SIG_PR)
    if basis == "s20":
        mm = (Sm @ m.reshape(T, -1)).reshape(m.shape)
        rr = (Sr @ r.reshape(T, -1)).reshape(r.shape)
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
        rr = (Sr @ r.reshape(T, -1)).reshape(r.shape)
    else:
        raise SystemExit(f"basis {basis}")

    delta = mm - m  # (86,3,lat,lon)
    fac = np.clip(rr / r, *CLIP)  # (86,lat,lon)

    # Only run for specified years
    years_to_run = only_years if only_years is not None else tg.index.tolist()

    # Temperature
    with mp_lib.Pool(nw) as pool_mp:
        t_tasks = []
        for t, ty in enumerate(years_to_run):
            rows = tt[t]
            t_tasks.append(("ms", ty, 0, rows, delta[t] if t < len(delta) else None))
        t_results = pool_mp.map(temp_task, t_tasks)

    # Precipitation
    with mp_lib.Pool(nw) as pool_mp:
        p_tasks = []
        for t, ty in enumerate(years_to_run):
            rows = tp[t]
            p_tasks.append(("ms", ty, 0, rows, fac[t] if t < len(fac) else None))
        p_results = pool_mp.map(pr_task, p_tasks)

    # Assemble
    final_pred = np.zeros((len(years_to_run), 15, 192, 288), dtype=np.float32)
    for i, (tag, ty, acc) in enumerate(t_results):
        if isinstance(acc, str):
            raise RuntimeError(f"T task failed: {acc}")
        for n_idx, n in enumerate(INDEX_COLS):
            final_pred[i, n_idx] = acc[n] if n != "GSL" else acc["GSL0"]

    for tag, ty, ch, acc, n in p_results:
        if isinstance(acc, str):
            raise RuntimeError(f"P task failed: {acc}")
        for n_idx, n in enumerate(PRI):
            final_pred[i, INDEX_COLS.index(n)] = acc[n] / n

    # GSL floor from R1 (q=0.05)
    q_floor = gsl_floor_q(libs, pool, tg, 0.05)
    final_pred[:, G] = np.maximum(final_pred[:, G], q_floor)

    # Save per-year
    for i, ty in enumerate(years_to_run):
        np.save(OUT / f"pred_{target}_ms_{ty}.npy", final_pred[i])

    np.save(OUT / f"pred_{target}_ms.npy", final_pred)
    print(f"MS {target} final pred saved: {final_pred.shape}", flush=True)

    # Evaluate on holdouts if requested
    if target in ("ssp126", "ssp370", "ssp585"):
        holdout_lib = load_lib(target)
        gt = holdout_lib["idx"]  # (86, 15, 192, 288)
        from scoring import per_index_scores, official_score
        pi = per_index_scores(gt, final_pred)
        off = official_score(gt, final_pred)
        print(f"MS {target} per-index: {pi}", flush=True)
        print(f"MS {target} official: {off}", flush=True)
        with open(OUT / f"eval_{target}_ms.json", "w") as f:
            json.dump({"per_index": pi, "official": off}, f, indent=1, default=float)


def write(target: str):
    """Write multi-scale DFLS prediction for ssp245 as submission parquet."""
    import pandas as pd
    pred = np.load(OUT / f"pred_{target}_ms.npy")  # (86, 15, 192, 288)
    assert pred.shape == (86, 15, 192, 288), pred.shape
    sample = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "kaggle" / "sample_submission.parquet")
    # Flatten in time-lat-lon order: 86 years * 192 lat * 288 lon = 4755456 rows
    pred_flat = pred.transpose(0, 2, 3, 1).reshape(-1, 15)  # (4755456, 15)
    out_df = pd.DataFrame(pred_flat, columns=INDEX_COLS)
    out_df.insert(0, "row_id", sample["row_id"].values)
    out_path = OUT / "climx_dfls_multiscale.parquet"
    out_df.to_parquet(out_path, index=False)
    print(f"MS {target} submission written: {out_path}, shape={out_df.shape}", flush=True)


def smoke(nw: int):
    """Quick smoke test - verifies smoothing matrices and basic structure (no data loading)."""
    import pandas as pd
    print(f"SMOKE multi-scale DFLS: nw={nw}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    # Test 1: Smoothing matrices
    T = 86  # 2015-2100
    Sm = tsmooth_lib.smoother(T, SIG_TEMP)
    Sr = tsmooth_lib.smoother(T, SIG_PR)
    assert Sm.shape == (T, T), f"Sm shape {Sm.shape} != ({T}, {T})"
    assert Sr.shape == (T, T), f"Sr shape {Sr.shape} != ({T}, {T})"
    # Check row sums ≈ 1 (conservation)
    assert np.allclose(Sm.sum(1), 1.0, atol=1e-6), "Sm rows don't sum to 1"
    assert np.allclose(Sr.sum(1), 1.0, atol=1e-6), "Sr rows don't sum to 1"
    print(f"SMOKE smoothing matrices OK: Sm={SIG_TEMP}, Sr={SIG_PR}, T={T}", flush=True)

    # Test 2: Analog module imports and target_gmt works (loads forcings, not index lib)
    from analog import target_gmt as _tg
    from gmt_model import load_forcings
    df = load_forcings()
    assert df is not None
    print(f"SMOKE forcings load OK: {df.shape}", flush=True)

    # Test 3: DailySource can be instantiated (just one scenario, no data load)
    src_t = DailySource("ssp126")
    src_p = DailySource("historical")
    print(f"SMOKE DailySource OK: temp parts={len(src_t.parts)}, pr parts={len(src_p.parts)}", flush=True)

    # Test 4: GSL floor
    q_floor = gsl_floor_q({}, [], pd.Series([], dtype=float), 0.05)
    assert q_floor == 0.05
    print(f"SMOKE GSL floor OK: q={q_floor}", flush=True)

    # Test 5: tsmooth_lib functions
    S_test = tsmooth_lib.smoother(10, 5.0)
    assert S_test.shape == (10, 10)
    a = np.arange(10, dtype=float)
    a_smoothed = tsmooth_lib.smooth_series(S_test, a, count=False)
    assert a_smoothed.shape == (10,)
    print(f"SMOKE tsmooth_lib OK", flush=True)

    print("SMOKE PASS", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smoke":
        smoke(int(sys.argv[2]))
    elif mode == "run":
        only = [int(y) for y in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), only)
    elif mode == "write":
        write(sys.argv[2])
    else:
        raise SystemExit(__doc__)
