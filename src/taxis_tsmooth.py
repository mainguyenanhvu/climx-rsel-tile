"""R1 taxis analog emulator with sigma-20 daily-field temporal smoothing on temperature variables.

This brings the tsmooth20 index-map smoothing gain (+0.00596 vs R1) to the daily-field level
where it is eligible. Smoothing is applied to tas, tasmax, tasmin daily fields of each analog
template year before index computation. pr is not smoothed.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter1d

from analog import TRAIN_SSPS, analog_predict, load_lib, smoothed_gmt, target_gmt
from common import DERIVED, INDEX_COLS, OfficialIndexer, annual_index_maps, open_daily
from index_lib import PREPEND_DAYS
import scoring as S

OUT = DERIVED / "taxis_tsmooth"
FULL_DAYS, LAST_YEAR = 365, 2100
SMOOTH_SIGMA = 20.0  # sigma in days, matching tsmooth20 and DFLS20
_ST: dict = {}


def _init() -> None:
    _ST["indexer"] = OfficialIndexer()
    _ST["ds"] = {}


def _ensure_init() -> None:
    """Ensure _ST is initialized (for non-pool runs like smoke test)."""
    if "indexer" not in _ST:
        _init()


def fit_axis(ds: xr.Dataset, year: int, ndays: int) -> xr.Dataset:
    """Daily fields of `year` (plus prepended days) cut or padded to `ndays` days in `year`."""
    n = int((ds["time"].dt.year == year).sum())
    if n == ndays:
        return ds
    if n == ndays + 1:
        return ds.isel(time=slice(0, -1))
    if n == ndays - 1:
        last = ds.isel(time=[-1])
        return xr.concat([ds, last.assign_coords(time=last["time"] + pd.Timedelta(days=1))], dim="time")
    raise ValueError(f"year {year}: {n} days cannot become {ndays}")


def smooth_daily_fields(ds: xr.Dataset) -> xr.Dataset:
    """Apply Gaussian temporal smoothing (sigma=20 days) to tas, tasmax, tasmin along time axis.
    
    Operates per grid cell. Uses mode='nearest' to preserve edges.
    pr is not smoothed.
    """
    out = {}
    for var in ["tas", "tasmax", "tasmin"]:
        # ds[var] shape: (time, lat, lon)
        data = ds[var].values  # (T, lat, lon)
        T, lat, lon = data.shape
        smoothed = np.empty_like(data)
        for i in range(lat):
            for j in range(lon):
                smoothed[:, i, j] = gaussian_filter1d(data[:, i, j], sigma=SMOOTH_SIGMA, mode="nearest")
        out[var] = xr.DataArray(smoothed, dims=ds[var].dims, coords=ds[var].coords, attrs=ds[var].attrs)
    # pr unchanged
    out["pr"] = ds["pr"]
    return xr.Dataset(out, coords=ds.coords, attrs=ds.attrs)


def run_task(task: tuple[str, int, int]) -> tuple[tuple[str, int, int], np.ndarray | str]:
    scen, year, ndays = task
    try:
        _ensure_init()
        t0 = time.time()
        if scen not in _ST["ds"]:
            _ST["ds"][scen] = open_daily(scen)
        ds = fit_axis(_ST["ds"][scen].year(year, PREPEND_DAYS), year, ndays)
        # Apply daily-field temporal smoothing to temperature variables
        ds = smooth_daily_fields(ds)
        idx = annual_index_maps(_ST["indexer"], ds, year)
        print(f"ok {scen} {year} -> {ndays}d {time.time() - t0:.1f}s nonfin={int(~np.isfinite(idx).sum())}", flush=True)
        return task, idx.astype(np.float32)
    except Exception:
        return task, traceback.format_exc()


def analog_table(libs: dict, pool: list[str], tg: pd.Series, k: int) -> list[list[tuple[str, int, int]]]:
    """For each target year, k nearest (scenario, year, lib_index) by |smoothed_gmt - target_gmt|."""
    table = []
    for t, (ty, tg_val) in enumerate(tg.items()):
        cand = []
        for s in pool:
            sg = smoothed_gmt(libs, s)
            for i, (y, g) in enumerate(zip(libs[s]["years"], sg)):
                if not np.isfinite(g):
                    continue
                cand.append((abs(g - tg_val), s, y, i))
        cand.sort(key=lambda x: x[0])
        table.append([(s, y, i) for _, s, y, i in cand[:k]])
    return table


def run(target: str, k: int, n_workers: int) -> None:
    """Run ssp245 test target with K nearest analogs."""
    train = [s for s in TRAIN_SSPS if s != target]
    libs = {s: load_lib(s) for s in ["historical"] + [target] + train}
    tg, _ = target_gmt(libs, target, train)
    table = analog_table(libs, ["historical"] + train, tg, k)
    years = tg.index.to_numpy()
    want = {}
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for scen, y, _ in rows:
            have = FULL_DAYS - 1 if y == LAST_YEAR else FULL_DAYS
            if have != nd:
                want[(scen, y, nd)] = None
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(n_workers, initializer=_init) as p:
        for task, res in p.imap_unordered(run_task, sorted(want)):
            if isinstance(res, str):
                raise RuntimeError(f"task {task} failed:\n{res}")
            want[task] = res
    pred = np.zeros((len(years), len(INDEX_COLS), 192, 288), dtype=np.float32)
    p_idx = np.concatenate([libs[s]["idx"] for s in ["historical"] + train])
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        pred[t] = np.mean([want.get((s, y, nd), p_idx[j]) for s, y, j in rows], axis=0, dtype=np.float32)
    np.save(OUT / f"pred_ssp245_taxis_tsmooth_k{k}.npy", pred)
    print(f"saved pred_ssp245_taxis_tsmooth_k{k}.npy shape={pred.shape}")


def loso(holdout: str) -> None:
    """Leave-one-scenario-out evaluation on training scenarios."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical", holdout] + train}
    gt = libs[holdout]["idx"]
    tg, _ = target_gmt(libs, holdout, train)
    for k in [45]:  # R1 uses K45 for temperature
        table = analog_table(libs, ["historical"] + train, tg, k)
        years = tg.index.to_numpy()
        want = {}
        for t, rows in enumerate(table):
            nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
            for scen, y, _ in rows:
                have = FULL_DAYS - 1 if y == LAST_YEAR else FULL_DAYS
                if have != nd:
                    want[(scen, y, nd)] = None
        with Pool(4, initializer=_init) as p:
            for task, res in p.imap_unordered(run_task, sorted(want)):
                if isinstance(res, str):
                    raise RuntimeError(f"task {task} failed:\n{res}")
                want[task] = res
        p_idx = np.concatenate([libs[s]["idx"] for s in ["historical"] + train])
        pred = np.zeros_like(gt)
        for t, rows in enumerate(table):
            nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
            pred[t] = np.mean([want.get((s, y, nd), p_idx[j]) for s, y, j in rows], axis=0, dtype=np.float32)
        scores = S.per_index_scores(gt, pred)
        mean_score = float(np.mean(list(scores.values())))
        print(f"EVAL taxis_tsmooth 2-holdout {holdout} k={k} mean={mean_score:.5f}")
        print(" ".join(f"{c}:{scores[c]:.5f}" for c in INDEX_COLS))
        (OUT / f"loso_{holdout}_k{k}.json").write_text(json.dumps({"scores": scores, "mean": mean_score}, indent=1))


def write_submission(k: int = 45) -> None:
    """Write ssp245 submission parquet for the smoothed taxis carrier."""
    from write_submission import write_submission as write_sub
    pred = np.load(OUT / f"pred_ssp245_taxis_tsmooth_k{k}.npy")
    out_path = OUT / f"climx_taxis_tsmooth_k{k}.parquet"
    write_sub(pred, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    if mode == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "loso":
        loso(sys.argv[2])
    elif mode == "write":
        write_submission(int(sys.argv[2]) if len(sys.argv) > 2 else 45)
    else:
        raise SystemExit(__doc__)
