"""Analog emulator on the test time axis (taxis).

Every SSP file, the SSP2-4.5 test forcing file included, ends on 2100-12-30: year 2100 has 364 days.
A cell whose count index is saturated (365 in 2015-2099, 364 in 2100) is a valid cell of the metric
(variance 0.0115 > 1e-6) and scores nNSE +1 only when the emulated year 2100 also has 364 days.
The emulator therefore emits daily fields on the requested axis:
  target year 2100      -> each analog template year loses its last day when it has 365;
  target years < 2100   -> a 364-day template (pool year 2100) gets its last day repeated to 365.
Indices come from the official code on those daily fields; the prediction is the unweighted mean
over the K analog realizations (same analog table as analog.py).

Usage: python taxis.py run <target: ssp245|ssp126|ssp370|ssp585> <k> <n_workers>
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

from analog import TRAIN_SSPS, analog_predict, load_lib, smoothed_gmt, target_gmt
from common import DERIVED, INDEX_COLS, OfficialIndexer, annual_index_maps, open_daily
from index_lib import PREPEND_DAYS
import scoring as S

OUT = DERIVED / "taxis"
FULL_DAYS, LAST_YEAR = 365, 2100
_ST: dict = {}


def _init() -> None:
    _ST["indexer"] = OfficialIndexer()
    _ST["ds"] = {}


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


def run_task(task: tuple[str, int, int]) -> tuple[tuple[str, int, int], np.ndarray | str]:
    scen, year, ndays = task
    try:
        t0 = time.time()
        if scen not in _ST["ds"]:
            _ST["ds"][scen] = open_daily(scen)
        ds = fit_axis(_ST["ds"][scen].year(year, PREPEND_DAYS), year, ndays)
        idx = annual_index_maps(_ST["indexer"], ds, year)
        print(f"ok {scen} {year} -> {ndays}d {time.time() - t0:.1f}s nonfinite={int((~np.isfinite(idx)).sum())}", flush=True)
        return task, idx
    except Exception:
        return task, traceback.format_exc()


def analog_table(libs: dict, pool: list[str], tg: pd.Series, k: int) -> list[list[tuple[str, int, int]]]:
    """Per target year: K (scenario, pool year, position in the stacked pool), order as analog.py."""
    scen = np.concatenate([np.full(len(libs[s]["years"]), s) for s in pool])
    yrs = np.concatenate([libs[s]["years"] for s in pool])
    lvl = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    return [[(str(scen[j]), int(yrs[j]), int(j)) for j in np.argsort(np.abs(lvl - g), kind="stable")[:k]]
            for g in tg.to_numpy()]


def run(target: str, k: int, nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    base = analog_predict(libs, pool, tg, k)
    if target == "ssp245":
        c1 = np.load(DERIVED / f"pred_ssp245_analog_ssp_k{k}.npy")
        assert np.array_equal(c1, base), "analog table differs from the graded C1 array"
    table = analog_table(libs, pool, tg, k)
    years = tg.index.to_numpy()
    want = {}
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for scen, y, _ in rows:
            have = FULL_DAYS - 1 if y == LAST_YEAR else FULL_DAYS
            if have != nd:
                want[(scen, y, nd)] = None
    print(f"{target} k={k}: {len(want)} template-years to regenerate", flush=True)
    with Pool(nw, initializer=_init) as p:
        for task, res in p.imap_unordered(run_task, sorted(want)):
            if isinstance(res, str):
                raise RuntimeError(f"task {task} failed:\n{res}")
            want[task] = res
    p_idx = np.concatenate([libs[s]["idx"] for s in pool])
    pred = base.copy()
    changed = []
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        if not any((s, y, nd) in want for s, y, _ in rows):
            continue
        pred[t] = np.mean([want.get((s, y, nd), p_idx[j]) for s, y, j in rows], axis=0, dtype=np.float32)
        changed.append(int(years[t]))
    assert np.isfinite(pred).all()
    out = OUT / f"pred_{target}_taxis_k{k}.npy"
    np.save(out, pred)
    info = {"target": target, "k": k, "regenerated": [list(x) for x in sorted(want)], "changed_target_years": changed,
            "cells_changed_2100": int((pred[-1] != base[-1]).sum())}
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        info["base"] = S.per_index_scores(gt, base)
        info["taxis"] = S.per_index_scores(gt, pred)
        info["base_mean"] = float(np.mean(list(info["base"].values())))
        info["taxis_mean"] = float(np.mean(list(info["taxis"].values())))
        print("EVAL %s k%d base %.5f taxis %.5f" % (target, k, info["base_mean"], info["taxis_mean"]))
        print(" ".join(f"{c}:{info['base'][c]:.3f}>{info['taxis'][c]:.3f}" for c in INDEX_COLS))
    (OUT / f"info_{target}_k{k}.json").write_text(json.dumps(info, indent=1))
    print("wrote", out, "changed target years", changed)


if __name__ == "__main__":
    assert sys.argv[1] == "run", __doc__
    run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
