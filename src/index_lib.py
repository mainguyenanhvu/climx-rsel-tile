"""Index library: official ETCCDI indices and monthly means for every training year.

The default cache stores one npz per (scenario, year) under LIB/<scen>/<year>.npz:
  idx  float32 (15, 192, 288)  official indices (INDEX_COLS order)
  mean float32 (4, 192, 288)   annual means of tas, tasmax, tasmin, pr
  gmt  float64                 area-weighted (cos lat) global annual mean tas [K]

With --monthly, stores one npz per (scenario, year) under
LIB_MONTHLY/<scen>/<year>.npz:
  monthly float32 (12, 4, 192, 288)
          calendar-month means of tas, tasmax, tasmin, pr, month first

Each year is computed with the 4 preceding days prepended when they exist in the same scenario
series, so Rx5day on Jan 1-4 matches a whole-series computation; outputs are taken for `year` only.

Usage:
  python index_lib.py <n_workers> [scen ...]
  python index_lib.py <n_workers> --monthly [scen ...]
"""
from __future__ import annotations

import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import xarray as xr

from common import (
    DAILY_VARS,
    LIB,
    LIB_MONTHLY,
    SCEN_YEARS,
    OfficialIndexer,
    annual_index_maps,
    open_daily,
)

_STATE: dict = {}
PREPEND_DAYS = 4


def _init(monthly: bool = False) -> None:
    _STATE["monthly"] = monthly
    # Monthly means do not use the official index code.  Avoid loading its
    # 462 MB percentile-threshold cache once per worker for cache-only runs.
    _STATE["indexer"] = None if monthly else OfficialIndexer()
    _STATE["ds"] = {}


def _year_slice(src, year: int) -> xr.Dataset:
    return src.year(year, PREPEND_DAYS)


def _monthly_means(cur: xr.Dataset) -> np.ndarray:
    """Current calendar year -> float32 (12, 4, lat, lon)."""
    grouped = cur.groupby("time.month").mean("time")
    months = np.asarray(grouped["month"].values)
    if not np.array_equal(months, np.arange(1, 13)):
        raise RuntimeError(f"expected months 1..12, got {months.tolist()}")
    rows = []
    for month in months:
        rows.append(
            np.stack(
                [grouped[v].sel(month=month).transpose("lat", "lon").values for v in DAILY_VARS],
                axis=0,
            )
        )
    return np.stack(rows, axis=0).astype(np.float32)


def run_task(task: tuple[str, int]) -> str:
    """Compute and save one (scenario, year). Returns a status line."""
    scen, year = task
    monthly = bool(_STATE["monthly"])
    root = LIB_MONTHLY if monthly else LIB
    out = root / scen / f"{year}.npz"
    if out.exists():
        return f"skip {scen} {year}"
    try:
        t0 = time.time()
        if scen not in _STATE["ds"]:
            _STATE["ds"][scen] = open_daily(scen)
        dsy = _year_slice(_STATE["ds"][scen], year)
        cur = dsy.sel(time=dsy["time"].dt.year == year)
        if monthly:
            arr = _monthly_means(cur)
            nbad = int((~np.isfinite(arr)).sum())
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, monthly=arr, months=np.arange(1, 13, dtype=np.int16))
            tmp.rename(out)
            return f"ok {scen} {year} monthly {arr.shape} {time.time() - t0:.1f}s nonfinite={nbad}"
        idx = annual_index_maps(_STATE["indexer"], dsy, year)
        means = np.stack(
            [cur[v].mean("time").transpose("lat", "lon").values for v in DAILY_VARS]
        ).astype(np.float32)
        w = np.cos(np.deg2rad(cur["lat"].values))
        gmt = float((means[0].mean(axis=1) * w).sum() / w.sum())
        nbad = int((~np.isfinite(idx)).sum())
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, idx=idx, mean=means, gmt=gmt)
        tmp.rename(out)
        return f"ok {scen} {year} {time.time() - t0:.1f}s gmt={gmt:.3f} nonfinite={nbad}"
    except Exception:
        return f"FAIL {scen} {year}\n{traceback.format_exc()}"


def load_monthly_lib(scen: str, years: list[int] | None = None) -> np.ndarray:
    """Load monthly means as float32 (Y, 12, 4, 192, 288) in the requested year order."""
    use_years = list(SCEN_YEARS[scen]) if years is None else list(years)
    rows = []
    for year in use_years:
        path = LIB_MONTHLY / scen / f"{year}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        arr = np.load(path)["monthly"]
        if arr.ndim != 5 or arr.shape[:2] != (12, 4):
            raise RuntimeError(f"{path}: expected (12,4,lat,lon), got {arr.shape}")
        rows.append(arr)
    return np.stack(rows).astype(np.float32, copy=False)


def main() -> None:
    args = sys.argv[1:]
    monthly = "--monthly" in args
    if monthly:
        args.remove("--monthly")
    if not args:
        raise SystemExit("usage: index_lib.py <n_workers> [--monthly] [scen ...]")
    nw = int(args[0])
    scens = args[1:] or list(SCEN_YEARS)
    tasks = [(s, y) for s in scens for y in SCEN_YEARS[s]]
    with Pool(nw, initializer=_init, initargs=(monthly,)) as pool:
        failures = 0
        for msg in pool.imap_unordered(run_task, tasks):
            print(msg, flush=True)
            failures += int(msg.startswith("FAIL"))
    if failures:
        raise SystemExit(f"{failures} cache tasks failed")


if __name__ == "__main__":
    main()
