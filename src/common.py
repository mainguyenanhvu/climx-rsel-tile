"""Shared paths and the wrapper around the OFFICIAL ClimX index code (external/ClimX/src, unchanged)."""
from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
# Worker pools run one process per core: single-threaded math libraries avoid oversubscription
# (measured 2026-11-16: 32 workers with default threading took 156 s/year vs 5 s/year serial).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import xarray as xr

WORK = Path(__file__).resolve().parents[1]
CLIMX_REPO = WORK / "external" / "ClimX"
DATA = Path(os.environ.get("CLIMX_DATA", WORK / "data"))  # data root: hf/full challenge data and every derived array
FULL = DATA / "hf" / "full"
DERIVED = DATA / "derived"
# xclim's numba-jitted fire index tries to cache beside the read-only conda
# package.  Point it at the row's writable workdir before importing xclim.
NUMBA_CACHE = WORK / ".numba_cache"
NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(NUMBA_CACHE))
LIB = DERIVED / "indexlib"
LIB_MONTHLY = DERIVED / "indexlib_monthly"
THRESH_NC = DERIVED / "thresholds_hist_1961_1990.nc"

sys.path.insert(0, str(CLIMX_REPO))
from src import indices_xclim as I  # noqa: E402  official index code
from src.utils.kaggle_submission import CLIMX_INDEX_COLUMNS  # noqa: E402

INDEX_COLS = list(CLIMX_INDEX_COLUMNS)
DAILY_VARS = ["tas", "tasmax", "tasmin", "pr"]
PFX = "NorESM2-MM_r1i1p1f1_with_forcing_"
SCEN_FILES = {
    "historical": [FULL / f"{PFX}hist_train_1850_1931.nc", FULL / f"{PFX}hist_train_1932_2014.nc"],
    "ssp126": [FULL / f"{PFX}train_ssp126.nc"],
    "ssp370": [FULL / f"{PFX}train_ssp370.nc"],
    "ssp585": [FULL / f"{PFX}train_ssp585.nc"],
}
SCEN_YEARS = {
    "historical": range(1850, 2015),
    "ssp126": range(2015, 2101),
    "ssp370": range(2015, 2101),
    "ssp585": range(2015, 2101),
}
# (var, quantile) pairs the official percentile indices request (WSDI, CSDI, R95p), window=5.
THRESH_SPECS = [("tasmax", 90.0), ("tasmin", 10.0), ("pr", 95.0)]
BASE_PERIOD = I.DEFAULT_BASE_PERIOD
WINDOW = 5


def _open_one(path: Path) -> xr.Dataset:
    ds = xr.open_dataset(path, decode_times=True)[DAILY_VARS]
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    if "forcing_scenario" in ds.coords:
        ds = ds.drop_vars("forcing_scenario")
    return ds


class DailySource:
    """Lazy per-file access to the daily target variables of one scenario (no dask; never concats
    lazily, which would force xarray to load whole files)."""

    def __init__(self, scen: str):
        self.parts = [_open_one(p) for p in SCEN_FILES[scen]]
        self.years = [p["time"].dt.year.values for p in self.parts]

    def year(self, year: int, prepend: int = 0) -> xr.Dataset:
        """Load `year` plus `prepend` preceding days (from the previous file if needed)."""
        for k, (ds, yrs) in enumerate(zip(self.parts, self.years)):
            idx = np.nonzero(yrs == year)[0]
            if len(idx):
                break
        else:
            raise KeyError(year)
        start = int(idx[0]) - prepend
        cur = ds.isel(time=slice(max(start, 0), int(idx[-1]) + 1)).load()
        if start < 0:
            if k > 0:
                prev = self.parts[k - 1]
                cur = xr.concat([prev.isel(time=slice(start, None)).load(), cur], dim="time")
        return cur


def open_daily(scen: str) -> DailySource:
    return DailySource(scen)


class OfficialIndexer:
    """Calls the official index functions; percentile thresholds are injected into the official
    cache from thresholds computed once by the official `_percentile_threshold` (thresholds.py)."""

    def __init__(self, thresh_nc: Path = THRESH_NC):
        self.hist_token = xr.Dataset()  # stands in for `historical_data_path`; key = id(token)
        th = xr.open_dataset(thresh_nc).load()
        key0 = I._baseline_source_key(self.hist_token)
        for var, q in THRESH_SPECS:
            da = th[f"{var}_p{int(q)}"]
            da.attrs = dict(th[f"{var}_p{int(q)}"].attrs)
            I._PERCENTILE_CACHE[(key0, var, q, BASE_PERIOD, WINDOW)] = da

    def compute(self, ds: xr.Dataset) -> dict[str, xr.DataArray]:
        out = {}
        for name, func in I.SELECTED_INDICES.items():
            params = inspect.signature(func).parameters
            kw = {"historical_data_path": self.hist_token} if "historical_data_path" in params else {}
            da = func(ds, **kw)
            # annualisation exactly as src/utils/indices_utils.format_indices
            if name in ("TXx", "Rx5day"):
                da = da.resample(time="YS").max()
            elif name == "TNn":
                da = da.resample(time="YS").min()
            out[name] = da
        return out


def annual_index_maps(indexer: OfficialIndexer, ds_year: xr.Dataset, year: int) -> np.ndarray:
    """ds_year: daily fields covering `year` (optionally preceded by a few days of year-1).
    Returns float32 (15, nlat, nlon) in INDEX_COLS order for `year` only."""
    res = indexer.compute(ds_year)
    maps = []
    for name in INDEX_COLS:
        da = res[name]
        yrs = da["time"].dt.year.values
        sel = np.nonzero(yrs == year)[0]
        if len(sel) != 1:
            raise RuntimeError(f"{name}: expected one value for {year}, got years {yrs}")
        maps.append(np.asarray(da.isel(time=int(sel[0])).transpose("lat", "lon").values, dtype=np.float32))
    return np.stack(maps)
