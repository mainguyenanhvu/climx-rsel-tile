"""Compute the official day-of-year percentile thresholds (hist 1961-1990, window 5) once.

Calls the official `indices_xclim._percentile_threshold` on the historical dataset, exactly as the
official pipeline does when it passes `dataset.hist` as `historical_data_path`.
"""
from __future__ import annotations

import sys
import time

import xarray as xr

from common import BASE_PERIOD, DERIVED, SCEN_FILES, THRESH_NC, THRESH_SPECS, WINDOW, I


def main() -> None:
    """Write THRESH_NC with variables `<var>_p<q>` (dayofyear, lat, lon)."""
    DERIVED.mkdir(parents=True, exist_ok=True)
    hist = xr.open_dataset(SCEN_FILES["historical"][1], chunks={"time": 365, "lat": 24})
    hist = hist[[v for v, _ in THRESH_SPECS]]
    if "forcing_scenario" in hist.dims:
        hist = hist.isel(forcing_scenario=0, drop=True)
    hist = hist.sel(time=slice(*BASE_PERIOD)).chunk({"time": -1, "lat": 8})
    out = {}
    for var, q in THRESH_SPECS:
        t0 = time.time()
        da = I._percentile_threshold(var, q, hist, BASE_PERIOD, WINDOW)
        out[f"{var}_p{int(q)}"] = da.load()
        print(var, q, dict(da.sizes), f"{time.time() - t0:.0f}s", da.attrs.get("units"), flush=True)
    ds = xr.Dataset(out)
    ds.to_netcdf(THRESH_NC)
    print("wrote", THRESH_NC, file=sys.stderr)


if __name__ == "__main__":
    main()
