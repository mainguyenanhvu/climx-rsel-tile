"""Annual forcing summaries per scenario (hist + 4 SSPs) -> DERIVED/forcing_annual.csv.

Columns: scen, year, the 5 well-mixed GHG concentrations (yearly in the files), and for each of the
5 aerosol emission species its cos(lat)-weighted global annual mean plus northern-hemisphere mean.
Usage: python forcing_summary.py [ssp|hist]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import xarray as xr

from common import DERIVED, FULL, PFX, SCEN_FILES

GHG = ["CO2_LBC", "N2O_LBC", "CH4_LBC", "CFC11eq_LBC", "CF2CL2_LBC"]
AER = ["BC_AX", "BC_N", "SO2", "SO4_PR", "OM_NI"]


def summarise(ds: xr.Dataset, scen: str) -> pd.DataFrame:
    """Annual GHG concentrations and aerosol global/NH means for one scenario."""
    if "forcing_scenario" in ds.dims:
        ds = ds.sel(forcing_scenario=scen) if scen in ds["forcing_scenario"].values else ds.isel(forcing_scenario=0)
    years = ds["time_year"].dt.year.values
    df = pd.DataFrame({"scen": scen, "year": years})
    for v in GHG:
        df[v] = np.asarray(ds[v].values, dtype=np.float64).ravel()
    w = xr.DataArray(np.cos(np.deg2rad(ds["lat"].values)), dims="lat", coords={"lat": ds["lat"]})
    nh = (ds["lat"] > 0)
    for v in AER:
        da = ds[v]
        g = (da.mean("lon") * w).sum("lat") / w.sum()
        n = (da.mean("lon") * w).where(nh).sum("lat") / w.where(nh).sum()
        gy = g.groupby("time_month.year").mean().values
        ny = n.groupby("time_month.year").mean().values
        df[f"{v}_glob"] = gy
        df[f"{v}_nh"] = ny
    return df


def main() -> None:
    which = sys.argv[1]
    frames = []
    if which == "ssp":
        ds = xr.open_dataset(FULL / f"{PFX}forcings_all.nc")
        for s in ds["forcing_scenario"].values:
            frames.append(summarise(ds, str(s)))
        out = DERIVED / "forcing_annual_ssp.csv"
    else:
        for p in SCEN_FILES["historical"]:
            frames.append(summarise(xr.open_dataset(p), "historical"))
        out = DERIVED / "forcing_annual_hist.csv"
    DERIVED.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
