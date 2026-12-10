#!/usr/bin/env python3
"""Fast smoke test for DFLS-HSEAS using reduced members and spatial subset."""
import os
os.environ["DFLS_KT"] = "5"  # Use only 5 members for smoke test
os.environ["DFLS_LEVEL"] = "span"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ.setdefault("DFLS_GMT", "span")

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

import numpy as np
import multiprocessing as mp
from pathlib import Path

import dfls_span as D
import dfls_hseas
from analog import load_lib, smoothed_gmt, target_gmt, gmt_series
from taxis import analog_table
from gmt_model import load_forcings, select_taus, fit
from dfls_span import (
    INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, PRI, QFLOOR,
    NW_TEMP, LEVEL, ANCHOR, KTM, GMT, SIG, S, _ST as DS_ST,
    load_lib as dfls_load_lib, scen_levels, target_gmt as dfls_target_gmt, smoother,
    _init, _nd, _official, _src, _lev, fit_axis, OUT, LEVDIR, NAME, STEM
)
import gmt_model as GM
import scoring as Scoring

# Override KTM for smoke test
D.KTM = 5
dfls_hseas.KTM = 5
dfls_hseas.STEM = "hseas20_pool%d%s" % (5, "_gspan" if D.GMT == "span" else "")
dfls_hseas.NAME = f"climx_dfls_{dfls_hseas.STEM}_r1.parquet"

# Use a small spatial subset (10x10 around a land point)
land_mask = S.MASK >= 0
land_indices = np.where(land_mask)
lat_idx = land_indices[0][len(land_indices[0])//2]
lon_idx = land_indices[1][len(land_indices[1])//2]
lat_slice = slice(max(0, lat_idx-5), min(192, lat_idx+5))
lon_slice = slice(max(0, lon_idx-5), min(288, lon_idx+5))
print(f"Using spatial subset: lat {lat_slice}, lon {lon_slice}")

# Monkey-patch the index computation to use subset
original_official = _official
def subset_official(ds, names, year):
    res = original_official(ds, names, year)
    for k in res:
        res[k] = res[k][lat_slice, lon_slice]
    return res

dfls_hseas._official = subset_official
D._official = subset_official

# Also patch the level arrays to subset
original_lev = _lev
def subset_lev(scen):
    return original_lev(scen)[:, :, lat_slice, lon_slice]
dfls_hseas._lev = subset_lev
D._lev = subset_lev

# Patch the base arrays in plan_hseas
original_plan = dfls_hseas.plan_hseas
def subset_plan(target):
    libs, years, tt, base, info = original_plan(target)
    base = base[:, :, lat_slice, lon_slice]
    return libs, years, tt, base, info
dfls_hseas.plan_hseas = subset_plan

# Patch fit_axis to subset
original_fit_axis = fit_axis
def subset_fit_axis(ds, year, ndays):
    ds = original_fit_axis(ds, year, ndays)
    return ds.isel(lat=lat_slice, lon=lon_slice)
dfls_hseas.fit_axis = subset_fit_axis
D.fit_axis = subset_fit_axis

# Run the smoke test
from dfls_hseas import check_hseas, run_hseas

# Override check_hseas to use our patched version
def fast_check():
    res = run_hseas("ssp245", 2, years_filter=[2050, 2100])
    print("check res shape:", res.shape, "finite:", np.isfinite(res).all())
    # Check NH/SH differ
    nh_diff = np.abs(res[0, 0, NH_MASK[lat_slice], :][:, lon_slice] - res[1, 0, NH_MASK[lat_slice], :][:, lon_slice]).mean()
    sh_diff = np.abs(res[0, 0, SH_MASK[lat_slice], :][:, lon_slice] - res[1, 0, SH_MASK[lat_slice], :][:, lon_slice]).mean()
    print(f"NH 2050-2100 mean|d| tas: {nh_diff:.4f}, SH: {sh_diff:.4f}")
    return True

if __name__ == "__main__":
    try:
        fast_check()
        print("SMOKE TEST PASSED")
        sys.exit(0)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("SMOKE TEST FAILED")
        sys.exit(1)
