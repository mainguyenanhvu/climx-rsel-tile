"""Minimal smoke test for dfls_so2proj: verifies imports and core logic without heavy data loading."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

import numpy as np
import time

print("Testing imports...")
from dfls_so2proj import smoother, so2_local, KT, KP, SIG, CLIP, QFLOOR, TEMP, PRI, OUT
print(f"  KT={KT}, KP={KP}, SIG={SIG}, CLIP={CLIP}, QFLOOR={QFLOOR}")
print(f"  TEMP indices: {TEMP}")
print(f"  PRI indices: {PRI}")
print(f"  OUT dir: {OUT}")

print("Testing smoother...")
t0 = time.time()
S = smoother(10, 20.0)
assert S.shape == (10, 10)
assert np.allclose(S.sum(axis=1), 1.0)
print(f"  Smoother 10x10 OK, time: {time.time()-t0:.3f}s")

print("Testing so2_local (fast path - just open dataset)...")
t0 = time.time()
import xarray as xr
from common import FULL
ds = xr.open_dataset(FULL / "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc", decode_times=False)
k = list(ds["forcing_scenario"].values).index("ssp245")
a = np.asarray(ds["SO2"].isel(forcing_scenario=k).values, dtype=np.float64)
assert a.shape == (86 * 12, 192, 288)
so2_annual = a.reshape(86, 12, 192, 288).mean(1)
assert so2_annual.shape == (86, 192, 288)
print(f"  SO2 shape OK: {so2_annual.shape}, mean={so2_annual.mean():.4f}, time: {time.time()-t0:.1f}s")

print("\nSMOKE PASS: All minimal checks successful")
