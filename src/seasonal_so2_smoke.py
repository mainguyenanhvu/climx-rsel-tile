"""Smoke test for CX-seasonal-so2-weighting: build cache on first 11 years historical + 11 years SSP and run minimal eval."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

PY = "/home/vumna/anaconda3/envs/climx/bin/python"
SRC = Path(__file__).resolve().parent
OUT = SRC.parent / "out"

def run(cmd: list[str]) -> int:
    print(f">>> {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=SRC).returncode

def main():
    # 1. Build custom smoke cache (11 historical years + 11 years each SSP)
    print("=== Building custom smoke cache ===", flush=True)
    rc = run([PY, "-c", f'''
import sys
sys.path.insert(0, "{SRC}")
import seasonal_so2_analog as ssa
import pandas as pd
from pathlib import Path
from netCDF4 import Dataset
import numpy as np

# Build custom smoke cache with 11 historical years + 11 SSP years
masks, weights = ssa.region_masks()
frames = []

# Historical: 11 years (1850-1860)
with Dataset(ssa.SO2_HIST_NC) as ds:
    so2_hist = ds.variables["SO2"][0]
    years = list(range(1850, 1861))  # 11 years
    seasonal = ssa.seasonal_region_means_annual(so2_hist, masks, weights)
    seasonal = seasonal[:11]
    for i, y in enumerate(years):
        row = {{"scenario": "historical", "year": y}}
        for r in range(ssa.N_REGIONS):
            row[f"so2_jja_r{{r}}"] = seasonal[i, 0, r]
        for r in range(ssa.N_REGIONS):
            row[f"so2_djf_r{{r}}"] = seasonal[i, 1, r]
        frames.append(row)

# SSPs: 11 years each (2015-2025)
with Dataset(ssa.SO2_SSP_NC) as ds:
    so2_all = ds.variables["SO2"]
    for scen in ["ssp126", "ssp370", "ssp585"]:
        nc_idx = ssa.SSP_NC_IDX[scen]
        so2_scen = so2_all[nc_idx]
        years = list(range(2015, 2026))  # 11 years
        seasonal = ssa.seasonal_region_means_annual(so2_scen, masks, weights)
        seasonal = seasonal[:11]
        for i, y in enumerate(years):
            row = {{"scenario": scen, "year": y}}
            for r in range(ssa.N_REGIONS):
                row[f"so2_jja_r{{r}}"] = seasonal[i, 0, r]
            for r in range(ssa.N_REGIONS):
                row[f"so2_djf_r{{r}}"] = seasonal[i, 1, r]
            frames.append(row)

# ssp245 test: 11 years
with Dataset(ssa.SO2_TEST_NC) as ds:
    so2_test = ds.variables["SO2"][0]
    years = list(range(2015, 2026))
    seasonal = ssa.seasonal_region_means_annual(so2_test, masks, weights)
    seasonal = seasonal[:11]
    for i, y in enumerate(years):
        row = {{"scenario": "ssp245", "year": y}}
        for r in range(ssa.N_REGIONS):
            row[f"so2_jja_r{{r}}"] = seasonal[i, 0, r]
        for r in range(ssa.N_REGIONS):
            row[f"so2_djf_r{{r}}"] = seasonal[i, 1, r]
        frames.append(row)

df = pd.DataFrame(frames)
cache_path = Path("{OUT}/seasonal_so2/smoke_seasonal_so2_annual.parquet")
cache_path.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(cache_path, index=False)
print(f"Custom smoke cache: {{len(df)}} rows")
'''
    ])
    if rc != 0:
        print("FAIL: build-cache", flush=True)
        return rc

    # 2. Run minimal evaluation
    print("=== Running minimal smoke eval ===", flush=True)
    
    test_script = f'''
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, "{SRC}")
from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
import analog_pergas as ap
import gmt_model as G
import scoring as S
import seasonal_so2_analog as ssa

# Load smoke cache
cache_path = Path("{OUT}/seasonal_so2/smoke_seasonal_so2_annual.parquet")
so2_cache = pd.read_parquet(cache_path)
print(f"Smoke cache: {{len(so2_cache)}} rows", flush=True)

# Determine available years per scenario from cache
cache_years = {{}}
for scen in so2_cache["scenario"].unique():
    cache_years[scen] = sorted(so2_cache[so2_cache["scenario"] == scen]["year"].tolist())
    print(f"  {{scen}}: {{cache_years[scen]}}", flush=True)

# Load minimal libs - only years that exist in cache
holdout = "ssp126"
train = ["ssp370", "ssp585"]
need = ["historical", holdout] + train
libs = {{}}
for s in need:
    years = cache_years[s]
    idx, gmt, mean = [], [], []
    for y in years:
        z = np.load(LIB / s / f"{{y}}.npz")
        idx.append(z["idx"])
        gmt.append(float(z["gmt"]))
        mean.append(z["mean"])
    libs[s] = {{"years": np.array(years), "idx": np.stack(idx), "gmt": np.array(gmt), "mean": np.stack(mean)}}

# Load forcing data and filter to cached years
df = G.load_forcings()
for scen in need:
    mask = df["scen"] == scen
    df = df[~mask | df["year"].isin(cache_years[scen])]

# Compute forcing vectors
vecs = ssa.forcing_vectors_seasonal(df, libs, so2_cache)
print(f"Vector shapes:", flush=True)
for scen, vec in vecs.items():
    print(f"  {{scen}}: {{vec.shape}}")
    print(f"  NaN count: {{np.isnan(vec).sum()}}")

# Test distance computation
weights = np.ones(98)
weights[6:] = 0.35
pool_scens = ["historical"] + train
pool_vecs = np.concatenate([vecs[s] for s in pool_scens], axis=0)
pool_idx = np.concatenate([libs[s]["idx"] for s in pool_scens], axis=0)
tgt_vecs = vecs[holdout]
tgt_idx = libs[holdout]["idx"]

print(f"Pool: {{pool_vecs.shape}}, Target: {{tgt_vecs.shape}}", flush=True)

# Stride-5 on available years
stride_mask = np.arange(len(tgt_vecs)) % 5 == 0
tgt_v_sub = tgt_vecs[stride_mask]
tgt_i_sub = tgt_idx[stride_mask]

diff = tgt_v_sub[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]
dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))
print(f"Distance matrix: {{dist.shape}}", flush=True)
print(f"Sample distances: {{dist[0, :5]}}", flush=True)

nn_idx = np.argpartition(dist, 2, axis=1)[:, :2]
pred = np.mean(pool_idx[nn_idx], axis=1)
score = S.score(tgt_i_sub, pred)
print(f"Smoke score (K=2): {{score:.5f}}", flush=True)

# Verify finite
assert np.isfinite(pred).all(), "Non-finite predictions"
assert np.isfinite(score), "Non-finite score"
print("SMOKE TEST PASSED", flush=True)

# Write result
out_dir = Path("{OUT}/seasonal_so2")
out_dir.mkdir(parents=True, exist_ok=True)
res = {{"smoke": "PASS", "score": float(score), "vec_shapes": {{s: v.shape for s, v in vecs.items()}}}}
(out_dir / "eval_seasonal_so2_smoke.json").write_text(json.dumps(res, indent=1, default=float))
'''
    
    rc = run([PY, "-c", test_script])
    if rc != 0:
        print("FAIL: minimal eval", flush=True)
        return rc

    print("=== SMOKE PASSED ===", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
