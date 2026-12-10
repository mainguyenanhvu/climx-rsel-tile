#!/usr/bin/env python3
"""Smoke test for FTA - tests imports, 30D trajectory construction, and distance calculation."""
import os
import sys
import numpy as np

os.environ['CLIMX_ROOT'] = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/arsen_v5'
os.environ['CLIMX_DOMAIN'] = 'land'
os.environ['CLIMX_DEV'] = 'cpu'
os.environ['ERF_MODE'] = 'pergas'
os.environ['PYTHONNOUSERSITE'] = '1'

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/src')

import fta

print("Testing FTA imports...", flush=True)
print("Running smoke test...", flush=True)

from arsen_v6 import emu as v6emu

fy, f = v6emu.forcing('ssp126')
erf = fta.compute_erf_vector(f)
print(f"6D ERF shape for ssp126: {erf.shape}", flush=True)

traj = fta.erf_to_trajectory(erf)
print(f"30D Trajectory shape for ssp126: {traj.shape}", flush=True)
assert traj.shape == (len(erf), 30), f"Expected shape ({len(erf)}, 30), got {traj.shape}"

# Test building trajectory matrix for pool
pool_traj, year_info = fta.build_trajectory_matrix(['ssp126', 'ssp370', 'ssp585'])
print(f"Pool trajectory shape: {pool_traj.shape}", flush=True)
print(f"Pool size: {len(year_info)}", flush=True)

fy_t, f_t = v6emu.forcing('ssp245')
erf_t = fta.compute_erf_vector(f_t)[:86]
target_traj = fta.erf_to_trajectory(erf_t)
print(f"Target trajectory shape: {target_traj.shape}", flush=True)

dist = fta.compute_trajectory_distances(target_traj[:1], pool_traj)
print(f"Distance shape (1 target, pool): {dist.shape}", flush=True)
print(f"Min distance: {dist.min():.4f}, Max: {dist.max():.4f}", flush=True)

K = 10
idx = np.argpartition(dist[0], K)[:K]
idx = idx[np.argsort(dist[0][idx])]
print(f"K={K} nearest pool indices: {idx}", flush=True)
print(f"Corresponding years: {[year_info[i] for i in idx]}", flush=True)

print("\n=== SMOKE TEST PASSED ===", flush=True)
