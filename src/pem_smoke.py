#!/usr/bin/env python3
"""Smoke test for PEM - tests imports, ERF computation, and Mahalanobis distance."""
import os
import sys
import numpy as np

# Set environment BEFORE importing pem
os.environ['CLIMX_ROOT'] = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/arsen_v5'
os.environ['CLIMX_DOMAIN'] = 'land'
os.environ['CLIMX_DEV'] = 'cpu'  # Use CPU for smoke test
os.environ['ERF_MODE'] = 'pergas'
os.environ['PYTHONNOUSERSITE'] = '1'

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/src')

import pem

print("Testing PEM imports...", flush=True)
print("Running smoke test...", flush=True)

# Quick test: check ERF computation
from arsen_v6 import emu as v6emu
import gm

fy, f = v6emu.forcing('ssp126')
erf = gm.erf(f)
print(f"ERF shape for ssp126: {erf.shape}", flush=True)
print(f"ERF first 3 years (first 6 cols):\n{erf[:3, :6]}", flush=True)

# Test our compute_erf_vector
erf6 = pem.compute_erf_vector(f)
print(f"compute_erf_vector shape: {erf6.shape}", flush=True)
print(f"First 3:\n{erf6[:3]}", flush=True)

# Test Mahalanobis distance computation
pool_erf, year_info = pem.build_erf_matrix(['ssp126', 'ssp370', 'ssp585'])
print(f"Pool ERF shape: {pool_erf.shape}", flush=True)
print(f"Pool size: {len(year_info)}", flush=True)

fy_t, f_t = v6emu.forcing('ssp245')
target_erf = pem.compute_erf_vector(f_t)[:86]
print(f"Target ERF shape: {target_erf.shape}", flush=True)

dist = pem.compute_mahalanobis_distances(target_erf[:1], pool_erf)
print(f"Distance shape (1 target, all pool): {dist.shape}", flush=True)
print(f"Min distance: {dist.min():.4f}, Max: {dist.max():.4f}", flush=True)

# Test K nearest selection
K = 10
idx = np.argpartition(dist[0], K)[:K]
idx = idx[np.argsort(dist[0][idx])]
print(f"K={K} nearest pool indices: {idx}", flush=True)
print(f"Corresponding years: {[year_info[i] for i in idx]}", flush=True)

print("\n=== SMOKE TEST PASSED ===", flush=True)
