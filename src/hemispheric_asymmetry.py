"""Hemispheric Asymmetry Analog Emulator (CX-hemispheric-asymmetry).

Inter-hemispheric temperature contrast (NH-SH difference) drives ITCZ position,
cross-equatorial heat transport, and regional precipitation extremes. Adding
hemispheric contrast as a forcing dimension selects analogs with matched ITCZ
dynamics, lifting precipitation indices where aerosol forcing creates strong
NH-SH asymmetry.

Usage:
  python hemispheric_asymmetry.py eval <holdout: ssp126|ssp370|ssp585>
  python hemispheric_asymmetry.py 2holdout
  python hemispheric_asymmetry.py compute_hc
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS, DAILY_VARS, FULL, open_daily
from analog import TRAIN_SSPS, load_lib, target_gmt, smoothed_gmt
import gmt_model as G
import scoring as S

K_ANALOGS = 45
W_HC = 1.0  # weight for hemispheric contrast dimension
HC_FILE = DERIVED / "hemispheric_contrast.npz"


def compute_hemispheric_contrast() -> dict[str, np.ndarray]:
    """Compute annual NH-SH tas contrast from daily data for all scenarios."""
    if HC_FILE.exists():
        data = np.load(HC_FILE)
        return {k: data[k] for k in data.files}
    
    hc_dict = {}
    for scen in ["historical"] + TRAIN_SSPS + ["ssp245"]:
        print(f"Computing hemispheric contrast for {scen}...", flush=True)
        ds = open_daily(scen)
        years = list(SCEN_YEARS[scen])
        hc_vals = []
        
        for y in years:
            ds_year = ds.year(y)
            tas = ds_year["tas"]
            # NH: lat >= 0, SH: lat < 0
            nh_mask = tas.lat >= 0
            sh_mask = tas.lat < 0
            nh_mean = tas.where(nh_mask).mean(dim=["lat", "lon", "time"])
            sh_mean = tas.where(sh_mask).mean(dim=["lat", "lon", "time"])
            hc_vals.append(float(nh_mean - sh_mean))
        
        hc_dict[scen] = np.array(hc_vals)
        print(f"  {scen}: {len(hc_vals)} years, range [{np.min(hc_vals):.4f}, {np.max(hc_vals):.4f}]", flush=True)
    
    # Save for future use
    np.savez(HC_FILE, **hc_dict)
    print(f"Saved hemispheric contrast to {HC_FILE}", flush=True)
    return hc_dict


def load_hemispheric_contrast() -> dict[str, np.ndarray]:
    """Load precomputed hemispheric contrast."""
    if HC_FILE.exists():
        data = np.load(HC_FILE)
        return {k: data[k] for k in data.files}
    return compute_hemispheric_contrast()


def build_pool_vectors(libs: dict, hc_dict: dict, train_scens: list[str]) -> tuple[np.ndarray, list, np.ndarray, np.ndarray]:
    """
    Build 7D forcing vectors for pool: [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global, HC].
    Returns: (pool_vecs, pool_meta, pool_gmt_smooth, pool_hc)
    """
    from analog_pergas import forcing_vectors
    import gmt_model as G
    
    df = G.load_forcings()
    # Get 6D per-gas vectors from analog_pergas
    vecs_6d = forcing_vectors(df, libs)
    
    pool_vecs = []
    pool_meta = []
    pool_gmt = []
    pool_hc = []
    
    for scen in ["historical"] + train_scens:
        gmt_smooth = smoothed_gmt(libs, scen)
        hc = hc_dict[scen]
        
        for i, y in enumerate(libs[scen]["years"]):
            if i < len(gmt_smooth) and i < len(hc):
                base_vec = vecs_6d[scen][i] if scen in vecs_6d and i < len(vecs_6d[scen]) else np.zeros(6)
                vec_7d = np.append(base_vec, hc[i] * W_HC)
                pool_vecs.append(vec_7d)
                pool_meta.append((scen, int(y), i))
                pool_gmt.append(gmt_smooth[i])
                pool_hc.append(hc[i])
    
    return np.array(pool_vecs), pool_meta, np.array(pool_gmt), np.array(pool_hc)


def build_target_vectors(libs: dict, hc_dict: dict, holdout: str, train_scens: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Build 7D forcing vectors for target scenario using emulator GMT.
    Returns: (target_vecs, target_years)
    """
    from analog_pergas import forcing_vectors
    import gmt_model as G
    
    df = G.load_forcings()
    vecs_6d = forcing_vectors(df, libs)
    
    # Target forced GMT from emulator
    tgmt_series, _ = target_gmt(libs, holdout, train_scens)
    target_years = tgmt_series.index.to_numpy()
    target_gmt = tgmt_series.to_numpy()
    
    # Target HC from precomputed
    target_hc = hc_dict[holdout]
    year_to_hc_idx = {y: i for i, y in enumerate(SCEN_YEARS[holdout])}
    
    target_vecs = []
    for y in target_years:
        if y in year_to_hc_idx:
            hc_idx = year_to_hc_idx[y]
            if hc_idx < len(target_hc):
                # Find 6D vector for this year in holdout scenario
                if holdout in vecs_6d:
                    scen_years = libs[holdout]["years"]
                    vec_idx = np.where(scen_years == y)[0]
                    if len(vec_idx) > 0 and vec_idx[0] < len(vecs_6d[holdout]):
                        base_vec = vecs_6d[holdout][vec_idx[0]]
                    else:
                        base_vec = np.zeros(6)
                else:
                    base_vec = np.zeros(6)
                vec_7d = np.append(base_vec, target_hc[hc_idx] * W_HC)
                target_vecs.append(vec_7d)
            else:
                target_vecs.append(np.zeros(7))
        else:
            target_vecs.append(np.zeros(7))
    
    return np.array(target_vecs), target_years


def predict_holdout(holdout: str, k: int = K_ANALOGS, w_hc: float = W_HC) -> tuple[float, dict[str, float]]:
    """Evaluate hemispheric asymmetry analog emulator on a holdout scenario."""
    scens = ["historical"] + TRAIN_SSPS
    libs = {s: load_lib(s) for s in scens}
    train_scens = [s for s in TRAIN_SSPS if s != holdout]
    
    # Load hemispheric contrast
    hc_dict = load_hemispheric_contrast()
    
    # Build pool vectors (7D)
    pool_vecs, pool_meta, pool_gmt, pool_hc = build_pool_vectors(libs, hc_dict, train_scens)
    
    # Build target vectors (7D)
    target_vecs, target_years = build_target_vectors(libs, hc_dict, holdout, train_scens)
    
    # Pool indices
    pool_idx = np.concatenate([libs[scen]["idx"] for scen in ["historical"] + train_scens])
    
    N_target = len(target_years)
    pred_idx = np.zeros((N_target, 15, 192, 288), dtype=np.float32)
    
    for t in range(N_target):
        tgt_vec = target_vecs[t]
        if np.all(tgt_vec == 0):
            continue
        
        # Compute distances
        diff = pool_vecs - tgt_vec
        dist = np.sqrt(np.mean(diff ** 2, axis=1))
        
        # Find K nearest
        nearest_idx = np.argpartition(dist, k)[:k]
        nearest_idx = nearest_idx[np.argsort(dist[nearest_idx])]
        
        # Average predictions
        pool_sum = np.zeros((15, 192, 288), dtype=np.float32)
        for idx in nearest_idx:
            pool_sum += pool_idx[idx]
        pred_idx[t] = pool_sum / k
    
    # Score against ground truth
    gt_idx = libs[holdout]["idx"]
    per_index = S.per_index_scores(gt_idx, pred_idx)
    mean_score = S.score(gt_idx, pred_idx)
    
    return mean_score, per_index


def main():
    if len(sys.argv) < 2:
        print("Usage: python hemispheric_asymmetry.py [eval <holdout> | 2holdout | compute_hc]")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "compute_hc":
        compute_hemispheric_contrast()
    elif cmd == "eval":
        holdout = sys.argv[2] if len(sys.argv) > 2 else "ssp126"
        score, per_idx = predict_holdout(holdout)
        print(f"Holdout {holdout} mean nNSE: {score:.5f}")
        for col, val in per_idx.items():
            print(f"  {col:8s}: {val:.5f}")
    elif cmd == "2holdout":
        s126_score, _ = predict_holdout("ssp126")
        s370_score, _ = predict_holdout("ssp370")
        mean2 = (s126_score + s370_score) / 2.0
        print(f"2-Holdout Mean nNSE: {mean2:.5f} (ssp126: {s126_score:.5f}, ssp370: {s370_score:.5f})")
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
