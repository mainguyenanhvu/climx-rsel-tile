"""Forcing-Regime Stratified Analog Emulator (CX-forcing-regime).

Stratify the analog pool into discrete forcing regimes based on SO2 forcing quartiles.
For each target year, select analogs only from the matching regime. This captures
non-linear aerosol forcing responses without continuous weighting complexity.

Usage:
  python forcing_regime_analog.py eval <holdout: ssp126|ssp370|ssp585>
  python forcing_regime_analog.py 2holdout
"""
from __future__ import annotations

import sys
import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
from analog import TRAIN_SSPS, load_lib, target_gmt, smoothed_gmt
import gmt_model as G
import scoring as S

K_ANALOGS = 45
N_REGIMES = 4  # SO2 quartiles


def load_forcing_data() -> tuple[dict, dict]:
    """Load GMT and SO2 forcing for all scenarios."""
    df = G.load_forcings()
    
    # Historical - deduplicate
    hist_df = df[df.scen == "historical"].copy()
    hist_df = hist_df.drop_duplicates(subset="year", keep="first").reset_index(drop=True)
    hist_years = hist_df["year"].to_numpy()
    hist_gmt = hist_df["erf_ghg"].to_numpy()  # Use GHG ERF as GMT proxy
    hist_so2 = hist_df["SO2_glob"].to_numpy()
    
    # SSP
    ssp_data = {}
    for scen in TRAIN_SSPS + ["ssp245"]:
        ssp_df = df[df.scen == scen].reset_index(drop=True)
        ssp_years = ssp_df["year"].to_numpy()
        ssp_gmt = ssp_df["erf_ghg"].to_numpy()
        ssp_so2 = ssp_df["SO2_glob"].to_numpy()
        ssp_data[scen] = {"years": ssp_years, "gmt": ssp_gmt, "so2": ssp_so2}
    
    return {"years": hist_years, "gmt": hist_gmt, "so2": hist_so2}, ssp_data


def compute_so2_quartiles(hist_so2: np.ndarray) -> np.ndarray:
    """Compute SO2 quartile boundaries from historical data."""
    return np.percentile(hist_so2, [25, 50, 75])


def assign_regime(so2_val: float, quartiles: np.ndarray) -> int:
    """Assign regime index (0-3) based on SO2 quartiles."""
    if so2_val <= quartiles[0]:
        return 0
    elif so2_val <= quartiles[1]:
        return 1
    elif so2_val <= quartiles[2]:
        return 2
    else:
        return 3


def build_pool(libs: dict, train_scens: list[str], hist_data: dict, ssp_data: dict, quartiles: np.ndarray):
    """Build regime-stratified analog pool."""
    pool_by_regime = {r: {"vecs": [], "meta": [], "idx": []} for r in range(N_REGIMES)}
    
    # Historical
    gmt_smooth = smoothed_gmt(libs, "historical")
    for i, y in enumerate(libs["historical"]["years"]):
        if i < len(gmt_smooth):
            regime = assign_regime(hist_data["so2"][i], quartiles)
            pool_by_regime[regime]["vecs"].append([gmt_smooth[i], hist_data["so2"][i]])
            pool_by_regime[regime]["meta"].append(("historical", int(y), i))
            pool_by_regime[regime]["idx"].append(libs["historical"]["idx"][i])
    
    # Training SSPs
    for scen in train_scens:
        gmt_smooth = smoothed_gmt(libs, scen)
        for i, y in enumerate(libs[scen]["years"]):
            if i < len(gmt_smooth):
                regime = assign_regime(ssp_data[scen]["so2"][i], quartiles)
                pool_by_regime[regime]["vecs"].append([gmt_smooth[i], ssp_data[scen]["so2"][i]])
                pool_by_regime[regime]["meta"].append((scen, int(y), i))
                pool_by_regime[regime]["idx"].append(libs[scen]["idx"][i])
    
    # Convert to arrays
    for r in range(N_REGIMES):
        if pool_by_regime[r]["vecs"]:
            pool_by_regime[r]["vecs"] = np.array(pool_by_regime[r]["vecs"])
            pool_by_regime[r]["idx"] = np.stack(pool_by_regime[r]["idx"])
        else:
            pool_by_regime[r]["vecs"] = np.empty((0, 2))
            pool_by_regime[r]["idx"] = np.empty((0, 15, 192, 288))
    
    return pool_by_regime


def predict_holdout(holdout: str, k: int = K_ANALOGS) -> tuple[float, dict[str, float]]:
    """Evaluate forcing-regime analog emulator on a holdout scenario."""
    scens = ["historical"] + TRAIN_SSPS
    libs = {s: load_lib(s) for s in scens}
    train_scens = [s for s in TRAIN_SSPS if s != holdout]
    
    # Target forced GMT from emulator
    tgmt_series, _ = target_gmt(libs, holdout, train_scens)
    target_years = tgmt_series.index.to_numpy()
    target_gmt = tgmt_series.to_numpy()
    
    # Load forcing data
    hist_data, ssp_data = load_forcing_data()
    
    # Compute SO2 quartiles from historical
    quartiles = compute_so2_quartiles(hist_data["so2"])
    print(f"SO2 quartiles: {quartiles}", flush=True)
    
    # Build regime-stratified pool
    pool_by_regime = build_pool(libs, train_scens, hist_data, ssp_data, quartiles)
    
    # Target SO2
    target_so2 = ssp_data[holdout]["so2"]
    year_to_so2_idx = {y: i for i, y in enumerate(SCEN_YEARS[holdout])}
    
    N_target = len(target_years)
    pred_idx = np.zeros((N_target, 15, 192, 288), dtype=np.float32)
    
    for t, year in enumerate(target_years):
        if year not in year_to_so2_idx:
            continue
        
        so2_idx = year_to_so2_idx[year]
        if so2_idx >= len(target_so2):
            continue
        
        target_so2_val = target_so2[so2_idx]
        target_gmt_val = target_gmt[t]
        regime = assign_regime(target_so2_val, quartiles)
        
        pool_vecs = pool_by_regime[regime]["vecs"]
        pool_idx = pool_by_regime[regime]["idx"]
        
        if len(pool_vecs) == 0:
            # Fallback: use all regimes
            all_vecs = np.concatenate([pool_by_regime[r]["vecs"] for r in range(N_REGIMES)])
            all_idx = np.concatenate([pool_by_regime[r]["idx"] for r in range(N_REGIMES)])
            pool_vecs, pool_idx = all_vecs, all_idx
        
        k_eff = min(k, len(pool_vecs))
        if k_eff == 0:
            continue
        
        # Compute distances in (GMT, SO2) space
        target_vec = np.array([target_gmt_val, target_so2_val])
        diff = pool_vecs - target_vec
        dist = np.sqrt(np.mean(diff ** 2, axis=1))
        
        # Find K nearest
        nearest_idx = np.argpartition(dist, k_eff)[:k_eff]
        nearest_idx = nearest_idx[np.argsort(dist[nearest_idx])]
        
        # Average predictions
        pool_sum = np.zeros((15, 192, 288), dtype=np.float32)
        for idx in nearest_idx:
            pool_sum += pool_idx[idx]
        pred_idx[t] = pool_sum / k_eff
    
    # Score against ground truth
    gt_idx = libs[holdout]["idx"]
    per_index = S.per_index_scores(gt_idx, pred_idx)
    mean_score = S.score(gt_idx, pred_idx)
    
    return mean_score, per_index


def main():
    if len(sys.argv) < 2:
        print("Usage: python forcing_regime_analog.py [eval <holdout> | 2holdout]")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "eval":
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
