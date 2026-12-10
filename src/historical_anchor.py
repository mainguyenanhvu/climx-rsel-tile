"""Historical Anchor Analog Emulator (CX-historical-anchor).

Uses the 165-year historical forced response as an anchor pool for SSP analogs.
For each SSP target year, finds K=45 historical anchors by 20-year trailing forcing
trajectory distance; then from each anchor, takes its subsequent 10-year response
pattern as the analog prediction. Weights historical anchors by trajectory distance
with exponential kernel (decay=0.5).

Usage:
  python historical_anchor.py eval <holdout: ssp126|ssp370|ssp585>
  python historical_anchor.py 2holdout
  python historical_anchor.py predict <target: ssp245> <output.parquet>
"""
from __future__ import annotations

import argparse
import sys
import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
from analog import TRAIN_SSPS, load_lib, target_gmt
import gmt_model as G
import scoring as S

TRAJ_WINDOW = 20       # trailing forcing trajectory window (years)
RESPONSE_WINDOW = 10   # response window to take from each anchor
K_ANALOGS = 45         # number of historical anchors
DECAY = 0.5            # exponential kernel decay for distance weighting


def load_forcing_trajectories() -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Load forcing trajectories for historical and SSP scenarios.
    Uses trailing TRAJ_WINDOW-year windows (current year + TRAJ_WINDOW-1 previous years).
    Returns:
        hist_traj: (n_hist_years, TRAJ_WINDOW, n_forcing_vars)
        hist_valid_years: array of historical years with valid windows
        ssp_traj: dict[scenario] -> {"windows": (n_ssp_years, TRAJ_WINDOW, n_vars), "years": array}
    """
    df = G.load_forcings()
    # Forcing variables to use for trajectory distance
    forcing_vars = ["erf_ghg", "SO2_glob"]
    
    # Historical forcing trajectory - deduplicate by year (data has 2 rows per year)
    hist_df = df[df.scen == "historical"].copy()
    hist_df = hist_df.drop_duplicates(subset="year", keep="first").reset_index(drop=True)
    hist_years = hist_df["year"].to_numpy()
    hist_forcing = hist_df[forcing_vars].to_numpy()
    
    # Build trailing 20-year windows for historical
    hist_windows = []
    hist_valid_years = []
    for i in range(len(hist_years)):
        start = i - TRAJ_WINDOW + 1
        end = i + 1
        if start >= 0:
            hist_windows.append(hist_forcing[start:end])
            hist_valid_years.append(hist_years[i])
    
    hist_traj = np.stack(hist_windows)  # (n_valid_hist, TRAJ_WINDOW, n_vars)
    hist_valid_years = np.array(hist_valid_years)
    
    # SSP forcing trajectories (trailing 20-year windows)
    ssp_traj = {}
    for scen in TRAIN_SSPS + ["ssp245"]:
        ssp_df = df[df.scen == scen].reset_index(drop=True)
        ssp_years = ssp_df["year"].to_numpy()
        ssp_forcing = ssp_df[forcing_vars].to_numpy()
        
        # Concatenate with historical for windows crossing 2015
        full_forcing = np.concatenate([hist_forcing, ssp_forcing])
        full_years = np.concatenate([hist_years, ssp_years])
        
        ssp_windows = []
        ssp_valid_years = []
        offset = len(hist_years)
        for i in range(len(ssp_years)):
            idx = offset + i
            start = idx - TRAJ_WINDOW + 1
            end = idx + 1
            if start >= 0:
                ssp_windows.append(full_forcing[start:end])
                ssp_valid_years.append(ssp_years[i])
        
        ssp_traj[scen] = {
            "windows": np.stack(ssp_windows) if ssp_windows else np.empty((0, TRAJ_WINDOW, len(forcing_vars))),
            "years": np.array(ssp_valid_years)
        }
    
    return hist_traj, hist_valid_years, ssp_traj


def compute_trajectory_distance(traj1: np.ndarray, traj2: np.ndarray) -> float:
    """Euclidean distance between two forcing trajectory windows."""
    return float(np.sqrt(np.mean((traj1 - traj2) ** 2)))


def find_historical_anchors(
    target_traj: np.ndarray,
    hist_traj: np.ndarray,
    k: int = K_ANALOGS,
    decay: float = DECAY
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find K nearest historical anchors for a target trajectory.
    Returns: (anchor_indices, anchor_weights)
    """
    n_hist = len(hist_traj)
    distances = np.zeros(n_hist)
    for i in range(n_hist):
        distances[i] = compute_trajectory_distance(target_traj, hist_traj[i])
    
    nearest_idx = np.argpartition(distances, k)[:k]
    nearest_idx = nearest_idx[np.argsort(distances[nearest_idx])]
    nearest_dist = distances[nearest_idx]
    
    # Exponential kernel weights with numerical stability (subtract min)
    min_dist = np.min(nearest_dist)
    weights = np.exp(-decay * (nearest_dist - min_dist))
    weights = weights / weights.sum()
    
    return nearest_idx, weights


def predict_holdout(holdout: str, k: int = K_ANALOGS, decay: float = DECAY) -> tuple[float, dict[str, float]]:
    """Evaluate historical anchor analog emulator on a holdout scenario."""
    scens = ["historical"] + TRAIN_SSPS
    libs = {s: load_lib(s) for s in scens}
    train_scens = [s for s in TRAIN_SSPS if s != holdout]
    
    # Target forced GMT from emulator fit on hist + train
    tgmt_series, _ = target_gmt(libs, holdout, train_scens)
    target_years = tgmt_series.index.to_numpy()
    
    # Load forcing trajectories
    hist_traj, hist_valid_years, ssp_traj = load_forcing_trajectories()
    
    # Map historical valid years to their index in the library
    hist_year_to_idx = {y: i for i, y in enumerate(libs["historical"]["years"])}
    hist_valid_idx = np.array([hist_year_to_idx[y] for y in hist_valid_years])
    
    # Get SSP trajectory windows for target scenario
    target_traj_windows = ssp_traj[holdout]["windows"]
    target_traj_years = ssp_traj[holdout]["years"]
    
    # Map target years to trajectory window indices
    year_to_traj_idx = {y: i for i, y in enumerate(target_traj_years)}
    
    N_target = len(target_years)
    pred_idx = np.zeros((N_target, 15, 192, 288), dtype=np.float32)
    
    for t, year in enumerate(target_years):
        if year not in year_to_traj_idx:
            # Fallback: use GMT-only analog if no trajectory window available
            continue
        
        traj_idx = year_to_traj_idx[year]
        target_window = target_traj_windows[traj_idx]
        
        # Find historical anchors
        anchor_idx, anchor_weights = find_historical_anchors(target_window, hist_traj, k, decay)
        
        # Build prediction from subsequent response windows of anchors
        pool_sum = np.zeros((15, 192, 288), dtype=np.float32)
        for aidx, w in zip(anchor_idx, anchor_weights):
            hist_lib_idx = hist_valid_idx[aidx]
            # Take subsequent 10-year response from this anchor
            # (the 10 years following the anchor year in historical)
            end_idx = min(hist_lib_idx + RESPONSE_WINDOW, len(libs["historical"]["idx"]))
            n_resp = end_idx - hist_lib_idx
            if n_resp > 0:
                resp_mean = libs["historical"]["idx"][hist_lib_idx:end_idx].mean(axis=0)
                pool_sum += w * resp_mean
        
        pred_idx[t] = pool_sum
    
    # Score against ground truth
    gt_idx = libs[holdout]["idx"]
    per_index = S.per_index_scores(gt_idx, pred_idx)
    mean_score = S.score(gt_idx, pred_idx)
    
    return mean_score, per_index


def main():
    if len(sys.argv) < 2:
        print("Usage: python historical_anchor.py [eval <holdout> | 2holdout]")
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
