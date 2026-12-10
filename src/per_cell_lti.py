"""Per-cell LTI (Linear Time-Invariant) impulse response emulator for ClimX (CX-per-cell-lti-level).

Estimates per-cell step response via ridge-regularized deconvolution on the 165-year historical
forcing time series (ERF_ghg, SO2_glob) and 15-index annual responses from the analog library.
Applies estimated LTI filter to test forcing trajectories to predict per-cell annual index levels.
Blends with R1 analog selection via convex weight w_lti learned on 2-holdout stride-5.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
import gmt_model as G
import scoring as S

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
ALL_SSPS = TRAIN_SSPS + ["ssp245"]
SMOOTH = 21
K = 45
STRIDE = 5
ALPHA = 1e-3  # ridge regularization for deconvolution

# Output directory (writable workdir)
WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "out" / "per_cell_lti"
OUT.mkdir(parents=True, exist_ok=True)


def load_lib(scen: str) -> dict:
    """Index library of one scenario: years, idx (Y,15,192,288), gmt (Y,), mean (Y,4,192,288)."""
    years = list(SCEN_YEARS[scen])
    idx, gmt, mean = [], [], []
    for y in years:
        z = np.load(LIB / scen / f"{y}.npz")
        idx.append(z["idx"])
        gmt.append(float(z["gmt"]))
        mean.append(z["mean"])
    return {"years": np.array(years), "idx": np.stack(idx), "gmt": np.array(gmt), "mean": np.stack(mean)}


def get_clean_forcing_df() -> pd.DataFrame:
    """Load and deduplicate forcing dataframe by (scen, year)."""
    df = G.load_forcings()
    # Deduplicate: keep first occurrence per (scen, year)
    df = df.drop_duplicates(subset=["scen", "year"], keep="first").reset_index(drop=True)
    return df


def build_forcing_history() -> tuple[np.ndarray, np.ndarray]:
    """
    Build continuous 165-year (1850-2014) forcing history from historical forcing table.
    Returns (erf_ghg, so2_glob) arrays of length 165.
    """
    df = get_clean_forcing_df()
    hist = df[df.scen == "historical"].copy().sort_values("year")
    # Use GHG ERF from gmt_model
    erf_ghg = G.ghg_erf(hist).astype(np.float64)
    so2_glob = hist["SO2_glob"].to_numpy(dtype=np.float64)
    assert len(erf_ghg) == 165, f"Expected 165 historical years, got {len(erf_ghg)}"
    return erf_ghg, so2_glob


def build_training_forcing_response(libs: dict, train_scens: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Build training forcing and response matrices from historical + training SSPs.
    Returns (forcing_matrix, response_matrix) where:
      forcing_matrix: (n_years, 2) - [ERF_ghg, SO2_glob] for each year
      response_matrix: (n_years, 15, 192, 288) - annual index maps
    """
    # Historical
    hist = libs["historical"]
    n_hist = len(hist["years"])
    idx_list = [hist["idx"]]
    years_list = [hist["years"]]

    # Training SSPs
    for scen in train_scens:
        s = libs[scen]
        idx_list.append(s["idx"])
        years_list.append(s["years"])

    # Concatenate responses
    response = np.concatenate(idx_list, axis=0)  # (n_total, 15, 192, 288)
    all_years = np.concatenate(years_list)

    # Build forcing matrix aligned with response years
    df = get_clean_forcing_df()
    forcing_rows = []
    for y in all_years:
        # Find the scenario this year belongs to
        scen = "historical" if y <= 2014 else [s for s in train_scens if y in libs[s]["years"]][0]
        row = df[(df.scen == scen) & (df.year == y)]
        if len(row) == 0:
            raise ValueError(f"No forcing row for year {y} in scen {scen}")
        erf = float(G.ghg_erf(row).item())
        so2 = float(row["SO2_glob"].item())
        forcing_rows.append([erf, so2])
    forcing = np.array(forcing_rows, dtype=np.float64)  # (n_total, 2)

    return forcing, response


def estimate_lti_step_response(
    forcing: np.ndarray,  # (n_years, 2)
    response: np.ndarray,  # (n_years, 15, 192, 288)
    alpha: float = ALPHA,
    max_lag: int = 30
) -> np.ndarray:
    """
    Estimate per-cell LTI step response via ridge-regularized deconvolution.
    
    Model: response[t] = sum_{l=0}^{max_lag} step_response[l] * (forcing[t-l] - forcing[t-l-1])
    where forcing[-1] = 0 (pre-industrial baseline).
    
    Returns step_response: (max_lag+1, 2, 15, 192, 288)
    """
    n_years = forcing.shape[0]
    n_idx, nlat, nlon = response.shape[1], response.shape[2], response.shape[3]
    
    # Build Toeplitz design matrix for deconvolution
    # X: (n_years, max_lag+1, 2) where X[t, l, f] = forcing[t-l, f] - forcing[t-l-1, f] (with forcing[-1]=0)
    X = np.zeros((n_years, max_lag + 1, 2), dtype=np.float64)
    forcing_pad = np.vstack([np.zeros((1, 2)), forcing])  # prepend zero for t=-1
    
    for t in range(n_years):
        for l in range(max_lag + 1):
            if t - l >= 0:
                X[t, l] = forcing_pad[t - l + 1] - forcing_pad[t - l]
            else:
                X[t, l] = 0.0
    
    # Reshape for batch solving: (n_years, (max_lag+1)*2)
    X_flat = X.reshape(n_years, -1)
    n_features = X_flat.shape[1]
    
    # Ridge regression per cell per index
    # Solve (X^T X + alpha I) beta = X^T y for each cell/index
    XTX = X_flat.T @ X_flat
    XTX_reg = XTX + alpha * np.eye(n_features)
    
    # Reshape response to (n_years, n_cells) where n_cells = 15 * 192 * 288
    n_cells = n_idx * nlat * nlon
    Y_flat = response.reshape(n_years, n_cells)
    
    # Compute X^T Y
    XTY = X_flat.T @ Y_flat  # (n_features, n_cells)
    
    # Solve for all cells at once
    coeff = np.linalg.solve(XTX_reg, XTY)  # (n_features, n_cells)
    
    # Reshape to step_response: (max_lag+1, 2, 15, 192, 288)
    step_response_flat = coeff.T.reshape(n_cells, max_lag + 1, 2)
    step_response = np.transpose(step_response_flat, (1, 2, 0)).reshape(max_lag + 1, 2, n_idx, nlat, nlon)
    
    return step_response.astype(np.float32)


def predict_lti(
    step_response: np.ndarray,  # (max_lag+1, 2, 15, 192, 288)
    test_forcing: np.ndarray,   # (n_test_years, 2)
    max_lag: int = 30
) -> np.ndarray:
    """
    Apply LTI step response to test forcing to predict annual indices.
    Returns (n_test_years, 15, 192, 288)
    """
    n_test = test_forcing.shape[0]
    n_idx, nlat, nlon = step_response.shape[2], step_response.shape[3], step_response.shape[4]
    
    # Build forcing differences for test period
    forcing_pad = np.vstack([np.zeros((1, 2)), test_forcing])
    X_test = np.zeros((n_test, max_lag + 1, 2), dtype=np.float64)
    
    for t in range(n_test):
        for l in range(max_lag + 1):
            if t - l >= 0:
                X_test[t, l] = forcing_pad[t - l + 1] - forcing_pad[t - l]
            else:
                X_test[t, l] = 0.0
    
    # Predict: sum over lags and forcings
    pred = np.zeros((n_test, n_idx, nlat, nlon), dtype=np.float32)
    
    # Vectorized computation
    for l in range(max_lag + 1):
        for f in range(2):
            pred += step_response[l, f][None] * X_test[:, l, f][:, None, None, None]
    
    return pred


def get_r1_analog_prediction(libs: dict, target: str, train_scens: list[str], k: int = K) -> np.ndarray:
    """Get R1 (GMT-only analog K=45) prediction for target scenario."""
    from analog import target_gmt, analog_predict
    
    tg, _ = target_gmt(libs, target, train_scens)
    pool = ["historical"] + train_scens
    pred = analog_predict(libs, pool, tg, k)
    return pred


def blend_predictions(pred_lti: np.ndarray, pred_r1: np.ndarray, w_lti: float) -> np.ndarray:
    """Convex blend of LTI and R1 predictions."""
    return w_lti * pred_lti + (1 - w_lti) * pred_r1


def build_test_forcing(df: pd.DataFrame, libs: dict, target: str) -> np.ndarray:
    """Build forcing matrix for target scenario years."""
    test_years = libs[target]["years"]
    test_forcing = []
    for y in test_years:
        scen = "historical" if y <= 2014 else target
        row = df[(df.scen == scen) & (df.year == y)]
        if len(row) == 0:
            raise ValueError(f"No forcing row for year {y} in scen {scen}")
        erf = float(G.ghg_erf(row).item())
        so2 = float(row["SO2_glob"].item())
        test_forcing.append([erf, so2])
    return np.array(test_forcing, dtype=np.float64)


def learn_blend_weight(libs_full: dict, train_scens: list[str], step_response: np.ndarray, 
                       max_lag: int = 30) -> float:
    """
    Learn optimal blend weight w_lti on 2-holdout stride-5 within training set.
    Returns w_lti in [0, 1].
    """
    best_w = 0.5
    best_score = -np.inf
    df = get_clean_forcing_df()
    
    for w in np.linspace(0, 1, 11):
        scores = []
        for holdout in train_scens:
            # Training pool excludes holdout
            pool_scens = [s for s in train_scens if s != holdout]
            lib_pool = {s: libs_full[s] for s in ["historical"] + pool_scens}
            
            # Get R1 prediction
            pred_r1 = get_r1_analog_prediction(lib_pool, holdout, pool_scens)
            
            # Get LTI prediction
            test_forcing = build_test_forcing(df, libs_full, holdout)
            pred_lti = predict_lti(step_response, test_forcing, max_lag)
            
            # Blend and score
            pred_blend = blend_predictions(pred_lti, pred_r1, w)
            gt = libs_full[holdout]["idx"]
            score = S.score(gt, pred_blend)
            scores.append(score)
        
        mean_score = np.mean(scores)
        if mean_score > best_score:
            best_score = mean_score
            best_w = w
    
    return best_w


def evaluate_holdout(holdout: str, k: int = K, max_lag: int = 30) -> dict:
    """Evaluate per-cell LTI + R1 blend on a holdout scenario."""
    train_scens = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical", holdout] + train_scens}
    
    # Build training data (historical + train_scens)
    train_libs = {s: libs[s] for s in ["historical"] + train_scens}
    forcing_train, response_train = build_training_forcing_response(train_libs, train_scens)
    
    # Estimate LTI step response
    step_response = estimate_lti_step_response(forcing_train, response_train, alpha=ALPHA, max_lag=max_lag)
    
    # Build test forcing for holdout
    df = get_clean_forcing_df()
    test_forcing = build_test_forcing(df, libs, holdout)
    
    # Get predictions
    pred_lti = predict_lti(step_response, test_forcing, max_lag)
    pred_r1 = get_r1_analog_prediction(libs, holdout, train_scens, k)
    
    # Learn blend weight on other holdouts (2-holdout within training SSPs)
    w_lti = learn_blend_weight(libs, train_scens, step_response, max_lag)
    
    # Final blend
    pred_blend = blend_predictions(pred_lti, pred_r1, w_lti)
    
    # Score
    gt = libs[holdout]["idx"]
    per_index = S.per_index_scores(gt, pred_blend)
    official = S.official_score(gt, pred_blend)
    
    # Also score components
    pi_lti = S.per_index_scores(gt, pred_lti)
    official_lti = S.official_score(gt, pred_lti)
    pi_r1 = S.per_index_scores(gt, pred_r1)
    official_r1 = S.official_score(gt, pred_r1)
    
    return {
        "w_lti": float(w_lti),
        "per_index": {k: float(v) for k, v in per_index.items()},
        "official": float(official),
        "lti": {"per_index": {k: float(v) for k, v in pi_lti.items()}, "official": float(official_lti)},
        "r1": {"per_index": {k: float(v) for k, v in pi_r1.items()}, "official": float(official_r1)},
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python per_cell_lti.py <holdout: ssp126|ssp370|ssp585> [k] [max_lag]")
        sys.exit(1)
    
    holdout = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else K
    max_lag = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    
    res = evaluate_holdout(holdout, k, max_lag)
    out = OUT / f"eval_per_cell_lti_{holdout}_k{k}_lag{max_lag}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print(f"Blend weight w_lti: {res['w_lti']:.3f}", flush=True)
    print(f"Official score: {res['official']:.5f}", flush=True)
    print(f"LTI official: {res['lti']['official']:.5f}", flush=True)
    print(f"R1 official: {res['r1']['official']:.5f}", flush=True)


if __name__ == "__main__":
    main()
