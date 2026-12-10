"""Temperature index bias correction using per-gas ERF forcing vectors.

Learns per-cell per-index bias for 9 temperature indices on 2-holdout stride-5 harness.
Features: 6-dim forcing vector [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global].
Base prediction: R1 (climx_gslfloor_splitpr_k135.parquet).
Correction applied only to temperature indices; pr indices kept from R1.
"""
from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
import gmt_model as G
import scoring as S

# Temperature indices (9) - these get bias correction
TEMP_INDICES = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL"]
# Precipitation indices (6) - kept from R1 unchanged
PR_INDICES = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]

assert set(TEMP_INDICES) | set(PR_INDICES) == set(INDEX_COLS)
assert len(TEMP_INDICES) == 9
assert len(PR_INDICES) == 6

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
SMOOTH = 21
K = 45
STRIDE = 5

R1_PATH = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/submissions/climx_gslfloor_splitpr_k135.parquet")


def load_lib(scen: str) -> dict:
    """Index library of one scenario: years, idx (Y,15,192,288), gmt (Y,)."""
    years = list(SCEN_YEARS[scen])
    idx, gmt = [], []
    for y in years:
        z = np.load(LIB / scen / f"{y}.npz")
        idx.append(z["idx"])
        gmt.append(float(z["gmt"]))
    return {"years": np.array(years), "idx": np.stack(idx), "gmt": np.array(gmt)}


def smoothed_gmt(libs: dict, scen: str) -> np.ndarray:
    """Centered running mean of annual GMT along the continuous hist(+SSP) record."""
    if scen == "historical":
        rec = pd.Series(libs["historical"]["gmt"])
        return rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    rec = pd.Series(np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]]))
    sm = rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    return sm[-len(libs[scen]["gmt"]):]


def gmt_series(libs: dict) -> dict[str, pd.Series]:
    return {s: pd.Series(libs[s]["gmt"], index=libs[s]["years"]) for s in libs}


def target_gmt(libs: dict, target: str, train: list[str]) -> pd.Series:
    """Forced GMT of `target` 2015-2100 from the forcing emulator fit on hist + `train` only."""
    df = G.load_forcings()
    gm = gmt_series(libs)
    taus, _ = G.select_taus(df, gm, train)
    return G.predict(df, target, G.fit(df, gm, train, taus), taus)


def forcing_vectors(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    """
    Compute per-year forcing vectors for all scenarios.
    Returns dict[scenario] -> array (n_years, 6) with columns:
    [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global]
    """
    # Per-gas ERF components
    c = df["CO2_LBC"].to_numpy() * 1e6
    m = df["CH4_LBC"].to_numpy() * 1e9
    n = df["N2O_LBC"].to_numpy() * 1e9
    cfc = df["CFC11eq_LBC"].to_numpy() * 1e9 + (4.0/3.0) * df["CF2CL2_LBC"].to_numpy() * 1e9  # CFC-11 eq + CFC-12 eq approx
    so2_global = df.get("SO2_global", pd.Series(0.0, index=df.index)).to_numpy()

    C0, M0, N0 = 278.0, 722.0, 270.0
    erf_co2 = 5.35 * np.log(c / C0)
    erf_ch4 = 0.036 * (np.sqrt(m) - np.sqrt(M0))
    erf_n2o = 0.12 * (np.sqrt(n) - np.sqrt(N0))
    erf_cfc = 0.25 * cfc

    vecs = {}
    for scen in ["historical", "ssp126", "ssp370", "ssp585"]:
        mask = (df["scen"] == scen).to_numpy()
        years = df.loc[mask, "year"].to_numpy()
        gmt_sm = smoothed_gmt(libs, scen)
        # Align lengths
        n = min(len(years), len(gmt_sm), mask.sum())
        v = np.column_stack([
            gmt_sm[:n],
            erf_co2[mask][:n],
            erf_ch4[mask][:n],
            erf_n2o[mask][:n],
            erf_cfc[mask][:n],
            so2_global[mask][:n],
        ])
        vecs[scen] = v
    return vecs


def load_r1_predictions(holdout: str) -> np.ndarray:
    """Load R1 predictions for a holdout scenario (86 years, 15, 192, 288)."""
    df = pd.read_parquet(R1_PATH)
    # Filter to holdout scenario years (2015-2100)
    # The parquet is ordered time-lat-lon; need to reshape
    # First, find which rows belong to this scenario
    # Row ordering: 86 years * 192 * 288 = 4,755,456 rows per scenario
    # Historical: 165 years, SSPs: 86 years each
    # But the parquet only has test scenario (ssp245) predictions? Let me check.
    # Actually R1 was submitted for the competition, so it has all scenarios.
    # Wait - the competition submission is only for test (ssp245). The holdout evaluation is local.
    # For holdout evaluation, we need R1's predictions on the holdout scenario.
    # R1 is built by the analog emulator - we need to regenerate R1 predictions for holdout scenarios.
    # This is complex. Instead, for the smoke test, we'll regenerate R1 predictions using analog.py logic.
    raise NotImplementedError("Use analog.py to generate R1 predictions for holdout scenarios")


def compute_bias_correction(holdout: str, weights: np.ndarray) -> dict:
    """
    Compute per-cell per-index bias correction for temperature indices on one holdout.
    Returns dict with correction arrays and holdout score.
    """
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {s: load_lib(s) for s in need}

    df = G.load_forcings()
    vecs = forcing_vectors(df, libs)

    # Target GMT from emulator fit on hist + train
    tg = target_gmt(libs, holdout, train)
    target_years = tg.index.to_numpy()

    # Pool: historical + train scenarios
    pool = ["historical"] + train
    pool_years = np.concatenate([libs[s]["years"] for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])  # (n_pool, 15, 192, 288)
    pool_vecs = np.concatenate([vecs[s] for s in pool])  # (n_pool, 6)

    # For each target year, find K nearest by Mahalanobis distance
    target_vecs = []
    for y in target_years:
        idx = np.where(libs[holdout]["years"] == y)[0][0]
        target_vecs.append(vecs[holdout][idx])
    target_vecs = np.array(target_vecs)  # (n_target, 6)

    diff = target_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]  # (n_target, n_pool, 6)
    dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))  # (n_target, n_pool)
    nn_idx = np.argpartition(dist, K, axis=1)[:, :K]

    # Get R1 predictions for target years (analog mean over K nearest)
    # R1 uses GMT-only distance; here we use per-gas distance
    # For bias correction, we need R1's prediction on these target years
    # R1 prediction = analog mean over K nearest by GMT-only distance
    # Let's compute R1 predictions using GMT-only distance
    pool_gmt = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    target_gmt_vals = smoothed_gmt(libs, holdout)
    gmt_diff = target_gmt_vals[:, np.newaxis] - pool_gmt[np.newaxis, :]
    gmt_dist = np.abs(gmt_diff)
    gmt_nn_idx = np.argpartition(gmt_dist, K, axis=1)[:, :K]
    r1_pred = np.mean(pool_idx[gmt_nn_idx], axis=1)  # (n_target, 15, 192, 288)

    # Ground truth
    gt = libs[holdout]["idx"]  # (86, 15, 192, 288)

    # Compute bias per cell per temperature index: mean(gt - r1_pred) over analogs?
    # Actually, bias correction: for each target year, we have K analogs.
    # The bias for this target year = mean(gt_analog - r1_pred_analog) over the K analogs?
    # No - we want to correct the prediction for the target year.
    # The analogs are training years. For each analog year, we know its gt and its R1 prediction.
    # The bias pattern for the target year = average of (gt_analog - r1_pred_analog) over K nearest analogs.
    # Then corrected_pred = r1_pred_target + bias_pattern.

    # Compute R1 predictions for the analog years (pool)
    r1_pool_pred = np.zeros_like(pool_idx)
    for i, (scen, y) in enumerate(zip(
        np.repeat(pool, [len(libs[s]["years"]) for s in pool]),
        pool_years
    )):
        # R1 prediction for this pool year = analog mean over K nearest in pool (excluding self?)
        # This is getting complex. Let's simplify:
        # For each target year, the bias correction is the mean error of R1 on its K nearest analogs.
        pass

    # Simpler approach: For each target year, find K nearest analogs by per-gas distance.
    # The bias for each temperature index at each cell = mean(gt_analog - r1_pred_analog) over the K analogs.
    # But r1_pred_analog for an analog year is the analog prediction for that year using GMT-only distance.
    # This requires computing R1 predictions for all pool years.

    # Let's precompute R1 predictions for all pool years
    n_pool = len(pool_years)
    r1_pool_pred = np.zeros((n_pool, 15, 192, 288), dtype=np.float32)
    for i in range(n_pool):
        gmt_d = np.abs(pool_gmt[i] - pool_gmt)
        nn = np.argpartition(gmt_d, K)[:K]
        r1_pool_pred[i] = np.mean(pool_idx[nn], axis=0)

    # Now for each target year, compute bias from its K nearest (by per-gas distance)
    n_target = len(target_years)
    temp_idx_map = {name: i for i, name in enumerate(INDEX_COLS) if name in TEMP_INDICES}
    bias_corrections = np.zeros((n_target, 9, 192, 288), dtype=np.float32)  # 9 temp indices

    for t in range(n_target):
        analogs = nn_idx[t]  # K indices into pool
        # Bias = mean(gt_analog - r1_pred_analog) over analogs, for temp indices only
        gt_analogs = pool_idx[analogs]  # (K, 15, 192, 288)
        r1_analogs = r1_pool_pred[analogs]  # (K, 15, 192, 288)
        bias = np.mean(gt_analogs - r1_analogs, axis=0)  # (15, 192, 288)
        # Keep only temperature indices
        for j, name in enumerate(TEMP_INDICES):
            bias_corrections[t, j] = bias[temp_idx_map[name]]

    # Apply correction to R1 target predictions
    r1_target_pred = np.zeros((n_target, 15, 192, 288), dtype=np.float32)
    for t in range(n_target):
        gmt_d = np.abs(target_gmt_vals[t] - pool_gmt)
        nn = np.argpartition(gmt_d, K)[:K]
        r1_target_pred[t] = np.mean(pool_idx[nn], axis=0)

    corrected = r1_target_pred.copy()
    for j, name in enumerate(TEMP_INDICES):
        idx = temp_idx_map[name]
        corrected[:, idx] += bias_corrections[:, j]

    # Pr indices unchanged (already from r1_target_pred)
    gt_target = libs[holdout]["idx"]

    # Evaluate
    pi = S.per_index_scores(gt_target, corrected)
    official = S.official_score(gt_target, corrected)

    return {
        "bias_corrections": bias_corrections,  # (n_target, 9, 192, 288)
        "per_index": pi,
        "official": official,
        "target_years": target_years.tolist(),
    }


def learn_weights(holdout: str) -> np.ndarray:
    """Learn diagonal Mahalanobis weights by leave-one-SSP-out on training set."""
    # For now, use equal weights (GMT-only equivalent) or load from analog_pergas
    # The analog_pergas.py learns weights per holdout. We'll use a simplified version.
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {s: load_lib(s) for s in need}
    df = G.load_forcings()
    vecs = forcing_vectors(df, libs)

    # Grid search over weight combinations? For smoke test, use equal weights.
    # Better: use the weights learned by analog_pergas.py for this holdout.
    # For now, return equal weights (1.0 for all 6 dims)
    return np.ones(6, dtype=np.float32)


def evaluate_holdout(holdout: str) -> dict:
    """Evaluate bias correction on one holdout scenario."""
    weights = learn_weights(holdout)
    res = compute_bias_correction(holdout, weights)
    return res


def main():
    if len(sys.argv) < 2:
        print("Usage: python temp_bias_correction.py <holdout>", file=sys.stderr)
        sys.exit(1)
    holdout = sys.argv[1]

    res = evaluate_holdout(holdout)
    out = DERIVED / f"eval_temp_bias_{holdout}.json"
    out.write_text(json.dumps({
        "per_index": res["per_index"],
        "official": res["official"],
        "target_years": res["target_years"],
    }, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print(f"Official score: {res['official']:.5f}", flush=True)
    for k, v in res["per_index"].items():
        print(f"  {k}: {v:.5f}", flush=True)


if __name__ == "__main__":
    main()
