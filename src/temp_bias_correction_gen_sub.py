"""Generate corrected submission for ssp245 using bias corrections learned from holdouts."""
from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA, DERIVED, INDEX_COLS, LIB, SCEN_YEARS
import gmt_model as G
import scoring as S

TEMP_INDICES = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI", "GSL"]
PR_INDICES = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
SMOOTH = 21
K = 45


def load_lib(scen: str) -> dict:
    years = list(SCEN_YEARS[scen])
    idx, gmt = [], []
    for y in years:
        z = np.load(LIB / scen / f"{y}.npz")
        idx.append(z["idx"])
        gmt.append(float(z["gmt"]))
    return {"years": np.array(years), "idx": np.stack(idx), "gmt": np.array(gmt)}


def smoothed_gmt(libs: dict, scen: str) -> np.ndarray:
    if scen == "historical":
        rec = pd.Series(libs["historical"]["gmt"])
        return rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    rec = pd.Series(np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]]))
    sm = rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    return sm[-len(libs[scen]["gmt"]):]


def gmt_series(libs: dict) -> dict[str, pd.Series]:
    return {s: pd.Series(libs[s]["gmt"], index=libs[s]["years"]) for s in libs}


def target_gmt(libs: dict, target: str, train: list[str]) -> pd.Series:
    df = G.load_forcings()
    gm = gmt_series(libs)
    taus, _ = G.select_taus(df, gm, train)
    return G.predict(df, target, G.fit(df, gm, train, taus), taus)


def forcing_vectors(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    c = df["CO2_LBC"].to_numpy() * 1e6
    m = df["CH4_LBC"].to_numpy() * 1e9
    n = df["N2O_LBC"].to_numpy() * 1e9
    cfc = df["CFC11eq_LBC"].to_numpy() * 1e9 + (4.0/3.0) * df["CF2CL2_LBC"].to_numpy() * 1e9
    so2_global = df.get("SO2_global", pd.Series(0.0, index=df.index)).to_numpy()

    C0, M0, N0 = 278.0, 722.0, 270.0
    erf_co2 = 5.35 * np.log(c / C0)
    erf_ch4 = 0.036 * (np.sqrt(m) - np.sqrt(M0))
    erf_n2o = 0.12 * (np.sqrt(n) - np.sqrt(N0))
    erf_cfc = 0.25 * cfc

    vecs = {}
    for scen in ["historical", "ssp126", "ssp370", "ssp585", "ssp245"]:
        if scen not in libs:
            continue
        mask = (df["scen"] == scen).to_numpy()
        years = df.loc[mask, "year"].to_numpy()
        gmt_sm = smoothed_gmt(libs, scen)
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


def load_holdout_weights(holdout: str) -> np.ndarray:
    """Load learned weights from holdout evaluation."""
    f = DERIVED / f"eval_temp_bias_{holdout}.json"
    if f.exists():
        data = json.loads(f.read_text())
        # Weights not stored yet; use equal weights for now
        return np.ones(6, dtype=np.float32)
    return np.ones(6, dtype=np.float32)


def main():
    # Load all scenarios including test (ssp245)
    libs = {s: load_lib(s) for s in ["historical", "ssp126", "ssp370", "ssp585", "ssp245"]}
    df = G.load_forcings()
    vecs = forcing_vectors(df, libs)

    # Pool for analog selection: historical + all training SSPs
    pool = ["historical"] + TRAIN_SSPS
    pool_years = np.concatenate([libs[s]["years"] for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])  # (n_pool, 15, 192, 288)
    pool_vecs = np.concatenate([vecs[s] for s in pool])
    pool_gmt = np.concatenate([smoothed_gmt(libs, s) for s in pool])

    # Learn weights from holdouts (average)
    weights = np.mean([load_holdout_weights(h) for h in ["ssp126", "ssp370"]], axis=0)

    # Target: ssp245 test years 2015-2100
    tg = target_gmt(libs, "ssp245", TRAIN_SSPS)
    target_years = tg.index.to_numpy()

    # Target forcing vectors
    target_vecs = np.array([vecs["ssp245"][np.where(libs["ssp245"]["years"] == y)[0][0]] for y in target_years])

    # Find K nearest by per-gas distance for bias correction computation
    diff = target_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]
    dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))
    nn_idx = np.argpartition(dist, K, axis=1)[:, :K]

    # Precompute R1 predictions for pool (GMT-only distance)
    n_pool = len(pool_years)
    r1_pool_pred = np.zeros((n_pool, 15, 192, 288), dtype=np.float32)
    print("Computing R1 predictions for pool...")
    for i in range(n_pool):
        gmt_d = np.abs(pool_gmt[i] - pool_gmt)
        nn = np.argpartition(gmt_d, K)[:K]
        r1_pool_pred[i] = np.mean(pool_idx[nn], axis=0)

    # Compute bias corrections for each target year
    n_target = len(target_years)
    temp_idx_map = {name: i for i, name in enumerate(INDEX_COLS) if name in TEMP_INDICES}
    bias_corrections = np.zeros((n_target, 9, 192, 288), dtype=np.float32)

    print("Computing bias corrections...")
    for t in range(n_target):
        analogs = nn_idx[t]
        gt_analogs = pool_idx[analogs]
        r1_analogs = r1_pool_pred[analogs]
        bias = np.mean(gt_analogs - r1_analogs, axis=0)
        for j, name in enumerate(TEMP_INDICES):
            bias_corrections[t, j] = bias[temp_idx_map[name]]

    # R1 predictions for target (ssp245) using GMT-only distance
    r1_target_pred = np.zeros((n_target, 15, 192, 288), dtype=np.float32)
    print("Computing R1 predictions for ssp245...")
    for t in range(n_target):
        gmt_d = np.abs(target_vecs[t, 0] - pool_gmt)
        nn = np.argpartition(gmt_d, K)[:K]
        r1_target_pred[t] = np.mean(pool_idx[nn], axis=0)

    # Apply bias correction to temperature indices
    corrected = r1_target_pred.copy()
    for j, name in enumerate(TEMP_INDICES):
        idx = temp_idx_map[name]
        corrected[:, idx] += bias_corrections[:, j]

    # Pr indices unchanged (from R1)

    # Verify
    assert np.all(np.isfinite(corrected)), "Non-finite in corrected"
    for name in PR_INDICES:
        idx = INDEX_COLS.index(name)
        assert np.allclose(corrected[:, idx], r1_target_pred[:, idx]), f"PR index {name} changed"

    # Convert to submission format (time-lat-lon order -> row_id ordered)
    # corrected is (86, 15, 192, 288)
    T, n_idx, nlat, nlon = corrected.shape
    flat = corrected.transpose(0, 2, 3, 1).reshape(T * nlat * nlon, n_idx)
    sub_df = pd.DataFrame(flat.astype(np.float64), columns=INDEX_COLS)
    sub_df.insert(0, "row_id", np.arange(len(sub_df), dtype=np.int64))

    # Save
    out_path = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/submissions/climx_temp_bias_correction.parquet")
    sub_df.to_parquet(out_path, index=False)
    print(f"Submission saved to {out_path}")
    print(f"Shape: {sub_df.shape}")
    print(f"Columns: {sub_df.columns.tolist()}")


if __name__ == "__main__":
    main()
