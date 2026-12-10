"""Minimal smoke test for analog_pergas: verify forcing vectors and distance computation."""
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
SMOOTH = 21


def load_lib_full_gmt(scen: str) -> dict:
    """Load full GMT but only 2 years of index maps for smoke test."""
    years = list(SCEN_YEARS[scen])
    idx, gmt, mean = [], [], []
    # Load full GMT
    for y in years:
        z = np.load(LIB / scen / f"{y}.npz")
        gmt.append(float(z["gmt"]))
    # Load only first 2 years of index maps
    for y in years[:2]:
        z = np.load(LIB / scen / f"{y}.npz")
        idx.append(z["idx"])
        mean.append(z["mean"])
    return {"years": np.array(years), "idx": np.stack(idx), "gmt": np.array(gmt), "mean": np.stack(mean)}


def smoothed_gmt(libs: dict, scen: str) -> np.ndarray:
    if scen == "historical":
        rec = pd.Series(libs["historical"]["gmt"])
        return rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    rec = pd.Series(np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]]))
    sm = rec.rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()
    return sm[-len(libs[scen]["gmt"]):]


def gmt_series(libs: dict) -> dict[str, pd.Series]:
    return {s: pd.Series(libs[s]["gmt"], index=libs[s]["years"]) for s in libs}


def forcing_vectors(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    df = df.drop_duplicates(subset=["scen", "year"], keep="first").reset_index(drop=True)

    c = df["CO2_LBC"].to_numpy() * 1e6
    m = df["CH4_LBC"].to_numpy() * 1e9
    n = df["N2O_LBC"].to_numpy() * 1e9
    cfc11eq = df["CFC11eq_LBC"].to_numpy() * 1e9
    cf2cl2 = df["CF2CL2_LBC"].to_numpy() * 1e9
    so2 = df["SO2_glob"].to_numpy()

    C0, M0, N0 = 278.0, 722.0, 270.0

    def _f(mm: np.ndarray, nn: np.ndarray) -> np.ndarray:
        return 0.47 * np.log(1 + 2.01e-5 * (mm * nn) ** 0.75 + 5.31e-15 * mm * (mm * nn) ** 1.52)

    erf_co2 = 5.35 * np.log(c / C0)
    erf_ch4 = 0.036 * (np.sqrt(m) - np.sqrt(M0)) - (_f(m, N0) - _f(M0, N0))
    erf_n2o = 0.12 * (np.sqrt(n) - np.sqrt(N0)) - (_f(M0, n) - _f(M0, N0))
    erf_cfc = 0.25 * cfc11eq + 0.32 * cf2cl2

    vecs = {}
    for scen in ["historical", "ssp126", "ssp370", "ssp585"]:
        mask = df["scen"] == scen
        years = df.loc[mask, "year"].to_numpy()
        if scen == "historical":
            gmt_vals = libs["historical"]["gmt"]
        else:
            gmt_vals = np.concatenate([libs["historical"]["gmt"], libs[scen]["gmt"]])[-len(years):]
        gmt_smoothed = pd.Series(gmt_vals).rolling(SMOOTH, center=True, min_periods=SMOOTH // 2 + 1).mean().to_numpy()

        vec = np.column_stack([
            gmt_smoothed,
            erf_co2[mask],
            erf_ch4[mask],
            erf_n2o[mask],
            erf_cfc[mask],
            so2[mask],
        ])
        vecs[scen] = vec
    return vecs


def main():
    # Test with minimal data
    holdout = "ssp126"
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {s: load_lib_full_gmt(s) for s in need}

    df = G.load_forcings()
    vecs = forcing_vectors(df, libs)

    print(f"Forcing vector shapes:", flush=True)
    for scen, vec in vecs.items():
        print(f"  {scen}: {vec.shape}", flush=True)

    # Test distance computation with GMT-only weights
    weights = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    pool_scens = ["historical"] + train
    pool_vecs = np.vstack([vecs[s] for s in pool_scens])
    tgt_vecs = vecs[holdout][:2]  # First 2 years

    print(f"Pool vecs: {pool_vecs.shape}, Target vecs: {tgt_vecs.shape}", flush=True)

    diff = tgt_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]
    dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))
    print(f"Distance matrix shape: {dist.shape}", flush=True)
    print(f"Sample distances: {dist[0, :5]}", flush=True)

    # Test argpartition
    K = 2
    nn_idx = np.argpartition(dist, K, axis=1)[:, :K]
    print(f"Nearest neighbor indices shape: {nn_idx.shape}", flush=True)
    print(f"NN indices: {nn_idx}", flush=True)

    # Verify index loading works for the NN indices (load full pool idx for these specific indices)
    # For smoke test, just verify we can load index maps and they're finite
    for s in pool_scens:
        z = np.load(LIB / s / f"{list(SCEN_YEARS[s])[0]}.npz")
        idx = z["idx"]
        assert np.isfinite(idx).all(), f"Non-finite in {s} index map"
        print(f"  {s} index map finite: PASS", flush=True)

    # Write to workdir out folder
    out_dir = Path(__file__).resolve().parents[1] / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"smoke": "PASS", "vec_shapes": {s: v.shape for s, v in vecs.items()}}
    out = out_dir / "eval_pergas_smoke_minimal.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print("SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
