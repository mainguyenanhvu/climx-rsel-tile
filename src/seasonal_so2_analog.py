"""Seasonal-SO2 forcing-distance analog emulator for ClimX (CX-seasonal-so2-weighting).

Extends the per-gas forcing analog (analog_pergas) with seasonal SO2 spatial patterns.
Forcing vector per year: [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global,
                          SO2_JJA_regional_46, SO2_DJF_regional_46] = 6 + 92 = 98 features.

Learns diagonal Mahalanobis weights by leave-one-SSP-out on 2-holdout stride-5 harness.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from common import DATA, DERIVED, FULL, INDEX_COLS, LIB, SCEN_YEARS
import analog_pergas as ap
import gmt_model as G
import scoring as S

TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
ALL_SSPS = TRAIN_SSPS + ["ssp245"]
SMOOTH = 21  # running-mean window (years) defining a training year's forced warming level
K = 45       # analog pool size (matches R1)
STRIDE = 5   # stride-5 holdout evaluation

# 46 AR6 land regions (0-45)
N_REGIONS = 46

# Paths - historical SO2 is in separate file covering 1850-2014 (165 years, 1980 months)
SO2_HIST_NC = FULL / "NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1850_1931.nc"
# SSP SO2 data (2015-2100, 86 years, 1032 months each)
SO2_SSP_NC = FULL / "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc"
SO2_TEST_NC = FULL / "NorESM2-MM_r1i1p1f1_with_forcing_test_forcings_ssp245.nc"

# Scenario index mapping in the SSP netCDF forcing_scenario dimension
SSP_NC_IDX = {
    "ssp126": 0,
    "ssp245": 1,
    "ssp370": 2,
    "ssp585": 3,
}

# Cache directory (writable)
CACHE_DIR = Path(__file__).resolve().parents[1] / "out" / "seasonal_so2"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def region_masks() -> tuple[list[np.ndarray], np.ndarray]:
    """Return 46 land-cell masks and their cos-lat weights."""
    masks = []
    weights = []
    MASK, LATS = S.MASK, S.LATS
    coslat = np.cos(np.deg2rad(LATS))[:, None]
    for r in range(N_REGIONS):
        mask = (MASK == r)
        masks.append(mask)
        weights.append(coslat * mask)
    return masks, np.asarray(weights, dtype=np.float64)


def seasonal_region_means_annual(so2_monthly: np.ndarray, masks: list[np.ndarray],
                                  weights: np.ndarray) -> np.ndarray:
    """
    Aggregate monthly SO2 (12*n_years, lat, lon) to annual (n_years, 2, n_regions)
    where axis 1 is [JJA_mean, DJF_mean] per region.

    JJA = months 5,6,7 (Jun, Jul, Aug) of year Y
    DJF = months 11(Y-1), 0(Y), 1(Y) i.e. Dec of prev year, Jan, Feb of year Y
    """
    n_months = so2_monthly.shape[0]
    n_years = n_months // 12
    out = np.full((n_years, 2, N_REGIONS), np.nan, dtype=np.float64)

    for yr in range(n_years):
        base = yr * 12
        # JJA: months 5,6,7 of this year
        jja_data = so2_monthly[base + 5:base + 8]  # (3, lat, lon)
        jja_mean = jja_data.mean(axis=0)
        # DJF: month 11 of prev year, months 0,1 of this year
        if yr == 0:
            # For first year, DJF uses only Jan, Feb (no previous Dec)
            djf_data = so2_monthly[base:base + 2]
        else:
            djf_data = np.stack([so2_monthly[base - 1], so2_monthly[base], so2_monthly[base + 1]])
        djf_mean = djf_data.mean(axis=0)

        for r in range(N_REGIONS):
            mask = masks[r]
            w = weights[r]
            if w.sum() > 0:
                out[yr, 0, r] = np.average(jja_mean[mask], weights=w[mask])
                out[yr, 1, r] = np.average(djf_mean[mask], weights=w[mask])
            else:
                out[yr, 0, r] = np.nan
                out[yr, 1, r] = np.nan
    return out


def load_so2_seasonal_cache(cache_path: Path, smoke: bool = False) -> pd.DataFrame:
    """Load or build the seasonal SO2 cache DataFrame."""
    if cache_path.exists() and not smoke:
        return pd.read_parquet(cache_path)

    masks, weights = region_masks()
    frames = []

    # Historical data: 1850-2014 (165 years, 1980 months)
    with Dataset(SO2_HIST_NC) as ds:
        so2_hist = ds.variables["SO2"][0]  # (1980, 192, 288) - forcing_scenario=0 is historical
        years = list(range(1850, 2015))  # 165 years
        seasonal = seasonal_region_means_annual(so2_hist, masks, weights)  # (165, 2, 46)
        if smoke:
            seasonal = seasonal[:5]
            years = years[:5]
        for i, y in enumerate(years):
            if i >= seasonal.shape[0]:
                break
            row = {"scenario": "historical", "year": y}
            for r in range(N_REGIONS):
                row[f"so2_jja_r{r}"] = seasonal[i, 0, r]
            for r in range(N_REGIONS):
                row[f"so2_djf_r{r}"] = seasonal[i, 1, r]
            frames.append(row)

    # SSP training data: ssp126, ssp370, ssp585 (2015-2100, 86 years each)
    with Dataset(SO2_SSP_NC) as ds:
        so2_all = ds.variables["SO2"]  # (4, 1032, 192, 288)
        for scen in ["ssp126", "ssp370", "ssp585"]:
            nc_idx = SSP_NC_IDX[scen]
            so2_scen = so2_all[nc_idx]  # (1032, 192, 288)
            years = list(SCEN_YEARS[scen])  # 2015-2100
            seasonal = seasonal_region_means_annual(so2_scen, masks, weights)  # (86, 2, 46)
            if smoke:
                seasonal = seasonal[:5]
                years = years[:5]
            for i, y in enumerate(years):
                if i >= seasonal.shape[0]:
                    break
                row = {"scenario": scen, "year": y}
                for r in range(N_REGIONS):
                    row[f"so2_jja_r{r}"] = seasonal[i, 0, r]
                for r in range(N_REGIONS):
                    row[f"so2_djf_r{r}"] = seasonal[i, 1, r]
                frames.append(row)

    # Test data: ssp245 (2015-2100)
    with Dataset(SO2_TEST_NC) as ds:
        so2_test = ds.variables["SO2"][0]  # (1032, 192, 288) - forcing_scenario=0 is ssp245
        years = list(range(2015, 2101))
        seasonal = seasonal_region_means_annual(so2_test, masks, weights)
        if smoke:
            seasonal = seasonal[:5]
            years = years[:5]
        for i, y in enumerate(years):
            if i >= seasonal.shape[0]:
                break
            row = {"scenario": "ssp245", "year": y}
            for r in range(N_REGIONS):
                row[f"so2_jja_r{r}"] = seasonal[i, 0, r]
            for r in range(N_REGIONS):
                row[f"so2_djf_r{r}"] = seasonal[i, 1, r]
            frames.append(row)

    df = pd.DataFrame(frames)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    return df


def forcing_vectors_seasonal(df_forcing: pd.DataFrame, libs: dict, so2_cache: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Compute per-year forcing vectors for all scenarios including seasonal SO2.
    Returns dict[scenario] -> array (n_years, 98) where 98 = 6 base + 92 seasonal.
    """
    base_vecs = ap.forcing_vectors(df_forcing, libs)  # (n_years, 6)

    vecs = {}
    for scen in libs:
        n = len(libs[scen]["years"])
        years = libs[scen]["years"]
        base = base_vecs[scen]  # (n, 6)
        seasonal_feats = np.empty((n, 92), dtype=np.float64)

        for i, y in enumerate(years):
            row = so2_cache[(so2_cache.scenario == scen) & (so2_cache.year == y)]
            if len(row) == 0:
                raise ValueError(f"SO2 cache missing {scen} {y}")
            row = row.iloc[0]
            jja = np.array([row[f"so2_jja_r{r}"] for r in range(N_REGIONS)], dtype=np.float64)
            djf = np.array([row[f"so2_djf_r{r}"] for r in range(N_REGIONS)], dtype=np.float64)
            seasonal_feats[i] = np.concatenate([jja, djf])

        vecs[scen] = np.concatenate([base, seasonal_feats], axis=1)  # (n, 98)

    return vecs


def learn_metric_seasonal(libs: dict, vecs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """
    Learn diagonal Mahalanobis weights on 98 features by leave-one-SSP-out
    within the training scenarios, evaluated on stride-5 holdout.
    """
    # Pool: historical + train
    pool_scenarios = ["historical"] + train
    pool_vecs = np.concatenate([vecs[s] for s in pool_scenarios], axis=0)
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool_scenarios], axis=0)

    # Targets: each training SSP left out in turn
    n_feat = pool_vecs.shape[1]
    best_weights = np.ones(n_feat, dtype=np.float64)
    best_score = -np.inf

    # Grid search over weight for seasonal SO2 block (features 6:98)
    # Base features (0:6) get weight 1.0; seasonal block gets w_so2
    for w_so2 in [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        weights = np.ones(n_feat)
        weights[6:] = w_so2

        # Evaluate on each training SSP as pseudo-holdout (stride-5)
        scores = []
        for pseudo_ho in train:
            train_scen = [s for s in pool_scenarios if s != pseudo_ho]
            pool_v = np.concatenate([vecs[s] for s in train_scen], axis=0)
            pool_i = np.concatenate([libs[s]["idx"] for s in train_scen], axis=0)

            tgt_v = vecs[pseudo_ho]
            tgt_idx = libs[pseudo_ho]["idx"]
            tgt_years = libs[pseudo_ho]["years"]

            # Stride-5 evaluation
            stride_mask = np.arange(len(tgt_years)) % STRIDE == 0
            if stride_mask.sum() < 3:
                continue
            tgt_v_sub = tgt_v[stride_mask]
            tgt_i_sub = tgt_idx[stride_mask]

            diff = tgt_v_sub[:, np.newaxis, :] - pool_v[np.newaxis, :, :]
            dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))
            nn_idx = np.argpartition(dist, K, axis=1)[:, :K]
            pred = np.mean(pool_i[nn_idx], axis=1)

            score = S.score(tgt_i_sub, pred)
            scores.append(score)

        mean_score = np.mean(scores) if scores else -np.inf
        if mean_score > best_score:
            best_score = mean_score
            best_weights = weights.copy()

    return best_weights


def predict_holdout_seasonal(holdout: str, k: int = K, so2_cache: pd.DataFrame = None) -> dict:
    """Evaluate seasonal SO2 analog on one holdout scenario."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    need = ["historical", holdout] + train
    libs = {s: ap.load_lib(s) for s in need}

    df = G.load_forcings()
    if so2_cache is None:
        so2_cache = load_so2_seasonal_cache(CACHE_DIR / "seasonal_so2_annual.parquet")
    vecs = forcing_vectors_seasonal(df, libs, so2_cache)

    weights = learn_metric_seasonal(libs, vecs, holdout, train)
    print(f"Learned weights for {holdout}: base=1.0, seasonal={weights[6]:.3f}", flush=True)

    tg, info = ap.target_gmt(libs, holdout, train)

    # Pool: historical + train
    pool_scenarios = ["historical"] + train
    pool_vecs = np.concatenate([vecs[s] for s in pool_scenarios], axis=0)
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool_scenarios], axis=0)

    # Target: holdout years 2015-2100
    tgt_vecs = vecs[holdout]
    tgt_years = libs[holdout]["years"]
    tgt_idx = libs[holdout]["idx"]

    # Use target GMT to select pool years by GMT proximity (as in analog_pergas)
    pool_years = np.concatenate([libs[s]["years"] for s in pool_scenarios])
    pool_gmt = np.concatenate([libs[s]["gmt"] for s in pool_scenarios])

    # For each target year, find K nearest pool years by weighted distance
    preds = []
    for i, y in enumerate(tgt_years):
        # Weighted distance on forcing vector
        diff = tgt_vecs[i:i+1, :] - pool_vecs
        dist = np.sqrt(np.sum(weights * diff ** 2, axis=1))
        nn_idx = np.argpartition(dist, k)[:k]
        pred = np.mean(pool_idx[nn_idx], axis=0)
        preds.append(pred)

    pred_arr = np.stack(preds)  # (n_tgt, 15, 192, 288)

    # Score on stride-5 years
    stride_mask = np.arange(len(tgt_years)) % STRIDE == 0
    official = S.score(tgt_idx[stride_mask], pred_arr[stride_mask])

    # Also compute per-index scores
    per_index = {}
    for idx_i, idx_name in enumerate(INDEX_COLS):
        per_index[idx_name] = float(S.score(tgt_idx[stride_mask, idx_i], pred_arr[stride_mask, idx_i]))

    return {
        "official": float(official),
        "per_index": per_index,
        "weights": weights.tolist(),
        "holdout": holdout,
        "k": k,
    }


def evaluate_2holdout_seasonal(k: int = K) -> dict:
    """Run 2-holdout evaluation on ssp126 and ssp370."""
    cache = load_so2_seasonal_cache(CACHE_DIR / "seasonal_so2_annual.parquet")

    # Baseline: pergas analog (no seasonal SO2) on same holdouts
    base_results = {}
    for ho in ["ssp126", "ssp370"]:
        res = ap.evaluate_holdout(ho, k)
        base_results[ho] = res["official"]
        print(f"Pergas baseline {ho}: {res['official']:.5f}", flush=True)

    # Seasonal SO2 analog
    results = {}
    for ho in ["ssp126", "ssp370"]:
        res = predict_holdout_seasonal(ho, k, so2_cache=cache)
        results[ho] = res["official"]
        print(f"Seasonal SO2 {ho}: {res['official']:.5f}", flush=True)

    base_mean = np.mean([base_results[h] for h in ["ssp126", "ssp370"]])
    seasonal_mean = np.mean([results[h] for h in ["ssp126", "ssp370"]])
    delta = seasonal_mean - base_mean

    summary = {
        "base_pergas": base_results,
        "seasonal_so2": results,
        "base_pergas_mean": float(base_mean),
        "seasonal_so2_mean": float(seasonal_mean),
        "delta": float(delta),
        "falsifier_fired": bool(delta <= 0.0005),
        "per_holdout": {
            "base": {h: base_results[h] for h in ["ssp126", "ssp370"]},
            "seasonal": {h: results[h] for h in ["ssp126", "ssp370"]},
        },
    }
    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-cache")
    build.add_argument("--smoke", action="store_true")
    build.add_argument("--force", action="store_true")

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("holdout", choices=TRAIN_SSPS)
    evaluate.add_argument("--k", type=int, default=K)

    twoholdout = sub.add_parser("2holdout")
    twoholdout.add_argument("--k", type=int, default=K)

    args = parser.parse_args()
    cache_path = CACHE_DIR / "seasonal_so2_annual.parquet"
    smoke_cache = CACHE_DIR / "smoke_seasonal_so2_annual.parquet"

    if args.command == "build-cache":
        path = smoke_cache if args.smoke else cache_path
        if args.force or not path.exists():
            df = load_so2_seasonal_cache(path, smoke=args.smoke)
            print(f"Seasonal SO2 cache: {path} ({len(df)} rows)", flush=True)
        else:
            print(f"Cache exists: {path} (use --force to rebuild)", flush=True)

    elif args.command == "evaluate":
        res = predict_holdout_seasonal(args.holdout, args.k)
        out = CACHE_DIR / f"eval_seasonal_so2_{args.holdout}_k{args.k}.json"
        out.write_text(json.dumps(res, indent=1, default=float))
        print(f"Results written to {out}", flush=True)
        print(f"Official score: {res['official']:.5f}", flush=True)
        print(f"Weights: base=1.0, seasonal={res['weights'][6]:.3f}", flush=True)

    elif args.command == "2holdout":
        summary = evaluate_2holdout_seasonal(args.k)
        out = CACHE_DIR / f"eval_seasonal_so2_2holdout_k{args.k}.json"
        out.write_text(json.dumps(summary, indent=2, default=float))
        print(f"Summary written to {out}", flush=True)
        print(f"Base pergas mean: {summary['base_pergas_mean']:.5f}", flush=True)
        print(f"Seasonal SO2 mean: {summary['seasonal_so2_mean']:.5f}", flush=True)
        print(f"Delta: {summary['delta']:.5f}", flush=True)
        print(f"Falsifier fired: {summary['falsifier_fired']}", flush=True)


if __name__ == "__main__":
    main()
