"""Fast smoke test for the 12-feature regional-SO2 analog metric."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import analog_pergas as base
import gmt_model as G
import scoring as S
from common import DERIVED, LIB, SCEN_YEARS
import analog_so2regional as regional

SMOKE_YEARS = {
    "historical": [1850, 1851, 1932, 1933],
    "ssp126": [2015, 2016],
    "ssp370": [2015, 2016],
    "ssp585": [2015, 2016],
}


def load_mini_libs() -> dict:
    libs = {}
    for scen, years in SMOKE_YEARS.items():
        idx, gmt, mean = [], [], []
        for year in years:
            with np.load(LIB / scen / f"{year}.npz") as data:
                idx.append(data["idx"])
                gmt.append(float(data["gmt"]))
                mean.append(data["mean"])
        libs[scen] = {
            "years": np.asarray(years),
            "idx": np.stack(idx),
            "gmt": np.asarray(gmt),
            "mean": np.stack(mean),
        }
    return libs


def selected_vectors(cache: pd.DataFrame) -> tuple[dict, dict]:
    gmt_only = {}
    for scen, years in SCEN_YEARS.items():
        values = []
        for year in years:
            with np.load(LIB / scen / f"{year}.npz") as data:
                values.append(float(data["gmt"]))
        gmt_only[scen] = {"gmt": np.asarray(values)}
    global_all = base.forcing_vectors(G.load_forcings(), gmt_only)
    global_selected = {}
    combined = {}
    columns = [f"so2_{name}" for name, _ in regional.REGION_DEFS]
    for scen, years in SMOKE_YEARS.items():
        positions = np.searchsorted(np.asarray(SCEN_YEARS[scen]), years)
        rows = cache[cache["scen"] == scen].sort_values("year")
        local = rows[columns].to_numpy(dtype=np.float64)
        global_selected[scen] = global_all[scen][positions]
        combined[scen] = np.column_stack([global_selected[scen], local])
    return global_selected, combined


def main() -> None:
    cache = regional.ensure_cache(regional.SMOKE_CACHE, smoke=True, force=True)
    global_selected, combined = selected_vectors(cache)
    libs = load_mini_libs()
    for scen, vectors in combined.items():
        if vectors.shape[1] != 12 or not np.isfinite(vectors).all():
            raise ValueError(f"invalid 12-D vectors for {scen}: {vectors.shape}")
        if not np.any(vectors[:, 6:] != 0):
            raise ValueError(f"regional SO2 features are all zero for {scen}")

    results = {}
    for holdout in ("ssp126", "ssp370"):
        train = [s for s in regional.TRAIN_SSPS if s != holdout]
        baseline_path = DERIVED / f"eval_pergas_{holdout}_k45.json"
        if baseline_path.exists():
            base_weights = np.asarray(
                json.loads(baseline_path.read_text())["weights"], dtype=np.float64)
        else:
            base_weights = np.array([0.1, 0.0, 0.0, 1.0, 0.1, 0.0])
        metric = regional.learn_regional_metric(
            libs, combined, base_weights, holdout, train, k=2, stride=1)
        target = pd.Series(libs[holdout]["gmt"], index=libs[holdout]["years"])
        pool = ["historical"] + train
        base_prediction = base.analog_predict_pergas(
            libs, global_selected, base_weights, pool, target, 2)
        regional_prediction = regional.analog_predict_regional(
            libs, combined, metric, pool, target, 2)
        if not np.isfinite(base_prediction).all() or not np.isfinite(regional_prediction).all():
            raise ValueError("non-finite smoke prediction")
        gt = libs[holdout]["idx"]
        results[holdout] = {
            "base_score": S.score(gt, base_prediction),
            "regional_score": S.score(gt, regional_prediction),
            "regional_weights": metric["regional_weights"],
            "prediction_shape": list(regional_prediction.shape),
            "prediction_finite": True,
        }

    output = {
        "smoke": "PASS",
        "feature_dimension": 12,
        "holdouts": list(results),
        "results": results,
        "cache_rows": len(cache),
        "macro_regions": [name for name, _ in regional.REGION_DEFS],
    }
    path = regional.OUT / "smoke_result.json"
    path.write_text(json.dumps(output, indent=2, default=float))
    print(json.dumps(output, indent=2, default=float), flush=True)
    print("SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
