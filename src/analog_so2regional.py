"""Regional-SO2 forcing-distance analog emulator for ClimX.

The base six features are inherited from :mod:`analog_pergas`:
[GMT, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global].
Six additional features are day-weighted annual, cos-lat-weighted means of
spatial SO2 over six macro groups of the official AR6 land-region mask.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

import analog_pergas as base
import gmt_model as G
import scoring as S
from common import FULL, LIB, SCEN_YEARS

OUT = Path(__file__).resolve().parents[1] / "out" / "so2regional"
FULL_CACHE = OUT / "regional_so2_annual.csv"
SMOKE_CACHE = OUT / "smoke_regional_so2_annual.csv"
TRAIN_SSPS = ["ssp126", "ssp370", "ssp585"]
STRIDE = 5

REGION_DEFS = [
    ("north_america", tuple(range(0, 7))),
    ("south_america", tuple(range(7, 16))),
    ("europe", tuple(range(16, 20))),
    ("africa", tuple(range(20, 28))),
    ("asia", tuple(range(28, 39))),
    ("oceania", tuple(range(39, 44))),
]
MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def region_masks() -> tuple[list[np.ndarray], np.ndarray]:
    """Return six land-cell masks and their cos-lat weights."""
    masks = []
    weights = []
    for _, codes in REGION_DEFS:
        mask = np.isin(S.MASK, np.asarray(codes, dtype=np.int16))
        masks.append(mask)
        weights.append(np.cos(np.deg2rad(S.LATS))[:, None] * mask)
    return masks, np.asarray(weights, dtype=np.float64)


def monthly_region_means(fields: np.ndarray, masks: list[np.ndarray],
                         weights: np.ndarray) -> np.ndarray:
    """Aggregate (month,lat,lon) SO2 to (month,6) macro-region means."""
    fields = np.asarray(fields, dtype=np.float64)
    out = np.empty((fields.shape[0], len(masks)), dtype=np.float64)
    for j, (mask, weight) in enumerate(zip(masks, weights)):
        valid = mask & np.isfinite(fields)
        w = np.where(valid, weight, 0.0)
        denominator = w.sum()
        out[:, j] = np.nansum(np.where(valid, fields, 0.0) * w, axis=(1, 2)) / denominator
    return out


def read_months(path: Path, scenario_index: int, start_month: int,
                n_months: int) -> np.ndarray:
    """Read one contiguous monthly SO2 slab without loading the whole field."""
    with Dataset(path) as ds:
        var = ds["SO2"]
        raw = var[scenario_index, start_month:start_month + n_months, :, :]
        return np.ma.filled(np.asarray(raw, dtype=np.float64), np.nan)


def source_requests(smoke: bool = False) -> list[dict]:
    """Describe monthly source slabs; historical forcing axes are continuous."""
    hist1 = FULL / "NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1850_1931.nc"
    hist2 = FULL / "NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1932_2014.nc"
    all_forcings = FULL / "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc"
    if smoke:
        return [
            dict(scen="historical", path=hist1, scenario_index=0,
                 start_month=0, start_year=1850, n_years=2),
            dict(scen="historical", path=hist2, scenario_index=0,
                 start_month=984, start_year=1932, n_years=2),
            dict(scen="ssp126", path=all_forcings, scenario_index=0,
                 start_month=0, start_year=2015, n_years=2),
            dict(scen="ssp370", path=all_forcings, scenario_index=2,
                 start_month=0, start_year=2015, n_years=2),
            dict(scen="ssp585", path=all_forcings, scenario_index=3,
                 start_month=0, start_year=2015, n_years=2),
        ]
    return [
        dict(scen="historical", path=hist1, scenario_index=0,
             start_month=0, start_year=1850, n_years=82),
        dict(scen="historical", path=hist2, scenario_index=0,
             start_month=984, start_year=1932, n_years=83),
        dict(scen="ssp126", path=all_forcings, scenario_index=0,
             start_month=0, start_year=2015, n_years=86),
        dict(scen="ssp370", path=all_forcings, scenario_index=2,
             start_month=0, start_year=2015, n_years=86),
        dict(scen="ssp585", path=all_forcings, scenario_index=3,
             start_month=0, start_year=2015, n_years=86),
    ]


def build_cache(cache_path: Path, smoke: bool = False) -> pd.DataFrame:
    """Extract annual macro-region SO2 directly from organiser NetCDF files."""
    OUT.mkdir(parents=True, exist_ok=True)
    masks, weights = region_masks()
    rows = []
    for request in source_requests(smoke=smoke):
        n_years = request["n_years"]
        fields = read_months(request["path"], request["scenario_index"],
                             request["start_month"], n_years * 12)
        monthly = monthly_region_means(fields, masks, weights)
        annual = np.empty((n_years, len(REGION_DEFS)), dtype=np.float64)
        for y in range(n_years):
            block = monthly[y * 12:(y + 1) * 12]
            annual[y] = np.sum(block * MONTH_DAYS[:, None], axis=0) / MONTH_DAYS.sum()
        years = request["start_year"] + np.arange(n_years)
        for year, values in zip(years, annual):
            row = {"scen": request["scen"], "year": int(year)}
            for j, (name, _) in enumerate(REGION_DEFS):
                row[f"so2_{name}"] = float(values[j])
            rows.append(row)
        print(f"SO2 cache: {request['scen']} {years[0]}-{years[-1]}", flush=True)
    frame = pd.DataFrame(rows)
    columns = ["scen", "year"] + [f"so2_{name}" for name, _ in REGION_DEFS]
    frame = frame[columns].sort_values(["scen", "year"]).reset_index(drop=True)
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(cache_path)
    metadata = {
        "macro_regions": {name: list(codes) for name, codes in REGION_DEFS},
        "spatial_weight": "cos(latitude) over official AR6 land-region cells",
        "annual_weight": "day-weighted mean of 12 monthly regional means",
        "source": "organiser spatial SO2 forcing variables",
        "smoke": smoke,
    }
    cache_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
    return frame


def required_pairs(smoke: bool = False) -> set[tuple[str, int]]:
    if smoke:
        return {("historical", 1850), ("historical", 1851),
                ("historical", 1932), ("historical", 1933),
                ("ssp126", 2015), ("ssp126", 2016),
                ("ssp370", 2015), ("ssp370", 2016),
                ("ssp585", 2015), ("ssp585", 2016)}
    pairs = {("historical", y) for y in SCEN_YEARS["historical"]}
    for scen in TRAIN_SSPS:
        pairs.update((scen, y) for y in SCEN_YEARS[scen])
    return pairs


def ensure_cache(cache_path: Path, smoke: bool = False,
                 force: bool = False) -> pd.DataFrame:
    required = required_pairs(smoke)
    if cache_path.exists() and not force:
        frame = pd.read_csv(cache_path)
        have = set(zip(frame["scen"], frame["year"]))
        values = frame[[c for c in frame.columns if c.startswith("so2_")]].to_numpy()
        if required.issubset(have) and np.isfinite(values).all():
            return frame
    return build_cache(cache_path, smoke=smoke)


def extend_vectors(global_vectors: dict[str, np.ndarray],
                   regional: pd.DataFrame) -> dict[str, np.ndarray]:
    """Append six annual regional SO2 values to the six per-gas features."""
    out = {}
    value_columns = [f"so2_{name}" for name, _ in REGION_DEFS]
    for scen, vectors in global_vectors.items():
        rows = regional[regional["scen"] == scen].sort_values("year")
        expected = set(SCEN_YEARS[scen])
        if set(rows["year"].astype(int)) != expected:
            raise ValueError(f"regional SO2 years do not match {scen}")
        values = rows[value_columns].to_numpy(dtype=np.float64)
        if values.shape != (len(vectors), 6) or not np.isfinite(values).all():
            raise ValueError(f"invalid regional SO2 matrix for {scen}: {values.shape}")
        out[scen] = np.column_stack([vectors, values])
    return out


def regional_terms(target: np.ndarray, pool: np.ndarray,
                   scales: np.ndarray) -> np.ndarray:
    """Squared standardized regional-SO2 differences, shape (target,pool,6)."""
    diff = target[:, None, 6:] - pool[None, :, 6:]
    return (diff / scales[None, None, :]) ** 2


def combined_distance(target: np.ndarray, pool: np.ndarray,
                      base_weights: np.ndarray, regional_weights: np.ndarray,
                      scales: np.ndarray, base_scale: float) -> np.ndarray:
    """Diagonal Mahalanobis distance with inherited base and regional terms."""
    base_diff = target[:, None, :6] - pool[None, :, :6]
    base_d2 = np.sum(base_weights[None, None, :] * base_diff ** 2, axis=2)
    reg_d2 = np.sum(regional_weights[None, None, :] *
                    regional_terms(target, pool, scales), axis=2)
    return np.sqrt(base_d2 / base_scale + reg_d2)


def score_neighbors(gt: np.ndarray, pool_idx: np.ndarray,
                    distance: np.ndarray, k: int) -> float:
    """Mean official 15-index rnNSE for K nearest analog maps."""
    neighbors = np.argpartition(distance, k, axis=1)[:, :k]
    pred = np.mean(pool_idx[neighbors], axis=1)
    return S.score(gt, pred)


def learn_regional_metric(libs: dict, vectors: dict[str, np.ndarray],
                          base_weights: np.ndarray, holdout: str,
                          train: list[str], k: int = base.K,
                          stride: int = STRIDE) -> dict:
    """Learn six diagonal regional weights on the stride-5 holdout split."""
    pool_scenarios = ["historical"] + train
    pool_vectors = np.vstack([vectors[s] for s in pool_scenarios])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool_scenarios])
    eval_indices = np.arange(0, len(libs[holdout]["years"]), stride)
    target_vectors = vectors[holdout][eval_indices]
    gt = libs[holdout]["idx"][eval_indices]

    base_diff = target_vectors[:, None, :6] - pool_vectors[None, :, :6]
    base_d2 = np.sum(base_weights[None, None, :] * base_diff ** 2, axis=2)
    positive = base_d2[base_d2 > 0]
    if positive.size == 0:
        raise ValueError("base per-gas distance has no positive pair")
    base_scale = float(np.median(positive))
    scales = np.std(pool_vectors[:, 6:], axis=0)
    scales = np.where(scales > 1e-12, scales, 1.0)
    reg_terms = regional_terms(target_vectors, pool_vectors, scales)

    current = np.zeros(6, dtype=np.float64)
    current_score = score_neighbors(
        gt, pool_idx,
        combined_distance(target_vectors, pool_vectors, base_weights,
                          current, scales, base_scale), k)
    baseline_score = current_score
    best_score = current_score
    print(f"  Regional metric base score {current_score:.5f}", flush=True)

    grid = np.array([0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    for dim in range(6):
        best_weight = float(current[dim])
        best_dim_score = current_score
        for weight in grid:
            if weight == current[dim]:
                continue
            trial = current.copy()
            trial[dim] = weight
            distance = np.sqrt(base_d2 / base_scale +
                               np.sum(trial[None, None, :] * reg_terms, axis=2))
            trial_score = score_neighbors(gt, pool_idx, distance, k)
            if trial_score > best_dim_score + 1e-12:
                best_dim_score = trial_score
                best_weight = float(weight)
        current[dim] = best_weight
        current_score = best_dim_score
        if current_score > best_score:
            best_score = current_score
        print(f"  regional dim {dim + 1}: weight {best_weight:g}, score {current_score:.5f}",
              flush=True)

    return {
        "base_weights": base_weights.tolist(),
        "regional_weights": current.tolist(),
        "regional_scales": scales.tolist(),
        "base_distance_scale": base_scale,
        "base_split_score": float(baseline_score),
        "best_split_score": float(best_score),
        "k": k,
        "stride": stride,
    }


def target_vectors_for(libs: dict, vectors: dict[str, np.ndarray],
                       target_years: np.ndarray) -> np.ndarray:
    """Resolve target years to their scenario forcing vectors."""
    rows = []
    for year in target_years:
        for scen in TRAIN_SSPS:
            matches = np.where(libs[scen]["years"] == year)[0]
            if matches.size:
                rows.append(vectors[scen][matches[0]])
                break
        else:
            raise ValueError(f"no forcing vector for target year {year}")
    return np.asarray(rows)


def analog_predict_regional(libs: dict, vectors: dict[str, np.ndarray],
                             metric: dict, pool: list[str],
                             target_gmt_series: pd.Series, k: int) -> np.ndarray:
    """Predict index maps with the learned 12-feature diagonal metric."""
    pool_vectors = np.vstack([vectors[s] for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])
    target = target_vectors_for(libs, vectors, target_gmt_series.index.to_numpy())
    distance = combined_distance(
        target, pool_vectors,
        np.asarray(metric["base_weights"], dtype=np.float64),
        np.asarray(metric["regional_weights"], dtype=np.float64),
        np.asarray(metric["regional_scales"], dtype=np.float64),
        float(metric["base_distance_scale"]))
    neighbors = np.argpartition(distance, k, axis=1)[:, :k]
    return np.mean(pool_idx[neighbors], axis=1)


def evaluate_holdout(holdout: str, k: int = base.K,
                     cache_path: Path = FULL_CACHE) -> dict:
    """Evaluate inherited per-gas and extended regional-SO2 analogs."""
    if holdout not in TRAIN_SSPS:
        raise ValueError(f"unsupported holdout {holdout}")
    train = [s for s in TRAIN_SSPS if s != holdout]
    needed = ["historical", holdout] + train
    libs = {scen: base.load_lib(scen) for scen in needed}
    df = G.load_forcings()
    global_vectors = base.forcing_vectors(df, libs)
    regional = ensure_cache(cache_path, smoke=False)
    vectors = extend_vectors(global_vectors, regional)

    base_weights = base.learn_metric(libs, global_vectors, holdout, train)
    print(f"Learned base weights for {holdout}: {base_weights}", flush=True)
    metric = learn_regional_metric(libs, vectors, base_weights, holdout, train, k=k)
    target_gmt, gmt_info = base.target_gmt(libs, holdout, train)
    pool = ["historical"] + train
    gt = libs[holdout]["idx"]
    stride = np.arange(0, len(gt), STRIDE)

    base_prediction = base.analog_predict_pergas(
        libs, global_vectors, base_weights, pool, target_gmt, k)
    base_all = S.score(gt, base_prediction)
    base_stride = S.score(gt[stride], base_prediction[stride])
    base_per_index = S.per_index_scores(gt[stride], base_prediction[stride])
    del base_prediction

    regional_prediction = analog_predict_regional(
        libs, vectors, metric, pool, target_gmt, k)
    regional_all = S.score(gt, regional_prediction)
    regional_stride = S.score(gt[stride], regional_prediction[stride])
    regional_per_index = S.per_index_scores(gt[stride], regional_prediction[stride])
    del regional_prediction

    return {
        "holdout": holdout,
        "k": k,
        "stride": STRIDE,
        "base_pergas": {
            "score_all_years": float(base_all),
            "score_stride5": float(base_stride),
            "per_index_stride5": base_per_index,
        },
        "so2regional": {
            "score_all_years": float(regional_all),
            "score_stride5": float(regional_stride),
            "per_index_stride5": regional_per_index,
            "delta_stride5": float(regional_stride - base_stride),
        },
        "metric": metric,
        "gmt_info": gmt_info,
        "cache": str(cache_path),
    }


def write_evaluation(result: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, default=float))
    tmp.replace(output_path)


def aggregate_results(output_dir: Path) -> dict:
    """Aggregate both holdouts and apply the pre-registered falsifier."""
    results = []
    for holdout in ("ssp126", "ssp370"):
        path = output_dir / f"eval_so2regional_{holdout}_k45.json"
        results.append(json.loads(path.read_text()))
    base = float(np.mean([r["base_pergas"]["score_stride5"] for r in results]))
    regional = float(np.mean([r["so2regional"]["score_stride5"] for r in results]))
    summary = {
        "holdouts": ["ssp126", "ssp370"],
        "stride": STRIDE,
        "base_pergas_score_stride5_mean": base,
        "so2regional_score_stride5_mean": regional,
        "delta_stride5_mean": regional - base,
        "falsifier": "so2regional mean <= pergas mean + 0.0005",
        "falsifier_fired": bool(regional <= base + 0.0005),
        "per_holdout": results,
    }
    path = output_dir / "eval_so2regional_2holdout_k45.json"
    path.write_text(json.dumps(summary, indent=2, default=float))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-cache")
    build.add_argument("--smoke", action="store_true")
    build.add_argument("--force", action="store_true")

    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("holdout", choices=TRAIN_SSPS)
    evaluate.add_argument("--k", type=int, default=base.K)
    evaluate.add_argument("--cache", type=Path, default=FULL_CACHE)
    evaluate.add_argument("--output", type=Path)

    aggregate = sub.add_parser("aggregate")
    aggregate.add_argument("--output-dir", type=Path, default=OUT)

    args = parser.parse_args()
    if args.command == "build-cache":
        path = SMOKE_CACHE if args.smoke else FULL_CACHE
        frame = ensure_cache(path, smoke=args.smoke, force=args.force)
        print(f"Regional SO2 cache: {path} ({len(frame)} rows)", flush=True)
    elif args.command == "evaluate":
        output = args.output or OUT / f"eval_so2regional_{args.holdout}_k{args.k}.json"
        result = evaluate_holdout(args.holdout, args.k, args.cache)
        write_evaluation(result, output)
        print(f"Results written to {output}", flush=True)
        print(f"Base stride5: {result['base_pergas']['score_stride5']:.5f}", flush=True)
        print(f"Regional stride5: {result['so2regional']['score_stride5']:.5f}", flush=True)
    else:
        result = aggregate_results(args.output_dir)
        print(json.dumps({k: v for k, v in result.items() if k != "per_holdout"},
                         indent=2), flush=True)


if __name__ == "__main__":
    main()
