"""Per-gas forcing analog emulator with taxis K45 structure for temperature + R1 splitpr K135 for precipitation.

Temperature carrier: per-gas ERF forcing vectors [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global]
with learned diagonal Mahalanobis weights (leave-one-SSP-out); pool = historical + 2 training SSPS; K=45.

Precipitation carrier: R1 splitpr K135 (derived/splitpr/pred_ssp245_splitpr_k135.npy) — already graded best pr.

Usage: python pergas_taxis.py run <target: ssp245|ssp126|ssp370|ssp585> <k_temp> <n_workers>
       python pergas_taxis.py loso <holdout>
       python pergas_taxis.py write <k_temp>
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from analog import TRAIN_SSPS, load_lib, smoothed_gmt, target_gmt
from common import DERIVED, INDEX_COLS, OfficialIndexer, annual_index_maps, open_daily
from index_lib import PREPEND_DAYS
import scoring as S

# Output directory under workdir (DERIVED is read-only)
WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "out" / "pergas_taxis"
FULL_DAYS, LAST_YEAR = 365, 2100
SMOOTH = 21  # running-mean window for GMT smoothing (matching analog.py)
_ST: dict = {}

# Temperature indices (0-8): TXx, TNn, SU, TR, FD, ID, WSDI, CSDI, GSL
TEMP_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8]
# Precipitation indices (9-14): Rx5day, CDD, CWD, R95p, R10mm, SDII
PR_IDX = [9, 10, 11, 12, 13, 14]

# Forcing components in order (matching analog_pergas.forcing_vectors)
FORCING_NAMES = ["GMT_smoothed", "ERF_CO2", "ERF_CH4", "ERF_N2O", "ERF_CFC", "SO2_global"]


def _init() -> None:
    _ST["indexer"] = OfficialIndexer()
    _ST["ds"] = {}


def fit_axis(ds: xr.Dataset, year: int, ndays: int) -> xr.Dataset:
    """Daily fields of `year` (plus prepended days) cut or padded to `ndays` days in `year`."""
    n = int((ds["time"].dt.year == year).sum())
    if n == ndays:
        return ds
    if n == ndays + 1:
        return ds.isel(time=slice(0, -1))
    if n == ndays - 1:
        last = ds.isel(time=[-1])
        return xr.concat([ds, last.assign_coords(time=last["time"] + pd.Timedelta(days=1))], dim="time")
    raise ValueError(f"year {year}: {n} days cannot become {ndays}")


def run_task(task: tuple[str, int, int]) -> tuple[tuple[str, int, int], np.ndarray | str]:
    """Generate annual index maps for one template year on the test time axis."""
    scen, year, ndays = task
    try:
        t0 = time.time()
        if scen not in _ST["ds"]:
            _ST["ds"][scen] = open_daily(scen)
        ds = fit_axis(_ST["ds"][scen].year(year, PREPEND_DAYS), year, ndays)
        idx = annual_index_maps(_ST["indexer"], ds, year)
        print(f"ok {scen} {year} -> {ndays}d {time.time() - t0:.1f}s nonfinite={int(~np.isfinite(idx).all())}", flush=True)
        return task, idx.astype(np.float32)
    except Exception:
        return task, traceback.format_exc()


# ---- Forcing distance metric (from analog_pergas) ----

def load_forcings() -> pd.DataFrame:
    """Load forcing table with per-gas ERF columns."""
    from gmt_model import load_forcings as _load_forcings
    return _load_forcings()


def forcing_vectors(df: pd.DataFrame, libs: dict) -> dict[str, np.ndarray]:
    """
    Compute per-year forcing vectors for all scenarios.
    Returns dict[scenario] -> array (n_years, 6) with columns [GMT_smoothed, ERF_CO2, ERF_CH4, ERF_N2O, ERF_CFC, SO2_global].
    Matches analog_pergas.forcing_vectors exactly.
    """
    # Deduplicate historical forcing data (it has 2 rows per year)
    df = df.drop_duplicates(subset=["scen", "year"], keep="first").reset_index(drop=True)

    # Compute per-gas ERF components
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

    # Split by scenario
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


def learn_metric(libs: dict, vecs: dict, holdout: str, train: list[str]) -> np.ndarray:
    """
    Learn diagonal Mahalanobis weights by leave-one-SSP-out on the training set.
    Returns weights array of shape (6,) for the 6 forcing components.
    """
    pool = ["historical"] + train
    pool_years = np.concatenate([libs[s]["years"] for s in pool])
    pool_vecs = np.vstack([vecs[s] for s in pool])
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])

    # Leave-one-SSP-out within training set
    weights_list = []
    for ho in train:
        rest = [s for s in train if s != ho]
        pool_lo = ["historical"] + rest
        pool_years_lo = np.concatenate([libs[s]["years"] for s in pool_lo])
        pool_vecs_lo = np.vstack([vecs[s] for s in pool_lo])
        pool_idx_lo = np.concatenate([libs[s]["idx"] for s in pool_lo])

        tg_lo, _ = target_gmt(libs, ho, rest)
        tgt_years = tg_lo.index.to_numpy()
        tgt_vecs_lo = []
        for y in tgt_years:
            for s in ["ssp126", "ssp370", "ssp585"]:
                if y in libs[s]["years"]:
                    idx = np.where(libs[s]["years"] == y)[0][0]
                    tgt_vecs_lo.append(vecs[s][idx])
                    break
        tgt_vecs_lo = np.array(tgt_vecs_lo)

        # Grid search over diagonal weights (log space)
        best_w = np.ones(6)
        best_score = -np.inf
        for scale in np.logspace(-3, 2, 20):
            w = np.ones(6) * scale
            dist = np.sqrt(np.sum(w * (tgt_vecs_lo[:, np.newaxis, :] - pool_vecs_lo[np.newaxis, :, :]) ** 2, axis=2))
            nn_idx = np.argpartition(dist, 45, axis=1)[:, :45]
            pred = np.mean(pool_idx_lo[nn_idx], axis=1)
            gt = libs[ho]["idx"]
            score = float(np.mean(list(S.per_index_scores(gt, pred).values())))
            if score > best_score:
                best_score = score
                best_w = w
        weights_list.append(best_w)

    # Average weights across leave-one-out folds
    return np.mean(weights_list, axis=0)


def analog_predict_pergas(libs: dict, vecs: dict, weights: np.ndarray, pool: list[str],
                          target_gmt_series: pd.Series, k: int) -> np.ndarray:
    """
    Predict using per-gas forcing distance.
    Returns (n_target, 15, 192, 288) predictions for all indices.
    """
    pool_idx = np.concatenate([libs[s]["idx"] for s in pool])
    pool_vecs = np.vstack([vecs[s] for s in pool])

    target_years = target_gmt_series.index.to_numpy()
    tgt_vecs = []
    for y in target_years:
        for scen in ["ssp126", "ssp370", "ssp585"]:
            if y in libs[scen]["years"]:
                idx = np.where(libs[scen]["years"] == y)[0][0]
                tgt_vecs.append(vecs[scen][idx])
                break
    tgt_vecs = np.array(tgt_vecs)

    diff = tgt_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]
    dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))
    nn_idx = np.argpartition(dist, k, axis=1)[:, :k]
    pred = np.mean(pool_idx[nn_idx], axis=1)
    return pred


# ---- Main run functions ----

def analog_table(libs: dict, pool: list[str], tg: pd.Series, k: int) -> list[list[tuple[str, int, int]]]:
    """Build analog table using per-gas forcing distance."""
    pool_vecs = np.vstack([_ST.get("vecs", {})[s] for s in pool])
    weights = _ST.get("weights")

    target_years = tg.index.to_numpy()
    tgt_vecs = np.vstack([_ST.get("vecs", {})[s][np.where(libs[s]["years"] == y)[0][0]]
                          for y in target_years
                          for s in ["ssp126", "ssp370", "ssp585"] if y in libs[s]["years"]])

    diff = tgt_vecs[:, np.newaxis, :] - pool_vecs[np.newaxis, :, :]
    dist = np.sqrt(np.sum(weights * diff ** 2, axis=2))
    nn_idx = np.argpartition(dist, k, axis=1)[:, :k]

    table = []
    for t in range(len(target_years)):
        rows = []
        for rank, j in enumerate(nn_idx[t]):
            # Map flat index back to (scen, year, pool_index)
            offset = 0
            for s in pool:
                n = len(libs[s]["years"])
                if j < offset + n:
                    rows.append((s, int(libs[s]["years"][j - offset]), j - offset))
                    break
                offset += n
        table.append(rows)
    return table


def run(target: str, k_temp: int, nw: int) -> None:
    """Full run for one target scenario (ssp245 for submission)."""
    OUT.mkdir(parents=True, exist_ok=True)

    # Load libraries for all scenarios
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    train = pool  # same for metric learning

    # Compute forcing vectors
    df = load_forcings()
    vecs = forcing_vectors(df, libs)
    _ST["vecs"] = vecs

    # Learn metric on leave-one-SSP-out within training set
    weights = learn_metric(libs, vecs, target, train)
    _ST["weights"] = weights
    print(f"Learned weights for {target}: {dict(zip(FORCING_NAMES, weights))}", flush=True)

    # Target GMT from emulator fit on hist + train
    tg, _ = target_gmt(libs, target, train)

    # Build analog table using per-gas forcing distance
    table = analog_table(libs, ["historical"] + train, tg, k_temp)
    years = tg.index.to_numpy()

    # Determine which template years need regeneration
    want = {}
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for scen, y, _ in rows:
            have = FULL_DAYS - 1 if y == LAST_YEAR else FULL_DAYS
            if have != nd:
                want[(scen, y, nd)] = None

    print(f"{target} k_temp={k_temp}: {len(want)} template-years to regenerate", flush=True)

    # Regenerate needed template years
    with Pool(nw, initializer=_init) as p:
        for task, res in p.imap_unordered(run_task, sorted(want)):
            if isinstance(res, str):
                raise RuntimeError(f"task {task} failed:\n{res}")
            want[task] = res

    # Base prediction: mean over K_temp analogs for all indices
    p_idx = np.concatenate([libs[s]["idx"] for s in ["historical"] + train])
    pred = np.zeros((len(years), len(INDEX_COLS), 192, 288), dtype=np.float32)
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        pred[t] = np.mean([want.get((s, y, nd), p_idx[j]) for s, y, j in rows], axis=0, dtype=np.float32)

    assert np.isfinite(pred).all()

    # Save temperature-only prediction
    out_temp = OUT / f"pred_{target}_pergas_taxis_temp_k{k_temp}.npy"
    np.save(out_temp, pred)
    print(f"wrote temperature prediction to {out_temp}")

    # Merge with R1 splitpr K135 for precipitation
    splitpr_path = DERIVED / "splitpr" / f"pred_{target}_splitpr_k135.npy"
    if not splitpr_path.exists():
        raise FileNotFoundError(f"R1 splitpr K135 file not found: {splitpr_path}")

    splitpr = np.load(splitpr_path)
    assert splitpr.shape == pred.shape, f"Shape mismatch: splitpr {splitpr.shape} vs pred {pred.shape}"

    # Verify temperature indices match (they should since splitpr uses T1 temperature)
    # But our pred uses per-gas temperature, so we only take pr from splitpr
    merged = pred.copy()
    merged[:, PR_IDX] = splitpr[:, PR_IDX]

    assert np.isfinite(merged).all()

    # Verify temperature indices unchanged from pred
    assert np.array_equal(merged[:, TEMP_IDX], pred[:, TEMP_IDX]), "temperature indices must equal per-gas pred"

    out = OUT / f"pred_{target}_pergas_taxis_k{k_temp}_splitpr_k135.npy"
    np.save(out, merged)

    info = {"target": target, "k_temp": k_temp, "k_pr": 135,
            "regenerated": [list(x) for x in sorted(want)],
            "weights": dict(zip(FORCING_NAMES, weights.tolist()))}

    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        info["pergas_temp"] = S.per_index_scores(gt, pred)
        info["merged"] = S.per_index_scores(gt, merged)
        info["pergas_temp_mean"] = float(np.mean(list(info["pergas_temp"].values())))
        info["merged_mean"] = float(np.mean(list(info["merged"].values())))
        print(f"EVAL {target} k_temp={k_temp} pergas_temp {info['pergas_temp_mean']:.5f} merged {info['merged_mean']:.5f}")
        print(" ".join(f"{INDEX_COLS[c]}:{info['pergas_temp'][INDEX_COLS[c]]:.3f}>{info['merged'][INDEX_COLS[c]]:.3f}" for c in PR_IDX))

    (OUT / f"info_{target}_k{k_temp}_splitpr135.json").write_text(json.dumps(info, indent=1, default=float))
    print("wrote", out)


def loso(holdout: str) -> None:
    """Leave-one-scenario-out evaluation on training scenarios."""
    train = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical", holdout] + train}

    df = load_forcings()
    vecs = forcing_vectors(df, libs)
    _ST["vecs"] = vecs

    weights = learn_metric(libs, vecs, holdout, train)
    _ST["weights"] = weights
    print(f"Learned weights for {holdout}: {dict(zip(FORCING_NAMES, weights))}", flush=True)

    tg, _ = target_gmt(libs, holdout, train)

    for k_temp in [45]:  # R1 uses K45 for temperature
        table = analog_table(libs, ["historical"] + train, tg, k_temp)
        years = tg.index.to_numpy()

        want = {}
        for t, rows in enumerate(table):
            nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
            for scen, y, _ in rows:
                have = FULL_DAYS - 1 if y == LAST_YEAR else FULL_DAYS
                if have != nd:
                    want[(scen, y, nd)] = None

        with Pool(4, initializer=_init) as p:
            for task, res in p.imap_unordered(run_task, sorted(want)):
                if isinstance(res, str):
                    raise RuntimeError(f"task {task} failed:\n{res}")
                want[task] = res

        p_idx = np.concatenate([libs[s]["idx"] for s in ["historical"] + train])
        pred = np.zeros((len(years), len(INDEX_COLS), 192, 288), dtype=np.float32)
        for t, rows in enumerate(table):
            nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
            pred[t] = np.mean([want.get((s, y, nd), p_idx[j]) for s, y, j in rows], axis=0, dtype=np.float32)

        # Merge with splitpr for evaluation
        splitpr_path = DERIVED / "splitpr" / f"pred_{holdout}_splitpr_k135.npy"
        if splitpr_path.exists():
            splitpr = np.load(splitpr_path)
            merged = pred.copy()
            merged[:, PR_IDX] = splitpr[:, PR_IDX]
        else:
            merged = pred

        scores = S.per_index_scores(libs[holdout]["idx"], merged)
        mean_score = float(np.mean(list(scores.values())))
        print(f"EVAL pergas_taxis 2-holdout {holdout} k_temp={k_temp} mean={mean_score:.5f}")
        print(" ".join(f"{c}:{scores[c]:.5f}" for c in INDEX_COLS))
        (OUT / f"loso_{holdout}_k{k_temp}_splitpr135.json").write_text(
            json.dumps({"scores": scores, "mean": mean_score, "weights": dict(zip(FORCING_NAMES, weights.tolist()))}, indent=1)
        )


def write_submission(k_temp: int = 45) -> None:
    """Write ssp245 submission parquet for the merged carrier."""
    from write_submission import write_submission as write_sub
    pred = np.load(OUT / f"pred_ssp245_pergas_taxis_k{k_temp}_splitpr_k135.npy")
    out_path = OUT / f"climx_pergas_taxis_k{k_temp}_splitpr135.parquet"
    write_sub(pred, out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    if mode == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "loso":
        loso(sys.argv[2])
    elif mode == "write":
        write_submission(int(sys.argv[2]) if len(sys.argv) > 2 else 45)
    else:
        raise SystemExit(__doc__)
