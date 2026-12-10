"""I1b regional spread rescaling for split-pool precipitation (CX-regional-pr-spread).

The splitpr method applies a global spread (unweighted mean over KPR members). The rnNSE metric
weights AR6 land regions equally. Rescaling pr spread per AR6 region (matching the regional
variance of training scenarios to the target year's forced variance) should improve the 6
precipitation indices (Rx5day, CDD, CWD, R95p, R10mm, SDII) that sit at the 1/K cap, without
changing temperature indices.

Usage: python splitpr_regional.py run <target> <kpr> <nworkers>   (target ssp126 | ssp370 | ssp245)
       python splitpr_regional.py smoke                              (2-holdout stride-5 quick eval)
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS, WORK
from taxis import FULL_DAYS, LAST_YEAR, OUT as TAXIS, _init, analog_table, run_task
import scoring as S

PR = [INDEX_COLS.index(c) for c in ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")]
# Use workdir for outputs since data/derived is read-only
OUT = WORK / "out" / "splitpr_regional"
MASK, LATS = S.rnNSE._decode_mask()
COSW = np.cos(np.deg2rad(LATS))
REGIONS = np.unique(MASK[MASK >= 0])


def days_in(scen: str, year: int) -> int:
    """Days of a stored year: 2100 of every SSP file and historical 2014 hold 364 days."""
    return FULL_DAYS - 1 if year == LAST_YEAR or (scen == "historical" and year == 2014) else FULL_DAYS


def compute_regional_variance(idx_pool: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
    """
    Compute per-region variance of pr indices across the pool.
    
    Parameters
    ----------
    idx_pool : (N, 15, 192, 288) array of index maps
    region_mask : (192, 288) AR6 region mask
    
    Returns
    -------
    var_per_region : (6, n_regions) variance for each pr index and region
    """
    n_regions = len(REGIONS)
    var_per_region = np.zeros((6, n_regions), dtype=np.float64)
    for i, c in enumerate(PR):
        pool_vals = idx_pool[:, c]  # (N, 192, 288)
        var_cell = pool_vals.var(axis=0)  # (192, 288)
        for r_idx, rc in enumerate(REGIONS):
            in_region = (region_mask == rc)
            w = COSW[:, None] * in_region
            total_w = w.sum()
            if total_w < 1e-12:
                var_per_region[i, r_idx] = np.nan
            else:
                # Area-weighted mean of per-cell variance
                var_per_region[i, r_idx] = float(np.sum(var_cell[in_region] * w[in_region]) / total_w)
    return var_per_region


def run(target: str, kpr: int, nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    t1 = np.load(TAXIS / f"pred_{target}_taxis_k45.npy")
    prpool = ["historical"] + pool
    table = analog_table(libs, prpool, tg, kpr)
    years = tg.index.to_numpy()
    want = {}
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for scen, y, _ in rows:
            if days_in(scen, y) != nd:
                want[(scen, y, nd)] = None
    print(f"{target} kpr={kpr}: {len(want)} template-years to regenerate", flush=True)
    with Pool(nw, initializer=_init) as p:
        for task, res in p.imap_unordered(run_task, sorted(want)):
            if isinstance(res, str):
                raise RuntimeError(f"task {task} failed:\n{res}")
            want[task] = res
    lib_idx = np.concatenate([libs[s]["idx"] for s in prpool])
    
    # Build the pr pool index array (N, 15, 192, 288)
    pr_pool_idx = lib_idx  # Already concatenated historical + pool SSPs
    
    # Compute per-region variance of the pr pool (training variance)
    print("Computing regional variance of pr pool...", flush=True)
    var_pool = compute_regional_variance(pr_pool_idx, MASK)  # (6, n_regions)
    
    pred = t1.copy()
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        members = [want[(s, y, nd)] if (s, y, nd) in want else lib_idx[j] for s, y, j in rows]
        
        # For this target year, compute per-region variance of the KPR members (target variance)
        member_pr = np.stack([m[PR] for m in members], axis=0)  # (KPR, 6, 192, 288)
        var_target = np.zeros((6, len(REGIONS)), dtype=np.float64)
        for i in range(6):
            var_cell = member_pr[:, i].var(axis=0)  # (192, 288)
            for r_idx, rc in enumerate(REGIONS):
                in_region = (MASK == rc)
                w = COSW[:, None] * in_region
                total_w = w.sum()
                if total_w < 1e-12:
                    var_target[i, r_idx] = np.nan
                else:
                    var_target[i, r_idx] = float(np.sum(var_cell[in_region] * w[in_region]) / total_w)
        
        # Compute rescaling factors per region: sqrt(var_target / var_pool)
        # Where var_pool is 0 or NaN, use 1.0 (no rescaling)
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = np.sqrt(np.where(var_pool > 1e-12, var_target / var_pool, 1.0))
        scale = np.nan_to_num(scale, nan=1.0, posinf=1.0, neginf=1.0)
        
        # Apply rescaling to each member's pr anomaly per region
        # Anomaly = member - mean(member) over KPR
        mean_pr = member_pr.mean(axis=0)  # (6, 192, 288)
        for i in range(6):
            # Reshape for broadcasting: scale is (n_regions,), need (1, 192, 288)
            scale_map = np.zeros((192, 288), dtype=np.float32)
            for r_idx, rc in enumerate(REGIONS):
                in_region = (MASK == rc)
                scale_map[in_region] = scale[i, r_idx]
            # Apply to each member's anomaly
            for m_idx in range(len(members)):
                anomaly = members[m_idx][PR[i]] - mean_pr[i]
                members[m_idx][PR[i]] = mean_pr[i] + anomaly * scale_map
        
        # Average the rescaled members
        pred[t][PR] = np.mean([m[PR] for m in members], axis=0, dtype=np.float32)
    
    assert np.isfinite(pred).all()
    tmp_cols = [i for i in range(len(INDEX_COLS)) if i not in PR]
    assert np.array_equal(pred[:, tmp_cols], t1[:, tmp_cols]), "temperature indices must equal T1"
    out = OUT / f"pred_{target}_splitpr_regional_k{kpr}.npy"
    np.save(out, pred)
    info = {"target": target, "kpr": kpr, "regenerated": [list(x) for x in sorted(want)]}
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        info["t1"] = S.per_index_scores(gt, t1)
        info["splitpr_regional"] = S.per_index_scores(gt, pred)
        info["t1_mean"] = float(np.mean(list(info["t1"].values())))
        info["splitpr_regional_mean"] = float(np.mean(list(info["splitpr_regional"].values())))
        print("EVAL %s kpr%d t1 %.5f splitpr_regional %.5f" % (target, kpr, info["t1_mean"], info["splitpr_regional_mean"]))
        print(" ".join(f"{INDEX_COLS[c]}:{info['t1'][INDEX_COLS[c]]:.3f}>{info['splitpr_regional'][INDEX_COLS[c]]:.3f}" for c in PR))
    (OUT / f"info_{target}_kpr{kpr}.json").write_text(json.dumps(info, indent=1, default=float))
    print("wrote", out)


def smoke() -> None:
    """Quick 2-holdout stride-5 evaluation to compare with global splitpr."""
    print("=== SMOKE TEST: splitpr_regional vs splitpr global ===")
    for target in ["ssp126", "ssp370"]:
        print(f"\n--- {target} ---")
        libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
        pool = [s for s in TRAIN_SSPS if s != target]
        tg, _ = target_gmt(libs, target, pool)
        t1 = np.load(TAXIS / f"pred_{target}_taxis_k45.npy")
        gt = libs[target]["idx"]
        
        # Global splitpr K135 (from R1)
        global_path = DERIVED / "splitpr" / f"pred_{target}_splitpr_k135.npy"
        if global_path.exists():
            global_pred = np.load(global_path)
            global_scores = S.per_index_scores(gt, global_pred)
            print(f"Global splitpr K135: mean={np.mean(list(global_scores.values())):.5f}")
            for c in PR:
                print(f"  {INDEX_COLS[c]}: {global_scores[INDEX_COLS[c]]:.5f}")
        else:
            print("Global splitpr K135 not found, skipping comparison")
        
        # Regional splitpr K135
        regional_path = OUT / f"pred_{target}_splitpr_regional_k135.npy"
        if regional_path.exists():
            regional_pred = np.load(regional_path)
            regional_scores = S.per_index_scores(gt, regional_pred)
            print(f"Regional splitpr K135: mean={np.mean(list(regional_scores.values())):.5f}")
            for c in PR:
                print(f"  {INDEX_COLS[c]}: {regional_scores[INDEX_COLS[c]]:.5f}")
        else:
            print("Regional splitpr K135 not found, run the build first")


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        smoke()
    else:
        assert sys.argv[1] == "run", __doc__
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
