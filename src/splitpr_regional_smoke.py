"""Quick smoke test for CX-regional-pr-spread: single year, K=5.

Just verifies the code runs and produces finite output.
"""
from __future__ import annotations

import sys

import numpy as np

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS, WORK
from taxis import FULL_DAYS, LAST_YEAR, OUT as TAXIS, _init, analog_table, run_task
import scoring as S

PR = [INDEX_COLS.index(c) for c in ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")]
OUT = WORK / "out" / "splitpr_regional"
MASK, LATS = S.rnNSE._decode_mask()
COSW = np.cos(np.deg2rad(LATS))
REGIONS = np.unique(MASK[MASK >= 0])


def days_in(scen: str, year: int) -> int:
    return FULL_DAYS - 1 if year == LAST_YEAR or (scen == "historical" and year == 2014) else FULL_DAYS


def compute_regional_variance(idx_pool: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
    n_regions = len(REGIONS)
    var_per_region = np.zeros((6, n_regions), dtype=np.float64)
    for i, c in enumerate(PR):
        pool_vals = idx_pool[:, c]
        var_cell = pool_vals.var(axis=0)
        for r_idx, rc in enumerate(REGIONS):
            in_region = (region_mask == rc)
            w = COSW[:, None] * in_region
            total_w = w.sum()
            if total_w < 1e-12:
                var_per_region[i, r_idx] = np.nan
            else:
                var_per_region[i, r_idx] = float(np.sum(var_cell[in_region] * w[in_region]) / total_w)
    return var_per_region


def run_smoke() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== QUICK SMOKE TEST: splitpr_regional (single year, K=5) ===")
    
    target = "ssp370"
    kpr = 5
    
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    t1 = np.load(TAXIS / f"pred_{target}_taxis_k45.npy")
    gt = libs[target]["idx"]
    
    # Just test on year 2050 (index ~7)
    test_idx = 7  # 2050
    test_year = tg.index[test_idx]
    print(f"Testing on target year {test_year}")
    
    prpool = ["historical"] + pool
    table = analog_table(libs, prpool, tg, kpr)
    years = tg.index.to_numpy()
    
    rows = table[test_idx]
    nd = FULL_DAYS - 1 if years[test_idx] == LAST_YEAR else FULL_DAYS
    
    want = {}
    for scen, y, _ in rows:
        if days_in(scen, y) != nd:
            want[(scen, y, nd)] = None
    print(f"  {len(want)} template-years to regenerate")
    
    if want:
        from multiprocessing import Pool
        with Pool(4, initializer=_init) as p:
            for task, res in p.imap_unordered(run_task, sorted(want)):
                if isinstance(res, str):
                    raise RuntimeError(f"task {task} failed:\n{res}")
                want[task] = res
    
    lib_idx = np.concatenate([libs[s]["idx"] for s in prpool])
    pr_pool_idx = lib_idx
    var_pool = compute_regional_variance(pr_pool_idx, MASK)
    
    members = [want[(s, y, nd)] if (s, y, nd) in want else lib_idx[j] for s, y, j in rows]
    
    member_pr = np.stack([m[PR] for m in members], axis=0)
    var_target = np.zeros((6, len(REGIONS)), dtype=np.float64)
    for i in range(6):
        var_cell = member_pr[:, i].var(axis=0)
        for r_idx, rc in enumerate(REGIONS):
            in_region = (MASK == rc)
            w = COSW[:, None] * in_region
            total_w = w.sum()
            if total_w < 1e-12:
                var_target[i, r_idx] = np.nan
            else:
                var_target[i, r_idx] = float(np.sum(var_cell[in_region] * w[in_region]) / total_w)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = np.sqrt(np.where(var_pool > 1e-12, var_target / var_pool, 1.0))
    scale = np.nan_to_num(scale, nan=1.0, posinf=1.0, neginf=1.0)
    
    mean_pr = member_pr.mean(axis=0)
    for i in range(6):
        scale_map = np.zeros((192, 288), dtype=np.float32)
        for r_idx, rc in enumerate(REGIONS):
            in_region = (MASK == rc)
            scale_map[in_region] = scale[i, r_idx]
        for m_idx in range(len(members)):
            anomaly = members[m_idx][PR[i]] - mean_pr[i]
            members[m_idx][PR[i]] = mean_pr[i] + anomaly * scale_map
    
    avg_pr = np.mean([m[PR] for m in members], axis=0, dtype=np.float32)
    pred_row = t1[test_idx].copy()
    pred_row[PR] = avg_pr
    
    assert np.isfinite(pred_row).all()
    print("  Output is finite: PASS")
    
    # Compare with T1 (no splitpr)
    t1_scores = S.per_index_scores(gt[test_idx:test_idx+1], pred_row[None])
    print(f"  T1 scores (pr only):")
    for c in PR:
        print(f"    {INDEX_COLS[c]}: {t1_scores[INDEX_COLS[c]]:.5f}")
    
    # Save
    out_path = OUT / f"pred_{target}_splitpr_regional_k{kpr}_smoke.npy"
    np.save(out_path, pred_row[None])
    print(f"  Saved to {out_path}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    run_smoke()
