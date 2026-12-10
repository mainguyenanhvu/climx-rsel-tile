"""Smoke test for pr_quantile_mapping: run on ssp245 year 2050 with KPR=5 (small spatial subset)."""
from __future__ import annotations

import sys
sys.path.insert(0, 'src')

from pr_quantile_mapping import (
    TRAIN_SSPS, load_lib, target_gmt, analog_table,
    compute_target_distribution, apply_quantile_mapping_to_field,
    process_qm_task, _init_qm, FULL_DAYS, LAST_YEAR, PREPEND_DAYS,
    PR, INDEX_COLS, OUT, TAXIS, OfficialIndexer, annual_index_maps, open_daily, fit_axis
)
import numpy as np
from multiprocessing import Pool
import scoring as S

def run_smoke():
    OUT.mkdir(parents=True, exist_ok=True)
    target = "ssp245"
    kpr = 5
    nw = 4

    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    t1 = np.load(TAXIS / f"pred_{target}_taxis_k45.npy")
    prpool = ["historical"] + pool
    table = analog_table(libs, prpool, tg, kpr)
    years = tg.index.to_numpy()

    # Only process year 2050
    target_year = 2050
    if target_year not in years:
        print(f"Year {target_year} not in target years", flush=True)
        return

    t_idx = np.where(years == target_year)[0][0]
    target_gmt_val = tg.loc[target_year]
    ndays = FULL_DAYS - 1 if target_year == LAST_YEAR else FULL_DAYS

    print(f"Processing {target} year {target_year} (GMT={target_gmt_val:.3f})...", flush=True)

    # Compute target distribution for this target year (SMALL SUBSET: first 20x20 cells)
    target_dist = compute_target_distribution(target_gmt_val, libs, prpool,
                                               lat_slice=slice(0, 20), lon_slice=slice(0, 20))

    # Prepare tasks for KPR members that need time-axis correction
    rows = table[t_idx]
    tasks = []
    for scen, y, _ in rows:
        member_ndays = FULL_DAYS - 1 if y == LAST_YEAR or (scen == "historical" and y == 2014) else FULL_DAYS
        if member_ndays != ndays:
            tasks.append((scen, y, ndays, target_dist))

    if tasks:
        with Pool(nw, initializer=_init_qm) as p:
            results = list(p.imap_unordered(process_qm_task, tasks))

        # Collect results
        member_indices = {}
        for task, res in results:
            if isinstance(res, str):
                raise RuntimeError(f"task {task} failed:\n{res}")
            member_indices[task[:3]] = res

        # Average pr indices over KPR members
        member_idx_list = []
        for scen, y, _ in rows:
            member_ndays = FULL_DAYS - 1 if y == LAST_YEAR or (scen == "historical" and y == 2014) else FULL_DAYS
            key = (scen, y, ndays) if member_ndays != ndays else (scen, y, member_ndays)
            if key in member_indices:
                member_idx_list.append(member_indices[key])
            else:
                lib_idx = np.concatenate([libs[s]["idx"] for s in prpool])
                pool_idx_map = {}
                idx_offset = 0
                for s in prpool:
                    for j, yy in enumerate(libs[s]["years"]):
                        pool_idx_map[(s, yy)] = idx_offset + j
                    idx_offset += len(libs[s]["years"])
                member_idx_list.append(lib_idx[pool_idx_map[(scen, y)]])

        # Average pr columns
        pred = t1.copy()
        mean_pr = np.mean([m[PR] for m in member_idx_list], axis=0, dtype=np.float32)
        pred[t_idx][PR] = mean_pr

        assert np.isfinite(pred).all()
        tmp_cols = [i for i in range(len(INDEX_COLS)) if i not in PR]
        assert np.array_equal(pred[:, tmp_cols], t1[:, tmp_cols]), "temperature indices must equal T1"

        # Compare with splitpr (global)
        splitpr_path = OUT.parent / "splitpr" / f"pred_{target}_splitpr_k{kpr}.npy"
        if splitpr_path.exists():
            splitpr_pred = np.load(splitpr_path)
            gt = libs[target]["idx"]
            prqm_scores = S.per_index_scores(gt[t_idx:t_idx+1], pred[t_idx:t_idx+1])
            splitpr_scores = S.per_index_scores(gt[t_idx:t_idx+1], splitpr_pred[t_idx:t_idx+1])
            print(f"prqm pr6 mean: {np.mean([prqm_scores[INDEX_COLS[c]] for c in PR]):.5f}", flush=True)
            print(f"splitpr pr6 mean: {np.mean([splitpr_scores[INDEX_COLS[c]] for c in PR]):.5f}", flush=True)
            for c in PR:
                print(f"  {INDEX_COLS[c]}: prqm={prqm_scores[INDEX_COLS[c]]:.5f} splitpr={splitpr_scores[INDEX_COLS[c]]:.5f}", flush=True)
        else:
            print("splitpr not found for comparison", flush=True)

        out = OUT / f"pred_{target}_prqm_k{kpr}_smoke.npy"
        np.save(out, pred[t_idx:t_idx+1])
        print("wrote", out)
        print("SMOKE TEST PASSED", flush=True)

if __name__ == "__main__":
    run_smoke()
