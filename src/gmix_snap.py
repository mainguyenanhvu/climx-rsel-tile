"""CX-gmix-snap-composite: GMT mixture trajectory matching (gmix) + count-tail threshold snapping (snap).

Combines:
- gmix calendar-synchronous GMT trajectory mixture for target scenarios
- snap threshold snapping (q=0.05, delta=0.5 K) on tasmax & tasmin for SU, TR, FD, ID, TXx, TNn, WSDI, CSDI
- GSL floor (gslfloor) on growing season length
- K135 splitpr for the 6 precipitation indices (Rx5day, CDD, CWD, R95p, SDII, R10mm)

Usage:
  python gmix_snap.py smoke <nw>     smoke test on 2015, 2060, 2100 (3 years)
  python gmix_snap.py test <nw>      full ssp245 build -> out/gmix_snap/pred_ssp245_gmix_snap.npy and parquet
  python gmix_snap.py eval <nw>      2-holdout evaluation read on ssp126 and ssp370
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd

import gmix
from analog import TRAIN_SSPS, load_lib
from common import INDEX_COLS, SCEN_YEARS, OfficialIndexer, DERIVED as COMMON_DERIVED
from gslfloor import _run as gsl_run
import snap
from snap import _indices, _init, _snap, _src, VARS
from splitpr import PR
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "out" / "gmix_snap"
K45, KPR = 45, 135
SNAP_SETTING = (0.05, 0.5)

TCOLS = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI"]
TIDX = [INDEX_COLS.index(c) for c in TCOLS]


def _full_libs() -> dict:
    return {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}


def _q() -> float:
    # Try reading from common derived or fallback local
    pick_file = COMMON_DERIVED / "gslfloor" / "pick.json"
    if pick_file.exists():
        return float(json.loads(pick_file.read_text())["q_build"])
    return 0.10


def build_gmix_snap(scen: str, nw: int, sel_years: list[int] | None = None) -> tuple[np.ndarray, dict]:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    libs = _full_libs()
    pool = [s for s in TRAIN_SSPS if s != scen]
    prpool = ["historical"] + pool
    
    emu, tg_mix, _, info = gmix.mix_target(libs, scen, pool)
    all_years = tg_mix.index.to_numpy()
    
    if sel_years is not None:
        sel_idx = [int(np.nonzero(all_years == y)[0][0]) for y in sel_years]
    else:
        sel_idx = list(range(len(all_years)))
    
    t45 = analog_table(libs, pool, tg_mix, K45)
    t135 = analog_table(libs, prpool, tg_mix, KPR)
    
    idx135 = np.concatenate([libs[s]["idx"] for s in prpool])
    
    n_sel = len(sel_idx)
    pred = np.empty((n_sel, 15, 192, 288), dtype=np.float32)
    
    # 1. Temperature snapped indices via Pool
    tasks = []
    for idx_i, t in enumerate(sel_idx):
        y = int(all_years[t])
        nd = FULL_DAYS - 1 if y == LAST_YEAR else FULL_DAYS
        rows = t45[t]
        for var in ("tasmax", "tasmin"):
            tasks.append((scen, y, nd, rows, var, [SNAP_SETTING]))
            
    print(f"Submitting {len(tasks)} snap tasks to {nw} workers...", flush=True)
    snap_res, _ = snap._run(tasks, nw)
    
    # 2. GSL floor
    q = _q()
    gsl_tasks = [("gmix_snap", int(all_years[t]), FULL_DAYS - 1 if all_years[t] == LAST_YEAR else FULL_DAYS, t45[t], [q]) for t in sel_idx]
    gsl_res = gsl_run(gsl_tasks, nw)
    
    # 3. Assemble all 15 columns
    for idx_i, t in enumerate(sel_idx):
        y = int(all_years[t])
        
        # 8 Temperature columns from snap_res
        for var in ("tasmax", "tasmin"):
            res_dict = snap_res[(scen, y, var)][SNAP_SETTING]
            for col_name, arr in res_dict.items():
                c_idx = INDEX_COLS.index(col_name)
                pred[idx_i, c_idx] = arr
                
        # 6 Precipitation columns from K135 splitpr
        mem_pr = [idx135[j] for _, _, j in t135[t]]
        pred[idx_i, PR] = np.mean([m[PR] for m in mem_pr], axis=0, dtype=np.float32)
        
        # 1 GSL column from gslfloor
        pred[idx_i, INDEX_COLS.index("GSL")] = gsl_res[("gmix_snap", y)][q]
        
    assert np.isfinite(pred).all(), "NaN or Inf in prediction"
    dt = time.time() - t0
    meta = {"scen": scen, "n_years": n_sel, "elapsed_s": round(dt, 2), "gmix_info": info}
    return pred, meta


def smoke(nw: int) -> None:
    print(f"SMOKE test gmix_snap on ssp245 year 2050 (nw={nw})...", flush=True)
    pred, meta = build_gmix_snap("ssp245", nw, sel_years=[2050])
    assert pred.shape == (1, 15, 192, 288), f"Unexpected shape {pred.shape}"
    assert np.isfinite(pred).all(), "Non-finite values found"
    
    OUT.mkdir(parents=True, exist_ok=True)
    msg = f"SMOKE PASS: shape={pred.shape}, finite=True, elapsed={meta['elapsed_s']}s"
    print(msg, flush=True)
    (OUT / "smoke.txt").write_text(msg + "\n")


def test(nw: int) -> None:
    print(f"TEST full ssp245 build gmix_snap (nw={nw})...", flush=True)
    pred, meta = build_gmix_snap("ssp245", nw)
    assert pred.shape == (86, 15, 192, 288), f"Unexpected shape {pred.shape}"
    assert np.isfinite(pred).all(), "Non-finite values found"
    
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "pred_ssp245_gmix_snap.npy", pred)
    
    # Save parquet candidate
    df = S.to_frame(pred)
    parquet_path = OUT / "climx_gmix_snap.parquet"
    df.to_parquet(parquet_path, index=False)
    md5 = hashlib.md5(parquet_path.read_bytes()).hexdigest()
    
    info_file = OUT / "info_ssp245_gmix_snap.json"
    info_file.write_text(json.dumps({"meta": meta, "md5": md5}, indent=2, default=float))
    print(f"TEST COMPLETE: saved {parquet_path} (md5={md5}, {len(df)} rows)", flush=True)


def evaluate(nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = _full_libs()
    res, lines = {}, []
    for fold in ("ssp126", "ssp370"):
        gt = libs[fold]["idx"]
        pred, _ = build_gmix_snap(fold, nw)
        pi = S.per_index_scores(gt, pred)
        m = float(np.mean([pi[c] for c in INDEX_COLS]))
        res[fold] = m
        lines.append(f"EVAL gmix_snap {fold} mean {m:.5f} " + " ".join(f"{c}:{pi[c]:.4f}" for c in INDEX_COLS))
        print(lines[-1], flush=True)
    two_holdout = (res["ssp126"] + res["ssp370"]) / 2.0
    lines.append(f"EVAL gmix_snap 2-holdout mean {two_holdout:.5f}")
    print(lines[-1], flush=True)
    (OUT / "eval.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if mode == "smoke":
        smoke(nw)
    elif mode == "test":
        test(nw)
    elif mode == "eval":
        evaluate(nw)
    else:
        raise SystemExit(f"Unknown mode {mode}")
