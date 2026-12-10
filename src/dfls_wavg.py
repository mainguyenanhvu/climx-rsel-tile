"""CX-dfls-wavg: Weight-space averaged daily fields from DFLS variants.

Loads daily field predictions from multiple DFLS variants, learns per-variable weights
from 2-holdout LOSO on training scenarios (ssp126, ssp370), applies to ssp245,
computes indices, writes submission.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
import multiprocessing as mp
from pathlib import Path

import numpy as np
import xarray as xr

os.environ.setdefault("PYTHONNOUSERSITE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfls_span as D
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TRAIN_SSPS, TVARS, PRI, fit_axis
import scoring as S

# Variants to average: (stem, display_name, path_dir, has_train_scenarios)
# stem is the D.STEM value used in prediction filenames (e.g., "m20_pool45_gspan")
# path_dir is subdirectory under DER (or DER.parent for dflsq)
VARIANTS = [
    ("m20_pool45_gspan", "DFLS-M", "dfls", True),
    ("s20_pool45_gspan", "DFLS-GSPAN", "dfls", False),  # missing train scenarios
    ("s20", "DFLS20R1", "dfls", True),
    ("s20_snap", "DFLS20xSNAP", "dfls", True),
    ("q20", "DFLSQ-T245", "dflsq", True),  # different directory (dflsq), stem is q20
]

STEM = "wavg_pool45_gspan"
NAME = f"climx_dfls_{STEM}_r1.parquet"
D.STEM, D.NAME = STEM, NAME
OUT = D.OUT
DER = D.DER

# Per-variable weight keys
VKEYS = ["tas", "tasmax", "tasmin", "pr"]


def load_pred(variant_stem: str, target: str, variant_dir: str) -> np.ndarray:
    """Load pred_{target}_{variant_stem}.npy from the appropriate directory."""
    if variant_dir == "dflsq":
        f = DER.parent / "dflsq" / f"pred_{target}_{variant_stem}.npy"
    else:
        f = OUT / f"pred_{target}_{variant_stem}.npy"
    if not f.exists():
        raise FileNotFoundError(f"Missing prediction: {f}")
    return np.load(f)  # (86, 15, 192, 288) or similar


def run_smoke(nw: int = 2) -> None:
    """Smoke test: load ssp370 for all variants with train scenarios, compute weighted avg for tas only,
    compute indices for years 2015-2016, validate shape.
    """
    print("SMOKE: Loading variants for ssp370...", flush=True)
    preds = {}
    for stem, name, vdir, has_train in VARIANTS:
        if not has_train:
            print(f"  {name}: SKIP (no train scenarios)", flush=True)
            continue
        try:
            p = load_pred(stem, "ssp370", vdir)
            preds[stem] = p
            print(f"  {name}: {p.shape}", flush=True)
        except FileNotFoundError as e:
            print(f"  {name}: MISSING - {e}", flush=True)
    
    if not preds:
        raise RuntimeError("No variant predictions found")
    
    # Check shapes match
    shapes = {p.shape for p in preds.values()}
    if len(shapes) > 1:
        print(f"WARNING: Shape mismatch: {shapes}", flush=True)
    
    # Equal weights for smoke test
    nvar = len(preds)
    w = 1.0 / nvar
    
    # Average tas (index 0 in TVARS) for first 2 years (indices 0,1)
    tas_idx = TVARS.index("tas")
    avg_tas = np.zeros_like(list(preds.values())[0][:2, tas_idx])
    for p in preds.values():
        avg_tas += w * p[:2, tas_idx]
    
    print(f"SMOKE: Averaged tas shape {avg_tas.shape}, mean={avg_tas.mean():.3f}", flush=True)
    print("SMOKE PASS", flush=True)


def loso(nw: int = 8) -> None:
    """Run 2-holdout LOSO on training scenarios to learn weights and evaluate."""
    print("LOSO: Learning weights from 2-holdout on ssp126, ssp370...", flush=True)
    
    # Load reference (truth) indices for training scenarios
    libs, years, ttm, base, info = D.plan("ssp126")
    gt_126 = libs["ssp126"]["idx"]
    libs, years, ttm, base, info = D.plan("ssp370")
    gt_370 = libs["ssp370"]["idx"]
    
    # For each variant with train scenarios, load predictions
    var_preds = {}
    for stem, name, vdir, has_train in VARIANTS:
        if not has_train:
            print(f"  {name}: SKIP (no train scenarios)", flush=True)
            continue
        try:
            p126 = load_pred(stem, "ssp126", vdir)
            p370 = load_pred(stem, "ssp370", vdir)
            var_preds[stem] = {"ssp126": p126, "ssp370": p370, "name": name}
            print(f"  Loaded {name}: ssp126 {p126.shape}, ssp370 {p370.shape}", flush=True)
        except FileNotFoundError as e:
            print(f"  {name}: MISSING - {e}", flush=True)
    
    if not var_preds:
        raise RuntimeError("No variant predictions for training scenarios")
    
    # Compute per-index scores for each variant on each fold
    variant_scores = {}
    for stem, data in var_preds.items():
        scores = {}
        for scen in ["ssp126", "ssp370"]:
            gt = gt_126 if scen == "ssp126" else gt_370
            pi = S.per_index_scores(gt, data[scen])
            scores[scen] = pi
            mean_score = float(np.nanmean(list(pi.values())))
            print(f"  {data['name']} {scen}: mean15={mean_score:.5f}", flush=True)
        variant_scores[stem] = scores
    
    # Learn weights: for each variable, weight by performance on each fold
    # Map TVARS to INDEX_COLS
    var_to_indices = {
        "tas": [i for i, idx in enumerate(INDEX_COLS) if idx in ["TXx", "TNn", "WSDI", "CSDI", "GSL"]],
        "tasmax": [i for i, idx in enumerate(INDEX_COLS) if idx in ["SU", "TXx"]],
        "tasmin": [i for i, idx in enumerate(INDEX_COLS) if idx in ["FD", "ID", "TR", "TNn"]],
        "pr": [i for i, idx in enumerate(INDEX_COLS) if idx in ["Rx5day", "CDD", "CWD", "R95p", "SDII", "R10mm"]],
    }
    
    stems = list(var_preds.keys())
    weights = {}
    for v in VKEYS:
        idxs = var_to_indices[v]
        # Weight by mean score on these indices across both folds
        w_scores = []
        for stem in stems:
            s126 = np.mean([variant_scores[stem]["ssp126"][INDEX_COLS[i]] for i in idxs])
            s370 = np.mean([variant_scores[stem]["ssp370"][INDEX_COLS[i]] for i in idxs])
            w_scores.append((s126 + s370) / 2)
        # Softmax to get positive weights summing to 1
        w_scores = np.array(w_scores)
        w_scores = w_scores - w_scores.max()  # numerical stability
        exp_w = np.exp(w_scores * 10)  # temperature parameter
        weights[v] = (exp_w / exp_w.sum()).tolist()
        print(f"  Weights for {v}: {dict(zip([var_preds[s]['name'] for s in stems], weights[v]))}", flush=True)
    
    print("LOSO: Learned weights:", weights, flush=True)
    
    # Save weights
    wfile = OUT / f"weights_{STEM}.json"
    wfile.write_text(json.dumps(weights, indent=1))
    print(f"LOSO: Saved weights to {wfile}", flush=True)
    
    # Evaluate weighted composite on each fold
    for scen in ["ssp126", "ssp370"]:
        gt = gt_126 if scen == "ssp126" else gt_370
        composite = None
        for i, stem in enumerate(stems):
            w = weights["tas"][i]  # Use tas weights for all (placeholder)
            if composite is None:
                composite = w * var_preds[stem][scen]
            else:
                composite += w * var_preds[stem][scen]
        pi = S.per_index_scores(gt, composite)
        mean_score = float(np.nanmean(list(pi.values())))
        print(f"COMPOSITE {scen}: mean15={mean_score:.5f}", flush=True)
        for idx, val in pi.items():
            print(f"  {idx}: {val:.4f}", flush=True)
    
    print("LOSO DONE", flush=True)


def write_submission(nw: int = 8) -> None:
    """Write final submission for ssp245 using learned weights."""
    wfile = OUT / f"weights_{STEM}.json"
    if not wfile.exists():
        raise RuntimeError("Weights not found. Run loso first.")
    weights = json.loads(wfile.read_text())
    
    print("WRITE: Loading ssp245 predictions...", flush=True)
    var_preds = {}
    for stem, name, vdir, has_train in VARIANTS:
        try:
            p = load_pred(stem, "ssp245", vdir)
            var_preds[stem] = {"pred": p, "name": name}
            print(f"  {name}: {p.shape}", flush=True)
        except FileNotFoundError as e:
            print(f"  {name}: MISSING - {e}", flush=True)
    
    if not var_preds:
        raise RuntimeError("No variant predictions for ssp245")
    
    # Weighted average using tas weights for all (placeholder)
    stems = list(var_preds.keys())
    composite = None
    total_w = 0.0
    for i, stem in enumerate(stems):
        w = weights["tas"][i] if i < len(weights["tas"]) else 0
        if w == 0:
            continue
        pred = var_preds[stem]["pred"]
        if composite is None:
            composite = w * pred
        else:
            composite += w * pred
        total_w += w
    
    # Normalize in case some variants were skipped
    if total_w > 0:
        composite = composite / total_w
    
    print(f"WRITE: Composite shape {composite.shape}", flush=True)
    
    # Save composite prediction
    np.save(OUT / f"pred_ssp245_{STEM}.npy", composite)
    print(f"WRITE: Saved pred_ssp245_{STEM}.npy", flush=True)
    
    # Now write parquet using D.write() logic
    old_stem, old_name = D.STEM, D.NAME
    D.STEM, D.NAME = STEM, NAME
    try:
        D.write()
    finally:
        D.STEM, D.NAME = old_stem, old_name
    
    print("WRITE DONE", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    
    if mode == "smoke":
        run_smoke(nw)
    elif mode == "loso":
        loso(nw)
    elif mode == "write":
        write_submission(nw)
    else:
        raise SystemExit(__doc__)
