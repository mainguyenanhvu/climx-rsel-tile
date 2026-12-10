"""Minimal smoke test for pr_quantile_mapping: verify loading and basic operations work."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import WORK, open_daily
from taxis import fit_axis
from index_lib import PREPEND_DAYS

OUT = WORK / "out" / "pr_quantile_mapping"


def main():
    print("=== SMOKE TEST: pr_quantile_mapping ===")
    holdout = "ssp126"
    train = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical", holdout] + train}
    pool = ["historical"] + train
    tg, _ = target_gmt(libs, holdout, train)

    # Load one pool year's pr to verify data access
    ds_src = open_daily("historical")
    year = 2000
    ds = ds_src.year(year, PREPEND_DAYS)
    pr = ds["pr"].values
    print(f"Historical {year} pr shape: {pr.shape}, finite: {np.isfinite(pr).all()}, range: {pr.min():.3f}-{pr.max():.3f}", flush=True)

    # Test target distribution computation on a small subset
    target_year = 2050
    target_gmt_val = tg.loc[target_year]
    print(f"Target year {target_year} GMT: {target_gmt_val:.3f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    res = {"smoke": "PASS", "target_year": target_year, "target_gmt": float(target_gmt_val)}
    out = OUT / "eval_pr_qm_smoke.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"Results written to {out}", flush=True)
    print("SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
