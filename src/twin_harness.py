"""FR24-climx-1 TWIN: does the SSP3-7.0 holdout truncated to 2015-2070/2075 (a forcing regime bracketed by the
pool, as SSP2-4.5 is) rank graded pairs better than the 2-holdout rule (full SSP1-2.6 and SSP3-7.0 folds)?

Calibration pairs are the graded pairs whose holdout arrays exist on disk (index-library truth, 365-day axis).
Stride-5 arrays cover the years 2015, 2020, ..., 2095 and 2100; pairs are compared on their common years.

Usage: python twin_harness.py calib   -> /DATA1/vumna/climx/derived/twin/calib.json
"""
from __future__ import annotations

import json
import sys

import numpy as np

from common import DERIVED, INDEX_COLS, LIB, SCEN_YEARS
from splitpr import PR
import scoring as S

OUT = DERIVED / "twin"
S5 = [i for i, y in enumerate(range(2015, 2101)) if (y - 2015) % 5 == 0 or y == 2100]
WINDOWS = {"twin70": 2070, "twin75": 2075, "full": 2100}


def truth(scen: str) -> np.ndarray:
    """Index-library truth (86, 15, 192, 288) of one SSP."""
    return np.stack([np.load(LIB / scen / f"{y}.npz")["idx"] for y in SCEN_YEARS[scen]])


def mean15(gt: np.ndarray, pr: np.ndarray) -> float:
    pi = S.per_index_scores(gt, pr)
    return float(np.mean([pi[c] for c in INDEX_COLS]))


def arrays(scen: str) -> dict[str, tuple[np.ndarray, list[int]]]:
    """Per graded file: (holdout prediction, row positions in 2015..2100) for one fold."""
    d = DERIVED
    t1 = np.load(d / "taxis" / f"pred_{scen}_taxis_k45.npy")
    r1 = t1.copy()
    r1[:, PR] = np.load(d / "splitpr" / f"pred_{scen}_splitpr_k135.npy")[:, PR]
    t2 = np.load(d / "fqdm" / f"pred_{scen}_m90_s5_taxis.npy")
    wg = r1[S5].copy()
    wg[:, PR] = np.load(d / "wgpr" / f"pr6_{scen}_s5.npy")
    full = list(range(86))
    return {"T1": (t1, full), "R1": (r1, full), "T2": (t2, S5), "wgpr": (wg, S5)}


# (child, parent, live delta of child vs parent). R1 vs T1 isolates the pr change of W1 -> R1 (GSL equal on both
# arrays here); T2 vs T1 same axis; wgpr vs R1.
PAIRS = [("T2", "T1", -0.00011), ("R1", "T1", +0.00281), ("wgpr", "R1", -0.02530)]


def calib() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for scen in ("ssp370", "ssp126"):
        gt, arr = truth(scen), arrays(scen)
        for child, parent, _ in PAIRS:
            (a, ra), (b, rb) = arr[child], arr[parent]
            common = sorted(set(ra) & set(rb))
            for wname, end in WINDOWS.items():
                rows = [r for r in common if 2015 + r <= end]
                ia = [ra.index(r) for r in rows]
                ib = [rb.index(r) for r in rows]
                d = mean15(gt[rows], a[ia]) - mean15(gt[rows], b[ib])
                res[f"{scen}|{child}-{parent}|{wname}"] = d
                print(f"TWIN {scen} {child}-{parent} {wname} n={len(rows)} delta {d:+.5f}", flush=True)
    table, hits = [], {"twin70": 0, "twin75": 0, "holdout2": 0}
    for child, parent, live in PAIRS:
        k = f"{child}-{parent}"
        row = {"pair": k, "live": live, "twin70": res[f"ssp370|{k}|twin70"], "twin75": res[f"ssp370|{k}|twin75"],
               "holdout2": (res[f"ssp370|{k}|full"] + res[f"ssp126|{k}|full"]) / 2}
        for r in hits:
            hits[r] += int(np.sign(row[r]) == np.sign(live))
        table.append(row)
        print(f"CALIB {k}: twin70 {row['twin70']:+.5f} twin75 {row['twin75']:+.5f} holdout2 {row['holdout2']:+.5f} "
              f"live {live:+.5f}", flush=True)
    fired = max(hits["twin70"], hits["twin75"]) < hits["holdout2"]
    print(f"SIGN HITS of {len(PAIRS)}: twin70 {hits['twin70']} twin75 {hits['twin75']} holdout2 {hits['holdout2']} -> "
          f"falsifier {'FIRED (TWIN diagnostic only)' if fired else 'not fired'}", flush=True)
    out = {"raw": res, "table": table, "hits": hits, "fired": fired}
    (OUT / "calib.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if (sys.argv[1] if len(sys.argv) > 1 else "") == "calib":
        calib()
    else:
        raise SystemExit(__doc__)
