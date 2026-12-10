"""U1 realization-union of T1 (taxis analog K45, 45 realizations) and T2 (fqdm M90 taxis, 90 realizations).

Each saved array is the unweighted mean of its own realizations, so the mean over the union of the 135
realizations is exactly U = (45*T1 + 90*T2)/135 per (year, index, lat, lon); weights fixed by counts.

Usage: python union_t1t2.py eval   # stride-5 holdout read (ssp126, ssp370)
       python union_t1t2.py build  # test array -> derived/union/pred_ssp245_union_t1t2.npy
"""
from __future__ import annotations

import json
import sys

import numpy as np

from analog import load_lib
from common import DERIVED, INDEX_COLS
import scoring as S

K1, K2 = 45, 90
OUT = DERIVED / "union"


def union(t1: np.ndarray, t2: np.ndarray) -> np.ndarray:
    u = (K1 * t1.astype(np.float64) + K2 * t2.astype(np.float64)) / (K1 + K2)
    return u.astype(np.float32)


def evaluate() -> None:
    res = {}
    for h in ("ssp126", "ssp370"):
        years = json.load(open(DERIVED / "fqdm" / f"eval_{h}_m90_s5.json"))["years"]
        lib = load_lib(h)
        yl = [int(y) for y in lib["years"]]
        gt = lib["idx"][[yl.index(y) for y in years]]
        t1 = np.load(DERIVED / "taxis" / f"pred_{h}_taxis_k45.npy")[[y - 2015 for y in years]]
        t2 = np.load(DERIVED / "fqdm" / f"pred_{h}_m90_s5_taxis.npy")
        assert t1.shape == t2.shape == gt.shape, (t1.shape, t2.shape, gt.shape)
        r = {}
        for name, p in (("T1", t1), ("T2", t2), ("U", union(t1, t2))):
            pi = S.per_index_scores(gt, p)
            r[name] = {"per_index": pi, "mean": float(np.mean(list(pi.values())))}
        res[h] = r
        print(h, " ".join(f"{n}={r[n]['mean']:.5f}" for n in r), flush=True)
        print("  " + " ".join(f"{c}:{r['T1']['per_index'][c]:.3f}>{r['U']['per_index'][c]:.3f}" for c in INDEX_COLS))
    two = {n: float(np.mean([res[h][n]["mean"] for h in res])) for n in ("T1", "T2", "U")}
    res["two_holdout_mean"] = two
    res["falsifier_fired"] = bool(two["U"] <= two["T1"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval_union_s5.json").write_text(json.dumps(res, indent=1))
    print("2-HOLDOUT", " ".join(f"{n}={v:.5f}" for n, v in two.items()), "FALSIFIER", res["falsifier_fired"])


def build() -> None:
    t1 = np.load(DERIVED / "taxis" / "pred_ssp245_taxis_k45.npy")
    t2 = np.load(DERIVED / "fqdm" / "pred_test_m90_s1_taxis.npy")
    assert t1.shape == t2.shape == (86, 15, 192, 288)
    u = union(t1, t2)
    assert np.isfinite(u).all()
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "pred_ssp245_union_t1t2.npy", u)
    print("wrote", OUT / "pred_ssp245_union_t1t2.npy")


if __name__ == "__main__":
    {"eval": evaluate, "build": build}[sys.argv[1]]()
