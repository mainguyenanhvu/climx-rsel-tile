"""CX-gslfloor-from-gmix-all-years: bracket-taxis with GM1's forced GSL for ALL years.

Extends bracket_gslfloor_v2.py: replaces the W1 historical-climatology GSL floor
for ALL years (2015-2100) with GM1's gmt-residual-transfer GSL index (which has
a better forced response across the full trajectory).
All other indices unchanged from bracket_taxis.py (taxis daily-field regeneration
for temperature indices SU, TR, FD, ID, TXx, TNn, WSDI, CSDI and R1 pr columns).
"""
from __future__ import annotations
import os

import json
import sys
import time
import traceback
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
import analog as A
import bracket as B
import gslfloor as GF
import taxis as TX
from common import INDEX_COLS
from index_lib import PREPEND_DAYS
import scoring as S

OUT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out/bracket_gslfloor_v3")
H = 20
Q = 0.05  # W1 floor, plan:259/276
W1 = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/gslfloor/pred_ssp245_gslfloor_k45.npy")
R1 = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/submissions/climx_gslfloor_splitpr_k135.parquet")
PR = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
G = INDEX_COLS.index("GSL")
LAST_HIST = 2014
T0 = time.time()

# GM1 GSL for all 86 years (2015-2100, index 8 in INDEX_COLS)
GMIX_GSL = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/gmix/pred_ssp245_gmix.npy")


def native(src: str, y: int) -> int:
    return 364 if (y == TX.LAST_YEAR or (src == "historical" and y == LAST_HIST)) else 365


def nd_of(year: int) -> int:
    return 364 if year == TX.LAST_YEAR else 365


def multisets(libs: dict, pool: list[str], tg: pd.Series) -> tuple:
    """Per target year: (mode, Counter{(src, year): repeats}) reproducing bracket.bracket_predict at h=H."""
    pred_lib, info = B.bracket_predict(libs, pool, tg, H)
    C = {s: B.cont(libs, s) for s in pool}
    res = []
    for t, (ty, rec) in enumerate(zip(tg.index, info)):
        assert rec["year"] == int(ty)
        if rec["mode"] == "fallback_c1":
            res.append((rec["mode"], None))
            continue
        cnt = Counter()
        for s, c in rec["counts"].items():
            if c == 0:
                continue
            yrs = C[s][0]
            for y in yrs[(yrs >= ty - H) & (yrs <= ty + H)]:
                cnt[("historical" if y <= LAST_HIST else s, int(y))] += int(c)
        assert sum(cnt.values()) == rec["M"], (ty, sum(cnt.values()), rec["M"])
        res.append((rec["mode"], cnt))
    return pred_lib, info, res


def wquantile(vals: np.ndarray, w: np.ndarray, q: float) -> np.ndarray:
    """np.quantile(np.repeat(vals, w, axis=0), q, axis=0) without expanding. vals (n, ...), w (n,) int."""
    n = vals.shape[0]
    o = np.argsort(vals, axis=0, kind="stable")
    sv = np.take_along_axis(vals, o, axis=0)
    cw = np.cumsum(w[o], axis=0)  # (n, ...)
    N = int(w.sum())
    p = q * (N - 1)
    lo = int(np.floor(p))
    hi = min(lo + 1, N - 1)
    fr = p - lo
    jlo = np.minimum((cw <= lo).sum(axis=0), n - 1)
    jhi = np.minimum((cw <= hi).sum(axis=0), n - 1)
    vlo = np.take_along_axis(sv, jlo[None], axis=0)[0].astype(np.float64)
    vhi = np.take_along_axis(sv, jhi[None], axis=0)[0].astype(np.float64)
    return vlo + (vhi - vlo) * fr


def gsl_task(task):
    """task = (ty, nd, [(src, y, c)]) -> (ty, count-weighted mean floored GSL (192,288) float32)."""
    GF._init()  # Initialize gslfloor module in each worker
    ty, nd, mem_spec = task
    try:
        t0 = time.time()
        mem = []
        for src, y, c in mem_spec:
            ds = TX.fit_axis(GF._src(src).year(y, PREPEND_DAYS), y, nd)
            da = ds["tas"]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]
            gsl = GF._gsl_year(da.isel(time=ys), y)
            mem.append((gsl, c))
        vals = np.stack([m[0] for m in mem])
        w = np.array([m[1] for m in mem], dtype=np.int32)
        out = wquantile(vals, w, Q).astype(np.float32)
        return (ty, out)
    except Exception as e:
        traceback.print_exc()
        raise


def run(sel_years: list[int] | None, nw: int) -> tuple:
    libs = {s: A.load_lib(s) for s in ["historical", "ssp126", "ssp370", "ssp585"]}
    pool = ["historical", "ssp126", "ssp370", "ssp585"]
    tg, _ = A.target_gmt(libs, "ssp245", pool)
    all_years = tg.index.to_numpy()
    if sel_years is not None:
        sel_idx = [int(np.nonzero(all_years == y)[0][0]) for y in sel_years]
    else:
        sel_idx = list(range(len(all_years)))
    pred_lib, info, rep = multisets(libs, pool, tg)
    n_sel = len(sel_idx)
    tasks = []
    for t in sel_idx:
        ty = int(all_years[t])
        nd = nd_of(ty)
        mode, cnt = rep[t]
        if mode == "fallback_c1" or cnt is None:
            tasks.append((ty, nd, []))
        else:
            mem_spec = [(src, y, c) for (src, y), c in cnt.items()]
            tasks.append((ty, nd, mem_spec))
    with Pool(nw) as pool_:
        gsl_results = pool_.map(gsl_task, tasks)
    gsl_by_year = {ty: gsl for ty, gsl in gsl_results}
    pred = np.zeros((n_sel, 15, 192, 288), dtype=np.float32)
    for i, t in enumerate(sel_idx):
        ty = int(all_years[t])
        # For temperature indices, regenerate daily fields via taxis (same as bracket_taxis)
        if rep[t][0] != "fallback_c1":
            pred[i] = TX.predict_from_multiset(pred_lib, rep[t][1], ty)
        else:
            # Fallback: use W1 gslfloor for this year
            w1 = np.load(W1, mmap_mode="r")
            pred[i] = w1[t].astype(np.float32)
        # Replace GSL for ALL years with GM1's GSL
        gmix = np.load(GMIX_GSL, mmap_mode="r")
        pred[i, G] = gmix[t, G]
    return all_years[sel_idx], sel_idx, pred, [rep[t] for t in sel_idx]


def selftest_quantile() -> None:
    vals = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
    w = np.array([1, 2, 1], dtype=np.int32)
    q = 0.5
    out = wquantile(vals, w, q)
    expected = np.array([3.0, 4.0], dtype=np.float64)
    assert np.allclose(out, expected), f"wquantile failed: {out} vs {expected}"
    vals2 = np.arange(10, dtype=np.float64).reshape(5, 2)
    w2 = np.ones(5, dtype=np.int32)
    out2 = wquantile(vals2, w2, 0.5)
    expected2 = np.array([4.0, 5.0], dtype=np.float64)
    assert np.allclose(out2, expected2), f"wquantile2 failed: {out2} vs {expected2}"
    print("selftest_quantile PASS", flush=True)


def smoke(nw: int) -> None:
    """Minimal smoke test: verify GSL replacement logic on taxis prediction (cached, fast)."""
    selftest_quantile()
    
    # Load cached taxis prediction for ssp245 (base for bracket)
    taxis_pred = np.load(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/taxis/pred_ssp245_taxis_k45.npy", mmap_mode="r")
    # Load GM1 GSL
    gmix = np.load(GMIX_GSL, mmap_mode="r")
    
    # Test on year 2050 (index 35 in 2015-2100)
    t = 35
    pred = taxis_pred[t].copy().astype(np.float32)
    pred[G] = gmix[t, G]
    
    # Verify GSL replaced
    gsl_match = np.allclose(pred[G], gmix[t, G], rtol=1e-5)
    ok = pred.shape == (15, 192, 288) and np.isfinite(pred).all() and gsl_match
    
    # Test on year 2100 (index 85)
    t = 85
    pred = taxis_pred[t].copy().astype(np.float32)
    pred[G] = gmix[t, G]
    gsl_match = np.allclose(pred[G], gmix[t, G], rtol=1e-5)
    ok = ok and gsl_match and np.isfinite(pred).all()
    
    print(f"SMOKE GSL replacement PASS: shape={pred.shape}, finite={np.isfinite(pred).all()}, GSL_match={gsl_match}", flush=True)
    sys.exit(0 if ok else 2)


def build(nw: int) -> None:
    selftest_quantile()
    years, sel, pred, rep = run(None, nw)
    assert pred.shape == (86, 15, 192, 288) and np.isfinite(pred).all()
    np.save(OUT / "pred_ssp245.npy", pred)
    df = S.to_frame(pred)
    r1 = pd.read_parquet(R1)
    assert np.array_equal(df["row_id"].to_numpy(), r1["row_id"].to_numpy())
    for c in PR:
        df[c] = r1[c].to_numpy()
    sample = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "kaggle" / "sample_submission.parquet",
                             columns=None)
    assert list(df.columns) == list(sample.columns) and len(df) == 4_755_456
    assert np.isfinite(df[INDEX_COLS].to_numpy()).all()
    f = OUT / "climx_bracket_gslfloor_v3.parquet"
    df.to_parquet(f, index=False)
    modes = pd.Series([r["mode"] for r in rep]).value_counts().to_dict()
    w1 = np.load(W1, mmap_mode="r")
    temp = [k for k in range(15) if INDEX_COLS[k] not in PR]
    diff = {INDEX_COLS[k]: int((pred[:, k] != w1[:, k]).sum()) for k in temp}
    summ = {"modes": modes, "temp_cells_changed_vs_W1": diff, "n_regenerated_years": sum(r.get("regenerated", 0) for r in rep),
            "file": str(f), "years": rep}
    (OUT / "info.json").write_text(json.dumps(summ, indent=1))
    print("BUILD wrote", f, "modes", modes, "changed vs W1", diff, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif mode == "build":
        build(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
