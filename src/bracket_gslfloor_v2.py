"""CX-bracket-gslfloor-v2: bracket-taxis with GM1's forced GSL for year 2100.

Replaces the W1 historical-climatology GSL floor for year 2100 with GM1's
gmt-residual-transfer GSL index (which has a better forced response).
All other years and all other indices unchanged from bracket_taxis.py.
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

OUT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out/bracket_gslfloor_v2")
H = 20
Q = 0.05  # W1 floor, plan:259/276
W1 = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/gslfloor/pred_ssp245_gslfloor_k45.npy")
R1 = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/submissions/climx_gslfloor_splitpr_k135.parquet")
PR = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
G = INDEX_COLS.index("GSL")
LAST_HIST = 2014
T0 = time.time()

# GM1 GSL for year 2100 (index 85 in 2015-2100, index 8 in INDEX_COLS)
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
    """np.quantile(np.repeat(vals, w, axis=0), q, axis=0) (linear) without expanding. vals (n, ...), w (n,) int."""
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
    ty, nd, mem_spec = task
    try:
        t0 = time.time()
        mem = []
        for src, y, c in mem_spec:
            ds = TX.fit_axis(GF._src(src).year(y, PREPEND_DAYS), y, nd)
            da = ds["tas"]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]
            assert len(ys) == nd, (src, y, len(ys), nd)
            mem.append((da, ys, da["time"].dt.month.values[ys], c, y))
        mon0 = mem[0][2]
        assert all(np.array_equal(m[2], mon0) for m in mem), "month layout differs across members"
        w = np.array([m[3] for m in mem], dtype=np.int64)
        nlat, nlon = mem[0][0].shape[1:]
        floor = np.empty((12, nlat, nlon), dtype=np.float32)
        for m in range(1, 13):
            dm = np.nonzero(mon0 == m)[0]
            pool = np.concatenate([da.values[ys[dm]] for da, ys, *_ in mem], axis=0)
            floor[m - 1] = wquantile(pool, np.repeat(w, len(dm)), Q).astype(np.float32)
            del pool
        acc = np.zeros((nlat, nlon), dtype=np.float64)
        for da, ys, mon, c, y in mem:
            v = da.values.copy()
            v[ys] = np.maximum(v[ys], floor[mon - 1])
            acc += c * GF._gsl_year(da.copy(data=v), y).astype(np.float64)
        out = (acc / w.sum()).astype(np.float32)
        print(f"ok gsl {ty} nd={nd} members={len(mem)} M={int(w.sum())} {time.time() - t0:.0f}s "
              f"nonfinite={int((~np.isfinite(out)).sum())} max={float(np.nanmax(out))}", flush=True)
        return ty, out
    except Exception:
        return ty, traceback.format_exc()


def _init():
    TX._init()
    GF._init()


def run(years_sel, nw, max_members=None):
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: B.load(s) for s in ["historical"] + A.TRAIN_SSPS}
    print("loaded", round(time.time() - T0), "s", flush=True)
    tg, _ = A.target_gmt(libs, "ssp245", A.TRAIN_SSPS)
    years = tg.index.to_numpy()
    pred_lib, info, ms = multisets(libs, A.TRAIN_SSPS, tg)
    sel = [t for t in range(len(years)) if years_sel is None or int(years[t]) in years_sel]
    if max_members:  # smoke subset: keep a few members, always one needing regeneration when there is one
        for t in sel:
            mode, cnt = ms[t]
            if cnt is None:
                continue
            nd = nd_of(int(years[t]))
            keys = sorted(cnt)
            need = [k for k in keys if native(*k) != nd]
            keep = (need[:1] + [k for k in keys if k not in need[:1]])[:max_members]
            ms[t] = (mode, Counter({k: cnt[k] for k in keep}))
    pos = {s: {int(y): i for i, y in enumerate(libs[s]["years"])} for s in libs}
    regen = set()
    for t in sel:
        mode, cnt = ms[t]
        if cnt is None:
            continue
        nd = nd_of(int(years[t]))
        regen.update({(src, y, nd) for (src, y) in cnt if native(src, y) != nd})
    print(f"{len(sel)} target years, {len(regen)} member-years to regenerate on the test axis", flush=True)
    rg = {}
    gsl = {}
    with Pool(nw, initializer=_init) as p:
        for task, r in p.imap_unordered(TX.run_task, regen):
            if isinstance(r, str):
                raise RuntimeError(f"regen {task} failed:\n{r}")
            rg[task] = r
        tasks = [(int(years[t]), nd_of(int(years[t])), [(s, y, c) for (s, y), c in sorted(ms[t][1].items())])
                 for t in sel if ms[t][1] is not None]
        for ty, r in p.imap_unordered(gsl_task, tasks):
            if isinstance(r, str):
                raise RuntimeError(f"gsl {ty} failed:\n{r}")
            gsl[ty] = r
    w1 = np.load(W1, mmap_mode="r")
    pred = np.empty((len(sel), 15, 192, 288), dtype=np.float32)
    rep = []
    # Load GM1 GSL for year 2100
    gmix = np.load(GMIX_GSL, mmap_mode="r")
    gmix_gsl_2100 = gmix[85, G].astype(np.float32)  # year 2100 is index 85 (2015-2100)
    print(f"Loaded GM1 GSL for 2100: shape={gmix_gsl_2100.shape}, mean={gmix_gsl_2100.mean():.2f}", flush=True)
    for i, t in enumerate(sel):
        ty = int(years[t])
        nd = nd_of(ty)
        mode, cnt = ms[t]
        if cnt is None:
            pred[i] = w1[t]
            rep.append({"year": ty, "mode": mode})
            continue
        acc = np.zeros((15, 192, 288), dtype=np.float64)
        nre = 0
        for (src, y), c in cnt.items():
            if native(src, y) == nd:
                acc += c * libs[src]["idx"][pos[src][y]]
            else:
                acc += c * rg[(src, y, nd)]
                nre += 1
        M = sum(cnt.values())
        pred[i] = (acc / M).astype(np.float32)
        if nre == 0 and not max_members:
            d = float(np.abs(pred[i].astype(np.float64) - pred_lib[t]).max())
            assert d < 1e-3, f"{ty}: library mixture differs from bracket.py by {d}"
        # Replace GSL for year 2100 with GM1's GSL
        if ty == 2100:
            pred[i, G] = gmix_gsl_2100
            print(f"Replaced GSL for 2100 with GM1 GSL", flush=True)
        else:
            pred[i, G] = gsl[ty]
        rep.append({"year": ty, "mode": mode, "unique": len(cnt), "M": int(M), "regenerated": nre, "nd": nd,
                    "max_count_idx": float(pred[i, [INDEX_COLS.index(k) for k in ("SU", "TR", "FD", "ID", "GSL")]].max())})
    return years, sel, pred, rep


def selftest_quantile():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(37, 5, 7)).astype(np.float32)
    w = rng.integers(1, 9, size=37)
    for q in (0.0, 0.05, 0.37, 1.0):
        a = wquantile(v, w, q)
        b = np.quantile(np.repeat(v, w, axis=0), q, axis=0)
        assert np.abs(a - b).max() < 1e-5, (q, np.abs(a - b).max())
    print("SELFTEST wquantile == np.quantile(expanded) OK", flush=True)


def smoke(mm):
    selftest_quantile()
    years, sel, pred, rep = run({2050, 2100}, 4, max_members=mm)
    for r, p in zip(rep, pred):
        print("SMOKE", json.dumps(r), "nonfinite", int((~np.isfinite(p)).sum()), flush=True)
    r2100 = [r for r in rep if r["year"] == 2100][0]
    ok = bool(np.isfinite(pred).all()) and r2100.get("nd") == 364 and r2100.get("regenerated", 0) >= 1 \
        and r2100["max_count_idx"] <= 364.0
    # Additional check: GSL for 2100 should come from GM1, not gslfloor
    gmix = np.load(GMIX_GSL, mmap_mode="r")
    idx_2100 = next(i for i, r in enumerate(rep) if r["year"] == 2100); gsl_match = np.allclose(pred[idx_2100, G], gmix[85, G])
    print(f"SMOKE 2100 GSL matches GM1: {gsl_match}", flush=True)
    print("SMOKE", "PASS" if ok else "FAIL", f"nonfinite={int((~np.isfinite(pred)).sum())}", f"2100 nd={r2100.get('nd')}",
          f"regenerated={r2100.get('regenerated')} max_count_idx_2100={r2100.get('max_count_idx')}", flush=True)
    sys.exit(0 if ok else 2)


def build(nw):
    selftest_quantile()
    years, sel, pred, rep = run(None, nw)
    assert pred.shape == (86, 15, 192, 288) and np.isfinite(pred).all()
    r2100 = rep[-1]
    assert r2100["year"] == 2100 and r2100.get("nd", 364) == 364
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
    f = OUT / "climx_bracket_gslfloor_v2.parquet"
    df.to_parquet(f, index=False)
    modes = pd.Series([r["mode"] for r in rep]).value_counts().to_dict()
    w1 = np.load(W1, mmap_mode="r")
    temp = [k for k in range(15) if INDEX_COLS[k] not in PR]
    diff = {INDEX_COLS[k]: int((pred[:, k] != w1[:, k]).sum()) for k in temp}
    summ = {"modes": modes, "temp_cells_changed_vs_W1": diff, "n_regenerated_years": sum(r.get("regenerated", 0) for r in rep),
            "max_count_idx_2100": r2100.get("max_count_idx"), "file": str(f), "years": rep}
    (OUT / "info.json").write_text(json.dumps(summ, indent=1))
    print("BUILD wrote", f, "modes", modes, "changed vs W1", diff, "max_count_idx_2100", r2100.get("max_count_idx"), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif mode == "build":
        build(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
