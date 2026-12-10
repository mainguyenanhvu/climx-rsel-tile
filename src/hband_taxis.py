"""I7 hband-taxis (deep round 20261120, direction gmt-bandwidth): every pool year inside the LOSO-validated
GMT bandwidth h*, mirrored around the target (m below + m above, K_t = 2m <= 136), on the W1 lineage.

h* = median over the 2 LOSO holdouts (ssp126, ssp370; pool = the other 2 training SSPs) x 86 target years of
the K45 half-width sorted(|lvl - g|)[44]; training scenarios only. Test pool = TRAIN_SSPS, tg as T1.
2m < 46 -> fallback_w1 (W1 row). Members once each; 365-day members from the index library, others
regenerated with taxis.run_task; GSL = W1 floor q=0.05 on the members; unweighted mean.
pr columns from PRSRC_FILE (R1 or W1 parquet, chosen by the job from the R1 READBACK).

  python hband_taxis.py premise                zero-slot premise A/B/C (index library, 2015-2099)
  python hband_taxis.py smoke [max_members]    2050 + 2100 on a member subset
  python hband_taxis.py build <nw>             full SSP2-4.5 -> OUT/pred_ssp245.npy, info.json, parquet
"""
from __future__ import annotations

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

OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/hband_taxis")
HOLDOUTS = ["ssp126", "ssp370"]
K0 = 45  # LOSO-validated K (plan; graded K30->K45)
KB = 22
KMIN = 46
MCAP = 68  # K_t <= 136
Q = 0.05  # W1 floor, plan:259/276
W1 = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/gslfloor/pred_ssp245_gslfloor_k45.npy")
import os
R1 = Path(os.environ.get("PRSRC_FILE", os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/submissions/climx_taxis_gslfloor_k45.parquet"))
PR = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
G = INDEX_COLS.index("GSL")
LAST_HIST = 2014
T0 = time.time()


def native(src: str, y: int) -> int:
    return 364 if (y == TX.LAST_YEAR or (src == "historical" and y == LAST_HIST)) else 365


def nd_of(t: int) -> int:
    return 364 if t == TX.LAST_YEAR else 365


def hstar(libs):
    """K45 half-width of the LOSO pools (training scenarios only): median over 2 holdouts x 86 years."""
    hws = []
    for s in HOLDOUTS:
        pool_s = [p for p in A.TRAIN_SSPS if p != s]
        tg_s = A.target_gmt(libs, s, pool_s)[0]
        lvl_s = np.concatenate([A.smoothed_gmt(libs, p) for p in pool_s])
        for g in tg_s.to_numpy():
            hws.append(float(np.sort(np.abs(lvl_s - g))[K0 - 1]))
    h = float(np.median(hws))
    print(f"HSTAR {h:.6f} n={len(hws)} min={min(hws):.4f} max={max(hws):.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hstar.json").write_text(json.dumps({"hstar": h, "n": len(hws), "k0": K0, "holdouts": HOLDOUTS,
                                                "hw": hws}, indent=1))
    return h


def mirrored(lvl, g, h, cap=MCAP):
    """Indices of the mirrored window: m nearest below (-h <= d < 0) + m nearest above (0 <= d <= h)."""
    d = lvl - g
    lo = np.nonzero((d >= -h) & (d < 0))[0]; lo = lo[np.argsort(-d[lo], kind="stable")]
    hi = np.nonzero((d >= 0) & (d <= h))[0]; hi = hi[np.argsort(d[hi], kind="stable")]
    m = min(len(lo), len(hi), cap)
    return np.concatenate([lo[:m], hi[:m]]).astype(np.int64), m


def multisets(libs, pool, tg, h=None):
    """Per target year: (mode, Counter{(src, year): 1}) of the mirrored fixed-bandwidth window (I7)."""
    if h is None:
        h = hstar(libs)
    scen = np.concatenate([np.full(len(libs[s]["years"]), s) for s in pool])
    yrs = np.concatenate([libs[s]["years"] for s in pool])
    lvl = np.concatenate([A.smoothed_gmt(libs, s) for s in pool])
    p_idx = np.concatenate([libs[s]["idx"] for s in pool])
    pred_lib = np.zeros((len(tg),) + p_idx.shape[1:], dtype=np.float64)
    info, res, ks, nfb = [], [], [], 0
    for t, (ty, g) in enumerate(zip(tg.index, tg.to_numpy())):
        mem, m = mirrored(lvl, g, h)
        if 2 * m < KMIN:
            nfb += 1
            info.append({"year": int(ty), "mode": "fallback_w1", "g": float(g), "K": int(2 * m)})
            res.append(("fallback_w1", None)); print(f"KT {int(ty)} K=0 fallback_w1 (window {2 * m})", flush=True)
            continue
        cnt = Counter({(str(scen[j]), int(yrs[j])): 1 for j in mem})
        assert len(cnt) == len(mem)
        pred_lib[t] = p_idx[mem].astype(np.float64).mean(axis=0)
        md = float((lvl[mem] - g).mean()); ks.append(len(mem))
        info.append({"year": int(ty), "mode": "hband", "g": float(g), "K": int(len(mem)), "mean_d": md})
        res.append(("hband", cnt)); print(f"KT {int(ty)} K={len(mem)} mean_d={md:+.4f}", flush=True)
    ks_a = np.array(ks) if ks else np.array([0])
    print(f"KSUM median={float(np.median(ks_a)):.1f} min={int(ks_a.min())} max={int(ks_a.max())} fallback={nfb} "
          f"hstar={h:.6f}", flush=True)
    return pred_lib, info, res


def premise():
    """Zero-slot premise (index library only, target years 2015-2099): A K45-nearest, B random 22-of-45, C mirrored 2h*."""
    libs = {s: B.load(s) for s in ["historical"] + A.TRAIN_SSPS}
    h = hstar(libs)
    T9 = [c for c in INDEX_COLS if c not in PR]
    res = {"A": [], "B": [], "C": []}
    for s in HOLDOUTS:
        pool_s = [p for p in A.TRAIN_SSPS if p != s]
        tg_s = A.target_gmt(libs, s, pool_s)[0]
        lvl = np.concatenate([A.smoothed_gmt(libs, p) for p in pool_s])
        p_idx = np.concatenate([libs[p]["idx"] for p in pool_s])
        truth = libs[s]["idx"][:85]
        gs = tg_s.to_numpy()[:85]
        nn = [np.argsort(np.abs(lvl - g), kind="stable")[:K0] for g in gs]
        pa = np.stack([p_idx[j].mean(axis=0) for j in nn]).astype(np.float32)
        sb = []
        for seed in range(5):
            rng = np.random.default_rng(seed)
            pb = np.stack([p_idx[rng.choice(j, KB, replace=False)].mean(axis=0) for j in nn]).astype(np.float32)
            sb.append(S.per_index_scores(truth, pb))
        pc, kc = [], []
        for t, g in enumerate(gs):
            mem, m = mirrored(lvl, g, 2 * h)
            if 2 * m < KMIN:
                mem = nn[t]
            kc.append(len(mem)); pc.append(p_idx[mem].mean(axis=0))
        pc = np.stack(pc).astype(np.float32)
        sa = S.per_index_scores(truth, pa); sc = S.per_index_scores(truth, pc)
        sbm = {c: float(np.mean([d[c] for d in sb])) for c in INDEX_COLS}
        for key, d in (("A", sa), ("B", sbm), ("C", sc)):
            m15 = float(np.nanmean([d[c] for c in INDEX_COLS])); m9 = float(np.nanmean([d[c] for c in T9]))
            res[key].append((m15, m9))
            print(f"PREMISE-{s} {key} mean15={m15:.5f} temp9={m9:.5f}" + (f" K_C median={np.median(kc):.0f} "
                  f"min={min(kc)} max={max(kc)}" if key == "C" else ""), flush=True)
    out = {k: (float(np.mean([a for a, _ in v])), float(np.mean([b for _, b in v]))) for k, v in res.items()}
    line = (f"PREMISE A={out['A'][0]:.5f} B={out['B'][0]:.5f} C={out['C'][0]:.5f} "
            f"(temp9 A={out['A'][1]:.5f} B={out['B'][1]:.5f} C={out['C'][1]:.5f}; 2-holdout, years 2015-2099, "
            f"hstar={h:.4f}) premise_falsifier_A<=B={'FIRED' if out['A'][0] <= out['B'][0] else 'not-fired'}")
    print(line, flush=True)
    (OUT / "premise.txt").write_text(line + "\n")


def wquantile(vals: np.ndarray, w: np.ndarray, q: float) -> np.ndarray:
    """np.quantile(np.repeat(vals, w, axis=0), q, axis=0) (linear) without expanding. vals (n, ...), w (n,) int."""
    n = vals.shape[0]
    o = np.argsort(vals, axis=0, kind="stable")
    sv = np.take_along_axis(vals, o, axis=0)
    cw = np.cumsum(w[o], axis=0)  # (n, ...)
    N = int(w.sum())
    p = q * (N - 1); lo = int(np.floor(p)); hi = min(lo + 1, N - 1); fr = p - lo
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
    TX._init(); GF._init()


def run(years_sel, nw, max_members=None):
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: B.load(s) for s in ["historical"] + A.TRAIN_SSPS}
    print("loaded", round(time.time() - T0), "s", flush=True)
    tg, _ = A.target_gmt(libs, "ssp245", A.TRAIN_SSPS)
    years = tg.index.to_numpy()
    pred_lib, info, ms = multisets(libs, A.TRAIN_SSPS, tg)
    if callable(years_sel):
        years_sel = years_sel(years, ms)
        print("SMOKE years", sorted(years_sel), flush=True)
    sel = [t for t in range(len(years)) if years_sel is None or int(years[t]) in years_sel]
    if max_members:  # smoke subset: keep a few members, always one needing regeneration when there is one
        for t in sel:
            mode, cnt = ms[t]
            if cnt is None:
                continue
            nd = nd_of(int(years[t])); keys = sorted(cnt)
            need = [k for k in keys if native(*k) != nd]; keep = (need[:1] + [k for k in keys if k not in need[:1]])[:max_members]
            ms[t] = (mode, Counter({k: cnt[k] for k in keep}))
    pos = {s: {int(y): i for i, y in enumerate(libs[s]["years"])} for s in libs}
    regen = sorted({(src, y, nd_of(int(years[t]))) for t in sel if ms[t][1] is not None
                    for (src, y) in ms[t][1] if native(src, y) != nd_of(int(years[t]))})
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
    for i, t in enumerate(sel):
        ty = int(years[t]); nd = nd_of(ty); mode, cnt = ms[t]
        if cnt is None:
            pred[i] = w1[t]; rep.append({"year": ty, "mode": mode}); continue
        acc = np.zeros((15, 192, 288), dtype=np.float64); nre = 0
        for (src, y), c in cnt.items():
            if native(src, y) == nd:
                acc += c * libs[src]["idx"][pos[src][y]]
            else:
                acc += c * rg[(src, y, nd)]; nre += 1
        M = sum(cnt.values())
        pred[i] = (acc / M).astype(np.float32)
        if nre == 0 and not max_members:
            d = float(np.abs(pred[i].astype(np.float64) - pred_lib[t]).max())
            assert d < 1e-3, f"{ty}: library mixture differs from the member-rule mean by {d}"
        pred[i, G] = gsl[ty]
        rep.append({"year": ty, "mode": mode, "unique": len(cnt), "M": int(M), "regenerated": nre, "nd": nd,
                    "max_count_idx": float(pred[i, [INDEX_COLS.index(k) for k in ("SU", "TR", "FD", "ID", "GSL")]].max())})
    return years, sel, pred, rep


def selftest_quantile():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(37, 5, 7)).astype(np.float32); w = rng.integers(1, 9, size=37)
    for q in (0.0, 0.05, 0.37, 1.0):
        a = wquantile(v, w, q); b = np.quantile(np.repeat(v, w, axis=0), q, axis=0)
        assert np.abs(a - b).max() < 1e-5, (q, np.abs(a - b).max())
    print("SELFTEST wquantile == np.quantile(expanded) OK", flush=True)


def _smoke_years(years, ms):
    """2050 and 2100 (spec), plus the first hband year holding a member off the target's native axis."""
    sel = {2050, 2100}
    for t, (mode, cnt) in enumerate(ms):
        if cnt is not None and any(native(*k) != nd_of(int(years[t])) for k in cnt):
            sel.add(int(years[t])); break
    return sel


def smoke(mm):
    selftest_quantile()
    years, sel, pred, rep = run(_smoke_years, 4, max_members=mm)
    w1 = np.load(W1, mmap_mode="r")
    for r, p in zip(rep, pred):
        print("SMOKE", json.dumps(r), "nonfinite", int((~np.isfinite(p)).sum()), flush=True)
    r2100 = [r for r in rep if r["year"] == 2100][0]
    i2100 = [i for i, r in enumerate(rep) if r["year"] == 2100][0]
    if r2100["mode"] == "fallback_w1":  # W1 row = graded 364-day 2100 row
        ok2100 = bool(np.array_equal(pred[i2100], w1[-1])); nd2100 = "364 (W1 row)"
    else:
        ok2100 = r2100.get("nd") == 364 and r2100.get("regenerated", 0) >= 1 and r2100["max_count_idx"] <= 364.0
        nd2100 = r2100.get("nd")
    nreg = sum(r.get("regenerated", 0) for r in rep)
    ok = bool(np.isfinite(pred).all()) and ok2100 and nreg >= 1
    print("SMOKE", "PASS" if ok else "FAIL", f"nonfinite={int((~np.isfinite(pred)).sum())}", f"2100 nd={nd2100}",
          f"mode2100={r2100['mode']} regenerated_total={nreg}", flush=True)
    sys.exit(0 if ok else 2)


def build(nw):
    selftest_quantile()
    years, sel, pred, rep = run(None, nw)
    assert pred.shape == (86, 15, 192, 288) and np.isfinite(pred).all()
    r2100 = rep[-1]; assert r2100["year"] == 2100 and r2100.get("nd", 364) == 364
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
    f = OUT / "climx_hband_taxis.parquet"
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
    elif mode == "premise":
        premise()
    elif mode == "build":
        build(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
