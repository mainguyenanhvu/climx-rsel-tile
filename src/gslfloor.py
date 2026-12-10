"""W1 gslfloor: lower-tail winsorization of daily tas on the T1 (taxis K45) analog lineage.

For target year t the K=45 analog templates (taxis.analog_table, on the test axis via taxis.fit_axis)
are the realizations. floor[q, month, cell] = q-quantile (np.quantile, linear) of the pooled 45 x
(days of that month) tas values of the target year; tas' = max(tas, floor) on the target-year days.
GSL_k = official `gsl` (external/ClimX/src/indices_xclim.py) on tas'; the GSL column of T1 is
replaced by the float32 mean of the 45 GSL_k. Among the 15 scored indices only gsl reads tas, so the
other 14 columns stay byte-equal to T1. q = 0 is the identity (T1).

Usage:
  python gslfloor.py check <nw>            q=0 reproduces T1 ssp245 GSL for 2050 and 2100 exactly
  python gslfloor.py scan <target> <nw>    holdout scan (stride-5 years incl. 2100), q in {0}+QS
  python gslfloor.py pick                  best q by 2-holdout mean GSL score; falsifier read
  python gslfloor.py test <nw>             ssp245 at the picked q -> pred_ssp245_gslfloor_k45.npy
  python gslfloor.py smoke                 one template-year: official gsl at q=0 equals the library
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pandas as pd
import xarray as xr

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS, I, open_daily
from index_lib import PREPEND_DAYS
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

OUT = DERIVED / "gslfloor"
T1 = DERIVED / "taxis"
K = 45
QS = [0.0025, 0.005, 0.01, 0.02, 0.05]
Q_FALLBACK = 0.01
G = INDEX_COLS.index("GSL")
_ST: dict = {}


def _init() -> None:
    _ST["src"] = {}


def _src(scen: str):
    if scen not in _ST["src"]:
        d = open_daily(scen)
        d.parts = [p[["tas"]] for p in d.parts]  # tas only: gsl reads nothing else
        _ST["src"][scen] = d
    return _ST["src"][scen]


def _gsl_year(da: xr.DataArray, year: int) -> np.ndarray:
    res = I.gsl(xr.Dataset({"tas": da}))
    sel = np.nonzero(res["time"].dt.year.values == year)[0]
    if len(sel) != 1:
        raise RuntimeError(f"gsl: expected one value for {year}")
    return np.asarray(res.isel(time=int(sel[0])).transpose("lat", "lon").values, dtype=np.float32)


def year_task(task):
    """task = (tag, target_year, nd, rows[(scen, y, j)], qs) -> (tag, target_year, {q: (192,288) mean GSL})."""
    tag, ty, nd, rows, qs = task
    try:
        t0 = time.time()
        mem = []
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen).year(y, PREPEND_DAYS), y, nd)
            da = ds["tas"]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]
            assert len(ys) == nd, (scen, y, len(ys), nd)
            mon = da["time"].dt.month.values[ys]
            mem.append((da, ys, mon))
        mon0 = mem[0][2]
        assert all(np.array_equal(m[2], mon0) for m in mem), "month layout differs across templates"
        qpos = [q for q in qs if q > 0]
        floor = None
        if qpos:
            nlat, nlon = mem[0][0].shape[1:]
            floor = np.empty((len(qpos), 12, nlat, nlon), dtype=np.float32)
            for m in range(1, 13):
                dm = np.nonzero(mon0 == m)[0]
                pool = np.concatenate([da.values[ys[dm]] for da, ys, _ in mem], axis=0)
                floor[:, m - 1] = np.quantile(pool, qpos, axis=0).astype(np.float32)
                del pool
        out = {}
        for q in qs:
            vals = []
            for da, ys, mon in mem:
                if q == 0:
                    vals.append(_gsl_year(da, ty_of(da, ys)))
                    continue
                v = da.values.copy()
                v[ys] = np.maximum(v[ys], floor[qpos.index(q)][mon - 1])
                vals.append(_gsl_year(da.copy(data=v), ty_of(da, ys)))
            out[q] = np.stack(vals).mean(axis=0, dtype=np.float32)
        print(f"ok {tag} {ty} nd={nd} qs={qs} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, out
    except Exception:
        return tag, ty, traceback.format_exc()


def ty_of(da, ys) -> int:
    return int(da["time"].dt.year.values[ys[0]])


def _plan(target: str):
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    return libs, tg.index.to_numpy(), analog_table(libs, pool, tg, K)


def _nd(year: int) -> int:
    return FULL_DAYS - 1 if year == LAST_YEAR else FULL_DAYS


def _run(tasks, nw):
    res = {}
    with Pool(nw, initializer=_init) as p:
        for tag, ty, r in p.imap_unordered(year_task, tasks):
            if isinstance(r, str):
                raise RuntimeError(f"task {tag} {ty} failed:\n{r}")
            res[(tag, ty)] = r
    return res


def check(nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _, years, table = _plan("ssp245")
    t1 = np.load(T1 / "pred_ssp245_taxis_k45.npy")
    tasks = [("chk", int(years[t]), _nd(int(years[t])), table[t], [0]) for t in range(len(years)) if years[t] in (2050, 2100)]
    res = _run(tasks, min(nw, 2))
    lines = []
    for (_, ty), r in sorted(res.items()):
        t = int(np.nonzero(years == ty)[0][0])
        d = float(np.abs(r[0].astype(np.float64) - t1[t, G]).max())
        lines.append(f"CHECK q=0 ssp245 {ty}: max|diff| vs T1 GSL = {d}")
        print(lines[-1], flush=True)
        assert d == 0.0, lines[-1]
    (OUT / "check_q0.txt").write_text("\n".join(lines) + "\n")


def scan(target: str, nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs, years, table = _plan(target)
    sel = [t for t in range(len(years)) if (years[t] - 2015) % 5 == 0]
    assert years[sel[-1]] == 2100 and len(sel) == 18
    qs = [0.0] + QS
    tasks = [(target, int(years[t]), _nd(int(years[t])), table[t], qs) for t in sel]
    res = _run(tasks, nw)
    t1 = np.load(T1 / f"pred_{target}_taxis_k45.npy")[sel]
    gt = libs[target]["idx"][sel]
    q0 = np.stack([res[(target, int(years[t]))][0.0] for t in sel])
    d0 = float(np.abs(q0.astype(np.float64) - t1[:, G]).max())
    assert d0 == 0.0, f"q=0 does not reproduce T1 {target} GSL: max|diff| {d0}"
    info = {"target": target, "years": [int(years[t]) for t in sel], "q0_vs_T1_maxdiff": d0, "gsl": {}, "mean15": {}}
    for q in qs:
        pred = t1.copy()
        pred[:, G] = np.stack([res[(target, int(years[t]))][q] for t in sel])
        pi = S.per_index_scores(gt, pred)
        info["gsl"][str(q)] = pi["GSL"]
        info["mean15"][str(q)] = float(np.nanmean(list(pi.values())))
        print(f"SCAN {target} q={q}: GSL {pi['GSL']:.5f} mean15 {info['mean15'][str(q)]:.5f}", flush=True)
    (OUT / f"scan_{target}.json").write_text(json.dumps(info, indent=1))


def pick() -> None:
    a = json.loads((OUT / "scan_ssp126.json").read_text())
    b = json.loads((OUT / "scan_ssp370.json").read_text())
    qs = [0.0] + QS
    m = {q: (a["gsl"][str(q)] + b["gsl"][str(q)]) / 2 for q in qs}
    m15 = {q: (a["mean15"][str(q)] + b["mean15"][str(q)]) / 2 for q in qs}
    best = max(QS, key=lambda q: m[q])
    falsified = not (m[best] > m[0.0])
    q_build = Q_FALLBACK if falsified else best
    res = {"two_holdout_gsl": {str(q): m[q] for q in qs}, "two_holdout_mean15": {str(q): m15[q] for q in qs},
           "best_q": best, "falsified": falsified, "q_build": q_build}
    (OUT / "pick.json").write_text(json.dumps(res, indent=1))
    txt = (f"2-holdout stride-5 GSL: T1(q=0) {m[0.0]:.5f}; best q={best} {m[best]:.5f} "
           f"(126 {a['gsl'][str(best)]:.4f} vs {a['gsl']['0.0']:.4f}, 370 {b['gsl'][str(best)]:.4f} vs {b['gsl']['0.0']:.4f}); "
           f"15-idx mean {m15[0.0]:.5f}->{m15[best]:.5f}; falsifier {'FIRED' if falsified else 'not fired'}; build q={q_build}")
    with open(OUT / "summary.txt", "a") as f:
        f.write("PICK " + txt + "\n")
        f.write("PER-Q " + " ".join(f"q={q}:{m[q]:.5f}" for q in qs) + "\n")
    print("PICK", txt)


def test(nw: int) -> None:
    pk = json.loads((OUT / "pick.json").read_text())
    q = float(pk["q_build"])
    _, years, table = _plan("ssp245")
    t1 = np.load(T1 / "pred_ssp245_taxis_k45.npy")
    tasks = [("test", int(years[t]), _nd(int(years[t])), table[t], [q]) for t in range(len(years))]
    res = _run(tasks, nw)
    pred = t1.copy()
    pred[:, G] = np.stack([res[("test", int(y))][q] for y in years])
    other = [k for k in range(15) if k != G]
    assert pred[:, other].tobytes() == t1[:, other].tobytes(), "14 non-GSL columns differ from T1"
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / "pred_ssp245_gslfloor_k45.npy", pred)
    ch = int((pred[:, G] != t1[:, G]).sum())
    msg = f"TEST q={q}: GSL values changed vs T1 {ch}; 14 other columns byte-equal"
    with open(OUT / "summary.txt", "a") as f:
        f.write(msg + "\n")
    print(msg)


def premise() -> None:
    """Non-gating read on T1 holdout preds: truth-saturated GSL land cells matched exactly vs missed."""
    import rnNSE
    OUT.mkdir(parents=True, exist_ok=True)
    land = S.MASK >= 0
    for t in ("ssp126", "ssp370"):
        gt = load_lib(t)["idx"]
        p = np.load(T1 / f"pred_{t}_taxis_k45.npy")
        g, q = gt[:, G].astype(np.float64), p[:, G].astype(np.float64)
        sat = land & (g[:-1] >= 365 - 1e-6).all(0) & (g[-1] >= 364 - 1e-6)
        exact = sat & (np.abs(q - g).max(0) < 1e-6)
        miss = sat & ~exact
        var, mse = g.var(0), ((g - q) ** 2).mean(0)
        r2 = 1 - mse / np.maximum(var, rnNSE._VAR_EPS_SQ)
        nn = r2 / (2 - r2)
        p2 = p.copy()
        p2[:, G][:, miss] = gt[:, G][:, miss]
        base, ub = S.per_index_scores(gt, p)["GSL"], S.per_index_scores(gt, p2)["GSL"]
        msg = (f"PREMISE {t}: land {int(land.sum())} truth-saturated {int(sat.sum())} ({sat.sum() / land.sum():.3f}) "
               f"exact {int(exact.sum())} missed {int(miss.sum())} mean nNSE missed {nn[miss].mean():.3f} "
               f"GSL {base:.4f} -> missed set to truth {ub:.4f} (86 yr)")
        print(msg, flush=True)
        with open(OUT / "summary.txt", "a") as f:
            f.write(msg + "\n")


def smoke() -> None:
    from common import LIB
    _init()
    for y in (2050, 2100):
        t0 = time.time()
        ds = fit_axis(_src("ssp370").year(y, PREPEND_DAYS), y, _nd(y))
        g = _gsl_year(ds["tas"], y)
        lib = np.load(LIB / "ssp370" / f"{y}.npz")["idx"][G]
        print("SMOKE ssp370", y, "max|official gsl - library|", float(np.abs(g - lib).max()), f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "check":
        check(int(sys.argv[2]))
    elif mode == "scan":
        scan(sys.argv[2], int(sys.argv[3]))
    elif mode == "pick":
        pick()
    elif mode == "test":
        test(int(sys.argv[2]))
    elif mode == "premise":
        premise()
    elif mode == "smoke":
        smoke()
    else:
        raise SystemExit(__doc__)
