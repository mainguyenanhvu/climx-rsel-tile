"""W2 snap: count-tail snap of near-threshold daily tasmax/tasmin in near-saturated cells (dose on R1).

Same K45 analog templates as T1 / W1 gslfloor (taxis.analog_table on the test axis via taxis.fit_axis).
Official count thresholds (external/ClimX/src/indices_xclim.py): FD tasmin < 273.15 K, TR tasmin > 293.15 K,
ID tasmax < 273.15 K, SU tasmax > 298.15 K. For each threshold, cell and month: p = pooled frequency of the
counted side over the 45 members x target-year days of that month; f = min(p, 1 - p) (minority side).
If 0 < f < q, minority-side values within delta K of the threshold move to threshold -/+ 0.01 K on the
majority side; values farther than delta are untouched. Indices (TXx SU ID WSDI from tasmax; TNn TR FD CSDI
from tasmin) come from the official code on the snapped fields; the prediction is the float32 mean of the
45 members. GSL and the 6 pr columns are not touched (R1 keeps them). q = 0 is the identity (T1 columns).

Usage:
  python snap.py smoke                   one template year: 8 official indices vs the library, timing
  python snap.py premise                 non-gating read: near-saturated cells of SU TR FD ID on T1 holdouts
  python snap.py check <nw>              q=0 reproduces T1 ssp245 8 temperature columns for 2050 and 2100
  python snap.py scan <target> <nw>      holdout scan (stride-5 years incl. 2100), (q, delta) grid
  python snap.py pick                    best (q, delta) by 2-holdout 15-index mean; falsifier read
  python snap.py test <nw>               ssp245 at the picked setting -> pred_ssp245_snap_k45.npy
  python snap.py compose <out.parquet>   R1 parquet with the 8 tasmax/tasmin columns replaced
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np
import xarray as xr

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS, WORK, I, OfficialIndexer, open_daily
from index_lib import PREPEND_DAYS
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

OUT = DERIVED / "snap"
T1 = DERIVED / "taxis"
R1 = WORK / "submissions" / "climx_gslfloor_splitpr_k135.parquet"
K = 45
QS = [0.005, 0.01, 0.02, 0.05]
DELTAS = [0.5, 1.0, 2.0]
SETTINGS = [(0.0, 0.0)] + [(q, d) for q in QS for d in DELTAS]
EPS = 0.01
# var -> (indices computed from it, [(threshold K, official op)])
VARS = {
    "tasmax": (["TXx", "SU", "ID", "WSDI"], [(298.15, ">"), (273.15, "<")]),
    "tasmin": (["TNn", "TR", "FD", "CSDI"], [(293.15, ">"), (273.15, "<")]),
}
TCOLS = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI"]
TIDX = [INDEX_COLS.index(c) for c in TCOLS]
_ST: dict = {}


def _key(s) -> str:
    return f"{s[0]}_{s[1]}"


def _init() -> None:
    _ST["src"] = {}
    _ST["ix"] = OfficialIndexer()


def _src(scen: str, var: str):
    k = (scen, var)
    if k not in _ST["src"]:
        d = open_daily(scen)
        d.parts = [p[[var]] for p in d.parts]
        _ST["src"][k] = d
    return _ST["src"][k]


def _indices(da: xr.DataArray, var: str, year: int) -> dict[str, np.ndarray]:
    ds = xr.Dataset({var: da})
    out = {}
    for name in VARS[var][0]:
        func = I.SELECTED_INDICES[name]
        kw = {"historical_data_path": _ST["ix"].hist_token} if name in ("WSDI", "CSDI") else {}
        r = func(ds, **kw)
        if name == "TXx":
            r = r.resample(time="YS").max()
        elif name == "TNn":
            r = r.resample(time="YS").min()
        sel = np.nonzero(r["time"].dt.year.values == year)[0]
        if len(sel) != 1:
            raise RuntimeError(f"{name}: expected one value for {year}")
        out[name] = np.asarray(r.isel(time=int(sel[0])).transpose("lat", "lon").values, dtype=np.float32)
    return out


def _snap(v: np.ndarray, frac: dict, mon: np.ndarray, q: float, delta: float) -> np.ndarray:
    """v: (days, lat, lon) target-year values; frac[thr] = (12, lat, lon) counted-side frequency."""
    v = v.copy()
    for thr, op in frac:
        p = frac[(thr, op)][mon - 1]  # (days, lat, lon)
        minor_counted = (p > 0) & (p < q)
        minor_uncounted = (p < 1) & (p > 1 - q)
        t32, lo, hi = np.float32(thr), np.float32(thr - EPS), np.float32(thr + EPS)
        if op == ">":
            mv_down = minor_counted & (v > t32) & (v <= thr + delta)
            mv_up = minor_uncounted & (v <= t32) & (v >= thr - delta)
        else:
            mv_up = minor_counted & (v < t32) & (v >= thr - delta)
            mv_down = minor_uncounted & (v >= t32) & (v <= thr + delta)
        v[mv_down] = lo
        v[mv_up] = hi
    return v


def year_task(task):
    """task = (tag, target_year, nd, rows, var, settings) -> (tag, ty, var, {setting: {idx: map}}, n_moved)."""
    tag, ty, nd, rows, var, settings = task
    try:
        t0 = time.time()
        mem = []
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, var).year(y, PREPEND_DAYS), y, nd)
            da = ds[var]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]
            assert len(ys) == nd, (scen, y, len(ys), nd)
            mem.append((da, ys, da["time"].dt.month.values[ys], y))
        mon0 = mem[0][2]
        assert all(np.array_equal(m[2], mon0) for m in mem), "month layout differs across templates"
        frac = None
        if any(s[0] > 0 for s in settings):
            nlat, nlon = mem[0][0].shape[1:]
            frac = {}
            for thr, op in VARS[var][1]:
                f = np.empty((12, nlat, nlon), dtype=np.float64)
                for m in range(1, 13):
                    dm = np.nonzero(mon0 == m)[0]
                    cnt = np.zeros((nlat, nlon), dtype=np.int64)
                    for da, ys, _, _ in mem:
                        x = da.values[ys[dm]]
                        cnt += (x > np.float32(thr)).sum(0) if op == ">" else (x < np.float32(thr)).sum(0)
                    f[m - 1] = cnt / (len(dm) * len(mem))
                frac[(thr, op)] = f
        out, moved = {}, {}
        for s in settings:
            q, delta = s
            acc = {n: [] for n in VARS[var][0]}
            nm = 0
            for da, ys, mon, y in mem:
                if q == 0:
                    r = _indices(da, var, y)
                else:
                    v = da.values.copy()
                    sv = _snap(v[ys], frac, mon, q, delta)
                    nm += int((sv != v[ys]).sum())
                    v[ys] = sv
                    r = _indices(da.copy(data=v), var, y)
                for n in acc:
                    acc[n].append(r[n])
            out[s] = {n: np.stack(a).mean(axis=0, dtype=np.float32) for n, a in acc.items()}
            moved[s] = nm
        print(f"ok {tag} {ty} {var} nd={nd} n_set={len(settings)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, var, out, moved
    except Exception:
        return tag, ty, var, traceback.format_exc(), None


def _plan(target: str):
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    return libs, tg.index.to_numpy(), analog_table(libs, pool, tg, K)


def _nd(year: int) -> int:
    return FULL_DAYS - 1 if year == LAST_YEAR else FULL_DAYS


def _run(tasks, nw):
    res, mv = {}, {}
    with Pool(nw, initializer=_init, maxtasksperchild=4) as p:
        for tag, ty, var, r, moved in p.imap_unordered(year_task, tasks):
            if isinstance(r, str):
                raise RuntimeError(f"task {tag} {ty} {var} failed:\n{r}")
            res[(tag, ty, var)] = r
            mv[(tag, ty, var)] = moved
    return res, mv


def _tasks(tag, years, table, sel, settings):
    return [(tag, int(years[t]), _nd(int(years[t])), table[t], var, settings) for t in sel for var in VARS]


def _assemble(base, res, tag, years, sel, s):
    pred = base.copy()
    for i, t in enumerate(sel):
        for var in VARS:
            for n, m in res[(tag, int(years[t]), var)][s].items():
                pred[i, INDEX_COLS.index(n)] = m
    return pred


def check(nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _, years, table = _plan("ssp245")
    t1 = np.load(T1 / "pred_ssp245_taxis_k45.npy")
    sel = [t for t in range(len(years)) if years[t] in (2050, 2100)]
    res, _ = _run(_tasks("chk", years, table, sel, [(0.0, 0.0)]), min(nw, 4))
    pred = _assemble(t1[sel], res, "chk", years, sel, (0.0, 0.0))
    lines = []
    for i, t in enumerate(sel):
        for c in TIDX:
            d = float(np.abs(pred[i, c].astype(np.float64) - t1[t, c]).max())
            lines.append(f"CHECK q=0 ssp245 {years[t]} {INDEX_COLS[c]}: max|diff| vs T1 = {d}")
            print(lines[-1], flush=True)
    (OUT / "check_q0.txt").write_text("\n".join(lines) + "\n")
    bad = [l for l in lines if not l.endswith("= 0.0")]
    assert not bad, bad


def scan(target: str, nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs, years, table = _plan(target)
    sel = [t for t in range(len(years)) if (years[t] - 2015) % 5 == 0]
    assert years[sel[-1]] == 2100 and len(sel) == 18
    res, mv = _run(_tasks(target, years, table, sel, SETTINGS), nw)
    t1 = np.load(T1 / f"pred_{target}_taxis_k45.npy")[sel]
    gt = libs[target]["idx"][sel]
    q0 = _assemble(t1, res, target, years, sel, (0.0, 0.0))
    d0 = float(np.abs(q0.astype(np.float64) - t1).max())
    assert d0 == 0.0, f"q=0 does not reproduce T1 {target} temperature columns: max|diff| {d0}"
    info = {"target": target, "years": [int(years[t]) for t in sel], "q0_vs_T1_maxdiff": d0,
            "mean15": {}, "per_index": {}, "moved": {}}
    for s in SETTINGS:
        pi = S.per_index_scores(gt, _assemble(t1, res, target, years, sel, s))
        info["per_index"][_key(s)] = {c: pi[c] for c in TCOLS}
        info["mean15"][_key(s)] = float(np.nanmean(list(pi.values())))
        info["moved"][_key(s)] = int(sum(v[s] for v in mv.values()))
        print(f"SCAN {target} q={s[0]} d={s[1]}: mean15 {info['mean15'][_key(s)]:.5f} "
              + " ".join(f"{c}:{pi[c]:.4f}" for c in ("SU", "TR", "FD", "ID")) + f" moved {info['moved'][_key(s)]}",
              flush=True)
    (OUT / f"scan_{target}.json").write_text(json.dumps(info, indent=1))


def pick() -> None:
    a = json.loads((OUT / "scan_ssp126.json").read_text())
    b = json.loads((OUT / "scan_ssp370.json").read_text())
    m = {s: (a["mean15"][_key(s)] + b["mean15"][_key(s)]) / 2 for s in SETTINGS}
    nz = SETTINGS[1:]
    best = max(nz, key=lambda s: m[s])
    falsified = not (m[best] > m[(0.0, 0.0)])
    res = {"two_holdout_mean15": {_key(s): m[s] for s in SETTINGS}, "best": list(best), "falsified": falsified,
           "build": list(best)}
    (OUT / "pick.json").write_text(json.dumps(res, indent=1))
    pa, pb = a["per_index"], b["per_index"]
    k0, kb = _key((0.0, 0.0)), _key(best)
    comp = " ".join(f"{c} {(pa[k0][c] + pb[k0][c]) / 2:.4f}->{(pa[kb][c] + pb[kb][c]) / 2:.4f}" for c in TCOLS)
    txt = (f"2-holdout stride-5 15-idx mean: q=0 {m[(0.0, 0.0)]:.5f}; best q={best[0]} delta={best[1]} {m[best]:.5f} "
           f"(126 {a['mean15'][kb]:.5f} vs {a['mean15'][k0]:.5f}, 370 {b['mean15'][kb]:.5f} vs {b['mean15'][k0]:.5f}); "
           f"{comp}; falsifier {'FIRED' if falsified else 'not fired'}; build q={best[0]} delta={best[1]}")
    with open(OUT / "summary.txt", "a") as f:
        f.write("PICK " + txt + "\n")
        f.write("PER-SET " + " ".join(f"{_key(s)}:{m[s]:.5f}" for s in SETTINGS) + "\n")
    print("PICK", txt)


def test(nw: int) -> None:
    pk = json.loads((OUT / "pick.json").read_text())
    s = tuple(float(x) for x in pk["build"])
    _, years, table = _plan("ssp245")
    t1 = np.load(T1 / "pred_ssp245_taxis_k45.npy")
    sel = list(range(len(years)))
    res, mv = _run(_tasks("test", years, table, sel, [s]), nw)
    pred = _assemble(t1, res, "test", years, sel, s)
    other = [k for k in range(15) if k not in TIDX]
    assert pred[:, other].tobytes() == t1[:, other].tobytes(), "non-temperature columns differ from T1"
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / "pred_ssp245_snap_k45.npy", pred)
    ch = {INDEX_COLS[c]: int((pred[:, c] != t1[:, c]).sum()) for c in TIDX}
    msg = f"TEST q={s[0]} delta={s[1]}: values changed vs T1 {ch}; moved daily values {sum(v[s] for v in mv.values())}"
    with open(OUT / "summary.txt", "a") as f:
        f.write(msg + "\n")
    print(msg)


def compose(out: str) -> None:
    import hashlib
    import pandas as pd
    pred = np.load(OUT / "pred_ssp245_snap_k45.npy")
    r1 = pd.read_parquet(R1)
    new = S.to_frame(pred)
    assert np.array_equal(new["row_id"].to_numpy(), r1["row_id"].to_numpy()), "row_id mismatch"
    df = r1.copy()
    for c in TCOLS:
        df[c] = new[c].to_numpy().astype(r1[c].dtype)
    keep = [c for c in r1.columns if c not in TCOLS]
    for c in keep:
        assert df[c].to_numpy().tobytes() == r1[c].to_numpy().tobytes(), f"{c} differs from R1"
    df.to_parquet(out, index=False)
    back = pd.read_parquet(out)
    for c in keep:
        assert back[c].to_numpy().tobytes() == r1[c].to_numpy().tobytes(), f"{c} differs from R1 after write"
    nch = {c: int((back[c].to_numpy() != r1[c].to_numpy()).sum()) for c in TCOLS}
    md5 = hashlib.md5(open(out, "rb").read()).hexdigest()
    print(f"COMPOSE {out} rows={len(back)} row_id mismatch 0; GSL+pr byte-equal R1; changed vs R1 {nch}; md5 {md5}")


def premise() -> None:
    land = S.MASK >= 0
    for t in ("ssp126", "ssp370"):
        gt = load_lib(t)["idx"]
        p = np.load(T1 / f"pred_{t}_taxis_k45.npy")
        pi = S.per_index_scores(gt, p)
        parts = []
        for c in ("SU", "TR", "FD", "ID"):
            k = INDEX_COLS.index(c)
            g, q = gt[:, k].astype(np.float64), p[:, k].astype(np.float64)
            hi = land & (g[:-1] >= 365 - 1e-6).all(0) & (g[-1] >= 364 - 1e-6)
            lo = land & (g <= 1e-6).all(0)
            parts.append(f"{c} score {pi[c]:.4f} sat365 {int(hi.sum())} (pred exact {int((hi & (np.abs(q - g).max(0) < 1e-6)).sum())}) "
                         f"zero {int(lo.sum())} (pred exact {int((lo & (np.abs(q).max(0) < 1e-6)).sum())})")
        msg = f"PREMISE {t}: " + "; ".join(parts)
        print(msg, flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / "summary.txt", "a") as f:
            f.write(msg + "\n")


def smoke() -> None:
    from common import LIB
    _init()
    y = 2050
    for var in VARS:
        t0 = time.time()
        ds = fit_axis(_src("ssp370", var).year(y, PREPEND_DAYS), y, _nd(y))
        r = _indices(ds[var], var, y)
        lib = np.load(LIB / "ssp370" / f"{y}.npz")["idx"]
        print("SMOKE ssp370", y, var, {n: float(np.abs(r[n] - lib[INDEX_COLS.index(n)]).max()) for n in r},
              f"{time.time() - t0:.1f}s", flush=True)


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
    elif mode == "compose":
        compose(sys.argv[2])
    elif mode == "premise":
        premise()
    elif mode == "smoke":
        smoke()
    else:
        raise SystemExit(__doc__)
