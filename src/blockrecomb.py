"""I3 block-recomb (deep round 20261119): month-block recombination of the T1 K45 analog templates.

Member (p, i) of target year t takes calendar month m of its daily tasmax/tasmin/tas from template
perm[p, m, i] of the K45 GMT-nearest SSP years of t (taxis.analog_table, test time axis via taxis.fit_axis).
Each perm[p, m] is a permutation of 0..44 (seed 20261119), so every month uses every template once per p
(balanced design: count indices keep T1's member mean; the forced state is unchanged).

Stage A (zero-slot premise):
  lib <nw> [scen ...]   monthly official TXx (max tasmax), TNn (min tasmin), Rx5day (max 5-day pr, windows
                        labelled by their last day, 4 prepended days) per (scen, year) ->
                        $CLIMX_DATA/derived/monthly_ext/<scen>_<year>.npz:
                          monthly float32 (12, 3, 192, 288) [TXx, TNn, Rx5day] on the native axis
                          dec_alt float32 (3, 192, 288) December on the other axis length
                                  (365-day year cut to 364, 364-day year padded to 365, taxis.fit_axis)
                          ndays   int
  premise               stride-5 years of the ssp126 / ssp370 holdouts, same LOSO K45 templates as T1:
                        T1 value mean_k max_m X[k, m] (asserted equal to T1 TXx within 1e-4); block value
                        E[max_m X[k_m, m]] with k_m iid uniform over K, exact from the 12 monthly empirical CDFs
                        (min for TNn). Prints EVAL lines and the PREMISE ... -> PASS|FAIL line.
Stage B:
  smoke                 one ssp245 target year: identity members reproduce the library indices of templates
  test <nw>             ssp245, P=4 (M=180), W1 tas floor q from gslfloor/pick.json, temperature indices by the
                        official code on spliced daily fields, unweighted member mean; precipitation columns from
                        splitpr K135 (R1) -> $CLIMX_DATA/derived/blockrecomb/pred_ssp245_blockrecomb_p4.npy
"""
from __future__ import annotations
import os

import inspect
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import xarray as xr

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS, SCEN_YEARS, I, OfficialIndexer, open_daily
from index_lib import PREPEND_DAYS
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

MEXT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/monthly_ext")
OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/blockrecomb")
K = 45
P = 4
SEED = 20261119
EXT = ["TXx", "TNn", "Rx5day"]
EXT_COL = [INDEX_COLS.index(c) for c in EXT]
TEMP = ["FD", "SU", "ID", "TR", "GSL", "TXx", "TNn", "WSDI", "CSDI"]
TEMP_COL = [INDEX_COLS.index(c) for c in TEMP]
PR_COL = [i for i in range(len(INDEX_COLS)) if i not in TEMP_COL]
_ST: dict = {}


def days_in(scen: str, year: int) -> int:
    return FULL_DAYS - 1 if year == LAST_YEAR or (scen == "historical" and year == 2014) else FULL_DAYS


def _nd(year: int) -> int:
    return FULL_DAYS - 1 if year == LAST_YEAR else FULL_DAYS


# ----------------------------------------------------------------------------------------------- Stage A
def _monthly_ext(ds: xr.Dataset, year: int) -> np.ndarray:
    """Official monthly TXx / TNn / Rx5day (freq MS) of `year` -> float32 (12, 3, lat, lon)."""
    outs = [I.txx(ds), I.tnn(ds), I.rx5day(ds)]
    arr = []
    for da in outs:
        yrs = da["time"].dt.year.values
        sel = np.nonzero(yrs == year)[0]
        if len(sel) != 12:
            raise RuntimeError(f"{da.name}: {len(sel)} months in {year}")
        arr.append(np.asarray(da.isel(time=sel).transpose("time", "lat", "lon").values, dtype=np.float32))
    return np.stack(arr, axis=1)


def lib_task(task):
    scen, year = task
    out = MEXT / f"{scen}_{year}.npz"
    if out.exists():
        return f"skip {scen} {year}"
    try:
        t0 = time.time()
        if scen not in _ST:
            d = open_daily(scen)
            d.parts = [p[["tasmax", "tasmin", "pr"]] for p in d.parts]
            _ST[scen] = d
        ds = _ST[scen].year(year, PREPEND_DAYS)
        nd = int((ds["time"].dt.year == year).sum())
        mon = _monthly_ext(ds, year)
        alt_nd = nd - 1 if nd == FULL_DAYS else nd + 1
        dec_alt = _monthly_ext(fit_axis(ds, year, alt_nd), year)[11]
        MEXT.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, monthly=mon, dec_alt=dec_alt, ndays=np.int16(nd))
        tmp.rename(out)
        return f"ok {scen} {year} nd={nd} {time.time() - t0:.1f}s nonfinite={int((~np.isfinite(mon)).sum())}"
    except Exception:
        return f"FAIL {scen} {year}\n{traceback.format_exc()}"


def build_lib(nw: int, scens: list[str]) -> None:
    MEXT.mkdir(parents=True, exist_ok=True)
    tasks = [(s, y) for s in scens for y in SCEN_YEARS[s]]
    fails = 0
    with Pool(nw) as p:
        for msg in p.imap_unordered(lib_task, tasks):
            print(msg, flush=True)
            fails += msg.startswith("FAIL")
    if fails:
        raise SystemExit(f"{fails} monthly_ext tasks failed")


def _ext(scen: str, y: int, nd: int) -> np.ndarray:
    z = np.load(MEXT / f"{scen}_{y}.npz")
    m = z["monthly"].copy()
    if int(z["ndays"]) != nd:
        m[11] = z["dec_alt"]
    return m


def exp_max(v: np.ndarray, lab: np.ndarray, k: int) -> np.ndarray:
    """v (12k, n) values, lab (12k,) month labels (each month k values) -> E[max_m X[k_m, m]], k_m iid uniform."""
    n = v.shape[1]
    order = np.argsort(v, axis=0, kind="stable")
    vs = np.take_along_axis(v, order, axis=0).astype(np.float64)
    ls = lab[order]
    cnt = np.zeros((12, n), dtype=np.int64)
    nz = np.full(n, 12, dtype=np.int64)
    prod = np.ones(n, dtype=np.float64)
    prev = np.zeros(n, dtype=np.float64)
    e = np.zeros(n, dtype=np.float64)
    ar = np.arange(n)
    for j in range(vs.shape[0]):
        m = ls[j]
        c = cnt[m, ar]
        prod *= np.where(c > 0, (c + 1) / np.maximum(c, 1), 1.0 / k)
        nz -= (c == 0)
        cnt[m, ar] = c + 1
        pj = np.where(nz == 0, prod, 0.0)
        e += vs[j] * (pj - prev)
        prev = pj
    assert np.allclose(prev, 1.0), "CDF does not reach 1"
    return e


def _plan(target: str, libs: dict | None = None):
    libs = libs or {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    return libs, tg.index.to_numpy(), analog_table(libs, pool, tg, K)


def premise() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    res, lines = {}, []
    for target in ("ssp126", "ssp370"):
        _, years, table = _plan(target, libs)
        sel = [t for t in range(len(years)) if (years[t] - 2015) % 5 == 0]
        assert years[sel[-1]] == 2100 and len(sel) == 18
        t1 = np.load(DERIVED / "taxis" / f"pred_{target}_taxis_k45.npy")[sel]
        gt = libs[target]["idx"][sel]
        t1lib = t1.copy()
        blk = t1.copy()
        lab = np.repeat(np.arange(12), K)
        maxdiff = {}
        for i, t in enumerate(sel):
            nd = _nd(int(years[t]))
            X = np.stack([_ext(s, y, nd) for s, y, _ in table[t]])  # (K, 12, 3, lat, lon)
            X = X.reshape(K, 12, 3, -1)
            for c, (name, col) in enumerate(zip(EXT, EXT_COL)):
                x = X[:, :, c]  # (K, 12, n)
                sgn = -1.0 if name == "TNn" else 1.0
                ann = (sgn * x).max(axis=1) * sgn  # per template annual value (K, n)
                t1v = np.mean(ann, axis=0, dtype=np.float32)
                t1lib[i, col] = t1v.reshape(t1.shape[2:])
                d = float(np.abs(t1lib[i, col].astype(np.float64) - t1[i, col]).max())
                maxdiff[name] = max(maxdiff.get(name, 0.0), d)
                v = (sgn * x).transpose(1, 0, 2).reshape(12 * K, -1)  # month-major rows, labels lab
                blk[i, col] = (sgn * exp_max(v, lab, K)).astype(np.float32).reshape(t1.shape[2:])
            print(f"year {target} {years[t]} done; maxdiff so far {maxdiff}", flush=True)
        msg = f"ASSERT {target} T1 lib vs taxis max|diff| " + " ".join(f"{k}={v:.2e}" for k, v in maxdiff.items())
        print(msg, flush=True)
        lines.append(msg)
        assert maxdiff["TXx"] <= 1e-4, f"BUG: T1 TXx from monthly_ext differs from taxis T1: {maxdiff['TXx']}"
        a = S.per_index_scores(gt, t1)
        b = S.per_index_scores(gt, blk)
        c_ = S.per_index_scores(gt, t1lib)
        res[target] = {"years": [int(years[t]) for t in sel], "t1": {n: a[n] for n in EXT},
                       "t1lib": {n: c_[n] for n in EXT}, "block": {n: b[n] for n in EXT}, "maxdiff": maxdiff,
                       "t1_mean15": float(np.nanmean(list(a.values()))), "block_mean15": float(np.nanmean(list(b.values())))}
        for n in EXT:
            line = f"EVAL {target} idx={n} t1 {a[n]:.5f} block {b[n]:.5f} (t1lib {c_[n]:.5f})"
            print(line, flush=True)
            lines.append(line)
        np.save(OUT / f"premise_block_{target}.npy", blk)
    m_t1 = float(np.mean([res[t]["t1"][n] for t in res for n in EXT]))
    m_bk = float(np.mean([res[t]["block"][n] for t in res for n in EXT]))
    per = {n: (float(np.mean([res[t]["t1"][n] for t in res])), float(np.mean([res[t]["block"][n] for t in res]))) for n in EXT}
    verdict = "PASS" if m_bk > m_t1 else "FAIL"
    lines.append("PER-INDEX 2-holdout " + " ".join(f"{n}: t1 {a:.5f} block {b:.5f}" for n, (a, b) in per.items()))
    pl = f"PREMISE block-recomb 2-holdout mean(TXx,TNn,Rx5day) t1 {m_t1:.5f} block {m_bk:.5f} delta {m_bk - m_t1:+.5f} -> {verdict}"
    lines.append(pl)
    print(lines[-2], flush=True)
    print(pl, flush=True)
    res.update({"t1_mean3": m_t1, "block_mean3": m_bk, "delta": m_bk - m_t1, "verdict": verdict})
    (OUT / "premise.json").write_text(json.dumps(res, indent=1))
    with open(OUT / "summary.txt", "a") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------- Stage B
def _init_b() -> None:
    _ST["indexer"] = OfficialIndexer()
    _ST["src"] = {}


def _src(scen: str):
    if scen not in _ST["src"]:
        d = open_daily(scen)
        d.parts = [p[["tas", "tasmax", "tasmin"]] for p in d.parts]
        _ST["src"][scen] = d
    return _ST["src"][scen]


def _temp_indices(ds: xr.Dataset, year: int) -> np.ndarray:
    """Official temperature indices (TEMP order) of `year`, annualised as common.OfficialIndexer."""
    out = []
    for name in TEMP:
        func = I.SELECTED_INDICES[name]
        kw = {"historical_data_path": _ST["indexer"].hist_token} if "historical_data_path" in inspect.signature(func).parameters else {}
        da = func(ds, **kw)
        if name == "TXx":
            da = da.resample(time="YS").max()
        elif name == "TNn":
            da = da.resample(time="YS").min()
        sel = np.nonzero(da["time"].dt.year.values == year)[0]
        if len(sel) != 1:
            raise RuntimeError(f"{name}: no single value for {year}")
        out.append(np.asarray(da.isel(time=int(sel[0])).transpose("lat", "lon").values, dtype=np.float32))
    return np.stack(out)


def perms() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return np.stack([np.stack([rng.permutation(K) for _ in range(12)]) for _ in range(P)])  # (P, 12, K)


def block_task(task):
    """(ty, rows, q, members[(p, i)] or None for identity check) -> (ty, mean temp indices (9, lat, lon) | per-member)."""
    ty, rows, q, mode = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        tpl = []
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen).year(y, PREPEND_DAYS), y, nd)
            yi = np.nonzero(ds["time"].dt.year.values == y)[0]
            assert len(yi) == nd
            tpl.append((ds, int(yi[0]), ds["time"].dt.month.values[yi]))
        mon0 = tpl[0][2]
        assert all(np.array_equal(t[2], mon0) for t in tpl), "month layout differs across templates"
        mdays = [np.nonzero(mon0 == m)[0] for m in range(1, 13)]
        vals = [{v: t[0][v].values for v in ("tas", "tasmax", "tasmin")} for t in tpl]
        floor = None
        if q > 0:
            floor = np.empty((12,) + vals[0]["tas"].shape[1:], dtype=np.float32)
            for m in range(12):
                pool = np.concatenate([vals[j]["tas"][tpl[j][1] + mdays[m]] for j in range(K)], axis=0)
                floor[m] = np.quantile(pool, q, axis=0).astype(np.float32)
                del pool
        if mode == "identity":
            assign = [np.full(12, j) for j in range(2)]
        else:
            pm = perms()
            assign = [pm[p, :, i] for p in range(P) for i in range(K)]
        acc = []
        for a in assign:
            j0 = int(a[0])
            ds0, off0, _ = tpl[j0]
            new = {}
            for v in ("tas", "tasmax", "tasmin"):
                arr = vals[j0][v].copy()
                for m in range(1, 12):
                    j = int(a[m])
                    if j != j0:
                        arr[off0 + mdays[m]] = vals[j][v][tpl[j][1] + mdays[m]]
                new[v] = arr
            if floor is not None:
                mon = mon0 - 1
                new["tas"][off0:] = np.maximum(new["tas"][off0:], floor[mon])
            mem = ds0.copy(data={v: new[v] for v in ds0.data_vars})
            y0 = int(rows[j0][1])
            acc.append(_temp_indices(mem, y0))
        if mode == "identity":
            return ty, np.stack(acc)
        out = np.mean(np.stack(acc), axis=0, dtype=np.float32)
        print(f"ok {ty} members={len(acc)} {time.time() - t0:.0f}s", flush=True)
        return ty, out
    except Exception:
        return ty, traceback.format_exc()


def _q() -> float:
    return float(json.loads((DERIVED / "gslfloor" / "pick.json").read_text())["q_build"])


def smoke() -> None:
    """Identity members (all months from template j) with q=0 reproduce the library temperature indices."""
    _init_b()
    libs, years, table = _plan("ssp245")
    t = int(np.nonzero(years == 2050)[0][0])
    ty, r = block_task((2050, table[t], 0.0, "identity"))
    if isinstance(r, str):
        raise RuntimeError(r)
    for j in range(2):
        s, y, _ = table[t][j]
        lib = libs[s]["idx"][list(libs[s]["years"]).index(y)][TEMP_COL]
        d = float(np.abs(r[j].astype(np.float64) - lib).max())
        print(f"SMOKE identity template {s} {y}: max|official on spliced - library| = {d}", flush=True)
        assert d < 1e-4, "identity member differs from library"


def test(nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    q = _q()
    _, years, table = _plan("ssp245")
    w1 = np.load(DERIVED / "gslfloor" / "pred_ssp245_gslfloor_k45.npy")
    r1pr = np.load(DERIVED / "splitpr" / "pred_ssp245_splitpr_k135.npy")
    part = OUT / "parts"
    part.mkdir(exist_ok=True)
    tasks = [(int(years[t]), table[t], q, "block") for t in range(len(years)) if not (part / f"{int(years[t])}.npy").exists()]
    print(f"TEST q={q} P={P} K={K}: {len(tasks)} target years to build", flush=True)
    with Pool(nw, initializer=_init_b) as p:
        for ty, r in p.imap_unordered(block_task, tasks):
            if isinstance(r, str):
                raise RuntimeError(f"year {ty} failed:\n{r}")
            np.save(part / f"{ty}.npy", r)
    pred = w1.copy()
    pred[:, PR_COL] = r1pr[:, PR_COL]
    for t, y in enumerate(years):
        pred[t][TEMP_COL] = np.load(part / f"{int(y)}.npy")
    assert pred.shape == (86, 15, 192, 288) and np.isfinite(pred).all()
    assert pred[:, PR_COL].tobytes() == r1pr[:, PR_COL].tobytes(), "precipitation columns differ from R1"
    diffs = {INDEX_COLS[c]: float(np.abs(pred[:, c].astype(np.float64) - w1[:, c]).max()) for c in TEMP_COL}
    np.save(OUT / "pred_ssp245_blockrecomb_p4.npy", pred)
    msg = f"TEST q={q} P={P}: max|block - W1| per temperature index " + " ".join(f"{k}={v:.4g}" for k, v in diffs.items())
    with open(OUT / "summary.txt", "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "lib":
        build_lib(int(sys.argv[2]), sys.argv[3:] or ["historical"] + TRAIN_SSPS)
    elif mode == "premise":
        premise()
    elif mode == "smoke":
        smoke()
    elif mode == "test":
        test(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
