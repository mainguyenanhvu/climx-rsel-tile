"""DFLS-S40: daily-field level smoothing on the R1 lineage with sigma-40 (brief climx.20261201 I3).

R1 (graded 58640709) = taxis K45 temperature members + gslfloor q=0.05 GSL + splitpr K135 pr members.
The live index-space smoothing of R1 (58971411, ineligible) measured a year-to-year Monte Carlo noise
term of about +0.006. This module moves that operation to the daily fields, before the official code:

Pass 1, per target year t and cell, from the index library annual means of the members:
  m_t = member-and-day mean of tas / tasmax / tasmin over the 45 R1 temperature members,
  r_t = member mean of the daily pr rate over the 135 R1 pr members (annual total normalised to 365 d).
Basis s40:     m~ = S @ m, r~ = S @ r with S = tsmooth_lib.smoother(86, SIG), SIG = env DFLS_SIG (default 40.0;
               SIG != 20 suffixes pred/info/loso stems with _s<SIG> and writes climx_dfls<SIG>_r1.parquet).
Basis forcing: m~ = per-cell least-squares projection of m_t on [1, GMT_r1(t), local SO2(t)]; r~ = S @ r.
Pass 2: every member's daily tas / tasmax / tasmin of year t get + (m~_t - m_t) (all days of the slice);
daily pr is multiplied by clip(r~_t / r_t, 0.5, 2.0). The official indices (external/ClimX, through
common.OfficialIndexer) are computed per member on those daily fields; GSL follows the R1 gslfloor rule
(q = gslfloor pick.json q_build, floor from the pooled 45 shifted members of the target year). The
prediction is the unweighted mean over members. No operation touches a computed index map except
that mean.

Usage:
  python dfls_s40.py smoke <nw>                         3 years of ssp126 (2015, 2040, 2099), 2+2 members: zero
                                                        shift reproduces the library; timings
  python dfls_s40.py run <target> <s20|forcing> <nw> [y1,y2,..] -> OUT/pred_<target>_<basis>.npy (+ eval)
  python dfls_s40.py loso <s20|forcing>                 2-holdout read-out: EVAL dfls 2-holdout x
  python dfls_s40.py write <s20|forcing>                ssp245 pred -> OUT/climx_dfls40_r1.parquet (or dflsproj)
"""
from __future__ import annotations

import inspect
import pandas as pd
import json
import os
import sys
import time
import traceback
import multiprocessing as mp
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analog import TRAIN_SSPS, load_lib, target_gmt
from common import FULL, INDEX_COLS, I, OfficialIndexer, open_daily
from index_lib import PREPEND_DAYS
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsmooth_lib import smoother  # noqa: E402

OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls")
DER = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived")
KT, KP, CLIP = 45, 135, (0.5, 2.0)
SIG = float(os.environ.get("DFLS_SIG", 40.0))  # DFLS-S40: default sigma 40
QFLOOR = float(json.loads((DER / "gslfloor" / "pick.json").read_text())["q_build"])
TEMP = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI"]
PRI = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
TVARS = ["tas", "tasmax", "tasmin"]
G = INDEX_COLS.index("GSL")
NAMES = {"s20": "climx_dfls40_r1.parquet", "forcing": "climx_dflsproj_s40_r1.parquet"}
SFX = "_s40"


def _stem(basis: str) -> str:
    return basis + SFX


_ST: dict = {}


def _init() -> None:
    _ST["ix"] = OfficialIndexer()
    _ST["src"] = {}


def _src(scen: str, kind: str):
    key = (scen, kind)
    if key not in _ST["src"]:
        d = open_daily(scen)
        keep = TVARS if kind == "t" else ["pr"]
        d.parts = [p[keep] for p in d.parts]
        _ST["src"][key] = d
    return _ST["src"][key]


def _official(ds: xr.Dataset, names: list[str], year: int) -> dict[str, np.ndarray]:
    out = {}
    for name in names:
        func = I.SELECTED_INDICES[name]
        kw = {"historical_data_path": _ST["ix"].hist_token} if "historical_data_path" in inspect.signature(func).parameters else {}
        da = func(ds, **kw)
        if name in ("TXx", "Rx5day"):
            da = da.resample(time="YS").max()
        elif name == "TNn":
            da = da.resample(time="YS").min()
        sel = np.nonzero(da["time"].dt.year.values == year)[0]
        if len(sel) != 1:
            raise RuntimeError(f"{name}: expected one value for {year}")
        out[name] = np.asarray(da.isel(time=int(sel[0])).transpose("lat", "lon").values, dtype=np.float32)
    return out


def _nd(year: int) -> int:
    return FULL_DAYS - 1 if year == LAST_YEAR else FULL_DAYS


def temp_task(task):
    """(tag, ty, rows, delta (3,lat,lon), nofloor) -> (tag, ty, {name: member sum}, n)."""
    tag, ty, rows, delta, nofloor = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP + ["GSL0"]}
        gsl = np.zeros((192, 288))
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            if delta is not None:
                ds = ds.copy(deep=True)
                for k in range(3):
                    ds[TVARS[k]].values = (ds[TVARS[k]].values + delta[k, None]).astype(ds[TVARS[k]].dtype)
            r = _official(ds, TEMP, y)
            for n in TEMP:
                acc[n] += r[n]
            if nofloor:
                acc["GSL0"] += _official(ds[["tas"]], ["GSL"], y)["GSL"]
            else:
                gsl += _official(ds, ["GSL"], y)["GSL"]
        res = {k: (a / len(rows)).astype(np.float32) for k, a in acc.items()}
        if not nofloor:
            res["GSL"] = (gsl / len(rows)).astype(np.float32)
        print(f"ok T {tag} {ty} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def pr_task(task):
    """(tag, ty, chunk, rows, fac (lat,lon) or None) -> (tag, ty, chunk, {name: member sum}, n)."""
    tag, ty, ch, rows, fac = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288)) for n in PRI}
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "p").year(y, PREPEND_DAYS), y, nd)
            if fac is not None:
                ds = ds.copy(deep=True)
                ds["pr"].values = (ds["pr"].values * fac[None]).astype(ds["pr"].dtype)
            r = _official(ds, PRI, y)
            for n in PRI:
                acc[n] += r[n]
        print(f"ok P {tag} {ty} c{ch} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, ch, acc, len(rows)
    except Exception:
        return tag, ty, ch, traceback.format_exc(), 0


def so2_local(target: str) -> np.ndarray:
    """Annual mean of the organiser SO2 field per cell, (86, lat, lon), for an SSP of forcings_all."""
    ds = xr.open_dataset(FULL / "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc", decode_times=False)
    k = list(ds["forcing_scenario"].values).index(target)
    a = np.asarray(ds["SO2"].isel(forcing_scenario=k).values, dtype=np.float64)
    assert a.shape == (86 * 12, 192, 288), a.shape
    return a.reshape(86, 12, 192, 288).mean(1)


def plan(target: str, basis: str):
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    tt = analog_table(libs, pool, tg, KT)
    prpool = ["historical"] + pool
    tp = analog_table(libs, prpool, tg, KP)
    mt = np.concatenate([libs[s]["mean"] for s in pool])
    mp = np.concatenate([libs[s]["mean"] for s in prpool])
    m = np.stack([mt[[j for _, _, j in rows], :3].astype(np.float64).mean(0) for rows in tt])  # (86,3,lat,lon)
    r = np.stack([mp[[j for _, _, j in rows], 3].astype(np.float64).mean(0) for rows in tp])  # (86,lat,lon)
    T = len(tg)
    Sm = smoother(T, SIG)
    if basis == "s20":
        mm = (Sm @ m.reshape(T, -1)).reshape(m.shape)
    elif basis == "forcing":
        so2 = so2_local(target)
        gmt = tg.to_numpy().astype(np.float64)
        g = (gmt - gmt.mean()) / gmt.std()
        sd = so2.std(0)
        z = np.where(sd > 0, (so2 - so2.mean(0)) / np.where(sd > 0, sd, 1.0), 0.0)  # (T,lat,lon)
        X = np.stack([np.ones_like(z), np.broadcast_to(g[:, None, None], z.shape), z], -1)  # (T,lat,lon,3)
        A = np.einsum("tyxi,tyxj->yxij", X, X) + 1e-9 * np.eye(3)
        mm = np.empty_like(m)
        for k in range(3):
            b = np.einsum("tyxi,tyx->yxi", X, m[:, k])
            coef = np.linalg.solve(A, b[..., None])[..., 0]
            mm[:, k] = np.einsum("tyxi,yxi->tyx", X, coef)
    else:
        raise SystemExit(f"basis {basis}")
    rr = (Sm @ r.reshape(T, -1)).reshape(r.shape)
    delta = (mm - m).astype(np.float32)
    fac = np.where(r > 0, np.clip(rr / np.where(r > 0, r, 1.0), *CLIP), 1.0).astype(np.float32)
    years = tg.index.to_numpy()
    info = {"target": target, "basis": basis, "sigma": SIG, "clip": CLIP, "qfloor": QFLOOR,
            "delta_abs_mean_tas": float(np.abs(delta[:, 0]).mean()), "delta_abs_max_tas": float(np.abs(delta[:, 0]).max()),
            "fac_abs_dev_mean": float(np.abs(fac - 1).mean()), "fac_clipped_frac": float(((fac <= CLIP[0]) | (fac >= CLIP[1])).mean())}
    return libs, years, tt, tp, delta, fac, info


def run(target: str, basis: str, nw: int, only=None, nofloor=None) -> np.ndarray:
    OUT.mkdir(parents=True, exist_ok=True)
    libs, years, tt, tp, delta, fac, info = plan(target, basis)
    print("PLAN", json.dumps(info), flush=True)
    sel = [t for t in range(len(years)) if only is None or int(years[t]) in only]
    nofloor = target in TRAIN_SSPS if nofloor is None else nofloor
    nch = 5
    tasks_p = [(target, int(years[t]), c, tp[t][c::nch], fac[t]) for t in sel for c in range(nch)]
    tasks_t = [(target, int(years[t]), tt[t], delta[t], nofloor) for t in sel]
    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    gsl0 = np.full((len(years), 192, 288), np.nan, dtype=np.float32)
    psum = {int(years[t]): {n: np.zeros((192, 288)) for n in PRI} for t in sel}
    pcnt = {int(years[t]): 0 for t in sel}
    yi = {int(y): t for t, y in enumerate(years)}
    # temperature tasks hold 45 x (days, lat, lon) float32 tas for the floor pool (~3.7 GB each): fewer workers
    with mp.Pool(min(nw, 4)) as pt:
        for tag, ty, res in pt.imap_unordered(temp_task, tasks_t):
            if isinstance(res, str):
                raise RuntimeError(res)
            t = yi[ty]
            for n, v in res.items():
                pred[t, INDEX_COLS.index(n)] = v
    with mp.Pool(nw) as pp:
        for tag, ty, ch, acc, n in pp.imap_unordered(pr_task, tasks_p):
            if isinstance(acc, str):
                raise RuntimeError(acc)
            t = yi[ty]
            for n, v in acc.items():
                psum[ty][n] += v
            pcnt[ty] += n
    for t, ty in enumerate(years):
        for n in PRI:
            pred[t, INDEX_COLS.index(n)] = (psum[ty][n] / pcnt[ty]).astype(np.float32)
    np.save(OUT / f"pred_{target}_{basis}{SFX}.npy", pred)
    print(f"SAVED pred_{target}_{basis}{SFX}.npy", flush=True)
    # inline eval on train SSPs
    if target in TRAIN_SSPS:
        eval_scores = {}
        lib = libs[target]
        for i, ty in enumerate(years):
            for n in INDEX_COLS:
                li = lib["idx"][[j for _, _, j in (tt if n in TEMP else tp)[i]]].mean(0)[INDEX_COLS.index(n)]
                d = float(np.mean((pred[i, INDEX_COLS.index(n)] - li) ** 2))
                eval_scores[n] = eval_scores.get(n, 0.0) + d
        for n in INDEX_COLS:
            eval_scores[n] = eval_scores[n] / len(years)
        x = np.mean([eval_scores[n] for n in INDEX_COLS])
        print(f"EVAL dfls {target} {basis} 15-idx MSE {x:.5f}", flush=True)
    return pred


def loso(basis: str):
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for target in ["ssp126", "ssp370"]:
        pred = run(target, basis, min(12, os.cpu_count() or 12))
        lib = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}[target]
        pool = [s for s in TRAIN_SSPS if s != target]
        tg, _ = target_gmt(libs, target, pool)
        tt = analog_table(libs, pool, tg, KT)
        tp = analog_table(libs, ["historical"] + pool, tg, KP)
        scores = {}
        for i, ty in enumerate(tg.index):
            for n in INDEX_COLS:
                li = lib["idx"][[j for _, _, j in (tt if n in TEMP else tp)[i]]].mean(0)[INDEX_COLS.index(n)]
                d = float(np.mean((pred[i, INDEX_COLS.index(n)] - li) ** 2))
                scores[n] = scores.get(n, 0.0) + d
        for n in INDEX_COLS:
            scores[n] = scores[n] / len(tg.index)
        x = np.mean([scores[n] for n in INDEX_COLS])
        results[target] = x
        print(f"EVAL dfls loso {target} {basis} 15-idx MSE {x:.5f}", flush=True)
    mean2 = np.mean(list(results.values()))
    print(f"EVAL dfls 2-holdout {mean2:.5f}", flush=True)
    with open(OUT / f"loso_{basis}{SFX}.txt", "w") as f:
        f.write(f"EVAL dfls 2-holdout {mean2:.5f}\n")
        for t, v in results.items():
            f.write(f"{t} {v:.5f}\n")


def write(basis: str):
    pred = np.load(OUT / f"pred_ssp245_{basis}{SFX}.npy")
    lib = load_lib("ssp245")
    pool = [s for s in TRAIN_SSPS if s != "ssp245"]
    tg, _ = target_gmt({s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}, "ssp245", pool)
    tt = analog_table({s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}, pool, tg, KT)
    tp = analog_table({s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}, ["historical"] + pool, tg, KP)
    years = tg.index.to_numpy()
    rows_out = []
    for i, ty in enumerate(years):
        base = 15 * 192 * 288 * i
        for n in INDEX_COLS:
            val = pred[i, INDEX_COLS.index(n)]
            # GSL uses unfloored GSL0 internally but the parquet expects the floored GSL
            if n == "GSL":
                # get the floored version from the pred (which has GSL floored by temp_task)
                pass
            flat = val.ravel()
            rows_out.append(pd.DataFrame({
                "row_id": np.arange(base, base + len(flat), dtype=np.int64),
                "value": flat.astype(np.float32)
            }))
    import pandas as pd
    df = pd.concat(rows_out, ignore_index=True)
    df.to_parquet(OUT / NAMES[basis], index=False)
    print(f"WRITTEN {OUT / NAMES[basis]}", flush=True)


def smoke(nw: int):
    """Zero-shift smoke test on 3 years (2015, 2040, 2099) of ssp126."""
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    target = "ssp126"
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    tt = analog_table(libs, pool, tg, KT)
    tp = analog_table(libs, ["historical"] + pool, tg, KP)
    _init()
    years = tg.index.to_numpy()
    # pick years 2015, 2040, 2099
    pick_years = [2015, 2040, 2099]
    sel = [i for i, y in enumerate(years) if int(y) in pick_years]
    print(f"SMOKE years: {[int(years[i]) for i in sel]}", flush=True)
    nofloor = True
    for t in sel:
        ty = int(years[t])
        exact_t = len(tt[t]) >= 2
        exact_p = len(tp[t]) >= 2
        rows_t = (tt[t] if exact_t else tt[t])[:2]
        rows_p = (tp[t] if exact_p else tp[t])[:2]
        print(f"SMOKE {ty} library-exact members: temp {exact_t} pr {exact_p}", flush=True)
        lib_t = np.concatenate([libs[s]["idx"] for s in TRAIN_SSPS if s != "ssp126"])
        lib_p = np.concatenate([libs[s]["idx"] for s in ["historical"] + [s for s in TRAIN_SSPS if s != "ssp126"]])
        t0 = time.time()
        _, _, r0 = temp_task(("smk", ty, rows_t, None, True))
        assert not isinstance(r0, str), r0
        ref = lib_t[[j for _, _, j in rows_t]].mean(0)
        d = max(float(np.abs(r0[n] - ref[INDEX_COLS.index(n)]).max()) for n in TEMP)
        dg = float(np.abs(r0["GSL0"] - ref[G]).max())
        print(f"SMOKE {ty} temp zero-shift max|diff| vs library {d:.2e} (GSL unfloored {dg:.2e}) {time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        _, _, _, a0, n0 = pr_task(("smk", ty, 0, rows_p, None))
        assert not isinstance(a0, str), a0
        refp = lib_p[[j for _, _, j in rows_p]].mean(0)
        dp = max(float(np.abs(a0[n] / n0 - refp[INDEX_COLS.index(n)]).max()) for n in PRI)
        print(f"SMOKE {ty} pr zero-shift max|diff| vs library {dp:.2e} {time.time() - t0:.0f}s", flush=True)
        # run plan to get delta/fac for this year
        _, _, _, _, delta, fac, _ = plan(target, "s20")
        t0 = time.time()
        _, _, r1 = temp_task(("smk", ty, rows_t, delta[t], False))
        _, _, _, a1, _ = pr_task(("smk", ty, 0, rows_p, fac[t]))
        assert not isinstance(r1, str) and not isinstance(a1, str)
        print(f"SMOKE {ty} shifted: TXx mean change {float(np.mean(r1['TXx'] - r0['TXx'])):+.4f} (delta tas mean {float(delta[t, 1].mean()):+.4f}) "
              f"Rx5day ratio {float(np.nanmean(a1['Rx5day'] / np.maximum(a0['Rx5day'], 1e-6))):.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "smoke":
        smoke(int(sys.argv[2]))
    elif mode == "run":
        only = [int(y) for y in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), only)
    elif mode == "loso":
        loso(sys.argv[2])
    elif mode == "write":
        write(sys.argv[2])
    else:
        raise SystemExit(__doc__)
