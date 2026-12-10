"""DFLS-SWEN: Scenario-Weighted Member Ensemble for DFLS-GSPAN.

Extends DFLS-GSPAN member selection: weights member index maps in the K=45 ensemble
by radiative forcing proximity w_i ~ exp(-gamma * |F_src(y_i) - F_tgt(t)|^2).

Usage:
  python dfls_swen.py check <nw>            smoke test on 2050 and 2100
  python dfls_swen.py run <target> <nw>     full 86-year run
  python dfls_swen.py write                 write out/climx_dfls_swen_r1.parquet
"""
from __future__ import annotations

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
from dfls_span import (
    _init, _nd, _official, _src, _lev, plan, STEM, OUT, DER, TEMP, PRI, TVARS,
    INDEX_COLS, QFLOOR, NW_TEMP, LEVEL, ANCHOR, KTM, GMT, SIG
)
from taxis import fit_axis
from index_lib import PREPEND_DAYS
import gmt_model as GM
import scoring as S
from common import I

gamma = float(os.environ.get("DFLS_SWEN_GAMMA", 2.0))
df_forcing = GM.load_forcings()


def get_erf(scen: str, year: int) -> float:
    sel = df_forcing[(df_forcing.scen == scen) & (df_forcing.year == year)]
    if len(sel) == 0:
        return 0.0
    return float(sel["erf_ghg"].values[0])


def compute_year_weights(target_scen: str, target_year: int, rows: list) -> np.ndarray:
    e_tgt = get_erf(target_scen, target_year)
    dists = []
    for scen, y, _ in rows:
        e_src = get_erf(scen, y)
        dists.append(abs(e_src - e_tgt))
    dists = np.array(dists, dtype=np.float64)
    w = np.exp(-gamma * dists)
    w_sum = w.sum()
    if w_sum > 0:
        w /= w_sum
    else:
        w = np.full_like(w, 1.0 / len(w))
    return w


def temp_task_swen(task):
    """(tag, ty, rows, weights, base, manch, nofloor) -> (tag, ty, {name: weighted member-mean map})."""
    tag, ty, rows, weights, base, manch, nofloor = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288), dtype=np.float64) for n in TEMP + ["GSL0"]}
        tas_keep, ys0, mon0 = [], None, None
        for i, (scen, y, _) in enumerate(rows):
            w = float(weights[i])
            ds = fit_axis(_src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            if base is not None:
                delta = (base - _lev(scen)[y - 2015] if manch else base).astype(np.float32)
                ds = ds.copy(deep=True)
                for k, v in enumerate(TVARS):
                    ds[v].values = (ds[v].values + delta[k][None]).astype(ds[v].dtype)
            r = _official(ds, TEMP, y)
            for n in TEMP:
                acc[n] += w * r[n]
            if nofloor:
                acc["GSL0"] += w * _official(ds[["tas"]], ["GSL"], y)["GSL"]
            da = ds["tas"]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]
            assert len(ys) == nd
            mon = da["time"].dt.month.values[ys]
            if mon0 is None:
                mon0 = mon
            assert np.array_equal(mon, mon0), "month layout differs across templates"
            tas_keep.append((da, ys, y, w))
        floor = np.empty((12, 192, 288), dtype=np.float32)
        for m in range(1, 13):
            dm = np.nonzero(mon0 == m)[0]
            pool = np.concatenate([da.values[ys[dm]] for da, ys, _, _ in tas_keep], axis=0)
            floor[m - 1] = np.quantile(pool, QFLOOR, axis=0).astype(np.float32)
            del pool
        gsl = np.zeros((192, 288), dtype=np.float64)
        for da, ys, y, w in tas_keep:
            v = da.values.copy()
            v[ys] = np.maximum(v[ys], floor[mon0 - 1])
            gsl += w * _official(xr.Dataset({"tas": da.copy(data=v)}), ["GSL"], y)["GSL"]
        res = {k: a.astype(np.float32) for k, a in acc.items() if k != "GSL0" or nofloor}
        res["GSL"] = gsl.astype(np.float32)
        print(f"ok T {tag} {ty} n={len(rows)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def run_swen(target: str, nw: int, only=None, nofloor=None) -> np.ndarray:
    OUT.mkdir(parents=True, exist_ok=True)
    ref = np.load(OUT / f"pred_{target}_s20.npy")
    libs, years, tt, base, info = plan(target)
    info["swen_gamma"] = gamma
    print("PLAN SWEN", json.dumps(info), flush=True)
    sel = [t for t in range(len(years)) if only is None or int(years[t]) in only]
    nofloor = False if nofloor is None else nofloor
    pool_anchor_f32 = ANCHOR == "pool"
    tasks_t = []
    for t in sel:
        ty = int(years[t])
        rows = tt[t]
        weights = compute_year_weights(target, ty, rows)
        b = base[t].astype(np.float32) if pool_anchor_f32 else base[t]
        tasks_t.append((target, ty, rows, weights, b, ANCHOR == "member", nofloor))

    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    yi = {int(y): t for t, y in enumerate(years)}
    with mp.get_context("spawn").Pool(min(nw, NW_TEMP), initializer=_init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task_swen, tasks_t):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    if only is not None:
        return pred[sel]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{STEM}_swen.npy", pred)
    if target in ("ssp126", "ssp245", "ssp370"):
        gt = libs[target]["idx"]
        pi, p0 = S.per_index_scores(gt, pred), S.per_index_scores(gt, ref)
        info.update(new=pi, s20=p0, new_mean=float(np.nanmean(list(pi.values()))), s20_mean=float(np.nanmean(list(p0.values()))))
        print("EVAL %s %s_swen s20 %.5f new %.5f" % (target, STEM, info["s20_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{p0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
    (OUT / f"info_{target}_{STEM}_swen.json").write_text(json.dumps(info, indent=1))
    print("wrote", OUT / f"pred_{target}_{STEM}_swen.npy", flush=True)
    return pred


def write_parquet(target: str = "ssp245") -> Path:
    npy_path = OUT / f"pred_{target}_{STEM}_swen.npy"
    if not npy_path.exists():
        raise FileNotFoundError(f"{npy_path} does not exist. Run run_swen first.")
    arr = np.load(npy_path)
    out_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/out")
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "climx_dfls_swen_r1.parquet"
    df = S.to_frame(arr)
    df.to_parquet(parquet_path, index=False)
    print(f"WROTE {parquet_path}", flush=True)
    return parquet_path


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    if mode == "check":
        res = run_swen("ssp245", nw, only=[2050, 2100])
        print("check res shape:", res.shape, "finite:", np.isfinite(res).all())
    elif mode == "run":
        target = sys.argv[3] if len(sys.argv) > 3 else "ssp245"
        run_swen(target, nw)
    elif mode == "write":
        write_parquet("ssp245")


if __name__ == "__main__":
    main()
