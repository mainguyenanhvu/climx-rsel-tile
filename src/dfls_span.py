"""DFLS-SPAN / DFLS-RA (fable KB+BT round 2026-12-01; copy of dfls.py, which stays untouched).

Two switches on the DFLS daily-field level path of the R1 lineage (temperature variables only):
  DFLS_LEVEL  = s20   target level L~_t = S20 @ (level of the 45-member R1 pool)        (graded DFLS20R1)
              = span  L~_t = sum_s c_s L_s(t) + (1 - sum c) B + P * Gres(t): calendar-synchronous
                      constant-coefficient span of the pool scenarios' own sigma-20 levels L_s (continuous
                      hist+SSP record); c = least squares of the target's emulated GHG and SO2 response
                      components (K) on those of the pool scenarios (organiser forcings, R1 emulator beta);
                      Gres = emulated GMT of the forcing residual; P = per-cell slope of L_s on smoothed GMT;
                      B = historical 1995-2014 mean level.
  DFLS_ANCHOR = pool    every member of target year t gets L~_t - (member-mean level of year t)
              = member  member i (scenario s_i, year y_i) gets L~_t - L_{s_i}(y_i) - abar_t, abar_t = member
                        mean of (annual mean_i - L_{s_i}(y_i)); every member carries the target level itself
  DFLS_KT     = number of GMT-nearest temperature members (45 = R1).
  DFLS_GMT    = emu   members are the GMT-nearest pool years of the R1 emulator trajectory (graded)
              = span  of the span trajectory sum_s c_s G_s(t) + [emu(target) - sum_s c_s emu(s)](t), G_s the
                      sigma-20 simulated GMT of pool scenario s (leave-one-scenario-out GMT RMSE against the
                      sigma-20 truth: ssp370 0.032 K vs emulator 0.064 K, ssp585 0.033 K vs 0.111 K).
LEVEL=s20 ANCHOR=pool KT=45 is DFLS20R1 exactly (mode `check` asserts max|d| = 0 on two years).
The 6 pr columns are copied from the DFLS20R1 prediction of the same target (pr path unchanged).
The official indices are computed per member on the shifted daily fields; the prediction is the unweighted
member mean. No operation touches a computed index map except that mean.

Usage:
  python dfls_span.py check <nw>            identity vs pred_ssp245_s20.npy, years 2050 and 2100
  python dfls_span.py run <target> <nw> [y1,y2,..]
  python dfls_span.py loso                  2-holdout read-out against DFLS s20
  python dfls_span.py write                 ssp245 pred -> parquet
"""
from __future__ import annotations

import inspect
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
from analog import TRAIN_SSPS, gmt_series, load_lib, target_gmt
import ebm_gmt
import gmt_model as GM
from common import FULL, INDEX_COLS, I, OfficialIndexer, open_daily
from index_lib import PREPEND_DAYS
from taxis import FULL_DAYS, LAST_YEAR, analog_table, fit_axis
import scoring as S

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsmooth_lib import smoother  # noqa: E402

OUT = Path(os.environ.get("CLIMX_DFLS_OUT", os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/dfls"))  # env: second host (a host without the default data root)
DER = Path(os.environ.get("CLIMX_DER", os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived"))
KT, KP, CLIP = 45, 135, (0.5, 2.0)
SIG = 20.0
LEVEL = os.environ.get("DFLS_LEVEL", "s20")
ANCHOR = os.environ.get("DFLS_ANCHOR", "pool")
KTM = int(os.environ.get("DFLS_KT", 45))
assert LEVEL in ("s20", "span") and ANCHOR in ("pool", "member")
GMT = os.environ.get("DFLS_GMT", "emu")  # emu = R1 emulator (graded); span = span GMT selects the members
assert GMT in ("emu", "span", "ebm")
STEM = f"{LEVEL}_{ANCHOR}{KTM}" + ("_gspan" if GMT == "span" else ("_ebm" if GMT == "ebm" else ""))
LEVDIR = OUT / "span_levels"
QFLOOR = float(json.loads((DER / "gslfloor" / "pick.json").read_text())["q_build"])
TEMP = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "CSDI"]
PRI = ["Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII"]
TVARS = ["tas", "tasmax", "tasmin"]
G = INDEX_COLS.index("GSL")
NAME = {"span_pool45": "climx_dflsspan_r1.parquet"}.get(STEM, f"climx_dfls_{STEM}_r1.parquet")
NW_TEMP = int(os.environ.get("DFLS_NWT", 8))  # ~7 GB per worker at 45 members, ~16 GB at 135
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


def _lev(scen: str) -> np.ndarray:
    """Sigma-20 level of a pool scenario, (86, 3, lat, lon) float64, memory-mapped per worker."""
    key = ("lev", scen)
    if key not in _ST["src"]:
        _ST["src"][key] = np.load(LEVDIR / f"level_{scen}.npy", mmap_mode="r")
    return _ST["src"][key]


def _official(ds: xr.Dataset, names: list[str], year: int) -> dict[str, np.ndarray]:
    """Official index functions (annualised exactly as common.OfficialIndexer.compute) for `year`."""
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
    """(tag, ty, rows, base (3,lat,lon) float64 or None, member-anchor flag, nofloor) -> (tag, ty, {name: member-mean map})."""
    tag, ty, rows, base, manch, nofloor = task
    try:
        t0 = time.time()
        nd = _nd(ty)
        acc = {n: np.zeros((192, 288)) for n in TEMP + ["GSL0"]}
        tas_keep, ys0, mon0 = [], None, None
        for scen, y, _ in rows:
            ds = fit_axis(_src(scen, "t").year(y, PREPEND_DAYS), y, nd)
            if base is not None:
                delta = (base - _lev(scen)[y - 2015] if manch else base).astype(np.float32)
                ds = ds.copy(deep=True)
                for k, v in enumerate(TVARS):
                    ds[v].values = (ds[v].values + delta[k][None]).astype(ds[v].dtype)
            r = _official(ds, TEMP, y)
            for n in TEMP:
                acc[n] += r[n]
            if nofloor:
                acc["GSL0"] += _official(ds[["tas"]], ["GSL"], y)["GSL"]
            da = ds["tas"]
            ys = np.nonzero(da["time"].dt.year.values == y)[0]
            assert len(ys) == nd
            mon = da["time"].dt.month.values[ys]
            if mon0 is None:
                mon0 = mon
            assert np.array_equal(mon, mon0), "month layout differs across templates"
            tas_keep.append((da, ys, y))
        floor = np.empty((12, 192, 288), dtype=np.float32)
        for m in range(1, 13):
            dm = np.nonzero(mon0 == m)[0]
            pool = np.concatenate([da.values[ys[dm]] for da, ys, _ in tas_keep], axis=0)
            floor[m - 1] = np.quantile(pool, QFLOOR, axis=0).astype(np.float32)
            del pool
        gsl = np.zeros((192, 288))
        for da, ys, y in tas_keep:
            v = da.values.copy()
            v[ys] = np.maximum(v[ys], floor[mon0 - 1])
            gsl += _official(xr.Dataset({"tas": da.copy(data=v)}), ["GSL"], y)["GSL"]
        n = len(rows)
        res = {k: (a / n).astype(np.float32) for k, a in acc.items() if k != "GSL0" or nofloor}
        res["GSL"] = (gsl / n).astype(np.float32)
        print(f"ok T {tag} {ty} n={n} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def scen_levels(libs: dict, scens: list[str]) -> tuple[dict, dict, np.ndarray, float]:
    """L_s (86,3,lat,lon) and smoothed GMT (86,) of each scenario on the continuous hist+SSP record; hist base."""
    hm = libs["historical"]["mean"][:, :3].astype(np.float64)
    hg = libs["historical"]["gmt"].astype(np.float64)
    nh = len(hm)
    Sa = smoother(nh + 86, SIG)[-86:]
    L, Gs = {}, {}
    for s in scens:
        rec = np.concatenate([hm, libs[s]["mean"][:, :3].astype(np.float64)])
        L[s] = (Sa @ rec.reshape(nh + 86, -1)).reshape((86,) + rec.shape[1:])
        Gs[s] = Sa @ np.concatenate([hg, libs[s]["gmt"].astype(np.float64)])
    hy = libs["historical"]["years"]
    sel = (hy >= 1995) & (hy <= 2014)
    return L, Gs, hm[sel].mean(0), float(hg[sel].mean())


def span_level(libs: dict, target: str, pool: list[str], L: dict, Gs: dict, B: np.ndarray, GB: float):
    """Span level of `target` (86,3,lat,lon) from pool scenarios only, plus its info dict."""
    df = GM.load_forcings()
    gm = gmt_series({k: libs[k] for k in ["historical"] + pool})
    taus, _ = GM.select_taus(df, gm, pool)
    assert not isinstance(taus[0], str), taus
    beta = GM.fit(df, gm, pool, taus)
    h = df[df.scen == "historical"].sort_values("year")
    z = np.zeros(len(h))

    def comp(s):  # emulated response (K) of the 2015-2100 forcing of scenario s alone: GHG part, SO2 part
        d = df[df.scen == s].sort_values("year")
        assert len(d) == 86, (s, len(d))
        f = np.concatenate([z, d["erf_ghg"].to_numpy()])
        so2 = np.concatenate([z, d["SO2_glob"].to_numpy() / 1e9])
        a = beta[0] * GM._conv(f, taus[0])[-86:] + beta[1] * GM._conv(f, taus[1])[-86:]
        return a, beta[2] * GM._conv(so2, taus[0])[-86:]

    at, bt = comp(target)
    X = np.stack([np.concatenate(comp(s)) for s in pool], 1)
    y = np.concatenate([at, bt])
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    relres = float(np.sqrt(((X @ c - y) ** 2).mean() / (y ** 2).mean()))
    emu = {s: GM.predict(df, s, beta, taus).to_numpy() for s in pool + [target]}
    gres = emu[target] - sum(ci * emu[s] for ci, s in zip(c, pool)) - (1 - c.sum()) * GB
    g = np.concatenate([Gs[s] for s in pool])
    Lp = np.concatenate([L[s] for s in pool])
    gc = g - g.mean()
    P = np.einsum("t,tkyx->kyx", gc, Lp - Lp.mean(0)) / float(gc @ gc)  # (3,lat,lon) K per K
    Lt = sum(ci * L[s] for ci, s in zip(c, pool)) + (1 - c.sum()) * B[None] + gres[:, None, None, None] * P[None]
    gspan = sum(ci * Gs[s] for ci, s in zip(c, pool)) + (1 - c.sum()) * GB + gres
    info = {"span_c": {s: float(ci) for s, ci in zip(pool, c)}, "span_relres": relres, "taus": [float(t) for t in taus],
            "gres_rms": float(np.sqrt((gres ** 2).mean())), "gres_2100": float(gres[-1]),
            "gmt_span_minus_emu_rms": float(np.sqrt(((gspan - emu[target]) ** 2).mean())),
            "gmt_span_minus_emu_2060": float((gspan - emu[target])[45]), "gmt_span_minus_emu_2100": float((gspan - emu[target])[-1]),
            "pattern_tas_land_mean": float(P[0][S.MASK >= 0].mean())}
    return Lt, info, gspan


def plan(target: str):
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    L, Gs, B, GB = scen_levels(libs, pool)
    Lspan, si, gspan = span_level(libs, target, pool, L, Gs, B, GB)
    info = {"target": target, "level": LEVEL, "anchor": ANCHOR, "kt": KTM, "gmt": GMT, "sigma": SIG, "qfloor": QFLOOR}
    if GMT == "span":
        info.update(si)
        tg = tg.copy()
        tg[:] = gspan
    elif GMT == "ebm":
        # Load EBM-GMT trajectory for ssp245
        ebm_tg, ebm_info = ebm_gmt.get_emu_gmt_trajectory()
        info.update(ebm_info)
        tg = tg.copy()
        tg[:] = ebm_tg.values
    tt = analog_table(libs, pool, tg, KT)
    mt = np.concatenate([libs[s]["mean"] for s in pool])
    m = np.stack([mt[[j for _, _, j in rows], :3].astype(np.float64).mean(0) for rows in tt])  # (86,3,lat,lon)
    T = len(tg)
    mm = (smoother(T, SIG) @ m.reshape(T, -1)).reshape(m.shape)  # DFLS20R1 level
    if LEVEL == "span":
        Lt = Lspan
        info.update(si)
        land = S.MASK >= 0
        d = Lt - mm
        info.update(span_minus_s20_rms_land=[float(np.sqrt((d[:, k][:, land] ** 2).mean())) for k in range(3)],
                    span_minus_s20_2055_2064_land=[float(d[40:50, k][:, land].mean()) for k in range(3)],
                    span_minus_s20_2091_2100_land=[float(d[76:, k][:, land].mean()) for k in range(3)])
    else:
        Lt = mm
    ttm = tt if KTM == KT else analog_table(libs, pool, tg, KTM)
    if ANCHOR == "member":
        LEVDIR.mkdir(parents=True, exist_ok=True)
        for s in pool:
            f = LEVDIR / f"level_{s}.npy"
            if not f.exists():
                tmp = LEVDIR / f".level_{s}.{os.getpid()}.npy"
                np.save(tmp, L[s])
                os.replace(tmp, f)
            else:
                assert np.allclose(np.load(f, mmap_mode="r")[::17], L[s][::17]), f"stale level file {f}"
        off = np.cumsum([0] + [86] * len(pool))
        Lstack = np.concatenate([L[s] for s in pool])  # same order and positions as mt
        assert Lstack.shape[0] == mt.shape[0] == off[-1]
        base = np.empty_like(Lt)
        for t, rows in enumerate(ttm):
            jj = [j for _, _, j in rows]
            base[t] = Lt[t] - (mt[jj, :3].astype(np.float64) - Lstack[jj]).mean(0)
        info["abar_abs_mean_tas"] = float(np.abs(Lt - base)[:, 0].mean())
        for t in (0, 43, 85):  # member-mean level after the per-member shift must equal the target level
            jj = [j for _, _, j in ttm[t]]
            rec = (mt[jj, :3].astype(np.float64) + base[t][None] - Lstack[jj]).mean(0)
            assert float(np.abs(rec - Lt[t]).max()) < 1e-6, (t, float(np.abs(rec - Lt[t]).max()))
        info["member_shift_abs_mean_tas"] = float(np.mean([np.abs(base[t][0][None] - Lstack[[j for _, _, j in ttm[t]], 0]).mean() for t in (0, 43, 85)]))
    else:
        mk = m if KTM == KT else np.stack([mt[[j for _, _, j in rows], :3].astype(np.float64).mean(0) for rows in ttm])
        base = Lt - mk
        info["delta_abs_mean_tas"] = float(np.abs(base[:, 0]).mean())
        info["delta_abs_max_tas"] = float(np.abs(base[:, 0]).max())
    years = tg.index.to_numpy()
    return libs, years, ttm, base, info


def run(target: str, nw: int, only=None, nofloor=None) -> np.ndarray:
    OUT.mkdir(parents=True, exist_ok=True)
    ref = np.load(OUT / f"pred_{target}_s20.npy")  # DFLS20R1 prediction of the same target: pr columns + read-out
    libs, years, tt, base, info = plan(target)
    print("PLAN", json.dumps(info), flush=True)
    sel = [t for t in range(len(years)) if only is None or int(years[t]) in only]
    nofloor = False if nofloor is None else nofloor
    pool_anchor_f32 = ANCHOR == "pool"
    tasks_t = [(target, int(years[t]), tt[t], base[t].astype(np.float32) if pool_anchor_f32 else base[t], ANCHOR == "member", nofloor)
               for t in sel]
    pred = np.full((len(years), 15, 192, 288), np.nan, dtype=np.float32)
    yi = {int(y): t for t, y in enumerate(years)}
    with mp.get_context("spawn").Pool(min(nw, NW_TEMP), initializer=_init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task, tasks_t):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    if only is not None:
        return pred[sel]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, 192, 288)
    np.save(OUT / f"pred_{target}_{STEM}.npy", pred)
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        pi, p0 = S.per_index_scores(gt, pred), S.per_index_scores(gt, ref)
        info.update(new=pi, s20=p0, new_mean=float(np.nanmean(list(pi.values()))), s20_mean=float(np.nanmean(list(p0.values()))))
        print("EVAL %s %s s20 %.5f new %.5f" % (target, STEM, info["s20_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{p0[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
    (OUT / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1))
    print("wrote", OUT / f"pred_{target}_{STEM}.npy", flush=True)
    return pred


def loso() -> None:
    a = [json.loads((OUT / f"info_{t}_{STEM}.json").read_text()) for t in ("ssp126", "ssp370")]
    x, r = np.mean([i["new_mean"] for i in a]), np.mean([i["s20_mean"] for i in a])
    lines = [f"EVAL {STEM} 2-holdout {x:.5f} (DFLS s20 {r:.5f}; 126 {a[0]['new_mean']:.5f} vs {a[0]['s20_mean']:.5f}; "
             f"370 {a[1]['new_mean']:.5f} vs {a[1]['s20_mean']:.5f})"]
    for c in INDEX_COLS:
        lines.append(f"EVAL-IDX {c} s20 {np.mean([i['s20'][c] for i in a]):.5f} new {np.mean([i['new'][c] for i in a]):.5f}")
    lines.append(f"READ-OUT (no gate): 2-holdout mean15 {x:.5f} vs DFLS s20 {r:.5f} ({x - r:+.5f}); ssp370 fold {a[1]['new_mean'] - a[1]['s20_mean']:+.5f}")
    txt = "\n".join(lines)
    print(txt, flush=True)
    (OUT / f"loso_{STEM}.txt").write_text(txt + "\n")


def write() -> None:
    import hashlib
    import pandas as pd
    arr = np.load(OUT / f"pred_ssp245_{STEM}.npy")
    ref = np.load(OUT / "pred_ssp245_s20.npy")
    assert arr.shape == (86, 15, 192, 288) and np.isfinite(arr).all()
    land = S.MASK >= 0
    for k, c in enumerate(INDEX_COLS):
        d = np.abs(arr[:, k] - ref[:, k])[:, land]
        print(f"DIFF-vs-DFLS20R1 {c} land mean|d| {float(d.mean()):.5f} max {float(d.max()):.4f}", flush=True)
        assert (c in PRI) == (float(d.max()) == 0.0), f"{c}: pr columns must equal DFLS20R1, others must differ"
    df = S.to_frame(arr)
    sample = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "kaggle" / "sample_submission.parquet")
    assert list(df.columns) == list(sample.columns) and len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    out = OUT / NAME
    df.to_parquet(out, index=False)
    print(f"WROTE {out} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()[:12]} md5 {hashlib.md5(out.read_bytes()).hexdigest()[:8]}", flush=True)


def check(nw: int) -> None:
    """LEVEL=s20 ANCHOR=pool KT=45 must reproduce the graded DFLS20R1 prediction on the 9 temperature columns."""
    assert STEM == "s20_pool45", STEM
    ref = np.load(OUT / "pred_ssp245_s20.npy")
    yrs = [2050, 2100]
    got = run("ssp245", nw, only=yrs)
    cols = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
    ad = np.abs(got[:, cols] - ref[[y - 2015 for y in yrs]][:, cols])
    d, dm = float(ad.max()), float(ad.mean())
    tol = float(os.environ.get("DFLS_CHECK_TOL", 0))  # 0 on the host that built the reference; a second host may differ in the last bit of a BLAS product
    print(f"CHECK s20_pool45 ssp245 {yrs} 9 temperature columns max|d| vs pred_ssp245_s20.npy {d:.3e} mean|d| {dm:.3e} tol {tol:g}", flush=True)
    if d > tol or (tol > 0 and dm > 1e-5):
        raise SystemExit(3)
    print("CHECK PASS", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        check(int(sys.argv[2]))
    elif mode == "plan":
        print("PLAN", json.dumps(plan(sys.argv[2])[-1]), flush=True)
    elif mode == "run":
        only = [int(y) for y in sys.argv[4].split(",")] if len(sys.argv) > 4 else None
        run(sys.argv[2], int(sys.argv[3]), only)
    elif mode == "loso":
        loso()
    elif mode == "write":
        write()
    else:
        raise SystemExit(__doc__)
