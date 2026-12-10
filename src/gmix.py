"""GM1 gmix: SSP2-4.5 forced-state trajectory as a calendar-synchronous mixture of the bracketing
training runs' simulated GMT (deep round 20261121, direction gmt-residual-transfer).

The forcing emulator (gmt_model, graded path, same beta/taus as analog.target_gmt) gives E[s][t] for
each training run s and tg_emu[t] for the target. Per year t, a = run with the largest E[s][t] <=
tg_emu[t], b = run with the smallest E[s][t] > tg_emu[t]; w = (E[b]-tg_emu)/(E[b]-E[a]);
tg[t] = w*L[a][t] + (1-w)*L[b][t] with L = 21-yr smoothed simulated GMT (analog.smoothed_gmt).
One-sided years: tg[t] = tg_emu[t] + (L[s][t]-E[s][t]) for the one run on that side.
Everything else is R1 (58640709): taxis K45 SSP-pool members for 15 columns, GSL through the W1
floor (q_build from gslfloor/pick.json, read only), the six pr columns from K135 hist+SSP members.

Usage:
  python gmix.py check              correction stats on ssp245 (light libs; must print rms 0.047-0.048)
  python gmix.py smoke <nw>         identity: tg = tg_emu on 2015/2060/2100 byte-equals gslfloor + splitpr
  python gmix.py test <nw>          full ssp245 build -> derived/gmix/pred_ssp245_gmix.npy
  python gmix.py eval               zero-slot 2-holdout read (index library, 365 axis); gates nothing
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import gmt_model as G
from analog import TRAIN_SSPS, gmt_series, load_lib, smoothed_gmt, target_gmt
from common import DERIVED, INDEX_COLS, LIB, SCEN_YEARS
from gslfloor import G as GSL, _run as gsl_run
from splitpr import PR, days_in
from taxis import FULL_DAYS, LAST_YEAR, _init, analog_table, run_task
import scoring as S

OUT = DERIVED / "gmix"
K45, KPR = 45, 135


def light_lib(scen: str) -> dict:
    years = list(SCEN_YEARS[scen])
    return {"years": np.array(years), "gmt": np.array([float(np.load(LIB / scen / f"{y}.npz")["gmt"]) for y in years])}


def mix_target(libs: dict, target: str, pool: list[str]) -> tuple[pd.Series, pd.Series, pd.Series, dict]:
    """(tg_emu, tg_mix, tg_mean, info); tg_mean = tg_emu + mean over pool runs of (L - E)."""
    df = G.load_forcings()
    gm = gmt_series(libs)
    taus, _ = G.select_taus(df, gm, pool)
    beta = G.fit(df, gm, pool, taus)
    emu = G.predict(df, target, beta, taus)
    ref, _ = target_gmt(libs, target, pool)
    assert np.array_equal(emu.to_numpy(), ref.to_numpy()) and np.array_equal(emu.index, ref.index), "emulator path differs"
    E = {s: G.predict(df, s, beta, taus).loc[emu.index] for s in pool}
    L = {s: pd.Series(smoothed_gmt(libs, s), index=libs[s]["years"]).loc[emu.index] for s in pool}
    mix = emu.copy()
    sides = []
    for t in emu.index:
        g = emu[t]
        lo = [s for s in pool if E[s][t] <= g]
        hi = [s for s in pool if E[s][t] > g]
        if lo and hi:
            a = max(lo, key=lambda s: E[s][t])
            b = min(hi, key=lambda s: E[s][t])
            w = (E[b][t] - g) / (E[b][t] - E[a][t])
            mix[t] = w * L[a][t] + (1 - w) * L[b][t]
            sides.append(f"{a}|{b}")
        else:
            s = max(lo, key=lambda s: E[s][t]) if lo else min(hi, key=lambda s: E[s][t])
            mix[t] = g + (L[s][t] - E[s][t])
            sides.append(s)
    mean = emu + np.mean([L[s] - E[s] for s in pool], axis=0)
    return emu, mix, mean, {"taus": list(taus), "beta": beta.tolist(), "sides": sides}


def replaced(libs, pool, a: pd.Series, b: pd.Series, k: int) -> tuple[int, int]:
    ta, tb = analog_table(libs, pool, a, k), analog_table(libs, pool, b, k)
    per = [len({(s, y) for s, y, _ in x} - {(s, y) for s, y, _ in z}) for x, z in zip(ta, tb)]
    return int(sum(per)), int(sum(p > 0 for p in per))


def check() -> dict:
    libs = {s: light_lib(s) for s in ["historical"] + TRAIN_SSPS}
    emu, mix, _, info = mix_target(libs, "ssp245", TRAIN_SSPS)
    c = (mix - emu).to_numpy()
    n_rep, n_yr = replaced(libs, TRAIN_SSPS, mix, emu, K45)
    rms, mx = float(np.sqrt(np.mean(c ** 2))), float(np.abs(c).max())
    msg = (f"CHECK gmix ssp245: correction rms {rms:.4f} K max {mx:.4f} K; replaced {n_rep} of {len(c) * K45} "
           f"K45 members in {n_yr} of {len(c)} years; taus {info['taus']}")
    print(msg, flush=True)
    ok = 0.047 <= rms <= 0.048 and abs(mx - 0.1015) < 5e-4 and n_rep == 240 and n_yr == 70
    if not ok:
        raise SystemExit("CHECK FAIL: numbers differ from the spec (rms 0.0476, max 0.1015, 240 members, 70 years)")
    return {"rms": rms, "max": mx, "replaced": n_rep, "years": n_yr, "msg": msg}


def build(libs: dict, pool: list[str], tg: pd.Series, sel: list[int], q: float, nw: int) -> tuple[np.ndarray, list]:
    """R1 pipeline with trajectory tg on the target years at positions `sel`; returns (len(sel),15,192,288)."""
    years = tg.index.to_numpy()
    t45 = analog_table(libs, pool, tg, K45)
    prpool = ["historical"] + pool
    t135 = analog_table(libs, prpool, tg, KPR)
    want = {}
    for t in sel:
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for rows in (t45[t], t135[t]):
            for scen, y, _ in rows:
                if days_in(scen, y) != nd:
                    want[(scen, y, nd)] = None
    print(f"gmix: {len(want)} template-years to regenerate on {len(sel)} target years", flush=True)
    from multiprocessing import Pool
    with Pool(nw, initializer=_init) as p:
        for task, res in p.imap_unordered(run_task, sorted(want)):
            if isinstance(res, str):
                raise RuntimeError(f"task {task} failed:\n{res}")
            want[task] = res
    idx45 = np.concatenate([libs[s]["idx"] for s in pool])
    idx135 = np.concatenate([libs[s]["idx"] for s in prpool])
    pred = np.empty((len(sel),) + idx45.shape[1:], dtype=np.float32)
    for i, t in enumerate(sel):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        rows = t45[t]
        if any((s, y, nd) in want for s, y, _ in rows):
            pred[i] = np.mean([want.get((s, y, nd), idx45[j]) for s, y, j in rows], axis=0, dtype=np.float32)
        else:
            pred[i] = idx45[[j for _, _, j in rows]].mean(axis=0)
        mem = [want[(s, y, nd)] if (s, y, nd) in want else idx135[j] for s, y, j in t135[t]]
        pred[i][PR] = np.mean([m[PR] for m in mem], axis=0, dtype=np.float32)
    tasks = [("gmix", int(years[t]), FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS, t45[t], [q]) for t in sel]
    res = gsl_run(tasks, nw)
    for i, t in enumerate(sel):
        pred[i, GSL] = res[("gmix", int(years[t]))][q]
    assert np.isfinite(pred).all()
    return pred, [list(x) for x in sorted(want)]


def _q() -> float:
    return float(json.loads((DERIVED / "gslfloor" / "pick.json").read_text())["q_build"])


def _full_libs() -> dict:
    return {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}


def smoke(nw: int) -> None:
    libs = _full_libs()
    emu, _, _, _ = mix_target(libs, "ssp245", TRAIN_SSPS)
    years = emu.index.to_numpy()
    sel = [int(np.nonzero(years == y)[0][0]) for y in (2015, 2060, 2100)]
    pred, _ = build(libs, TRAIN_SSPS, emu, sel, _q(), nw)
    w1 = np.load(DERIVED / "gslfloor" / "pred_ssp245_gslfloor_k45.npy")[sel]
    sp = np.load(DERIVED / "splitpr" / "pred_ssp245_splitpr_k135.npy")[sel]
    np_ = [c for c in range(15) if c not in PR]
    a = pred[:, np_].tobytes() == w1[:, np_].tobytes()
    b = pred[:, PR].tobytes() == sp[:, PR].tobytes()
    msg = f"SMOKE gmix identity (tg=tg_emu, 2015/2060/2100): non-pr byte-equal W1 {a}; pr byte-equal splitpr K135 {b}"
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke.txt").write_text(msg + "\n")
    if not (a and b):
        for c in range(15):
            ref = sp if c in PR else w1
            print(INDEX_COLS[c], float(np.abs(pred[:, c].astype(np.float64) - ref[:, c]).max()))
        raise SystemExit("SMOKE FAIL")


def test(nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    chk = check()
    libs = _full_libs()
    emu, mix, _, info = mix_target(libs, "ssp245", TRAIN_SSPS)
    q = _q()
    pred, regen = build(libs, TRAIN_SSPS, mix, list(range(len(mix))), q, nw)
    assert pred.shape == (86, 15, 192, 288) and np.isfinite(pred).all()
    np.save(OUT / "pred_ssp245_gmix.npy", pred)
    r1 = np.load(DERIVED / "gslfloor" / "pred_ssp245_gslfloor_k45.npy")
    r1[:, PR] = np.load(DERIVED / "splitpr" / "pred_ssp245_splitpr_k135.npy")[:, PR]
    diff_years = [int(y) for i, y in enumerate(mix.index) if pred[i].tobytes() != r1[i].tobytes()]
    info.update({"check": chk, "q": q, "correction": (mix - emu).round(5).to_dict(), "regenerated": regen,
                 "years_differing_from_R1": diff_years})
    (OUT / "info_ssp245_gmix.json").write_text(json.dumps(info, indent=1, default=float))
    print(f"TEST gmix: wrote pred_ssp245_gmix.npy; {len(diff_years)} of 86 years differ from R1", flush=True)


def _lib_pred(libs, pool, tg, k45=K45, kpr=KPR) -> np.ndarray:
    idx45 = np.concatenate([libs[s]["idx"] for s in pool])
    prpool = ["historical"] + pool
    idx135 = np.concatenate([libs[s]["idx"] for s in prpool])
    t45, t135 = analog_table(libs, pool, tg, k45), analog_table(libs, prpool, tg, kpr)
    out = np.empty((len(tg),) + idx45.shape[1:], dtype=np.float32)
    for t in range(len(tg)):
        out[t] = idx45[[j for _, _, j in t45[t]]].mean(axis=0)
        out[t][PR] = idx135[[j for _, _, j in t135[t]]][:, PR].mean(axis=0)
    return out


def evaluate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = _full_libs()
    res, lines = {}, []
    for fold in ("ssp126", "ssp370"):
        pool = [s for s in TRAIN_SSPS if s != fold]
        emu, mix, mean, _ = mix_target(libs, fold, pool)
        orc = pd.Series(smoothed_gmt(libs, fold), index=libs[fold]["years"]).loc[emu.index]
        gt = libs[fold]["idx"]
        for name, tg in (("emu", emu), ("mix", mix), ("mean", mean), ("oracle", orc)):
            pi = S.per_index_scores(gt, _lib_pred(libs, pool, tg))
            m = float(np.mean([pi[c] for c in INDEX_COLS]))
            res[(fold, name)] = m
            lines.append(f"EVAL gmix {fold} {name} mean {m:.5f} " + " ".join(f"{c}:{pi[c]:.4f}" for c in INDEX_COLS))
            print(lines[-1], flush=True)
    for name in ("emu", "mix", "mean", "oracle"):
        lines.append(f"EVAL gmix 2-holdout {name} {(res[('ssp126', name)] + res[('ssp370', name)]) / 2:.5f}")
        print(lines[-1], flush=True)
    (OUT / "eval.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check":
        check()
    elif mode == "smoke":
        smoke(int(sys.argv[2]))
    elif mode == "test":
        test(int(sys.argv[2]))
    elif mode == "eval":
        evaluate()
    else:
        raise SystemExit(__doc__)
