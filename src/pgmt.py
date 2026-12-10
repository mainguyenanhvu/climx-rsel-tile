"""FR24-climx-2 PGMT: R1 rebuilt on a per-gas GMT emulator whose every coefficient is fitted on ClimX.

The graded GMT path (gmt_model.ghg_erf) weights the gases with the fixed Myhre et al. 1998 constants
(5.35, 0.036, 0.12, 0.25, 0.32 and the overlap term). Here each gas enters as its own column:
ln(CO2/C0), sqrt(CH4)-sqrt(M0), sqrt(N2O)-sqrt(N0), CFC11eq, CF2CL2 and SO2_glob, each convolved with
the fast kernel, plus the slow-kernel response to the CO2 column and a constant; C0, M0, N0 are the
1850 values of the ClimX historical forcing file. Columns are standardised on the training rows and
fitted by ridge (intercept unpenalised); (tau_fast, tau_slow, alpha) are chosen by leave-one-SSP-out
RMSE of 11-yr running-mean GMT, the rule of the graded spec. PGMT_SPEC selects the gas columns. Everything after the trajectory is R1
(gmix.build: taxis K45, GSL floor q from gslfloor/pick.json, pr from K135 hist+SSP members).

Usage:
  python pgmt.py gmt        nested LOSO GMT RMSE of both specs + ssp245 trajectory diff -> info_ssp245.json
  python pgmt.py eval       zero-slot 2-holdout index-library read, graded vs pergas trajectory
  python pgmt.py test <nw>  full ssp245 build -> derived/pgmt/pred_ssp245_pgmt.npy
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

import gmt_model as G
from analog import TRAIN_SSPS, gmt_series, load_lib, target_gmt
from common import DERIVED, INDEX_COLS
from gmix import _lib_pred, _q, build, light_lib
import scoring as S

OUT = DERIVED / "pgmt"
TAUS = list(itertools.product([1, 2, 4, 6, 8], [20, 50, 100, 200, 400]))
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
# Nested LOSO 11-yr GMT RMSE (ssp126/370/585, 2026-11-24): all six gases 0.497/0.224/0.711 K, fixed-ERF
# graded spec 0.315/0.073/0.115 K, CO2+SO2 only 0.228/0.071/0.086 K. With two training SSPs per fold the
# collinear gas columns overfit, so the build spec is CO2+SO2; 'all' is kept for the record.
SPEC = os.environ.get("PGMT_SPEC", "co2so2")
FAST_COLS = {"co2so2": [0, 5], "all": [0, 1, 2, 3, 4, 5]}[SPEC]


def _raw(rec: pd.DataFrame, base: pd.Series) -> np.ndarray:
    c, m, n = rec["CO2_LBC"].to_numpy(), rec["CH4_LBC"].to_numpy(), rec["N2O_LBC"].to_numpy()
    return np.column_stack([
        np.log(c / base["CO2_LBC"]),
        np.sqrt(m) - np.sqrt(base["CH4_LBC"]),
        np.sqrt(n) - np.sqrt(base["N2O_LBC"]),
        rec["CFC11eq_LBC"].to_numpy(),
        rec["CF2CL2_LBC"].to_numpy(),
        rec["SO2_glob"].to_numpy(),
    ])


def features(df: pd.DataFrame, scen: str, taus: tuple) -> tuple[np.ndarray, np.ndarray]:
    h = df[df.scen == "historical"].sort_values("year")
    base = h.iloc[0]
    rec = h if scen == "historical" else pd.concat([h, df[df.scen == scen].sort_values("year")])
    R = _raw(rec, base)
    cols = [G._conv(R[:, j], taus[0]) for j in FAST_COLS] + [G._conv(R[:, 0], taus[1])]
    X = np.column_stack(cols)
    years = rec["year"].to_numpy()
    if scen != "historical":
        keep = years >= 2015
        return X[keep], years[keep]
    return X, years


def fit(df, gm, scens, taus, alpha) -> dict:
    Xs, ys = [], []
    for s in ["historical"] + scens:
        X, yr = features(df, s, taus)
        Xs.append(X)
        ys.append(gm[s].loc[yr].to_numpy())
    X, y = np.vstack(Xs), np.concatenate(ys)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + alpha * len(y) * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return {"taus": taus, "alpha": alpha, "mu": mu, "sd": sd, "w": w, "b": ym}


def predict(df, scen, m) -> pd.Series:
    X, yr = features(df, scen, m["taus"])
    return pd.Series(((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"], index=yr)


def _rmse11(gm, ho, p) -> float:
    obs = gm[ho].loc[p.index].rolling(11, center=True, min_periods=6).mean()
    return float(np.sqrt(np.mean((p - obs) ** 2)))


def select(df, gm, train) -> tuple[dict, float]:
    """(taus, alpha) by leave-one-SSP-out 11-yr GMT RMSE inside `train`; refit on all of `train`."""
    best = None
    for taus in TAUS:
        for a in ALPHAS:
            e = float(np.mean([_rmse11(gm, ho, predict(df, ho, fit(df, gm, [s for s in train if s != ho], taus, a)))
                               for ho in train]))
            if best is None or e < best[1]:
                best = ((taus, a), e)
    (taus, a), e = best
    return fit(df, gm, train, taus, a), e


def trajectory(libs, target, train) -> tuple[pd.Series, dict]:
    df = G.load_forcings()
    gm = gmt_series(libs)
    m, cv = select(df, gm, train)
    return predict(df, target, m), {"taus": list(m["taus"]), "alpha": m["alpha"], "cv_rmse": cv,
                                    "w_std": m["w"].tolist()}


def gmt_check() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: light_lib(s) for s in ["historical"] + TRAIN_SSPS}
    df, gm = G.load_forcings(), gmt_series(libs)
    folds, lines = {}, []
    for ho in TRAIN_SSPS:
        rest = [s for s in TRAIN_SSPS if s != ho]
        taus, _ = G._select_current(df, gm, rest)
        e_g = _rmse11(gm, ho, G.predict(df, ho, G.fit(df, gm, rest, taus), taus))
        m, _ = select(df, gm, rest)
        e_p = _rmse11(gm, ho, predict(df, ho, m))
        folds[ho] = {"graded": e_g, "pergas": e_p, "ratio": e_p / e_g, "graded_taus": list(taus),
                     "pergas_taus": list(m["taus"]), "pergas_alpha": m["alpha"]}
        lines.append(f"GMT nested LOSO {ho}: graded {e_g:.4f} K pergas {e_p:.4f} K ratio {e_p / e_g:.3f}")
    n_bad = sum(f["ratio"] > 1.25 for f in folds.values())
    ref, rinfo = target_gmt(libs, "ssp245", TRAIN_SSPS)
    pg, pinfo = trajectory(libs, "ssp245", TRAIN_SSPS)
    d = (pg - ref).to_numpy()
    lines.append(f"SSP2-4.5 trajectory pergas-graded: rms {np.sqrt(np.mean(d ** 2)):.4f} K max {np.abs(d).max():.4f} K "
                 f"(2050 {d[35]:+.4f}, 2100 {d[-1]:+.4f}); pergas taus {pinfo['taus']} alpha {pinfo['alpha']}")
    lines.insert(0, f"SPEC {SPEC} fast columns {FAST_COLS}")
    lines.append(f"FALSIFIER pergas > 1.25x graded on {n_bad} of 3 folds -> {'FIRED' if n_bad >= 2 else 'not fired'}")
    for ln in lines:
        print(ln, flush=True)
    info = {"folds": folds, "n_bad": n_bad, "fired": n_bad >= 2, "graded": {k: (list(v) if isinstance(v, tuple) else v)
            for k, v in rinfo.items()}, "pergas": pinfo, "diff_rms": float(np.sqrt(np.mean(d ** 2))),
            "diff_max": float(np.abs(d).max()), "traj_pergas": pg.round(5).to_dict(), "traj_graded": ref.round(5).to_dict()}
    (OUT / f"info_ssp245_{SPEC}.json").write_text(json.dumps(info, indent=1, default=float))
    (OUT / f"gmt_{SPEC}.txt").write_text("\n".join(lines) + "\n")
    return info


def evaluate() -> None:
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    res, lines = {}, []
    for fold in ("ssp126", "ssp370"):
        pool = [s for s in TRAIN_SSPS if s != fold]
        gt = libs[fold]["idx"]
        for name, tg in (("graded", target_gmt(libs, fold, pool)[0]), ("pergas", trajectory(libs, fold, pool)[0])):
            pi = S.per_index_scores(gt, _lib_pred(libs, pool, tg))
            res[(fold, name)] = float(np.mean([pi[c] for c in INDEX_COLS]))
            lines.append(f"EVAL pgmt {fold} {name} mean {res[(fold, name)]:.5f} "
                         + " ".join(f"{c}:{pi[c]:.4f}" for c in INDEX_COLS))
            print(lines[-1], flush=True)
    for name in ("graded", "pergas"):
        lines.append(f"EVAL pgmt 2-holdout {name} {(res[('ssp126', name)] + res[('ssp370', name)]) / 2:.5f}")
        print(lines[-1], flush=True)
    (OUT / "eval.txt").write_text("\n".join(lines) + "\n")


def test(nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    tg, info = trajectory(libs, "ssp245", TRAIN_SSPS)
    pred, regen = build(libs, TRAIN_SSPS, tg, list(range(len(tg))), _q(), nw)
    assert pred.shape == (86, 15, 192, 288) and np.isfinite(pred).all()
    np.save(OUT / "pred_ssp245_pgmt.npy", pred)
    print(f"TEST pgmt: wrote pred_ssp245_pgmt.npy; {len(regen)} template-years regenerated", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "gmt":
        gmt_check()
    elif mode == "eval":
        evaluate()
    elif mode == "test":
        test(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
