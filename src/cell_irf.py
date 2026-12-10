"""Per-cell multi-timescale forcing response (BT-cell-irf), premise step (zero-slot falsifier).

GMT-only (reference, = fqdm_aer.premise gmt_only): per cell, annual-mean tasmax = a + b*g with g the
21-yr smoothed GMT over hist + training SSPs, b pooled 3x3; the target uses the emulator's forced GMT.

cell-irf: per cell, the GMT-only fit plus a ridge-shrunk response d_cell to the emulator's forcing
features X = [conv(erf_ghg, tau_fast), conv(erf_ghg, tau_slow)] (gmt_model.features minus the SO2 and
constant columns; taus = gmt_model.select_taus on the training pool). Equivalent to a per-cell regression
on X shrunk toward b_prior = slope_gmt_cell * beta_gmt[:2] (residual form, so lam=inf == GMT-only
exactly). Penalty lam * diag(Sxx) on d (scale-free). lam in {0.1,1,10,100,inf}, chosen leave-one-SSP-out
inside the training pool (fold GMT from the emulator refit on the remaining training SSPs).

Usage: python cell_irf.py premise <ssp126|ssp370>
"""
from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np

import fqdm as F
import gmt_model as G
from analog import TRAIN_SSPS, gmt_series, load_lib, smoothed_gmt, target_gmt
from fqdm_aer import _bias_rmse

OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/cell_irf")
LAMS = [0.1, 1.0, 10.0, 100.0, np.inf]
NLAT, NLON = F.NLAT, F.NLON


def _xfeat(df, scen: str, taus) -> np.ndarray:
    X, yr = G.features(df, scen, taus)
    # the forcing table repeats each historical year (hist csv + hist rows of the SSP csv); the emulator's
    # features keep that record as-is, so take the last row of each year to align with the index library
    last = len(yr) - 1 - np.unique(yr[::-1], return_index=True)[1]
    return X[np.sort(last), :2]  # drop SO2 and constant columns


def _pool(libs, df, taus, scens):
    g = np.concatenate([smoothed_gmt(libs, s) for s in scens])
    X = np.concatenate([_xfeat(df, s, taus) for s in scens])
    y = np.concatenate([libs[s]["mean"][:, 1] for s in scens]).astype(np.float64)
    return y.reshape(len(g), -1), g, X


def fit(y, g, X, lam):
    """Returns (yb, gb, b, xb, d): y ~ yb + b (g - gb) + d . (X - xb)."""
    yb, gb, xb = y.mean(axis=0), g.mean(), X.mean(axis=0)
    yc, gc, xc = y - yb, g - gb, X - xb
    b = F._box3(((gc @ yc) / (gc @ gc)).reshape(NLAT, NLON)).ravel()
    if not np.isfinite(lam):
        return yb, gb, b, xb, np.zeros((2, y.shape[1]))
    r = yc - gc[:, None] * b[None]
    sxx = xc.T @ xc
    A = sxx + lam * np.diag(np.diag(sxx))
    d = np.linalg.solve(A, xc.T @ r)  # (2, C)
    d = F._box3(d.reshape(2, NLAT, NLON)).reshape(2, -1)
    return yb, gb, b, xb, d


def predict(m, gt, Xt):
    yb, gb, b, xb, d = m
    return (yb[None] + b[None] * (gt - gb)[:, None] + (Xt - xb) @ d).reshape(-1, NLAT, NLON)


def choose_lam(libs, df, gm, taus, train):
    tab = {}
    folds = {}
    for f in train:
        rest = [s for s in train if s != f]
        beta = G.fit(df, gm, rest, taus)
        folds[f] = (_pool(libs, df, taus, ["historical"] + rest), G.predict(df, f, beta, taus).to_numpy(),
                    _xfeat(df, f, taus), libs[f]["mean"][:, 1].astype(np.float64))
    for lam in LAMS:
        errs = []
        for f in train:
            (y, g, X), gt, Xt, truth = folds[f]
            errs.append(_bias_rmse(predict(fit(y, g, X, lam), gt, Xt), truth))
        tab[str(lam)] = float(np.mean(errs))
        print(f"loso train={train} lam={lam} rmse={tab[str(lam)]:.4f} folds={[round(e, 4) for e in errs]}", flush=True)
    return float(min(LAMS, key=lambda l: tab[str(l)])), tab


def premise(holdout: str) -> dict:
    train = [s for s in TRAIN_SSPS if s != holdout]
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    df = G.load_forcings()
    gm = gmt_series(libs)
    tg, info = target_gmt(libs, holdout, train)
    taus = tuple(info["taus"])
    truth = libs[holdout]["mean"][:, 1].astype(np.float64)
    Xt = _xfeat(df, holdout, taus)
    lam, tab = choose_lam(libs, df, gm, taus, train)
    y, g, X = _pool(libs, df, taus, ["historical"] + train)
    res = {"holdout": holdout, "taus": list(taus), "beta_gmt": info["beta"], "lam_loso": lam, "loso": tab}
    for name, l in [("gmt_only", np.inf), ("cell_irf", lam)] + [(f"lam_{x}", x) for x in LAMS[:-1]]:
        res[name] = _bias_rmse(predict(fit(y, g, X, l), tg.to_numpy(), Xt), truth)
    res["premise_holds"] = bool(res["cell_irf"] < res["gmt_only"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"premise_{holdout}.json").write_text(json.dumps(res, indent=1))
    print("PREMISE", holdout, f"gmt_only={res['gmt_only']:.4f} cell_irf={res['cell_irf']:.4f} lam={lam} "
          f"holds={res['premise_holds']}", flush=True)
    return res


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "premise":
        premise(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(2)
