"""Forced global-mean temperature (GMT) emulator from the organiser forcings.

GHG effective radiative forcing uses the published simplified expressions (Myhre et al. 1998,
doi:10.1029/98GL01908; IPCC TAR WG1 Table 6.2) with fixed constants. Temperature is a linear
response to forcing convolved with two exponential kernels (fast/slow timescales: a two-box
energy-balance model, Held et al. 2010 doi:10.1175/2009JCLI3466.1) plus a fast-kernel response to
the global SO2 emission rate (aerosol cooling). Coefficients are least squares on training years;
the two timescales are chosen by leave-one-SSP-out error on training scenarios only.
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd

from common import DERIVED

C0, M0, N0 = 278.0, 722.0, 270.0  # pre-industrial ppm, ppb, ppb


def _f(m: np.ndarray, n: np.ndarray) -> np.ndarray:
    return 0.47 * np.log(1 + 2.01e-5 * (m * n) ** 0.75 + 5.31e-15 * m * (m * n) ** 1.52)


def ghg_erf(df: pd.DataFrame) -> np.ndarray:
    """Total well-mixed GHG ERF [W m-2] from mole fractions (mol/mol)."""
    c = df["CO2_LBC"].to_numpy() * 1e6
    m = df["CH4_LBC"].to_numpy() * 1e9
    n = df["N2O_LBC"].to_numpy() * 1e9
    f = 5.35 * np.log(c / C0)
    f += 0.036 * (np.sqrt(m) - np.sqrt(M0)) - (_f(m, N0) - _f(M0, N0))
    f += 0.12 * (np.sqrt(n) - np.sqrt(N0)) - (_f(M0, n) - _f(M0, N0))
    f += 0.25 * df["CFC11eq_LBC"].to_numpy() * 1e9 + 0.32 * df["CF2CL2_LBC"].to_numpy() * 1e9
    return f


def load_forcings() -> pd.DataFrame:
    """Hist + SSP annual forcing table with ERF column; SSP rows prefixed by the hist record."""
    h = pd.read_csv(DERIVED / "forcing_annual_hist.csv")
    s = pd.read_csv(DERIVED / "forcing_annual_ssp.csv")
    df = pd.concat([h, s], ignore_index=True)
    df["erf_ghg"] = ghg_erf(df)
    return df


def _conv(x: np.ndarray, tau: float) -> np.ndarray:
    """Discrete exponential-kernel response y_t = sum_{s<=t} exp(-(t-s)/tau) x_s / tau."""
    a = np.exp(-1.0 / tau)
    y = np.zeros_like(x)
    acc = 0.0
    for t, v in enumerate(x):  # recursive filter; sequential by construction
        acc = a * acc + v
        y[t] = acc / tau
    return y


def features(df: pd.DataFrame, scen: str, taus: tuple[float, float]) -> np.ndarray:
    """Design matrix for hist (scen='historical') or hist+SSP continuous record."""
    h = df[df.scen == "historical"].sort_values("year")
    rec = h if scen == "historical" else pd.concat([h, df[df.scen == scen].sort_values("year")])
    f = rec["erf_ghg"].to_numpy()
    so2 = rec["SO2_glob"].to_numpy() / 1e9
    X = np.column_stack([_conv(f, taus[0]), _conv(f, taus[1]), _conv(so2, taus[0]), np.ones(len(f))])
    years = rec["year"].to_numpy()
    if scen != "historical":
        keep = years >= 2015
        return X[keep], years[keep]
    return X, years


def fit(df: pd.DataFrame, gmt: dict[str, pd.Series], scens: list[str], taus: tuple) -> np.ndarray:
    """Least-squares coefficients over the given training scenarios (hist always included)."""
    if isinstance(taus[0], str):
        return _fit_2box(df, gmt, scens, taus[0])
    Xs, ys = [], []
    for s in ["historical"] + scens:
        X, yr = features(df, s, taus)
        Xs.append(X)
        ys.append(gmt[s].loc[yr].to_numpy())
    return np.linalg.lstsq(np.vstack(Xs), np.concatenate(ys), rcond=None)[0]


def predict(df: pd.DataFrame, scen: str, beta: np.ndarray, taus: tuple) -> pd.Series:
    if isinstance(taus[0], str):
        return _predict_2box(df, scen, beta, taus[0])
    X, yr = features(df, scen, taus)
    return pd.Series(X @ beta, index=yr)


def select_taus(df: pd.DataFrame, gmt: dict[str, pd.Series], train: list[str]) -> tuple[tuple, float]:
    """Pick the emulator spec minimising leave-one-SSP-out RMSE of 11-yr running-mean GMT.

    Default (CLIMX_GMT_EMULATOR unset or 'current'): grid over (tau_fast, tau_slow) of the linear
    kernel model, the reproducible path of the graded C1 submissions. Otherwise the physical
    two-box variants are added ('auto' = current vs twobox vs twobox_aer, or one named variant)
    and the spec with the lowest leave-one-SSP-out RMSE inside `train` is returned.
    """
    cur = _select_current(df, gmt, train)
    LAST_SELECTION.clear()
    LAST_SELECTION["current"] = {"spec": list(cur[0]), "loso_rmse": cur[1]}
    if EMULATOR == "current":
        return cur
    names = TWOBOX_VARIANTS if EMULATOR == "auto" else [EMULATOR]
    best = cur if EMULATOR == "auto" else None
    for name in names:
        e = _loso_2box(df, gmt, train, name)
        LAST_SELECTION[name] = {"spec": [name], "loso_rmse": e}
        if best is None or e < best[1]:
            best = ((name,), e)
    LAST_SELECTION["chosen"] = list(best[0])
    return best


def _select_current(df: pd.DataFrame, gmt: dict[str, pd.Series], train: list[str]) -> tuple[tuple[float, float], float]:
    best = None
    for tf, ts in itertools.product([1, 2, 4, 6, 8], [20, 50, 100, 200, 400]):
        errs = []
        for ho in train:
            rest = [s for s in train if s != ho]
            b = fit(df, gmt, rest, (tf, ts))
            p = predict(df, ho, b, (tf, ts))
            obs = gmt[ho].loc[p.index].rolling(11, center=True, min_periods=6).mean()
            errs.append(np.sqrt(np.mean((p - obs) ** 2)))
        e = float(np.mean(errs))
        if best is None or e < best[1]:
            best = ((tf, ts), e)
    return best



# ---------------------------------------------------------------------------------------------
# Physical two-box energy-balance emulator (Held et al. 2010, doi:10.1175/2009JCLI3466.1),
# behind CLIMX_GMT_EMULATOR (default 'current' keeps the graded path byte-reproducible).
#   C  dT/dt = F - lam T - gam (T - D),   Cd dD/dt = gam (T - D),   GMT = T + T0
# F = GHG ERF (fixed simplified expressions) + linear aerosol ERF in the organiser emissions,
# both relative to 1850 (equilibrium start). 'twobox': global SO2 term; 'twobox_aer': regional
# aerosol term (NH and SH SO2 means, plus black carbon). All parameters are least squares on
# hist + training SSP annual GMT from ClimX only (topic 751312: no external CMIP6).
EMULATOR = os.environ.get("CLIMX_GMT_EMULATOR", "current")
TWOBOX_VARIANTS = ["twobox", "twobox_aer"]
LAST_SELECTION: dict = {}


def _aer_inputs(rec: pd.DataFrame, variant: str) -> np.ndarray:
    g = rec["SO2_glob"].to_numpy() / 1e9
    if variant == "twobox":
        return g[:, None]
    nh = rec["SO2_nh"].to_numpy() / 1e9
    sh = 2.0 * g - nh  # nh column is the NH mean, glob the global mean
    bc = rec["BC_N_glob"].to_numpy() / 1e9
    return np.column_stack([nh, sh, bc])


def _record(df: pd.DataFrame, scen: str) -> pd.DataFrame:
    h = df[df.scen == "historical"].sort_values("year")
    return h if scen == "historical" else pd.concat([h, df[df.scen == scen].sort_values("year")])


def _sim(F: np.ndarray, C: float, Cd: float, lam: float, gam: float) -> np.ndarray:
    """Exact annual-step solution (forcing held over the year): unconditionally stable."""
    from scipy.linalg import expm

    A = np.array([[-(lam + gam) / C, gam / C], [gam / Cd, -gam / Cd]])
    E = expm(A)
    G_ = np.linalg.solve(A, E - np.eye(2)) @ np.array([1.0 / C, 0.0])
    T = np.zeros_like(F)
    x = np.zeros(2)
    for i, f in enumerate(F):  # sequential by construction
        x = E @ x + G_ * f
        T[i] = x[0]
    return T


def _unpack(theta: np.ndarray, na: int):
    C, Cd, lam, gam = np.exp(theta[:4])
    return C, Cd, lam, gam, theta[4:4 + na], theta[4 + na]


def _sim_scen(df: pd.DataFrame, scen: str, theta: np.ndarray, variant: str) -> pd.Series:
    rec = _record(df, scen)
    A = _aer_inputs(rec, variant)
    C, Cd, lam, gam, a, t0 = _unpack(theta, A.shape[1])
    f = rec["erf_ghg"].to_numpy()
    F = (f - f[0]) + (A - A[0]) @ a
    T = _sim(F, C, Cd, lam, gam) + t0
    s = pd.Series(T, index=rec["year"].to_numpy())
    return s if scen == "historical" else s.loc[2015:]


def _fit_2box(df: pd.DataFrame, gmt: dict[str, pd.Series], scens: list[str], variant: str) -> np.ndarray:
    from scipy.optimize import least_squares

    na = _aer_inputs(_record(df, "historical").head(2), variant).shape[1]
    t0 = float(gmt["historical"].iloc[:30].mean())

    def resid(th):
        out = []
        for s in ["historical"] + scens:
            p = _sim_scen(df, s, th, variant)
            out.append(p.to_numpy() - gmt[s].loc[p.index].to_numpy())
        return np.concatenate(out)

    best = None
    for C, Cd, lam, gam in [(8.0, 100.0, 1.3, 0.7), (4.0, 50.0, 0.8, 0.5), (12.0, 300.0, 2.0, 1.0)]:
        th0 = np.r_[np.log([C, Cd, lam, gam]), np.full(na, -0.5), t0]
        lo = np.r_[np.log([0.5, 5.0, 0.1, 0.05]), np.full(na, -np.inf), -np.inf]
        hi = np.r_[np.log([50.0, 2000.0, 5.0, 5.0]), np.full(na, np.inf), np.inf]
        r = least_squares(resid, th0, method="trf", bounds=(lo, hi), max_nfev=3000)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def _predict_2box(df: pd.DataFrame, scen: str, theta: np.ndarray, variant: str) -> pd.Series:
    return _sim_scen(df, scen, theta, variant)


def _loso_2box(df: pd.DataFrame, gmt: dict[str, pd.Series], train: list[str], variant: str) -> float:
    errs = []
    for ho in train:
        rest = [s for s in train if s != ho]
        th = _fit_2box(df, gmt, rest, variant)
        p = _predict_2box(df, ho, th, variant)
        obs = gmt[ho].loc[p.index].rolling(11, center=True, min_periods=6).mean()
        errs.append(np.sqrt(np.mean((p - obs) ** 2)))
    return float(np.mean(errs))
