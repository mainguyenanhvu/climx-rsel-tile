"""Analog emulator with a forcing-proximity distance on (warming level, NH aerosol state).

Distance of pool year j to target year t: |g_j - g_t| + c * 0.3 * |a_j - a_t| / sd(a_pool), where g is the
21-yr smoothed GMT (target: forcing emulator) and a the 21-yr smoothed NH-mean SO2 emission along the
continuous hist+SSP forcing record. c = 0 reproduces analog.py. Templates are whole training years
(topic 757634: forcing-proximity draws, unweighted mean of official indices).
Usage: python analog_aer.py eval <holdout> | python analog_aer.py predict <c> <k>
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import analog as A
import scoring as S
from common import DERIVED, INDEX_COLS

AER = "SO2_nh"
CS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def aer_series(scen: str) -> np.ndarray:
    fh = pd.read_csv(DERIVED / "forcing_annual_hist.csv").groupby("year")[AER].mean().loc[1850:2014].to_numpy()
    if scen == "historical":
        rec = fh
    else:
        fs = pd.read_csv(DERIVED / "forcing_annual_ssp.csv")
        rec = np.concatenate([fh, fs[fs.scen == scen].sort_values("year")[AER].to_numpy()])
    sm = pd.Series(rec).rolling(A.SMOOTH, center=True, min_periods=A.SMOOTH // 2 + 1).mean().to_numpy()
    return sm if scen == "historical" else sm[-86:]


def predict(libs: dict, pool: list[str], tg: np.ndarray, ta: np.ndarray, k: int, c: float) -> np.ndarray:
    p_idx = np.concatenate([libs[s]["idx"] for s in pool])
    p_lvl = np.concatenate([A.smoothed_gmt(libs, s) for s in pool])
    p_aer = np.concatenate([aer_series(s) for s in pool])
    sd = p_aer.std()
    out = np.empty((len(tg),) + p_idx.shape[1:], dtype=np.float32)
    for t in range(len(tg)):
        d = np.abs(p_lvl - tg[t]) + c * 0.3 * np.abs(p_aer - ta[t]) / sd
        out[t] = p_idx[np.argsort(d, kind="stable")[:k]].mean(axis=0)
    return out


def main() -> None:
    mode = sys.argv[1]
    libs = {s: A.load_lib(s) for s in ["historical"] + A.TRAIN_SSPS}
    if mode == "eval":
        h = sys.argv[2]
        train = [s for s in A.TRAIN_SSPS if s != h]
        tg, _ = A.target_gmt(libs, h, train)
        res = {}
        for c in CS:
            pi = S.per_index_scores(libs[h]["idx"], predict(libs, train, tg.to_numpy(), aer_series(h), 45, c))
            res[f"c{c}"] = pi
            print(h, "c", c, round(float(np.nanmean(list(pi.values()))), 5), flush=True)
        (DERIVED / f"eval_aer_{h}.json").write_text(json.dumps(res, indent=1, default=float))
        tab = pd.DataFrame(res).T[INDEX_COLS]
        tab["mean"] = tab.mean(axis=1)
        tab.to_csv(DERIVED / f"eval_aer_{h}.csv", float_format="%.4f")
        return
    c, k = float(sys.argv[2]), int(sys.argv[3])
    tg, _ = A.target_gmt(libs, "ssp245", A.TRAIN_SSPS)
    pred = predict(libs, A.TRAIN_SSPS, tg.to_numpy(), aer_series("ssp245"), k, c)
    out = DERIVED / f"pred_ssp245_analog_aer_c{c}_k{k}.npy"
    np.save(out, pred)
    print("wrote", out, pred.shape)


if __name__ == "__main__":
    main()
