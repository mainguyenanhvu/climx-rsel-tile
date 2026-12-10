"""DFLS-SPAN-M (brief 20261204 I2): calendar-month level shift whose TARGET level is the scenario span, not the pool.

Parent DFLS-M (c12021805404848, file climx_dfls_m20_pool45_gspan_r1.parquet): members of target year t get, per cell,
variable and calendar month m, the delta  Lm[t, m] - mk[t, m]  with mk = pool monthly-mean level of year t and
Lm = S20 over t of mk. Here the target monthly level is

  LT[t, m] = Lm[t, m] + Dann[t] + (Aspan[t, m] - Apool[t, m])

  Dann  = (annual span level) - (annual S20 pool level), both from dfls_span.plan (DFLS_LEVEL span minus s20);
  Aspan = sum_s c_s A_s + (1 - sum_s c_s) A0, A_s = S20 over t of scenario s' own (monthly mean - annual mean),
          c_s the span coefficients of dfls_span.span_level, A0 = mean over pool scenarios of A_s at 2015;
  Apool = Lm - (day-weighted annual mean of Lm).

So the annual level is the span level and the seasonal cycle is the span of the scenarios' own seasonal cycles.
Members (45 span-GMT analog years), GSL floor rule, the 6 pr columns and the unweighted member mean are the parent's.
No operation touches a computed index map except that mean. dfls_span.py and dfls_month.py stay untouched.

Usage:
  python dfls_spanm.py plan <target>
  python dfls_spanm.py run <target> <nw> [y1,y2,..]
  python dfls_spanm.py loso | write | diff
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("DFLS_KT", "45")
os.environ.setdefault("DFLS_GMT", "span")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dfls_month as M  # noqa: E402  (fixes DFLS_LEVEL=s20, DFLS_ANCHOR=pool)

D, S = M.D, M.S
PARENT_STEM = M.STEM  # m20_pool45_gspan
STEM = "spanm20_pool%d%s" % (D.KTM, "_gspan" if D.GMT == "span" else "")
NAME = f"climx_dfls_{STEM}_r1.parquet"
D.STEM, D.NAME = STEM, NAME  # D.loso() and D.write() read these at call time
M.STEM = STEM  # M.run() reads it at call time
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)
W = DAYS / DAYS.sum()


def _annw(a: np.ndarray) -> np.ndarray:
    """Day-weighted annual mean over the month axis (axis 1)."""
    return np.einsum("m,tm...->t...", W, a)


def plan_sm(target: str, annual: bool = False):
    """-> libs, years, ttm, bm (T,12,3,lat,lon) float32, info."""
    assert not annual, "the annual identity path belongs to dfls_month.py"
    assert D.LEVEL == "s20"
    libs, years, ttm, base_s20, info = D.plan(target)
    D.LEVEL = "span"
    try:
        _, years2, ttm2, base_span, isp = D.plan(target)
    finally:
        D.LEVEL = "s20"
    assert np.array_equal(years, years2) and [[j for _, _, j in r] for r in ttm] == [[j for _, _, j in r] for r in ttm2]
    dann = (base_span - base_s20).astype(np.float64)  # (T,3,lat,lon) = span level - S20 pool level
    T = len(years)
    info["stem"] = STEM
    cache: dict = {}
    mk = np.stack([np.mean([M._mon(cache, s, int(y)).astype(np.float64) for s, y, _ in rows], axis=0) for rows in ttm])
    Sm = D.smoother(T, D.SIG)
    Lm = (Sm @ mk.reshape(T, -1)).reshape(mk.shape)
    apool = Lm - _annw(Lm)[:, None]
    c = isp["span_c"]
    pool = [s for s in M.TRAIN_SSPS if s != target]
    assert sorted(c) == sorted(pool), (c, pool)
    aspan = np.zeros_like(Lm)
    a0 = np.zeros_like(Lm[0])
    for s in pool:
        ms = np.stack([M._mon(cache, s, int(y)).astype(np.float64) for y in years])
        a = ms - _annw(ms)[:, None]
        a = (Sm @ a.reshape(T, -1)).reshape(a.shape)
        aspan += c[s] * a
        a0 += a[0] / len(pool)
        del ms, a
    csum = float(sum(c.values()))
    aspan += (1.0 - csum) * a0[None]
    seas = aspan - apool
    LT = Lm + dann[:, None] + seas
    bm = (LT - mk).astype(np.float32)
    land = S.MASK >= 0

    def rms(a):
        return float(np.sqrt((a[..., land] ** 2).mean()))

    info.update(span_c=c, span_csum=csum,
                dann_rms_land=[rms(dann[:, k]) for k in range(3)],
                seas_span_minus_pool_rms_land=[rms(seas[:, :, k]) for k in range(3)],
                monthly_shift_rms_land=[rms(bm[:, :, k]) for k in range(3)],
                parent_monthly_shift_rms_land=[rms((Lm - mk)[:, :, k]) for k in range(3)])
    if target in M.TRAIN_SSPS:
        tr = np.stack([M._mon(cache, target, int(y)).astype(np.float64) for y in years])
        ts = (Sm @ tr.reshape(T, -1)).reshape(tr.shape)
        info.update(level_rmse_vs_truth_s20_poolmonthly=[rms(Lm[:, :, k] - ts[:, :, k]) for k in range(3)],
                    level_rmse_vs_truth_s20_spanmonthly=[rms(LT[:, :, k] - ts[:, :, k]) for k in range(3)],
                    level_rmse_vs_truth_s20_spanannual_only=[rms((Lm + dann[:, None])[:, :, k] - ts[:, :, k]) for k in range(3)])
    return libs, years, ttm, bm, info


M.plan_m = plan_sm  # M.run() resolves plan_m at call time


def diff() -> None:
    """The knob must have moved: every temperature column and GSL differ from the DFLS-M parent, pr columns equal."""
    a = np.load(M.OUT / f"pred_ssp245_{STEM}.npy")
    p = np.load(M.OUT / f"pred_ssp245_{PARENT_STEM}.npy")
    land = S.MASK >= 0
    moved = 0
    for k, col in enumerate(M.INDEX_COLS):
        d = np.abs(a[:, k] - p[:, k])[:, land]
        print(f"DIFF-vs-DFLS-M {col} land mean|d| {float(d.mean()):.5f} max {float(d.max()):.4f}", flush=True)
        if col in M.PRI:
            assert float(d.max()) == 0.0, col
        else:
            moved += float(d.mean()) > 0
    print(f"DIFF moved {moved} of 9 temperature columns", flush=True)
    if moved < 9:
        raise SystemExit(3)
    print("DIFF PASS", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "plan":
        print("PLAN", json.dumps(plan_sm(sys.argv[2])[-1]), flush=True)
    elif mode == "run":
        M.run(sys.argv[2], int(sys.argv[3]), [int(y) for y in sys.argv[4].split(",")] if len(sys.argv) > 4 else None)
    elif mode == "loso":
        D.loso()
    elif mode == "write":
        D.write()
    elif mode == "diff":
        diff()
    else:
        raise SystemExit(__doc__)
