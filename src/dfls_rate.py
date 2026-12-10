"""DFLS-RATE (bt 2026-12-05 BT-DFLS-RATE): DFLS-M with temperature template years picked on warming level AND rate.

Parent DFLS-M (graded 59323335): the 45 temperature template years of target year t are the pool years nearest in
smoothed GMT, argsort |lvl - g| (taxis.analog_table). Here, for the k == 45 temperature table only:
  lvl_j  = analog.smoothed_gmt per pool year (as now)
  rate_j = (lvl[y+5] - lvl[y-5]) / 10 inside each scenario, edge years clamped to the nearest computable difference
  r_t    = the same 10-year difference of the target GMT series tg (edge-clamped)
  d      = sqrt(((lvl - g)/sg)^2 + (W*(rate - r)/sr)^2), sg, sr = pool stds; W = env DFLS_RATEW (default 0.5, a priori)
  members = the 45 smallest d (stable argsort).
Every other k (the pr table, KP=135) goes to the unchanged taxis.analog_table. Monthly s20 level shift, GSL floor and
the 6 pr columns (copied from DFLS20R1) are those of DFLS-M.

Usage:
  python dfls_rate.py check0                    W=0 table == taxis.analog_table on 3 target years (exit 3 on difference)
  python dfls_rate.py run <target> <nw> | loso | write | plan <target>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ["DFLS_LEVEL"] = "s20"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ.setdefault("DFLS_KT", "45")
os.environ.setdefault("DFLS_GMT", "span")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import taxis  # noqa: E402
from analog import smoothed_gmt  # noqa: E402

W = float(os.environ.get("DFLS_RATEW", "0.5"))
KTEMP = 45
_ORIG = taxis.analog_table


def rate10(x: np.ndarray) -> np.ndarray:
    """(x[i+5] - x[i-5]) / 10 with i clamped to [5, n-6]."""
    x = np.asarray(x, dtype=np.float64)
    c = np.clip(np.arange(len(x)), 5, len(x) - 6)
    return (x[c + 5] - x[c - 5]) / 10.0


def rate_table(libs, pool, tg, k, w=None):
    w = W if w is None else w
    scen = np.concatenate([np.full(len(libs[s]["years"]), s) for s in pool])
    yrs = np.concatenate([libs[s]["years"] for s in pool])
    lv = [smoothed_gmt(libs, s) for s in pool]
    lvl = np.concatenate(lv)
    rate = np.concatenate([rate10(v) for v in lv])
    g = tg.to_numpy().astype(np.float64)
    r = rate10(g)
    sg, sr = float(np.std(lvl)), float(np.std(rate))
    out = []
    for gt, rt in zip(g, r):
        d = np.sqrt(((lvl - gt) / sg) ** 2 + (w * (rate - rt) / sr) ** 2)
        out.append([(str(scen[j]), int(yrs[j]), int(j)) for j in np.argsort(d, kind="stable")[:k]])
    return out


def _shares(table, pool):
    n = sum(len(rows) for rows in table)
    return {s: round(sum(1 for rows in table for x in rows if x[0] == s) / n, 4) for s in pool}


def patched_table(libs, pool, tg, k):
    if k != KTEMP:
        return _ORIG(libs, pool, tg, k)
    new = rate_table(libs, pool, tg, k)
    old = _ORIG(libs, pool, tg, k)
    yrs = tg.index.to_numpy()
    same = [len({x[2] for x in a} & {x[2] for x in b}) / k for a, b in zip(new, old)]
    for lab, sl in (("all", slice(None)), ("2015-2044", slice(0, 30)), ("2045-2074", slice(30, 60)), ("2075-2100", slice(60, None))):
        print(f"SHARES W={W:g} {lab} new {_shares(new[sl], pool)} parent {_shares(old[sl], pool)} "
              f"overlap {float(np.mean(same[sl])):.3f}", flush=True)
    print(f"RATE target r 2015 {rate10(tg.to_numpy())[0]:.4f} 2060 {rate10(tg.to_numpy())[45]:.4f} "
          f"2100 {rate10(tg.to_numpy())[-1]:.4f} K/yr; years {int(yrs[0])}-{int(yrs[-1])}", flush=True)
    return new


taxis.analog_table = patched_table
import dfls_span as D  # noqa: E402

D.analog_table = patched_table  # dfls_span bound the name at import; make sure the patched one is used
import dfls_month as M  # noqa: E402

STEM = "r" + M.STEM + "_w%02d" % round(W * 10)  # rm20_pool45_gspan_w05
NAME = f"climx_dfls_{STEM}_r1.parquet"
M.STEM, M.NAME = STEM, NAME
D.STEM, D.NAME = STEM, NAME


def check0() -> None:
    """W=0 must reproduce taxis.analog_table exactly on 3 target years (span GMT of ssp245, as the plan uses)."""
    from analog import TRAIN_SSPS, load_lib, target_gmt
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    bad = 0
    for target in ("ssp245", "ssp370", "ssp126"):
        pool = [s for s in TRAIN_SSPS if s != target]
        tg, _ = target_gmt(libs, target, pool)
        L, Gs, B, GB = D.scen_levels(libs, pool)
        _, _, gspan = D.span_level(libs, target, pool, L, Gs, B, GB)
        tg = tg.copy()
        tg[:] = gspan
        sel = [0, 45, 85]
        sub = tg.iloc[sel]
        a = rate_table(libs, pool, tg, KTEMP, w=0.0)
        b = _ORIG(libs, pool, sub, KTEMP)
        for i, t in enumerate(sel):
            ok = a[t] == b[i]
            bad += not ok
            print(f"CHECK0 {target} {int(tg.index[t])} W=0 table == taxis.analog_table: {ok}", flush=True)
    if bad:
        print(f"CHECK0 FAIL {bad} differ", flush=True)
        raise SystemExit(3)
    print("CHECK0 PASS", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "check0":
        check0()
    elif mode == "plan":
        import json
        print("PLAN", json.dumps(M.plan_m(sys.argv[2])[-1]), flush=True)
    elif mode == "run":
        M.run(sys.argv[2], int(sys.argv[3]))
    elif mode == "loso":
        D.loso()
    elif mode == "write":
        D.write()
    else:
        raise SystemExit(__doc__)
