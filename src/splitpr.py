"""I1 split-pool precipitation (brief 20261119; field-level combination allowed by host topic 757704).

One emulator, KPR members per target year. Member m takes tas/tasmax/tasmin from the T1 analog template
(m mod 45 of the K45 GMT-nearest SSP years, unchanged) and pr from the m-th GMT-nearest year of the
historical + training-SSP pool. No scored index mixes pr with temperature, so the temperature indices equal
T1's and the six precipitation indices are the unweighted member mean over the KPR pr templates, each on the
test time axis (2100 = 364 days; 364-day template years padded to 365 for earlier target years).

usage: python splitpr.py run <target> <kpr> <nworkers>   (target ssp126 | ssp370 | ssp245)
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS
from taxis import FULL_DAYS, LAST_YEAR, OUT as TAXIS, _init, analog_table, run_task
import scoring as S

PR = [INDEX_COLS.index(c) for c in ("Rx5day", "CDD", "CWD", "R95p", "R10mm", "SDII")]
OUT = DERIVED / "splitpr"


def days_in(scen: str, year: int) -> int:
    """Days of a stored year: 2100 of every SSP file and historical 2014 hold 364 days (plan FINDING TIME-AXIS)."""
    return FULL_DAYS - 1 if year == LAST_YEAR or (scen == "historical" and year == 2014) else FULL_DAYS


def run(target: str, kpr: int, nw: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    t1 = np.load(TAXIS / f"pred_{target}_taxis_k45.npy")
    prpool = ["historical"] + pool
    table = analog_table(libs, prpool, tg, kpr)
    years = tg.index.to_numpy()
    want = {}
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for scen, y, _ in rows:
            if days_in(scen, y) != nd:
                want[(scen, y, nd)] = None
    print(f"{target} kpr={kpr}: {len(want)} template-years to regenerate", flush=True)
    with Pool(nw, initializer=_init) as p:
        for task, res in p.imap_unordered(run_task, sorted(want)):
            if isinstance(res, str):
                raise RuntimeError(f"task {task} failed:\n{res}")
            want[task] = res
    lib_idx = np.concatenate([libs[s]["idx"] for s in prpool])
    pred = t1.copy()
    for t, rows in enumerate(table):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        members = [want[(s, y, nd)] if (s, y, nd) in want else lib_idx[j] for s, y, j in rows]
        pred[t][PR] = np.mean([m[PR] for m in members], axis=0, dtype=np.float32)
    assert np.isfinite(pred).all()
    tmp_cols = [i for i in range(len(INDEX_COLS)) if i not in PR]
    assert np.array_equal(pred[:, tmp_cols], t1[:, tmp_cols]), "temperature indices must equal T1"
    out = OUT / f"pred_{target}_splitpr_k{kpr}.npy"
    np.save(out, pred)
    info = {"target": target, "kpr": kpr, "regenerated": [list(x) for x in sorted(want)]}
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        info["t1"] = S.per_index_scores(gt, t1)
        info["splitpr"] = S.per_index_scores(gt, pred)
        info["t1_mean"] = float(np.mean(list(info["t1"].values())))
        info["splitpr_mean"] = float(np.mean(list(info["splitpr"].values())))
        print("EVAL %s kpr%d t1 %.5f splitpr %.5f" % (target, kpr, info["t1_mean"], info["splitpr_mean"]))
        print(" ".join(f"{INDEX_COLS[c]}:{info['t1'][INDEX_COLS[c]]:.3f}>{info['splitpr'][INDEX_COLS[c]]:.3f}" for c in PR))
    (OUT / f"info_{target}_kpr{kpr}.json").write_text(json.dumps(info, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    assert sys.argv[1] == "run", __doc__
    run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
