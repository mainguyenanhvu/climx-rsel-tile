"""fqdm realizations on the test time axis (see taxis.py for the 364-day year 2100).

Reuses the finished fqdm run (out_<tag>_m<M>_s<stride>) and regenerates only the realization-years
whose day count differs from the target year's: templates of target year 2100 lose their last day
after the quantile-delta mapping; a 364-day template of an earlier target year gets it repeated.

Usage: python taxis_fqdm.py <test|ssp126|ssp370> <M> <stride> <n_workers>
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import fqdm as F
from common import INDEX_COLS, SCEN_YEARS, annual_index_maps, open_daily
from index_lib import _year_slice
import scoring as S
from taxis import FULL_DAYS, LAST_YEAR, fit_axis


def _one(args: tuple) -> str:
    i, ty, sid, py, delta, nd, outdir = args
    out = Path(outdir) / f"{i:06d}.npy"
    if out.exists():
        return f"skip {i}"
    try:
        t0 = time.time()
        scen = F._S["scens"][sid]
        if scen not in F._S["ds"]:
            F._S["ds"][scen] = open_daily(scen)
        ds = F.map_year(_year_slice(F._S["ds"][scen], py), py, delta, F._S["b"], F._S["bf"])
        idx = annual_index_maps(F._S["indexer"], fit_axis(ds, py, nd), py)
        tmp = out.with_name(out.stem + ".tmp.npy")
        np.save(tmp, idx)
        tmp.rename(out)
        return f"ok {i} ty={ty} {scen}:{py} -> {nd}d {time.time() - t0:.1f}s nonfinite={int((~np.isfinite(idx)).sum())}"
    except Exception:
        return f"FAIL {i}\n{traceback.format_exc()}"


def main(target: str, m: int, stride: int, nw: int) -> None:
    tag, train, tg, rows, deltas, _ = F._plan(target, m, stride)
    src = F.FQ / f"out_{tag}_m{m}_s{stride}"
    assert len(list(src.glob("[0-9]*.npy"))) == len(rows), "fqdm run incomplete"
    new = F.FQ / f"out_{tag}_m{m}_s{stride}_taxis"
    new.mkdir(exist_ok=True)
    tasks = []
    for i, (a, d) in enumerate(zip(rows, deltas)):
        ty, py = int(a[1]), int(a[3])
        nd = FULL_DAYS - 1 if ty == LAST_YEAR else FULL_DAYS
        if (FULL_DAYS - 1 if py == LAST_YEAR else FULL_DAYS) != nd:
            tasks.append((i, ty, int(a[2]), py, float(d), nd, str(new)))
    print(f"{tag}: {len(tasks)} of {len(rows)} realization-years to regenerate", flush=True)
    nfail = 0
    with Pool(nw, initializer=F._init, initargs=(str(F.OUT / f"fqdm_{tag}.npz"), train)) as pool:
        for msg in pool.imap_unordered(_one, tasks, chunksize=1):
            nfail += msg.startswith("FAIL")
            print(msg, flush=True)
    if nfail:
        raise SystemExit(f"FAIL {nfail} realization-years failed")
    redo = {t[0] for t in tasks}
    nt = len(tg)
    tot = np.zeros((nt, 15, F.NLAT, F.NLON))
    cnt = np.zeros(nt)
    for i, a in enumerate(rows):
        tot[a[0]] += np.load((new if i in redo else src) / f"{i:06d}.npy")
        cnt[a[0]] += 1
    pred = (tot / cnt[:, None, None, None]).astype(np.float32)
    assert np.isfinite(pred).all()
    out = F.FQ / f"pred_{tag}_m{m}_s{stride}_taxis.npy"
    np.save(out, pred)
    info = {"target": tag, "regenerated": len(tasks)}
    if tag != "test":
        from analog import load_lib
        yrs = list(SCEN_YEARS[target])
        gt = load_lib(target)["idx"][[yrs.index(int(y)) for y in tg.index]]
        base = np.load(F.FQ / f"pred_{tag}_m{m}_s{stride}.npy")
        info["fqdm"] = S.per_index_scores(gt, base)
        info["fqdm_taxis"] = S.per_index_scores(gt, pred)
        bm, tm = (float(np.mean(list(info[k].values()))) for k in ("fqdm", "fqdm_taxis"))
        info["fqdm_mean"], info["fqdm_taxis_mean"] = bm, tm
        print("EVAL %s fqdm %.5f fqdm_taxis %.5f" % (target, bm, tm))
        print(" ".join(f"{c}:{info['fqdm'][c]:.3f}>{info['fqdm_taxis'][c]:.3f}" for c in INDEX_COLS))
    (F.FQ / f"info_{tag}_m{m}_s{stride}_taxis.json").write_text(json.dumps(info, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
