"""Warming-level analog emulator with pattern-scaled correction of the daily fields.

Realization r of target year y = daily fields of analog training year a_r(y) (the r-th nearest by
smoothed GMT, as in analog.py), corrected on the DAILY fields for the residual warming-level gap
d = g(y) - level(a_r):
    tas, tasmax, tasmin  += slope_T(cell, var) * d
    pr                   *= exp(slope_logP(cell) * d)
slopes are per-cell least-squares slopes of annual means (log annual mean for pr) on smoothed GMT
over the pool years (training data only). Official indices are then computed on the corrected
fields; the prediction is the unweighted mean over realizations.

Usage: python gen_shift.py <plan.npz> <outdir> <n_workers>
plan.npz holds: tasks (n,4) int [t_index, target_year, pool_scen_id, pool_year], delta (n,) float,
scens (pool scenario names), slopes (4,192,288) float32 for tas,tasmax,tasmin,logpr.
"""
from __future__ import annotations

import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from common import OfficialIndexer, annual_index_maps, open_daily
from index_lib import _year_slice

_S: dict = {}


def _init(plan_path: str) -> None:
    z = np.load(plan_path, allow_pickle=True)
    _S["scens"] = [str(s) for s in z["scens"]]
    _S["slopes"] = z["slopes"]
    _S["indexer"] = OfficialIndexer()
    _S["ds"] = {}


def run(args: tuple[int, int, int, int, int, float, str]) -> str:
    """Compute indices for one corrected realization-year and save it."""
    i, t, ty, sid, py, delta, outdir = args
    out = Path(outdir) / f"{i:06d}.npy"
    if out.exists():
        return f"skip {i}"
    try:
        t0 = time.time()
        scen = _S["scens"][sid]
        if scen not in _S["ds"]:
            _S["ds"][scen] = open_daily(scen)
        ds = _year_slice(_S["ds"][scen], py)
        sl = _S["slopes"]
        for k, v in enumerate(["tas", "tasmax", "tasmin"]):
            ds[v] = ds[v] + (sl[k] * delta).astype(np.float32)[None]
            ds[v].attrs["units"] = "K"
        attrs = dict(ds["pr"].attrs)
        ds["pr"] = ds["pr"] * np.exp(sl[3] * delta).astype(np.float32)[None]
        ds["pr"].attrs = attrs
        # The analog year's own calendar is relabelled to the target year so outputs index by `ty`.
        idx = annual_index_maps(_S["indexer"], ds, py)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, idx)
        tmp.rename(out)
        return f"ok {i} t={t} {scen}:{py} d={delta:+.3f} {time.time() - t0:.1f}s nonfinite={int((~np.isfinite(idx)).sum())}"
    except Exception:
        return f"FAIL {i}\n{traceback.format_exc()}"


def main() -> None:
    plan, outdir, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
    Path(outdir).mkdir(parents=True, exist_ok=True)
    z = np.load(plan, allow_pickle=True)
    tasks = [(i, int(a[0]), int(a[1]), int(a[2]), int(a[3]), float(d), outdir)
             for i, (a, d) in enumerate(zip(z["tasks"], z["delta"]))]
    # Rank-major order: every target year gets its nearest analogs first, so a partial run already
    # yields complete K-member ensembles for K = number of finished ranks.
    per_t = len(tasks) // len(set(t[1] for t in tasks))
    tasks.sort(key=lambda a: (a[0] % per_t, a[1]))
    with Pool(nw, initializer=_init, initargs=(plan,)) as pool:
        for msg in pool.imap_unordered(run, tasks, chunksize=1):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
