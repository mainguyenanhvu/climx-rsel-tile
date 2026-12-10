"""Build a gen_shift.py task plan and collect its outputs.

plan:    python shift_plan.py plan <target> <k> <year_step> <out.npz>
         target = a training SSP (holdout: pool = the other two SSPs) or ssp245 (pool = all three).
collect: python shift_plan.py collect <plan.npz> <outdir> <k_list>
         holdout targets are scored against the library truth on the planned years for the shifted
         (gen_shift) and unshifted (library) analog means at each K.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from analog import TRAIN_SSPS, analog_plan, load_lib, pattern_slopes, target_gmt
import scoring as S


def plan(target: str, k: int, step: int, out: Path) -> None:
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    train = [s for s in TRAIN_SSPS if s != target]
    tg, info = target_gmt(libs, target, train)
    tg = tg[(tg.index - tg.index[0]) % step == 0]
    slopes = pattern_slopes(libs, ["historical"] + train)
    rows, deltas = analog_plan(libs, train, tg, k)
    np.savez(out, tasks=rows, delta=deltas, scens=np.array(train), slopes=slopes,
             years=tg.index.to_numpy(), target=target, k=k)
    print(f"{len(rows)} tasks, |delta| median {np.median(np.abs(deltas)):.3f} max {np.abs(deltas).max():.3f}; taus {info['taus']}")


def collect(plan_path: str, outdir: str, ks: list[int]) -> None:
    z = np.load(plan_path, allow_pickle=True)
    target, years, rows = str(z["target"]), z["years"], z["tasks"]
    scens = [str(s) for s in z["scens"]]
    libs = {s: load_lib(s) for s in set(scens) | ({target} if target in TRAIN_SSPS else set())}
    nt = len(years)
    per_t = len(rows) // nt
    kmax = max(ks)
    ids = np.arange(len(rows)).reshape(nt, per_t)[:, :kmax]
    missing = [i for i in ids.ravel() if not (Path(outdir) / f"{i:06d}.npy").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {ids.size} outputs missing for K={kmax}")
    shifted = np.stack([np.load(Path(outdir) / f"{i:06d}.npy") for i in ids.ravel()]).reshape(nt, kmax, 15, 192, 288)
    unshift = np.stack([libs[scens[rows[i][2]]]["idx"][rows[i][3] - libs[scens[rows[i][2]]]["years"][0]]
                        for i in ids.ravel()]).reshape(nt, kmax, 15, 192, 288)
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"][years - libs[target]["years"][0]]
        for k in ks:
            a = S.per_index_scores(gt, shifted[:, :k].mean(1))
            b = S.per_index_scores(gt, unshift[:, :k].mean(1))
            print(f"k={k} shifted {np.mean(list(a.values())):.5f} unshifted {np.mean(list(b.values())):.5f}")
            print("  shifted   ", {n: round(v, 3) for n, v in a.items()})
            print("  unshifted ", {n: round(v, 3) for n, v in b.items()})
    else:
        for k in ks:
            out = Path(plan_path).with_name(f"pred_{target}_shift_k{k}.npy")
            np.save(out, shifted[:, :k].mean(1).astype(np.float32))
            print("wrote", out)


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
    else:
        collect(sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")])
