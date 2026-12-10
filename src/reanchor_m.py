"""Re-anchored analog ensemble with a historical+SSP template pool (brief I4).

For each target year, select the K nearest-GMT template years from historical plus
all training SSPs. Replace each template's scenario-specific annual level with the
pooled per-cell GMT regression, then compute official indices on corrected daily
fields. The full job evaluates K in {90, 180} on the two holdout scenarios.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from analog import SMOOTH, TRAIN_SSPS, load_lib, smoothed_gmt, target_gmt
from common import OfficialIndexer, annual_index_maps, open_daily
from index_lib import PREPEND_DAYS
import scoring as S

FULL_DAYS = 365
LAST_YEAR = 2100
CHUNK_CELLS = 50_000
T1_TWO_HOLDOUT = 0.08497584574666157
_STATE: dict = {}


def _level(means: np.ndarray) -> np.ndarray:
    out = means.astype(np.float64).copy()
    out[:, 3] = np.log(np.maximum(out[:, 3], 1e-12))
    return out


def _running(rec: np.ndarray) -> np.ndarray:
    shp = rec.shape
    flat = rec.reshape(shp[0], -1)
    out = np.empty(flat.shape, dtype=np.float32)
    half = SMOOTH // 2
    min_periods = SMOOTH // 2 + 1
    for lo in range(0, flat.shape[1], CHUNK_CELLS):
        hi = min(lo + CHUNK_CELLS, flat.shape[1])
        values = flat[:, lo:hi].astype(np.float64)
        valid = np.isfinite(values)
        filled = np.where(valid, values, 0.0)
        count_prefix = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(valid, axis=0)])
        sum_prefix = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(filled, axis=0)])
        rows = np.arange(values.shape[0])
        left = np.maximum(rows - half, 0)
        right = np.minimum(rows + half + 1, values.shape[0])
        counts = count_prefix[right] - count_prefix[left]
        sums = sum_prefix[right] - sum_prefix[left]
        rolled = np.full(values.shape, np.nan, dtype=np.float64)
        np.divide(sums, counts, out=rolled, where=counts >= min_periods)
        out[:, lo:hi] = rolled.astype(np.float32)
    return out.reshape(shp)


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell OLS with finite-pair masking; y is (year,4,lat,lon)."""
    n, nvar = y.shape[0], y.shape[1]
    spatial = y.shape[2:]
    cells = int(np.prod(spatial))
    a = np.empty((nvar, cells), dtype=np.float32)
    b = np.empty((nvar, cells), dtype=np.float32)
    xf = x.astype(np.float64)
    for var in range(nvar):
        values = y[:, var].reshape(n, cells)
        for lo in range(0, cells, CHUNK_CELLS):
            hi = min(lo + CHUNK_CELLS, cells)
            v = values[:, lo:hi].astype(np.float64)
            valid = np.isfinite(v) & np.isfinite(xf[:, None])
            vv = np.where(valid, v, 0.0)
            xv = np.where(valid, xf[:, None], 0.0)
            cnt = valid.sum(axis=0)
            sx = xv.sum(axis=0)
            sy = vv.sum(axis=0)
            sxx = (xv * xv).sum(axis=0)
            sxy = (xv * vv).sum(axis=0)
            den = cnt * sxx - sx * sx
            slope = np.divide(cnt * sxy - sx * sy, den, out=np.zeros_like(den), where=den > 0)
            intercept = np.divide(sy - slope * sx, cnt, out=np.zeros_like(cnt, dtype=np.float64), where=cnt > 0)
            b[var, lo:hi] = slope.astype(np.float32)
            a[var, lo:hi] = intercept.astype(np.float32)
    return a.reshape(nvar, *spatial), b.reshape(nvar, *spatial)


def _save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, arr)
    os.replace(tmp, path)


def _save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp, path)


def _pool_sm(libs: dict, pool: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenated template running levels and each scenario's pool offsets."""
    hist_lvl = _level(libs["historical"]["mean"])
    chunks = [_running(hist_lvl)]
    lengths = [len(hist_lvl)]
    for scen in pool[1:]:
        rec = np.concatenate([hist_lvl, _level(libs[scen]["mean"])], axis=0)
        chunks.append(_running(rec)[-len(libs[scen]["mean"]):])
        lengths.append(len(libs[scen]["mean"]))
    starts = np.cumsum([0] + lengths[:-1], dtype=np.int64)
    return np.concatenate(chunks, axis=0).astype(np.float32), starts, np.asarray(lengths, dtype=np.int64)


def _template_gmt(libs: dict, pool: list[str]) -> np.ndarray:
    return np.concatenate([smoothed_gmt(libs, scen) for scen in pool])


def _pool_years(libs: dict, pool: list[str]) -> tuple[np.ndarray, np.ndarray]:
    starts = np.asarray([int(libs[s]["years"][0]) for s in pool], dtype=np.int64)
    lengths = np.asarray([len(libs[s]["years"]) for s in pool], dtype=np.int64)
    return starts, lengths


def plan(target: str, kmax: int, step: int, out: Path) -> None:
    if target not in TRAIN_SSPS:
        raise ValueError(f"target must be one of {TRAIN_SSPS}")
    if kmax <= 0 or step <= 0:
        raise ValueError("kmax and step must be positive")
    train = [s for s in TRAIN_SSPS if s != target]
    pool = ["historical"] + train
    libs = {s: load_lib(s) for s in pool}
    tg, info = target_gmt(libs, target, train)
    tg = tg[(tg.index - tg.index[0]) % step == 0]
    if len(tg) == 0:
        raise RuntimeError("year stride selected no target years")

    x = np.concatenate([smoothed_gmt(libs, s) for s in pool])
    y = np.concatenate([_level(libs[s]["mean"]) for s in pool], axis=0)
    a, b = _ols(x, y)
    sm, sm_starts, sm_lengths = _pool_sm(libs, pool)
    year_starts, year_lengths = _pool_years(libs, pool)
    template_gmt = _template_gmt(libs, pool)

    rows = []
    target_gmt_values = []
    cumulative_lengths = np.cumsum(year_lengths)
    for t, (target_year, gmt_value) in enumerate(zip(tg.index.to_numpy(), tg.to_numpy())):
        order = np.argsort(np.abs(template_gmt - gmt_value), kind="stable")[:kmax]
        for j in order:
            sid = int(np.searchsorted(cumulative_lengths, j, side="right"))
            pool_year = int(year_starts[sid] + j - int(sm_starts[sid]))
            rows.append([t, int(target_year), sid, pool_year])
            target_gmt_values.append(float(gmt_value))
    tasks = np.asarray(rows, dtype=np.int64)
    sm_path = out.with_name(out.stem + "_sm.npy")
    _save_npy(sm_path, sm)
    _save_npz(
        out,
        tasks=tasks,
        target_gmt=np.asarray(target_gmt_values, dtype=np.float64),
        pool_scenarios=np.asarray(pool),
        pool_year_starts=year_starts,
        pool_year_lengths=year_lengths,
        sm_path=str(sm_path.resolve()),
        sm_starts=sm_starts,
        sm_lengths=sm_lengths,
        a=a,
        b=b,
        years=tg.index.to_numpy(),
        target=target,
        kmax=kmax,
        step=step,
        train=np.asarray(train),
        mode="reanchor_m_taxis",
    )
    print(
        f"PLAN target={target} years={len(tg)} kmax={kmax} tasks={len(tasks)} "
        f"pool={pool} sm={sm_path}"
    )
    print("GMT_INFO " + json.dumps(info, sort_keys=True))


def _fit_axis(ds: xr.Dataset, year: int, ndays: int) -> xr.Dataset:
    """Fit a source year to the target calendar axis, retaining prepend days."""
    n = int((ds["time"].dt.year == year).sum())
    if n == ndays:
        return ds
    if n == ndays + 1:
        return ds.isel(time=slice(0, -1))
    if n == ndays - 1:
        last = ds.isel(time=[-1])
        next_time = last["time"] + pd.Timedelta(days=1)
        return xr.concat([ds, last.assign_coords(time=next_time)], dim="time")
    raise ValueError(f"year {year}: {n} days cannot become {ndays}")


def _init_worker(plan_path: str) -> None:
    with np.load(plan_path, allow_pickle=True) as z:
        state = {
            "pool": [str(s) for s in z["pool_scenarios"]],
            "year_starts": z["pool_year_starts"].astype(np.int64),
            "sm_starts": z["sm_starts"].astype(np.int64),
            "a": z["a"],
            "b": z["b"],
            "indexer": OfficialIndexer(),
            "daily": {},
        }
        state["sm"] = np.load(str(z["sm_path"]), mmap_mode="r")
    _STATE.clear()
    _STATE.update(state)


def _apply_annual(ds: xr.Dataset, delta: np.ndarray) -> None:
    for var_index, var in enumerate(("tas", "tasmax", "tasmin")):
        data = ds[var].transpose("time", "lat", "lon")
        attrs = dict(data.attrs)
        attrs["units"] = "K"
        ds[var] = data.copy(data=(data.values + delta[var_index][None, :, :]).astype(data.dtype))
        ds[var].attrs = attrs
    data = ds["pr"].transpose("time", "lat", "lon")
    attrs = dict(data.attrs)
    ds["pr"] = data.copy(data=(data.values * np.exp(delta[3])[None, :, :]).astype(data.dtype))
    ds["pr"].attrs = attrs


def _run_one(task: tuple) -> str:
    index, target_pos, target_year, sid, pool_year, gmt_value, outdir = task
    out = Path(outdir) / f"{index:06d}.npy"
    if out.exists():
        return f"skip {index}"
    started = time.time()
    try:
        scen = _STATE["pool"][sid]
        if scen not in _STATE["daily"]:
            _STATE["daily"][scen] = open_daily(scen)
        source = _STATE["daily"][scen]
        ds = source.year(int(pool_year), PREPEND_DAYS)
        wanted_days = FULL_DAYS - 1 if int(target_year) == LAST_YEAR else FULL_DAYS
        ds = _fit_axis(ds, int(pool_year), wanted_days)
        sm_index = int(_STATE["sm_starts"][sid] + pool_year - _STATE["year_starts"][sid])
        template_level = _STATE["sm"][sm_index]
        delta = _STATE["a"] + _STATE["b"] * float(gmt_value) - template_level
        _apply_annual(ds, delta)
        indices = annual_index_maps(_STATE["indexer"], ds, int(pool_year))
        if not np.isfinite(indices).all():
            raise RuntimeError(f"non-finite official indices for task {index}")
        _save_npy(out, indices.astype(np.float32, copy=False))
        return (
            f"ok {index} target={target_year}:{target_pos} template={scen}:{pool_year} "
            f"axis={wanted_days}d |d_tx|={np.median(np.abs(delta[1])):.3f} "
            f"elapsed={time.time() - started:.1f}s"
        )
    except Exception:
        return f"FAIL {index}\n{traceback.format_exc()}"


def run(plan_path: str, outdir: str, workers: int) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(plan_path, allow_pickle=True) as z:
        tasks = [
            (
                i,
                int(row[0]),
                int(row[1]),
                int(row[2]),
                int(row[3]),
                float(g),
                str(out),
            )
            for i, (row, g) in enumerate(zip(z["tasks"], z["target_gmt"]))
        ]
    failures = 0
    with Pool(workers, initializer=_init_worker, initargs=(str(plan_path),)) as pool:
        for message in pool.imap_unordered(_run_one, tasks, chunksize=1):
            print(message, flush=True)
            failures += int(message.startswith("FAIL"))
    if failures:
        raise SystemExit(f"{failures} tasks failed")


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def collect(plan_path: str, outdir: str, ks: list[int], summary_path: str) -> None:
    out = Path(outdir)
    with np.load(plan_path, allow_pickle=True) as z:
        tasks = z["tasks"].astype(np.int64)
        years = z["years"].astype(np.int64)
        target = str(z["target"])
        pool = [str(s) for s in z["pool_scenarios"]]
        kmax = int(z["kmax"])
    ks = sorted(set(int(k) for k in ks))
    if not ks or ks[-1] > kmax or ks[0] <= 0:
        raise ValueError(f"K list {ks} is incompatible with kmax={kmax}")
    nt = len(years)
    if len(tasks) != nt * kmax:
        raise RuntimeError(f"task count {len(tasks)} != {nt}*{kmax}")
    missing = [i for i in range(len(tasks)) if not (out / f"{i:06d}.npy").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(tasks)} outputs missing")

    libs = {s: load_lib(s) for s in pool}
    if target not in libs:
        libs[target] = load_lib(target)
    shifted_sums = {k: np.zeros((nt, 15, 192, 288), dtype=np.float64) for k in ks}
    native_sums = {k: np.zeros((nt, 15, 192, 288), dtype=np.float64) for k in ks}
    for index, row in enumerate(tasks):
        target_pos = int(row[0])
        member = index % kmax
        shifted = np.load(out / f"{index:06d}.npy")
        scen = pool[int(row[2])]
        pool_year = int(row[3])
        native = libs[scen]["idx"][pool_year - int(libs[scen]["years"][0])]
        for k in ks:
            if member < k:
                shifted_sums[k][target_pos] += shifted
                native_sums[k][target_pos] += native
    truth = libs[target]["idx"][years - int(libs[target]["years"][0])]
    results = {}
    for k in ks:
        shifted_pred = (shifted_sums[k] / float(k)).astype(np.float32)
        native_pred = (native_sums[k] / float(k)).astype(np.float32)
        shifted = S.per_index_scores(truth, shifted_pred)
        native = S.per_index_scores(truth, native_pred)
        shifted_mean = float(np.mean([v for v in shifted.values() if np.isfinite(v)]))
        native_mean = float(np.mean([v for v in native.values() if np.isfinite(v)]))
        results[str(k)] = {
            "shifted_mean": shifted_mean,
            "native_unshifted_mean": native_mean,
            "delta_vs_native_unshifted": shifted_mean - native_mean,
            "shifted_per_index": {
                name: (float(value) if np.isfinite(value) else None)
                for name, value in shifted.items()
            },
            "native_unshifted_per_index": {
                name: (float(value) if np.isfinite(value) else None)
                for name, value in native.items()
            },
        }
        print(
            f"SUMMARY target={target} k={k} shifted={shifted_mean:.8f} "
            f"native_unshifted={native_mean:.8f} delta={shifted_mean-native_mean:+.8f}",
            flush=True,
        )
    payload = {
        "target": target,
        "years": years.tolist(),
        "ks": ks,
        "k_results": results,
        "t1_two_holdout_reference": T1_TWO_HOLDOUT,
    }
    _save_json(Path(summary_path), payload)
    print(f"wrote {summary_path}")


def select(summary_126: str, summary_370: str, out_path: str) -> None:
    with Path(summary_126).open() as handle:
        s126 = json.load(handle)
    with Path(summary_370).open() as handle:
        s370 = json.load(handle)
    ks126 = set(s126["k_results"])
    ks370 = set(s370["k_results"])
    common = sorted(ks126 & ks370, key=int)
    if not common:
        raise RuntimeError("holdout summaries have no common K")
    means = {
        k: (
            float(s126["k_results"][k]["shifted_mean"]),
            float(s370["k_results"][k]["shifted_mean"]),
        )
        for k in common
    }
    two_holdout = {k: (a + b) / 2.0 for k, (a, b) in means.items()}
    selected = min(common, key=lambda k: (-two_holdout[k], int(k)))
    selected_mean = float(two_holdout[selected])
    verdict = "PROGRESS" if selected_mean > T1_TWO_HOLDOUT else "NO-PROGRESS"
    payload = {
        "selected_k": int(selected),
        "selected_shifted_two_holdout_mean": selected_mean,
        "reference_t1_two_holdout_mean": T1_TWO_HOLDOUT,
        "verdict": verdict,
        "falsifier": "selected shifted 2-holdout mean <= 0.08497584574666157",
        "per_k": {
            k: {
                "ssp126_shifted_mean": means[k][0],
                "ssp370_shifted_mean": means[k][1],
                "shifted_two_holdout_mean": two_holdout[k],
            }
            for k in common
        },
    }
    _save_json(Path(out_path), payload)
    print(
        f"SELECT K={selected} shifted_two_holdout={selected_mean:.8f} "
        f"reference={T1_TWO_HOLDOUT:.8f} verdict={verdict}"
    )
    print(f"wrote {out_path}")


def smoke(target: str, scratch: str) -> None:
    root = Path(scratch)
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "plan.npz"
    outdir = root / "out"
    plan(target, 1, 160, plan_path)
    run(str(plan_path), str(outdir), 2)
    with np.load(plan_path, allow_pickle=True) as z:
        pool = [str(s) for s in z["pool_scenarios"]]
        sm_path = str(z["sm_path"])
        tasks = z["tasks"]
        sm_starts = z["sm_starts"]
    if "historical" not in pool:
        raise AssertionError("historical template scenario missing")
    hist = load_lib("historical")
    expected = _running(_level(hist["mean"]))
    actual = np.load(sm_path, mmap_mode="r")[: int(sm_starts[1])]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)
    outputs = sorted(outdir.glob("*.npy"))
    if len(outputs) != len(tasks):
        raise AssertionError(f"expected {len(tasks)} outputs, found {len(outputs)}")
    for path in outputs:
        if not np.isfinite(np.load(path, mmap_mode="r")).all():
            raise AssertionError(f"non-finite output {path}")
    print(f"SMOKE PASS target={target} tasks={len(tasks)} outputs={len(outputs)} finite=yes")


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "plan" and len(sys.argv) == 6:
        plan(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5]))
    elif command == "run" and len(sys.argv) == 5:
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif command == "collect" and len(sys.argv) == 6:
        collect(sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")], sys.argv[5])
    elif command == "select" and len(sys.argv) == 5:
        select(sys.argv[2], sys.argv[3], sys.argv[4])
    elif command == "smoke" and len(sys.argv) == 4:
        smoke(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(
            "usage: reanchor_m.py {plan|run|collect|select|smoke} ..."
        )


if __name__ == "__main__":
    main()
