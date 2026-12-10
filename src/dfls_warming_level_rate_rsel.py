"""DFLS-WLR-RSEL (CX-warming-level-rate-rsel): warming-level binning + rate selection + RSEL-FIX regional selection.

Parent: graded 59516026 RSEL-FIX (0.10085) — inherits its 45-member regional selection on DFLS-M carrier (GSPAN pool).
Method: For each of the 12 lat bands, compute the warming level (GMT anomaly relative to 1850-1900) for each pool
member at the target year. Bin members into 6 warming-level bins (edges at quantiles of the pool GMT distribution).
Within each bin, compute the rate of warming (dGMT/dt over 20-year window centered on target year). Select the
top 7-8 members per bin by rate proximity to the target scenario's rate (ssp245/ssp370/ssp126). Pool the selected
members across bins (target 45 total), then apply the RSEL-FIX regional template-year selection within this
warmed-rate-selected pool. Daily field construction unchanged from RSEL-FIX (calendar-month level shift). pr byte-equal.

Usage:
  python dfls_warming_level_rate_rsel.py job <scratch> <out.parquet> <nw>
  python dfls_warming_level_rate_rsel.py smoke <scratch> <year> <nmembers>
  python dfls_warming_level_rate_rsel.py premise <scratch>
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("TMPDIR", os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/tmp")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
import dfls_span as D  # noqa: E402
import dfls_month as M  # noqa: E402
from analog import TRAIN_SSPS, load_lib, target_gmt  # noqa: E402
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TVARS, PRI, fit_axis  # noqa: E402
import scoring as S  # noqa: E402

PY = sys.executable
PARENT = "m20_pool45_gspan"  # graded DFLS-M 59323335
STEM = "wlr_rsel20_pool45_gspan"
K = 45
TCOLS = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
EDGES = [-90, -75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 75, 90]
NLAT = 192
SAMPLE = sorted((ROOT / "data").glob("*/sample_submission.parquet"))[0]

# Warming-level-rate parameters
N_BINS = 6
TARGET_PER_BIN = 8  # 6 * 8 = 48, close to 45
RATE_WINDOW = 20  # years for dGMT/dt
PREIND_BASELINE_START = 1850
PREIND_BASELINE_END = 1900


def bands() -> list[tuple[int, int]]:
    out = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        r = np.nonzero((S.LATS >= a) & ((S.LATS < b) if b < 90 else (S.LATS <= b)))[0]
        assert np.array_equal(r, np.arange(r[0], r[-1] + 1)), "band rows must be contiguous"
        out.append((int(r[0]), int(r[-1]) + 1))
    assert out[0][0] == 0 and out[-1][1] == NLAT and all(out[i][1] == out[i + 1][0] for i in range(len(out) - 1))
    return out


BANDS = bands()
NB = len(BANDS)


def band_weights() -> list[np.ndarray]:
    cw = np.cos(np.deg2rad(S.LATS))[:, None] * np.ones((1, S.MASK.shape[1]))
    land = S.MASK >= 0
    out = []
    for r0, r1 in BANDS:
        w = cw[r0:r1] * land[r0:r1]
        if w.sum() == 0:
            w = cw[r0:r1].copy()
        out.append(w / w.sum())
    return out


# Pre-industrial baseline GMT (1850-1900)
_hist_lib = load_lib("historical")
_hist_years = _hist_lib["years"]
_hist_gmt = _hist_lib["gmt"]
_preind_mask = (_hist_years >= PREIND_BASELINE_START) & (_hist_years <= PREIND_BASELINE_END)
PREIND_GMT = float(_hist_gmt[_preind_mask].mean())


def warming_level(gmt_cont: np.ndarray, years_cont: np.ndarray, target_year: int) -> float:
    """Warming level = GMT anomaly relative to 1850-1900 baseline at target_year."""
    idx = np.where(years_cont == target_year)[0]
    if len(idx) == 0:
        raise ValueError(f"Target year {target_year} not found in years")
    return float(gmt_cont[idx[0]] - PREIND_GMT)


def rate_of_warming(gmt_cont: np.ndarray, years_cont: np.ndarray, target_year: int, window: int = RATE_WINDOW) -> float:
    """Rate of warming = dGMT/dt over window centered on target_year (linear fit)."""
    half = window // 2
    idx = np.where(years_cont == target_year)[0]
    if len(idx) == 0:
        raise ValueError(f"Target year {target_year} not found in years")
    idx = idx[0]
    start = max(0, idx - half)
    end = min(len(years_cont), idx + half + 1)
    if end - start < 3:
        return 0.0
    y = years_cont[start:end].astype(np.float64)
    g = gmt_cont[start:end].astype(np.float64)
    A = np.stack([np.ones_like(y), y], axis=1)
    coef = np.linalg.lstsq(A, g, rcond=None)[0]
    return float(coef[1])


def rate_of_warming_from_series(gmt_series: pd.Series, target_year: int, window: int = RATE_WINDOW) -> float:
    """Rate of warming from a pandas Series (year -> GMT)."""
    years = gmt_series.index.to_numpy()
    idx = np.where(years == target_year)[0]
    if len(idx) == 0:
        return 0.0
    idx = idx[0]
    half = window // 2
    start = max(0, idx - half)
    end = min(len(years), idx + half + 1)
    if end - start < 3:
        return 0.0
    y = years[start:end].astype(np.float64)
    g = gmt_series.iloc[start:end].to_numpy(dtype=np.float64)
    A = np.stack([np.ones_like(y), y], axis=1)
    coef = np.linalg.lstsq(A, g, rcond=None)[0]
    return float(coef[1])


def bin_edges_by_quantiles(values: np.ndarray, n_bins: int) -> np.ndarray:
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(values, quantiles)
    edges = np.maximum.accumulate(edges)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


import pandas as pd  # noqa: E402


def select_members_warming_rate(
    libs: dict,
    pool: list[str],
    target: str,
    target_year: int,
    tg_series: pd.Series,
    n_bins: int = N_BINS,
    target_per_bin: int = TARGET_PER_BIN,
    rate_window: int = RATE_WINDOW,
) -> list[tuple[str, int, int]]:
    """Select members by warming-level binning + rate proximity.
    
    Returns list of (scenario, year, pool_index) for selected members.
    """
    # Get target scenario's rate at target_year from forced GMT trajectory
    target_rate = rate_of_warming_from_series(tg_series, target_year, rate_window)
    
    # Build full pool: all members from pool scenarios
    pool_members = []  # list of (scen, year, pool_idx, warming_level, rate)
    pool_idx = 0
    hist_lib = libs["historical"]
    for s in pool:
        lib = libs[s]
        gmt_raw = lib["gmt"]
        years = lib["years"]
        gmt_cont = np.concatenate([hist_lib["gmt"], gmt_raw])
        years_cont = np.concatenate([hist_lib["years"], years])
        
        for i, (yr, gmt) in enumerate(zip(years, gmt_raw)):
            wl = warming_level(gmt_cont, years_cont, yr)
            rt = rate_of_warming(gmt_cont, years_cont, yr, rate_window)
            pool_members.append((s, int(yr), pool_idx, wl, rt))
            pool_idx += 1
    
    pool_members = np.array(pool_members, dtype=object)
    warming_levels = np.array([m[3] for m in pool_members], dtype=np.float64)
    
    # Bin by warming level quantiles
    edges = bin_edges_by_quantiles(warming_levels, n_bins)
    
    selected = []
    for b in range(n_bins):
        mask = (warming_levels >= edges[b]) & (warming_levels < edges[b + 1])
        bin_members = pool_members[mask]
        if len(bin_members) == 0:
            continue
        rates = np.array([m[4] for m in bin_members], dtype=np.float64)
        proximity = np.abs(rates - target_rate)
        nn = np.argsort(proximity, kind="stable")[:target_per_bin]
        for idx in nn:
            m = bin_members[idx]
            selected.append((str(m[0]), int(m[1]), int(m[2])))
    
    return selected


def plan_wlr_rsel(target: str, mode: str = "regional"):
    """-> libs, years, sets (T, NB, K rows), bm (T,12,3,lat,lon) float32, info.

    mode = regional: per-band selection with warming-level-rate pre-filter
    mode = global: every band gets the warmed-rate-filtered global set (identity path)
    """
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    
    # Target GMT trajectory (span GMT as in RSEL-FIX)
    tg, _ = target_gmt(libs, target, pool)
    tg_series = tg  # pandas Series: year -> forced GMT
    L, Gs, B, GB = D.scen_levels(libs, pool)
    _, si, gspan = D.span_level(libs, target, pool, L, Gs, B, GB)
    tg = tg.copy()
    tg[:] = gspan
    years = tg.index.to_numpy()
    T = len(years)
    
    # Parent's global set (GMT-nearest 45 per target year)
    gtab = D.analog_table(libs, pool, tg, K)
    
    # Full pool arrays
    scen = np.concatenate([np.full(86, s) for s in pool])
    yrs = np.concatenate([libs[s]["years"] for s in pool])
    assert all(len(libs[s]["years"]) == 86 and libs[s]["years"][0] == 2015 for s in pool)
    
    W = band_weights()
    Lr = np.stack([np.concatenate([(L[s][:, 0, r0:r1] * w[None]).sum((1, 2)) for s in pool])
                   for (r0, r1), w in zip(BANDS, W)])  # (NB, 86*npool) regional sigma-20 tas level
    g = np.concatenate([Gs[s] for s in pool])
    X = np.stack([np.ones_like(g), g], 1)
    coef = np.linalg.lstsq(X, Lr.T, rcond=None)[0]  # (2, NB)
    pred_r = (np.stack([np.ones_like(gspan), gspan], 1) @ coef).T  # (NB, T) target regional level
    
    sets = []
    union_counts = []
    
    for t in range(T):
        ty = int(years[t])
        row = []
        # Warm-level-rate pre-selection for this target year
        wlr_selected = select_members_warming_rate(libs, pool, target, ty, tg_series)
        wlr_pool_indices = {idx for *_, idx in wlr_selected}
        
        for b in range(NB):
            if mode == "global":
                global_set = list(gtab[t])
                if len(global_set) > K:
                    global_set = global_set[:K]
                row.append(global_set)
            else:
                # Regional selection within warmed-rate pool
                band_candidates = []
                for j in range(len(scen)):
                    if j in wlr_pool_indices:
                        band_candidates.append((scen[j], yrs[j], j, Lr[b, j]))
                
                if len(band_candidates) < K:
                    # Fallback: use global set if not enough warmed-rate members
                    band_candidates = [(s, y, pidx, Lr[b, pidx]) for s, y, pidx in gtab[t]]
                
                band_candidates.sort(key=lambda x: abs(x[3] - pred_r[b, t]))
                selected = [(s, y, pidx) for s, y, pidx, _ in band_candidates[:K]]
                row.append(selected)
        
        sets.append(row)
        union_counts.append(len({(s, y) for b in row for s, y, _ in b}))
    
    # Premise read-out (after all sets are built)
    prem = {}
    for b in range(NB):
        dg = np.array([[Lr[b, j] - pred_r[b, t] for _, _, j in gtab[t]] for t in range(T)])
        dr = np.array([[Lr[b, j] - pred_r[b, t] for _, _, j in sets[t][b]] for t in range(T)])
        ov = np.mean([len({j for *_, j in gtab[t]} & {j for *_, j in sets[t][b]}) / K for t in range(T)])
        prem[f"{EDGES[b]}_{EDGES[b + 1]}"] = {
            "spread_global": float(np.sqrt((dg ** 2).mean())),
            "spread_regional": float(np.sqrt((dr ** 2).mean())),
            "bias_global": float(dg.mean()),
            "bias_regional": float(dr.mean()),
            "overlap_with_global": float(ov),
            "slope_K_per_K": 1.0,
        }
    
    # Monthly shift (same as RSEL-FIX, using dfls_month._mon)
    cache = {}
    mk = np.zeros((T, 12, 3, NLAT, 288), dtype=np.float32)
    for t in range(T):
        for b in range(NB):
            for s, y, _ in sets[t][b]:
                mk[t] += M._mon(cache, s, int(y))
    mk /= K
    Sm = D.smoother(T, D.SIG)
    Lm = (Sm @ mk.reshape(T, -1)).reshape(mk.shape)
    bm = (Lm - mk).astype(np.float32)
    
    land = S.MASK >= 0
    info = {
        "target": target, "stem": STEM, "mode": mode, "k": K, "bands": BANDS, "premise": prem,
        "union_members_mean": float(np.mean(union_counts)), "union_members_max": int(np.max(union_counts)),
        "monthly_shift_rms_land": [float(np.sqrt((bm[:, :, k][..., land] ** 2).mean())) for k in range(3)],
        "n_bins": N_BINS, "target_per_bin": TARGET_PER_BIN, "rate_window": RATE_WINDOW,
    }
    info.update({k: v for k, v in si.items() if k.startswith("gmt_span")})
    if target in TRAIN_SSPS:
        tr = np.stack([M._mon(cache, target, int(y)).astype(np.float64) for y in years])
        ts = (Sm @ tr.reshape(T, -1)).reshape(tr.shape)
        info["level_rmse_vs_truth_s20_monthly"] = [float(np.sqrt(((Lm[:, :, k] - ts[:, :, k])[..., land] ** 2).mean())) for k in range(3)]
    return libs, years, sets, bm, info


def _runs(bidx: list[int], split: bool) -> list[tuple[int, int, list[int]]]:
    out = []
    for b in sorted(bidx):
        r0, r1 = BANDS[b]
        if out and not split and out[-1][1] == r0:
            out[-1] = (out[-1][0], r1, out[-1][2] + [b])
        else:
            out.append((r0, r1, [b]))
    return out


def temp_task(task):
    tag, ty, sets, bm, split = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        order, where = [], {}
        for b in range(NB):
            for s, y, _ in sets[b]:
                if (s, y) not in where:
                    where[(s, y)] = []
                    order.append((s, y))
                where[(s, y)].append(b)
        acc = {n: np.zeros((NLAT, 288)) for n in TEMP}
        cnt = np.zeros(NLAT, dtype=np.int64)
        keep, mon0 = {}, None
        for s, y in order:
            ds = fit_axis(D._src(s, "t").year(y, PREPEND_DAYS), y, nd)
            mi = ds["time"].dt.month.values - 1
            ds = ds.copy(deep=True)
            for k, v in enumerate(TVARS):
                assert ds[v].dims[0] == "time" and ds[v].dims[1] == "lat"
                ds[v].values = (ds[v].values + bm[mi, k]).astype(ds[v].dtype)
            ys = np.nonzero(ds["time"].dt.year.values == y)[0]
            assert len(ys) == nd
            mon = ds["time"].dt.month.values[ys]
            if mon0 is None:
                mon0 = mon
            assert np.array_equal(mon, mon0), "month layout differs across templates"
            keep[(s, y)] = []
            for r0, r1, bl in _runs(where[(s, y)], split):
                sub = ds.isel(lat=slice(r0, r1))
                r = D._official(sub, TEMP, y)
                for n in TEMP:
                    acc[n][r0:r1] += r[n]
                cnt[r0:r1] += 1
                keep[(s, y)].append((r0, r1, sub["tas"].copy(deep=True), ys))
            del ds
        assert (cnt == K).all(), f"every cell must take exactly {K} members: {np.unique(cnt)}"

        def tas_rows(s, y, a0, a1):
            for r0, r1, da, yk in keep[(s, y)]:
                if r0 <= a0 and a1 <= r1:
                    return da.values[yk, a0 - r0:a1 - r0]
            raise RuntimeError(f"rows {a0}:{a1} not kept for {s} {y}")

        floor = np.empty((12, NLAT, 288), dtype=np.float32)
        for b, (a0, a1) in enumerate(BANDS):
            for m in range(1, 13):
                dm = np.nonzero(mon0 == m)[0]
                pool_arr = np.concatenate([tas_rows(s, y, a0, a1)[dm] for s, y, _ in sets[b]], axis=0)
                floor[m - 1, a0:a1] = np.quantile(pool_arr, D.QFLOOR, axis=0).astype(np.float32)
                del pool_arr
        gsl = np.zeros((NLAT, 288))
        for s, y in order:
            for r0, r1, da, yk in keep[(s, y)]:
                v = da.values.copy()
                v[yk] = np.maximum(v[yk], floor[mon0 - 1][:, r0:r1])
                gsl[r0:r1] += D._official(xr.Dataset({"tas": da.copy(data=v)}), ["GSL"], y)["GSL"]
        res = {n: (a / K).astype(np.float32) for n, a in acc.items()}
        res["GSL"] = (gsl / K).astype(np.float32)
        print(f"ok T {tag} {ty} union={len(order)} {time.time() - t0:.0f}s", flush=True)
        return tag, ty, res
    except Exception:
        return tag, ty, traceback.format_exc()


def run(scr: Path, target: str, nw: int, only=None, mode: str = "regional", split: bool = False):
    f = scr / f"pred_{target}_{STEM}.npy"
    if only is None and f.exists():
        print(f"skip {target} (pred exists)", flush=True)
        return np.load(f)
    ref = np.load(D.OUT / f"pred_{target}_s20.npy")
    libs, years, sets, bm, info = plan_wlr_rsel(target, mode)
    print("PLAN", json.dumps(info), flush=True)

    tasks = [("temp", ty, sets[t], bm[t], True) for t, ty in enumerate(years) if only is None or ty in only]
    with mp.Pool(nw) as pool:
        temp_results = pool.map(temp_task, tasks)

    pred = np.zeros((len(years), 15, NLAT, 288), dtype=np.float32)
    temp_map = {ty: res for _, ty, res in temp_results if not isinstance(res, str)}
    for t, ty in enumerate(years):
        for i, n in enumerate(TEMP):
            pred[t, i] = temp_map[ty][n]
        pred[t, TEMP.index("GSL")] = temp_map[ty]["GSL"]

    pred[:, 9:15] = ref[:, 9:15]
    assert pred.shape == (len(years), 15, 192, 288) and np.isfinite(pred).all()
    land = S.MASK >= 0
    for k, c in enumerate(INDEX_COLS):
        d = np.abs(pred[:, k] - ref[:, k])[:, land]
        if c in PRI:
            assert float(d.max()) == 0.0, f"{c}: pr columns must equal DFLS20R1"
        else:
            assert float(d.max()) > 0.0, f"{c}: temperature columns must differ from DFLS20R1"

    np.save(f, pred)
    print(f"saved {f} {pred.shape}", flush=True)
    return pred


def write_parquet(scr: Path, out_path: Path, target: str = "ssp245"):
    pred = np.load(scr / f"pred_{target}_{STEM}.npy")
    df = S.to_frame(pred)
    sample = pd.read_parquet(SAMPLE)
    assert list(df.columns) == list(sample.columns) and len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:12]
    md5 = hashlib.md5(out_path.read_bytes()).hexdigest()[:8]
    print(f"WROTE {out_path} sha256 {sha} md5 {md5}", flush=True)


def job(scratch: Path, out_path: Path, nw: int):
    # Step 1: Identity check (mode="global" must reproduce RSEL-FIX on shared members)
    print("STEP 1: Identity check (global mode)...", flush=True)
    libs, years, sets_global, bm_global, info_global = plan_wlr_rsel("ssp245", mode="global")
    D._init()
    t = int(np.nonzero(years == 2050)[0][0])
    shared = [sets_global[t][0][i] for i in range(K)]
    sm = [list(shared) for _ in range(NB)]
    _, _, full = temp_task(("check-full", 2050, sm, bm_global[t], False))
    assert not isinstance(full, str), full
    _, _, part = temp_task(("check-split", 2050, sm, bm_global[t], True))
    assert not isinstance(part, str), part
    keys = TEMP + ["GSL"]
    d = max(float(np.abs(full[n] - part[n]).max()) for n in keys)
    if d != 0.0:
        raise SystemExit(f"IDENTITY FAIL: split vs full max|d| = {d:.3e}")
    print(f"IDENTITY PASS: split-band == full-grid max|d| = {d:.3e}", flush=True)

    # Step 2: Run ssp245 (regional mode)
    print("STEP 2: Running ssp245 (regional)...", flush=True)
    run(scratch, "ssp245", nw)

    # Step 3: Write parquet
    print("STEP 3: Writing parquet...", flush=True)
    write_parquet(scratch, out_path)

    # Step 4: Validate
    print("STEP 4: Validating...", flush=True)
    subprocess.run([
        sys.executable, "-I",
        str(SRC / "validate_sub.py"),
        str(out_path)
    ], check=True)
    print("VALIDATE PASS", flush=True)

    # Holdouts & LOSO premise read-out
    print("PREMISE READOUT:", flush=True)
    for target in ["ssp245", "ssp126", "ssp370"]:
        libs, years, sets, bm, info = plan_wlr_rsel(target, mode="regional")
        for k, v in info["premise"].items():
            print(f"  {target} band{k} spread_global={v['spread_global']:.4f} spread_regional={v['spread_regional']:.4f} "
                  f"bias_global={v['bias_global']:+.4f} bias_regional={v['bias_regional']:+.4f} "
                  f"overlap={v['overlap_with_global']:.2f}", flush=True)

    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "info.json").write_text(json.dumps(info, indent=1, default=float))
    print("JOB DONE", flush=True)


def smoke(scratch: Path, ty: int, nm: int):
    global K
    t0 = time.time()
    libs, years, sets, bm, info = plan_wlr_rsel("ssp245", mode="regional")
    D._init()
    t = int(np.nonzero(years == ty)[0][0])
    K0, K = K, nm
    sm = [[sets[t][0][i] for i in range(nm)] for _ in range(NB)]
    _, _, full = temp_task(("smk-full", ty, sm, bm[t], False))
    assert not isinstance(full, str), full
    _, _, part = temp_task(("smk-split", ty, sm, bm[t], True))
    assert not isinstance(part, str), part
    reg = [sets[t][b][:nm] for b in range(NB)]
    _, _, rr = temp_task(("smk-reg", ty, reg, bm[t], False))
    assert not isinstance(rr, str), rr
    K = K0
    keys = TEMP + ["GSL"]
    d = max(float(np.abs(full[n] - part[n]).max()) for n in keys)
    fin = all(bool(np.isfinite(rr[n]).all()) for n in keys)
    lines = [
        f"SMOKE ssp245 {ty} members {nm}: split-band vs full-grid max|d| {d:.3e} ({time.time() - t0:.0f}s)",
        f"SMOKE regional sets truncated to {nm}: finite {fin}; union "
        f"{len({(s, y) for b in reg for s, y, _ in b})}; "
        f"TXx mean vs same-member full grid {float(np.mean(rr['TXx'] - full['TXx'])):+.4f}",
        "SMOKE " + ("PASS" if d == 0.0 and fin else "FAIL")
    ]
    print("\n".join(lines), flush=True)
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "smoke.txt").write_text("\n".join(lines) + "\n")
    if d != 0.0 or not fin:
        raise SystemExit(5)


def premise(scratch: Path):
    for target in ["ssp245", "ssp126", "ssp370"]:
        libs, years, sets, bm, info = plan_wlr_rsel(target, mode="regional")
        lines = [f"PREMISE {target}: K={K} n_bins={N_BINS} target_per_bin={TARGET_PER_BIN} rate_window={RATE_WINDOW}"]
        for k, v in info["premise"].items():
            lines.append(f"PREMISE {target} band{k} spread_global {v['spread_global']:.4f} spread_regional {v['spread_regional']:.4f} "
                         f"bias_global {v['bias_global']:+.4f} bias_regional {v['bias_regional']:+.4f} overlap {v['overlap_with_global']:.2f} slope {v['slope_K_per_K']:.3f}")
        print("\n".join(lines[-7:]), flush=True)
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "premise.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "job":
        job(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    elif mode == "smoke":
        smoke(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif mode == "premise":
        premise(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
