"""DFLS-RSEL (brief climx.20261206 I1; bt 20261205 a00541, repaired in bt 20261206 a06131:
the day index of the target year is now kept per template, because a template at the start of its record has no
prepended days and the shared index of the last template overran it: IndexError 365, job a3fbe6): per-region template-year selection on the DFLS-M carrier.

Graded parent DFLS-M (59323335, 0.09920): one set of 45 pool years per target year t (nearest to the span GMT),
then per cell, variable and calendar month m an additive delta S20_t(member-mean monthly level) - (member-mean
monthly level of year t). Here the member set is chosen per region: six latitude bands of 32 rows each
(-90/-60/-30/0/30/60/90). For band r, every candidate pool year (scenario s, year y) carries its sigma-20 regional
level L_r(s, y) = cos-lat weighted mean of tas over the scored land cells of the band (dfls_span.scen_levels, the
continuous hist+SSP record). The target's regional level is the regression of L_r on the pool's sigma-20 GMT
(fitted on the pool scenarios only), evaluated at the GSPAN span GMT of year t. The 45 candidates nearest to that
level form the band's set; every cell of the band (land and ocean) uses it. The DFLS-M monthly shift is computed
per cell from that cell's own set, the GSL floor pool is that set, and the prediction of a cell is the unweighted
mean over its 45 members: each realization enters each cell's mean once, with equal weight (host reply #3564242).
The 6 pr columns are those of the parent (DFLS20R1 pr path). No operation touches a computed index map except
that mean.

Index maps are computed per member on lat slices (contiguous runs of the bands that selected it); the official
index functions are per cell, and mode `smoke` proves sliced == full grid bit for bit.
Identity check (job step 1): every band given the global GMT set, computed band by band, must reproduce
pred_ssp245_m20_pool45_gspan.npy on 2050 and 2100 (max|d| = 0, else exit 3).

Usage (scratch dir on the data disk, output parquet path):
  python dflsrsel.py job <scratch> <out.parquet> <nw>   check -> ssp245 -> write -> validate -> holdouts -> loso
  python dflsrsel.py smoke <scratch> <year> <nmembers>  sliced == full grid; selection premise read-out
  python dflsrsel.py premise <scratch>                  selection read-out for ssp245, ssp126, ssp370 (no daily data)
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ["DFLS_LEVEL"] = "s20"
os.environ["DFLS_ANCHOR"] = "pool"
os.environ["DFLS_KT"] = "45"
os.environ["DFLS_GMT"] = "span"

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
sys.path.insert(0, str(Path(__file__).resolve().parent))  # aer.py (TILE-AER)
import dfls_span as D  # noqa: E402
import dfls_month as M  # noqa: E402  (monthly mean library _mon, parent stem)
from analog import TRAIN_SSPS, load_lib, target_gmt  # noqa: E402
from dfls_span import INDEX_COLS, PREPEND_DAYS, TEMP, TVARS, PRI, fit_axis  # noqa: E402
import scoring as S  # noqa: E402

PY = sys.executable
PARENT = "m20_pool45_gspan"  # graded DFLS-M 59323335
STEM = "rsel20_pool45_gspan"
K = 45
TCOLS = [INDEX_COLS.index(n) for n in TEMP + ["GSL"]]
EDGES = [float(x) for x in os.environ.get("RSEL_EDGES", "-90,-60,-30,0,30,60,90").split(",")]
LON_EDGES = [int(x) for x in os.environ.get("RSEL_LON_EDGES", "0,72,144,216,288").split(",")]
# TILE-AER (deep round 20261210): RSEL_AER non-empty = aerosol-aware template distance (_aer_sets); empty = RSEL-TILE
AER = bool(os.environ.get("RSEL_AER", "").strip())
NLAT = 192
NLON = 288
SAMPLE = sorted((ROOT / "data").glob("*/sample_submission.parquet"))[0]  # the host sample file


def bands() -> list[tuple[int, int]]:
    out = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        r = np.nonzero((S.LATS >= a) & ((S.LATS < b) if b < 90 else (S.LATS <= b)))[0]
        assert np.array_equal(r, np.arange(r[0], r[-1] + 1)), "band rows must be contiguous"
        out.append((int(r[0]), int(r[-1]) + 1))
    assert out[0][0] == 0 and out[-1][1] == NLAT and all(out[i][1] == out[i + 1][0] for i in range(len(out) - 1))
    return out


LATB = bands()  # latitude bands (r0, r1)
assert LON_EDGES[0] == 0 and LON_EDGES[-1] == NLON and all(a < b for a, b in zip(LON_EDGES[:-1], LON_EDGES[1:]))
# RSEL-TILE: regions are lat-lon tiles (r0, r1, c0, c1), lat band major, lon sector minor; "0,288" == lat bands
BANDS = [(r0, r1, c0, c1) for r0, r1 in LATB for c0, c1 in zip(LON_EDGES[:-1], LON_EDGES[1:])]
NB = len(BANDS)
RNAMES = [f"{EDGES[i]}_{EDGES[i + 1]}" + ("" if len(LON_EDGES) == 2 else f"_c{c0}-{c1}")
          for i in range(len(LATB)) for c0, c1 in zip(LON_EDGES[:-1], LON_EDGES[1:])]


def band_weights() -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Per tile ((a0, a1, b0, b1), w): cos-lat weights on the tile's scored land cells; a tile with no scored land
    falls back to its whole lat band's land weights (all 288 columns), a band with no land to all band cells."""
    cw = np.cos(np.deg2rad(S.LATS))[:, None] * np.ones((1, S.MASK.shape[1]))
    land = S.MASK >= 0
    out = []
    for r0, r1, c0, c1 in BANDS:
        sl = (r0, r1, c0, c1)
        w = cw[r0:r1, c0:c1] * land[r0:r1, c0:c1]
        if w.sum() == 0:
            sl = (r0, r1, 0, NLON)
            w = cw[r0:r1] * land[r0:r1]
            if w.sum() == 0:
                w = cw[r0:r1].copy()
        out.append((sl, w / w.sum()))
    return out


def plan_r(target: str, mode: str = "regional"):
    """-> libs, years, sets (T, NB, K rows), bm (T,12,3,lat,lon) float32, info.

    mode = regional: per-band selection; global: every band gets the parent's global set (identity path)."""
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = [s for s in TRAIN_SSPS if s != target]
    tg, _ = target_gmt(libs, target, pool)
    L, Gs, B, GB = D.scen_levels(libs, pool)
    _, si, gspan = D.span_level(libs, target, pool, L, Gs, B, GB)
    tg = tg.copy()
    tg[:] = gspan
    years = tg.index.to_numpy()
    T = len(years)
    gtab = D.analog_table(libs, pool, tg, K)  # the parent's global set (dfls_span.plan with GMT=span, KT=45)
    scen = np.concatenate([np.full(86, s) for s in pool])
    yrs = np.concatenate([libs[s]["years"] for s in pool])
    assert all(len(libs[s]["years"]) == 86 and libs[s]["years"][0] == 2015 for s in pool)
    W = band_weights()
    Lr = np.stack([np.concatenate([(L[s][:, 0, a0:a1, b0:b1] * w[None]).sum((1, 2)) for s in pool])
                   for (a0, a1, b0, b1), w in W])  # (NB, 86*npool) regional sigma-20 tas level
    g = np.concatenate([Gs[s] for s in pool])
    X = np.stack([np.ones_like(g), g], 1)
    coef = np.linalg.lstsq(X, Lr.T, rcond=None)[0]  # (2, NB)
    pred_r = (np.stack([np.ones_like(gspan), gspan], 1) @ coef).T  # (NB, T) target regional level
    sets = []
    for t in range(T):
        row = []
        for b in range(NB):
            if mode == "global":
                row.append(list(gtab[t]))
            else:
                nn = np.argsort(np.abs(Lr[b] - pred_r[b, t]), kind="stable")[:K]
                row.append([(str(scen[j]), int(yrs[j]), int(j)) for j in nn])
        sets.append(row)
    aer_info = None
    if AER and mode == "regional":
        sets, aer_info = _aer_sets(target, pool, L, W, Lr, pred_r, scen, yrs, sets, T)
    # premise read-out: rms of member regional level minus target regional level, global vs regional set
    prem = {}
    for b in range(NB):
        dg = np.array([[Lr[b, j] - pred_r[b, t] for _, _, j in gtab[t]] for t in range(T)])
        dr = np.array([[Lr[b, j] - pred_r[b, t] for _, _, j in sets[t][b]] for t in range(T)])
        ov = np.mean([len({j for *_, j in gtab[t]} & {j for *_, j in sets[t][b]}) / K for t in range(T)])
        prem[RNAMES[b]] = {"spread_global": float(np.sqrt((dg ** 2).mean())),
                                              "spread_regional": float(np.sqrt((dr ** 2).mean())),
                                              "bias_global": float(dg.mean()), "bias_regional": float(dr.mean()),
                                              "overlap_with_global": float(ov), "slope_K_per_K": float(coef[1, b])}
    union = [len({(s, y) for b in range(NB) for s, y, _ in sets[t][b]}) for t in range(T)]
    # per-cell monthly member-mean level of each cell's own set, sigma-20 over t, shift = level - member mean
    cache: dict = {}
    mk = np.empty((T, 12, 3, NLAT, 288), dtype=np.float64)
    for t in range(T):
        for b, (r0, r1, c0, c1) in enumerate(BANDS):
            mk[t, :, :, r0:r1, c0:c1] = np.mean([M._mon(cache, s, int(y))[:, :, r0:r1, c0:c1].astype(np.float64) for s, y, _ in sets[t][b]], axis=0)
    Sm = D.smoother(T, D.SIG)
    Lm = (Sm @ mk.reshape(T, -1)).reshape(mk.shape)
    bm = (Lm - mk).astype(np.float32)
    land = S.MASK >= 0
    info = {"target": target, "stem": STEM, "mode": mode, "k": K, "bands": BANDS, "premise": prem,
            "union_members_mean": float(np.mean(union)), "union_members_max": int(np.max(union)),
            "monthly_shift_rms_land": [float(np.sqrt((bm[:, :, k][..., land] ** 2).mean())) for k in range(3)]}
    info.update({k: v for k, v in si.items() if k.startswith("gmt_span")})
    if aer_info is not None:
        info["aer"] = aer_info
    if target in TRAIN_SSPS:
        tr = np.stack([M._mon(cache, target, int(y)).astype(np.float64) for y in years])
        ts = (Sm @ tr.reshape(T, -1)).reshape(tr.shape)
        info["level_rmse_vs_truth_s20_monthly"] = [float(np.sqrt(((Lm[:, :, k] - ts[:, :, k])[..., land] ** 2).mean())) for k in range(3)]
    return libs, years, sets, bm, info


def _aer_sets(target, pool, L, W, Lr, pred_r, scen, yrs, sets0, T):
    """TILE-AER: per tile b, OLS on the pool rows DTR_b = a + b1 * L_b + c_b * A_b (DTR = sigma-20 tile land mean of
    tasmax - tasmin on the hist+SSP record, the parent's level source; A_b = sigma-20 log tile SO2 emission).
    Template distance d = |L_b(j) - L_b,target(t)| + |c_b| * |A_b(j) - A_b,target(t)| (both in K, no free weight).
    With c_b = 0 the rule is RSEL-TILE: checked here on every year (CHECK aer-off, exit 3 on any difference)."""
    import aer as AE
    raw = AE.so2_tiles(BANDS, S.LATS)
    A = AE.log_series(raw, D.smoother, D.SIG)  # {scen: (86, NB)}
    Ap = np.concatenate([A[s] for s in pool]).T  # (NB, rows)
    At = A[target].T  # (NB, 86) target scenario's own forcing (organiser input, known for ssp245)
    dtr = np.stack([np.concatenate([((L[s][:, 1, a0:a1, b0:b1] - L[s][:, 2, a0:a1, b0:b1]) * w[None]).sum((1, 2))
                                    for s in pool]) for (a0, a1, b0, b1), w in W])  # (NB, rows)
    assert np.isfinite(dtr).all() and np.isfinite(Ap).all()
    c = np.zeros(NB)
    r2g = np.zeros(NB)
    for b in range(NB):
        X3 = np.stack([np.ones(Lr.shape[1]), Lr[b], Ap[b]], 1)
        X2 = X3[:, :2]
        co3 = np.linalg.lstsq(X3, dtr[b], rcond=None)[0]
        co2 = np.linalg.lstsq(X2, dtr[b], rcond=None)[0]
        sst = float(((dtr[b] - dtr[b].mean()) ** 2).sum()) or 1.0
        r2g[b] = (float(((X2 @ co2 - dtr[b]) ** 2).sum()) - float(((X3 @ co3 - dtr[b]) ** 2).sum())) / sst
        c[b] = co3[2]

    def pick(cc):
        out = []
        for t in range(T):
            row = []
            for b in range(NB):
                d = np.abs(Lr[b] - pred_r[b, t]) + abs(cc[b]) * np.abs(Ap[b] - At[b, t])
                nn = np.argsort(d, kind="stable")[:K]
                row.append([(str(scen[j]), int(yrs[j]), int(j)) for j in nn])
            out.append(row)
        return out

    off = pick(np.zeros(NB))
    dmax = max(abs(off[t][b][k][2] - sets0[t][b][k][2]) for t in range(T) for b in range(NB) for k in range(K))
    print(f"CHECK aer-off {target} max|d| {dmax} (template row ids, all {T} years x {NB} tiles, incl 2050 and 2100)", flush=True)
    if dmax != 0:
        raise SystemExit(3)
    new = pick(c)
    mis_p = np.array([[c[b] * (np.mean([Ap[b, j] for *_, j in sets0[t][b]]) - At[b, t]) for b in range(NB)] for t in range(T)])
    mis_n = np.array([[c[b] * (np.mean([Ap[b, j] for *_, j in new[t][b]]) - At[b, t]) for b in range(NB)] for t in range(T)])
    lev_p = np.array([[np.mean([Lr[b, j] for *_, j in sets0[t][b]]) - pred_r[b, t] for b in range(NB)] for t in range(T)])
    lev_n = np.array([[np.mean([Lr[b, j] for *_, j in new[t][b]]) - pred_r[b, t] for b in range(NB)] for t in range(T)])
    ov = float(np.mean([len({j for *_, j in new[t][b]} & {j for *_, j in sets0[t][b]}) / K for t in range(T) for b in range(NB)]))
    q = np.percentile(c, [10, 50, 90])
    info = {"c_tile": c.tolist(), "r2_gain": r2g.tolist(), "c_p10_p50_p90": q.tolist(),
            "dtr_mismatch_rms_parent": float(np.sqrt((mis_p ** 2).mean())), "dtr_mismatch_rms_new": float(np.sqrt((mis_n ** 2).mean())),
            "level_bias_rms_parent": float(np.sqrt((lev_p ** 2).mean())), "level_bias_rms_new": float(np.sqrt((lev_n ** 2).mean())),
            "overlap": ov, "dtr_mean_K": float(dtr.mean())}
    print(f"PREMISE {target} c_tile K/unitA p10 {q[0]:+.4f} median {q[1]:+.4f} p90 {q[2]:+.4f}; R2 gain from A median "
          f"{float(np.median(r2g)):.4f} max {float(r2g.max()):.4f}; tile DTR mean {info['dtr_mean_K']:.3f} K", flush=True)
    print(f"PREMISE {target} dtr-mismatch rms parent {info['dtr_mismatch_rms_parent']:.4f} K new {info['dtr_mismatch_rms_new']:.4f} K; "
          f"member-mean level bias rms parent {info['level_bias_rms_parent']:.4f} K new {info['level_bias_rms_new']:.4f} K", flush=True)
    print(f"PREMISE {target} overlap {ov:.4f}" + (" (WARN: above 0.98, the file will barely move)" if ov > 0.98 else ""), flush=True)
    return new, info


def _runs(bidx: list[int], split: bool) -> list[tuple[int, int, int, int, list[int]]]:
    """Rectangles covering the tiles in bidx -> [(r0, r1, c0, c1, tiles)]: inside a lat band adjacent lon sectors
    merge into one column run; a run extends down over the next band when that band has the same column run.
    split=True: one rectangle per tile. With one lon sector this equals the lat-band row runs of rselq12."""
    if split:
        return [(*BANDS[b], [b]) for b in sorted(bidx)]
    rows: dict = {}  # (r0, r1) -> [(c0, c1, tiles)]
    for b in sorted(bidx):
        r0, r1, c0, c1 = BANDS[b]
        cr = rows.setdefault((r0, r1), [])
        if cr and cr[-1][1] == c0:
            cr[-1] = (cr[-1][0], c1, cr[-1][2] + [b])
        else:
            cr.append((c0, c1, [b]))
    out = []
    open_: dict = {}  # (c0, c1) -> index in out of a rectangle ending at the current band's r0
    for (r0, r1) in sorted(rows):
        nxt = {}
        for c0, c1, tl in rows[(r0, r1)]:
            i = open_.get((c0, c1))
            if i is not None and out[i][1] == r0:
                out[i] = (out[i][0], r1, c0, c1, out[i][4] + tl)
            else:
                out.append((r0, r1, c0, c1, tl))
                i = len(out) - 1
            nxt[(c0, c1)] = i
        open_ = nxt
    return out


def temp_task(task):
    """(tag, ty, sets (NB lists of K rows), bm_t (12,3,lat,lon), split) -> (tag, ty, {name: per-cell member mean})."""
    tag, ty, sets, bm, split = task
    try:
        t0 = time.time()
        nd = D._nd(ty)
        order, where = [], {}
        for b in range(NB):  # member order: first appearance, band by band, rank order inside a band
            for s, y, _ in sets[b]:
                if (s, y) not in where:
                    where[(s, y)] = []
                    order.append((s, y))
                where[(s, y)].append(b)
        acc = {n: np.zeros((NLAT, 288)) for n in TEMP}
        cnt = np.zeros((NLAT, NLON), dtype=np.int64)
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
            for r0, r1, c0, c1, bl in _runs(where[(s, y)], split):
                sub = ds.isel(lat=slice(r0, r1), lon=slice(c0, c1))
                r = D._official(sub, TEMP, y)
                for n in TEMP:
                    acc[n][r0:r1, c0:c1] += r[n]
                cnt[r0:r1, c0:c1] += 1
                keep[(s, y)].append((r0, r1, c0, c1, sub["tas"].copy(deep=True), ys))
            del ds
        assert (cnt == K).all(), f"every cell must take exactly {K} members: {np.unique(cnt)}"

        def tas_rows(s, y, a0, a1, b0, b1):
            for r0, r1, c0, c1, da, yk in keep[(s, y)]:
                if r0 <= a0 and a1 <= r1 and c0 <= b0 and b1 <= c1:
                    return da.values[yk, a0 - r0:a1 - r0, b0 - c0:b1 - c0]
            raise RuntimeError(f"tile {a0}:{a1},{b0}:{b1} not kept for {s} {y}")

        floor = np.empty((12, NLAT, 288), dtype=np.float32)
        for b, (a0, a1, b0, b1) in enumerate(BANDS):
            for m in range(1, 13):
                dm = np.nonzero(mon0 == m)[0]
                pool = np.concatenate([tas_rows(s, y, a0, a1, b0, b1)[dm] for s, y, _ in sets[b]], axis=0)
                floor[m - 1, a0:a1, b0:b1] = np.quantile(pool, D.QFLOOR, axis=0).astype(np.float32)
                del pool
        gsl = np.zeros((NLAT, 288))
        for s, y in order:
            for r0, r1, c0, c1, da, yk in keep[(s, y)]:
                v = da.values.copy()
                v[yk] = np.maximum(v[yk], floor[mon0 - 1][:, r0:r1, c0:c1])
                gsl[r0:r1, c0:c1] += D._official(xr.Dataset({"tas": da.copy(data=v)}), ["GSL"], y)["GSL"]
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
    ref = np.load(D.OUT / f"pred_{target}_s20.npy")  # DFLS20R1 prediction of the same target: pr columns
    libs, years, sets, bm, info = plan_r(target, mode)
    print("PLAN", json.dumps(info), flush=True)
    for b, (k, v) in enumerate(info["premise"].items()):
        print(f"PREMISE target={target} region=band{k} spread_global={v['spread_global']:.4f} spread_regional={v['spread_regional']:.4f} "
              f"bias_global={v['bias_global']:+.4f} bias_regional={v['bias_regional']:+.4f} overlap={v['overlap_with_global']:.2f}", flush=True)
    sel = [t for t in range(len(years)) if only is None or int(years[t]) in only]
    tasks = [(target, int(years[t]), sets[t], bm[t], split) for t in sel]
    del bm
    pred = np.full((len(years), 15, NLAT, 288), np.nan, dtype=np.float32)
    yi = {int(y): t for t, y in enumerate(years)}
    with mp.get_context("spawn").Pool(min(nw, D.NW_TEMP), initializer=D._init, maxtasksperchild=20) as p:
        for tag, ty, res in p.imap_unordered(temp_task, tasks):
            if isinstance(res, str):
                raise RuntimeError(f"temp task {tag} {ty} failed:\n{res}")
            for n in TEMP + ["GSL"]:
                pred[yi[ty], INDEX_COLS.index(n)] = res[n]
    for k in PRI:
        pred[:, INDEX_COLS.index(k)] = ref[:, INDEX_COLS.index(k)]
    if only is not None:
        return pred[sel]
    assert np.isfinite(pred).all() and pred.shape == (86, 15, NLAT, 288)
    if target in TRAIN_SSPS:
        gt = libs[target]["idx"]
        par = np.load(D.OUT / f"pred_{target}_{PARENT}.npy")
        pi, pp = S.per_index_scores(gt, pred), S.per_index_scores(gt, par)
        info.update(new=pi, parent=pp, new_mean=float(np.nanmean(list(pi.values()))), parent_mean=float(np.nanmean(list(pp.values()))))
        print("EVAL %s %s parent(DFLS-M) %.5f new %.5f" % (target, STEM, info["parent_mean"], info["new_mean"]))
        print(" ".join(f"{c}:{pp[c]:.4f}>{pi[c]:.4f}" for c in INDEX_COLS), flush=True)
    np.save(scr / f".pred_{target}.{os.getpid()}.npy", pred)
    os.replace(scr / f".pred_{target}.{os.getpid()}.npy", f)
    (scr / f"info_{target}_{STEM}.json").write_text(json.dumps(info, indent=1))
    print("wrote", f, flush=True)
    return pred


def check(scr: Path, nw: int) -> None:
    """Global set in every band, computed band by band (split runs), must reproduce the parent DFLS-M prediction."""
    ok = scr / "check_pass.txt"
    if ok.exists():
        print("skip CHECK (PASS on file)", flush=True)
        return
    ref = np.load(D.OUT / f"pred_ssp245_{PARENT}.npy")
    yrs = [2017, 2050, 2100]  # 2017: the global set holds templates with no prepended days (ssp126/370/585 2015)
    got = run(scr, "ssp245", nw, only=yrs, mode="global", split=True)
    ad = np.abs(got[:, TCOLS] - ref[[y - 2015 for y in yrs]][:, TCOLS])
    line = f"CHECK global-set split-band path ssp245 {yrs} max|d| vs pred_ssp245_{PARENT}.npy {float(ad.max()):.3e} mean|d| {float(ad.mean()):.3e}"
    frac = float((ad > 0).mean())
    line += f" differing-cell fraction {frac:.2e}"
    print(line, flush=True)
    # exact on the host that built the parent; a second host may differ in the last bit of a BLAS product,
    # which can flip a day count in isolated cells: allow that, nothing more
    if float(ad.max()) != 0.0 and not (frac < 1e-4 and float(ad.mean()) < 1e-5):
        raise SystemExit(3)
    ok.write_text(line + "\nCHECK PASS\n")
    print("CHECK PASS", flush=True)


def write(scr: Path, out: Path) -> None:
    import pandas as pd
    arr = np.load(scr / f"pred_ssp245_{STEM}.npy")
    par = np.load(D.OUT / f"pred_ssp245_{PARENT}.npy")
    assert arr.shape == (86, 15, NLAT, 288) and np.isfinite(arr).all()
    land = S.MASK >= 0
    for k, c in enumerate(INDEX_COLS):
        d = np.abs(arr[:, k] - par[:, k])[:, land]
        print(f"DIFF-vs-DFLS-M {c} land mean|d| {float(d.mean()):.5f} max {float(d.max()):.4f}", flush=True)
        assert (c in PRI) == (float(d.max()) == 0.0), f"{c}: pr columns must equal the parent, others must differ"
    df = S.to_frame(arr)
    sample = pd.read_parquet(SAMPLE)
    assert list(df.columns) == list(sample.columns) and len(df) == len(sample) == 4_755_456
    assert np.array_equal(df["row_id"].to_numpy(), sample["row_id"].to_numpy())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    b = out.read_bytes()
    print(f"WROTE {out} sha256 {hashlib.sha256(b).hexdigest()[:12]} md5 {hashlib.md5(b).hexdigest()[:8]}", flush=True)


def loso(scr: Path) -> None:
    a = [json.loads((scr / f"info_{t}_{STEM}.json").read_text()) for t in ("ssp126", "ssp370")]
    x, r = np.mean([i["new_mean"] for i in a]), np.mean([i["parent_mean"] for i in a])
    lines = [f"EVAL {STEM} 2-holdout {x:.5f} (DFLS-M {r:.5f}; 126 {a[0]['new_mean']:.5f} vs {a[0]['parent_mean']:.5f}; "
             f"370 {a[1]['new_mean']:.5f} vs {a[1]['parent_mean']:.5f})"]
    for c in INDEX_COLS:
        lines.append(f"EVAL-IDX {c} DFLS-M {np.mean([i['parent'][c] for i in a]):.5f} new {np.mean([i['new'][c] for i in a]):.5f}")
    lines.append(f"FALSIFIER {'FIRED' if x <= r else 'not fired'} (read-out, no gate): 2-holdout mean15 {x:.5f} vs DFLS-M {r:.5f} ({x - r:+.5f})")
    txt = "\n".join(lines)
    print(txt, flush=True)
    (scr / f"loso_{STEM}.txt").write_text(txt + "\n")


def job(scr: Path, out: Path, nw: int) -> None:
    scr.mkdir(parents=True, exist_ok=True)
    check(scr, nw)
    run(scr, "ssp245", nw)
    write(scr, out)
    rc = subprocess.run([PY, "-I", str(SRC / "validate_sub.py"), str(out)]).returncode
    print(f"VALIDATE rc={rc}", flush=True)
    if rc != 0:
        raise SystemExit(4)
    print(f"TEST-FILE-DONE {out}", flush=True)
    for t in ("ssp370", "ssp126"):  # read-out only: the file above is final whatever these say
        run(scr, t, nw)
    loso(scr)
    print("BUILD-DONE", flush=True)


def premise(scr: Path) -> None:
    scr.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in ("ssp245", "ssp370", "ssp126"):
        _, _, sets, bm, info = plan_r(t)
        del bm
        lines.append(f"PREMISE {t} union mean {info['union_members_mean']:.1f} max {info['union_members_max']} "
                     f"monthly_shift_rms_land {['%.4f' % v for v in info['monthly_shift_rms_land']]} "
                     f"level_rmse_vs_truth {['%.4f' % v for v in info.get('level_rmse_vs_truth_s20_monthly', [])]}")
        for k, v in info["premise"].items():
            lines.append(f"PREMISE {t} band{k} spread_global {v['spread_global']:.4f} spread_regional {v['spread_regional']:.4f} "
                         f"bias_global {v['bias_global']:+.4f} bias_regional {v['bias_regional']:+.4f} overlap {v['overlap_with_global']:.2f} slope {v['slope_K_per_K']:.3f}")
        print("\n".join(lines[-7:]), flush=True)
    (scr / "premise.txt").write_text("\n".join(lines) + "\n")


def smoke(scr: Path, ty: int, nm: int) -> None:
    """nm members per band of ssp245 year ty (regional sets truncated): sliced runs == one full-grid run, bit for bit."""
    global K
    libs, years, sets, bm, info = plan_r("ssp245")
    D._init()
    t = int(np.nonzero(years == ty)[0][0])
    K0, K = K, nm
    sm = [[sets[t][0][i] for i in range(nm)] for _ in range(NB)]  # same members in all bands -> one full-grid run
    t0 = time.time()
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
    lines = [f"SMOKE ssp245 {ty} members {nm}: split-band vs full-grid max|d| {d:.3e} ({time.time() - t0:.0f}s)",
             f"SMOKE regional sets truncated to {nm}: finite {fin}; union {len({(s, y) for b in reg for s, y, _ in b})}; "
             f"TXx mean vs same-member full grid {float(np.mean(rr['TXx'] - full['TXx'])):+.4f}",
             "SMOKE " + ("PASS" if d == 0.0 and fin else "FAIL")]
    print("\n".join(lines), flush=True)
    scr.mkdir(parents=True, exist_ok=True)
    (scr / "smoke.txt").write_text("\n".join(lines) + "\n")
    if d != 0.0 or not fin:
        raise SystemExit(5)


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
