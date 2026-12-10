"""K1 cellk: one GMT bandwidth per cell for the precipitation template pool (deep round 20261119).

One emulator, M = 270 members per target year. Member m takes tas/tasmax/tasmin from the W1 lineage
(T1 template m mod 45, tas floor q=0.05; unchanged) and pr at cell c from the template of GMT rank
(m mod K(c)) in the historical + training-SSP pool, K(c) in KS (every K divides 270). Every member is
one complete daily field; all 15 indices are per-cell functions, so the unweighted member mean at
cell c equals the mean of the K(c) nearest templates' index maps (templates on the test time axis,
2100 = 364 days, exactly as splitpr.py).

K(c) is fitted without target truth, by leave-one-out pseudo-truth along the target GMT path: per
target year the 271 GMT-nearest templates m[0..270]; for r in 0..3 the pseudo-truth is m[r] and the
K prediction is (sum m[0..K] - m[r]) / K; per-cell official nNSE (R2/(2-R2), valid when var >
rnNSE._VAR_EPS_SQ) per (K, r, index); crit[K, cell] = sum over the 6 pr indices of the mean over r
(NaN as 0). raw: K(c) = argmax_K crit (ties to the larger K); s3: 3x3 box mean of crit (longitude
wraps, latitude clipped) before the argmax (pooling fitted parameters across cells, host 759538).

usage: python cellk.py run <target> <nworkers>   (ssp126 | ssp370: 2-holdout evaluation)
       python cellk.py pick                      variant by 2-holdout mean pr6; PREMISE line
       python cellk.py test <nworkers>           ssp245 with the picked variant -> pred_ssp245_cellk.npy
       python cellk.py smoke                     library-only year: global K135 equals splitpr exactly
"""
from __future__ import annotations

import json
import sys
import warnings
from multiprocessing import Pool

import numpy as np

from analog import TRAIN_SSPS, load_lib, target_gmt
from common import DERIVED, INDEX_COLS
from taxis import FULL_DAYS, LAST_YEAR, OUT as TAXIS, _init, analog_table, run_task
from splitpr import OUT as SPLITPR, PR, days_in
import scoring as S

OUT = DERIVED / "cellk"
KS = [15, 30, 45, 90, 135, 270]
R = 4
NT = KS[-1] + 1
W1 = DERIVED / "gslfloor" / "pred_ssp245_gslfloor_k45.npy"
TMP = [i for i in range(len(INDEX_COLS)) if i not in PR]
EPS = S.rnNSE._VAR_EPS_SQ
PRN = [INDEX_COLS[c] for c in PR]
warnings.filterwarnings("ignore", category=RuntimeWarning)


def nnse(se: np.ndarray, gs: np.ndarray, gq: np.ndarray, T: int) -> np.ndarray:
    var = gq / T - (gs / T) ** 2
    valid = var > EPS
    r2 = 1.0 - (se / T) / np.maximum(var, EPS)
    return np.where(valid, r2 / (2.0 - r2), np.nan)


def box3(a: np.ndarray) -> np.ndarray:
    """3x3 box mean over the last two axes (lat, lon): longitude wraps, latitude clipped."""
    s = a + np.roll(a, 1, -1) + np.roll(a, -1, -1)
    up = np.zeros_like(s)
    up[..., 1:, :] = s[..., :-1, :]
    dn = np.zeros_like(s)
    dn[..., :-1, :] = s[..., 1:, :]
    n = np.full(a.shape[-2], 9.0)
    n[0] = n[-1] = 6.0
    return (s + up + dn) / n[:, None]


def argmax_large(crit: np.ndarray) -> np.ndarray:
    """Index into KS of the max over axis 0; ties go to the larger K."""
    return len(KS) - 1 - np.argmax(crit[::-1], axis=0)


def select(gk: np.ndarray, kidx: np.ndarray) -> np.ndarray:
    """gk (K, T, 6, H, W), kidx (H, W) -> (T, 6, H, W)."""
    return np.take_along_axis(gk, kidx[None, None, None], axis=0)[0]


def members_pass(target: str, pool: list[str], nw: int, years_only: list[int] | None = None):
    """Global-K predictions (K, T, 6, H, W) float32 (exact splitpr arithmetic) and LOO crit (K, H, W)."""
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    tg, _ = target_gmt(libs, target, pool)
    prpool = ["historical"] + pool
    table = analog_table(libs, prpool, tg, NT)
    years = tg.index.to_numpy()
    sel_t = [t for t in range(len(years)) if years_only is None or int(years[t]) in years_only]
    want = {}
    for t in sel_t:
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        for scen, y, _ in table[t]:
            if days_in(scen, y) != nd:
                want[(scen, y, nd)] = None
    print(f"{target} NT={NT}: {len(want)} template-years to regenerate", flush=True)
    if want:
        with Pool(nw, initializer=_init) as p:
            for task, res in p.imap_unordered(run_task, sorted(want)):
                if isinstance(res, str):
                    raise RuntimeError(f"task {task} failed:\n{res}")
                want[task] = res[PR]
    lib_pr = np.concatenate([libs[s]["idx"][:, PR] for s in prpool])
    H, W = lib_pr.shape[-2:]
    gk = np.empty((len(KS), len(sel_t), len(PR), H, W), dtype=np.float32)
    pse = np.zeros((len(KS), R, len(PR), H, W))
    psum = np.zeros((R, len(PR), H, W))
    psq = np.zeros((R, len(PR), H, W))
    for i, t in enumerate(sel_t):
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        M = np.asarray([want[(s, y, nd)] if (s, y, nd) in want else lib_pr[j] for s, y, j in table[t]])
        for a, k in enumerate(KS):
            gk[a, i] = np.mean(M[:k], axis=0, dtype=np.float32)
        m = M[:R].astype(np.float64)
        c = np.zeros(M.shape[1:])
        prev = 0
        for a, k in enumerate(KS):
            c += M[prev:k + 1].astype(np.float64).sum(0)
            prev = k + 1
            for r in range(R):
                pse[a, r] += ((c - m[r]) / k - m[r]) ** 2
        psum += m
        psq += m ** 2
        if i % 10 == 0:
            print(f"  year {years[t]} done", flush=True)
    T = len(sel_t)
    pn = np.stack([np.nanmean(np.stack([nnse(pse[a, r], psum[r], psq[r], T) for r in range(R)]), axis=0)
                   for a in range(len(KS))])                     # (K, 6, H, W)
    crit = np.nansum(pn, axis=1)                                  # (K, H, W)
    return libs, years[sel_t], gk, crit


def full_pred(base: np.ndarray, pr: np.ndarray) -> np.ndarray:
    out = base.copy()
    out[:, PR] = pr
    return out


def pr6(sc: dict) -> float:
    return float(np.mean([sc[n] for n in PRN]))


def mean15(sc: dict) -> float:
    return float(np.mean([v for v in sc.values() if np.isfinite(v)]))


def run(target: str, nw: int) -> None:
    assert target in ("ssp126", "ssp370")
    OUT.mkdir(parents=True, exist_ok=True)
    pool = [s for s in TRAIN_SSPS if s != target]
    libs, years, gk, crit = members_pass(target, pool, nw)
    t1 = np.load(TAXIS / f"pred_{target}_taxis_k45.npy")
    gt = libs[target]["idx"]
    assert gt.shape[0] == gk.shape[1] == t1.shape[0]
    info = {"target": target, "KS": KS, "global": {}}
    for a, k in enumerate(KS):
        sc = S.per_index_scores(gt, full_pred(t1, gk[a]))
        info["global"][k] = {"pr6": pr6(sc), "idx15": mean15(sc), "per": {n: sc[n] for n in PRN}}
    ref = json.loads((SPLITPR / f"info_{target}_kpr135.json").read_text())["splitpr"]
    d = max(abs(info["global"][135]["per"][n] - ref[n]) for n in PRN)
    if d > 1e-6:
        raise SystemExit(f"BUG: global K135 pr scores differ from splitpr by {d:.3g}")
    # truth per-cell nNSE per K (oracle, report only)
    g = gt[:, PR].astype(np.float64)
    gs, gq = g.sum(0), (g ** 2).sum(0)
    tn = np.stack([np.nansum(nnse(((gk[a].astype(np.float64) - g) ** 2).sum(0), gs, gq, len(g)), axis=0)
                   for a in range(len(KS))])
    kmaps = {"raw": argmax_large(crit), "s3": argmax_large(box3(crit)), "oracle": argmax_large(tn)}
    land = S.MASK >= 0
    for v, km in kmaps.items():
        sc = S.per_index_scores(gt, full_pred(t1, select(gk, km)))
        info[v] = {"pr6": pr6(sc), "idx15": mean15(sc), "per": {n: sc[n] for n in PRN},
                   "land_cells_per_K": {k: int(((km == a) & land).sum()) for a, k in enumerate(KS)}}
    np.savez_compressed(OUT / f"kmap_{target}.npz", KS=np.array(KS), crit=crit, truth=tn,
                        **{v: np.array(KS)[km] for v, km in kmaps.items()})
    (OUT / f"info_{target}.json").write_text(json.dumps(info, indent=1))
    G = info["global"][135]
    print("EVAL %s pr6 k135 %.5f raw %.5f s3 %.5f oracle %.5f | 15idx k135 %.5f raw %.5f s3 %.5f" % (
        target, G["pr6"], info["raw"]["pr6"], info["s3"]["pr6"], info["oracle"]["pr6"],
        G["idx15"], info["raw"]["idx15"], info["s3"]["idx15"]), flush=True)
    print("GLOBAL %s " % target + " ".join(f"k{k}:{info['global'][k]['pr6']:.5f}" for k in KS))
    print("LANDK %s raw %s s3 %s" % (target, info["raw"]["land_cells_per_K"], info["s3"]["land_cells_per_K"]))


def pick() -> None:
    inf = {t: json.loads((OUT / f"info_{t}.json").read_text()) for t in ("ssp126", "ssp370")}
    mean = lambda v: float(np.mean([inf[t][v]["pr6"] for t in inf]))
    k135 = float(np.mean([inf[t]["global"]["135"]["pr6"] for t in inf]))
    raw, s3 = mean("raw"), mean("s3")
    variant = "s3" if s3 > raw else "raw"
    b = max(raw, s3)
    verdict = "PASS" if b > k135 else "FAIL"
    res = {"variant": variant, "k135": k135, "raw": raw, "s3": s3, "cellk": b, "delta": b - k135, "verdict": verdict,
           "idx15_k135": float(np.mean([inf[t]["global"]["135"]["idx15"] for t in inf])),
           "idx15_cellk": float(np.mean([inf[t][variant]["idx15"] for t in inf]))}
    (OUT / "pick.json").write_text(json.dumps(res, indent=1))
    line = "PREMISE cellk 2-holdout pr6 k135 %.5f cellk %.5f delta %+.5f -> %s (variant %s; raw %.5f s3 %.5f; 15idx k135 %.5f cellk %.5f)" % (
        k135, b, b - k135, verdict, variant, raw, s3, res["idx15_k135"], res["idx15_cellk"])
    with open(OUT / "summary.txt", "a") as f:
        f.write(line + "\n")
    print(line)


def test(nw: int) -> None:
    variant = json.loads((OUT / "pick.json").read_text())["variant"]
    libs, years, gk, crit = members_pass("ssp245", list(TRAIN_SSPS), nw)
    km = argmax_large(box3(crit) if variant == "s3" else crit)
    np.savez_compressed(OUT / "kmap_ssp245.npz", KS=np.array(KS), crit=crit, variant=variant, K=np.array(KS)[km])
    w1 = np.load(W1)
    pred = full_pred(w1, select(gk, km))
    assert np.isfinite(pred).all()
    assert np.array_equal(pred[:, TMP], w1[:, TMP]), "temperature indices must equal W1"
    sp = np.load(SPLITPR / "pred_ssp245_splitpr_k135.npy")[:, PR]
    m135 = km == KS.index(135)
    assert np.array_equal(pred[:, PR][..., m135], sp[..., m135]), "K=135 cells must equal splitpr K135"
    assert np.array_equal(gk[KS.index(135)], sp), "global K135 must equal splitpr K135"
    land = S.MASK >= 0
    print("LANDK ssp245 %s variant %s" % ({k: int(((km == a) & land).sum()) for a, k in enumerate(KS)}, variant))
    np.save(OUT / "pred_ssp245_cellk.npy", pred)
    print("wrote", OUT / "pred_ssp245_cellk.npy")


def smoke() -> None:
    """The target year with the fewest regenerations: global K135 equals splitpr exactly."""
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    pool = ["ssp370", "ssp585"]
    tg, _ = target_gmt(libs, "ssp126", pool)
    table = analog_table(libs, ["historical"] + pool, tg, NT)
    years = tg.index.to_numpy()
    def nreg(t: int) -> int:
        nd = FULL_DAYS - 1 if years[t] == LAST_YEAR else FULL_DAYS
        return sum(days_in(s, y) != nd for s, y, _ in table[t])
    t = min(range(len(years)), key=nreg)
    _, _, gk, crit = members_pass("ssp126", pool, 2, [int(years[t])])
    sp = np.load(SPLITPR / "pred_ssp126_splitpr_k135.npy")[t][PR]
    assert np.array_equal(gk[KS.index(135), 0], sp), "K135 differs from splitpr"
    toy = np.zeros((len(KS), 3, 4))
    assert (argmax_large(toy) == len(KS) - 1).all() and np.allclose(box3(np.ones((2, 3, 4))), 1.0)
    print(f"SMOKE ok year {years[t]} K135==splitpr; crit shape {crit.shape}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], int(sys.argv[3]))
    elif cmd == "pick":
        pick()
    elif cmd == "test":
        test(int(sys.argv[2]))
    elif cmd == "smoke":
        smoke()
    else:
        raise SystemExit(__doc__)
