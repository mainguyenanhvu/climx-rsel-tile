"""Calendar-synchronous scenario-bracket mixture emulator (BT 20261117, direction scenario-bracket; index library only).

Realizations of target year t = the unmodified daily fields of training-scenario years inside the calendar
window [t-h, t+h] (continuous hist+SSP record) of the two pool scenarios whose window-mean smoothed GMT
bracket the target's forced GMT g(t); scenario A years are repeated cA times and scenario B years cB times
(integers) so that the mixture's mean GMT equals g(t). The submitted value is the unweighted mean of the
official indices over that multiset (repeats allowed, topic 748292; forcing-dependent draw probabilities,
topic 757634). Years whose g(t) lies more than DELTA outside every pool window fall back to C1 (GMT K=45).

  python bt_bracket.py eval <holdout> [<holdout>...]   -> $CLIMX_DATA/derived/bracket/diag.json
  python bt_bracket.py pick                             -> prints the h with the best 2-holdout mean
  python bt_bracket.py predict <h>                      -> pred_ssp245_bracket_h<h>.npy (+ .json)
"""
import json, os, sys, time
from multiprocessing.pool import ThreadPool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from common import LIB, SCEN_YEARS, INDEX_COLS
import analog as A
import scoring as S

OUT = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/derived/bracket"); OUT.mkdir(parents=True, exist_ok=True)
HS = (7, 10, 15, 20); K_FB = 45; DELTA = 0.1; EPS = 0.1; R = 20
T8 = ["TXx", "TNn", "SU", "TR", "FD", "ID", "WSDI", "GSL"]
T0 = time.time()

def load(scen):
    ys = list(SCEN_YEARS[scen])
    def one(y):
        z = np.load(LIB / scen / f"{y}.npz"); return z["idx"], float(z["gmt"])
    with ThreadPool(int(os.environ.get("JOBQ_CPUS", "4"))) as p: r = p.map(one, ys)
    return {"years": np.array(ys), "idx": np.stack([a for a, _ in r]), "gmt": np.array([b for _, b in r])}

def cont(libs, s):
    rec = pd.Series(np.concatenate([libs["historical"]["gmt"], libs[s]["gmt"]]))
    sm = rec.rolling(A.SMOOTH, center=True, min_periods=A.SMOOTH // 2 + 1).mean().to_numpy()
    return (np.concatenate([libs["historical"]["years"], libs[s]["years"]]), sm,
            np.concatenate([libs["historical"]["idx"], libs[s]["idx"]]))

def bracket_predict(libs, pool, tg, h):
    C = {s: cont(libs, s) for s in pool}
    c1 = A.analog_predict(libs, pool, tg, K_FB)
    out = np.empty_like(c1); info = []
    for t, (ty, g) in enumerate(zip(tg.index, tg.to_numpy())):
        win = {}
        for s in pool:
            yrs, sm, idx = C[s]; m = (yrs >= ty - h) & (yrs <= ty + h)
            win[s] = (float(sm[m].mean()), idx[m].sum(axis=0, dtype=np.float64), int(m.sum()))
        order = sorted(pool, key=lambda s: win[s][0])
        lo = [s for s in order if win[s][0] <= g]; hi = [s for s in order if win[s][0] > g]
        cnt = None
        if lo and hi:
            a, b = lo[-1], hi[0]; ga, gb = win[a][0], win[b][0]
            if gb - ga < EPS:   # scenarios not yet separated: equal per-year mix of every scenario inside the band
                cnt = {s: 1 for s in pool if ga - EPS <= win[s][0] <= gb + EPS}; mode = "equal"
            else:
                w = (gb - g) / (gb - ga); L = max(win[a][2], win[b][2])
                cnt = {a: int(round(R * w * L / win[a][2])), b: int(round(R * (1 - w) * L / win[b][2]))}; mode = "bracket"
        elif not lo and win[order[0]][0] - g <= DELTA:
            cnt = {s: 1 for s in pool if win[s][0] <= win[order[0]][0] + EPS}; mode = "edge_lo"
        elif not hi and g - win[order[-1]][0] <= DELTA:
            cnt = {s: 1 for s in pool if win[s][0] >= win[order[-1]][0] - EPS}; mode = "edge_hi"
        if not cnt or sum(c * win[s][2] for s, c in cnt.items()) == 0:
            out[t] = c1[t]; info.append({"year": int(ty), "mode": "fallback_c1", "g": float(g)}); continue
        M = sum(c * win[s][2] for s, c in cnt.items())
        out[t] = sum(c * win[s][1] for s, c in cnt.items()) / M
        gm = sum(c * win[s][2] * win[s][0] for s, c in cnt.items()) / M
        info.append({"year": int(ty), "mode": mode, "g": float(g), "g_mix": gm, "M": int(M), "counts": cnt})
    return out, info

def fit_poly(y, x, deg, xp=None):
    X = np.vander(x, deg + 1); Xp = X if xp is None else np.vander(xp, deg + 1)
    sh = y.shape; beta = np.linalg.lstsq(X, y.reshape(sh[0], -1).astype(np.float64), rcond=None)[0]
    return (Xp @ beta).reshape((Xp.shape[0],) + sh[1:]).astype(np.float32)

def main():
    mode = sys.argv[1]
    diag = OUT / os.environ.get("BRACKET_DIAG", "diag.json")
    res = json.loads(diag.read_text()) if diag.exists() else {}
    if mode == "pick":
        m = {h: np.mean([res[f"{s}:bracket_h{h}"]["mean"] for s in ("ssp126", "ssp370")]) for h in HS}
        print(max(m, key=m.get)); print({h: round(float(v), 5) for h, v in m.items()}, file=sys.stderr); return
    libs = {s: load(s) for s in ["historical"] + A.TRAIN_SSPS}
    print("loaded", round(time.time() - T0), "s", flush=True)
    if mode == "predict":
        h = int(sys.argv[2]); tg, _ = A.target_gmt(libs, "ssp245", A.TRAIN_SSPS)
        pred, info = bracket_predict(libs, A.TRAIN_SSPS, tg, h)
        assert pred.shape == (86, 15, 192, 288) and np.isfinite(pred).all()
        np.save(OUT / f"pred_ssp245_bracket_h{h}.npy", pred)
        (OUT / f"pred_ssp245_bracket_h{h}.json").write_text(json.dumps(info, indent=0))
        modes = pd.Series([i["mode"] for i in info]).value_counts().to_dict()
        print("wrote", OUT / f"pred_ssp245_bracket_h{h}.npy", "modes", modes, flush=True); return
    def sc(tag, h, gt, pred, extra=""):
        pi = S.per_index_scores(gt, pred); m = float(np.nanmean(list(pi.values())))
        res[f"{h}:{tag}"] = dict(pi, mean=m, extra=extra); diag.write_text(json.dumps(res, indent=1))
        print(h, tag, "mean", round(m, 4), "T8", round(float(np.mean([pi[k] for k in T8])), 4),
              {k: round(v, 3) for k, v in pi.items()}, extra, round(time.time() - T0), "s", flush=True)
    for h in sys.argv[2:]:
        train = [s for s in A.TRAIN_SSPS if s != h]
        gt = libs[h]["idx"]; tg, _ = A.target_gmt(libs, h, train); g_or = A.smoothed_gmt(libs, h)
        c1 = A.analog_predict(libs, train, tg, K_FB); sc("c1_k45", h, gt, c1)
        for hh in HS:
            p, info = bracket_predict(libs, train, tg, hh)
            sc(f"bracket_h{hh}", h, gt, p, str(pd.Series([i["mode"] for i in info]).value_counts().to_dict()))
        sc("ceil_lin_insample", h, gt, fit_poly(gt, g_or, 1))
        sc("c1_levelfix_oracle", h, gt, c1 - c1.mean(0) + gt.mean(0))
        sc("c1_smooth_quad", h, gt, fit_poly(c1, tg.to_numpy(), 2))
        pool = ["historical"] + train
        sc("poolreg_quad_indexlevel", h, gt, fit_poly(np.concatenate([libs[s]["idx"] for s in pool]),
           np.concatenate([A.smoothed_gmt(libs, s) for s in pool]), 2, tg.to_numpy()))

if __name__ == "__main__":
    main()
