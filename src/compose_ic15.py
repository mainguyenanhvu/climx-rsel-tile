"""IC15 on the TILE carrier (brief 20261213). Target year 2015 = carrier realizations + copies of calendar year 2015 of each
training SSP (ssp126, ssp370, ssp585), equal weight, same-year share 0.4 for all 15 indices and all cells: temperature fields
45 + 10 x 3 = 75 realizations, pr fields 135 + 30 x 3 = 225
(host replies 3552834 and 3565981). The same-year members are unmodified daily fields, so their indices are the official-code
values in derived/indexlib. Years 2016-2100 are the carrier's. argv: TEMP.parquet PR.parquet LIB OUT.parquet"""
import sys, os, numpy as np, pandas as pd
T, P, LIB, OUT = sys.argv[1:5]; S = 30 / 75; N = 192 * 288
t = pd.read_parquet(T); p = t if P == T else pd.read_parquet(P)
assert len(t) == len(p) == 86 * N and list(t.columns) == list(p.columns) and (t.iloc[:, 0].values == p.iloc[:, 0].values).all()
cols = list(t.columns[1:]); print("cols", cols, "first ids", t.iloc[0, 0], t.iloc[N - 1, 0], t.iloc[N, 0])
zs = [np.load(f"{LIB}/{s}/2015.npz")["idx"].reshape(15, -1).astype(np.float64) for s in ("ssp126", "ssp370", "ssp585")]
sy = np.mean(zs, 0); out = t.copy()
for k, c in enumerate(cols):
    src = (t if k < 9 else p)[c].to_numpy(); x = src.astype(np.float64).copy(); a = x[:N].copy(); ok = np.isfinite(sy[k])
    x[:N][ok] = (1 - S) * a[ok] + S * sy[k][ok]
    out[c] = x.astype(src.dtype)
    print("%-6s nonfinite same-year cells %d | corr(carrier 2015, same-year) %.4f | 2015 mean %.4f -> %.4f | 2016+ max|d| %.1e" % (
        c, (~ok).sum(), np.corrcoef(a[ok], sy[k][ok])[0, 1], a.mean(), x[:N].mean(), abs(out[c].to_numpy()[N:] - src[N:]).max()))
assert np.isfinite(out[cols].to_numpy(np.float64)).all()
out.to_parquet(OUT + ".tmp", index=False); os.replace(OUT + ".tmp", OUT); print("WROTE", OUT)
