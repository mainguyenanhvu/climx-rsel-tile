"""TILE-AER (deep round 20261210.164207, BOLD): per-tile aerosol series from organiser SO2 emission maps.

so2_tiles(bands) -> {scen: (nyears, NB) float64 annual tile sums (cos-lat area weighted, months averaged)} for
historical 1850-2014 and ssp126/ssp245/ssp370/ssp585 2015-2100, read from the full-resolution organiser forcing
files (192 x 288, the target grid; SO2 dims forcing_scenario, time_month, lat, lon). Cached by tile layout under
$CLIMX_DATA/tileaer/. Organiser data only.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

FULL = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))) / "hf" / "full"
HIST = FULL / "NorESM2-MM_r1i1p1f1_with_forcing_hist_train_1932_2014.nc"  # SO2 axis 1980 months = 1850-2014
SSPF = FULL / "NorESM2-MM_r1i1p1f1_with_forcing_forcings_all.nc"  # 4 scenarios x 1032 months
CACHE = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))) / "tileaer"


def _annual_tiles(path: Path, si: int, nmon: int, bands, cw: np.ndarray) -> np.ndarray:
    assert nmon % 12 == 0
    ny = nmon // 12
    out = np.empty((ny, len(bands)))
    with Dataset(path) as ds:
        v = ds["SO2"]
        assert v.dimensions == ("forcing_scenario", "time_month", "lat", "lon"), v.dimensions
        assert v.shape[1] == nmon and v.shape[2:] == cw.shape, (v.shape, nmon)
        for y in range(ny):
            a = np.ma.filled(np.asarray(v[si, 12 * y:12 * y + 12], dtype=np.float64), np.nan).mean(0) * cw
            assert np.isfinite(a).all()
            for b, (r0, r1, c0, c1) in enumerate(bands):
                out[y, b] = a[r0:r1, c0:c1].sum()
    return out


def so2_tiles(bands, lats: np.ndarray) -> dict:
    key = hashlib.sha256(json.dumps([list(map(int, b)) for b in bands]).encode()).hexdigest()[:10]
    f = CACHE / f"so2_tiles_{key}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    cw = np.cos(np.deg2rad(lats))[:, None] * np.ones((1, 288))
    with Dataset(SSPF) as ds:
        names = [str(x) for x in ds["forcing_scenario"][:]]
    res = {"historical": _annual_tiles(HIST, 0, 1980, bands, cw)}
    for s in ("ssp126", "ssp245", "ssp370", "ssp585"):
        res[s] = _annual_tiles(SSPF, names.index(s), 1032, bands, cw)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / f".so2_tiles_{key}.tmp.npz"
    np.savez(tmp, **res)
    tmp.replace(f)
    return res


def log_series(raw: dict, smoother, sig: float) -> dict:
    """{scen: (86, NB)} sigma-sig smooth of log tile SO2 on the continuous hist+SSP record (as the tas levels).
    Floor: 1e-6 x the largest tile value of the whole record (tiles without emissions stay finite)."""
    fl = 1e-6 * max(float(v.max()) for v in raw.values())
    h = np.log(np.maximum(raw["historical"], fl))
    nh = len(h)
    Sa = smoother(nh + 86, sig)[-86:]
    return {s: Sa @ np.concatenate([h, np.log(np.maximum(raw[s], fl))]) for s in raw if s != "historical"}
