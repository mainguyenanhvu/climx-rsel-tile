"""Scoring: the official rnNSE.score (unchanged) plus a vectorised array form checked equal to it."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import CLIMX_REPO, INDEX_COLS

sys.path.insert(0, str(CLIMX_REPO))
import rnNSE  # noqa: E402  official metric

MASK, LATS = rnNSE._decode_mask()
COSW = np.cos(np.deg2rad(LATS))
REGIONS = np.unique(MASK[MASK >= 0])


def to_frame(arr: np.ndarray) -> pd.DataFrame:
    """(T, 15, 192, 288) -> DataFrame rows ordered time, lat, lon (row_id 0..N-1)."""
    T = arr.shape[0]
    flat = arr.transpose(0, 2, 3, 1).reshape(T * arr.shape[2] * arr.shape[3], arr.shape[1])
    df = pd.DataFrame(flat.astype(np.float64), columns=INDEX_COLS)
    df.insert(0, "row_id", np.arange(len(df)))
    return df


def official_score(gt: np.ndarray, pred: np.ndarray) -> float:
    """Official rnNSE.score on (T, 15, 192, 288) arrays."""
    return float(rnNSE.score(to_frame(gt), to_frame(pred), "row_id"))


def per_index_scores(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Vectorised replica of rnNSE.score, returned per index (the score is their mean).

    Parameters
    ----------
    gt, pred : np.ndarray
        (T, 15, 192, 288) arrays in INDEX_COLS order.
    """
    out = {}
    for k, name in enumerate(INDEX_COLS):
        g = gt[:, k].astype(np.float64)
        p = pred[:, k].astype(np.float64)
        var = g.var(axis=0)
        mse = ((g - p) ** 2).mean(axis=0)
        valid = var > rnNSE._VAR_EPS_SQ
        r2 = np.where(valid, 1.0 - mse / np.maximum(var, rnNSE._VAR_EPS_SQ), np.nan)
        nn = np.where(valid, r2 / (2.0 - r2), np.nan)
        regs = []
        for rc in REGIONS:
            inr = (MASK == rc) & valid
            w = COSW[:, None] * inr
            tw = w.sum()
            if tw < 1e-12:
                continue
            regs.append(float(np.sum(nn[inr] * w[inr]) / tw))
        out[name] = float(np.mean(regs)) if regs else np.nan
    return out


def score(gt: np.ndarray, pred: np.ndarray) -> float:
    """Mean over indices of per_index_scores (equals the official score)."""
    v = [x for x in per_index_scores(gt, pred).values() if np.isfinite(x)]
    return float(np.mean(v))
