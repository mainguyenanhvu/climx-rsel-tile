"""EBM-GMT trajectory for member selection using the existing two-box EBM from gmt_model.py.

This module extracts the ssp245 GMT trajectory from the fitted two-box EBM (gmt_model.py),
which uses standard published forcing expressions (Myhre et al. 1998, Held et al. 2010)
fitted on ClimX simulated GMT. This is the "emu" trajectory used in DFLS_GMT=emu.

Reserve R2 (brief 2026-12-06): "a two-layer energy-balance GMT with the standard published
forcing expressions (now ruled legal, O2), fitted on ClimX only. It would replace the
GSPAN GMT trajectory behind member selection."

The emu trajectory is already a two-box EBM fitted on ClimX data. Using it for member
selection instead of the span trajectory (which has 1.46% residual, 0.19 K rms error)
should improve the 45-member temperature pool selection.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analog import TRAIN_SSPS, load_lib, gmt_series
from common import DERIVED
import gmt_model as GM

# DFLS smoothing sigma (years) - from env or default 20
DFLS_SIG = float(os.environ.get("DFLS_SIG", 20.0))


def get_emu_gmt_trajectory() -> tuple[pd.Series, dict]:
    """Get the emu GMT trajectory for ssp245 from the fitted two-box EBM.

    This uses gmt_model.py's selection logic (leave-one-SSP-out on training scenarios)
    to choose the best two-box variant and timescales, then predicts ssp245.
    """
    df = GM.load_forcings()
    libs = {s: load_lib(s) for s in ["historical"] + TRAIN_SSPS}
    gm = gmt_series(libs)

    # Select best two-box variant and timescales (same as analog.target_gmt)
    taus, cv = GM.select_taus(df, gm, TRAIN_SSPS)
    beta = GM.fit(df, gm, TRAIN_SSPS, taus)
    pred = GM.predict(df, "ssp245", beta, taus)

    # Get the chosen variant info
    chosen = GM.LAST_SELECTION.get("chosen", ["unknown"])
    loso_rmse = GM.LAST_SELECTION.get("chosen_loso_rmse", None)

    info = {
        "taus": [float(t) for t in taus],
        "cv_rmse": float(cv),
        "beta": beta.tolist(),
        "variant": chosen[0] if chosen else "unknown",
        "loso_rmse": loso_rmse,
        "sigma": float(DFLS_SIG),
        "source": "gmt_model.py two-box EBM (emu trajectory)"
    }

    return pred, info


def save_trajectory(tg: pd.Series, info: dict, out_path: Path) -> None:
    """Save trajectory and info to npz."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, gmt=tg.to_numpy(), years=tg.index.to_numpy(), info=info)


def load_trajectory(path: Path) -> tuple[pd.Series, dict]:
    """Load trajectory and info from npz."""
    z = np.load(path, allow_pickle=True)
    tg = pd.Series(z["gmt"], index=z["years"])
    info = z["info"].item()
    return tg, info


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Get emu GMT trajectory for ssp245")
    parser.add_argument("--out", type=Path, default=DERIVED / "ebm_gmt_ssp245.npz",
                        help="Output npz file")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test")
    args = parser.parse_args()

    if args.smoke:
        # Quick test: just verify the trajectory can be generated
        tg, info = get_emu_gmt_trajectory()
        print(f"SMOKE: emu trajectory for ssp245 generated")
        print(f"  variant: {info['variant']}, taus: {info['taus']}")
        print(f"  ssp245 GMT range: {tg.min():.3f} - {tg.max():.3f} K")
        print(f"  LOSO RMSE: {info.get('loso_rmse', 'N/A')}")
        sys.exit(0)

    # Full trajectory
    tg, info = get_emu_gmt_trajectory()
    print(f"Emu GMT trajectory for ssp245")
    print(f"  variant: {info['variant']}, taus: {info['taus']}")
    print(f"  LOSO RMSE: {info.get('loso_rmse', 'N/A')}")
    save_trajectory(tg, info, args.out)
    print(f"Saved to {args.out}")
