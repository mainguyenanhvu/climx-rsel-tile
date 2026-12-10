#!/usr/bin/env python3
import sys
import os
import pandas as pd
import numpy as np

def main():
    base_path = '/DATA1/vumna/climx/dfls/climx_dfls_s20_pool45_gspan_r1.parquet'
    snap_path = '/DATA1/vumna/climx/dfls/climx_dfls20snap_r1.parquet'
    dfls20_path = '/DATA1/vumna/climx/dfls/climx_dfls20_r1.parquet'
    out_dir = '/home/vumna/projects/myspace/competitions/climx/out'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'climx_best_arm_composite.parquet')

    print(f"Loading base (DFLS-GSPAN): {base_path}")
    base_df = pd.read_parquet(base_path)

    print(f"Loading SNAP (DFLS20-SNAP): {snap_path}")
    snap_df = pd.read_parquet(snap_path)

    print(f"Loading DFLS20R1: {dfls20_path}")
    dfls20_df = pd.read_parquet(dfls20_path)

    # Per-stratum best-arm composite assignment based on 2-holdout LOSO evaluation:
    # TR: SNAP reaches 0.19495 vs GSPAN 0.19135 (+0.00360 gain)
    # ID: DFLS20R1 reaches 0.08783 vs GSPAN 0.08781 (+0.00002 gain)
    # All other 13 indices: DFLS-GSPAN is the best overall arm
    composite_df = base_df.copy()
    composite_df['TR'] = snap_df['TR']
    composite_df['ID'] = dfls20_df['ID']

    # Validation
    assert composite_df.shape == (4755456, 16), f"Unexpected shape {composite_df.shape}"
    assert not composite_df.isna().any().any(), "Composite contains NaNs"
    assert np.isfinite(composite_df.drop(columns=['row_id']).values).all(), "Composite contains non-finite values"

    print(f"Writing best-arm composite parquet to: {out_path}")
    composite_df.to_parquet(out_path, index=False)
    print("Composition completed successfully.")

if __name__ == '__main__':
    main()
