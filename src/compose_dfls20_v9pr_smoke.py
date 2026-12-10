import os
import sys
import pandas as pd
import numpy as np

def smoke():
    dfls_path = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/dfls/climx_dfls20_r1.parquet'
    v9_path = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/upstream_s9/submission_v9_up.parquet'

    assert os.path.exists(dfls_path), f"Missing {dfls_path}"
    assert os.path.exists(v9_path), f"Missing {v9_path}"

    df_dfls = pd.read_parquet(dfls_path)
    df_v9 = pd.read_parquet(v9_path)

    assert len(df_dfls) == 4755456, f"dfls len {len(df_dfls)}"
    assert len(df_v9) == 4755456, f"v9 len {len(df_v9)}"

    temp_cols = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL']
    pr_cols = ['Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']

    for c in temp_cols:
        assert not df_dfls[c].isna().any(), f"NaN in dfls {c}"
    for c in pr_cols:
        assert not df_v9[c].isna().any(), f"NaN in v9 {c}"

    print("SMOKE TEST PASS: all inputs verified")

if __name__ == '__main__':
    smoke()
