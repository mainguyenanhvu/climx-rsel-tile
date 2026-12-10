import os
import sys
import pandas as pd
import numpy as np

def smoke():
    v7_path = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/upstream_s9/submission_v7_up.parquet'
    r1_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/submissions/climx_gslfloor_splitpr_k135.parquet'

    assert os.path.exists(v7_path), f"Missing {v7_path}"
    assert os.path.exists(r1_path), f"Missing {r1_path}"

    df_v7 = pd.read_parquet(v7_path)
    df_r1 = pd.read_parquet(r1_path)

    assert len(df_v7) == 4755456, f"v7 len {len(df_v7)}"
    assert len(df_r1) == 4755456, f"r1 len {len(df_r1)}"

    temp_cols = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL']
    pr_cols = ['Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']

    for c in temp_cols:
        assert not df_v7[c].isna().any(), f"NaN in v7 {c}"
    for c in pr_cols:
        assert not df_r1[c].isna().any(), f"NaN in r1 {c}"

    print("SMOKE TEST PASS: all inputs verified")

if __name__ == '__main__':
    smoke()
