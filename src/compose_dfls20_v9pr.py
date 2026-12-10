import os
import sys
import pandas as pd

def main():
    dfls_path = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/dfls/climx_dfls20_r1.parquet'
    v9_path = os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + '/upstream_s9/submission_v9_up.parquet'
    out_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'climx_dfls20_v9pr.parquet')

    print(f'Loading DFLS20R1 temperature columns from {dfls_path}...')
    df_dfls = pd.read_parquet(dfls_path)
    print(f'Loading v9 precipitation columns from {v9_path}...')
    df_v9 = pd.read_parquet(v9_path)

    temp_cols = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL']
    pr_cols = ['Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
    cols_order = ['row_id'] + temp_cols + pr_cols

    out_df = pd.DataFrame({'row_id': df_dfls['row_id']})
    for col in temp_cols:
        out_df[col] = df_dfls[col]
    for col in pr_cols:
        out_df[col] = df_v9[col]

    out_df = out_df[cols_order]
    out_df.to_parquet(out_path, index=False)
    print(f'Saved merged candidate: {out_path}, shape={out_df.shape}')

if __name__ == '__main__':
    main()
