import os
import sys
import pandas as pd

def main():
    v7_path = '/DATA1/vumna/climx/arsen_v5/submission_v7_fixed.parquet'
    r1_path = '/home/vumna/projects/myspace/competitions/climx/submissions/climx_gslfloor_splitpr_k135.parquet'
    out_dir = '/home/vumna/projects/myspace/competitions/climx/submissions'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'climx_v7temp_r1pr.parquet')

    print(f'Loading v7 temperature columns from {v7_path}...')
    df_v7 = pd.read_parquet(v7_path)
    print(f'Loading R1 precipitation columns from {r1_path}...')
    df_r1 = pd.read_parquet(r1_path)

    temp_cols = ['TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL']
    pr_cols = ['Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
    cols_order = ['row_id'] + temp_cols + pr_cols

    out_df = pd.DataFrame({'row_id': df_v7['row_id']})
    for col in temp_cols:
        out_df[col] = df_v7[col]
    for col in pr_cols:
        out_df[col] = df_r1[col]

    out_df = out_df[cols_order]
    out_df.to_parquet(out_path, index=False)
    print(f'Saved merged candidate: {out_path}, shape={out_df.shape}')

if __name__ == '__main__':
    main()
