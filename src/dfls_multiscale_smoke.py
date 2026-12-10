"""Smoke test for multi-scale DFLS."""
import os
import subprocess
import sys

def main():
    # Run smoke test with 2 workers
    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    # Use the climx conda env python
    python = "/home/vumna/anaconda3/envs/climx/bin/python"
    script = "/home/vumna/projects/myspace/competitions/climx/src/dfls_multiscale.py"
    
    result = subprocess.run(
        [python, script, "smoke", "2"],
        env=env,
        cwd="/home/vumna/projects/myspace/competitions/climx",
        capture_output=True,
        text=True,
        timeout=300  # 5 minutes
    )
    print("STDOUT:", result.stdout)
    print("STDERR:", result.stderr)
    print("Return code:", result.returncode)
    
    # Check output file
    out_path = "/DATA1/vumna/climx/dflsq/climx_dfls_multiscale.parquet"
    if os.path.exists(out_path):
        import pandas as pd
        df = pd.read_parquet(out_path)
        print(f"Output shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        assert df.shape == (4755456, 16), f"Wrong shape: {df.shape}"
        assert list(df.columns) == ['row_id', 'TXx', 'TNn', 'SU', 'TR', 'FD', 'ID', 'WSDI', 'CSDI', 'GSL', 'Rx5day', 'CDD', 'CWD', 'R95p', 'R10mm', 'SDII']
        print("SMOKE PASS")
        return 0
    else:
        print(f"Output not found: {out_path}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
