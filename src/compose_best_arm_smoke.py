#!/usr/bin/env python3
import sys
import os
import subprocess

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    python_bin = '/home/vumna/anaconda3/envs/climx/bin/python'
    out_path = '/home/vumna/projects/myspace/competitions/climx/out/climx_best_arm_composite.parquet'
    
    print("Running compose_best_arm.py...")
    compose_script = os.path.join(script_dir, 'compose_best_arm.py')
    res = subprocess.run([python_bin, compose_script], check=True, capture_output=True, text=True)
    print(res.stdout)

    print("Running validate_sub.py...")
    validate_script = os.path.join(script_dir, 'validate_sub.py')
    res_val = subprocess.run([python_bin, validate_script, out_path], check=True, capture_output=True, text=True)
    print("Validation output:")
    print(res_val.stdout)
    assert 'PASS' in res_val.stdout or res_val.returncode == 0, "Validation failed!"
    print("SMOKE TEST PASS")

if __name__ == '__main__':
    main()
