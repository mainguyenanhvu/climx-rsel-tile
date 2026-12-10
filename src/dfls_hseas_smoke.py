#!/usr/bin/env python3
"""Smoke test for DFLS-HSEAS."""
import os
import subprocess
import sys

def run_smoke():
    """Run the check mode which does a 2-year smoke test."""
    result = subprocess.run([
        sys.executable, "dfls_hseas.py", "check", "2"
    ], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src", capture_output=True, text=True, timeout=300)
    print("STDOUT:", result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    print("Return code:", result.returncode)
    return result.returncode == 0

if __name__ == "__main__":
    success = run_smoke()
    sys.exit(0 if success else 1)
