#!/usr/bin/env python3
"""Smoke test for DFLS-S40: run the module's smoke function on 3 years."""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

def main():
    print("Testing import...", flush=True)
    try:
        import dfls_s40
        print("Import OK", flush=True)
    except Exception as e:
        print(f"Import FAILED: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return 1

    # Run smoke with 2 workers (quick test on 3 years: 2015, 2040, 2099)
    print("Running smoke test (3 years, 2 workers)...", flush=True)
    try:
        dfls_s40.smoke(2)
        print("Smoke test PASSED", flush=True)
        return 0
    except Exception as e:
        print(f"Smoke test FAILED: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
