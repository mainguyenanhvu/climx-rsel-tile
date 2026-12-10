"""Smoke test for ebm_gmt.py: quick fit on 2 scenarios, verify output."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ebm_gmt

def main():
    # Run the smoke test via the module's --smoke flag
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "ebm_gmt", "--smoke"],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=120
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr, file=sys.stderr)
    if result.returncode != 0:
        print(f"SMOKE FAILED with return code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)
    print("SMOKE PASSED")

if __name__ == "__main__":
    main()
