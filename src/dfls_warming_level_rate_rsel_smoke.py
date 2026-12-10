#!/usr/bin/env python3
"""Smoke test for dfls_warming_level_rate_rsel: single year K=5 on ssp245."""
import os
from pathlib import Path
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
import dfls_warming_level_rate_rsel as WLR

# Run smoke test: 2050, K=5
scratch = Path(os.environ.get("CLIMX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")) + "/tmp/smoke_wlr_rsel")
WLR.smoke(scratch, 2050, 5)
