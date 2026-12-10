#!/usr/bin/env python3
"""Smoke test for dfls_warming_level_rate_rsel: single year K=5 on ssp245."""
from pathlib import Path
import sys
sys.path.insert(0, "/home/vumna/projects/myspace/competitions/climx/src")
import dfls_warming_level_rate_rsel as WLR

# Run smoke test: 2050, K=5
scratch = Path("/DATA1/vumna/climx/tmp/smoke_wlr_rsel")
WLR.smoke(scratch, 2050, 5)
