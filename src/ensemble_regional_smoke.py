#!/usr/bin/env python3
"""Smoke test entry point for ensemble_regional.py."""
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "src"))

from ensemble_regional import smoke

if __name__ == "__main__":
    smoke()
