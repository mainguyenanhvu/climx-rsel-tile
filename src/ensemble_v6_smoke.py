#!/usr/bin/env python3
"""Smoke test for ensemble_v6.py - runs via the script's smoke mode."""
import sys
sys.path.insert(0, '/home/vumna/projects/myspace/competitions/climx/src')

from ensemble_v6 import smoke

if __name__ == "__main__":
    smoke()
