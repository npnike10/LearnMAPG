#!/usr/bin/env python3
"""Compatibility entry point; implementation lives in scripts/analysis."""
import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "scripts/analysis/plot_wandb.py"), run_name="__main__")
