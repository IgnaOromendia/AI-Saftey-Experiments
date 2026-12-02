"""Expose the modules in `boat-race` under a Python package name."""

from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / 'boat-race')]
