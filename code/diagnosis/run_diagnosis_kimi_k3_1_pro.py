"""Downstream diagnosis script for KIMI-k3.1-pro."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnosis_runner import cli_main

MODEL_KEY = "KIMI-k3.1-pro"

if __name__ == "__main__":
    cli_main(MODEL_KEY)
