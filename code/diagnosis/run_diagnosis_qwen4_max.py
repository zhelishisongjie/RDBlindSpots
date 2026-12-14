"""Downstream diagnosis script for Qwen4-max."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnosis_runner import cli_main

MODEL_KEY = "Qwen4-max"

if __name__ == "__main__":
    cli_main(MODEL_KEY)
