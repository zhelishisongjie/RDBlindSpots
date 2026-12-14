"""Downstream diagnosis script for DeepSeek-V4.1-Flash-1017."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnosis_runner import cli_main

MODEL_KEY = "DeepSeek-V4.1-Flash-1017"

if __name__ == "__main__":
    cli_main(MODEL_KEY)
