"""Convenience entry point to run the Alberta Oil Sands Well Log QA pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly without editable install
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from oilsands_qa.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
