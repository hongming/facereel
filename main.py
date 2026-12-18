#!/usr/bin/env python3
"""FaceReel CLI entry point.

Examples:
    uv run python main.py doctor
    uv run python main.py search --reference data/reference/person_001 --images data/images
    uv run python main.py search --reference data/reference/person_001 --videos data/videos --sample-fps 2
    uv run python main.py benchmark --videos data/videos --duration 60
    uv run python main.py evaluate --ground-truth data/ground_truth.csv
"""

from __future__ import annotations

import sys

from facereel.cli import main

if __name__ == "__main__":
    sys.exit(main())
