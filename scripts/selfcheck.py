#!/usr/bin/env python3
"""仓库内自检入口：python3 scripts/selfcheck.py [--no-real]"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai.receipt.selfcheck import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
