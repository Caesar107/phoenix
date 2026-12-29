"""Package bootstrap: put ROOT + vendor on sys.path (relative paths only)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ensure_path() -> Path:
    root = str(ROOT)
    vendor = str(ROOT / "vendor")
    if root not in sys.path:
        sys.path.insert(0, root)
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    return ROOT
