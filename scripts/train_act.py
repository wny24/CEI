#!/usr/bin/env python3
"""Train LeRobot ACT on CEI-synthesized NPZ demos."""

from __future__ import annotations

import sys
from pathlib import Path

_CEI_ROOT = Path(__file__).resolve().parents[1]
if str(_CEI_ROOT) not in sys.path:
    sys.path.insert(0, str(_CEI_ROOT))

from cei.act.train import parse_args, train


if __name__ == "__main__":
    train(parse_args())
