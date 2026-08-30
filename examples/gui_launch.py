#!/usr/bin/env python3
"""Convenience launcher for the Noor dashboard (Stage 6).

    python examples/gui_launch.py                  # localhost:8777
    python examples/gui_launch.py --host 0.0.0.0 --port 8777
    python examples/gui_launch.py --no-warm        # skip background warm-up
"""
from __future__ import annotations

import os
import sys

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if here not in sys.path:
    sys.path.insert(0, here)

from gui import app as gui


if __name__ == "__main__":
    gui.main()
