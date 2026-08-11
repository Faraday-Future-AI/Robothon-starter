#!/usr/bin/env python3
"""Serve the surface cockpit.

    python tools/cockpit.py --seed 15 --latency 1.0

Then open http://127.0.0.1:8770. The vehicle surveys the panel; when the image
does not identify the faulty connector it asks you, over the same delayed link
the evaluation uses.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightlag.cockpit import serve  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=15, help="episode seed (15 is an ambiguous panel)")
    ap.add_argument("--latency", type=float, default=None, help="one-way delay override (s)")
    ap.add_argument("--port", type=int, default=8770)
    raise SystemExit(serve(**vars(ap.parse_args())))
