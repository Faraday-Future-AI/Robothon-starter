"""Submission validator callable with ``python -m industrial_inspector.validate``."""

from __future__ import annotations

import runpy
from pathlib import Path


def main() -> int:
    script = Path(__file__).resolve().parent.parent / "scripts" / "validate_submission.py"
    namespace = runpy.run_path(str(script))
    return int(namespace["validate"]())


if __name__ == "__main__":
    raise SystemExit(main())
