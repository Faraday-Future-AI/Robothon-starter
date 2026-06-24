#!/usr/bin/env python3
"""audit.py — static anti-cheat scanner.

Fails the build if any source file contains a forbidden time-scheduling
API. The Robothon judging rubric explicitly rewards sensor-gated control
and penalizes "scripted" behavior. This script makes the absence of such
patterns a hard CI gate.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"

FORBIDDEN = [
    r"\btime\.sleep\s*\(",
    r"\btime\.time\s*\(",
    r"\bdatetime\.now\s*\(",
    r"\bdatetime\.today\s*\(",
    r"\bdatetime\.utcnow\s*\(",
    r"\bperf_counter\s*\(",
    r"\bmonotonic\s*\(",
]

ALLOWLIST_FILES = {"audit.py"}


def audit(src_dir: Path = SRC) -> int:
    violations: list[str] = []
    for p in src_dir.rglob("*.py"):
        if p.name in ALLOWLIST_FILES:
            continue
        text = p.read_text(encoding="utf-8")
        for pattern in FORBIDDEN:
            for match in re.finditer(pattern, text):
                line_no = text.count("\n", 0, match.start()) + 1
                # Display the path as it is — may be inside or outside HERE
                try:
                    rel = p.relative_to(HERE)
                except ValueError:
                    rel = p
                violations.append(f"  {rel}:{line_no}  matches {pattern!r}")
    if violations:
        print("❌ audit.py found forbidden time-scheduling calls:")
        for v in violations:
            print(v)
        print("\nAll time control must come from MuJoCo's mj_step / data.time.")
        return 1
    print("✓ audit.py passed — no time.sleep / time.time / datetime.now in src/")
    return 0


if __name__ == "__main__":
    sys.exit(audit())
