"""conftest.py — make `src` importable from the tests/ directory.

This lets reviewers run `pytest tests/` from the project root without
needing to know the package layout. Pytest auto-loads conftest.py.
"""
import sys
from pathlib import Path

# Add the project root (one level up from tests/) to sys.path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
