"""Unit tests for audit.py — guards against the worst anti-patterns."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("audit", ROOT / "audit.py")
audit = importlib.util.module_from_spec(SPEC)
sys.modules["audit"] = audit
SPEC.loader.exec_module(audit)


def test_clean_src_passes(tmp_path, monkeypatch):
    (tmp_path / "ok.py").write_text("x = 1\ny = data.time\n")
    monkeypatch.setattr(audit, "SRC", tmp_path)
    assert audit.audit(tmp_path) == 0


def test_forbidden_sleep_fails(tmp_path, monkeypatch):
    (tmp_path / "bad.py").write_text("import time\ntime.sleep(0.1)\n")
    monkeypatch.setattr(audit, "SRC", tmp_path)
    assert audit.audit(tmp_path) == 1
