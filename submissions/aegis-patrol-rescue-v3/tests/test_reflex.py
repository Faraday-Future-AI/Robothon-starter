"""Unit tests for the slip reflex."""
from src.reflex import SlipReflex, ReflexRecord


def test_reflex_initial_state():
    r = SlipReflex()
    assert r.n_force_calls == 0
    assert r.events == []
    assert r.min_margin == float("inf")


def test_reflex_export_empty():
    import tempfile
    from pathlib import Path
    r = SlipReflex()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = Path(f.name)
    r.export_log(path)
    data = path.read_text()
    assert "n_reflex_events" in data
    assert "n_force_calls" in data


def test_reflex_record_serializable():
    rec = ReflexRecord(t=1.5, margin_before=-0.02, n_force=0.1, f_t_force=0.2, body="ball")
    d = rec.__dict__
    assert d["t"] == 1.5
    assert d["margin_before"] == -0.02
    assert d["body"] == "ball"
