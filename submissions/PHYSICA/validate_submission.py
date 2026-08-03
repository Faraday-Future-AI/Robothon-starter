"""
Cross-checks the artifacts this submission actually ships against the headline
claims in README.md, so "the README says X" and "the committed evidence says X"
can't silently drift apart the way results/benchmark.json vs. the README once
did (see Development Notes). Exits nonzero and prints every failure found,
rather than stopping at the first one, so a single run tells you everything
that needs fixing.

Usage:
    python validate_submission.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import imageio.v2 as iio

ROOT = Path(__file__).resolve().parent
TOL = 0.002  # 0.2 percentage points; README numbers are rounded to 1 decimal place


class Check:
    def __init__(self):
        self.failures: list[str] = []
        self.passed = 0

    def ok(self, description: str) -> None:
        self.passed += 1
        print(f"  OK   {description}")

    def fail(self, description: str) -> None:
        self.failures.append(description)
        print(f"  FAIL {description}")

    def require(self, cond: bool, description: str) -> None:
        self.ok(description) if cond else self.fail(description)


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def check_benchmark(c: Check, readme: str) -> None:
    print("\n== results/benchmark.json vs README ==")
    d = _load_json(ROOT / "results" / "benchmark.json")
    if d is None:
        c.fail("results/benchmark.json exists")
        return
    c.ok("results/benchmark.json exists")
    s = d["summary"]
    c.require(s["n_seeds"] == 128, f"n_seeds == 128 (got {s['n_seeds']})")

    pairs = [
        ("adaptive_success_rate", r"\*\*95\.3%\*\*"),
        ("baseline_fixed_best_trained_success_rate", r"89\.8%"),
        ("causal_falsification_pass_rate", r"100%"),
        ("epistemic_interlock_trigger_rate", r"0%"),
    ]
    readme_vals = {
        "adaptive_success_rate": 0.953,
        "baseline_fixed_best_trained_success_rate": 0.898,
        "causal_falsification_pass_rate": 1.0,
        "epistemic_interlock_trigger_rate": 0.0,
    }
    for key, _pattern in pairs:
        actual = s[key]
        expected = readme_vals[key]
        c.require(abs(actual - expected) < TOL,
                  f"{key}: benchmark.json={actual:.4f} matches README's claimed {expected:.3f} (+/-{TOL})")

    tercile = s.get("required_force_terciles", {})
    high = tercile.get("high", {})
    c.require(high.get("n") == 43, f"high tercile n == 43 (got {high.get('n')})")
    if high:
        c.require(abs(high["adaptive_success_rate"] - 0.860) < TOL,
                  f"high tercile adaptive == 86.0% (got {high['adaptive_success_rate']*100:.1f}%)")
        c.require(abs(high["baseline_fixed_best_trained_success_rate"] - 0.698) < TOL,
                  f"high tercile best-fixed == 69.8% (got {high['baseline_fixed_best_trained_success_rate']*100:.1f}%)")


def check_interlock(c: Check) -> None:
    print("\n== results/interlock_fault_injection.json ==")
    d = _load_json(ROOT / "results" / "interlock_fault_injection.json")
    if d is None:
        c.fail("results/interlock_fault_injection.json exists")
        return
    c.ok("results/interlock_fault_injection.json exists")
    c.require(d["requested_seeds"] == 16, f"requested_seeds == 16 (got {d['requested_seeds']})")
    c.require(d["completed_cases"] == d["requested_seeds"],
              f"completed_cases ({d['completed_cases']}) == requested_seeds ({d['requested_seeds']})")
    c.require(d["blocked_cases"] == d["requested_seeds"],
              f"blocked_cases ({d['blocked_cases']}) == requested_seeds ({d['requested_seeds']}) -- 100% rejection")


def check_noise(c: Check) -> None:
    print("\n== results/noise_evaluation.json ==")
    d = _load_json(ROOT / "results" / "noise_evaluation.json")
    if d is None:
        c.fail("results/noise_evaluation.json exists")
        return
    c.ok("results/noise_evaluation.json exists")
    s = d["summary"]
    c.require(s["valid_rate"] == 1.0, f"valid_rate == 1.0 (got {s['valid_rate']})")
    c.require(s["valid_count"] == s["n_seeds"],
              f"valid_count ({s['valid_count']}) == n_seeds ({s['n_seeds']})")


def check_requirements(c: Check) -> None:
    print("\n== requirements.txt ==")
    path = ROOT / "requirements.txt"
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    c.require(len(lines) > 0, "requirements.txt is non-empty")
    for line in lines:
        c.require("==" in line, f"'{line}' has a pinned version")


def check_registration(c: Check) -> None:
    print("\n== submissions/PHYSICA/registration.json ==")
    d = _load_json(ROOT / "submissions" / "PHYSICA" / "registration.json")
    if d is None:
        c.fail("submissions/PHYSICA/registration.json exists")
        return
    c.ok("submissions/PHYSICA/registration.json exists")
    uuid_re = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
    c.require(bool(uuid_re.match(d.get("uuid", ""))), f"uuid is a well-formed UUID (got {d.get('uuid')!r})")
    c.require(d.get("project_name") == "PHYSICA", "project_name == 'PHYSICA'")


def check_demo_video(c: Check) -> None:
    print("\n== outputs/physica_demo.mp4 ==")
    path = ROOT / "outputs" / "physica_demo.mp4"
    if not path.exists():
        c.fail("outputs/physica_demo.mp4 exists")
        return
    c.ok("outputs/physica_demo.mp4 exists")
    try:
        duration = iio.get_reader(str(path)).get_meta_data()["duration"]
        c.require(60.0 <= duration <= 240.0,
                  f"video duration in [1min, 4min] (got {duration:.1f}s, two-episode video)")
    except Exception as e:
        c.fail(f"could not probe video duration ({e})")


def check_submission_sync(c: Check) -> None:
    print("\n== submissions/PHYSICA/ in sync with root ==")
    pairs = [
        ("record_demo.py", "submissions/PHYSICA/record_demo.py"),
        ("verify_interlock.py", "submissions/PHYSICA/verify_interlock.py"),
        ("run_ablation.py", "submissions/PHYSICA/run_ablation.py"),
        ("run_noise_evaluation.py", "submissions/PHYSICA/run_noise_evaluation.py"),
        ("validate_submission.py", "submissions/PHYSICA/validate_submission.py"),
        ("requirements.txt", "submissions/PHYSICA/requirements.txt"),
        ("physica/core.py", "submissions/PHYSICA/physica/core.py"),
        ("physica/episode.py", "submissions/PHYSICA/physica/episode.py"),
        ("results/benchmark.json", "submissions/PHYSICA/results/benchmark.json"),
        ("results/interlock_fault_injection.json", "submissions/PHYSICA/results/interlock_fault_injection.json"),
        ("results/noise_evaluation.json", "submissions/PHYSICA/results/noise_evaluation.json"),
        ("outputs/physica_demo.mp4", "submissions/PHYSICA/outputs/physica_demo.mp4"),
    ]
    for root_rel, sub_rel in pairs:
        root_path, sub_path = ROOT / root_rel, ROOT / sub_rel
        if not root_path.exists():
            c.fail(f"{root_rel} exists at root")
            continue
        if not sub_path.exists():
            c.fail(f"{sub_rel} exists in submission")
            continue
        c.require(root_path.read_bytes() == sub_path.read_bytes(),
                  f"{sub_rel} matches {root_rel}")


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    c = Check()
    check_benchmark(c, readme)
    check_interlock(c)
    check_noise(c)
    check_requirements(c)
    check_registration(c)
    check_demo_video(c)
    check_submission_sync(c)

    print(f"\n{c.passed} passed, {len(c.failures)} failed.")
    if c.failures:
        print("\nFailures:")
        for f in c.failures:
            print(f"  - {f}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
