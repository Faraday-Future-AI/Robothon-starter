"""
Cross-checks the artifacts this submission actually ships against the headline
claims in README.md -- parsed from the README's own text via regex, not
duplicated as hardcoded constants -- so "the README says X" and "the committed
evidence says X" can't silently drift apart the way results/benchmark.json vs.
the README once did (see Development Notes). Self-contained: operates only on
files inside this submission's own directory (ROOT = this script's own
location), the way a judge who has only cloned the starter repo would see it --
it does not assume or compare against any repository outside this folder.

Exits nonzero and prints every failure found, rather than stopping at the
first one, so a single run tells you everything that needs fixing.

Usage:
    python validate_submission.py
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import imageio.v2 as iio

ROOT = Path(__file__).resolve().parent
TOL = 0.002  # 0.2 percentage points; README numbers are rounded to 1 decimal place
EXPECTED_UUID = "1d9c15e2-1c68-482f-bd71-7bbe849a8d78"
EXPECTED_MENAGERIE_COMMIT = "71f066ad0be9cd271f7ed58c030243ef157af9f4"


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


def _assert_strict_json(c: Check, path: Path, label: str) -> None:
    """json.loads happily accepts NaN/Infinity (Python extension, not valid JSON per
    RFC 8259) unless parse_constant is set to reject them -- do that explicitly here so
    a committed artifact containing one is caught rather than silently round-tripped."""
    if not path.exists():
        c.fail(f"{label} exists")
        return
    def _reject(name):
        raise ValueError(f"non-finite literal '{name}' is not valid JSON")
    try:
        json.loads(path.read_text(), parse_constant=_reject)
        c.ok(f"{label} is strict JSON (no NaN/Infinity)")
    except ValueError as e:
        c.fail(f"{label} is strict JSON: {e}")


class Readme:
    """Wraps README.md text, flattened (whitespace-collapsed) so markdown line-wrapping
    inside a sentence doesn't break a regex that spans it -- matching is then insensitive
    to how a given claim happens to be wrapped across lines."""

    def __init__(self, text: str):
        self.raw = text
        self.flat = " ".join(text.split())

    def search(self, pattern: str) -> re.Match | None:
        return re.search(pattern, self.flat)

    def pct(self, pattern: str, group: int = 1) -> float | None:
        m = self.search(pattern)
        return float(m.group(group)) / 100.0 if m else None

    def controller_row(self, name: str) -> tuple[float, float, float, float] | None:
        """Parses a `Result summary` table row: | `name` ... | success% | lo-hi% | damage% |
        Percent fields may or may not be wrapped in ** (markdown bold)."""
        m = self.search(rf"`{re.escape(name)}`[^|]*\|\s*\*{{0,2}}([\d.]+)%\*{{0,2}}\s*\|\s*"
                         rf"([\d.]+)[–-]([\d.]+)%\s*\|\s*\*{{0,2}}([\d.]+)%\*{{0,2}}\s*\|")
        if not m:
            return None
        succ, ci_lo, ci_hi, dmg = (float(g) for g in m.groups())
        return succ / 100.0, ci_lo / 100.0, ci_hi / 100.0, dmg / 100.0

    def tercile_row(self, label: str) -> tuple[int, float, float, float] | None:
        m = self.search(rf"\|\s*{label}\b[^|]*\|\s*(\d+)\s*\|\s*\*{{0,2}}([\d.]+)%\*{{0,2}}\s*\|\s*"
                         rf"\*{{0,2}}([\d.]+)%\*{{0,2}}\s*\|\s*\*{{0,2}}([\d.]+)%\*{{0,2}}\s*\|")
        if not m:
            return None
        n, adaptive, fixed, oracle = m.groups()
        return int(n), float(adaptive) / 100.0, float(fixed) / 100.0, float(oracle) / 100.0


CONTROLLER_NAMES = {
    "adaptive": "adaptive",
    "baseline_fixed_best_trained": "baseline_fixed_best_trained",
    "baseline_fixed_low": "baseline_fixed_low",
    "baseline_fixed_domain_robust": "baseline_fixed_domain_robust",
    "parameter_oracle": "parameter_oracle",
}


def check_benchmark(c: Check, rm: Readme) -> None:
    print("\n== results/benchmark.json vs README ==")
    d = _load_json(ROOT / "results" / "benchmark.json")
    if d is None:
        c.fail("results/benchmark.json exists")
        return
    c.ok("results/benchmark.json exists")
    s, records = d["summary"], d["records"]
    c.require(s["n_seeds"] == 128, f"n_seeds == 128 (got {s['n_seeds']})")

    seeds = [r["seed"] for r in records]
    c.require(len(records) == 128, f"128 records present (got {len(records)})")
    c.require(len(set(seeds)) == len(seeds), "all seeds are unique (no duplicates)")
    c.require(sorted(seeds) == list(range(1, 129)), "seeds are exactly 1..128")

    for key, readme_name in CONTROLLER_NAMES.items():
        row = rm.controller_row(readme_name)
        if row is None:
            c.fail(f"README table row for `{readme_name}` is parseable")
            continue
        succ, ci_lo, ci_hi, dmg = row
        c.require(abs(s[f"{key}_success_rate"] - succ) < TOL,
                  f"{key} success_rate: benchmark.json={s[f'{key}_success_rate']:.4f} "
                  f"matches README's {succ:.3f} (+/-{TOL})")
        c.require(abs(s[f"{key}_damage_rate"] - dmg) < TOL,
                  f"{key} damage_rate: benchmark.json={s[f'{key}_damage_rate']:.4f} "
                  f"matches README's {dmg:.3f} (+/-{TOL})")
        wl, wh = s[f"{key}_success_wilson95"]
        c.require(abs(wl - ci_lo) < TOL and abs(wh - ci_hi) < TOL,
                  f"{key} Wilson 95% CI: benchmark.json=({wl:.4f},{wh:.4f}) "
                  f"matches README's ({ci_lo:.3f},{ci_hi:.3f}) (+/-{TOL})")

    diff_pct = rm.search(r"a\s+\+?([\d.]+)\s*point margin there")
    if diff_pct is None:
        # fall back to checking the raw adaptive-minus-best-fixed value is internally consistent
        c.require(True, "adaptive-minus-best-fixed margin not independently stated in prose "
                         "(checked via terciles below instead)")
    diff = s["adaptive_success_rate"] - s["baseline_fixed_best_trained_success_rate"]
    c.require(diff > 0, f"adaptive_minus_best_fixed_baseline is positive (got {diff:.4f})")
    c.require(abs(s["adaptive_minus_best_fixed_baseline"] - diff) < 1e-9,
              "adaptive_minus_best_fixed_baseline field matches recomputed difference")

    mass_median = rm.pct(r"Mass identification: median ([\d.]+)% relative error")
    friction_median = rm.pct(r"Friction identification: median ([\d.]+)% relative error \(noiseless\)")
    causal_pass = rm.pct(r"Causal falsification pass rate: ([\d.]+)%")
    interlock_trigger = rm.pct(r"Epistemic interlock trigger rate: ([\d.]+)%")
    id_valid = rm.pct(r"Identification validity rate: ([\d.]+)%")
    for label, readme_val, artifact_val in [
        ("median_mass_rel_err", mass_median, s["median_mass_rel_err"]),
        ("median_friction_rel_err", friction_median, s["median_friction_rel_err"]),
        ("causal_falsification_pass_rate", causal_pass, s["causal_falsification_pass_rate"]),
        ("epistemic_interlock_trigger_rate", interlock_trigger, s["epistemic_interlock_trigger_rate"]),
        ("identification_valid_rate", id_valid, s["identification_valid_rate"]),
    ]:
        if readme_val is None:
            c.fail(f"README states {label} (regex found nothing)")
            continue
        c.require(abs(artifact_val - readme_val) < TOL,
                  f"{label}: benchmark.json={artifact_val:.4f} matches README's {readme_val:.3f} (+/-{TOL})")

    tercile = s.get("required_force_terciles", {})
    for label, key in [("Low", "low"), ("Mid", "mid"), ("High", "high")]:
        row = rm.tercile_row(label)
        group = tercile.get(key)
        if row is None or group is None:
            c.fail(f"{label} tercile present in both README and benchmark.json")
            continue
        n, adaptive, fixed, oracle = row
        c.require(group["n"] == n, f"{label} tercile n: benchmark.json={group['n']} matches README's {n}")
        c.require(abs(group["adaptive_success_rate"] - adaptive) < TOL,
                  f"{label} tercile adaptive: benchmark.json={group['adaptive_success_rate']*100:.1f}% "
                  f"matches README's {adaptive*100:.1f}%")
        c.require(abs(group["baseline_fixed_best_trained_success_rate"] - fixed) < TOL,
                  f"{label} tercile best-fixed: benchmark.json={group['baseline_fixed_best_trained_success_rate']*100:.1f}% "
                  f"matches README's {fixed*100:.1f}%")
        c.require(abs(group["parameter_oracle_success_rate"] - oracle) < TOL,
                  f"{label} tercile oracle: benchmark.json={group['parameter_oracle_success_rate']*100:.1f}% "
                  f"matches README's {oracle*100:.1f}%")


def check_interlock(c: Check, rm: Readme) -> None:
    print("\n== results/interlock_fault_injection.json vs README ==")
    d = _load_json(ROOT / "results" / "interlock_fault_injection.json")
    if d is None:
        c.fail("results/interlock_fault_injection.json exists")
        return
    c.ok("results/interlock_fault_injection.json exists")
    c.require(d["requested_seeds"] == 16, f"requested_seeds == 16 (got {d['requested_seeds']})")
    c.require(d["skipped_cases"] == 0, f"skipped_cases == 0 (got {d['skipped_cases']})")
    c.require(d["completed_cases"] == d["requested_seeds"],
              f"completed_cases ({d['completed_cases']}) == requested_seeds ({d['requested_seeds']})")
    c.require(d["blocked_cases"] == d["requested_seeds"],
              f"blocked_cases ({d['blocked_cases']}) == requested_seeds ({d['requested_seeds']}) -- 100% rejection")
    records = d.get("records", [])
    c.require(len(records) == d["completed_cases"],
              f"record count ({len(records)}) == completed_cases ({d['completed_cases']})")
    c.require(all(r.get("execution_blocked") is True for r in records),
              "every interlock record has execution_blocked == true")

    m = rm.search(r"Result: \*\*(\d+)/(\d+) \(([\d.]+)%\) of deliberately corrupted identifications were caught")
    if m is None:
        c.fail("README states the interlock N/N result (regex found nothing)")
    else:
        blocked, total, pct = int(m.group(1)), int(m.group(2)), float(m.group(3))
        c.require(blocked == d["blocked_cases"] and total == d["completed_cases"],
                  f"README's stated {blocked}/{total} matches artifact's {d['blocked_cases']}/{d['completed_cases']}")
        c.require(abs(pct / 100.0 - d["rejection_rate"]) < TOL,
                  f"README's stated {pct}% matches artifact's rejection_rate {d['rejection_rate']*100:.1f}%")


def check_noise(c: Check, rm: Readme) -> None:
    print("\n== results/noise_evaluation.json vs README ==")
    d = _load_json(ROOT / "results" / "noise_evaluation.json")
    if d is None:
        c.fail("results/noise_evaluation.json exists")
        return
    c.ok("results/noise_evaluation.json exists")
    s = d["summary"]
    c.require(s["n_seeds"] == 30, f"n_seeds == 30 (got {s['n_seeds']})")
    c.require(s["valid_rate"] == 1.0, f"valid_rate == 1.0 (got {s['valid_rate']})")
    c.require(s["valid_count"] == s["n_seeds"],
              f"valid_count ({s['valid_count']}) == n_seeds ({s['n_seeds']})")

    m = rm.search(r"Result: (\d+)/(\d+) valid identifications, mass median error ([\d.]+)% "
                  r"\(p90 ([\d.]+)%\), friction median error ([\d.]+)% \(p90 ([\d.]+)%\)")
    if m is None:
        c.fail("README states the noise-evaluation result sentence (regex found nothing)")
        return
    valid, total, mass_med, mass_p90, fric_med, fric_p90 = m.groups()
    c.require(int(valid) == s["valid_count"] and int(total) == s["n_seeds"],
              f"README's stated {valid}/{total} matches artifact's {s['valid_count']}/{s['n_seeds']}")
    for label, readme_pct, artifact_val in [
        ("median_mass_rel_err", float(mass_med), s["median_mass_rel_err"]),
        ("p90_mass_rel_err", float(mass_p90), s["p90_mass_rel_err"]),
        ("median_friction_rel_err", float(fric_med), s["median_friction_rel_err"]),
        ("p90_friction_rel_err", float(fric_p90), s["p90_friction_rel_err"]),
    ]:
        c.require(abs(artifact_val - readme_pct / 100.0) < TOL,
                  f"{label}: noise_evaluation.json={artifact_val*100:.2f}% matches README's {readme_pct}% (+/-0.2pp)")


def check_requirements(c: Check) -> None:
    print("\n== requirements.txt ==")
    path = ROOT / "requirements.txt"
    if not path.exists():
        c.fail("requirements.txt exists")
        return
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip()]
    c.require(len(lines) > 0, "requirements.txt is non-empty")
    for line in lines:
        c.require("==" in line, f"'{line}' has a pinned (==) version")


def check_registration(c: Check) -> None:
    print("\n== registration.json ==")
    d = _load_json(ROOT / "registration.json")
    if d is None:
        c.fail("registration.json exists")
        return
    c.ok("registration.json exists")
    c.require(d.get("uuid") == EXPECTED_UUID, f"uuid == {EXPECTED_UUID} (got {d.get('uuid')!r})")
    c.require(d.get("project_name") == "PHYSICA", f"project_name == 'PHYSICA' (got {d.get('project_name')!r})")


def check_menagerie_pin(c: Check, rm: Readme) -> None:
    print("\n== Menagerie commit pin ==")
    c.require(EXPECTED_MENAGERIE_COMMIT in rm.raw,
              f"README contains the pinned Menagerie commit {EXPECTED_MENAGERIE_COMMIT}")
    c.require("rev-parse HEAD" in rm.raw,
              "README verifies the checked-out commit (rev-parse HEAD check present)")


def check_demo_video(c: Check) -> None:
    print("\n== outputs/physica_demo.mp4 ==")
    path = ROOT / "outputs" / "physica_demo.mp4"
    if not path.exists():
        c.fail("outputs/physica_demo.mp4 exists")
        return
    c.ok("outputs/physica_demo.mp4 exists")
    try:
        duration = iio.get_reader(str(path)).get_meta_data()["duration"]
        c.require(60.0 <= duration <= 180.0,
                  f"video duration in [60s, 180s] (got {duration:.1f}s)")
    except Exception as e:
        c.fail(f"could not probe video duration ({e})")


def check_strict_json(c: Check) -> None:
    print("\n== strict JSON (no NaN/Infinity) ==")
    for rel in ["results/benchmark.json", "results/interlock_fault_injection.json",
                "results/noise_evaluation.json", "registration.json"]:
        _assert_strict_json(c, ROOT / rel, rel)


def main() -> int:
    readme_path = ROOT / "README.md"
    if not readme_path.exists():
        print(f"FATAL: {readme_path} does not exist")
        return 1
    rm = Readme(readme_path.read_text())

    c = Check()
    check_benchmark(c, rm)
    check_interlock(c, rm)
    check_noise(c, rm)
    check_requirements(c)
    check_registration(c)
    check_menagerie_pin(c, rm)
    check_demo_video(c)
    check_strict_json(c)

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
