#!/usr/bin/env python3
"""Validate required metadata, documentation, MJCF, and a short simulation."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EXPECTED_PROJECT = "Governance-Aware Autonomous Industrial Inspection Robot"
REQUIRED = [
    "registration.json",
    "README.md",
    "requirements.txt",
    "models/scene.xml",
    "models/robot.xml",
    "models/plant.xml",
    "config/policies.json",
    "industrial_inspector/__main__.py",
]
REQUIRED_DIRECTORIES = [
    "industrial_inspector",
    "models",
    "config",
    "scripts",
    "tests",
    "outputs",
]
UUID_PATTERN = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$")


def validate() -> int:
    failures: list[str] = []
    for relative in REQUIRED_DIRECTORIES:
        if not (ROOT / relative).is_dir():
            failures.append(f"missing required directory: {relative}")
    for relative in REQUIRED:
        if not (ROOT / relative).is_file():
            failures.append(f"missing required file: {relative}")

    registration = json.loads((ROOT / "registration.json").read_text(encoding="utf-8"))
    if set(registration) != {"uuid", "participant_name", "project_name"}:
        failures.append("registration.json must contain exactly uuid, participant_name, project_name")
    if registration.get("project_name") != EXPECTED_PROJECT:
        failures.append("registration project_name is inconsistent")
    uuid = registration.get("uuid", "")
    if uuid != "PASTE-YOUR-UUID-HERE" and not UUID_PATTERN.fullmatch(uuid):
        failures.append("populated UUID is not RFC 4122 format")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for command in (
        "python -m industrial_inspector --scenario standard --render",
        "python -m industrial_inspector --scenario standard --headless",
    ):
        if command not in readme:
            failures.append(f"README missing run command: {command}")

    for config_name in ("policies.json", "missions.json", "scenarios.json"):
        try:
            json.loads((ROOT / "config" / config_name).read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"configuration does not parse: {config_name}: {exc}")

    try:
        scenarios = json.loads(
            (ROOT / "config" / "scenarios.json").read_text(encoding="utf-8")
        )
        expected_scenarios = {"standard", "governance_breach", "critical_hazard"}
        if set(scenarios) != expected_scenarios:
            failures.append("all three required scenarios must be discoverable")
    except Exception:
        pass

    try:
        sys.path.insert(0, str(ROOT))
        from industrial_inspector.simulation import Simulation
        from industrial_inspector.audit import AuditLog
        from industrial_inspector.governance import GovernanceEngine

        simulation = Simulation()
        start = simulation.state().position.copy()
        simulation.set_drive_velocity(0.35, 0.2)
        simulation.set_mast(0.2, -0.1)
        simulation.step(150)
        if simulation.data.time < 1.49:
            failures.append("short simulation did not advance")
        if not __import__("numpy").isfinite(simulation.data.qpos).all():
            failures.append("short simulation produced non-finite state")
        if float(__import__("numpy").linalg.norm(simulation.state().position - start)) < 0.02:
            failures.append("actuator-driven rover did not move")
        audit = AuditLog()
        engine = GovernanceEngine(audit)
        engine.evaluate(
            0.0,
            {"worker_clearance": 2.0, "emergency_stop": False},
            {"type": "DRIVE", "speed": 0.1},
        )
        if not audit.verify():
            failures.append("audit-chain validator rejected a valid chain")
    except Exception as exc:
        failures.append(f"model/smoke simulation failed: {exc}")

    try:
        output_dir = ROOT / "outputs"
        with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".write-test-", delete=True):
            pass
    except Exception as exc:
        failures.append(f"output directory is not writable: {exc}")

    if failures:
        print("VALIDATION FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("VALIDATION PASSED")
    print(f"  project: {EXPECTED_PROJECT}")
    print(f"  registration UUID: {'placeholder preserved' if uuid == 'PASTE-YOUR-UUID-HERE' else 'valid'}")
    print("  MJCF load and actuator-driven smoke simulation: passed")
    print("  configuration/scenario discovery: passed")
    print("  audit-chain validator: passed")
    print("  output directory writable: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(validate())
