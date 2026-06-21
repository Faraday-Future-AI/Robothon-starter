from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
EXPECTED_UUID = "b68f3ff1-9ac6-4bfa-b701-79b728f49775"


def main() -> None:
    registration = json.loads((ROOT / "registration.json").read_text(encoding="utf-8"))
    benchmark = json.loads((OUT / "rescue_benchmark.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "submission_manifest.json").read_text(encoding="utf-8"))
    with (OUT / "cubli_rescue_mission.csv").open(newline="", encoding="utf-8") as file:
        mission = list(csv.DictReader(file))

    active = benchmark["summary"]["closed_loop"]
    passive = benchmark["summary"]["passive"]
    final_error = float(mission[-1]["pointing_error_deg"])
    max_error = max(float(row["pointing_error_deg"]) for row in mission)
    max_dock = max(float(row["dock_error_mm"]) for row in mission)
    link_uptime = sum(float(row["pointing_error_deg"]) < 5.0 for row in mission) / len(mission)

    required = [ROOT / path for path in manifest["primary_artifacts"]]
    checks = [
        ("registration UUID", registration["uuid"] == EXPECTED_UUID, registration["uuid"]),
        ("manifest UUID", manifest["registration_uuid"] == EXPECTED_UUID, manifest["registration_uuid"]),
        ("closed-loop benchmark", active["success_rate"] == 1.0, f"{active['successes']}/{active['trials']}"),
        ("passive baseline fails", passive["success_rate"] == 0.0, f"{passive['successes']}/{passive['trials']}"),
        ("benchmark final error", active["worst_final_error_deg"] < 3.0, f"{active['worst_final_error_deg']:.2f} deg"),
        ("video final error", final_error < 3.0, f"{final_error:.2f} deg"),
        ("video peak error", max_error < 5.0, f"{max_error:.2f} deg"),
        ("video dock error", max_dock < 6.0, f"{max_dock:.2f} mm"),
        ("video link uptime", link_uptime >= 0.99, f"{link_uptime:.1%}"),
    ]
    checks.extend((f"artifact {path.name}", path.exists() and path.stat().st_size > 0, str(path)) for path in required)

    failed = []
    for name, passed, detail in checks:
        print(f"{'PASS' if passed else 'FAIL'}: {name} ({detail})")
        if not passed:
            failed.append(name)
    if failed:
        raise SystemExit("Submission validation failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
