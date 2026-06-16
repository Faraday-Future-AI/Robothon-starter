from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


THRESHOLDS = {
    "max_platform_deg": 29.5,
    "final_error_deg": 2.0,
    "max_contact_drift_mm": 1.0,
    "random_success_rate": 0.9,
    "ablation_complete_success": True,
    "ablation_low_friction_success": False,
    "ablation_no_wheel_success": False,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def bool_value(text: str) -> bool:
    return text.strip().lower() == "true"


def main() -> None:
    story_rows = read_csv(OUT / "cubli_story_log.csv")
    ablation_rows = read_csv(OUT / "ablation.csv")
    random_rows = read_csv(OUT / "random_trials.csv")

    max_platform = max(float(row["platform_deg"]) for row in story_rows)
    final_error = float(story_rows[-1]["error_deg"])
    max_contact_drift = max(float(row["contact_drift_mm"]) for row in story_rows)
    videos_exist = [
        OUT / "cubli_story.mp4",
        OUT / "cubli_no_slide_demo.mp4",
        OUT / "cubli_story_plot.svg",
        OUT / "ablation.md",
        OUT / "random_trials.md",
        OUT / "random_trials_plot.svg",
        OUT / "ablation_plot.svg",
        ROOT / "PROJECT_REPORT.md",
    ]

    ablation = {row["case"]: row for row in ablation_rows}
    random_successes = sum(bool_value(row["success"]) for row in random_rows)
    random_success_rate = random_successes / len(random_rows)
    checks = [
        ("platform reaches 30 deg", max_platform >= THRESHOLDS["max_platform_deg"], f"{max_platform:.2f} deg"),
        ("final balance error below 2 deg", final_error <= THRESHOLDS["final_error_deg"], f"{final_error:.2f} deg"),
        (
            "support marker drift below 1 mm",
            max_contact_drift <= THRESHOLDS["max_contact_drift_mm"],
            f"{max_contact_drift:.6f} mm",
        ),
        (
            "no-wheel ablation fails",
            bool_value(ablation["A: no wheel control"]["success"]) is THRESHOLDS["ablation_no_wheel_success"],
            ablation["A: no wheel control"]["success"],
        ),
        (
            "low-friction ablation fails",
            bool_value(ablation["B: wheels but low friction"]["success"]) is THRESHOLDS["ablation_low_friction_success"],
            ablation["B: wheels but low friction"]["success"],
        ),
        (
            "complete model succeeds",
            bool_value(ablation["C: wheels + no-slip contact"]["success"]) is THRESHOLDS["ablation_complete_success"],
            ablation["C: wheels + no-slip contact"]["success"],
        ),
        (
            "random disturbance success rate >= 90%",
            random_success_rate >= THRESHOLDS["random_success_rate"],
            f"{random_successes}/{len(random_rows)} ({random_success_rate:.1%})",
        ),
    ]
    checks.extend((f"artifact exists: {path.name}", path.exists(), str(path)) for path in videos_exist)

    failed = [name for name, ok, _ in checks if not ok]
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"{status}: {name} ({detail})")

    if failed:
        raise SystemExit("Validation failed:\n" + "\n".join(f"- {name}" for name in failed))


if __name__ == "__main__":
    main()
