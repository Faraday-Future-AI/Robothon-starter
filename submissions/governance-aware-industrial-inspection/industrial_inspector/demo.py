"""Generate a reproducible 1–3 minute overlaid demonstration video."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mission import Mission
from .rendering import VideoRecorder
from .simulation import PROJECT_ROOT


WIDTH, HEIGHT, FPS = 640, 368, 10


def card(writer, title: str, lines: list[str], seconds: int = 3) -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), (8, 18, 26))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    draw.rectangle((25, 28, WIDTH - 25, HEIGHT - 28), outline=(40, 190, 230), width=3)
    draw.text((48, 55), title, fill=(100, 235, 255), font=font)
    for index, line in enumerate(lines):
        draw.text((48, 95 + index * 24), line, fill=(235, 240, 245), font=font)
    frame = np.asarray(image)
    for _ in range(seconds * FPS):
        writer.append_data(frame)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a reproducible 1–3 minute MP4 showing governance denial, "
            "safe replanning, inspection evidence, and critical escalation."
        )
    )
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "demo.mp4")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    writer = iio.get_writer(args.output, fps=FPS, codec="libx264", quality=8)
    reports = []
    try:
        card(
            writer,
            "Governance-Aware Autonomous Industrial Inspection Robot",
            [
                "MuJoCo actuator-driven rover | OpenAI Codex",
                "Demo 1: restricted route denial and safe replan",
                "Demo 2: critical process anomaly and human escalation",
            ],
            4,
        )
        for scenario in ("governance_breach", "critical_hazard"):
            card(
                writer,
                scenario.replace("_", " ").upper(),
                [
                    "Blue lines: navigation lanes",
                    "Red area: restricted high-voltage zone",
                    "Overlay: mission state, governance decision, and findings",
                ],
                3,
            )
            mission = Mission(scenario, seed=args.seed)
            recorder = VideoRecorder(
                mission.sim,
                args.output,
                fps=FPS,
                # Preserve every mission phase while fitting both complete
                # simulations plus title/score cards inside three minutes.
                simulation_fps=8,
                writer=writer,
            )
            mission.frame_callback = recorder
            try:
                report = mission.run()
            finally:
                recorder.close()
            reports.append(report)
            metrics = report["metrics"]
            findings = ", ".join(
                f"{item['asset']}={item['classification']}" for item in report["inspections"]
            )
            card(
                writer,
                f"{scenario.replace('_', ' ').upper()} SCORECARD",
                [
                    f"Status: {metrics['final_mission_status']}",
                    f"Findings: {findings}",
                    (
                        f"Prevented: {metrics['policy_violations_prevented']}  "
                        f"Replans: {metrics['replans']}  Collisions: {metrics['collisions']}"
                    ),
                    (
                        f"Audit: {'VALID' if metrics['audit_log_integrity'] else 'INVALID'}  "
                        f"Records: {metrics['audit_log_record_count']}"
                    ),
                ],
                5,
            )
    finally:
        writer.close()

    expected = ["MISSION_COMPLETE", "STOP_AND_ESCALATE"]
    actual = [report["metrics"]["final_mission_status"] for report in reports]
    print(f"Demo video: {args.output}")
    print(f"Scenario statuses: {actual}")
    return 0 if actual == expected else 2


if __name__ == "__main__":
    raise SystemExit(main())
