from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


STEPS = [
    ("verify project", ["verify_project.py"]),
    ("rescue physics smoke test", ["rescue_smoke.py"]),
    ("rescue mission benchmark", ["rescue_benchmark.py"]),
    ("record rescue mission", ["record_rescue_mission.py"]),
    ("smoke simulation", ["smoke_sim.py"]),
    ("disturbance benchmark", ["evaluate.py"]),
    ("random disturbance trials", ["random_trials.py"]),
    ("ablation study", ["ablation.py"]),
    ("record story artifacts", ["record_story.py"]),
    ("validate judging outputs", ["validate_outputs.py"]),
    ("validate complete submission", ["validate_submission.py"]),
]


def run_step(label: str, args: list[str]) -> None:
    print(f"\n=== {label} ===", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    for label, args in STEPS:
        run_step(label, args)

    print("\nAll judging artifacts are ready:", flush=True)
    print(f"- {ROOT / 'SUBMISSION.md'}")
    print(f"- {ROOT / 'SCORECARD.md'}")
    print(f"- {ROOT / 'PROJECT_REPORT.md'}")
    print(f"- {ROOT / 'APPLICATIONS.md'}")
    print(f"- {ROOT / 'JUDGE_BRIEF.md'}")
    print(f"- {ROOT / 'outputs' / 'cubli_rescue_mission.mp4'}")
    print(f"- {ROOT / 'outputs' / 'rescue_benchmark.json'}")
    print(f"- {ROOT / 'outputs' / 'cubli_story.mp4'}")
    print(f"- {ROOT / 'outputs' / 'cubli_no_slide_demo.mp4'}")
    print(f"- {ROOT / 'outputs' / 'cubli_thumbnail.png'}")
    print(f"- {ROOT / 'outputs' / 'cubli_story_plot.svg'}")
    print(f"- {ROOT / 'outputs' / 'cubli_story_log.csv'}")
    print(f"- {ROOT / 'outputs' / 'ablation.md'}")
    print(f"- {ROOT / 'outputs' / 'random_trials.md'}")
    print(f"- {ROOT / 'outputs' / 'random_trials_plot.svg'}")
    print(f"- {ROOT / 'outputs' / 'ablation_plot.svg'}")


if __name__ == "__main__":
    main()
