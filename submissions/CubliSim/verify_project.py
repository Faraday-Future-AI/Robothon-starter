from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parent
REQUIRED_FILES = [
    ROOT / "README.md",
    ROOT / "APPLICATIONS.md",
    ROOT / "requirements.txt",
    ROOT / "run_demo.py",
    ROOT / "run_rescue_demo.py",
    ROOT / "rescue_smoke.py",
    ROOT / "rescue_benchmark.py",
    ROOT / "record_rescue_mission.py",
    ROOT / "validate_submission.py",
    ROOT / "JUDGE_BRIEF.md",
    ROOT / "rubric_scorecard.json",
    ROOT / "submission_manifest.json",
    ROOT / "evaluate.py",
    ROOT / "ablation.py",
    ROOT / "record_story.py",
    ROOT / "random_trials.py",
    ROOT / "generate_submission.py",
    ROOT / "generate_scorecard.py",
    ROOT / "generate_report.py",
    ROOT / "run_all.py",
    ROOT / "validate_outputs.py",
    ROOT / "smoke_sim.py",
    ROOT / "assets" / "cubli.xml",
    ROOT / "cubli_balancer" / "controller.py",
    ROOT / "cubli_balancer" / "sim.py",
    ROOT / "cubli_balancer" / "rescue.py",
]


def main() -> None:
    missing = [path for path in REQUIRED_FILES if not path.exists()]
    if missing:
        raise SystemExit("Missing files:\n" + "\n".join(str(path) for path in missing))

    xml_path = ROOT / "assets" / "cubli.xml"
    ET.parse(xml_path)
    print("Project structure OK")
    print(f"MuJoCo XML parses: {xml_path}")


if __name__ == "__main__":
    main()
