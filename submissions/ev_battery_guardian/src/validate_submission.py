import os
import json
import subprocess

def check_files():
    required = [
        "README.md", "JUDGE_BRIEF.md", "RUNBOOK.md", "registration.json",
        "requirements.txt", "rubric_scorecard.json", "models/scene.xml",
        "src/run_demo.py", "src/controller.py", "src/state_machine.py",
        "src/metrics.py", "src/sensors.py", "src/randomize.py",
        "src/render_video.py", "configs/task_config.json",
        "configs/controller_config.json", "configs/stress_tests.json"
    ]
    missing = []
    for req in required:
        if not os.path.exists(req):
            missing.append(req)
    assert not missing, f"Missing files: {missing}"

def validate():
    check_files()
    print("Files checked.")
    
    with open("registration.json") as f:
        reg = json.load(f)
    assert reg.get("uuid") == "6ac73abc-62a5-40fc-8033-01fb9ee6b4a1", "UUID mismatch"
    print("UUID checked.")
    
    import mujoco
    try:
        mujoco.MjModel.from_xml_path("models/scene.xml")
        print("Scene loaded.")
    except Exception as e:
        assert False, f"Failed to load scene.xml: {e}"

    print("Validation passed!")

if __name__ == "__main__":
    validate()
