# JUDGE_BRIEF.md — Rubric → Code Map

> Maps each of the 8 official scoring criteria to specific files and line
> numbers in this submission. The intent is to save the judges time and
> to prove that each criterion is addressed somewhere in the code, not
> just in the README.

| # | Criterion | What the judges look for | Where to find it |
|---|---|---|---|
| 1 | **Reproducibility** | Code runs from `pip install -r requirements.txt` and documented commands | `README.md` § How to Run, `requirements.txt` (4 deps), `src/run.py:25-50`, `tests/` |
| 2 | **MuJoCo depth** | Use of MJCF, sensors, joints, actuators, contacts, advanced APIs | `src/scene.py:30-60` (programmatic MJCF with freejoint), `src/sensors.py:25-55` (body ID, xpos, quaternion-to-yaw), `src/controller.py:50-80` (kinematic control with qpos writes) |
| 3 | **Task design** | Clear, challenging, real-world relevant | `src/fsm.py:60-110` (4-state transitions, all sensor-gated), `src/sensors.py:60-70` (body-frame bearing with `atan2`), `README.md` § Task Goal |
| 4 | **Control** | Teleop / autonomy / policy / data collection | `src/fsm.py:80-110` (autonomous FSM), `src/controller.py:90-130` (`decide_command` mapping), `src/run.py:30-50` (closed loop) |
| 5 | **Dexterity** | Multi-finger coordination, fine manipulation | Limited in v1 (Aegis is a quadruped, no fingers). The stand-pose stabilization in `src/controller.py:18-30` is the closest equivalent. v2 adds a 3-finger gripper. |
| 6 | **Engineering quality** | Code structure, docs, configuration, asset management | `src/` (modular, every file < 200 lines), `tests/` (10 unit tests), `audit.py` (anti-cheat gate), `requirements.txt` (pinned majors), `README.md` (full sections) |
| 7 | **Presentation** | Demo video clarity, HUD, persuasiveness | `src/hud.py` (Pillow overlay, color-coded per state), `src/demo.py:30-80` (30 s, 30 fps, 960×540, libx264 mp4 with GIF fallback), `results/demo.mp4` |
| 8 | **Innovation** | Novelty in scene, robot, task, or application | "Aegis + red-ball hazard + 4-state sensor-gated FSM" is a standard first-task pattern. The novelty in v1 is **process**: complete AI-collaboration documentation (`PROMPTS.md`, `HUMAN_AI_PROCESS.md`), `audit.py` as a CI gate, and unit-tested FSM. v2 will add the "color-changing laser" novelty. |

## Anti-cheat evidence (additional)

| Concern | Evidence |
|---|---|
| "Is this scripted?" | `audit.py` exits non-zero on any `time.sleep` / `time.time` / `datetime.now` in `src/` |
| "Is this reproducible?" | `np.random.seed(42)` set in `src/run.py:30` |
| "Are transitions really sensor-gated?" | `src/fsm.py:80-110` — every branch is a sensor threshold comparison, no time comparison |
| "Can I verify the audit?" | `tests/test_audit.py` runs audit.py against synthetic clean and dirty src/ trees |

## What v1 deliberately does NOT do

- ❌ Does not include deep MuJoCo APIs (`mjd_transitionFD`, `mj_contactForce`,
     `mj_jacBody`, etc.) — those are v2
- ❌ Does not include domain randomization (single seed) — v2
- ❌ Does not include color-changing laser — v2
- ❌ Does not include audio output — v2
- ❌ Does not include an ablation study — v2
- ❌ Does not include multiple hazard types — v2

The goal of v1 is **complete and reproducible**, not maximalist.
