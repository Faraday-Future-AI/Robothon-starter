# Runbook — EV-Battery Guardian

All commands run from the `submissions/ev_battery_guardian/` directory.

## 1. Install

```bash
cd submissions/ev_battery_guardian
python -m pip install -r requirements.txt
```

Dependencies (see `requirements.txt`): `mujoco`, `numpy`, `imageio[ffmpeg]`, `pillow`.
Verified with Python 3.13, MuJoCo 3.9, NumPy 2.x, imageio 2.37, Pillow 12.

## 2. Validate the submission (structure + contract)

```bash
python src/validate_submission.py
```
Checks required files, the registration UUID, primitive-geom-only MJCF, the MuJoCo
name contract, and the home kinematics (`grip_z ≈ 0.22 m`). Add `--smoke` for a 200-step
physics stability check, or `--artifacts` to strictly require successful generated
outputs.

## 3. Record the demo (deterministic, seed 42)

```bash
python src/run_demo.py --record --seed 42
```
Produces `media/demo.mp4` (1280×720, ≈50 s), `evaluation_report.json`,
`logs/trajectory.csv`, `logs/sensor_log.csv`, and a one-rollout `logs/rollout_summary.json`.
Expected: `SUCCESS | gates=8/8 | max_force≈3.1 N`.

## 4. Stress test (deterministic seeded rollouts)

```bash
python src/run_demo.py --stress --num-rollouts 10
```
Runs seeds 42–51 with randomized hot-cell index, per-cell temperatures, and
cell/connector pose jitter. Writes per-rollout logs under `logs/rollout_<i>/` and the
aggregate `logs/rollout_summary.json`. Expected: `10/10 successful`.

## 5. Tests (optional)

```bash
python -m pytest tests/
```

## Outputs produced

```
media/demo.mp4
evaluation_report.json
logs/trajectory.csv
logs/sensor_log.csv
logs/rollout_summary.json
logs/rollout_<i>/{trajectory.csv,sensor_log.csv,evaluation_report.json}   # stress
```

## Notes

- **Headless / CI rendering:** if `mujoco.Renderer` cannot create a GL context, set the
  backend explicitly, e.g. `MUJOCO_GL=egl` (Linux servers) or `MUJOCO_GL=osmesa`.
- **Exit codes:** `run_demo.py` returns 0 when every rollout reaches 8/8 and a non-zero
  code otherwise, so the commands can gate CI.
- **Determinism:** no wall-clock is used anywhere in the simulation, control, or
  frame-emission paths; a given seed reproduces identical results and video length.
