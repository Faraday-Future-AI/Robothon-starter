# Unitree G1 Bricklaying MuJoCo Demo

A small MuJoCo robotics project focused on a scripted bricklaying task. The main demo uses the Unitree G1 model from MuJoCo Menagerie to:

1. Load a generated construction scene around the Menagerie G1 robot.
2. Crouch the robot near a staged brick.
3. Reach down, grip the brick, and lift it.
4. Dip both sides of the brick into a mortar tray.
5. Carry the cemented brick to a wall guide and place it into the course.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[sim]"
```

To run the bricklaying demo with the MuJoCo viewer:

```bash
python3 -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "touch a brick" --bricklaying --render
```

To save the bricklaying demo as an MP4:

```bash
.venv/bin/python -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "hold a brick" --bricklaying --video bricklaying.mp4
```

On a headless Linux machine, MuJoCo may need an offscreen OpenGL backend:

```bash
MUJOCO_GL=egl .venv/bin/python -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "hold a brick" --bricklaying --video bricklaying.mp4
```

The demo is intentionally minimal and kinematic: G1 lowers into a crouched/sitting pose based on a visibly thick brick, reaches forward toward one nearby staged brick, grips it, dips one side into a mortar tray until cement is pasted on, flips the brick, dips the other side, carries the cemented brick to the wall guide, places it into the wall course, and keeps the viewer open until you close it.

The command currently still accepts a YAML plan because the CLI was originally shared with a broader construction-planning demo. The bricklaying animation itself is driven by `src/constructor_robot/bricklaying.py`.

## Bricklaying Behavior

The bricklaying scene is not a fixed image. It contains:

- The Unitree G1 humanoid loaded from MuJoCo Menagerie.
- Five-finger rubber hand mesh assets from the vendored `unitree_g1` model.
- A staged brick, pallet, mortar tray, mortar patches, wall guide, and overview camera.
- Scripted pose transitions for crouching, reaching, gripping, dipping mortar, carrying, and placing the brick.
- Optional MP4 export through the shared video recorder.

The bricklaying demo vendors the official Google DeepMind MuJoCo Menagerie `unitree_g1` folder under `vendor/mujoco_menagerie/unitree_g1`. That folder includes `g1.xml` and its mesh assets, which are loaded into a generated construction scene at runtime.

## File Relevance

Keep these files for the bricklaying task:

- `src/constructor_robot/bricklaying.py` - main Unitree G1 bricklaying scene and animation.
- `src/constructor_robot/video.py` - MP4 recording helper used by `--video`.
- `src/constructor_robot/__main__.py` - command-line entry point.
- `examples/tiny_house_plan.yaml` - still required by the current CLI.
- `vendor/mujoco_menagerie/unitree_g1/g1.xml` - Menagerie G1 model loaded by the demo.
- `vendor/mujoco_menagerie/unitree_g1/assets/*.STL` - robot mesh assets required by `g1.xml`.
- `pyproject.toml` - package metadata, dependencies, and console script.

These files are not the core bricklaying demo, but are still imported by the current CLI and should only be removed after simplifying `src/constructor_robot/__main__.py`:

- `src/constructor_robot/plan.py` - parses the YAML plan.
- `src/constructor_robot/assignment.py` - prints the human/robot work split before the bricklaying demo starts.
- `src/constructor_robot/sim.py` - runs the older generic construction-site robot simulation.
- `src/constructor_robot/assets/construction_site.xml` - MuJoCo model for the older generic simulation.

These files and directories are generated or local-only clutter and are safe to delete when cleaning the working directory:

- `.venv/`
- `.pytest_cache/`
- `src/**/__pycache__/`
- `src/**/*.pyc`
- `src/constructor_robot.egg-info/`
- `MUJOCO_LOG.TXT`
- `bricklaying.mp4` if you do not need the rendered output
- `vendor/mujoco_menagerie/unitree_g1/constructor_bricklaying_*.xml`

The `constructor_bricklaying_*.xml` files are temporary scene files created by `bricklaying.py`. If they remain in the vendor folder, a previous run likely exited before cleanup finished.

## Legacy Planner

```bash
pip install -e .
python -m constructor_robot examples/tiny_house_plan.yaml --dry-run
```

This planner path exists from the original construction co-working prototype. It is useful only if you still want the YAML work-splitting behavior.

## Plan Format

```yaml
project:
  name: Tiny House Foundation
  owner: Amina
workers:
  - name: Mason crew
    skills: [masonry, inspection]
robot:
  name: RBT-01
  capabilities: [carry_materials, deliver_tools, site_scan]
tasks:
  - id: deliver_blocks
    title: Deliver concrete blocks
    zone: foundation
    required_skill: carry_materials
    effort: 3
    risk: medium
    dependencies: []
```

Tasks with high risk, inspection, or human-only skills are assigned to humans. Heavy, repetitive, or delivery tasks are good robot candidates when the robot has the capability.

## Safety Note

This is a simulation and planning prototype, not a real construction-site safety controller. A production robot would need certified perception, geofencing, emergency stops, task supervision, and compliance with local safety rules.
