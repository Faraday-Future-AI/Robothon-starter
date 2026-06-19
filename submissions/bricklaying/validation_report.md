# Validation Report

This file records the reviewer-visible checks added after feedback about missing PR checks and unclear manipulation evidence.

## Runtime Evidence

The bricklaying run now prints three audit signals before and during each pickup:

- `planner`: number of observed bricks and the greedy assignment cost for the observed-brick-to-wall-slot plan.
- `perception brick_XX`: rendered MuJoCo camera-segmentation source, visible brick pixels, localized target position, and localization error.
- `grasp gate brick_XX`: direct contact/probe geoms, sustained contact frames, measured contact force, and lift-gain audit.

The carry path remains deterministic after the contact audit so the automated smoke test is stable. This is a hybrid simulation with real camera-segmentation observation and contact-force grasp evidence, not a trained end-to-end manipulation policy and not a fully contact-stable transport controller.

## CI Evidence

Repository workflow: `.github/workflows/bricklaying-ci.yml`

Checks run on pull requests and relevant pushes:

- Editable install with simulation extras.
- Python source compilation.
- CLI dry-run task split.
- Headless one-brick MuJoCo smoke test with `MUJOCO_GL=egl`.

Pull request review template: `.github/pull_request_template.md`

The template asks reviewers to confirm the compile check, dry-run check, one-brick smoke test, planner log, perception log, grasp-gate log, and documented assisted-carry limitation.

## Local Commands

```bash
cd submissions/bricklaying
python -m compileall src
python -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "build the wall course" --bricklaying --dry-run
MUJOCO_GL=egl python -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "hold a brick" --bricklaying --bricks 1 --speed 12
```
