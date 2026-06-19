# Validation Report

This file records the reviewer-visible checks added after feedback about missing PR checks and unclear manipulation evidence.

## Runtime Evidence

The bricklaying run now prints two audit lines for every brick before carry:

- `perception brick_XX`: quantized MuJoCo scene localization for the target brick and the position error used by the grasp planner.
- `grasp gate brick_XX`: direct contact geoms when available, or near-field hand/brick telemetry when the solver does not expose a contact pair.

The carry path remains deterministic after grasp-gate confirmation so the automated smoke test is stable. This is a hybrid simulation, not a full contact-rich masonry controller.

## CI Evidence

Repository workflow: `.github/workflows/bricklaying-ci.yml`

Checks run on pull requests and relevant pushes:

- Editable install with simulation extras.
- Python source compilation.
- CLI dry-run task split.
- Headless one-brick MuJoCo smoke test with `MUJOCO_GL=egl`.

Pull request review template: `.github/pull_request_template.md`

The template asks reviewers to confirm the compile check, dry-run check, one-brick smoke test, perception log, grasp-gate log, and documented deterministic-carry limitation.

## Local Commands

```bash
cd submissions/bricklaying
python -m compileall src
python -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "build the wall course" --bricklaying --dry-run
MUJOCO_GL=egl python -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "hold a brick" --bricklaying --bricks 1 --speed 12
```
