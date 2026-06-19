## Bricklaying Submission Review

### Evidence to Check

- [ ] `python -m compileall src` passes in `submissions/bricklaying`.
- [ ] Dry-run task split prints human and robot work.
- [ ] One-brick headless MuJoCo smoke test completes.
- [ ] Runtime log includes `perception brick_XX` localization output.
- [ ] Runtime log includes `grasp gate brick_XX` telemetry before carry.
- [ ] Reviewer confirms the remaining limitation is documented: deterministic carry after grasp-gate confirmation, not a full contact-rich masonry controller.

### Commands

```bash
cd submissions/bricklaying
python -m compileall src
python -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "build the wall course" --bricklaying --dry-run
MUJOCO_GL=egl python -m constructor_robot examples/tiny_house_plan.yaml --owner-goal "hold a brick" --bricklaying --bricks 1 --speed 12
```
