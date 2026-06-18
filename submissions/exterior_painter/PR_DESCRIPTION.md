# Robothon Submission: Tower Painting Descent Vehicle

## Summary

- **Project name · 项目名称**: Construction Co-working - Tower painting descent task
- **Task goal · 任务目标**: Simulate a Unitree G1 robot standing in a moving vehicle that descends a tower while a roller touches and paints the building wall.
- **Technical approach · 技术方案**: MuJoCo MJCF scene generation, Menagerie `g1_with_hands.xml` include, scripted vehicle descent, standing robot pose, tower/landing/rail geometry, hand-held roller, paint bucket, articulated finger closure, progressive paint swaths, and optional video export.
- **Core features · 核心功能**: Top-to-bottom vehicle travel, standing robot worker, articulated right-hand grasp on the wall-contact roller, visible paint coverage, viewer mode, headless MP4 export, configurable trip count, and simple deterministic motion.
- **Highlights · 亮点**: Very legible task, visible painting action, stable automated evaluation, plain G1 model, and an obvious start/end state.

## Commands

```bash
cd submissions/exterior_painter
pip install -e '.[sim]'
python -m exterior_painter_robot examples/tiny_house_plan.yaml --owner-goal "paint the tower while riding down" --descent --render
python -m exterior_painter_robot examples/tiny_house_plan.yaml --owner-goal "paint the tower while riding down" --descent --speed 8
MUJOCO_GL=egl python -m exterior_painter_robot examples/tiny_house_plan.yaml --owner-goal "paint the tower while riding down" --descent --speed 8 --video tower_painting_descent.mp4
```
