# Rubric Map — DexAid LEAP RescueHand v20

## Judgment Criteria Coverage

| Criterion | Implementation | Evidence |
|-----------|---------------|----------|
| Hand dexterity | LEAP Hand 16-DOF with full finger articulation | Visual finger curl/release |
| Object manipulation | Vial/cap/pill/syringe/lid — 15 distinct tasks | Task checklist in video |
| Trajectory quality | 5th-order minimum jerk | Smooth acceleration/deceleration |
| Control robustness | Cartesian impedance + tactile slip | Disturbance recovery segment |
| Sensor usage | Touch, jointpos, force sensors | HUD metrics overlay |
| Scene complexity | nq=55, nv=50, 20 actuators, 27 bodies, 87 geoms | `python verify_submission.py` |
| Reproducibility | One-command demo | metrics.json + seeded trials |
| Presentation | Split-screen + closeup HUD | Cinematic with scorecard |
