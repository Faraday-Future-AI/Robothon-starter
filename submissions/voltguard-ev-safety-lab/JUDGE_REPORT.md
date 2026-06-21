# Judge Report - VoltGuard EV Safety Lab

## Summary

VoltGuard is a fully new MuJoCo project for Robothon: an autonomous EV battery safety robot performs a nine-phase emergency workflow in a simulated high-voltage battery lab. It is designed to score strongly on real-world task design, MuJoCo scene depth, reproducibility, data collection, and presentation.

Verified model dimensions from `outputs/mujoco_check.json`: nq=22, nv=20, nu=8, nsensor=12, nbody=20, ngeom=48.

## Required Evidence

| Evidence | File |
|---|---|
| Runnable demo | `demo.py` |
| MuJoCo scene | `scene.xml` |
| Verification script | `verify_submission.py` |
| Deterministic data generator | `data_collection.py` |
| Generated video | `outputs/demo.mp4` |
| Generated metrics | `outputs/metrics.json` |
| Generated dataset | `outputs/dataset.json` |
| Generated model check | `outputs/mujoco_check.json` |

## Mission Checklist

| # | Task | Judge-visible evidence |
|---|---|---|
| 1 | Boot and map lab | Wide camera with safety lane and battery workbench |
| 2 | Thermal scan flags hot cell | Overhead camera and red hot-cell target |
| 3 | Approach E-stop | Rover base and arm move with minimum-jerk trajectory |
| 4 | Press E-stop | E-stop travel shown in HUD |
| 5 | Navigate to service disconnect | Base moves to pack-side disconnect |
| 6 | Pull disconnect | Yellow disconnect handle moves away from battery pack |
| 7 | Acquire blanket | Robot moves to blanket roll |
| 8 | Deploy blanket | Blanket moves over hot cell |
| 9 | Safe standoff | Robot retreats and audit panel remains visible |

## Scoring Notes

- The project is not a modified copy of the previous LEAP hand submission.
- The topic is aligned with EV safety, robotics inspection, and emergency response.
- It includes a deterministic data-collection system, not only a video.
- The verifier writes exact model dimensions so judges can check the scene quickly.
