# Demo video

The demo video is produced by the submitted code - nothing is hand-edited:

```bash
cd submissions/long-horizon-warehouse-tidy
python -m pip install -r requirements.txt
python src/run_demo.py --video media/demo.mp4 --camera overview --fps 25
```

* On a headless machine select an offscreen GL backend first:
  `export MUJOCO_GL=egl` (NVIDIA) or `export MUJOCO_GL=osmesa` (CPU).
* `--camera front` gives a side view of the bench, `--camera wrist_cam` records the
  gripper point of view - useful to show the grasp in close-up.
* Add `--randomize --seed 7` to record a randomised layout instead of the MJCF default.

## What the recording shows

1. Simulation start-up and the home pose of the arm.
2. The cell: workbench with three parcels, three colour-coded bins, the 6-DoF arm.
3. Three full pick-carry-drop cycles, with the phase names streaming in the terminal
   (`approach`, `descend`, `grasp`, `lift`, `transfer`, `release`, `retreat`).
4. The autonomous success check and the final state with every parcel in its bin.

A default run is roughly 90 seconds of simulated time, which matches the 1-3 minute
video requirement at 1x speed.

## Status

`demo.mp4` is not committed to this branch: the repository stays free of large binaries and
the clip is regenerated from the code with the command above. The run is deterministic for a
given `--seed`, so the recording can be reproduced frame for frame.
