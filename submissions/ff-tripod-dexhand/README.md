# FF Tripod Dexterous Hand — Grasp & In-Hand Reorientation

A self-contained MuJoCo dexterous-manipulation project: a three-fingered hand
(thumb opposing two fingers) **grasps a cube using fingertip touch feedback,
lifts it off the table, reorients it ~150° in hand by rolling the wrist while
maintaining force closure, then places it back down** — all driven by a
closed-loop finite-state controller.

The whole hand is authored from MJCF **primitives only** (capsules, boxes,
spheres). There are **no external mesh files**, so the project runs anywhere with
just `pip install mujoco` — no GPU, no asset downloads.

| | |
|---|---|
| **Robot platform** | Custom 8-DOF tripod dexterous hand (2 wrist DOF + 3 fingers × 2 joints) |
| **Task** | Pick a cube off a table, lift it, reorient it in hand, place it back |
| **Control** | Finite-state controller, closed-loop on fingertip touch sensors + object pose |
| **Physics** | MuJoCo 3.1, elliptic friction cone, `condim=6` grippy fingertip pads |
| **Demo video** | [`demo.mp4`](demo.mp4) — produced by running `render_demo.py` |

---

## Quick start

```bash
python3 -m pip install -r requirements.txt

# Run the task headless and print metrics (writes telemetry.json):
python run.py

# Probe grasp robustness on a randomized cube start pose:
python run.py --seed 3

# Sweep many randomized starts and report the success rate:
python run.py --sweep 12

# Render the demo video (nominal run + 4 randomized takes, ~58 s, 1280×720):
python render_demo.py
```

There are no manual controls — the controller runs the full manipulation cycle
autonomously. `run.py` exits `0` on success, non-zero otherwise.

---

## What the hand looks like

```
            wrist_z  (slide, descend / lift)
            wrist_roll (hinge about palm normal — the reorientation axis)
                 │
              ┌──┴──┐  palm
        thumb │     │ finger1, finger2     ← tripod: 1 vs 2 opposing
         (+x) │     │ (−x, ±y)
          ●   │     │   ● ●                 ← orange fingertip pads w/ touch sensors
```

- **8 actuated DOF:** `wrist_z` (slide), `wrist_roll` (hinge), and 2 flexion
  joints on each of the 3 fingers — all driven by MuJoCo `position` actuators.
- **3 fingertip touch sensors** provide the force-closure signal that gates the
  grasp; **`framepos` / `framequat`** sensors stream the object pose for telemetry.
- Fingertip pads use `condim=6` with torsional friction so the object tracks the
  wrist during the in-hand roll instead of spinning free.

## Task pipeline (finite-state controller)

`controller.py` sequences setpoints for the position actuators:

1. **settle** — cube settles, hand open and high
2. **reach** — descend the open hand around the cube
3. **grasp** — close the fingers *until all three touch sensors report contact*
   (force closure), then squeeze to a firm hold
4. **lift** — raise the wrist; keep squeezing to hold against gravity
5. **reorient** — slowly roll the wrist ~150° while maintaining grip → the cube
   reorients *in hand*
6. **place** — lower back to the table
7. **release** — open and retract

## Results (reproducible)

Measured from the scripted runs in this repo (`mujoco==3.1.6`, CPU, no GPU):

| Metric | Nominal | Randomized starts (`--sweep 12`) |
|---|---|---|
| Grasp + lift | ✅ ~24 cm lift | **12 / 12** lift & hold |
| In-hand reorientation (target 149°) | ~150° achieved | 96–156°, **12 / 12** > 89° threshold |
| Held through reorientation | ✅ | 12 / 12 |

Randomized starts perturb the cube position by ±10 mm and yaw by ±0.25 rad
(`sim.randomize_object`). Numbers are deterministic per seed; re-run
`python run.py --sweep 12` to reproduce.

## Files

| File | Purpose |
|---|---|
| `hand.xml` | MJCF model — hand, cube, table, sensors, actuators, demo camera |
| `controller.py` | Finite-state grasp / lift / reorient / place controller |
| `sim.py` | Core rollout loop shared by `run.py` and `render_demo.py` |
| `run.py` | Headless entry point — metrics, telemetry, robustness sweep |
| `render_demo.py` | Renders `demo.mp4` by running the simulation |
| `requirements.txt` | Dependencies (sim core vs. optional video) |
| `registration.json` | Robothon registration UUID + project metadata |

## Highlights

- **Real tactile feedback.** The grasp closes until the fingertip touch sensors
  fire (≈75–82 N each at hold), not on a fixed timer — visible in the on-screen
  `touch=[…] N` overlay.
- **Genuine in-hand reorientation.** The cube is rotated ~150° while held aloft;
  the object pose tracks the wrist roll nearly 1:1 thanks to the high-friction,
  full-`condim` fingertip pads.
- **Zero external assets.** Pure MJCF primitives → trivially reproducible.
- **Robustness reported honestly.** A built-in seed sweep quantifies grasp
  reliability instead of showing a single lucky run.

## Current limitations & future work

- Reorientation is achieved by **wrist roll under a fixed grip**, not by true
  finger-gaiting; achieved angle varies (96–156°) as the cube can slip slightly
  on the harder randomized starts. Finger-gaiting (re-grasping mid-rotation)
  would give arbitrary, slip-free reorientation.
- The object is a single cube; extending to varied shapes/masses and adding a
  contact-force controller (instead of position + friction) would broaden the
  grasp envelope.
- Reorientation is about one axis (the palm normal). Adding wrist pitch/yaw would
  enable full SO(3) in-hand reposing.

---

*Built with Claude Code as the AI coding agent, for Faraday Future Robothon 2026.*
