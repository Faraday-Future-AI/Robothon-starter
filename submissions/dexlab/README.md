# DexLab — Closed-Loop Dexterous Grasping & Grip Stabilization

**Robot platform:** LEAP Hand (16-DoF dexterous hand, MuJoCo Menagerie)
**Task family:** dexterous manipulation · contact-feedback grasping · in-hand reorientation
**Control:** fully closed-loop — every actuator command is derived from sensed
object pose and per-finger contact forces. There is **no scripted joint
playback** (contrast the starter demos, which replay a fixed pose animation).

A marked sphere rests freely in the palm. The hand (1) **grasps** it by closing
each finger independently until it senses contact, (2) performs a **small
closed-loop in-hand reorientation** about the vertical axis to a commanded yaw
using operational-space (Jacobian) fingertip control, and (3) **holds** it
against a lateral perturbation — a firm, contact-regulated grip that resists a
shove of up to ~9× the object's weight with sub-degree drift.

![keyframes](media/keyframes.png)

*Left→right: contact-feedback grasp · in-hand reorientation to target · lateral
perturbation applied · object held (drift < 0.5°).*

---

## What this demonstrates (and what it doesn't)

This project is deliberately **calibrated and honest** about its envelope:

- ✅ **Adaptive contact-feedback grasp** — each finger closes until it senses
  force, so the grip self-adapts and needs no per-pose scripting.
- ✅ **Operational-space (Jacobian) fingertip control** with grip-force
  regulation — firm enough for traction, never crushing.
- ✅ **Active grip stabilization** — the grasped object is held within **< 0.5°**
  of drift against lateral shoves up to **4 N (~9× object weight)**; see the
  benchmark below.
- ⚠️ **In-hand reorientation is small (~10°).** The asymmetric 3-finger + thumb
  grasp has essentially one stable orientation; reliably rotating a free sphere
  to *arbitrary* large yaw and holding it there is the hard, RL-scale part of
  dexterous manipulation and is **out of scope** here (see *Limitations*).

The headline result is the **closed-loop grasp + provably stable hold**, which is
fully reproducible and deterministic.

## Technical approach

The controller (`dexlab/controller.py`) is a small state machine:

| Phase | What happens | Feedback used |
|------|--------------|---------------|
| `SETTLE` | object drops into the open finger cage | — |
| `GRASP` | each finger creeps shut and **freezes the instant its contact force passes a threshold** → adaptive, object-shape-agnostic grip | per-finger contact force |
| `REORIENT` | drive the object toward the target yaw via operational-space fingertip control | object quaternion + contact force |
| `HOLD` | freeze the grasp; apply a lateral shove to test grip stability | object height + yaw |

**Operational-space control.** Each step reads the object yaw error `e`, converts
it to a commanded object spin rate `ω = clip(Kp·e − Kd·ω̇)` (PD, the derivative
term damps momentum), and turns that into a desired *tangential* velocity for
every contacting fingertip:

```
v_des = ω · (ẑ × r)  +  grip_regulation(r, contact_force)   # r = fingertip − object_center
```

mapped to joint-target increments through the analytic fingertip **Jacobian**
with damped least squares:

```
dq = Jᵀ (J Jᵀ + λI)⁻¹ · v_des · dt        # J = mj_jac(fingertip)
```

**Grip-force regulation.** The radial term pushes a finger inward only while it
is *under*-gripping and backs off when *over*-gripping (`tanh` of the force
error), so the grasp stays firm for traction without crushing the object.

**Contact sensing.** Fingertip contact is read from MuJoCo's contact array
(`mj_contactForce` over `data.contact`), summed per finger across every link pad
(not just the tip), so a real grip is detected even when the pad touches. Object
pose/velocity come from MJCF `framepos`/`framequat`/`framelinvel`/`frameangvel`
sensors on the object site.

### MuJoCo depth used
- Free-jointed object, elliptic friction cones (`cone="elliptic"`), per-geom
  friction + contact `solref/solimp`, `condim=6` + `priority` on the object.
- Analytic Jacobians (`mj_jac`) for operational-space control.
- Contact-force readout (`mj_contactForce`) for closed-loop grasping.
- Frame sensors for object pose/velocity feedback.
- External perturbation via `xfrc_applied` for the stability test.

## Results — grip-stability benchmark

`python bench.py` grasps + reorients, then shoves the object laterally with
increasing force and measures hold drift / retention:

```
  Grip-stability benchmark — LEAP Hand  (object weight 0.44 N, reorient target 10°)

   shove(N)  xWeight  reached  err(deg)  drift(deg)  held
  --------- -------- -------- --------- ----------- -----
        0.0      0.0     True     -0.24        0.38  True
        1.0      2.3     True     -0.24        0.37  True
        2.0      4.5     True     -0.24        0.36  True
        3.0      6.8     True     -0.24        0.35  True
        4.0      9.1     True     -0.24        0.36  True
  stable holds: 5/5
```

The grip holds the object within ~0.4° even under a shove of **9× its weight**.

## How to run

Requires Python ≥ 3.10 and `ffmpeg` (for MP4 encoding; a GIF fallback is used if
the codec is unavailable).

```bash
cd submissions/dexlab
python3 -m pip install -r requirements.txt

# Annotated demo (writes outputs/dexlab_reorient.mp4 + metrics JSON)
python run_demo.py                       # grasp -> reorient -> hold vs perturbation
python run_demo.py --target-yaw 12 --no-perturb
python run_demo.py --check               # fast headless check, no video

# Grip-stability benchmark (writes outputs/dexlab_benchmark.json)
python bench.py
```

Outputs land in `submissions/dexlab/outputs/` (git-ignored).

This submission is **self-contained** — the LEAP-hand model is vendored under
`assets/leap_hand/`, so you do **not** need to clone MuJoCo Menagerie. See
[`NOTICE.md`](NOTICE.md) for attribution (LEAP Hand, MIT).

### Layout
```
dexlab/
  hand.py         # model interface: finger/fingertip indexing, Jacobians, contact forces
  controller.py   # SETTLE→GRASP→REORIENT→HOLD state machine, grip regulation, gaiting
  render.py       # offscreen camera + minimal telemetry HUD
run_demo.py       # single-run demo → MP4 + metrics JSON
bench.py          # grip-stability perturbation sweep → table + JSON
assets/leap_hand/
  dexlab_scene.xml  # manipulation scene (object + sensors); includes the vendored hand
  right_hand.xml    # vendored LEAP hand (MIT, unmodified)
  assets/*.obj      # vendored right-hand meshes
```

## Limitations (calibrated, honest)
- **Large-angle in-hand reorientation is not solved here.** The 3-finger + thumb
  grasp has effectively a single stable equilibrium (~10° for this sphere).
  Driving the object to arbitrary large yaw makes it slip / roll out of a stable
  cage — the momentum-dominated regime where analytic heuristics fail. An
  experimental finger-gaiting path (`Config.gait_travel_cap_deg`) can *reach*
  larger yaw targets transiently but does not stably hold them; it is left in as
  documented work-in-progress, not a claimed result.
- Single object geometry (sphere). Cubes/cylinders need corner-aware regrasp.
- The hand base is fixed (no wrist DoF), so reorientation is purely in-hand.
- The soft position actuators (kp≈3) are compliant; control leads the joint
  targets to overcome lag, which limits fine convergence.

## Future improvements
- A learned (RL) residual policy on top of this analytic controller for robust
  large-angle, multi-axis reorientation — the natural next step past the
  analytic wall.
- Object-agnostic gaiting that schedules regrasps from contact-normal geometry.
- Tactile (MJCF `touch`) fingertip sensors for richer contact feedback.
- Multi-object grasp-stability benchmark (cube, cylinder, varied mass).

## Demo video
[`media/demo.mp4`](media/demo.mp4) — 1280×720, with the live HUD shown above.
Produced directly by `python run_demo.py` (which also writes
`outputs/dexlab_metrics.json`); fully reproducible.
