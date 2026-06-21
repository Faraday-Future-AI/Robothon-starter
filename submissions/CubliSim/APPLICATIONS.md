# CubliSim Applications

## Core Idea

CubliSim can be framed as an active point-stabilization module: a compact
reaction-wheel device that keeps a single support point stable while the support
surface moves underneath it.

## Practical Scenarios

1. **Unstable platform demonstration**

   The tilting board represents a moving support surface, such as a handheld
   tray, inspection ramp, vehicle bed, or shipboard platform. The cube shows how
   internal angular momentum can maintain balance without external legs.

2. **Robotics education kit**

   The open-frame cube exposes reaction wheels, boards, and the support point,
   making it suitable for teaching rigid-body dynamics, feedback control,
   friction/contact modeling, and system identification.

3. **Self-stabilizing sensor payload**

   The cube can be interpreted as a miniature stabilizer for cameras, lidar
   modules, or measurement devices that must keep orientation while the base
   tilts.

4. **Contact-model benchmark**

   The project provides a reproducible MuJoCo benchmark for comparing contact
   assumptions: no wheel control, low friction, and high-friction point contact.

## Why This Is Creative

- The demo combines a Cubli-style reaction-wheel robot with a moving inclined
  support, rather than a static floor.
- The first stage includes visible spin/push disturbances, while later stages
  demonstrate controlled recovery on a 30 degree moving support.
- The project includes judge-readable evidence: videos, logs, plots, randomized
  robustness trials, ablations, and validation thresholds.

## Practical Next Step

The strongest physical extension would be replacing the explicit no-slip point
constraint with a modeled rubber foot or small textured contact patch, then
calibrating friction and wheel inertia against a real Cubli Mini prototype.
