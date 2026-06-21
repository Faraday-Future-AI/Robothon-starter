# CubliSim Practical Applications

## Primary Application: Rapid-Deploy Rescue Sensor

CubliSim is a compact sensor node that magnetically docks to tilted steel or an
instrumented mounting plate while reaction wheels keep its sensing axis upright.
The simulated payload can represent a thermal camera, gas sensor, radio relay,
structural monitor, or compact lidar.

This architecture is useful when a conventional tripod is too large, the ground
is uneven, or a temporary sensor must be attached quickly after an earthquake,
industrial accident, vehicle rollover, or infrastructure failure.

## Mission Value

- **Rapid placement:** one magnetic support point instead of a leveled tripod.
- **Stable telemetry:** IMU feedback maintains an upright payload during slope
  changes and aftershocks.
- **Inspectable safety margin:** pointing error, dock error, payload shock,
  wheel momentum, and link uptime are logged for every simulation step.
- **Adaptation evidence:** the benchmark changes slope, impulse, and payload mass.
- **Fail-visible behavior:** the same mission is replayed with a passive baseline.

## Secondary Applications

- temporary cameras on construction equipment or vehicle beds;
- shipboard and offshore sensing on moving supports;
- self-leveling calibration targets for robotics labs;
- reaction-wheel and attitude-control education;
- testbed for momentum saturation, payload trim, and sensor-placement studies.

## Path To Hardware

1. Replace the ideal magnetic ball joint with a measured magnetic socket model.
2. Calibrate wheel inertia, bearing friction, and motor torque against a Cubli Mini.
3. Add wheel-speed-aware momentum unloading through a controlled dock brake.
4. Validate the 10/20/30 degree slope matrix on an instrumented tilting plate.
5. Mount a real thermal camera or gas sensor and measure image/telemetry stability.

The simulation does not claim that a free cube can remain stationary on an
arbitrary smooth slope. It models a deliberate magnetic docking interface, while
leaving the attitude degrees of freedom for the reaction wheels to control.
