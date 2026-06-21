"""Astralabe — The Calibration Bench.

A custom 15-DOF five-finger robotic hand that calibrates an observatory instrument
console by *friction-driven* rotary indexing of hinge-constrained parts. Every task
DOF (dial, detent wheel) carries NO actuator: the parts move only under real fingertip
contact force read live from mj_contactForce. Remove the finger force mid-turn and the
dial stalls — a directly-actuated (faked) hinge physically cannot.

The compiled model declares a real MJCF sensor suite (fingertip touch sensors, a dial
position/velocity encoder, and per-joint proprioception); these agree with the manual
mj_* reads (audit check 7), so every reported number is cross-checkable.
"""
__version__ = "1.1.0"
