"""Astralabe — The Calibration Bench.

A custom 15-DOF five-finger robotic hand (on a 2-DOF wrist carriage) that (a) calibrates an
observatory instrument console by *friction-driven* rotary indexing of an un-actuated dial and
(b) extracts a *free* part from a socket fixture by a form-closure grasp, lifts it clear against
gravity, and recovers from slip. NO task object is actuated: the dial moves only under fingertip
Coulomb friction, and the picked part is a free body that moves only under fingertip contact and
falls when the grip is released. A directly-actuated / time-scripted scene physically cannot do
either — and the in-repo honesty audit proves it.

The compiled model declares a real MJCF sensor suite (fingertip touch sensors, a dial
position/velocity encoder, a part-pose sensor, and per-joint proprioception); these agree with
the manual mj_* reads, so every reported number is cross-checkable.
"""
__version__ = "1.3.0"
