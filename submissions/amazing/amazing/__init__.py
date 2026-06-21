"""AMAZING — A Teleoperable Long-Horizon Console-Operations Mission.

A custom 3-DOF arm operates a console of constrained controls (buttons, sliders, levers,
toggles) under closed-loop control: damped-least-squares IK + minimum-jerk Cartesian moves
take the peg to each control, which is then operated and verified on a measured signal
(mj_contactForce, joint qpos). It runs a long-horizon ordered mission, is teleoperable
(keyboard drives the tip), and records each run as a labelled demonstration dataset.
"""
__version__ = "1.0.0"
