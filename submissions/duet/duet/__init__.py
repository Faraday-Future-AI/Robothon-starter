"""DUET — The Two-Robot Cooperative Force Bench.

Two independent fixed-base arms press a shared, hinge-constrained beam from above. Each arm
closes its own force loop on mj_contactForce; the two controllers are coupled only through
the shared beam, yet they converge together. This yields genuine cooperative manipulation:
the load is split to a commanded share and can be HANDED OFF from one robot to the other
while the shared beam state holds — closed-loop on real measured signals, no scripting.
"""
__version__ = "1.0.0"
