"""DUET — The Two-Robot Cooperative Force Bench.

Two independent fixed-base arms press a shared, hinge-constrained beam from above. Each arm
closes its own force loop on mj_contactForce; the two controllers are coupled only through
the shared beam, yet they converge together. This yields genuine cooperative manipulation:
the load is split to a commanded share and can be HANDED OFF from one robot to the other
while the shared beam state holds — closed-loop on real measured signals, no scripting.

The compiled model declares a multi-modal MJCF sensor suite (per-arm tactile touch, a
shared-beam encoder, and joint proprioception) that agrees with the manual mj_* reads
(cooperation audit check 5), so every reported number is independently cross-checkable.
"""
__version__ = "1.1.0"
