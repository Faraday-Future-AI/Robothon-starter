"""DUET — The N-Robot Cooperative Force Platform (two and three robots).

Independent fixed-base arms press a shared, hinge-constrained beam from above. Each arm closes
its own force loop on mj_contactForce; the controllers are coupled only through the shared beam,
yet they converge together. This yields genuine cooperative manipulation: the load is split to a
commanded share and HANDED OFF between robots — two-way, and three-way (L->C->R) — while the
shared beam state holds; closed-loop on real measured signals, no scripting.

A third arm (`duet.trio`) extends the bench into an N-robot platform: a traveling-wave relay and
a level-preserving pair<->center consolidation no single-arm or two-arm bench can produce. The
compiled models declare a multi-modal MJCF sensor suite (per-arm tactile touch, a shared-beam
encoder, and joint proprioception) that agrees with the manual mj_* reads (sensor-consistency
audit), so every reported number is independently cross-checkable.
"""
__version__ = "1.2.0"
