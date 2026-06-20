"""Workpiece (linh kien) cho bench dieu khien luc + cau hinh task.

Moi workpiece la 1 linh kien CO DINH trong vung ngon an toi. Do cung mo phong bang
contact softness (solref) cua geom — KHONG dung joint spring (binding MjSpec finicky).
"crush_force" = nguong luc lam HONG linh kien (mo phong part de vo) — controller phai
giu luc grasp DUOI nguong nay.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Workpiece:
    key: str
    label: str
    # solref = (timeconst, dampratio). timeconst lon -> mem hon (compliant).
    solref: tuple
    crush_force: float      # N — vuot = hong part
    rgba: tuple


# Bo workpiece: tu cung-ben den mong-de-vo. Day chuyen lap rap thuc co ca 2.
WORKPIECES: dict[str, Workpiece] = {
    "rigid_block":  Workpiece("rigid_block",  "Rigid alloy block",   (0.006, 1.0), 40.0, (0.45, 0.48, 0.55, 1)),
    "pcb_module":   Workpiece("pcb_module",   "PCB module",          (0.012, 1.0), 12.0, (0.20, 0.55, 0.40, 1)),
    "glass_lens":   Workpiece("glass_lens",   "Glass lens (fragile)", (0.018, 1.0),  6.0, (0.55, 0.75, 0.95, 1)),
    "foam_seal":    Workpiece("foam_seal",    "Compliant foam seal", (0.030, 1.0),  9.0, (0.85, 0.65, 0.35, 1)),
}

# Task suite — moi task 1 primitive dieu khien luc tactile.
TASKS = {
    "regulate": "Multi-finger force regulation to target",
    "fragile":  "Fragile-part handling (stay under crush limit)",
    "track":    "Time-varying force-setpoint tracking",
    "disturb":  "Disturbance rejection while holding force",
}
