"""Motion primitives. Each is a generator that writes actuator commands and
yields once per control step; the caller advances physics.

That split is what lets the fault injector fire, and the monitor look, between
any two control ticks without either of them being wired into the motions.

Conventions:
  * every grasp and every insertion approaches straight down
  * `look_along([0,0,-1])` builds the tool frame; the pads then close across the
    barrel of an upright part
"""

from __future__ import annotations

from typing import Generator

import numpy as np

from .cell import PART_RADIUS, grip_q_for_diameter

Skill = Generator[None, None, bool]

#: Nominal squeeze. 12 N through two pads at the part's normal 0.8 friction
#: carries 19 N against a 1.25 N part — a margin of fifteen — while being low
#: enough that a slip fault (friction 0.04) genuinely defeats it at 0.96 N. The
#: two numbers have to be chosen together: at 22 N nominal and 42 N recovered
#: there is no friction value that the first fails to hold and the second holds
#: with any margin, and the "recovery" then just drops the part again.
GRIP_FORCE = -12.0
PART_DIAMETER = 2 * PART_RADIUS
#: Height above a slot at which the arm may traverse without clipping the rails.
TRAVERSE_Z = 0.72
#: How far above a part's top the tool stages before descending.
APPROACH_GAP = 0.075


def tool_frame(approach=(0.0, 0.0, -1.0), closing=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Build a target orientation for the TCP site.

    This arm's tool sticks out along the site's local +Z and the jaws close along
    its local +Y. That is not universal — an arm whose tool points along +X needs
    a different construction, and reusing one written for such an arm here asks
    the wrist to point its X axis at the floor. The fingers then arrive sideways,
    the descent stops 30 mm high on a contact nobody expected, and the "grasp"
    closes on the rim hard enough to read 4 N on both pads while holding nothing.
    """
    z = np.asarray(approach, dtype=float)
    z = z / (np.linalg.norm(z) + 1e-12)
    y = np.asarray(closing, dtype=float)
    y = y - float(y @ z) * z
    n = np.linalg.norm(y)
    if n < 1e-9:                     # closing parallel to approach: pick any
        y = np.cross(z, [1.0, 0.0, 0.0])
        n = np.linalg.norm(y)
        if n < 1e-9:
            y = np.cross(z, [0.0, 1.0, 0.0])
            n = np.linalg.norm(y)
    y = y / n
    return np.column_stack([np.cross(y, z), y, z])


def tool_down() -> np.ndarray:
    return tool_frame()


#: Holding a part with its own axis VERTICAL while the pads still close along
#: world X. A part grasped where it toppled is held across its barrel, so its
#: axis runs along the tool's x — and a horizontal cylinder cannot enter a
#: vertical bore however carefully it is lowered. Recovery therefore has to stand
#: the part up, not just pick it up again.
#: Columns: x = part axis (up), y = closing (world X, which is what clears the
#: rails), z = approach (world Y).
UPRIGHT_HOLD = np.column_stack([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


class Skills:
    def __init__(self, episode):
        self.ep = episode
        self.cell = episode.cell
        self.arm = episode.arm
        self.log: list[str] = []
        # Gripper state is OWNED here and re-applied every control tick.
        # Leaving it to whatever was last written into ctrl is a silent trap: a
        # converged set_gap leaves a small residual closing force behind, no
        # subsequent move commands the gripper at all, and over a few seconds of
        # descent the jaws creep from a 68 mm opening down to 8 mm. The approach
        # then arrives with the part outside a closed gripper and one fingertip
        # pushing it over.
        self._grip_mode = "gap"
        self._grip_gap = PART_DIAMETER + 0.030
        self._grip_force = 0.0
        #: Where the part actually ended up in the jaws, measured ONCE after each
        #: grasp settles. Jaws closing on a part that is a few millimetres
        #: off-centre push it to one side rather than centring it, and the arm is
        #: too stiff to be dragged straight; the part then hangs ~10 mm off the
        #: tool axis and jams on a bore with 2 mm of clearance.
        #: This is a single measurement of the payload's pose in the tool — what a
        #: tool camera gives you — not a live feed of simulator truth, and the
        #: monitor never sees it.
        self.held: int | None = None
        self.grasp_offset = np.zeros(2)
        #: True when the payload hangs along the tool's x axis with the TCP at the
        #: part's mid-length, i.e. after a stand-up. Placement geometry differs.
        self.held_axial = False
        #: Squeeze used by pick/place. Recovery raises it after a slip: a part
        #: whose friction has collapsed to 0.02 needs ~31 N to hold against its
        #: own weight, which is inside the 45 N the actuator can give. Re-grasping
        #: at the SAME force just drops it again, so "try again" is not a recovery
        #: policy — "hold it harder" is.
        self.grip_force = GRIP_FORCE

    def _apply_grip(self) -> None:
        if self._grip_mode == "force":
            self.arm.grip(self._grip_force)
        else:
            err = grip_q_for_diameter(self._grip_gap) - self.cell.grip_q
            self.arm.grip(float(np.clip(err * 2500.0, -30.0, 30.0)))

    # ---------------------------------------------------------------- helpers

    def part_grasp_pose(self, i: int) -> np.ndarray:
        """Where the TCP goes to grasp part `i` where it currently stands."""
        c = self.cell
        pos = c.part_pos(i)
        if c.part_upright(i) > 0.8:
            # Upright: take it just below the top rim so the pads get barrel.
            return np.array([pos[0], pos[1], pos[2] + 0.018])
        # Toppled: the barrel is horizontal, so come down onto its middle.
        return np.array([pos[0], pos[1], pos[2] + 0.004])

    def part_grasp_mat(self, i: int) -> np.ndarray:
        """Tool frame for grasping part `i`, rolled to straddle a lying part."""
        c = self.cell
        if c.part_upright(i) > 0.8:
            return tool_down()
        # Lying down: close ACROSS the part's long axis, not along it — pinching
        # a cylinder along its own axis just squeezes the end caps and slips.
        axis = c.part_axis(i)
        axis[2] = 0.0
        if np.linalg.norm(axis) < 1e-6:
            return tool_down()
        axis /= np.linalg.norm(axis)
        across = np.cross([0.0, 0.0, 1.0], axis)
        return tool_frame(approach=(0.0, 0.0, -1.0), closing=across)

    def slot_pose(self, s: str, height: float) -> np.ndarray:
        return self.cell.slot_pos(s) + np.array([0.0, 0.0, height])

    def holding(self, both: float = 1.0, total: float = 8.0) -> bool:
        t = self.cell.touch
        return bool(np.min(t) > both and np.sum(t) > total)

    # -------------------------------------------------------------- primitives

    def move_to(
        self,
        goal,
        mat=None,
        speed: float = 0.30,
        tol: float = 0.004,
        timeout: float = 12.0,
        contact_cap: float | None = None,
        grip: float | None = None,
        settle: float = 0.15,
        rot_scale: float = 1.0,
    ) -> Skill:
        """Ramped Cartesian move. The reference is walked to the goal rather than
        snapped there, so the arm never commands a lurch it then has to clamp."""
        c = self.cell
        goal = np.asarray(goal, dtype=float)
        ref = c.tcp_pos.copy()
        t0 = float(c.data.time)
        settled = 0.0
        while True:
            if float(c.data.time) - t0 > timeout:
                self.log.append(f"move timeout at {np.round(c.tcp_pos, 3)}")
                return False
            delta = goal - ref
            dist = float(np.linalg.norm(delta))
            step = speed * self.arm.dt
            ref = goal.copy() if dist <= step else ref + delta / dist * step
            if grip is not None:
                self._grip_mode, self._grip_force = "force", grip
            self._apply_grip()
            # Softening rotation during an insertion lets the bore align the part
            # instead of the wrist insisting on its own idea of vertical.
            self.arm.hold(ref, mat, contact_cap=contact_cap, rot_scale=rot_scale)
            yield
            if float(np.linalg.norm(c.tcp_pos - goal)) < tol and dist < 1e-9:
                settled += self.arm.dt
                if settled >= settle:
                    return True
            else:
                settled = 0.0

    def hold_for(self, seconds: float, grip: float | None = None) -> Skill:
        c = self.cell
        goal, mat = c.tcp_pos.copy(), c.tcp_mat.copy()
        t0 = float(c.data.time)
        while float(c.data.time) - t0 < seconds:
            if grip is not None:
                self._grip_mode, self._grip_force = "force", grip
            self._apply_grip()
            self.arm.hold(goal, mat)
            yield
        return True

    def set_gap(self, diameter: float, timeout: float = 1.5, tol: float = 0.003) -> Skill:
        """Servo the jaws to a clear gap, opening or closing to get there."""
        c = self.cell
        goal, mat = c.tcp_pos.copy(), c.tcp_mat.copy()
        self._grip_mode, self._grip_gap = "gap", diameter
        t0 = float(c.data.time)
        while float(c.data.time) - t0 < timeout:
            self._apply_grip()
            self.arm.hold(goal, mat)
            yield
            if abs(grip_q_for_diameter(diameter) - c.grip_q) < tol:
                return True
        return True

    def close_grip(self, force: float = GRIP_FORCE, timeout: float = 2.0,
                   ramp: float = 0.25) -> Skill:
        c = self.cell
        goal, mat = c.tcp_pos.copy(), c.tcp_mat.copy()
        t0 = float(c.data.time)
        while True:
            elapsed = float(c.data.time) - t0
            if elapsed > timeout:
                return self.holding()
            self._grip_mode = "force"
            self._grip_force = force * min(1.0, elapsed / ramp)
            self._apply_grip()
            # A modest cap lets the closing pads pull the tool onto the part's
            # axis instead of the arm holding an offset grasp.
            self.arm.hold(goal, mat, contact_cap=12.0)
            yield
            if self.holding() and elapsed > ramp:
                return True

    def tare_here(self, seconds: float = 0.2) -> Skill:
        """Settle, then re-zero the wrist. Has to happen after picking something
        up as well as before: the monitor's whole job is spotting a CHANGE in
        load, which needs the baseline to include the payload."""
        yield from self.hold_for(seconds)
        self.arm.reset()
        self.arm.tare()
        return True

    # ------------------------------------------------------------------ stages

    def pick(self, i: int) -> Skill:
        """Grasp part `i` wherever it is, upright in the tray or toppled."""
        c = self.cell
        mat = self.part_grasp_mat(i)
        grasp = self.part_grasp_pose(i)
        above = grasp + np.array([0.0, 0.0, APPROACH_GAP])

        # Open only as far as the tray channel allows; see the MJCF note.
        yield from self.set_gap(PART_DIAMETER + 0.014)
        if not (yield from self.move_to(above, mat, tol=0.005)):
            return False
        yield from self.tare_here()
        if not (yield from self.move_to(grasp, mat, speed=0.10, tol=0.004,
                                        contact_cap=18.0, timeout=8.0)):
            return False
        if not (yield from self.close_grip(self.grip_force)):
            self.log.append(f"pick {i}: no grasp")
            return False
        yield from self.tare_here(0.25)
        self.held = i
        self.ep.believe(carrying=True)
        self.grasp_offset = c.part_pos(i)[:2] - c.tcp_pos[:2]
        self.held_axial = False
        self.log.append(f"pick {i}: grasp offset {np.round(self.grasp_offset * 1000, 1)} mm")
        lift = np.array([grasp[0], grasp[1], TRAVERSE_Z])
        if not (yield from self.move_to(lift, mat, speed=0.22, tol=0.008,
                                        grip=self.grip_force, timeout=10.0)):
            return False
        if c.part_upright(i) < 0.8:
            # Came off the bench lying down: stand it up before going anywhere.
            if not (yield from self.stand_up()):
                self.log.append(f"pick {i}: could not stand the part up")
                return False
        return True

    def stand_up(self) -> Skill:
        """Rotate a horizontally-held part until its own axis is vertical."""
        c = self.cell
        here = c.tcp_pos.copy()
        if not (yield from self.move_to(here, UPRIGHT_HOLD, speed=0.05, tol=0.006,
                                        grip=self.grip_force, timeout=8.0)):
            return False
        yield from self.hold_for(0.3, grip=self.grip_force)
        self.held_axial = True
        i = self.held
        if i is not None:
            self.grasp_offset = c.part_pos(i)[:2] - c.tcp_pos[:2]
            self.log.append(f"stood part {i} up, upright {c.part_upright(i):.2f}")
        return c.part_upright(i) > 0.85 if i is not None else True

    def place(self, slot: str) -> Skill:
        """Seat whatever is in the jaws into `slot`.

        Targets are corrected by the measured grasp offset, so it is the PART that
        lands on the bore axis rather than the tool.
        """
        mat = UPRIGHT_HOLD if self.held_axial else tool_down()
        fix = np.array([self.grasp_offset[0], self.grasp_offset[1], 0.0])
        # Held axially the TCP sits at the part's mid-length, so the tool goes
        # 20 mm lower than when the part hangs 18 mm below a top grasp.
        seat_h = 0.036 if self.held_axial else 0.056
        over = self.slot_pose(slot, TRAVERSE_Z - self.cell.slot_pos(slot)[2]) - fix
        if not (yield from self.move_to(over, mat, speed=0.28, tol=0.006,
                                        grip=self.grip_force, timeout=12.0)):
            return False
        yield from self.tare_here()
        # Descend until the part is resting on the fixture floor. The rails are
        # clocked 45 degrees off the closing axis, so the jaws pass between them
        # and can follow the part all the way home rather than releasing it into
        # a drop.
        seat = self.slot_pose(slot, seat_h) - fix
        self.ep.believe(descending=True, target_z=float(seat[2]))
        yield from self.move_to(seat, mat, speed=0.055, tol=0.006, contact_cap=22.0,
                                grip=self.grip_force, timeout=5.0, rot_scale=0.25)
        # Releasing on purpose: say so before the pads unload.
        self.ep.believe(carrying=False, descending=False)
        yield from self.set_gap(PART_DIAMETER + 0.030)
        yield from self.hold_for(0.25)
        self.held = None
        self.held_axial = False
        self.grasp_offset = np.zeros(2)
        clear = self.slot_pose(slot, TRAVERSE_Z - self.cell.slot_pos(slot)[2])
        yield from self.move_to(clear, mat, speed=0.25, tol=0.012, timeout=10.0)
        return True

    def park(self) -> Skill:
        self.ep.believe(carrying=False, descending=False)
        mat = tool_down()
        yield from self.set_gap(PART_DIAMETER + 0.030)
        return (yield from self.move_to(np.array([0.30, -0.05, 0.80]), mat,
                                        speed=0.30, tol=0.02, timeout=12.0))


def run(episode, skill: Skill) -> bool:
    """Drive a skill to completion, stepping physics between control ticks."""
    try:
        while True:
            next(skill)
            episode.step()
            if episode.aborted:
                skill.close()
                return False
    except StopIteration as stop:
        return bool(stop.value)
