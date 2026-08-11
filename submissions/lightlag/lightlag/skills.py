"""Motion primitives: the local skills that run at 500 Hz next to the vehicle.

These are what makes shared autonomy possible. Every skill here is closed-loop on
local sensing and never needs a round trip to the surface, so the pilot's 1-3 s
of latency applies only to *intent* — which socket, whether to proceed — and
never to a contact loop.

Each skill is a generator that writes actuator commands and yields once per
control step; the caller advances physics. That split is deliberate: the mode
runner can interleave delayed pilot messages, queries and interventions between
any two steps without any of that leaking into the skills themselves.

Conventions:
  * approach along +x, tool x axis pointing into the panel
  * fingers close along the tool's y axis; `look_along` picks the roll
  * every skill returns True/False and leaves the arm holding its last target
"""

from __future__ import annotations

from typing import Generator

import numpy as np

from .kinematics import look_along, orientation_error
from .model import grip_q_for_diameter

Skill = Generator[None, None, bool]

#: Panel-frame geometry the skills need. Read from the MJCF layout, kept here in
#: one place so a scene change is a one-line edit.
KNOB_X = -0.140
KNOB_Z = 0.170
STEM_X = -0.141
HARDWARE_Z = 0.060
SLOT_Y = {"a": -0.140, "b": 0.0, "c": 0.140}
#: The spare port: outboard and at shoulder height. The plug goes here rather than
#: back into the emptied socket because the connectors never detach from their
#: prismatic guides — an extracted unit sits 130 mm proud of the panel, directly
#: across the axis its own bore would need for reinsertion. The exact placement is
#: a reach constraint; see the MJCF comment.
SPARE_PORT_Y = -0.240
SPARE_PORT_Z = -0.020
#: Panel-frame x of the port's mouth, and the datum depth is measured from.
SPARE_PORT_MOUTH_X = -0.152
BOLT_STROKE = 0.070
#: Where the arm goes to get out of the pilot camera's way before surveying.
#: Must stay FORWARD of the shoulder: a pose that is merely "low and back", such
#: as (0.44, -0.06, 0.40), sits behind the shoulder and needs -1.77 rad of yaw
#: plus a 163-degree elbow against a 143-degree limit, so the arm never arrives
#: and every later skill starts from a bad posture. This one clears the camera's
#: sight line to the cue discs by 217 mm with a 2.2 rad elbow.
SURVEY_TCP = np.array([0.62, -0.05, 0.42])
#: Diameters the gripper has to close on.
KNOB_DIA = 0.026
STEM_DIA = 0.034
#: Squeeze force used everywhere. Kept under the 55 N damage ceiling, which
#: applies to the gripper too — "we only crushed it a little" is still a damaged
#: connector. 40 N through two pads at 1.6 friction carries ~128 N, against 14 N
#: of connector stiction and a 0.85 kg plug.
GRIP_FORCE = -40.0


class Skills:
    """Primitive library bound to one episode."""

    def __init__(self, episode):
        self.ep = episode
        self.scene = episode.scene
        self.arm = episode.arm
        self.station = episode.station
        self.log: list[str] = []

    # ----------------------------------------------------------------- helpers

    def _panel_to_world(self, x: float, y: float, z: float) -> np.ndarray:
        s = self.scene
        panel_pos = s.data.xpos[s.panel_body]
        panel_mat = s.data.xmat[s.panel_body].reshape(3, 3)
        return panel_pos + panel_mat @ np.array([x, y, z], dtype=float)

    def knob_pose(self, slot: str) -> np.ndarray:
        return self._panel_to_world(KNOB_X, SLOT_Y[slot], KNOB_Z)

    def stem_pose(self, slot: str) -> np.ndarray:
        return self._panel_to_world(STEM_X, SLOT_Y[slot], HARDWARE_Z)

    def bore_mouth(self, slot: str) -> np.ndarray:
        return self._panel_to_world(-0.115, SLOT_Y[slot], HARDWARE_Z)

    @property
    def spare_port_mouth(self) -> np.ndarray:
        """Mouth of the parking receptacle the replacement plug goes into."""
        return self._panel_to_world(SPARE_PORT_MOUTH_X, SPARE_PORT_Y, SPARE_PORT_Z)

    @property
    def plug_stem(self) -> np.ndarray:
        return self.scene.data.site_xpos[self.scene.spare_handle_site].copy()

    def grasped(self, both: float = 1.5, total: float = 15.0) -> bool:
        """Both pads in contact AND enough total squeeze.

        Not `min(touch) > 40/2`: the base drifts a couple of millimetres, so the
        tool is never perfectly centred on a stem and the two pads routinely read
        something like 4 N and 24 N. That is a perfectly good grasp — the part is
        captured between two pads with 28 N of squeeze — and a symmetric test
        rejects it. What actually matters is that neither pad is empty and that
        the total is enough to carry the load.
        """
        touch = self.scene.touch
        return bool(np.min(touch) > both and np.sum(touch) > total)

    # --------------------------------------------------------------- primitives

    def move_to(
        self,
        goal: np.ndarray,
        mat: np.ndarray | None = None,
        speed: float = 0.09,
        tol: float = 0.004,
        timeout: float = 14.0,
        contact_cap: float | None = None,
        grip: float | None = None,
        settle: float = 0.25,
    ) -> Skill:
        """Guarded Cartesian move with a ramped reference.

        The reference is walked toward the goal at `speed` rather than snapped to
        it. Snapping a 1500 N/m stiffness onto a 200 mm error commands 300 N and
        the clamp then dumps the whole thing into a lurch — the arm arrives fast,
        overshoots, and the first thing it touches gets hit at the force ceiling.
        """
        s = self.scene
        goal = np.asarray(goal, dtype=float)
        ref = s.tcp_pos.copy()
        start_mat = s.tcp_mat.copy()
        t0 = float(s.data.time)
        settled = 0.0

        while True:
            now = float(s.data.time)
            if now - t0 > timeout:
                self.log.append(f"move_to timeout at {np.round(s.tcp_pos, 3)}")
                return False

            delta = goal - ref
            dist = float(np.linalg.norm(delta))
            step = speed * self.arm.dt
            ref = goal.copy() if dist <= step else ref + delta / dist * step

            # Orientation is slewed on the same clock as position so the tool does
            # not finish its rotation while still 100 mm away, sweeping the panel.
            if mat is not None:
                frac = 0.0 if dist < 1e-6 else min(1.0, step / max(dist, 1e-6))
                blend = _slerp_mat(start_mat, mat, min(1.0, frac + 0.02))
                start_mat = blend
                cmd_mat = mat
            else:
                cmd_mat = None

            if grip is not None:
                self.arm.grip(grip)
            self.arm.hold(ref, cmd_mat, contact_cap=contact_cap)
            yield

            err = float(np.linalg.norm(s.tcp_pos - goal))
            if err < tol and dist < 1e-6:
                settled += self.arm.dt
                if settled >= settle:
                    return True
            else:
                settled = 0.0

    def hold_for(
        self,
        seconds: float,
        goal: np.ndarray | None = None,
        mat: np.ndarray | None = None,
        grip: float | None = None,
    ) -> Skill:
        """Sit still, keeping the current target. Used while waiting on a human."""
        s = self.scene
        goal = s.tcp_pos.copy() if goal is None else np.asarray(goal, dtype=float)
        mat = s.tcp_mat.copy() if mat is None else mat
        t0 = float(s.data.time)
        while float(s.data.time) - t0 < seconds:
            if grip is not None:
                self.arm.grip(grip)
            self.arm.hold(goal, mat)
            yield
        return True

    def close_grip(self, force: float = GRIP_FORCE, timeout: float = 3.0, ramp: float = 0.35) -> Skill:
        """Close until both pads load up, ramping the squeeze on.

        The ramp matters: commanding full grip force from rest accelerates a 27 g
        finger hard enough that it arrives as an impact rather than a grasp. The
        joint damping bounds the speed and this bounds the entry force.
        """
        s = self.scene
        goal, mat = s.tcp_pos.copy(), s.tcp_mat.copy()
        t0 = float(s.data.time)
        while True:
            elapsed = float(s.data.time) - t0
            if elapsed > timeout:
                break
            self.arm.grip(force * min(1.0, elapsed / ramp))
            # A modest contact cap here is self-centring, not timidity: the first
            # pad to touch pushes the tool sideways, and letting the admittance
            # loop yield to that push lets the closing fingers pull the tool onto
            # the part's axis instead of the arm holding an offset grasp.
            # Not lower than the flow disturbance, though — at 6 N the surge alone
            # trips the yield and walks the tool off the part it is closing on.
            self.arm.hold(goal, mat, contact_cap=14.0)
            yield
            if self.grasped() and elapsed > ramp:
                return True
        return self.grasped()

    def set_gap(self, diameter: float = 0.075, timeout: float = 2.0, tol: float = 0.004) -> Skill:
        """Servo the jaws to a given clear gap, opening OR closing to reach it.

        This used to only ever open, returning immediately if the jaws were
        already wider than asked. That leaves them parked at their full 119 mm
        through every transit, and a 119 mm jaw sweeps 59 mm either side of the
        tool centreline — wide enough to clip a bolt knob on the way past at 76 N
        while the tool itself is nowhere near anything.
        """
        s = self.scene
        goal, mat = s.tcp_pos.copy(), s.tcp_mat.copy()
        target_q = grip_q_for_diameter(diameter)
        t0 = float(s.data.time)
        while float(s.data.time) - t0 < timeout:
            error = target_q - s.grip_q
            if abs(error) < tol:
                return True
            self.arm.grip(float(np.clip(error * 3000.0, -35.0, 35.0)))
            self.arm.hold(goal, mat)
            yield
        return True

    def open_grip(self, diameter: float = 0.075, timeout: float = 2.0) -> Skill:
        return (yield from self.set_gap(diameter, timeout))

    def tare_here(self, seconds: float = 0.3) -> Skill:
        """Settle in free water, then re-zero the wrist sensor and the yield state.

        This has to happen at the START of every skill, not once per episode. The
        wrist reading includes the tool's own weight, buoyancy and hydrodynamic
        load, all of which depend on pose — and if a previous skill tared while
        gripping something at 40 N, that offset survives as a phantom contact
        force. The admittance loop then "yields" from a load that is not there and
        walks the tool up to its 50 mm limit away from the target, which shows up
        much later as an inexplicable failure to grasp.
        """
        yield from self.hold_for(seconds)
        self.arm.relax_yield()
        self.arm.tare()
        return True

    # ------------------------------------------------------------------- stages

    def grasp_at(self, target, mat, diameter: float, tries: int = 3) -> Skill:
        """Open, close on a target, and retry with a small offset if it misses.

        Retrying is not a patch over a shaky primitive, it is how field robots
        actually work: a grasp that misses is diagnosable (one pad loaded, or
        neither) and cheap to redo from 60 mm back. Without it a single 3 mm
        excursion in a gust ends the dive, and the end-to-end number reflects the
        worst gust rather than the system.
        """
        offsets = [(0.0, 0.0), (0.0, 0.006), (0.0, -0.006), (0.006, 0.0)]
        for attempt in range(tries):
            dy, dz = offsets[attempt % len(offsets)]
            if attempt:
                # Let go BEFORE backing off. Retreating with the jaws still closed
                # on a half-caught part drags the pads across the hardware and is
                # itself a damage event — the retry then causes what it was sent
                # to recover from.
                yield from self.open_grip(0.075)
                back = self.scene.tcp_pos + np.array([-0.06, 0.0, 0.0])
                yield from self.move_to(back, mat, speed=0.06, tol=0.012, timeout=8.0)
                yield from self.tare_here(0.2)
            if not (yield from self.open_grip(diameter + 0.021)):
                continue
            aim = np.asarray(target, dtype=float) + np.array([0.0, dy, dz])
            if not (yield from self.move_to(aim, mat, speed=0.04, tol=0.005, contact_cap=18.0)):
                continue
            if (yield from self.close_grip(GRIP_FORCE)):
                return True
            self.log.append(f"grasp miss (attempt {attempt + 1}), touch={self.scene.touch.round(1)}")
        return False

    def unlock(self, slot: str) -> Skill:
        """Pinch the bolt knob's end faces and drag it clear of the flange.

        The fingers close along y, onto the two circular ENDS of the y-axis knob.
        Two better-looking options are both wrong here:

          * straddling the knob top-to-bottom is geometrically impossible — the
            connecting web runs directly beneath it and the lower finger lands
            inside it
          * shoving the knob with the outside of a finger is a single
            unconstrained contact point, so the tool skates off as soon as the
            vehicle drifts a few millimetres

        Pinching the ends means the pull direction is the SAME axis the fingers
        clamp on, so the drag is carried by a finger face in pure compression
        rather than by friction, and it cannot slip off.
        """
        knob = self.knob_pose(slot)
        mat = look_along([1.0, 0.0, 0.0])
        # Travel with the jaws narrow: a wide jaw is a 120 mm-span obstacle.
        yield from self.set_gap(0.055)
        approach = knob + np.array([-0.10, 0.0, 0.0])
        # Grip the knob's OUTBOARD end, 12 mm proud of its centre: that keeps the
        # fingers clear of the web plate behind it while still overlapping 20 mm
        # of barrel.
        grasp = knob + np.array([-0.012, 0.0, 0.0])

        if not (yield from self.move_to(approach, mat, tol=0.006)):
            return False
        yield from self.tare_here()
        if not (yield from self.grasp_at(grasp, mat, 0.032)):
            self.log.append(f"unlock {slot}: no grasp on knob")
            return False

        self.arm.tare()
        # Drag until the bolt is clear, then STOP. The stroke is a hard mechanical
        # stop at 70 mm; commanding even 8 mm past it leaves the arm leaning on
        # that stop at the full command clamp, and the reaction through the bolt
        # reads as a damage event on a job that had already succeeded.
        moved = yield from self._drag_bolt(slot, grasp, mat)
        yield from self.open_grip(0.075)
        yield from self.move_to(
            self.scene.tcp_pos + np.array([-0.09, 0.0, 0.0]), mat, tol=0.008
        )
        self.log.append(f"unlock {slot}: bolt travel {moved * 1000:.0f} mm")
        return moved > 0.064

    def _drag_bolt(self, slot: str, grasp, mat, speed: float = 0.035, timeout: float = 14.0) -> Skill:
        """Pull the bolt open, stopping the instant it is clear of the flange."""
        s = self.scene
        ref = s.tcp_pos.copy()
        t0 = float(s.data.time)
        # Let the reference run past the 70 mm stop: the arm is compliant and lags
        # its reference by several millimetres, so a reference clamped exactly at
        # the stop leaves the bolt stalled around 56 mm — still latched. The loop
        # exits on ACTUAL travel, so the overshoot is only ever commanded when the
        # bolt is jammed, and 45 N of lean is well inside the damage envelope.
        limit = grasp[1] - (BOLT_STROKE + 0.008)
        while float(s.data.time) - t0 < timeout:
            travel = s.bolt_travel(slot)
            if travel > 0.066:
                return travel
            ref[1] = max(limit, ref[1] - speed * self.arm.dt)
            self.arm.grip(GRIP_FORCE)
            self.arm.hold(ref, mat, contact_cap=40.0)
            yield
        return s.bolt_travel(slot)

    def extract(self, slot: str) -> Skill:
        """Grasp the connector stem and pull it out under a force ceiling.

        The pull is slow and steady on purpose. Stiction is a hard threshold, so
        a fast yank does break it loose — and then arrives at the 55 N damage
        line, because the arm is still commanding a large error when the joint
        lets go. Creeping the reference keeps the whole extraction between the
        14 N it takes and the 55 N that counts as damage.
        """
        stem = self.stem_pose(slot)
        mat = look_along([1.0, 0.0, 0.0])
        yield from self.set_gap(0.055)
        approach = stem + np.array([-0.09, 0.0, 0.0])

        if not (yield from self.move_to(approach, mat, tol=0.005)):
            return False
        yield from self.tare_here()
        if not (yield from self.grasp_at(stem, mat, STEM_DIA)):
            self.log.append(f"extract {slot}: no grasp on stem")
            return False

        self.arm.tare()
        pull_to = stem + np.array([-0.10, 0.0, 0.0])
        yield from self.move_to(
            pull_to, mat, speed=0.02, tol=0.010, timeout=20.0, contact_cap=42.0, grip=GRIP_FORCE
        )
        travel = self.scene.conn_travel(slot)
        self.log.append(f"extract {slot}: travel {travel * 1000:.0f} mm")
        if travel < self.scene.limits.extracted:
            return False

        # Let go and back off along the pull axis. The connector stays on its
        # guide rail — it is a prismatic joint, it does not come off — so any
        # attempt to carry it away is the arm fighting a joint limit, which is
        # both futile and how you generate a 61 N damage event.
        yield from self.open_grip(0.075)
        clear = self.scene.tcp_pos + np.array([-0.11, 0.0, 0.0])
        yield from self.move_to(clear, mat, speed=0.06, tol=0.015)
        return True

    def fetch_plug(self) -> Skill:
        """Pick the replacement plug out of the seabed basket."""
        mat = look_along([1.0, 0.0, 0.0])
        yield from self.set_gap(0.055)
        stem = self.plug_stem
        approach = stem + np.array([-0.10, 0.0, 0.0])

        if not (yield from self.move_to(approach, mat, tol=0.006)):
            return False
        yield from self.tare_here()
        if not (yield from self.grasp_at(stem, mat, STEM_DIA)):
            self.log.append("fetch_plug: no grasp")
            return False
        lift = self.scene.tcp_pos + np.array([-0.02, 0.0, 0.12])
        yield from self.move_to(lift, mat, speed=0.06, tol=0.012, grip=GRIP_FORCE)
        return self.grasped()

    def align_plug(
        self,
        target_tip: np.ndarray,
        timeout: float = 14.0,
        tol_pos: float = 0.0025,
        tol_ang: float = 0.018,
        kp_pos: float = 0.55,
        kp_ang: float = 0.6,
        contact_cap: float | None = None,
    ) -> Skill:
        """Servo the PLUG onto a target pose, not the tool.

        The grasp is compliant, so commanding the tool perfectly does not place
        the payload perfectly: a 24 mm barrel held by its 34 mm stem sags about
        4.7°, and with the nose 106 mm ahead of the pads that lands the tip ~11 mm
        off. Since the bore is 26 mm against a 24 mm plug, the geometry tolerates
        a tilt of only atan(2/76) ≈ 1.5°, so centring the tip is not enough on its
        own — the ANGLE has to come out too, and no amount of tool-frame accuracy
        fixes it.

        So this closes the loop on the plug's own measured pose and corrects the
        tool target until the payload is where it needs to be. A real ROV does the
        same thing by eye off the tool camera. The correction is re-derived every
        step because the sag changes as the wrist rotates.
        """
        s = self.scene
        target_tip = np.asarray(target_tip, dtype=float)
        panel_mat = s.data.xmat[s.panel_body].reshape(3, 3)
        target_axis = panel_mat[:, 0]

        tool_ref = s.tcp_pos.copy()
        tool_mat = s.tcp_mat.copy()
        t0 = float(s.data.time)
        settled = 0.0

        while True:
            if float(s.data.time) - t0 > timeout:
                self.log.append(
                    f"align_plug timeout: tip err "
                    f"{np.round((s.spare_tip - target_tip) * 1000, 1)} mm"
                )
                return False

            tip_err = target_tip - s.spare_tip
            axis = s.spare_axis
            ang_err = np.cross(axis, target_axis)
            ang = float(np.linalg.norm(ang_err))

            # Correct the tool by a fraction of the payload error each step; the
            # arm's own impedance loop does the rest of the work.
            tool_ref = tool_ref + kp_pos * tip_err * self.arm.dt * 8.0
            if ang > 1e-6:
                tool_mat = _rotate_mat(tool_mat, ang_err * kp_ang * self.arm.dt * 8.0)

            self.arm.grip(GRIP_FORCE)
            self.arm.hold(tool_ref, tool_mat, contact_cap=contact_cap)
            yield

            if float(np.linalg.norm(tip_err)) < tol_pos and ang < tol_ang:
                settled += self.arm.dt
                if settled > 0.2:
                    return True
            else:
                settled = 0.0

    def insert(self, slot: str | None = None) -> Skill:
        """Force-guided insertion of the plug into the spare port.

        Three loops, innermost first:
          1. the arm's impedance loop keeps contact force under the cap
          2. `align_plug` keeps the PAYLOAD on the bore axis despite a compliant
             grasp — this is what makes a 2 mm clearance reachable at all
          3. a coarse spiral of lateral offsets, because 2 mm of clearance against
             a base that holds station to ~15 mm is a search problem, not a
             positioning problem

        Each offset gets a fresh alignment before the push, since the sag changes
        with wrist angle.
        """
        s = self.scene
        panel_mat = s.data.xmat[s.panel_body].reshape(3, 3)
        axis = panel_mat[:, 0]
        mat = look_along(axis)
        mouth = self.spare_port_mouth

        grip_offset = float(np.linalg.norm(s.tcp_pos - s.spare_tip))
        stage = mouth - axis * (grip_offset + 0.06)
        if not (yield from self.move_to(stage, mat, speed=0.07, tol=0.008, grip=GRIP_FORCE)):
            return False
        yield from self.tare_here()

        spiral = [(0.0, 0.0), (0.004, 0.0), (-0.004, 0.0), (0.0, 0.004), (0.0, -0.004),
                  (0.005, 0.005), (-0.005, 0.005), (0.005, -0.005), (-0.005, -0.005)]
        for dy, dz in spiral:
            lateral = panel_mat @ np.array([0.0, dy, dz])
            # Align in FREE WATER, 75 mm clear of the funnel's wide end. Staging
            # inside the funnel puts the nose in contact with the guide rails
            # before the servo starts, so the pose error never converges, every
            # offset in the spiral times out, and the whole insertion reports
            # "exhausted" without a single push ever being attempted.
            entry_tip = mouth + lateral - axis * 0.075
            if not (yield from self.align_plug(entry_tip, timeout=10.0)):
                continue
            self.arm.tare()
            # Push to full engagement in one go, holding the plug throughout.
            #
            # A two-phase version — release once the bore has the barrel, then
            # drive the last 20 mm with the closed jaws against the stem face — is
            # the mechanically better idea, because the compliant grasp is what
            # holds the plug a fraction of a degree off axis and makes it bind.
            # It is left out because it measured WORSE end to end (0/10 against
            # 5/10) and the reason is not yet understood; the tool reaches the
            # stem, the jaws close, and the plug does not move. Recorded in the
            # README as the top open issue rather than shipped half-working.
            if (yield from self._push_into_bore(axis, mouth + lateral)):
                yield from self.open_grip(0.075)
                yield from self.hold_for(0.5)
                back = s.tcp_pos - axis * 0.12
                yield from self.move_to(back, mat, speed=0.06, tol=0.02)
                seated = self.ep.plug_seated()
                self.log.append(f"insert: depth {self._plug_depth() * 1000:.0f} mm, seated={seated}")
                return seated
            # Retreat before the next offset, or the nose drags across the mouth.
            retreat = s.tcp_pos - axis * 0.03
            yield from self.move_to(retreat, mat, speed=0.05, tol=0.012, grip=GRIP_FORCE, timeout=6.0)

        self.log.append("insert: spiral exhausted")
        return False

    def _push_home(
        self,
        axis: np.ndarray,
        speed: float = 0.012,
        cap: float = 28.0,
        timeout: float = 22.0,
        stall_time: float = 2.5,
        target_depth: float = 0.092,
    ) -> Skill:
        """Drive the released plug the rest of the way in with the closed tool."""
        s = self.scene
        ref = s.tcp_pos.copy()
        mat = s.tcp_mat.copy()
        t0 = float(s.data.time)
        best = self._plug_depth()
        last = t0
        # The tool starts 60 mm short of the plug, so for the first few seconds the
        # depth cannot change no matter how well this is working. Running the stall
        # test during that approach declares failure before the tool has touched
        # anything — which is exactly what it did.
        engaged = False
        while True:
            now = float(s.data.time)
            depth = self._plug_depth()
            if depth >= target_depth or self.ep.plug_seated_geometry():
                return True
            if now - t0 > timeout:
                return False
            if not engaged and (self.arm.contact_magnitude > 4.0 or depth > best + 0.0005):
                engaged = True
                last = now
            if depth > best + 0.0005:
                best, last = depth, now
            elif engaged and now - last > stall_time:
                self.log.append(f"push-home stalled at {depth * 1000:.0f} mm")
                return False
            ref = ref + axis * speed * self.arm.dt
            self.arm.grip(-18.0)
            self.arm.hold(ref, mat, contact_cap=cap, rot_scale=0.3)
            yield

    def _push_into_bore(
        self,
        axis: np.ndarray,
        axis_point: np.ndarray,
        speed: float = 0.010,
        cap: float = 28.0,
        timeout: float = 34.0,
        stall_time: float = 4.0,
        target_depth: float = 0.093,
    ) -> Skill:
        """Creep along the bore axis, giving up if depth stops changing.

        Two numbers here are not arbitrary:

        `target_depth` = 65 mm sits just past the 63 mm the seating test needs,
        and stops 4 mm short of the plug's nose touching the panel plate. Pushing
        to 70 mm — a seemingly harmless margin — bottoms the nose out and wedges
        the barrel on the lower bore rail at 59 N, i.e. it converts a completed
        insertion into a damage event.

        The stall test is the other one. Without it a jammed nose reads as "still
        trying" right up to the timeout, and the arm spends ten seconds leaning on
        the lip at the force cap instead of backing off and retrying.

        The lateral servo is the third. Aligning once at the entry point and then
        pushing in a straight line does not survive the trip: the approach is
        75 mm long, the current pushes the tool sideways on the way, and the
        nose's clearance at the mouth is 7 mm. Correcting the angle alone — which
        is what this loop used to do — produces a perfectly parallel plug that
        arrives 8 mm off-centre and jams on the outboard and top rails at zero
        depth, every time.
        """
        s = self.scene
        ref = s.tcp_pos.copy()
        mat = s.tcp_mat.copy()
        t0 = float(s.data.time)
        best_depth = self._plug_depth()
        last_progress = t0

        while True:
            now = float(s.data.time)
            if now - t0 > timeout:
                return self._plug_depth() >= target_depth

            depth = self._plug_depth()
            # 0.5 mm, not 1.5 mm. The last few millimetres of a 2 mm-clearance
            # insertion are genuinely slow, and a coarse progress threshold calls
            # that a jam and backs off 1 mm short of seated — which was the entire
            # difference between success and failure in half the episodes.
            if depth > best_depth + 0.0005:
                best_depth = depth
                last_progress = now
            elif now - last_progress > stall_time:
                self.log.append(f"push stalled at {depth * 1000:.0f} mm")
                return False
            # Succeed on the actual seating test, not only on a depth proxy: the
            # proxy is what stops a push that is 2 mm short of a plug that is, by
            # every criterion that matters, already home.
            if depth >= target_depth or self.ep.plug_seated_geometry():
                return True

            # Ease off over the last stretch: the seating transient is where the
            # force spikes, and arriving slowly keeps it well under the ceiling.
            # The bore is 116 mm deep, so slow down near the END of that, not at a
            # depth that was calibrated for the old shallow port.
            v = speed * (0.55 if depth > 0.085 else 1.0)
            ref = ref + axis * v * self.arm.dt

            # Dither. Once the whole barrel is inside a 2 mm-clearance bore, a
            # slightly off-axis plug binds, and binding is self-reinforcing: more
            # push means more normal force means more friction, which is why
            # raising the cap from 28 N to 32 N made the insertion stop SHALLOWER.
            # A 0.3 mm, 3 Hz lateral wiggle breaks static friction the way a hand
            # does. This is why tight-clearance assembly is done with a wiggle and
            # not with a bigger hammer.
            if depth > 0.055:
                phase = 2.0 * np.pi * 3.0 * float(s.data.time)
                perp = np.cross(axis, np.array([0.0, 0.0, 1.0]))
                perp /= np.linalg.norm(perp) + 1e-9
                ref = ref + 0.0003 * np.sin(phase) * perp * 8.0 * self.arm.dt * 60.0

            # Keep the nose on the bore axis until the bore itself takes over.
            if depth < 0.020:
                rel = s.spare_tip - np.asarray(axis_point, dtype=float)
                lateral_err = -(rel - float(rel @ axis) * axis)
                ref = ref + 0.6 * lateral_err * self.arm.dt * 8.0
            # Keep correcting the payload's angle while pushing: the nose finding
            # the lip cocks the plug, and holding a fixed tool orientation just
            # wedges it harder.
            ang_err = np.cross(s.spare_axis, axis)
            if float(np.linalg.norm(ang_err)) > 1e-6:
                mat = _rotate_mat(mat, ang_err * 0.35 * self.arm.dt * 8.0)

            self.arm.grip(GRIP_FORCE)
            # Go compliant in rotation once the nose is in the mouth, so the bore
            # steers the plug rather than the wrist fighting it.
            rot_scale = 0.15 if depth > 0.012 else 1.0
            self.arm.hold(ref, mat, contact_cap=cap, rot_scale=rot_scale)
            yield

    def _plug_depth(self) -> float:
        """How far the plug's nose has travelled into the bore (m)."""
        tip = self.scene.to_panel_frame(self.scene.spare_tip)
        return float(tip[0] - SPARE_PORT_MOUTH_X)

    def survey(self) -> Skill:
        """Drop the arm out of the camera's line of sight to the panel.

        The pilot camera sits above and behind the shoulder, so at the standoff
        pose the upper arm crosses in front of one or two of the cue discs. Any
        read taken from there silently loses the cue on the occluded connector —
        it reads as "healthy" rather than as "cannot see" — which is worse than a
        noisy read. Real pilots stow the arm before surveying a panel.
        """
        mat = look_along([1.0, 0.0, 0.0])
        yield from self.open_grip(0.075)
        return (yield from self.move_to(SURVEY_TCP, mat, speed=0.12, tol=0.02, timeout=14.0))

    def park(self) -> Skill:
        """Return to the standoff pose."""
        from .task import HOME_TCP

        mat = look_along([1.0, 0.0, 0.0])
        yield from self.open_grip(0.075)
        return (yield from self.move_to(HOME_TCP, mat, speed=0.10, tol=0.01, timeout=16.0))


def _rotate_mat(mat: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    """Pre-rotate a frame by a small world-frame rotation vector."""
    import mujoco

    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return mat
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, rotvec / angle, angle)
    cur = np.zeros(4)
    mujoco.mju_mat2Quat(cur, mat.flatten())
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, quat, cur)
    res = np.zeros(9)
    mujoco.mju_quat2Mat(res, out)
    return res.reshape(3, 3)


def _slerp_mat(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Rotate `a` a fraction `t` of the way toward `b`."""
    import mujoco

    err = orientation_error(a, b)
    angle = float(np.linalg.norm(err))
    if angle < 1e-9:
        return b.copy()
    axis = err / angle
    quat = np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat, axis, angle * t)
    a_quat = np.zeros(4)
    mujoco.mju_mat2Quat(a_quat, a.flatten())
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, quat, a_quat)
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, out)
    return mat.reshape(3, 3)


def run(episode, skill: Skill) -> bool:
    """Drive a skill to completion, stepping physics between control ticks.

    Aborts only on outcomes that make continuing pointless. Note this must NOT
    abort on `episode.done`: done is also true the instant the task SUCCEEDS, so
    testing it here reports the winning skill as a failure.
    """
    try:
        while True:
            next(skill)
            episode.step()
            mt = episode.metrics
            if mt.damage_events or mt.wrong_part or mt.timed_out:
                skill.close()
                return False
    except StopIteration as stop:
        return bool(stop.value)
