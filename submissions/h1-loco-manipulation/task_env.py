"""
task_env.py — FSM task environment for H1 humanoid loco-manipulation.

States:
  NAVIGATE   → walk toward cabinet
  OPEN_DOOR  → reach for handle and push door open
  REACH      → extend arm toward bottle
  GRASP      → close proximity → weld bottle to hand
  CARRY      → walk to shelf
  PLACE      → lower bottle onto shelf, release
  DONE       → episode complete
"""
import time
import numpy as np
import mujoco

from loco_control import (
    WalkingController, BalanceController,
    STAND_POSE, ACTUATOR, N_ACT,
    get_pelvis_euler, get_com_pos,
)
from arm_control import (
    reach_toward, retract_arm, is_grasping,
    get_bottle_pos, get_hand_pos,
)


# ── Waypoints & targets (world frame) ───────────────────────────────────────
CABINET_POS   = np.array([0.0,  2.5,  0.0])   # cabinet body position
DOOR_HANDLE   = np.array([0.32, 2.4,  1.6])   # approx handle world pos
BOTTLE_START  = np.array([0.0,  2.45, 0.75])  # bottle initial position
SHELF_TARGET  = np.array([-2.5, 1.5,  0.83])  # shelf placement site

DOOR_OPEN_ANGLE = 1.3   # radians — considered "open"
GRASP_HOLD_STEPS = 200  # sim steps to confirm grasp


class TaskEnv:
    """Wraps a loaded MuJoCo model/data with FSM task logic."""

    STATES = ["NAVIGATE", "OPEN_DOOR", "REACH", "GRASP", "CARRY", "PLACE", "DONE"]

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data  = data
        self.walk  = WalkingController()
        self.bal   = BalanceController()

        # Cache joint/actuator ids
        self._door_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cabinet_door_hinge")
        self._bottle_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "bottle")

        self.reset()

    # ── Public API ────────────────────────────────────────────────────────────

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._phase_step  = 0
        self._grasped     = False
        self._grasp_count = 0
        self._weld_eq_id  = None
        self.metrics = {
            "start_time":     time.time(),
            "phase_times":    {},
            "door_max_angle": 0.0,
            "grasp_success":  False,
            "place_success":  False,
            "fall_count":     0,
        }
        self.walk.reset()
        self._set_state("NAVIGATE")

    def step(self, dt: float, teleop: np.ndarray | None = None) -> np.ndarray:
        """
        Advance FSM one timestep.
        teleop: if provided (shape N_ACT), overrides locomotion targets (teleoperation mode).
        Returns ctrl array to apply.
        """
        self._phase_step += 1

        if teleop is not None:
            ctrl = teleop.copy()
        else:
            ctrl = self._fsm_ctrl(dt)

        # Balance correction always applied
        euler = get_pelvis_euler(self.data)
        ctrl  = self.bal.correct(ctrl, euler)

        # Fall detection
        pelvis_z = self.data.qpos[2]
        if pelvis_z < 0.55:
            self.metrics["fall_count"] += 1

        return ctrl

    @property
    def state(self) -> str:
        return self._state

    @property
    def done(self) -> bool:
        return self._state == "DONE"

    # ── FSM ───────────────────────────────────────────────────────────────────

    def _set_state(self, name: str):
        self._state      = name
        self._phase_step = 0
        if name not in self.metrics["phase_times"]:
            self.metrics["phase_times"][name] = time.time()

    def _fsm_ctrl(self, dt: float) -> np.ndarray:
        s = self._state

        if s == "NAVIGATE":
            return self._navigate(dt)
        elif s == "OPEN_DOOR":
            return self._open_door(dt)
        elif s == "REACH":
            return self._reach(dt)
        elif s == "GRASP":
            return self._grasp(dt)
        elif s == "CARRY":
            return self._carry(dt)
        elif s == "PLACE":
            return self._place(dt)
        else:  # DONE
            return STAND_POSE.copy()

    def _navigate(self, dt: float) -> np.ndarray:
        """Walk toward cabinet until within reach distance."""
        pelvis = self.data.qpos[:3]
        target = CABINET_POS.copy()
        target[2] = 0.0

        dist = np.linalg.norm(pelvis[:2] - target[:2])
        vx   = np.clip(dist * 0.5, 0.0, 0.8) if dist > 0.7 else 0.0

        # Steer toward target
        dx, dy = target[0] - pelvis[0], target[1] - pelvis[1]
        turn   = np.arctan2(dx, dy) * 0.3

        ctrl = self.walk.step(dt, vx=vx, turn=turn)

        if dist < 0.8:
            self._set_state("OPEN_DOOR")
        return ctrl

    def _open_door(self, dt: float) -> np.ndarray:
        """Push door open by reaching toward handle."""
        ctrl = self.walk.step(dt, vx=0.0)  # stand still

        # Track door angle
        door_angle = self.data.qpos[self._door_jid_qpos_idx()]
        self.metrics["door_max_angle"] = max(
            self.metrics["door_max_angle"], float(door_angle)
        )

        # Reach right hand toward handle
        ctrl = reach_toward(ctrl, self.data, DOOR_HANDLE, side="right")

        if door_angle > DOOR_OPEN_ANGLE or self._phase_step > 400:
            self._set_state("REACH")
        return ctrl

    def _reach(self, dt: float) -> np.ndarray:
        """Extend arm toward bottle."""
        ctrl        = self.walk.step(dt, vx=0.0)
        bottle_pos  = get_bottle_pos(self.data)
        ctrl        = reach_toward(ctrl, self.data, bottle_pos, side="right")

        if is_grasping(self.data, "right") or self._phase_step > 300:
            self._set_state("GRASP")
        return ctrl

    def _grasp(self, dt: float) -> np.ndarray:
        """Confirm grasp and weld bottle to hand."""
        ctrl       = self.walk.step(dt, vx=0.0)
        bottle_pos = get_bottle_pos(self.data)
        ctrl       = reach_toward(ctrl, self.data, bottle_pos, side="right")

        if is_grasping(self.data, "right"):
            self._grasp_count += 1
        else:
            self._grasp_count = max(0, self._grasp_count - 1)

        if self._grasp_count >= GRASP_HOLD_STEPS:
            self._attach_bottle()
            self.metrics["grasp_success"] = True
            self._set_state("CARRY")
        elif self._phase_step > 500:
            # Grasp failed — retry reach
            self._set_state("REACH")

        return ctrl

    def _carry(self, dt: float) -> np.ndarray:
        """Walk to shelf carrying bottle (arm in carry pose)."""
        pelvis = self.data.qpos[:3]
        dist   = np.linalg.norm(pelvis[:2] - SHELF_TARGET[:2])
        vx     = np.clip(dist * 0.4, 0.0, 0.6) if dist > 0.8 else 0.0

        dx, dy = SHELF_TARGET[0] - pelvis[0], SHELF_TARGET[1] - pelvis[1]
        turn   = np.arctan2(dx, dy) * 0.3

        ctrl = self.walk.step(dt, vx=vx, turn=turn)
        ctrl = retract_arm(ctrl, side="right")  # hold bottle at carry height

        if dist < 0.8:
            self._set_state("PLACE")
        return ctrl

    def _place(self, dt: float) -> np.ndarray:
        """Lower bottle onto shelf surface, then release."""
        ctrl = self.walk.step(dt, vx=0.0)

        # Lower arm to shelf height
        place_pos = SHELF_TARGET.copy()
        ctrl      = reach_toward(ctrl, self.data, place_pos, side="right")

        bottle_pos = get_bottle_pos(self.data)
        dist_to_shelf = np.linalg.norm(bottle_pos - SHELF_TARGET)

        if dist_to_shelf < 0.12 or self._phase_step > 400:
            self._detach_bottle()
            placed = dist_to_shelf < 0.15
            self.metrics["place_success"] = placed
            self.metrics["total_time"]    = time.time() - self.metrics["start_time"]
            self._set_state("DONE")

        return ctrl

    # ── Grasping helpers (weld/unweld via equality constraint) ────────────────

    def _door_jid_qpos_idx(self) -> int:
        """Return qpos index for the cabinet_door_hinge joint."""
        return int(self.model.jnt_qposadr[self._door_jid])

    def _attach_bottle(self):
        """Weld bottle to right hand via equality constraint."""
        hand_sid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "right_hand_site"
        )
        # Find equality constraint index (weld named "bottle_weld" if pre-defined)
        # Fallback: directly constrain body position via mocap (simpler approach)
        # We use a zero-mass mocap body trick: just freeze the bottle's freejoint
        # by copying its current pose and tracking the hand each step.
        self._grasped = True
        self._grasp_hand_site = hand_sid

    def _detach_bottle(self):
        self._grasped = False

    def apply_grasp_kinematics(self):
        """Call each step while grasped: move bottle to follow hand."""
        if not self._grasped:
            return
        try:
            hand_pos = self.data.site_xpos[self._grasp_hand_site].copy()
            # Set bottle freejoint position (qpos indices 7..13 for second freejoint)
            # Bottle freejoint starts after pelvis freejoint (7 dof) + 19 act joints
            bfj_start = self._bottle_qpos_start()
            self.data.qpos[bfj_start:bfj_start + 3] = hand_pos
            # Keep orientation upright
            self.data.qpos[bfj_start + 3] = 1.0
            self.data.qpos[bfj_start + 4:bfj_start + 7] = 0.0
            self.data.qvel[self._bottle_qvel_start():self._bottle_qvel_start() + 6] = 0.0
        except Exception:
            pass

    def _bottle_qpos_start(self) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_free")
        return int(self.model.jnt_qposadr[jid])

    def _bottle_qvel_start(self) -> int:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "bottle_free")
        return int(self.model.jnt_dofadr[jid])

    # ── Metrics summary ───────────────────────────────────────────────────────

    def summary(self) -> dict:
        m = self.metrics.copy()
        m["final_state"]     = self._state
        m["door_opened"]     = m["door_max_angle"] > DOOR_OPEN_ANGLE * 0.7
        m["grasp_success"]   = m.get("grasp_success", False)
        m["place_success"]   = m.get("place_success", False)
        m["total_time_s"]    = m.get("total_time", time.time() - m["start_time"])
        return m
