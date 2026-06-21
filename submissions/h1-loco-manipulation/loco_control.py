"""
Locomotion + whole-body controller for H1 humanoid.
Uses a simple finite-state walking pattern with PD actuation.
"""
import numpy as np


# ─── Joint index map (must match actuator order in h1_model.xml) ──────────────
ACTUATOR = {
    "torso": 0,
    "left_hip_yaw": 1,  "left_hip_roll": 2,  "left_hip_pitch": 3,
    "left_knee": 4,     "left_ankle_pitch": 5, "left_ankle_roll": 6,
    "right_hip_yaw": 7, "right_hip_roll": 8,  "right_hip_pitch": 9,
    "right_knee": 10,   "right_ankle_pitch": 11, "right_ankle_roll": 12,
    "left_shoulder_pitch": 13, "left_shoulder_roll": 14,
    "left_shoulder_yaw": 15,   "left_elbow": 16,
    "right_shoulder_pitch": 17, "right_shoulder_roll": 18,
    "right_shoulder_yaw": 19,   "right_elbow": 20,
}
N_ACT = 21

# ─── Standing pose ─────────────────────────────────────────────────────────────
STAND_POSE = np.zeros(N_ACT)
STAND_POSE[ACTUATOR["left_hip_pitch"]]    = -0.3
STAND_POSE[ACTUATOR["left_knee"]]         =  0.6
STAND_POSE[ACTUATOR["left_ankle_pitch"]]  = -0.3
STAND_POSE[ACTUATOR["right_hip_pitch"]]   = -0.3
STAND_POSE[ACTUATOR["right_knee"]]        =  0.6
STAND_POSE[ACTUATOR["right_ankle_pitch"]] = -0.3
# Arms at sides
STAND_POSE[ACTUATOR["left_shoulder_pitch"]]  =  0.4
STAND_POSE[ACTUATOR["right_shoulder_pitch"]] =  0.4


class WalkingController:
    """
    Simple sinusoidal CPG (Central Pattern Generator) walking controller.
    Generates periodic joint targets for bipedal locomotion.
    """

    def __init__(self, step_freq=1.2, step_height=0.08, step_length=0.15):
        self.step_freq = step_freq      # gait cycles per second
        self.step_height = step_height  # max foot lift height
        self.step_length = step_length  # max hip pitch amplitude
        self.phase = 0.0                # gait phase [0, 2π]

    def step(self, dt: float, vx: float = 0.0, vy: float = 0.0,
             turn: float = 0.0) -> np.ndarray:
        """
        Advance gait by dt seconds, return target joint positions.
        vx: forward velocity command [-1, 1]
        vy: lateral velocity command [-1, 1]
        turn: yaw rate command [-1, 1]
        """
        self.phase += 2.0 * np.pi * self.step_freq * dt
        phi = self.phase

        ctrl = STAND_POSE.copy()

        # Swing amplitude scales with commanded speed
        amp_pitch = self.step_length * abs(vx)
        amp_lat   = 0.04 * abs(vy)
        amp_turn  = 0.1  * abs(turn)

        # Left leg: phase φ, Right leg: phase φ+π
        l_hip_p =  amp_pitch * np.sin(phi)
        r_hip_p = -amp_pitch * np.sin(phi)
        l_knee  =  self.step_height * max(0.0, np.sin(phi))    * 2
        r_knee  =  self.step_height * max(0.0, -np.sin(phi))   * 2
        l_ank   = -l_hip_p * 0.5
        r_ank   = -r_hip_p * 0.5

        ctrl[ACTUATOR["left_hip_pitch"]]    = -0.3 + l_hip_p * np.sign(vx)
        ctrl[ACTUATOR["right_hip_pitch"]]   = -0.3 + r_hip_p * np.sign(vx)
        ctrl[ACTUATOR["left_knee"]]         =  0.6 + l_knee
        ctrl[ACTUATOR["right_knee"]]        =  0.6 + r_knee
        ctrl[ACTUATOR["left_ankle_pitch"]]  = -0.3 + l_ank
        ctrl[ACTUATOR["right_ankle_pitch"]] = -0.3 + r_ank

        # Lateral sway for balance
        sway = 0.06 * np.sin(phi)
        ctrl[ACTUATOR["left_hip_roll"]]  = -sway + amp_lat * np.sign(vy)
        ctrl[ACTUATOR["right_hip_roll"]] =  sway - amp_lat * np.sign(vy)

        # Torso counter-rotation (natural walking arm swing)
        ctrl[ACTUATOR["torso"]] = amp_turn * np.sin(phi) * np.sign(turn)

        # Arm swing opposite to legs
        arm_swing = 0.25 * abs(vx)
        ctrl[ACTUATOR["left_shoulder_pitch"]]  =  0.4 + arm_swing * np.sin(phi)
        ctrl[ACTUATOR["right_shoulder_pitch"]] =  0.4 - arm_swing * np.sin(phi)

        return ctrl

    def reset(self):
        self.phase = 0.0


class BalanceController:
    """
    Whole-body balance: keeps CoM over support polygon using ankle/hip strategy.
    Reads pelvis tilt from IMU and applies corrective joint targets.
    """

    def __init__(self, kp_pitch=0.8, kp_roll=0.6, kp_yaw=0.3):
        self.kp_pitch = kp_pitch
        self.kp_roll  = kp_roll
        self.kp_yaw   = kp_yaw

    def correct(self, ctrl: np.ndarray, euler_pelvis: np.ndarray) -> np.ndarray:
        """
        Apply corrective terms to ctrl based on pelvis euler angles [roll, pitch, yaw].
        Modifies ankle and hip targets in-place.
        """
        roll, pitch, _ = euler_pelvis

        # Ankle pitch strategy: fight forward/backward lean
        ankle_corr = -self.kp_pitch * pitch
        ctrl[ACTUATOR["left_ankle_pitch"]]  += ankle_corr
        ctrl[ACTUATOR["right_ankle_pitch"]] += ankle_corr

        # Hip roll strategy: fight lateral lean
        hip_corr = -self.kp_roll * roll
        ctrl[ACTUATOR["left_hip_roll"]]  += hip_corr
        ctrl[ACTUATOR["right_hip_roll"]] -= hip_corr

        return ctrl


def quat_to_euler(quat: np.ndarray) -> np.ndarray:
    """Convert MuJoCo quaternion [w, x, y, z] to euler [roll, pitch, yaw]."""
    w, x, y, z = quat
    roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw])


def get_pelvis_euler(data) -> np.ndarray:
    """Extract pelvis euler angles from MuJoCo data (freejoint qpos[3:7])."""
    quat = data.qpos[3:7]  # pelvis freejoint quaternion
    return quat_to_euler(quat)


def get_com_pos(model, data) -> np.ndarray:
    """Compute whole-body center of mass."""
    total_mass = sum(model.body_mass)
    if total_mass < 1e-6:
        return data.qpos[:3].copy()
    com = np.zeros(3)
    for i in range(model.nbody):
        com += model.body_mass[i] * data.xipos[i]
    return com / total_mass
