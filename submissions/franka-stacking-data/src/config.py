"""
Central, single-source-of-truth constants for the franka-stacking-data pipeline.

Values below marked "confirmed" were read directly off the compiled MuJoCo
model in scripts/verify_panda_load.py, not assumed. Re-run that script if the
vendored MJCF is ever updated, and update these values to match.
"""

# --- Confirmed from vendor/mujoco_menagerie/franka_emika_panda/{scene,panda}.xml ---
# Neither file sets an explicit <option timestep="...">, so this is MuJoCo's
# compiled default -- confirmed live via model.opt.timestep, not assumed.
SIM_TIMESTEP = 0.002          # seconds/step
NUM_ARM_JOINTS = 7
NUM_GRIPPER_ACTUATORS = 1     # single tendon-coupled actuator drives both fingers
EXPECTED_NQ = 9               # 7 arm joints + 2 finger joints
EXPECTED_NU = 8                # 7 arm actuators + 1 gripper tendon actuator
GRIPPER_CTRL_OPEN = 255.0     # ctrlrange 0-255 maps to 0-0.04m per finger; confirmed empirically: ctrl=255 -> qpos~0.04 (open)
GRIPPER_CTRL_CLOSED = 0.0     # confirmed empirically: ctrl=0 -> qpos~0 (closed)
HAND_TO_GRASP_Z_OFFSET = 0.103  # measured directly via data.geom_xpos: hand body origin to fingertip-pad center, along the approach axis

# --- Derived (Sec 3.5): settling window = 1.5s of sim time after release ---
SETTLING_WINDOW_SECONDS = 1.5
SETTLING_STEPS = round(SETTLING_WINDOW_SECONDS / SIM_TIMESTEP)  # = 750

# --- Task spec (Sec 3.2 / 3.4) ---
NUM_BLOCKS = 3
FRICTION_PRESETS = ("normal", "low")

# --- Outcome taxonomy (Sec 3.5), fixed order, exactly one label per episode ---
OUTCOME_LABELS = (
    "grasp_failure",
    "drop_in_transit",
    "misplacement",
    "immediate_collapse",
    "delayed_collapse",
    "success",
)

# --- Paths ---
import os
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SUBMISSION_ROOT = os.path.dirname(_THIS_DIR)
PANDA_SCENE_XML = os.path.join(
    SUBMISSION_ROOT, "vendor", "mujoco_menagerie", "franka_emika_panda", "scene.xml"
)
