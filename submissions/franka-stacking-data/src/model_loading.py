"""
Model loading helper.

`panda.xml`'s own <compiler meshdir="assets"/> does not carry over correctly
when the file is pulled in via <include> from a directory other than its
own (confirmed empirically: mesh lookups end up missing the "assets/"
prefix). Rather than fight MJCF's cross-directory include/meshdir
resolution, we hand MuJoCo the vendored mesh/texture files directly as an
in-memory asset dictionary (MuJoCo's documented `assets=` VFS mechanism),
which is resolved by filename and is unaffected by include-path quirks.
"""
import os
import mujoco

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SUBMISSION_ROOT = os.path.dirname(_THIS_DIR)
PANDA_ASSETS_DIR = os.path.join(
    SUBMISSION_ROOT, "vendor", "mujoco_menagerie", "franka_emika_panda", "assets"
)


def _load_panda_assets():
    assets = {}
    for fname in os.listdir(PANDA_ASSETS_DIR):
        with open(os.path.join(PANDA_ASSETS_DIR, fname), "rb") as f:
            assets[fname] = f.read()
    return assets


def load_model(xml_path):
    """Load an MJCF file that includes the vendored panda.xml, working
    around the cross-directory meshdir issue. Returns (model, data)."""
    assets = _load_panda_assets()
    model = mujoco.MjModel.from_xml_path(xml_path, assets=assets)
    data = mujoco.MjData(model)
    _stiffen_gripper(model)
    return model, data


GRIPPER_ACTUATOR_ID = 7
GRIPPER_KP_SCALE = 4.0
GRIPPER_KD_SCALE = 2.0


def _stiffen_gripper(model):
    """Boost the gripper actuator's position gain (kp) and damping (kd) at
    runtime, keeping the ctrl->target-position mapping unchanged. Found,
    empirically, that the vendored default (kp=100) let blocks near the
    upper end of our randomized size range slowly slip out of the grip
    under their own weight over ~1s of holding, even at high friction;
    this does not touch the vendored panda.xml file itself, only the
    compiled model's runtime actuator parameters."""
    model.actuator_gainprm[GRIPPER_ACTUATOR_ID][0] *= GRIPPER_KP_SCALE
    model.actuator_biasprm[GRIPPER_ACTUATOR_ID][1] *= GRIPPER_KP_SCALE
    model.actuator_biasprm[GRIPPER_ACTUATOR_ID][2] *= GRIPPER_KD_SCALE


BLOCK_NAMES = ("block1", "block2", "block3")


def reset_scene(model, data, block_positions=None):
    """Reset the arm to its 'home' keyframe and place each block at a
    known pose.

    IMPORTANT: the vendored 'home' keyframe was authored for the 9-dof
    Panda alone. mj_resetDataKeyframe on our combined (30-dof) model only
    fills the first 9 qpos entries from the keyframe; the remaining block
    freejoint qpos entries are left at zero, NOT at each body's declared
    <body pos="...">. Confirmed empirically -- without this fix, blocks
    silently reset to the world origin instead of the table. So we set
    each block's freejoint qpos explicitly after the keyframe reset.

    block_positions: optional dict {block_name: (x, y, z)} overriding the
    XML-declared position -- this is the hook Phase 3 randomization will
    use; when None, each block goes to its declared <body pos="...">.
    """
    home_id = None
    for i in range(model.nkey):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, i) == "home":
            home_id = i
            break
    if home_id is not None:
        mujoco.mj_resetDataKeyframe(model, data, home_id)
    else:
        mujoco.mj_resetData(model, data)

    for bname in BLOCK_NAMES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        jid = model.body_jntadr[bid]
        qadr = model.jnt_qposadr[jid]
        if block_positions is not None and bname in block_positions:
            pos = block_positions[bname]
        else:
            pos = model.body_pos[bid]
        data.qpos[qadr:qadr + 3] = pos
        data.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]  # identity quaternion
        data.qvel[model.jnt_dofadr[jid]:model.jnt_dofadr[jid] + 6] = 0

    mujoco.mj_forward(model, data)
