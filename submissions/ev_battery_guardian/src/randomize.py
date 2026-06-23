import json
import random
from pathlib import Path

import mujoco
import numpy as np


def seed_everything(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def sample_parameters(rng, config):
    hot_cell_idx = int(rng.integers(0, 6))
    cool_low, cool_high = config["cool_temperature_norm"]
    hot_low, hot_high = config["hot_temperature_norm"]
    noise = float(config.get("temperature_noise_norm", 0.0))
    temperatures = rng.uniform(cool_low, cool_high, size=6)
    temperatures += rng.uniform(-noise, noise, size=6)
    temperatures = np.clip(temperatures, 0.0, 0.69)
    temperatures[hot_cell_idx] = np.clip(rng.uniform(hot_low, hot_high), 0.71, 1.0)
    cell_jitter = rng.uniform(
        -config["cell_xy_jitter_m"], config["cell_xy_jitter_m"], size=(6, 2)
    )
    connector_jitter = rng.uniform(
        -config["connector_xy_jitter_m"], config["connector_xy_jitter_m"], size=2
    )
    return {
        "hot_cell_idx": hot_cell_idx,
        "temperatures_norm": [round(float(value), 6) for value in temperatures],
        "cell_xy_jitter_m": [[round(float(value), 6) for value in row] for row in cell_jitter],
        "connector_xy_jitter_m": [round(float(value), 6) for value in connector_jitter],
    }


def _joint_id(model, name):
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
        raise ValueError(f"Missing randomized joint: {name}")
    return joint_id


def apply_randomization(model, rng, config_path="configs/stress_tests.json"):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    realized = sample_parameters(rng, config)
    for index, jitter in enumerate(realized["cell_xy_jitter_m"]):
        joint_id = _joint_id(model, f"cell_{index}_joint")
        address = model.jnt_qposadr[joint_id]
        model.qpos0[address] += jitter[0]
        model.qpos0[address + 1] += jitter[1]
    connector_joint = _joint_id(model, "connector_joint")
    connector_address = model.jnt_qposadr[connector_joint]
    model.qpos0[connector_address] += realized["connector_xy_jitter_m"][0]
    model.qpos0[connector_address + 1] += realized["connector_xy_jitter_m"][1]
    return realized

