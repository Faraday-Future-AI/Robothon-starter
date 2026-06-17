import mujoco

model = mujoco.MjModel.from_xml_path(
    "assets/Aegis/urdf/Aegis_mujoco.urdf"
)

print("Loaded successfully")
print("Bodies:", model.nbody)
print("Joints:", model.njnt)
print("Actuators:", model.nu)

print("\n=== JOINTS ===")
for i in range(model.njnt):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        i
    )
    print(i, name)

print("\n=== ACTUATORS ===")
for i in range(model.nu):
    name = mujoco.mj_id2name(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        i
    )
    print(i, name)