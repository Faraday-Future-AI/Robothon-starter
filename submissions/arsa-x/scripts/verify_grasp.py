"""End-to-end verification: run ONLY the grasp_needle skill through the real
SkillExecutor + FailureMonitor with scene.step(5) substeps, exactly as the
autonomous/video modes do.  Reports grip strength and needle lift.

Run from the submission root:  python scripts/verify_grasp.py
(headless rendering needs MUJOCO_GL=egl)."""
import os, sys, numpy as np, mujoco
import imageio.v2 as imageio

# Allow running from anywhere by adding the submission root to sys.path.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.chdir(_ROOT)
from src.env.scene import SurgicalScene
from src.agent.planner import SurgicalPlanner
from src.agent.monitor import FailureMonitor
from src.agent.executor import SkillExecutor

os.makedirs("outputs", exist_ok=True)
scene = SurgicalScene()
m, d = scene.model, scene.data
needle_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "needle")

# settle
for _ in range(400):
    scene.step(1)
z0 = float(d.xpos[needle_bid][2])

planner = SurgicalPlanner()
planner._plan = [("grasp_needle", {})]
planner._current_step = 0
monitor = FailureMonitor(m, d)
ex = SkillExecutor(m, d, planner, monitor)
ex.start()

def grip():
    f6 = np.zeros(6); t = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
        if "needle" not in g1 and "needle" not in g2: continue
        other = g2 if "needle" in g1 else g1
        if any(k in other for k in ("stand","socket","table","tissue","needle")): continue
        mujoco.mj_contactForce(m, d, i, f6); t += abs(f6[0])
    return t

step = 0
last_phase = ""
while ex.is_running and step < 1500:
    res = ex.tick(0.01)
    scene.step(5)
    step += 1
    if res is not None:
        print(f"[{step}] RESULT {res.status.name}: {res.message}")
    sk = ex._current_skill
    if sk is not None and getattr(sk, "_phase", "") != last_phase:
        last_phase = sk._phase
        print(f"[{step}] phase -> {last_phase}  needle_z={d.xpos[needle_bid][2]:.3f} grip={grip():.2f}")

eq_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, "needle_grasp_weld")
welded = int(d.eq_active[eq_id]) if eq_id >= 0 else -1
print(f"\nRESULT: lift={ (d.xpos[needle_bid][2]-z0)*1000:+.1f}mm  weld_active={welded}  steps={step}")

# render final
r = mujoco.Renderer(m, height=700, width=900)
look = d.xpos[needle_bid].copy(); look[2] += 0.02
for az, el, s in [(35, -10, "a"), (120, -20, "b")]:
    cam = mujoco.MjvCamera(); cam.lookat[:] = look
    cam.distance = 0.3; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, cam); imageio.imwrite(f"outputs/pipeline_grasp_{s}.png", r.render())
r.close()
