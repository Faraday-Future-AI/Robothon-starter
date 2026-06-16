# 🧧 Aegis New-Year Dance · 机器狗拜年

A festive MuJoCo showcase: the **Aegis** quadruped robot rears up onto its hind
legs and performs a Chinese New-Year **bai-nian (拜年)** greeting — it cups its
front paws together and bows rhythmically (抱拳作揖) while the hind legs bounce
and sway to a beat, then waves its paws in a finale before settling back down.

机器狗用**后腿站立**,前腿在胸前**抱拳作揖拜年**,后腿同时打节奏蹦跳摇摆,最后挥爪谢幕、落回四足。

| | |
|---|---|
| **Robot platform** | Aegis quadruped (packaged URDF + STL meshes, `assets/Aegis/`) |
| **Task goal** | Rear-up balance pose + expressive hind-leg dance + cupped-paw New-Year bow |
| **Demo video** | [`output/aegis_newyear_dance.mp4`](output/aegis_newyear_dance.mp4) |
| **Trajectory log** | [`output/aegis_newyear_trajectory.json`](output/aegis_newyear_trajectory.json) |

---

## 🎬 What the demo shows · 演示内容

The 13-second clip runs through four choreographed phases:

1. **Stand up (0–2.5 s)** — from a neutral quadruped stance the body pitches up
   ~64° onto the hind legs.
2. **Bai-nian bow (2.5–9 s)** — both front paws are drawn to the centerline and
   bob up and down in unison (the cupped-fist 作揖 gesture), while the hind legs
   bounce and the body sways left–right.
3. **Dance finale (9–11.5 s)** — bigger hind-leg bounce, wider body sway, and the
   front paws wave out to the sides.
4. **Settle (11.5–13 s)** — the robot lowers gracefully back to all fours.

The camera slowly orbits so the rear-up silhouette reads from several angles.

---

## ⚙️ Technical approach · 技术方案

- **Engine:** MuJoCo 3.x, loading the starter pack's `assets/Aegis/` URDF with its
  STL meshes (the standard SolidWorks→MuJoCo mesh-path fix-up is applied
  automatically on first run).
- **Kinematic choreography:** every frame writes joint angles and the free-base
  pose directly into `data.qpos`, then calls `mj_forward`. This makes the dance
  **fully deterministic and bit-for-bit reproducible** — the same command always
  produces the same video and trajectory.
- **Rear-up pose:** the floating base is pitched about the +Y axis; front
  (`FL/FR`) and rear (`RR/RL`) leg joints are interpolated from the quadruped
  stance into a standing posture. Joint targets are clipped to each joint's URDF
  limits before being applied.
- **Auto ground-clamp:** after each pose is built, the lowest visual geometry is
  measured and the base is shifted in Z so the supporting hind feet always rest
  on the floor — no manual height tuning per frame, no foot-through-floor.
- **Motion primitives:** smoothstep ramps for phase blending, sinusoidal
  oscillators for the bounce / sway / bow / wave, and quaternion composition for
  the combined pitch-and-yaw body sway.
- **Festive scene:** a red-and-gold circular stage carpet and two hanging
  lanterns are added procedurally to the world body; the robot is recoloured red
  (body) / gold (hips & feet) for the holiday theme.

---

## ✨ Core features · 核心功能

- Stable rear-up (hind-leg standing) balance pose for a quadruped.
- Expressive, beat-driven hind-leg dance (bounce + sway).
- Recognizable Chinese New-Year cupped-paw bow (拜年作揖) with both front legs.
- Procedural festive stage (red carpet, gold ring, lanterns) built in code.
- Deterministic output: video **and** a per-frame trajectory JSON for inspection.

## 🌟 Highlights · 亮点

- Turns a patrol-oriented quadruped into a culturally-themed performance robot.
- Every joint target respects the URDF joint limits; the ground clamp guarantees
  physically-plausible foot contact throughout.
- Single self-contained script — no dependencies beyond `requirements.txt`.

## ⚠️ Current limitations · 当前局限

- Motion is **kinematic** (pose-driven), not torque-controlled, so it does not
  demonstrate closed-loop balance — the standing pose is choreographed, not
  stabilized by a controller.
- No contact-force or actuator dynamics are simulated during the dance.

## 🚀 Future improvements · 未来改进

- Replace the kinematic playback with a PD / MPC controller and `mj_step` physics
  so the rear-up balance is genuinely stabilized.
- Add a simple beat track and sync the bounce frequency to the music.
- Parameterize the choreography (tempo, bow count) via CLI flags.

---

## ▶️ How to run · 如何运行

From the repository root:

```bash
# 1. install dependencies (once)
python3 -m pip install -r requirements.txt

# 2. generate the video + trajectory
python submissions/aegis_newyear_dance/run_dance.py
```

Optional flags:

```bash
python submissions/aegis_newyear_dance/run_dance.py \
    --duration 13 --fps 30 --width 1280 --height 720
```

Outputs are written to `submissions/aegis_newyear_dance/output/`:

| File | Description |
|------|-------------|
| `aegis_newyear_dance.mp4` | The showcase video (this is the demo video). |
| `aegis_newyear_trajectory.json` | Project metadata + per-frame base pose / pitch trace. |

The run is deterministic, so re-running reproduces the submitted video exactly.
