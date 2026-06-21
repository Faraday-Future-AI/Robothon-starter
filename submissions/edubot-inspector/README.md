# EduBot Inspector

**Autonomous Quadruped Robot for Post-Disaster School Safety Assessment**

> A MuJoCo simulation of a quadruped robot that autonomously navigates a disaster-struck school, detects hazards, scores room safety, and generates evacuation route recommendations — all from sensor data alone.

---

## The Problem

After earthquakes, floods, or explosions, school buildings become death traps. Structural damage, gas leaks, chemical spills, and fire make re-entry extremely dangerous. Human inspectors risk their lives entering unstable buildings with incomplete information. Current approaches are:

1. **Send humans in** — high risk, slow, subjective assessments
2. **Send drones** — can't navigate tight corridors, can't assess floor-level hazards
3. **Wait for structural engineers** — takes hours/days, students and teachers are trapped

**What if a robot could go in first?**

---

## The Solution

EduBot Inspector is a quadruped robot that autonomously:

1. **Enters the building** through the main entrance
2. **Navigates corridors and classrooms** using A* pathfinding on a waypoint graph
3. **Detects hazards** in real-time by classifying contact forces and material properties
4. **Avoids obstacles** and reroutes when blocked
5. **Scores room safety** on a 100-point scale
6. **Recommends evacuation routes** with primary/backup exits and shelter-in-place fallback
7. **Generates a complete disaster assessment report** with JSON data, text summary, and annotated route map

The entire pipeline runs autonomously — no human intervention required during the mission.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    EduBot Inspector Pipeline                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐ │
│  │  robot    │───▶│ sensors  │───▶│planner   │───▶│controller│ │
│  │  .xml     │    │  .py     │    │  .py     │    │  .py     │ │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘ │
│       │               │               │               │        │
│       ▼               ▼               ▼               ▼        │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐ │
│  │  scene    │    │ 46 sensor│    │ A* graph │    │ Gait     │ │
│  │  .xml     │    │ channels │    │ + hazard │    │ control  │ │
│  │ 201 geoms │    │ + contact│    │ weighting│    │ + tele-  │ │
│  │ 11 lights │    │ filtering│    │ + reroute│    │ metry    │ │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘ │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              report_generator.py                          │  │
│  │  ┌────────────┐ ┌────────────┐ ┌────────────────────┐   │  │
│  │  │   Hazard    │ │   Room     │ │    Evacuation      │   │  │
│  │  │   Scoring   │ │   Safety   │ │    Routes          │   │  │
│  │  │   Engine    │ │   Scoring  │ │    Recommender     │   │  │
│  │  └────────────┘ └────────────┘ └────────────────────┘   │  │
│  │  ┌────────────────────────────────────────────────────┐  │  │
│  │  │  Output: JSON + TXT + Annotated Route Map PNG      │  │  │
│  │  └────────────────────────────────────────────────────┘  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow

```
MuJoCo Physics Engine
    │
    ├──▶ mj_step() ──▶ Joint positions, velocities, IMU, rangefinder
    │
    ├──▶ mj_contact() ──▶ Contact detection, force sensing
    │
    ├──▶ mj_sensor() ──▶ 46 channels: joints, feet, gyro, accel, lidar, quaternion
    │
    ▼
Controller (20ms control loop)
    │
    ├──▶ Gait Generator ──▶ 16 motor targets (4 legs × 4 joints)
    │
    ├──▶ Navigation ──▶ Waypoint tracking, heading angle
    │
    ├──▶ Collision Check ──▶ Hazard/obstacle classification
    │
    ├──▶ Telemetry Logger ──▶ CSV (46 columns × N rows)
    │
    └──▶ Dashboard ──▶ Live matplotlib 2×2 subplots
         │
         ▼
    Report Generator
         │
         ├──▶ Hazard Scoring (per-hazard + building aggregate)
         ├──▶ Room Safety Scoring (100-point scale, 6 rooms)
         ├──▶ Inspection Completion (per-room breakdown)
         ├──▶ Evacuation Routes (primary/backup/shelter)
         │
         ▼
    Output: report.json + report.txt + route_map.png
```

---

## MuJoCo Features Used

| Category | Feature | Usage |
|----------|---------|-------|
| **Sensors** | `jointpos` | 16 channels — all joint positions |
| | `jointvel` | 16 channels — all joint velocities |
| | `force` | 4 channels — per-foot contact force (xyz) |
| | `gyro` | 1 channel — torso angular velocity |
| | `accelerometer` | 1 channel — torso linear acceleration |
| | `rangefinder` | 2 channels — forward + downward distance |
| | `framepos` | 4 channels — foot positions in world frame |
| | `framequat` | 1 channel — torso orientation quaternion |
| **Joints** | `freejoint` | Torso 6-DoF + 16 joint DoF = 23 total |
| **Actuators** | `position` | 16 PD position actuators with `ctrlrange` and `kv` gains |
| **Contact** | `pair` | 16 contact pairs: foot-ground (condim=4) + hazard filtering |
| **Tendon** | `tendon` | Spine compliance: length range 0.33–0.42m, stiffness 500 N/m |
| **Constraints** | `equality` | `weld` for torso-world initial lock |
| **Keyframe** | `keyframe` | Standing pose: z=0.37, knees at -0.85 rad |
| **Options** | `option` | timestep=0.002, iterations=50, tolerance=1e-8, cone=elliptic |
| **Size** | `size` | njmax=1000, nconmax=100 |
| **Textures** | 15 types | Concrete, brick, wood, metal, glass, ceramic, hazard stripe, water |
| **Materials** | 24 unique | Varying rgba, roughness, specular, emission, texrepeat |
| **Lights** | 11 sources | Sun (shadow), fill, 3 hallway, 4 classroom, 2 hazard/emergency |
| **Cameras** | 11 views | Top-down, hallway, classroom, storage, hazard, overview |
| **Geoms** | 201 total | box, sphere, cylinder, capsule, plane — furniture, walls, debris, hazards |
| **MJCF** | `default` | Reusable classes for geom/motor/sensor defaults |
| **Compiler** | `angle="radian"` | Radian joint angles, autolimits |

---

## Sensors

EduBot reads **46 sensor channels** every control step:

```python
# sensors.py — read_all() returns:
{
    'joints':   { 'FL_abduction_pos': 0.15, 'FL_rotation_pos': -0.02, ... },  # 16 channels
    'imu':      { 'gyro': [0.01, -0.03, 0.002], 'accelerometer': [0.1, -0.05, 9.81] },
    'feet':     { 'FL': pos=[x,y,z], contact=True, ... },                      # 4 feet
    'forces':   { 'FL': [Fx, Fy, Fz], ... },                                   # 4 forces
    'lidar':    { 'forward': 5.2, 'down': 1.5 },                               # 2 rangefinders
}
```

### Sensor Access Pattern (MuJoCo 3.x)

```python
# Correct MuJoCo 3.x API — NOT model.sensor_name2id()
sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
addr = model.sensor_adr[sid]
dim = model.sensor_dim[sid]
value = data.sensordata[addr:addr + dim].copy()  # Always slice, never index
```

---

## Navigation

### Waypoint Graph

The scene defines **20 waypoint sites** (`wp_*`) in MuJoCo:

| Waypoint | Position | Zone |
|----------|----------|------|
| `wp_entry` | [-12.5, 0] | Building entrance |
| `wp_hall_1..6` | [-9, 0] to [10, 0] | Corridor spine |
| `wp_hall_end` | [13, 0] | East end |
| `wp_c1_door/center/back` | [-8, -2] to [-11.5, -5.5] | Classroom 1 |
| `wp_c2_door/center/back` | [-8, 2] to [-11.5, 5.5] | Classroom 2 |
| `wp_c3_door/center/back` | [-2, -2] to [2, -5.5] | Classroom 3 |
| `wp_c4_door/center/back` | [-2, 2] to [2, 5.5] | Classroom 4 |

### A* Pathfinding

```
Graph: 20 nodes, 39 edges (MAX_EDGE_DIST = 5.0m)
Heuristic: Euclidean distance
Edge weighting: base_dist × (1 + severity × 3.0) near hazards
Blocked edges: midpoint-based filtering near collapsed exits
```

### Hazard-Aware Edge Weighting

```
Edge weight = base_distance × penalty_multiplier

penalty = 1.0 + severity × 3.0   (within HAZARD_RADIUS = 1.5m)
penalty = 1.0 + severity × 0.5   (within 3.0m)
penalty = 1.0                     (beyond 3.0m)
```

### Rerouting

When a hazard collision is detected:
1. Find nearest safe waypoint (outside hazard radius)
2. Replan A* from safe waypoint to goal
3. Cooldown: 2.0 seconds between reroutes
4. Accumulated blocked edges persist for mission duration

---

## Hazard Detection

### Classification Pipeline

```
mj_contact() → contact pairs
    │
    ├── Skip: foot + ground (normal walking)
    ├── Skip: foot + anything (foot contact)
    │
    ▼
classify_hazard(geom_name, model)
    │
    ├── Layer 1: Geom name keywords (highest priority)
    │   fire, chem, struct, water, gas, wire, exit, beam, debris...
    │
    ├── Layer 2: Material name lookup (fallback)
    │   hazard_fire, hazard_chem, hazard_struct, debris_concrete...
    │
    └── Return: {type, severity, geom, material}
```

### Hazard Types and Severities

| Type | Severity | Example Geoms | Color |
|------|----------|---------------|-------|
| `fire` | 3.0 | `hazard_fire_core`, `hazard_fire_spread` | Red |
| `chemical` | 2.5 | `hazard_chem_puddle`, `hazard_chem_container` | Green |
| `gas_leak` | 2.5 | `hazard_gas_valve`, `hazard_gas_zone` | Yellow |
| `structural` | 2.0 | `hazard_struct_beam`, `ceiling_fallen_*` | Orange |
| `electrical` | 2.0 | `hazard_wire_1`, `hazard_spark` | Magenta |
| `water_damage` | 1.5 | `hazard_water_pool_1`, `hazard_water_drip` | Blue |
| `rubble` | 1.0 | `debris_concrete_*`, `debris_brick_*` | Gray |
| `obstacle` | 0.5 | `c1_desk_*`, `shelf_fallen_*` | Brown |

### Hazard Site Markers (9 zones)

| Marker | Position | Zone | Description |
|--------|----------|------|-------------|
| `hz_fire` | [-1.5, 0.3] | Corridor | Active fire with heat glow |
| `hz_chem` | [1.5, -4.5] | Classroom 3 | Chemical spill, toxic puddle |
| `hz_struct` | [-10.5, -5.5] | Classroom 1 | Unstable ceiling, collapsed beam |
| `hz_water` | [-9.5, 5.0] | Classroom 2 | Flooding from burst pipe |
| `hz_gas` | [11.0, 0.0] | Storage | Gas leak risk |
| `hz_wire` | [4.5, 0.0] | Corridor | Fallen electrical wire |
| `hz_exit_a` | [-14.0, 0.0] | West | Blocked by collapsed beam |
| `hz_exit_b` | [14.0, 0.0] | East | Blocked by overturned cabinet |
| `hz_exit_c` | [-6.0, -6.5] | South | Blocked by rubble pile |

---

## Reporting System

### Hazard Scoring Engine

Each hazard receives a composite score:

```
hazard_score = severity × 10 × proximity_factor

proximity_factor = max(0.5, 1.0 - distance_to_nearest_exit / 30.0)
```

**Building Hazard Score** aggregates all individual scores:
- **CRITICAL**: total > 100
- **HIGH**: total > 60
- **MODERATE**: total > 30
- **LOW**: total ≤ 30

### Room Safety Scoring

Each room starts at 100 points with deductions:

| Deduction | Formula | Example |
|-----------|---------|---------|
| Hazard in room | `severity × 12` | Fire (3.0) → -36 points |
| Incomplete inspection | `(1 - coverage) × 5` | 50% inspected → -2.5 points |
| No waypoints | -10 flat | Storage room → -10 points |

**Safety Ratings**:
- **SAFE** (≥80): Green — room is habitable
- **CAUTION** (≥60): Orange — proceed with care
- **RESTRICTED** (≥40): Dark orange — structural concerns
- **UNSAFE** (<40): Red — do not enter

### Inspection Completion

```
Overall: 70% [PARTIAL]
├── Classroom 1:  66.7% [PARTIAL]     missed: wp_c1_back
├── Classroom 2: 100.0% [COMPLETE]
├── Classroom 3:  33.3% [MINIMAL]     missed: wp_c3_center, wp_c3_back
├── Classroom 4:   0.0% [NOT_INSPECTED]
├── Corridor:     75.0% [PARTIAL]     missed: wp_hall_6, wp_hall_end
└── Storage:       0.0% [NOT_ACCESSIBLE]
```

### Evacuation Route Recommendations

For each room, the system recommends:

1. **Primary Exit** — ranked by route_score (accessibility × 30 - distance × 2 - risk × 5)
2. **Backup Exit** — second-best option
3. **Shelter-in-Place** — viable if room rated SAFE or CAUTION

**Advisory Examples**:
- "All exits blocked. SHELTER IN PLACE in Classroom 4 (safety score: 95/100)."
- "EVACUATE via Exit B after clearing debris (~20 min). Backup: Exit A."
- "CRITICAL: All exits blocked, room unsafe. Priority: clear Exit B."

### Output Files

| File | Content | Size |
|------|---------|------|
| `report_*.json` | 7 sections: metadata, building, hazards, rooms, inspection, evacuation, navigation | ~15 KB |
| `report_*.txt` | Human-readable text report with all sections | ~7 KB |
| `route_map_*.png` | 4-panel visualization: route map, room safety bars, hazard breakdown, summary | ~250 KB |

---

## Metrics

### Sample Run Output

```
=== NAVIGATION ===
Path Length:        25.5m
Straight-line:      25.5m
Efficiency:         100.0%
Max Incline:        2.3 deg
Avg Foot Clearance: 0.045m

=== HAZARD ASSESSMENT ===
Building Hazard Score: 135.1 (CRITICAL)
Total Hazards:         6
Max Single Hazard:     22.5 (gas leak)
Avg Hazard Density:    15.0

=== ROOM SAFETY ===
Classroom 1 (SW):  62.3  CAUTION    (structural + rubble)
Classroom 2 (NW):  80.3  SAFE       (water damage)
Classroom 3 (SE):  66.7  CAUTION    (chemical spill)
Classroom 4 (NE):  96.7  SAFE       (minor debris)
Corridor:           8.8  UNSAFE     (fire + gas + electrical)
Storage Room (E):  90.0  SAFE       (inaccessible)

=== INSPECTION ===
Overall:  70% [PARTIAL]
Waypoints: 14/20 visited

=== EVACUATION ===
All exits blocked → shelter in place recommended
Fastest to clear: Exit B (East) ~20 min
```

---

## How To Run

### Prerequisites

- Python 3.10+
- MuJoCo 3.1.6
- NumPy ≥ 1.24
- Matplotlib ≥ 3.7

### Installation

```powershell
pip install -r requirements.txt
```

### Run Simulation

```powershell
python controller.py
```

The simulation runs for 60 seconds (or until Ctrl+C). On shutdown, it generates:

```
reports/
├── report_20260621_151917.json      # Structured data
├── report_20260621_151917.txt       # Human-readable text
└── route_map_20260621_151917.png    # Annotated visualization

logs/
└── telemetry_20260621_151917.csv    # 46-column telemetry data
```

### Run Individually

```python
# Test robot loading
import mujoco
model = mujoco.MjModel.from_xml_path('robot.xml')

# Test scene loading
model = mujoco.MjModel.from_xml_path('scene.xml')

# Test planner
from planner import Planner
planner = Planner()
planner.build_from_model(model)
planner.plan_path('wp_entry', 'wp_hall_end')

# Test report generation
from report_generator import generate_report
json_path, txt_path, png_path = generate_report(
    'logs/telemetry.csv', hazards_detected, waypoints_visited
)
```

---

## Future Work

### Short-Term (Hackathon Extensions)

| Feature | Description | MuJoCo Feature |
|---------|-------------|----------------|
| **MPC Walking Gait** | Replace PD control with Model Predictive Control for true locomotion | `mj_inverse`, custom cost functions |
| **Dynamic Obstacle Avoidance** | Detect and dodge moving debris using rangefinder temporal filtering | `rangefinder` time-series analysis |
| **Multi-Robot Coordination** | Deploy 2 robots with complementary coverage paths | Shared waypoint graph |
| **Audio Sensing** | Detect screams, gas hissing, fire crackling via simulated microphones | Custom sensor sites |

### Medium-Term (Production Extensions)

| Feature | Description |
|---------|-------------|
| **RL Walking Policy** | Train locomotion policy with PPO in Isaac Gym, deploy to MuJoCo |
| **Semantic Segmentation** | Camera-based scene understanding with pretrained models |
| **Structural Analysis** | Estimate building stability from IMU drift + contact patterns |
| **Real Hardware Bridge** | ROS2 integration for physical quadruped deployment |

### Long-Term (Research Directions)

| Feature | Description |
|---------|-------------|
| **Fleet Coordination** | Heterogeneous robot team (quadruped + drone + snake) |
| **Digital Twin** | Real-time MuJoCo simulation synced with physical robot sensors |
| **Predictive Hazard Modeling** | Forecast structural collapse timing from sensor trends |
| **Autonomous Triage** | Robot prioritizes rooms by probability of survivors |

---

## Why This Project Is Innovative

### 1. Full Autonomy Stack

Unlike demos that show individual capabilities, EduBot integrates **the entire pipeline** from sensor input to actionable report — no human in the loop:

```
Physics → Sensors → Perception → Planning → Control → Reporting
```

### 2. Hazard-Aware Navigation

Standard A* treats all edges equally. EduBot's planner **penalizes edges near hazards** using a severity-weighted cost function, naturally routing the robot through safer corridors:

```
edge_cost = base_distance × (1 + hazard_severity × 3.0)
```

This means the robot **self-organizes** its exploration path to minimize risk while maximizing coverage.

### 3. Structured Disaster Assessment

The report system goes beyond "found hazard at (x,y)". It produces **actionable intelligence**:

- **Hazard scoring** — quantifies risk per location and building-wide
- **Room safety ratings** — enables triage decisions (which rooms to search first)
- **Evacuation recommendations** — tells first responders exactly what to do
- **Inspection completion** — identifies blind spots for follow-up missions

### 4. MuJoCo Feature Density

With **201 geoms, 15 textures, 24 materials, 11 lights, 11 cameras, 46 sensors, and 16 contact pairs**, this project pushes MuJoCo's feature set harder than typical hackathon demos. Every sensor type is used. Every contact is classified. Every hazard is scored.

### 5. Reproducibility

The entire system runs from `python controller.py` with zero configuration. The MJCF files are hand-written (no external tools). The report generates automatically. Any judge can run it and get the same result.

---

## Project Structure

```
hacktown/
├── robot.xml              # Quadruped MJCF (22 bodies, 16 motors, 46 sensors)
├── scene.xml              # School environment (201 geoms, 11 lights, 20 waypoints)
├── controller.py          # Main loop (gait, telemetry, dashboard, graceful shutdown)
├── planner.py             # A* pathfinding + hazard-aware rerouting
├── sensors.py             # Sensor read functions (46 channels)
├── report_generator.py    # Disaster assessment report (JSON + TXT + PNG)
├── requirements.txt       # mujoco==3.1.6, numpy>=1.24, matplotlib>=3.7
├── README.md              # This file
└── AGENTS.md              # Agent guide with MuJoCo 3.x gotchas
```

---

## License

MIT

---

**Built for HackTown 2026** — Because when disaster strikes, every second counts, and every robot counts.
