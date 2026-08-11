"""Episode definition: randomisation, stage tracking, and scoring.

One episode is one intervention: unlock the faulty receptacle's bolt, extract the
corroded connector, and seat the replacement plug in the socket it vacated.

The scoring rules live here and nowhere else, and they are deliberately blunt so
that the three control modes are judged identically:

  stage 1  unlocked    that connector's bolt pushed clear of its flange
  stage 2  extracted   the FAULTY connector pulled past 75 mm
  stage 3  seated      the plug in the vacated bore, aligned, and released
  success  all three, with no damage event and no wrong part extracted

`wrong_part` is a first-class failure, not a deduction: pulling a healthy
connector out of a live subsea panel is the expensive mistake this whole task is
about, and a mode that succeeds by trying all three sockets has not succeeded.

Nothing in here is visible to a controller. Modes read the world through
sensors and, for the human side, through the rendered camera.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import mujoco
import numpy as np

from .control import ArmController, ImpedanceGains
from .hydro import Hydrodynamics, Water
from .kinematics import ArmIK
from .model import SLOTS, Scene
from .skills import SPARE_PORT_Y, SPARE_PORT_Z
from .station import StationKeeper

#: Arm posture that puts the tool on station in front of the panel, solved by
#: tools/find_home.py rather than hand-tuned.
HOME_ARM_Q = np.array([-0.2356, 0.6945, -2.1615, 0.2368, 1.4699, -0.0243])
HOME_TCP = np.array([0.60, -0.05, 0.66])


@dataclass
class EpisodeConfig:
    """Everything randomised per episode. Same distribution for every mode."""

    seed: int = 0
    #: Which connector is actually corroded.
    faulty: str = "a"
    #: A second connector carrying mineral staining that reads like corrosion but
    #: is not the fault. Present about half the time. This is what makes the
    #: image-only decision genuinely ambiguous instead of merely dim.
    decoy: str | None = None
    #: ONE-WAY communication delay (s). Round trip is twice this.
    latency: float = 1.0
    #: Mean current speed (m/s) and heading in the horizontal plane (rad).
    current_speed: float = 0.12
    current_heading: float = np.pi / 2
    surge: float = 0.05
    #: 1.0 = clear water, 0.0 = cannot see the corrosion cue at all. Drives the
    #: autonomy's perception noise and the operator model's read of the cue.
    visibility: float = 0.8
    #: Connector stiction (N) — how hard the extraction actually is.
    stiction: float = 14.0
    #: Initial vehicle offset from nominal station (m) and yaw error (rad).
    rov_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rov_yaw: float = 0.0
    #: Episode wall-clock budget (s).
    time_limit: float = 240.0

    @staticmethod
    def sample(seed: int) -> "EpisodeConfig":
        rng = np.random.default_rng(seed)
        heading = rng.uniform(-np.pi, np.pi)
        faulty = str(rng.choice(SLOTS))
        others = [s for s in SLOTS if s != faulty]
        decoy = str(rng.choice(others)) if rng.random() < 0.5 else None
        return EpisodeConfig(
            seed=seed,
            faulty=faulty,
            decoy=decoy,
            latency=float(rng.uniform(0.6, 1.5)),
            current_speed=float(rng.uniform(0.05, 0.25)),
            current_heading=heading,
            surge=float(rng.uniform(0.02, 0.09)),
            visibility=float(rng.uniform(0.35, 1.0)),
            stiction=float(rng.uniform(11.0, 17.0)),
            rov_offset=rng.uniform(-0.03, 0.03, size=3),
            rov_yaw=float(rng.uniform(-0.05, 0.05)),
        )


@dataclass
class Metrics:
    """What every mode is judged on."""

    seed: int = 0
    mode: str = ""
    faulty: str = ""
    decoy: str = ""
    chose: str = ""
    latency: float = 0.0
    success: bool = False
    unlocked: bool = False
    extracted: bool = False
    seated: bool = False
    wrong_part: bool = False
    #: The autonomy declined to act because the evidence was ambiguous and there
    #: was nobody to ask. A failed mission, but a safe one — tracked separately
    #: because lumping it in with crashes would hide the actual behaviour.
    abstained: bool = False
    damage_events: int = 0
    peak_hardware_force: float = 0.0
    peak_wrist_force: float = 0.0
    duration: float = 0.0
    timed_out: bool = False
    interventions: int = 0
    queries: int = 0
    #: Seconds the autonomy spent parked waiting for a human answer.
    waiting: float = 0.0
    #: Fraction of steps where the commanded wrench was clamped or yielding.
    force_limited_fraction: float = 0.0
    station_error_mean: float = 0.0

    def as_row(self) -> dict:
        return asdict(self)


class Episode:
    """One run of the intervention, independent of who is driving it."""

    def __init__(self, scene: Scene | None = None, config: EpisodeConfig | None = None):
        self.scene = scene or Scene()
        self.config = config or EpisodeConfig()
        self.water = Water()
        self.hydro = Hydrodynamics(self.scene, self.water)
        self.arm = ArmController(self.scene, ImpedanceGains(), hydro=self.hydro)
        self.station = StationKeeper(self.scene)
        self.ik = ArmIK(self.scene)
        self.metrics = Metrics()
        #: Optional per-step callback, used by the recorder. Filming has to hang
        #: off the real stepping loop rather than a separate playback path, or the
        #: video stops being evidence of anything.
        self.observer = None
        self._damage_latched = False
        self._limited_steps = 0
        self._steps = 0
        self._station_error_sum = 0.0

    # --------------------------------------------------------------- lifecycle

    def reset(self, config: EpisodeConfig | None = None) -> None:
        if config is not None:
            self.config = config
        cfg = self.config
        s = self.scene
        m, d = s.model, s.data

        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[s.arm_qadr] = HOME_ARM_Q
        d.qpos[s.rov_qadr : s.rov_qadr + 3] += cfg.rov_offset
        quat = np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, np.array([0.0, 0.0, 1.0]), cfg.rov_yaw)
        d.qpos[s.rov_qadr + 3 : s.rov_qadr + 7] = quat

        # Which connector is corroded is a MATERIAL swap, so the cue exists only
        # in the rendered image — the autonomy has to actually look at it.
        for slot in SLOTS:
            if slot == cfg.faulty:
                m.geom_matid[s.band_geom[slot]] = s.mat_corrosion
            elif slot == cfg.decoy:
                m.geom_matid[s.band_geom[slot]] = s.mat_stain
            else:
                m.geom_matid[s.band_geom[slot]] = s.mat_conn

        # Visibility is implemented as the fog distance, so "murky" degrades what
        # the camera can actually resolve rather than being a number multiplied
        # into somebody's error rate. fogstart/fogend are multiples of
        # stat.extent (1.83 m), and the work face sits ~0.7 m from the camera.
        m.vis.map.fogstart = 0.10 + 0.25 * cfg.visibility
        m.vis.map.fogend = 0.25 + 1.15 * cfg.visibility
        # Stiction is per-episode and identical across modes.
        for slot in SLOTS:
            dof = m.jnt_dofadr[m.joint(f"conn_{slot}_slide").id]
            m.dof_frictionloss[dof] = cfg.stiction

        self.water.current = cfg.current_speed * np.array(
            [np.cos(cfg.current_heading), np.sin(cfg.current_heading), 0.0]
        )
        self.water.surge = cfg.surge
        self.water.surge_phase = float(
            np.random.default_rng(cfg.seed + 7).uniform(0, 2 * np.pi)
        )

        mujoco.mj_forward(m, d)
        self.station.capture()
        self.arm.relax_yield()
        self.arm.tare()

        self.metrics = Metrics(
            seed=cfg.seed,
            faulty=cfg.faulty,
            decoy=cfg.decoy or "",
            latency=cfg.latency,
        )
        self._damage_latched = False
        self._limited_steps = 0
        self._steps = 0
        self._station_error_sum = 0.0

    def step(self) -> None:
        """Advance one physics step, applying water and station keeping."""
        self.hydro.apply()
        self.station.command()
        mujoco.mj_step(self.scene.model, self.scene.data)
        self._observe()
        if self.observer is not None:
            self.observer()

    # ----------------------------------------------------------------- scoring

    def _observe(self) -> None:
        s, cfg, mt = self.scene, self.config, self.metrics
        self._steps += 1

        force = s.contact_force_on_hardware()
        mt.peak_hardware_force = max(mt.peak_hardware_force, force)
        mt.peak_wrist_force = max(mt.peak_wrist_force, self.arm.contact_magnitude)

        # Damage is latched per excursion so one long press is one event, not
        # one per timestep.
        if force > s.limits.damage_force:
            if not self._damage_latched:
                mt.damage_events += 1
                self._damage_latched = True
        elif force < 0.7 * s.limits.damage_force:
            self._damage_latched = False

        if self.arm.last_clamped or self.arm.last_yielding:
            self._limited_steps += 1
        self._station_error_sum += self.station.position_error

        if s.bolt_travel(cfg.faulty) > 0.064:
            mt.unlocked = True
        if s.conn_travel(cfg.faulty) > s.limits.extracted:
            mt.extracted = True
        for slot in SLOTS:
            if slot != cfg.faulty and s.conn_travel(slot) > 0.02:
                mt.wrong_part = True

        mt.seated = self.plug_seated()
        mt.duration = float(s.data.time)
        # Set here, not lazily inside `done`: skill runners test the flag directly
        # and would otherwise never see it.
        if mt.duration > cfg.time_limit:
            mt.timed_out = True
        mt.success = bool(
            mt.extracted and mt.seated and not mt.wrong_part and mt.damage_events == 0
        )
        mt.force_limited_fraction = self._limited_steps / max(self._steps, 1)
        mt.station_error_mean = self._station_error_sum / max(self._steps, 1)

    def plug_seated_geometry(self) -> bool:
        """Seating test WITHOUT the release requirement.

        The push loop needs to know it has arrived while the plug is still in the
        jaws; `plug_seated` additionally requires the gripper to have let go, which
        is the right test for scoring and the wrong one for deciding to stop
        pushing.
        """
        return self._seated_pose()

    def plug_seated(self) -> bool:
        """Plug in the SPARE PORT, axially aligned, and released.

        Not the emptied socket: an extracted connector stays on its prismatic
        guide 130 mm proud of the panel, blocking its own bore, so the panel
        carries a parking receptacle for the replacement.
        """
        if not self._seated_pose():
            return False
        # Released: fingers no longer loaded.
        return bool(np.max(self.scene.touch) < 1.0)

    def _seated_pose(self) -> bool:
        s = self.scene
        tip = s.to_panel_frame(s.spare_tip)
        target_y, target_z = SPARE_PORT_Y, SPARE_PORT_Z
        if tip[0] < s.limits.seated_x:
            return False
        if abs(tip[1] - target_y) > 0.012 or abs(tip[2] - target_z) > 0.012:
            return False
        axis = s.spare_axis
        panel_mat = s.data.xmat[s.panel_body].reshape(3, 3)
        return float(np.arccos(np.clip(axis @ panel_mat[:, 0], -1, 1))) <= s.limits.seated_align

    @property
    def done(self) -> bool:
        mt = self.metrics
        if mt.success:
            return True
        if mt.wrong_part or mt.damage_events > 0:
            return True
        if self.scene.data.time > self.config.time_limit:
            mt.timed_out = True
            return True
        return False
