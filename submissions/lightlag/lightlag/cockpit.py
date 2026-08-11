"""The surface cockpit: drive the delayed link yourself, in a browser.

The results table argues that the human belongs on the semantic decision and
nowhere near the force loop. This lets you feel it instead of reading it: the
vehicle surveys the panel, and when the evidence does not identify the faulty
connector it asks *you* — over the same delayed link the eval uses, with the
round trip counted down on screen.

Deliberately built on `http.server` and polling rather than WebSockets. It adds
no dependency beyond what the rest of the project already needs, which matters
more here than shaving 50 ms off a UI that exists to demonstrate seconds of lag.

Threading: MuJoCo's renderer binds its GL context to the thread that CREATES it,
so the renderer is built inside the worker and never touched from anywhere else.
Getting this wrong does not raise — the first render simply blocks forever and
the simulation clock sits at zero while the UI cheerfully reports "surveying".
Hence one persistent worker: restarts queue a new run onto the same thread
rather than spawning one, so the renderer is created exactly once.
"""

from __future__ import annotations

import io
import json
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .autonomy import CONFIDENCE_THRESHOLD, Autonomy
from .link import Link
from .render import SceneRenderer
from .skills import run
from .task import Episode, EpisodeConfig

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cockpit_static")


class Session:
    """One live intervention, driven by a human at the surface."""

    #: Simulation seconds per wall-clock second. 1.0 makes the delay feel real,
    #: which is the entire point of the exercise.
    SPEED = 1.0
    #: Camera frames pushed to the browser per second.
    STREAM_FPS = 15

    def __init__(self, seed: int = 15, latency: float | None = None):
        self.lock = threading.Lock()
        self.episode = Episode()
        self.config = EpisodeConfig.sample(seed)
        if latency is not None:
            self.config.latency = float(latency)
        self.link = Link(self.config.latency)
        # Built inside the worker; see the module docstring.
        self.renderer: SceneRenderer | None = None
        self.autonomy: Autonomy | None = None

        self.frame_jpeg: bytes = b""
        self.pilot_frame_jpeg: bytes = b""
        self.query: dict | None = None
        self.answer: str | None = None
        self.answer_at: float | None = None
        self.caption = "standing by"
        self.finished = False
        self.result: dict | None = None
        self.camera = "demo"
        self._last_render = 0.0
        self._wall_start = 0.0
        self._requests: queue.Queue = queue.Queue()
        self._abort = threading.Event()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ public

    def start(self, seed: int | None = None, latency: float | None = None) -> None:
        """(Re)start the run. Safe to call while one is in flight."""
        config = self.config if seed is None else EpisodeConfig.sample(int(seed))
        if latency is not None:
            config.latency = float(latency)
        with self.lock:
            self.caption = "descending to the panel"
            self.query = None
            self.answer = None
            self.answer_at = None
            self.finished = False
            self.result = None
        self._abort.set()
        self._requests.put(config)

    def _loop(self) -> None:
        """The one thread that owns the simulation and the GL context."""
        self.renderer = SceneRenderer(self.episode.scene, 640, 360)
        self.autonomy = Autonomy(self.episode, self.renderer, np.random.default_rng(0))
        while True:
            config = self._requests.get()
            # Drain any queued restarts so only the newest request runs.
            while not self._requests.empty():
                config = self._requests.get()
            self._abort.clear()
            self.config = config
            self.link = Link(config.latency)
            self.autonomy.rng = np.random.default_rng(config.seed)
            try:
                self._run()
            except _Aborted:
                continue
            except Exception as exc:  # keep the UI alive and say what happened
                with self.lock:
                    self.caption = f"run aborted: {exc}"

    def submit_answer(self, slot: str) -> None:
        """The pilot names a connector. Travels down the link like any command."""
        with self.lock:
            if self.query is None or self.answer is not None:
                return
            self.answer = slot
            self.answer_at = float(self.episode.scene.data.time) + self.link.round_trip

    def snapshot(self) -> dict:
        with self.lock:
            ep, s = self.episode, self.episode.scene
            arm, station = ep.arm, ep.station
            mt = ep.metrics
            return {
                "t": round(float(s.data.time), 2),
                "latency": round(self.config.latency, 2),
                "round_trip": round(self.link.round_trip, 2),
                "seed": self.config.seed,
                "visibility": round(self.config.visibility, 2),
                "current": round(self.config.current_speed, 3),
                "caption": self.caption,
                "force": round(arm.contact_magnitude, 1),
                "force_limit": arm.gains.max_force,
                "damage_limit": s.limits.damage_force,
                "loop": "yielding" if arm.last_yielding else ("at limit" if arm.last_clamped else "free"),
                "station_error_mm": round(station.position_error * 1000, 1),
                "thrust_saturated": station.last_saturated,
                "stages": {
                    "unlocked": bool(mt.unlocked),
                    "extracted": bool(mt.extracted),
                    "seated": bool(mt.seated),
                },
                "damage": mt.damage_events,
                "peak_force": round(mt.peak_hardware_force, 1),
                "wrong_part": bool(mt.wrong_part),
                "success": bool(mt.success),
                "human_actions": mt.interventions,
                "queries": mt.queries,
                "query": self.query,
                "answer": self.answer,
                "answer_eta": (
                    round(max(0.0, self.answer_at - float(s.data.time)), 1)
                    if self.answer_at is not None and self.answer is not None
                    else None
                ),
                "finished": self.finished,
                "result": self.result,
                "camera": self.camera,
            }

    # ------------------------------------------------------------------ worker

    def _pace(self) -> None:
        """Hold the simulation to wall-clock so the delay is felt, not read."""
        target = self._wall_start + float(self.episode.scene.data.time) / self.SPEED
        drift = target - time.monotonic()
        if drift > 0:
            time.sleep(min(drift, 0.05))

    def _observe(self) -> None:
        """Called after every physics step: pace, then maybe render."""
        if self._abort.is_set():
            raise _Aborted()
        self._pace()
        now = time.monotonic()
        if now - self._last_render < 1.0 / self.STREAM_FPS:
            return
        self._last_render = now
        frame = self.renderer.frame(self.camera)
        pilot = self.renderer.frame("rov_cam")
        with self.lock:
            self.frame_jpeg = _encode(frame)
            self.pilot_frame_jpeg = _encode(pilot)

    def _run(self) -> None:
        ep = self.episode
        ep.reset(self.config)
        ep.observer = self._observe
        self.autonomy.reset()
        self._wall_start = time.monotonic()
        self._last_render = 0.0

        self.caption = "stowing the arm and surveying the panel"
        try:
            decision = None
            gen = self.autonomy.survey()
            try:
                while True:
                    next(gen)
                    ep.step()
            except StopIteration as stop:
                decision = stop.value

            slot = decision.slot
            if not decision.confident:
                ep.metrics.queries += 1
                with self.lock:
                    self.query = {
                        "margin": round(decision.margin, 3),
                        "threshold": CONFIDENCE_THRESHOLD,
                        "scores": {k: round(v, 3) for k, v in sorted(decision.scores.items())},
                        "best": decision.slot,
                    }
                self.caption = (
                    f"confidence margin {decision.margin:.3f} is below "
                    f"{CONFIDENCE_THRESHOLD} — asking the surface"
                )
                # Hold station until the answer has travelled down the link.
                while True:
                    with self.lock:
                        answered = self.answer is not None
                        due = self.answer_at
                    if answered and float(ep.scene.data.time) >= due:
                        break
                    run(ep, self.autonomy.skills.hold_for(0.25))
                with self.lock:
                    slot = self.answer
                    self.query = None
                ep.metrics.interventions += 1
                self.caption = f"surface says connector {slot.upper()} — proceeding"
            else:
                self.caption = (
                    f"margin {decision.margin:.3f} — confident, proceeding on "
                    f"connector {slot.upper()} without asking"
                )

            for stage, label in (
                ("unlock", "unlocking the safety bolt"),
                ("extract", "extracting the connector"),
                ("fetch", "fetching the replacement plug"),
                ("insert", "seating the plug in the spare port"),
            ):
                self.caption = label
                skills = self.autonomy.skills
                gen = {
                    "unlock": lambda: skills.unlock(slot),
                    "extract": lambda: skills.extract(slot),
                    "fetch": skills.fetch_plug,
                    "insert": skills.insert,
                }[stage]()
                if not run(ep, gen):
                    self.caption = f"{label}: failed"
                    break
            else:
                self.caption = "intervention complete"

        finally:
            ep.observer = None
            mt = ep.metrics
            with self.lock:
                self.finished = True
                self.result = {
                    "success": bool(mt.success),
                    "wrong_part": bool(mt.wrong_part),
                    "damage": mt.damage_events,
                    "peak_force": round(mt.peak_hardware_force, 1),
                    "duration": round(mt.duration, 1),
                    "human_actions": mt.interventions,
                }


class _Aborted(Exception):
    """Raised inside the physics loop to unwind a run that has been restarted."""


def _encode(rgb: np.ndarray) -> bytes:
    import imageio.v2 as imageio

    buf = io.BytesIO()
    imageio.imwrite(buf, rgb, format="JPEG", quality=72)
    return buf.getvalue()


class _Handler(BaseHTTPRequestHandler):
    session: Session

    def log_message(self, *args):  # quiet
        pass

    def _send(self, code, body: bytes, ctype: str, cache=False):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if not cache:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(STATIC, "index.html"), "rb") as fh:
                return self._send(200, fh.read(), "text/html; charset=utf-8")
        if path == "/state":
            return self._send(
                200, json.dumps(self.session.snapshot()).encode(), "application/json"
            )
        if path in ("/view.jpg", "/pilot.jpg"):
            with self.session.lock:
                data = (
                    self.session.frame_jpeg
                    if path == "/view.jpg"
                    else self.session.pilot_frame_jpeg
                )
            if not data:
                return self._send(503, b"no frame yet", "text/plain")
            return self._send(200, data, "image/jpeg")
        return self._send(404, b"not found", "text/plain")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        path = self.path.split("?")[0]
        if path == "/answer":
            self.session.submit_answer(str(payload.get("slot", "a")))
            return self._send(200, b'{"ok":true}', "application/json")
        if path == "/restart":
            self.session.start(
                seed=payload.get("seed"), latency=payload.get("latency")
            )
            return self._send(200, b'{"ok":true}', "application/json")
        if path == "/camera":
            with self.session.lock:
                self.session.camera = str(payload.get("camera", "demo"))
            return self._send(200, b'{"ok":true}', "application/json")
        return self._send(404, b"not found", "text/plain")


def serve(seed: int = 15, latency: float | None = None, port: int = 8770) -> None:
    session = Session(seed, latency)
    _Handler.session = session
    session.start()
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    print(f"cockpit on http://127.0.0.1:{port}   (seed {seed}, ctrl-c to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
