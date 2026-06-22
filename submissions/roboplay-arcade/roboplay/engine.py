"""Game engine: a tiny registry + a uniform result type.

Every game is a module exposing:
    build(seed) -> (model, robot, ctx)     # MjSpec scene + props, robot at home
    play(robot, ctx) -> dict               # drive the arm, return MEASURED raw metrics
    score(raw) -> (score01, success, detail)
    TITLE, MAX_POINTS

`score01` is a 0..1 normalised score for the arcade leaderboard; `raw` keeps the
physical measurements (distance, count, height...) so nothing is hidden behind a number.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import importlib
import numpy as np

GAMES = ["dominoes", "bowling", "minigolf", "stacking", "eggcrane"]


@dataclass
class GameResult:
    game: str
    title: str
    seed: int
    score01: float            # 0..1 normalised
    points: int               # arcade points (score01 * MAX_POINTS, rounded)
    success: bool             # met the game's win condition
    detail: str               # one-line human summary, all numbers measured
    raw: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


def load(game: str):
    return importlib.import_module(f"roboplay.games.{game}")


def run_game(game: str, seed: int, on_step=None) -> GameResult:
    """Build a fresh scene for (game, seed), play it, and return a measured result."""
    mod = load(game)
    model, robot, ctx = mod.build(seed)
    if on_step is not None:
        robot.on_step = on_step
    raw = mod.play(robot, ctx)
    score01, success, detail = mod.score(raw)
    pts = int(round(float(np.clip(score01, 0, 1)) * mod.MAX_POINTS))
    return GameResult(
        game=game, title=mod.TITLE, seed=seed,
        score01=round(float(np.clip(score01, 0, 1)), 3), points=pts,
        success=bool(success), detail=detail, raw=raw,
    )
