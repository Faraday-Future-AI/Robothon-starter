"""The comparison: three modes, identical episodes, one table.

Fairness rules, enforced by construction rather than by intention:

  * every mode sees the SAME `EpisodeConfig` — same faulty connector, same
    stain, same current, same visibility, same stiction, same latency
  * every mode is scored by the same `Episode`, whose criteria live in task.py
    and are never touched by a mode
  * every mode drives the same arm through the same skill library; what differs
    is who decides and what crosses the delayed link

Reported per mode, and all of it measured rather than asserted:

  success            all three stages, no damage, no wrong part
  wrong_part         a healthy connector pulled — the expensive mistake
  abstained          the autonomy declined to act on ambiguous evidence
  damage_events      contact above the hardware limit
  peak force         the worst contact the panel saw
  duration           mission clock
  human actions      how many times a person had to do something
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import asdict

import numpy as np

from .modes import MODES
from .render import SceneRenderer
from .task import Episode, EpisodeConfig

#: Perception renders at the pilot camera's real resolution.
PERCEPTION_SIZE = (1280, 720)


def run_suite(seeds, modes=("teleop", "auto", "auto-guess", "shared"), progress=None):
    """Run every mode over every seed. Returns a list of metric dicts."""
    episode = Episode()
    renderer = SceneRenderer(episode.scene, *PERCEPTION_SIZE)
    rows = []
    for seed in seeds:
        cfg = EpisodeConfig.sample(seed)
        for mode in modes:
            episode.reset(cfg)
            result = MODES[mode](episode, renderer, np.random.default_rng(seed))
            row = asdict(result.metrics)
            row["log"] = " | ".join(result.log[-4:])
            rows.append(row)
            if progress:
                progress(seed, mode, result)
    return rows


def summarise(rows, modes=("teleop", "auto", "auto-guess", "shared")) -> dict:
    """Aggregate per mode."""
    out = {}
    for mode in modes:
        sub = [r for r in rows if r["mode"] == mode]
        if not sub:
            continue
        n = len(sub)

        def frac(key):
            return sum(1 for r in sub if r[key]) / n

        successes = [r for r in sub if r["success"]]
        out[mode] = {
            "n": n,
            "success": frac("success"),
            "unlocked": frac("unlocked"),
            "extracted": frac("extracted"),
            "seated": frac("seated"),
            "wrong_part": frac("wrong_part"),
            "abstained": frac("abstained"),
            "damage_rate": sum(1 for r in sub if r["damage_events"]) / n,
            # Damage among missions actually ATTEMPTED. A mode that declines half
            # its missions looks gentle on the unconditional rate, but declining is
            # not the same as being careful, and comparing the two without this
            # column flatters abstention.
            "damage_rate_attempted": (
                sum(1 for r in sub if r["damage_events"] and not r["abstained"])
                / max(sum(1 for r in sub if not r["abstained"]), 1)
            ),
            "attempted": sum(1 for r in sub if not r["abstained"]) / n,
            "peak_force_mean": statistics.fmean(r["peak_hardware_force"] for r in sub),
            "peak_force_max": max(r["peak_hardware_force"] for r in sub),
            "duration_mean": statistics.fmean(r["duration"] for r in sub),
            "duration_success": (
                statistics.fmean(r["duration"] for r in successes) if successes else float("nan")
            ),
            "human_actions": statistics.fmean(r["interventions"] for r in sub),
            "queries": statistics.fmean(r["queries"] for r in sub),
            "waiting": statistics.fmean(r["waiting"] for r in sub),
        }
    return out


def write_csv(rows, path: str) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_table(summary: dict) -> str:
    """The headline table, in the order the argument is made."""
    cols = [
        ("success", "success", "{:.0%}"),
        ("wrong_part", "wrong part", "{:.0%}"),
        ("abstained", "abstained", "{:.0%}"),
        ("damage_rate_attempted", "damage*", "{:.0%}"),
        ("peak_force_max", "peak N", "{:.0f}"),
        ("duration_mean", "mission s", "{:.0f}"),
        ("human_actions", "human acts", "{:.1f}"),
    ]
    header = f"{'mode':<8}" + "".join(f"{label:>12}" for _, label, _ in cols)
    lines = [header, "-" * len(header)]
    for mode, stats in summary.items():
        row = f"{mode:<8}"
        for key, _, fmt in cols:
            row += f"{fmt.format(stats[key]):>12}"
        lines.append(row)
    lines.append("")
    lines.append("* damage among ATTEMPTED missions (abstaining is not the same as being careful)")
    return "\n".join(lines)
