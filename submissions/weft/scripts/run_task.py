#!/usr/bin/env python3
"""Run a task and print its measured result.

    python scripts/run_task.py --task fold --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
mujoco.mj_loadAllPluginLibraries(
    os.path.join(os.path.dirname(mujoco.__file__), "plugin")
)

from weft.cell import Cell  # noqa: E402
from weft.tasks import TASKS  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="fold", choices=sorted(TASKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()

    cls = TASKS[args.task]
    print(f"{cls.name}: {cls.description}")
    print("criteria:")
    for k, v in cls.criteria.items():
        print(f"  {k:<18} {v}")
    print()

    passed = 0
    for seed in args.seeds:
        task = cls()
        cell = Cell.from_scene(task.build(seed))
        t0 = time.perf_counter()
        result = task.run(cell)
        wall = time.perf_counter() - t0
        passed += result.success
        print(f"[seed {seed}] {result.report()}")
        print(
            f"    {'sim/wall':<22} {result.sim_seconds:.1f}s in {wall:.1f}s "
            f"({result.sim_seconds / wall:.1f}x realtime)"
        )
    print(f"\n{passed}/{len(args.seeds)} episodes passed")
    return 0 if passed == len(args.seeds) else 1


if __name__ == "__main__":
    raise SystemExit(main())
