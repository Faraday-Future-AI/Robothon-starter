from __future__ import annotations

import argparse
import json
from pathlib import Path

from run import RESULTS, collect_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Collect deterministic tactile EV connector trajectories with rich sensor/control logs."
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=Path, default=RESULTS / "trajectories")
    args = parser.parse_args()
    seeds = range(args.seed, args.seed + args.episodes)
    manifest = collect_dataset(seeds=seeds, out_dir=args.outdir)
    print(json.dumps(manifest, indent=2))
    return 0 if manifest["success_count"] == manifest["episodes"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
