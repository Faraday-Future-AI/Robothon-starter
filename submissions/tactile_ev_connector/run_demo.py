from __future__ import annotations

import argparse

from run import RESULTS, run_demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Render the Tactile EV Connector Clinic demo video.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    run_demo(seed=args.seed)
    print(f"wrote {RESULTS / 'demo.mp4'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
