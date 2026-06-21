import argparse

from cubli_balancer.sim import run_demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Cubli MuJoCo viewer demo.")
    parser.add_argument("--duration", type=float, default=60.0, help="Simulation seconds before holding the final frame.")
    parser.add_argument("--no-hold", action="store_true", help="Close the viewer when the timed demo ends.")
    parser.add_argument("--no-script", action="store_true", help="Disable automatic scripted pushes.")
    args = parser.parse_args()
    run_demo(duration=args.duration, hold_open=not args.no_hold, scripted=not args.no_script)
