"""Run the compact policy in MuJoCo. This mode cannot control a robot."""

import argparse
from datetime import datetime
from pathlib import Path

from .run import SCENES, evaluate


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--scene",
        choices=SCENES,
        default="live",
        help="Default: live (five objects plus three throws)",
    )
    cli.add_argument(
        "--seed",
        type=int,
        default=12,
        help="Sensor noise seed. Also selects the layout in dev/test.",
    )
    cli.add_argument(
        "--out",
        type=Path,
        help="New result directory (default: sim-runs/<scene>-<timestamp>)",
    )
    cli.add_argument(
        "--video", action="store_true", help="Record a fixed-view MP4 with FFmpeg"
    )
    args = cli.parse_args()
    if args.seed < 0:
        cli.error("Use a non-negative seed.")
    out = (
        args.out or Path("sim-runs") / f"{args.scene}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    )
    try:
        result = evaluate(out, args.scene, args.seed, video=args.video)
    except FileExistsError:
        cli.error(f"Choose a fresh output directory. {out} exists.")
    print(
        f"First-try placements {result['first']}/{result['total']} | in bin {result['inside']}/{result['total']} | closures {result['closures']}"
    )
    if args.video:
        print(f"Movie: {out / 'simulation.mp4'}")
    print(f"Results: {out / 'score.json'}")


if __name__ == "__main__":
    main()
