"""Unified CLI runner for the NERO 7-DoF high-success-rate grasping pipeline.

Examples:
  # Dry-run perception & planning on the live scene (zero robot motion):
  python scripts/run_pipeline.py --clear-table --dry-run

  # Pick a single SAM 3 prompted object into the right-side white box:
  python scripts/run_pipeline.py --prompt "name tag" --execute

  # Autonomously clear all reachable objects on the table into the white box:
  python scripts/run_pipeline.py --clear-table --execute --prompts "name tag,plastic container,white tissue"
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from nero_client import NeroClient  # noqa: E402
from pipeline.embodiment import load_embodiment  # noqa: E402
from pipeline.executor import PickAndPlacePipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Cross-embodiment high-success-rate pick-and-place pipeline")
    ap.add_argument("--url", default="http://127.0.0.1:8780", help="Running ui_server.py URL")
    ap.add_argument(
        "--robot",
        default=None,
        help="Optional path to a RobotProfile JSON (e.g. config/robots/nero_wide_110mm_example.json)",
    )
    ap.add_argument("--prompt", default=None, help="Pick a single SAM 3 prompted object")
    ap.add_argument("--clear-table", action="store_true", help="Autonomously clear all reachable tabletop items")
    ap.add_argument(
        "--watch",
        action="store_true",
        help="Continuous clearing with image motion detection (not a safety interlock)",
    )
    ap.add_argument("--poll-s", type=float, default=0.40, help="Watch-mode polling interval in seconds")
    ap.add_argument(
        "--prompts",
        default="card,name tag,pen,spoon,screw,tissue,paper,cloth,pouch,plastic container",
        help="Comma-separated color-agnostic SAM 3 fallback prompts for flat/transparent/soft items during --clear-table",
    )
    ap.add_argument("--max-items", type=int, default=16, help="Max items to pick in --clear-table mode")
    ap.add_argument("--max-attempts", type=int, default=2, help="Max retries per item")
    ap.add_argument("--drop-xy", nargs=2, type=float, default=None, help="Optional custom drop XY in base frame (m)")
    ap.add_argument(
        "--bin-prompt",
        default=None,
        help="Optional SAM 3 prompt for non-white drop bins (e.g. 'cardboard box', 'black crate', 'green basket')",
    )
    ap.add_argument("--no-fast", action="store_true", help="Disable fast No-HOME continuous IBVS & blended motion")
    ap.add_argument("--no-push", action="store_true", help="Disable Push-to-Singulate clutter recovery")
    ap.add_argument("--no-scoop", action="store_true", help="Disable bevel-tilt micro-scoop for ultra-flat objects")
    ap.add_argument("--no-recon", action="store_true", help="Disable geometry-triggered active 2-view 3D reconstruction")
    ap.add_argument("--no-async", action="store_true", help="Disable overlapped background replanning during drop")
    ap.add_argument("--rescan-every", type=int, default=1, help="Overview rescan cadence in fast mode (items; 1=strict closed-loop)")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Plan using the live server without executing picks")
    mode.add_argument("--execute", action="store_true", help="Request real robot motion through the server")
    ap.add_argument("--log-dir", default=str(PROJ / "logs/pipeline_run"), help="Directory for overlays & photos")
    args = ap.parse_args()

    if not args.prompt and not args.clear_table and not args.watch:
        ap.error("Specify --prompt '<name>', --clear-table, or --watch")

    try:
        import nero_hw
    except (FileNotFoundError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    if args.execute and nero_hw.SIMULATION_ONLY:
        ap.error("A simulation fixture cannot be used for execution.")
    emb = load_embodiment(args.robot)
    c = NeroClient(args.url)
    pipe = PickAndPlacePipeline(
        c,
        log_root=args.log_dir,
        embodiment=emb,
        fast_mode=not args.no_fast,
        enable_push_singulate=not args.no_push,
        enable_flat_scoop=not args.no_scoop,
        enable_recon3d=not args.no_recon,
        enable_async_replan=not args.no_async,
        rescan_every=args.rescan_every,
        bin_prompt=args.bin_prompt,
    )

    if args.prompt:
        res = pipe.pick_by_prompt(
            args.prompt,
            max_attempts=args.max_attempts,
            drop_xy=args.drop_xy,
            dry_run=args.dry_run,
        )
        print(json.dumps(asdict(res), indent=2, ensure_ascii=False))
        sys.exit(0 if res.ok else 1)

    extra = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if args.watch:
        results = pipe.watch_and_clear(
            extra_prompts=extra,
            max_attempts_per_item=args.max_attempts,
            drop_xy=args.drop_xy,
            poll_interval_s=args.poll_s,
            dry_run=args.dry_run,
        )
        print(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False))
        return

    results = pipe.clear_table(
        extra_prompts=extra,
        max_items=args.max_items,
        max_attempts_per_item=args.max_attempts,
        drop_xy=args.drop_xy,
        dry_run=args.dry_run,
    )
    print(json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
