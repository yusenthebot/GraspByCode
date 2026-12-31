"""Paired physical evaluation. Run with python -m sim.trials."""

import argparse
import importlib
import json
import multiprocessing as mp
import traceback
from pathlib import Path

import numpy as np

from .audit import analyze
from .depth_port import DepthWorld
from .panel import PANELS, scene
from .run import HERE, digest
from .scene import mj


class Recorder(DepthWorld):
    def sense(self, which="wrist", detail=False):
        packet = super().sense(which, detail)
        if not detail and self.command_bytes is not None:
            self.scan = packet
        return packet

    def start_attempt(self, pixels, info):
        super().start_attempt(pixels, info)
        if self.command_bytes is not None:
            d, _, f, x, r = self.scan
            np.savez(
                self.path / f"view{len(self.events) - 1:02}.npz",
                depth=d,
                focal=f,
                origin=x,
                rotation=r,
                pixels=pixels,
            )


def execute(task):
    model, key, out, record = task
    policy = importlib.import_module(model)
    if key.startswith("film"):
        from .reel import sequence

        parts, sigma, seed = sequence(key)
    else:
        parts, sigma, seed = scene(key)
    out = out / key
    source = Path(policy.__file__)
    out.mkdir(parents=True, exist_ok=False)
    world = Recorder(parts, out, noise=sigma, seed=seed, commands=record, log=record)
    try:
        policy.clear(world.port(), min(24, 2 * len(parts) + 2), "wrist")
        world.settle()
        meta, data = world.close(record)
        score = analyze(world.m, meta, data)
        score["events"] = meta["events"]
        if record:
            score["record_sha256"] = {
                k: digest(out / k) for k in ("states.npz", "run.json")
            }
    except Exception:  # noqa: BLE001 - log failures in the denominator, then exit nonzero
        world.cam.close()
        score = {
            "total": len(parts),
            "first": 0,
            "carried": 0,
            "inside": 0,
            "closures": 0,
            "error": traceback.format_exc(),
        }
    score.update(
        scenario=key,
        seed=seed,
        noise_m=sigma,
        source_bytes=source.stat().st_size,
        source_sha256=digest(source),
        mujoco=mj.__version__,
        numpy=np.__version__,
        inputs=[vars(p) for p in parts],
        engine_sha256={
            k: digest(HERE / k)
            for k in (
                "world.py",
                "scene.py",
                "shapes.py",
                "panel.py",
                "reel.py",
                "cases.py",
                "audit.py",
                "depth_port.py",
                "trials.py",
                "tools.py",
                "fresh.py",
                "generalization.py",
            )
        },
    )
    (out / "score.json").write_text(
        json.dumps(score, indent=2, allow_nan=False, default=lambda x: x.tolist())
    )
    return key, score


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    cli.add_argument("out", type=Path)
    cli.add_argument("scenes", nargs="+")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--record", action="store_true")
    a = cli.parse_args()
    if a.workers < 1:
        cli.error("workers must be positive")
    keys = []
    for k in a.scenes:
        if k in PANELS:
            keys.extend(f"{k}-{i}" for i in range(PANELS[k]))
        else:
            keys.append(k)
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated key")
    tasks = [(a.model, k, a.out, a.record) for k in keys]
    import contextlib

    with (
        mp.get_context("spawn").Pool(a.workers)
        if a.workers > 1
        else contextlib.nullcontext() as pool
    ):
        scores = {}
        for k, r in (
            pool.imap_unordered(execute, tasks) if pool else map(execute, tasks)
        ):
            scores[k] = r
            events = r.get("events", [])
            print(
                k,
                r["first"],
                "/",
                r["total"],
                r["closures"],
                ",".join(o["name"] for o in r["inputs"]),
                ",".join(e["rule"] for e in events),
                r.get("error", ""),
                flush=True,
            )
    summary = {
        k: sum(s[k] for s in scores.values())
        for k in ("first", "total", "carried", "closures", "inside")
    }
    (a.out / "summary.json").write_text(json.dumps(summary))
    print(summary)
    if any("error" in s for s in scores.values()):
        raise RuntimeError("Invalid trials, inspect reports.")


if __name__ == "__main__":
    main()
