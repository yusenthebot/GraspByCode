"""Run a closed-loop trial and store the inputs for an independent physics check."""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from . import policy
from .audit import analyze
from .cases import layout, sample
from .depth_port import DepthWorld
from .record import movie
from .scene import mj

SCENES = ("live", "desk", "tight", "impact", "stream", "difficult", "dev", "test")
HERE = Path(__file__).resolve().parent


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(out: Path, scene: str, seed: int = 12, *, video: bool = False) -> dict:
    if seed < 0:
        raise ValueError("Use a non-negative seed.")
    if scene in ("dev", "test"):
        parts, sigma = sample(seed, scene)
    else:
        parts, sigma = layout(scene), 0.0003
    out.mkdir(exist_ok=False, parents=True)
    source = Path(policy.__file__)
    print(
        f"MuJoCo {mj.__version__} | {scene} | seed {seed} | {source.stat().st_size:,} B",
        flush=True,
    )
    world = DepthWorld(parts, out, noise=sigma, seed=seed, commands=True)
    try:
        with movie(world, out / "simulation.mp4") if video else nullcontext():
            policy.clear(world.port(), min(18, 2 * len(parts) + 2), "wrist")
            world.settle()
    except BaseException:
        world.cam.close()
        raise
    meta, data = world.close()
    score = analyze(world.m, meta, data)
    score.update(
        scenario=scene,
        seed=seed,
        noise_m=sigma,
        source_bytes=source.stat().st_size,
        source_sha256=digest(source),
        mujoco=mj.__version__,
        numpy=np.__version__,
        perception="wrist_depth_only",
        engine_sha256={
            k: digest(HERE / k)
            for k in (
                "run.py",
                "world.py",
                "scene.py",
                "cases.py",
                "audit.py",
                "depth_port.py",
            )
        },
        record_sha256={k: digest(out / k) for k in ("states.npz", "run.json")},
    )
    (out / "score.json").write_text(json.dumps(score, indent=2, allow_nan=False) + "\n")
    return score
