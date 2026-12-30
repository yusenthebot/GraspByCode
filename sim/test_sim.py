"""Checks for the public model, compact source and feedback boundary."""

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from . import policy
from .cases import DEV, TEST, layout, sample
from .run import HERE, digest, evaluate
from .scene import compile_model, mj
from .verify import verify
from .world import Port


def test_source_and_demo():
    reference = json.loads((HERE / "reference.json").read_text())
    source = Path(policy.__file__)
    assert source.stat().st_size == reference["source_bytes"] == 14_098
    assert digest(source) == reference["source_sha256"]
    movie = HERE.parent / "docs" / "demo" / "one-take.mp4"
    assert digest(movie) == reference["video_sha256"]


def test_plain_python_rebuild():
    pytest.importorskip("python_minifier")
    from .build import compact

    assert (
        compact((HERE / "readable.py").read_text()) == (HERE / "policy.py").read_bytes()
    )


def test_boundary_and_scenarios():
    assert policy.DEPTH_ONLY
    assert (
        not {"m", "d", "mask", "parts", "flights", "seed"}
        & Port.__dataclass_fields__.keys()
    )
    names = {
        item.name
        for key in ("live", "stream", "impact", "difficult")
        for item in layout(key)
    }
    names.update(DEV + TEST)
    assert set(DEV).isdisjoint(TEST)
    assert sample(42, "test") == sample(42, "test")
    for node in ast.walk(ast.parse(Path(policy.__file__).read_bytes())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in names
        if isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in {
                "numpy",
                "scipy",
                "mujoco",
                "itertools",
            }
        if isinstance(node, ast.Import):
            assert all(
                n.name.split(".")[0] in {"numpy", "scipy", "mujoco", "itertools"}
                for n in node.names
            )
    assert not {"pyAgxArm", "pyrealsense2"} & sys.modules.keys()


def test_live_physics():
    parts = layout("live")
    assert len(parts) == 8
    assert sorted(p.release for p in parts if p.release) == [2.7, 9.95, 23.3]
    model, data = compile_model(parts)
    assert model.nu == 9 and model.nmocap == 0
    assert not np.any(model.eq_type == mj.mjtEq.mjEQ_WELD)
    assert np.count_nonzero(model.eq_type == mj.mjtEq.mjEQ_JOINT) == 1
    assert sorted(model.flex_vertnum.tolist()) == [30, 169]
    before = data.flexvert_xpos.copy()
    data.ctrl[0] += 0.12
    mj.mj_step(model, data, nstep=30)
    assert 0 < abs(data.qpos[0]) < 0.12
    assert np.ptp(data.flexvert_xpos[:, 2] - before[:, 2]) > 0.0001


def test_never_overwrite(tmp_path):
    with pytest.raises(FileExistsError):
        evaluate(tmp_path, "live")
    assert not list(tmp_path.iterdir())


def test_impact_and_independent_integration(tmp_path):
    out = tmp_path / "impact"
    score = evaluate(out, "impact")
    assert score["first"] == score["inside"] == score["total"] == score["closures"] == 4
    assert score["replans"] >= 1
    check = verify(out)
    assert check["launch_pulses"] == 1
    assert max(check["max_abs_error"].values()) <= 1e-8
    with (out / "run.json").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="File changed"):
        verify(out)
