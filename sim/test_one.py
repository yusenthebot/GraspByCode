"""Numerical and integration checks on the single distilled policy."""

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from . import fresh, one, one_kernel, one_readable
from .blade import audit
from .panel import scene
from .reel import sequence
from .run import HERE, digest
from .scene import compile_model, mj
from .shapes import DEV, NOVEL, RESERVE, TRANSFER, UNSEEN
from .trials import execute
from .verify import verify


def test_published_sizes_and_boundary():
    names = set(DEV | NOVEL | RESERVE | TRANSFER | UNSEEN) | {
        "Knife",
        "Scissors",
        "Tissue",
        "Ribbon",
    }
    for module, size in ((one, 8717), (one_kernel, 992)):
        source = Path(module.__file__).read_bytes()
        assert len(source) == size
        (rule,) = [line for line in source.splitlines() if line.startswith(b"s=lambda")]
        assert len(rule) == 24 and rule == b"s=lambda n,r:min(r*r/~n)"
        assert not any(
            isinstance(node, ast.Constant) and node.value in names
            for node in ast.walk(ast.parse(source))
        )
    assert one.DEPTH_ONLY


def test_signed_minimax():
    rng = np.random.default_rng(8289)
    for n, r in zip(
        rng.integers(0, 450, (500, 2)), rng.uniform(0, 104, (500, 2)), strict=True
    ):
        cost = max(r**2 / (n + 1))
        for score in (one.s, one_kernel.s):
            assert score(n, r) == -cost
            assert score(n[::-1], r[::-1]) == -cost
            assert score(n, r * 3) == pytest.approx(-9 * cost)
            assert score(n + 1, r) >= -cost
    assert np.isfinite(one.s(np.zeros(2, dtype=np.int64), np.ones(2)))


def test_search_matches_controller():
    rng = np.random.default_rng(90351)
    cloud = rng.uniform([-0.435, -0.03, 0.011], [-0.351, 0.02, 0.023], (1400, 3))
    cloud = cloud[np.linalg.norm(cloud[:, :2] - [-0.39, 0], axis=1) > 0.017]
    rows = list(one_kernel.G(cloud))
    assert len(rows) == 48
    for search in (one.w, one_readable.candidates):
        for actual, expected in zip(search(cloud), rows, strict=True):
            for a, b in zip(actual, expected, strict=True):
                assert np.array_equal(a, b)


def test_film_sources_and_trial_inputs():
    ref = json.loads((HERE / "results/one.json").read_text())
    assert ref["source_sha256"] == digest(HERE / "one.py")
    assert ref["kernel_sha256"] == digest(HERE / "one_kernel.py")
    assert ref["video_sha256"] == digest(HERE.parent / "docs/demo/one-score.mp4")
    parts, _, seed = sequence("film")
    assert len(parts) == 15 and seed == ref["seed"]
    assert sum(bool(o.release) for o in parts) == ref["launch_pulses"] == 12
    assert ref["first"] == ref["closures"] == ref["inside"] == 15
    assert max(ref["max_abs_error"].values()) == 0


def test_rebuild():
    pytest.importorskip("python_minifier")
    from .build_one import build

    assert build() == (HERE / "one.py").read_bytes()


def test_scissors_counterexample():
    # Both counts and distances are from the same wrist scan in handle-8.
    blade = np.array([56, 50]), np.array([49.007620826441006, 49.42104607783096])
    grip = np.array([89, 33]), np.array([34.8323100601768, 21.300541868458705])
    assert min(blade[0]) > min(grip[0])
    assert round(-one.s(*blade), 2) == 47.89
    assert round(-one.s(*grip), 2) == 13.48
    assert one.s(*grip) > one.s(*blade)


def test_new_trials_and_reported_results():
    with (HERE / "results/fresh.csv").open() as data:
        rows = list(csv.DictReader(data))
    assert len(rows) == fresh.COUNT == 120
    for i, row in enumerate(rows):
        assert row["scene"] == f"fresh-{i}"
        (obj,), _, seed = scene(row["scene"])
        assert obj.name == row["object"] and seed == int(row["seed"])
        if i < fresh.RIGID_COUNT:
            assert obj.name.startswith(fresh.FAMILIES)
            assert fresh.geometry(obj.name)
    assert sum(int(row["first"]) for row in rows) == 117
    assert sum(int(row["inside"]) for row in rows) == 118
    with pytest.raises(ValueError):
        scene("fresh-120")


def test_candidate_matrix():
    with (HERE / "results/search.csv").open() as data:
        rules = list(csv.reader(data))
    keys = rules[0][7:]
    assert len(rules) == 21
    assert len(set(keys)) == len(keys) == 48
    for row in rules[1:]:
        assert len(row[7:]) == len(keys)
        assert row[7:].count("1") == int(row[3])
        assert row[7:].count("-1") == int(row[4])
    assert rules[13][1] == "local"
    assert list(map(int, rules[13][3:7])) == [42, 0, 15, 0]


def test_scissors_and_flex():
    parts, _, _ = scene("tools")
    model, data = compile_model(parts)
    assert model.joint("pivot").type[0] == mj.mjtJoint.mjJNT_HINGE
    assert model.body_rootid[model.body("Scissors:B").id] == model.body("Scissors").id
    assert np.isclose(model.body_subtreemass[model.body("Scissors").id], 0.030)
    assert model.nflexvert == 60
    angle = float(data.joint("pivot").qpos[0])
    data.joint("pivot").qvel[0] = 4
    mj.mj_step(model, data, nstep=10)
    assert data.joint("pivot").qpos[0] > angle


def test_scissors_closed_loop(tmp_path):
    key, score = execute(("sim.one", "handle-8", tmp_path, True))
    assert score["first"] == score["closures"] == 1
    assert audit(tmp_path / key)["Scissors"]["first_without_blade"]
    assert max(verify(tmp_path / key)["max_abs_error"].values()) < 1e-8
