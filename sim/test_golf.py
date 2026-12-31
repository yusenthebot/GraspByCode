"""Cross-check the displayed rule, simulation code, film and transfer measurements."""

import ast
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from . import generalization, golf, golf_kernel, golf_readable, on_screen
from .panel import scene
from .run import HERE, digest
from .trials import execute
from .verify import verify


def test_published_sources():
    ref = json.loads((HERE / "results/golf.json").read_text())
    for module, key, size in [(golf, "source", 7940), (golf_kernel, "kernel", 824)]:
        p = Path(module.__file__)
        assert p.stat().st_size == ref[f"{key}_bytes"] == size
        assert digest(p) == ref[f"{key}_sha256"]
        names = generalization.FAMILIES + generalization.HEIGHT_FAMILIES
        for node in ast.walk(ast.parse(p.read_bytes())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not node.value.startswith(names)
    assert golf.DEPTH_ONLY
    assert digest(Path(on_screen.__file__)) == ref["on_screen_sha256"]
    assert digest(HERE.parent / "docs/demo/grasp-cost.mp4") == ref["video_sha256"]
    assert ref["cost_expression"] == "-min((r*r+j*j)/~n)/d"
    assert len(ref["cost_expression"].encode()) == 20
    assert ref["first"] == ref["total"] == ref["closures"] == 15
    assert ref["steps"] == 140800 and ref["launch_pulses"] == 12


def test_build_golf():
    pytest.importorskip("python_minifier")
    from .build_golf import build

    assert build() == tuple(
        (HERE / f).read_bytes() for f in ("golf.py", "golf_kernel.py")
    )


def test_search_agrees_with_both_controllers():
    rng = np.random.default_rng(135)
    cloud = rng.uniform([-0.43, -0.04, 0.006], [-0.36, 0.04, 0.025], (2400, 3))
    axes = on_screen.axes(cloud[:, :2] * 1000)
    assert axes.shape == (45, 2)
    expected = list(golf_kernel.G(cloud))
    assert len(expected) == 48
    for _, axis, *_ in expected:
        assert any(np.array_equal(a, axis) for a in axes)
    for fn in (golf.x, golf_readable.candidates):
        for a, b in zip(expected, fn(cloud), strict=True):
            assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_rank_matches_positive_cost_and_keeps_ties():
    rng = np.random.default_rng(153)
    patches = []
    costs = []
    for i in range(80):
        r = rng.uniform(-30, 30, 2)
        j = int(rng.integers(-8, 9)) * 7
        n = rng.integers(0, 24, 2)
        h, t = 0.02, rng.uniform(0, 0.025)
        patches.append((r, j, n, h, t, i))
        costs.append((max((r * r + j * j) / (n + 1)), i, min(h / 2, h - t)))
    eligible = [(q / d, q, i) for q, i, d in sorted(costs)[:48] if d > 0]
    assert list(on_screen.rank(patches)) == [i for _, _, i in sorted(eligible)]
    # Equal primary costs keep the earliest 48. Below half height the bonus saturates.
    equal = [(np.array([-1, 2]), 0, np.array([0, 2]), 2, i / 100, i) for i in range(51)]
    assert list(on_screen.rank(equal)) == list(range(48))


def test_transfer_report_matches_scenes():
    ref = json.loads((HERE / "results/golf.json").read_text())
    with (HERE / "results/golf.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = Counter()
    for panel, size in generalization.PANELS.items():
        for i in range(size):
            key = f"{panel}-{i}"
            parts, _, seed = scene(key)
            expected.update((key, part.name, seed) for part in parts)
            if panel == "drops":
                assert len(parts) == 8 and sum(bool(o.release) for o in parts) == 5
        with pytest.raises(ValueError):
            scene(f"{panel}-{size}")
    assert Counter((r["scene"], r["object"], int(r["seed"])) for r in rows) == expected
    for key, count in [("transfer", 208), ("heights", 216)]:
        group = [r for r in rows if r["scene"].startswith("hub-") == (key == "heights")]
        assert len(group) == ref[key]["total"] == count
        for metric in ("first", "carried", "inside"):
            assert sum(int(r[metric]) for r in group) == ref[key][metric]
        assert sum(int(r["baseline_first"]) for r in group) == (
            205 if key == "transfer" else 215
        )


def test_depth_only_trial(tmp_path):
    key, result = execute(("sim.golf", "held-0", tmp_path, True))
    assert result["first"] == result["total"] == 1
    assert max(verify(tmp_path / key)["max_abs_error"].values()) < 1e-8
