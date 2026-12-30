"""Keep the offline suite independent of any workstation or running robot."""

import os
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["ARM"] = "nero"
os.environ["NERO_HAND_EYE"] = str(ROOT / "tests/camera_sim.json")
os.environ["NERO_URDF"] = str(ROOT / "assets/nero_gripper.urdf")
os.environ["NERO_MESHES"] = str(ROOT / "assets/meshes")
os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "egl")


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_http(*args, **kwargs):
        raise RuntimeError("HTTP disabled in offline tests")

    monkeypatch.setattr(urllib.request, "urlopen", reject_http)
