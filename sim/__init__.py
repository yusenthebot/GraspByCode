"""GraspByCode simulation. No hardware dependencies or device connections."""

import os
import sys

# MuJoCo reads the backend at import, including during a direct policy import.
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
