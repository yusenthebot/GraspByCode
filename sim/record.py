"""Optional fixed-view recording of solved states. FFmpeg is only needed here."""

import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .scene import mj


def studio(view, model):
    """Decorate only the spectator's display list. Never modify sensor images or dynamics."""
    light = {model.body(name).id for name in ("link2", "link5")}
    table = model.geom("table").id
    for g in view.geoms[: view.ngeom]:
        if g.objtype != mj.mjtObj.mjOBJ_GEOM:
            continue
        body = model.geom_bodyid[g.objid]
        if body in light:
            g.rgba[:3] = (0.8, 0.81, 0.83)
        if g.objid == table:
            g.rgba[:3] = (0.29, 0.305, 0.32)
    # Neutral backdrop, window jamb and sill.
    for center, size, color in (
        ((0, 0.84, 0.34), (2, 0.02, 1.2), (0.76, 0.75, 0.72)),
        ((0.75, 0, 0.34), (0.02, 2, 1.2), (0.91, 0.95, 1)),
        ((0.67, 0, 0.026), (0.075, 2, 0.021), (0.75, 0.76, 0.76)),
        ((0.71, 0.3, 0.46), (0.02, 0.018, 0.43), (0.34, 0.36, 0.39)),
    ):
        mj.mjv_initGeom(
            view.geoms[view.ngeom],
            mj.mjtGeom.mjGEOM_BOX,
            np.array(size),
            np.array(center),
            np.eye(3).ravel(),
            np.array([*color, 1.0], np.float32),
        )
        view.ngeom += 1


@contextmanager
def movie(world, path: Path):
    """The renderer reads derived positions from the beginning of each 40th step."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Install FFmpeg with libx264 or omit --video.")
    tmp = path.with_suffix(".partial.mp4")
    args = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "720x540",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:

        def capture():
            # Reuse the wrist renderer, with identical calibration each time we switch back.
            world.cam.update_scene(world.d, camera="tripod", scene_option=opt)
            studio(world.cam.scene, world.m)
            rgb = world.cam.render()
            proc.stdin.write(rgb[:, 120:840].tobytes())

        world.capture = capture
        try:
            yield
        finally:
            world.capture = None
    if proc.returncode:
        raise RuntimeError(f"FFmpeg exited with status {proc.returncode}")
    tmp.rename(path)
