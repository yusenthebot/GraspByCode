"""Obstacle cloud from simulated depth cameras: depth + segmentation -> world points -> KD-tree.

Stand-in for the real sensor path (RGB-D, self-filter, instance masks). `drop_bodies` (the robot) are removed
by segmentation, the job a robot self-filter does; every other point keeps its geom id as an instance label,
the job a mask tracker does. With `noise`, depth carries the errors of a stereo RGB-D camera and goes through
what a real depth pipeline does about them: a spatial median and temporal smoothing (the camera driver's
filters), depth edges eroded by one more pixel (stereo fattens the near side), the self-filter padded by 2 px.
"""

from __future__ import annotations

import io
import time
import urllib.request
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.ndimage import (binary_dilation, binary_erosion, binary_fill_holes, distance_transform_edt,
                           grey_dilation, minimum_filter)  # fmt: skip
from scipy.spatial import cKDTree

from dm.track import Instances, Target, body_model

# The ground-truth ladder (PLAN 14.3): what each level still takes from the simulator, for the cell-graph tasks
# (exp/rig.py, exp/fold.py, exp/fold2.py, exp/drawer.py, exp/chain.py). state: the objects' cells and poses read
# off the simulator, no camera; mask: the simulator's segmentation; depth: exact depth (else DepthNoise and the
# driver's filters); self: the robot's own pixels dropped by their label (else by its model at its joint
# readings, SelfFilter); part: the drawer by its mask, its own cameras exact; pinch: the cloth pinch is the grasp
# model (else the pads' friction, exp/fold.py's towel_contacts); fixed: calibrated cameras round the workspace,
# their poses exact (G5 has only the robot's head stereo pair and Fast-FoundationStereo, dm/eyes.py: PLAN 15.0).
GT = {
    "G0": frozenset({"state", "mask", "depth", "self", "part", "pinch", "fixed"}),
    "G1": frozenset({"mask", "depth", "self", "part", "pinch", "fixed"}),
    "G2": frozenset({"mask", "self", "part", "pinch", "fixed"}),
    "G3": frozenset({"self", "part", "pinch", "fixed"}),
    "G4": frozenset({"pinch", "fixed"}),  # "G4-pinch": the friction pinch too (in the loop on fresh seeds, a row of its own)
    "G5": frozenset({"pinch"}),
}


def rung(name: str) -> frozenset:
    """A rung by name, or a rung less some of what it takes: "G3-self" is G3 with the self-filter by model."""
    base, *less = name.split("-")
    return GT[base] - set(less)


@dataclass
class DepthNoise:
    """Errors of a stereo RGB-D head camera (D435 class) seen from 1-2 m. Axial noise sigma0 + k z^2 (3 mm at
    1 m, 6 mm at 1.5 m), disparity quantization (depth steps of quant z^2, 3 mm at 1.5 m), pixels on a depth
    edge either lost (`edge_lost` of them) or, on the far side, reading the near side's depth (a stereo
    matching window straddling an edge fattens the foreground), `holes` of the image in 4x4 px dropouts,
    nothing past `max_depth`.
    A first version mixed both sides instead (ToF-style flying pixels): ~90 points per frame floated 3-6 cm off
    any surface, through the median filter, and blocked the grasp corridors.
    ponytail: independent per pixel and per frame; real stereo noise is correlated over the matching window and
    real holes stay put on texture-less or shiny patches."""

    sigma0: float = 0.0005
    k: float = 0.0025
    quant: float = 0.0015
    edge_lost: float = 0.5
    holes: float = 0.02
    max_depth: float = 3.0

    def __call__(self, depth: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        h, w = depth.shape
        pad = np.pad(depth, 1, mode="edge")
        nb = np.stack([pad[dv : dv + h, du : du + w] for dv, du in ((0, 1), (2, 1), (1, 0), (1, 2))])
        far = np.take_along_axis(nb, np.abs(nb - depth).argmax(0)[None], 0)[0]  # the other side of an edge
        edge = np.abs(far - depth) > 0.01 + 0.01 * depth
        lost = edge & (rng.random(depth.shape) < self.edge_lost)
        z = np.where(edge & ~lost & (far < depth), far, depth)
        z = z + rng.standard_normal(depth.shape) * (self.sigma0 + self.k * z**2)
        with np.errstate(divide="ignore"):  # far background rounds to disparity 0: infinitely far, dropped below
            z = 1 / (np.round(1 / (z * self.quant)) * self.quant)
        hole = np.repeat(np.repeat(rng.random((h // 4 + 1, w // 4 + 1)) < self.holes, 4, 0), 4, 1)[:h, :w]
        return np.where(lost | hole | (z > self.max_depth), np.nan, z)


class DepthCams:
    """ponytail: one frame at a time, nothing accumulated; nvblox (GPU ESDF) when the scene needs memory of
    what is out of view."""

    def __init__(
        self,
        m: mujoco.MjModel,
        cams: list[str],
        drop_bodies: list[int],
        w=320,
        h=240,
        voxel=0.01,
        noise: DepthNoise | None = None,
        seed: int = 0,
        floor: float | None = None,
        robot: mujoco.MjSpec | None = None,
    ):
        """`floor`: drop points below this height instead of dropping the ground plane by its label. `robot`: the
        robot's own spec; then its pixels go by its model at its joint readings (SelfFilter), not by label."""
        self.noise, self.rng, self.floor = noise, np.random.default_rng(seed), floor
        self.m, self.r_rgb, self.pix, self.prev = m, None, None, [None] * len(cams)
        self.alpha = 0.5  # temporal filter gain: noise std x0.58, a moving surface lags (1 - alpha) / alpha frames
        # No multisampling: at edges it blends the colours that encode geom ids, and a blend decodes to some
        # other id (6 of 400 frames had a gripper pixel labelled as the swinging bar: a false alarm upstream).
        samples, m.vis.quality.offsamples = m.vis.quality.offsamples, 0
        self.r = mujoco.Renderer(m, h, w)
        m.vis.quality.offsamples = samples
        self.cams = [m.camera(c).id for c in cams]
        self.f = [0.5 * h / np.tan(np.deg2rad(m.cam_fovy[c]) / 2) for c in self.cams]
        self.drop = np.isin(m.geom_bodyid, drop_bodies)
        self.selfie = None if robot is None else SelfFilter(robot, m, cams, h, w, self.rng)
        self.keep = ~self.drop if robot is None else np.ones(m.ngeom, bool)
        if floor is None:
            self.keep &= m.geom_type != int(mujoco.mjtGeom.mjGEOM_PLANE)
        self.hw, self.n_pix = (h, w), h * w
        v, u = np.mgrid[0:h, 0:w]
        self.uv = ((u - w / 2 + 0.5).ravel(), (h / 2 - v - 0.5).ravel())
        self.voxel = voxel

    def cloud(self, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """World points, one per occupied voxel, and the geom id each came from (the instance label)."""
        out, ids, pix = [], [], []
        self.t_sensor = 0.0  # rendering and the noise model: what the camera itself does, not perception
        for i, (cam, f) in enumerate(zip(self.cams, self.f)):
            t0 = time.perf_counter()
            self.r.update_scene(d, camera=cam)
            self.r.enable_depth_rendering()
            depth = self.r.render()
            depth = (depth if self.noise is None else self.noise(depth, self.rng)).ravel()
            self.r.disable_depth_rendering()
            self.r.enable_segmentation_rendering()
            seg = self.r.render().reshape(-1, 2)
            self.r.disable_segmentation_rendering()
            self.t_sensor += time.perf_counter() - t0
            if self.noise is not None:
                pose, prev = np.r_[d.cam_xpos[cam], d.cam_xmat[cam]], self.prev[i]
                # a camera on the robot that moved sees other points in last frame's pixels: start over
                still = prev is not None and np.abs(pose - prev[1]).max() < 1e-4
                depth, state = self._smooth(depth, prev[0] if still else None)
                self.prev[i] = (state, pose)
            geom = (seg[:, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[:, 0] >= 0)  # int(): else per element
            fly = _flying(depth.reshape(self.hw))
            if self.noise is not None:  # one pixel more: stereo fattens the near side of an edge by about that
                fly = binary_dilation(fly.reshape(self.hw)).ravel()
            ok = geom & np.isfinite(depth) & ~fly
            ok[ok] = self.keep[seg[ok, 0]]
            if self.selfie is not None:
                ok &= ~self.selfie(d, i, depth)
            elif self.noise is not None:  # self-filter with a 2 px margin: the robot's outline bleeds outwards
                robot = np.zeros(len(ok), bool)
                robot[geom] = self.drop[seg[geom, 0]]
                ok &= ~binary_dilation(robot.reshape(self.hw), iterations=2).ravel()
            z = depth[ok]
            p_cam = np.stack([self.uv[0][ok] * z / f, self.uv[1][ok] * z / f, -z], 1)
            p = d.cam_xpos[cam] + p_cam @ d.cam_xmat[cam].reshape(3, 3).T
            if self.floor is not None:  # 4 sigma of the depth noise above it, or the far floor speckles
                sigma = 0 if self.noise is None else self.noise.sigma0 + self.noise.k * z**2
                up = p[:, 2] > self.floor + 4 * sigma
                ok[ok], p = up, p[up]
            out.append(p)
            ids.append(seg[ok, 0])
            pix.append(i * ok.size + np.flatnonzero(ok))
        pts = np.vstack(out)
        key = (
            np.floor(pts / self.voxel).astype(np.int64) + 2**20
        )  # one int64 per voxel: 1D unique is ~10x faster
        _, first = np.unique((key[:, 0] << 42) | (key[:, 1] << 21) | key[:, 2], return_index=True)
        self.pix = np.concatenate(pix)[first]  # which camera pixel each point came from: masks index this
        return pts[first], np.concatenate(ids)[first]

    def _smooth(self, depth: np.ndarray, prev: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Spatial median, then a temporal filter: pixels that moved less than 3 sigma since the last frame are
        averaged into it (without it, table points 5-10 mm high kept the wrist off the grasp; alpha 0.3 cut that
        further but the object, 4 cm/s on the conveyor, lagged 3-4 mm)."""
        depth = _median3(depth.reshape(self.hw)).ravel()
        prev = depth if prev is None else prev
        with np.errstate(invalid="ignore"):  # holes are NaN on either side
            same = np.abs(depth - prev) < 3 * (self.noise.sigma0 + self.noise.k * depth**2)
            depth = np.where(same, prev + self.alpha * (depth - prev), depth)
        return depth, np.where(np.isnan(depth), prev, depth)

    def rgb(self, d: mujoco.MjData) -> np.ndarray:
        """Colour images (cams x 2h x 2w x 3) for the segmentation model: twice the depth resolution."""
        if self.r_rgb is None:
            self.r_rgb = mujoco.Renderer(self.m, 2 * self.hw[0], 2 * self.hw[1])
        out = []
        for cam in self.cams:
            self.r_rgb.update_scene(d, camera=cam)
            out.append(self.r_rgb.render())
        return np.stack(out)

    def close(self) -> None:
        # mujoco.Renderer.close frees its GL objects in whatever context is current, which is the last renderer
        # used: another camera's framebuffer went and its segmentation decoded garbage (exp/multi.py, ticking after
        # exp/drawer.py's articulate had closed its own cameras). Its own context first.
        for r in (self.r, self.r_rgb, self.selfie and self.selfie.r):
            if r is not None:
                if r._gl_context:
                    r._gl_context.make_current()
                r.close()

    def __del__(self):  # never closed (a stage that raised): mujoco's own __del__ would free in the wrong context
        try:
            self.close()
        except Exception:  # noqa: BLE001, S110  interpreter shutdown: EGL may be gone already
            pass


class SelfFilter:
    """The robot's own pixels from its model, no labels: the robot alone rendered at its joint readings from each
    camera where calibration says it is (`calib`: m and rad of hand-eye error, 3 mm and 0.3 deg, drawn once per
    episode); a pixel is the robot's if the robot covers it within `pad` px and what the camera sees there is no
    nearer than the robot's surface minus `margin` (an obstacle in front of the arm stays). realtime_urdf_filter
    works so; robot_self_filter pads the collision shapes instead. The pad covers 3 sigma of the calibration error
    at 1.5 m (4 px = 2.9 cm; 1 px = 7 mm there): with 2 px, seed 1000's 0.56 deg draw left a sliver of the arm in
    its own obstacle cloud and the arm never left home.
    ponytail: the joint readings are exact and in sync with the frame; real ones lag a few ms."""

    def __init__(self, spec: mujoco.MjSpec, m: mujoco.MjModel, cams: list[str], h: int, w: int,
                 rng: np.random.Generator, calib=(0.003, 0.005), pad: int = 4, margin: float = 0.02):  # fmt: skip
        for g in [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]:  # the robot alone
            spec.delete(g)
        own = {c.name for c in spec.cameras}
        for c in cams:  # a fixed camera where it was calibrated to be; the robot's own come with its model
            if c in own:
                continue
            k = m.camera(c).id
            q, dq = np.empty(4), np.empty(4)
            ax = rng.standard_normal(3)
            mujoco.mju_axisAngle2Quat(dq, ax / np.linalg.norm(ax), rng.normal(0, calib[1]))
            mujoco.mju_mulQuat(q, dq, m.cam_quat[k])
            spec.worldbody.add_camera(name=c, pos=m.cam_pos[k] + rng.normal(0, calib[0], 3), quat=q, fovy=m.cam_fovy[k])
        self.mr = spec.compile()
        self.dr = mujoco.MjData(self.mr)
        qr, qm = [], []  # the joint readings: the full model's joints of the same names
        for j in range(self.mr.njnt):
            n = {0: 7, 1: 4}.get(int(self.mr.jnt_type[j]), 1)  # free, ball, else slide / hinge
            a, b = self.mr.jnt_qposadr[j], m.jnt_qposadr[m.joint(self.mr.joint(j).name).id]
            qr += range(a, a + n)
            qm += range(b, b + n)
        self.qr, self.qm = np.array(qr), np.array(qm)
        self.r = mujoco.Renderer(self.mr, h, w)
        self.r.enable_depth_rendering()
        self.cams = [self.mr.camera(c).id for c in cams]
        self.far = 0.99 * self.mr.vis.map.zfar * self.mr.stat.extent
        self.hw, self.pad, self.margin = (h, w), pad, margin

    def __call__(self, d: mujoco.MjData, i: int, depth: np.ndarray) -> np.ndarray:
        """Which pixels of camera i's (raveled) depth are the robot's."""
        self.dr.qpos[self.qr] = d.qpos[self.qm]
        mujoco.mj_kinematics(self.mr, self.dr)
        mujoco.mj_camlight(self.mr, self.dr)
        self.r.update_scene(self.dr, camera=self.cams[i])
        r = self.r.render()
        r = minimum_filter(np.where(r < self.far, r, np.inf), size=2 * self.pad + 1)
        with np.errstate(invalid="ignore"):
            return (np.isfinite(r) & ~(depth.reshape(self.hw) < r - self.margin)).ravel()


class Perception:
    """Camera frames in; per frame the cloud, an obstacle instance id per point, which points are the target,
    and the target's (t, position, rotation, velocity), or None until it is first seen.

    Real path: noisy depth, filtered (DepthCams); the target found by SAM 3 from a text prompt every `t_detect`
    seconds, its answer used `latency` after the frame it saw (fixed so episodes replay exactly; the measured
    GPU time per call is kept in `det_ms`), and tracked in between by model association and ICP (Target);
    obstacle instances from geometry (Instances). The detector returns every instance matching the prompt
    (a kitchen has more than one can); the one that counts is the one nearest where the track says the target
    is, and before there is a track, where the task says it starts (`obj`'s position at the first frame: a
    human pointing at it). `gt` swaps stages for simulator truth: "depth", "pose" (body `obj` sampled at
    camera rate), "mask" (its geom id), "ids" (geom ids, floor by label).
    `track` (a dm.seg_track server url): SAM 3 only at the start and when the target is lost, a video model on
    every frame, the target's points those of its tracked id inside the model association (dm.seg_track.gate).
    """

    def __init__(self, m, cams, drop_bodies, obj, prompt, gt=(), seed=0, t_detect=2.0, latency=0.35, track=None):
        self.m, self.obj, self.prompt, self.gt, self.t_detect, self.latency = m, obj, prompt, gt, t_detect, latency
        noise = None if "depth" in gt else DepthNoise()
        self.cams = DepthCams(m, cams, drop_bodies, noise=noise, seed=seed, floor=None if "ids" in gt else 0.03)
        self.target, self.instances, self.sam = Target(body_model(m, obj)), Instances(), Sam3()
        self.est, self.pending, self.t_det, self.hint = None, None, -np.inf, None
        self.det_ms, self.t_skip = [], 0.0  # detector GPU ms per call; last frame's sensor sim + detector (s)
        self.mt = None
        if track is not None:
            from dm.seg_track import MaskTrack  # it imports this module

            self.mt = MaskTrack(self.cams, prompt, track, latency=latency)
            self.mt.det_ms = self.det_ms

    def __call__(self, d: mujoco.MjData, t: float, tool: tuple, empty: bool = False):
        """`tool`: the tool frame (position, rotation); `empty`: the gripper has closed on nothing."""
        if self.hint is None:
            self.hint = d.xpos[self.obj].copy()
        if empty and self.target.held is not None:  # it is not in the hand: find it again, now
            self.target.lose()
            self.t_det = -np.inf
        pts, ids = self.cams.cloud(d)
        self.t_skip = self.cams.t_sensor
        if "mask" in self.gt:
            tgt = ids == self.m.body_geomadr[self.obj]
            if "depth" not in self.gt and tgt.any():  # noisy edges bleed past the label: pad 1.5 cm
                tgt |= cKDTree(pts[tgt]).query(pts, distance_upper_bound=0.015)[0] < 0.015
        elif self.mt is not None:
            tgt = self._tracked(d, t, pts)
        else:
            self.t_skip += self._detect(d, t, pts)  # first: a detection arriving now seeds this frame's points
            tgt = self.target.associate(pts, t)
        if "ids" not in self.gt:
            ids = np.full(len(pts), -1)
            ids[~tgt] = self.instances(pts[~tgt])
        if "pose" in self.gt:
            p, r, e = d.xpos[self.obj].copy(), d.xmat[self.obj].reshape(3, 3).copy(), self.est
            self.est = (t, p, r, (p - e[1]) / (t - e[0]) if e is not None and t > e[0] else np.zeros(3))
        else:
            self.est = self.target.update(pts[tgt], t, tool) or self.est  # lost: keep the last until seen again
        return pts, ids, tgt, self.est

    def _tracked(self, d: mujoco.MjData, t: float, pts: np.ndarray) -> np.ndarray:
        """The target's points from the tracker: with a track, its id inside the model association; without,
        the id nearest where it was last (at first, where the task points), which starts the track. Those ids
        are the ones whose loss calls SAM 3. The tracker's time counts as the detector's (beside the loop)."""
        from dm.seg_track import MaskTrack, gate

        t1 = time.perf_counter()
        ids = self.mt(d, t, pts)
        self.t_skip += time.perf_counter() - t1
        if self.target.est is None and self.target.held is None:
            i = MaskTrack.nearest(pts, ids, self.hint if self.est is None else self.est[1])
            tgt = ids == i if i else np.zeros(len(pts), bool)
        else:
            tgt = gate(self.target.associate(pts, t), ids, self.cams.pix // self.cams.n_pix)
        mine = set(np.unique(ids[tgt & (ids > 0)]).tolist())
        if mine:
            self.mt.want = mine
        return tgt

    def _detect(self, d: mujoco.MjData, t: float, pts: np.ndarray) -> float:
        """Run the detector when due (no track, no fit for 0.5 s, or every `t_detect` s); hand the target its
        answer once `latency` has passed. Returns the wall time spent: on a robot it runs beside the loop."""
        if self.pending is not None and t >= self.pending[0]:
            self.target.detect(*self.pending[1:])
            self.pending = None
        lost = self.target.est is None or (self.target.held is None and t - self.target.t_fit > 0.5)
        if self.pending is not None or (not lost and t - self.t_det < self.t_detect):
            return 0.0
        t1 = time.perf_counter()
        labels, ms = self.sam.labels(self.cams.rgb(d), self.prompt)
        e = self.target.est or self.est
        ref = self.hint if e is None else e[1] + e[3] * (t - e[0])
        near = 0.08 if self.target.est is not None and not lost else 0.25
        inst = np.flatnonzero(labels[self.cams.pix])  # points in an instance mask; instance = (camera, label)
        key = (self.cams.pix[inst] // self.cams.n_pix) * 256 + labels[self.cams.pix[inst]]
        hit = np.zeros(len(pts), bool)
        for c in np.unique(key // 256):  # per camera, the instance nearest the reference
            ks = [k for k in np.unique(key) if k // 256 == c]
            gap = [np.linalg.norm(pts[inst[key == k]].mean(0) - ref) for k in ks]
            if min(gap) < near:
                hit[inst[key == ks[int(np.argmin(gap))]]] = True
        self.pending, self.t_det = (t + self.latency, pts[hit], t), t
        self.det_ms.append(ms)
        return time.perf_counter() - t1

    def hold(self, tool: tuple) -> None:
        if "pose" not in self.gt:
            self.target.hold(tool, self.est)

    def close(self) -> None:
        if self.mt is not None:
            self.mt.close()
        self.cams.close()


class Sam3:
    """Client of exp/sam3_server.py: every instance matching a text prompt (score >= `min_score`), as label maps
    at depth resolution (a depth pixel takes a label only if all four colour pixels have it: edges erode)."""

    def __init__(self, url: str = "http://127.0.0.1:8115", min_score: float = 0.3):
        self.url, self.min_score = url, min_score

    def labels(self, images: np.ndarray, prompt: str) -> tuple[np.ndarray, float]:
        """(labels raveled per camera and concatenated, 0 = none; GPU ms)."""
        buf = io.BytesIO()
        np.savez(buf, images=images, prompt=prompt, min_score=self.min_score)
        req = urllib.request.Request(self.url, data=buf.getvalue(), method="POST")
        for wait in (5, 15, 40, 0):  # the server may be restarting (model load ~40 s)
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    lab = np.load(io.BytesIO(r.read()))
                break
            except (urllib.error.URLError, ConnectionError):
                if not wait:
                    raise
                time.sleep(wait)
        ms, lab = float(lab["ms"]), lab["labels"]
        n, h, w = lab.shape
        quad = lab.reshape(n, h // 2, 2, w // 2, 2)
        first = quad[:, :, :1, :, :1]
        return np.where((quad == first).all((2, 4)), first[:, :, 0, :, 0], 0).reshape(-1), ms


def _median3(z: np.ndarray) -> np.ndarray:
    """Median of 3 along rows, then columns: a depth driver's spatial filter. Noise std drops to ~0.45x
    (6 -> 2.7 mm at 1.5 m), steps stay sharp, a flying pixel takes one side's depth; holes stay holes."""
    out = z
    for ax in (0, 1):
        p = np.pad(out, [(1, 1) if a == ax else (0, 0) for a in (0, 1)], mode="edge")
        a, b, c = (np.take(p, range(i, i + z.shape[ax]), axis=ax) for i in range(3))
        out = np.fmax(np.fmin(a, b), np.fmin(np.fmax(a, b), c))  # fmin/fmax: a hole next door is skipped
    return np.where(np.isnan(z), np.nan, out)


def _flying(depth: np.ndarray) -> np.ndarray:
    """Pixels on a depth discontinuity: their depth (and label) may belong to either side, so drop them."""
    pad = np.pad(depth, 1, mode="edge")
    h, w = depth.shape
    jump = np.zeros_like(depth)
    with np.errstate(invalid="ignore"):  # inf - inf where the background is out of range
        for dv, du in ((0, 1), (2, 1), (1, 0), (1, 2)):
            jump = np.fmax(jump, np.abs(pad[dv : dv + h, du : du + w] - depth))  # fmax: a hole next door is no edge
        return (jump > 0.01 + 0.01 * depth).ravel()



def outline(mask: np.ndarray, pts: np.ndarray, uv: np.ndarray, cam: np.ndarray, fx: float, deep: float = 1.0,
            step: float = 0.001) -> np.ndarray:  # fmt: skip
    """A thing's sides where one view of it ends, as points: at its outline in the image its surface runs along the
    line of sight, and stereo has no depth there (what it smears there is dropped: `_flying`). In every image row and
    column, on each side, the seen surface's last stretch (the outer quarter of the row) carried on to the ray through
    the mask's last pixel.
    A row that is a plane (1 / depth a line in the pixel, to FLAT rms) goes on in its plane: a box's top to its edge
    (seen from over it at 0.35 m the 3 mm a side that `_flying` takes: 57 mm cubes read 50-52, with it 55-56).
    Else the last stretch goes on to where the ray touches it: with g a point's gap to that ray and b half the row's
    width, g (2 - g / b) is the square of the depth left to the touch, times a constant: exactly for an ellipse as wide
    as the row (a round thing cut by the row's plane, level or steep), and for any smooth surface close to the touch
    (g << b). So its root against depth is a line, and the line's zero is the touch. Points `step` m apart from the
    row's outermost point to there, on that curve; no side where the stretch does not turn away (2 mm of depth) or
    would run on more than `deep` of the row's width.
    `pts` (N, 3): the thing's points in any frame, `uv` (N, 2) their pixels in `mask`, `cam` the camera's pose in that
    frame (optical: x right, z forward), `fx` px (square pixels).
    A bottle 56-62 mm across by its mask was 50-54 mm across by its points, seen 50-70 deg round each side of its
    front; a grasp across it was scored on the points (a margin in the 70 mm fingers that was not there) and placed on
    the seen shell's middle, the fingertips 5 mm short of its axis: they closed on its front and pushed it away.
    The thing's level extent against its true hull, 53 things seen from over them, sensor noise: within 2 mm 32 % of
    the time on rows alone and no planes (4 mm: 63 %), 41 % with both (4 mm: 72 %). From 30 deg off the vertical a column's ends are the thing's
    near foot and far top, not two sides: look from over the thing (piper-hw's OVER).
    ponytail: every edge of the mask is taken for the thing's own, wrong where something nearer hides part of it
    (then: skip an edge whose outer neighbour is nearer); each row on its own (jitter between rows: smooth where the
    rays touch)."""
    down = cam.copy()
    down[:3, 0] = cam[:3, 1]  # the image's columns: its rows, the camera's y for its x
    return np.vstack([_sides(mask, pts, uv, cam, fx, deep, step), _sides(mask.T, pts, uv[:, ::-1], down, fx, deep, step)])


FLAT = 0.001  # m rms off its plane: a row of the thing's points is a face


def _sides(mask, pts, uv, cam, fx, deep, step) -> np.ndarray:
    o, x, z = cam[:3, 3], cam[:3, 0], cam[:3, 2]
    d = (pts - o) @ z
    u, v = uv.T
    out = [np.zeros((0, 3))]
    for row in np.unique(v):
        r = np.nonzero(v == row)[0]
        ends = [(r[np.argmax(s * u[r])], s) for s in (-1, 1)]  # the row's outermost points
        runs = [mask[row, u[i] + s :: s] for i, s in ends]
        edge = [u[i] + s * (len(k) if k.all() else int(np.argmin(k))) for (i, s), k in zip(ends, runs)]  # mask's last px
        half = (edge[1] - edge[0]) / 2 / fx  # half the row's width, per m of depth
        b, a = np.polyfit(u[r], 1 / d[r], 1) if len(r) >= 5 else (0.0, 0.0)  # a plane: 1 / depth a line in the pixel
        flat = len(r) >= 5 and np.sqrt(np.mean((d[r] - 1 / (a + b * u[r])) ** 2)) < FLAT
        for (i, s), k, e in zip(ends, runs, edge):
            if k.all():  # the mask runs to the image's edge: the thing goes on, no outline here
                continue
            ray = (pts[i] - o) / d[i]  # through the row's outermost point, per m of depth
            if flat:
                ut = np.linspace(u[i], e, max(1, int(abs(e - u[i]) * d[i] / fx / step)) + 1)[1:]
                dt = 1 / (a + b * ut)
                if e != u[i] and (np.abs(dt - d[i]) < 0.03).all():
                    out.append(o + (ray + (ut - u[i])[:, None] / fx * x) * dt[:, None])
                continue
            j = r[s * (e - u[r]) <= half * fx / 2]
            if len(j) < 5 or np.ptp(d[j]) < 0.002:
                continue
            g = s * (e - u[j]) * d[j] / fx
            m, c = np.polyfit(d[j], np.sqrt(g * (2 - g / (half * d[j]))), 1)
            end = -c / m if m < 0 else np.inf  # the depth where the ray touches
            if not d[i] < end <= d[i] + deep * 2 * half * d[i]:
                continue
            t = np.r_[np.arange(d[i], end, step), end]
            g = half * t * (1 - np.sqrt(1 - np.minimum((m * t + c) ** 2 / (half * t), 1)))
            out.append(o + (ray + (e - u[i]) / fx * x) * t[:, None] - s * g[:, None] * x)
    return np.vstack(out)


def whole(mask: np.ndarray, pts: np.ndarray, uv: np.ndarray, cam: np.ndarray, fx: float, table_z: float,
          more: np.ndarray | None = None, cell: float = 0.004, reach: float = 0.05, step: float = 0.002,
          fit: float = 0.9) -> np.ndarray:  # fmt: skip
    """The far side of a thing standing on a table, which one view does not show, as points (`pts`' frame, z up; `uv`
    (N, 2) their pixels in `mask`, `cam` the camera's pose (optical), `fx` px, `more`: points of it without a pixel,
    `outline`'s).
    The seen points are a shell on the camera's side: their middle is 1-2 cm toward the camera and 1 cm high of the
    thing's (a 6 cm cube: 18 and 13 mm), and a grasp placed and checked on them closes on its near edge. Two things
    the view does say about the far side:
    Its half turn. A box at any yaw, a can upright or lying, a ball, a bowl, a bottle are the same after half a turn
    about an upright axis, and the view says where that axis stands: the seen points turned about it must fall
    inside the thing's mask, and not in front of what was seen there. An axis nearer the camera than the thing's
    own fits too (the turned shell lies inside the thing); one farther does not, the turned shell sticks out over
    the thing's outline, which the mask has to a pixel (the points end 3-4 px short of it, and a third of a ball's
    far side lies in that band). So of the axes within `reach` of the points' middle, every `step`, the farthest
    that fits as well as the best (2 % of the points less) is taken, and the points turned about it added. Nothing added where the best fits under `fit` of the points (a banana, a hammer,
    a mug's handle: no such axis).
    Its footprint. Seen from above, the thing with its half turn covers an outline (`cell` m squares with 2 points or
    more, holes filled); under that outline's edge it goes down to the table (points every `cell` m).
    Of all these, and of `more` (returned with them, first), only the points that are not in front of what was
    seen of the thing. (Not also "inside its mask": a soft cube's mask and points end 3-8 mm short of what the fingers
    meet, the turned points that stand out past it made up for that, and without them 6 of 12 soft things held
    against 8-9.)
    (An axis that fits has up to a tenth of the turned points where the camera saw through: an upright mug's rim,
    turned about an axis 1-2 cm off, lay over its hollow as a lid, 3461 points, and 18 of its 24 rim places read as
    covered; under a lying mug's outline the sides stood as high as its body beside its lower foot, a lip 16 mm
    over the foot that was taken for a wall and pinched; and 77-118 of `outline`'s own points lay over the upright
    mug's hollow, where a finger was to go: no rim grasp left, one plan in three.)
    ponytail: a thing wider above than below (a mushroom) gets sides it has not, and one hidden in part by another
    is turned about the middle of what shows; then skip hidden edges."""
    o, R = cam[:3, 3], cam[:3, :3]
    c = (pts - o) @ R
    pp = np.median(uv - fx * c[:, :2] / c[:, 2:], 0)  # the principal point, from the points' own pixels
    vm, um = np.nonzero(mask)  # the mask's own extent (a soft cube's points end 10-25 px short of its outline)
    lo = np.maximum(np.r_[um.min(), vm.min()] - 2, 0)
    seen = binary_dilation(mask[lo[1] : vm.max() + 3, lo[0] : um.max() + 3])  # (SAM's mask: 1 px inside)
    size = np.array(seen.shape[::-1])
    depth = np.full(seen.shape, np.inf)
    depth[tuple((uv - lo).T[::-1])] = c[:, 2]
    depth = depth[tuple(distance_transform_edt(~np.isfinite(depth), return_distances=False, return_indices=True))]
    near = uv.min(0) - 8 - lo, uv.max(0) + 9 - lo  # 8 px round the points' own pixels: where an axis is judged

    def hidden(t, axis=False):  # behind what was seen of the thing (5 mm); for an axis also inside its mask
        ct = (t - o) @ R
        px = np.round(pp + fx * ct[..., :2] / ct[..., 2:]).astype(int) - lo
        inside = np.all((px >= 0) & (px < size), -1)
        px = np.where(inside[..., None], px, 0)
        back = ct[..., 2] > depth[px[..., 1], px[..., 0]] - 0.005
        if axis:
            return inside & np.all((px >= near[0]) & (px < near[1]), -1) & seen[px[..., 1], px[..., 0]] & back
        return ~inside | back

    sub = pts[:: max(1, len(pts) // 400)]
    g = np.arange(-reach, reach + step / 2, step)
    axes = pts[:, :2].mean(0) + np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    turned = np.concatenate([2 * axes[:, None] - sub[:, :2], np.broadcast_to(sub[:, 2:], (len(axes), len(sub), 1))], 2)
    share = hidden(turned, axis=True).mean(1)
    shape = pts if more is None else np.vstack([pts, more])
    out = [np.zeros((0, 3))]
    if share.max() >= fit:
        back = (axes - o[:2]) @ R[:2, 2]  # how far from the camera, level
        far = share >= share.max() - 0.02
        a = axes[far & (back >= back[far].max() - step * np.linalg.norm(R[:2, 2]))].mean(0)
        out.append(np.c_[2 * a - shape[:, :2], shape[:, 2]])
        shape = np.vstack([shape, out[-1]])
    ij = np.floor(shape[:, :2] / cell).astype(int)
    o2 = ij.min(0)
    ij = tuple((ij - o2).T)
    cnt = np.zeros((ij[0].max() + 1, ij[1].max() + 1), int)
    top = np.full(cnt.shape, table_z)
    np.add.at(cnt, ij, 1)
    np.maximum.at(top, ij, shape[:, 2])
    occ = binary_fill_holes(cnt >= 2)
    top = np.where(cnt >= 2, top, grey_dilation(top, 3))  # (a filled hole: as high as what is round it)
    for i, j in np.argwhere(occ & ~binary_erosion(occ)):
        z = np.arange(table_z + cell, top[i, j] - cell / 2, cell)
        out.append(np.c_[np.tile((np.r_[i, j] + o2 + 0.5) * cell, (len(z), 1)), z])
    out = np.vstack(out if more is None else [more, *out])
    return out[hidden(out)]
