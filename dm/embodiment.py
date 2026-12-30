"""Embodiments: a robot arm from its URDF and a small config -> the MuJoCo model, the whole-body QP, IK, the gripper.

    emb = embodiment("piper")                      # a preset by name, or a JSON config file (an uploaded URDF + config)
    m, mf = emb.model()                            # meshes, joint limits, position actuators, covering spheres, sites
    rt = Realtime(emb, floor_z=-0.018)             # dm.wbc.WBC on this arm, measured joints in, next command out
    q_cmd = rt.step(q_meas, goal, cloud_pts, dt)   # rad; rt.diag: nearest obstacle, active rows, solve time

What a new arm needs (the Embodiment fields): its URDF and mesh folder; the arm's joint names (base to tool) and,
if the firmware's are narrower than the URDF's, its joint limits; the tool link with the pinch point on it (where the
pads' middle closes) and which of that link's axes is the approach and which the fingers close along; the gripper
(its finger joints and their values fully open, the open gap, the pads' size in dm.graph.PADS' layout); a wrist
camera if there is one (the link it is on, the link-from-optical-frame transform, its body's size); a home posture;
joint speed and acceleration limits. Everything else (collision spheres, sites, actuators, the QP's rows) comes from
the URDF.

Model conventions every dm caller relies on: site "pinch_site" at the pinch point with z the approach and x the
closing axis (Malo's and TidyBot's convention: dm.wbc.SetGoal.perp, dm.cells.Cell.perp = approach x closing), and
site "tcp" at the same point in the tool link's own orientation. Fingers are fixed at their open values (their joints
removed): the QP keeps the open hand off the cloud; the grip itself is the driver's (dm.hw).
The tool link's subtree (palm, fingers, camera) gets spheres sampled on its mesh surfaces (`FINE` cells) instead of
one capsule per mesh: a capsule round a flat palm or a finger bulges 1-3 cm out of it, which next to a box's wall
leaves no grasp at all.

Malo (dm/malo.py) is not on this yet. What moving it takes, all additions here, no change to dm.wbc:
- `base`: planar joints added under the root (joint_x, joint_y, joint_th; malo_spec's swerve approximation) and the
  base / torso joints in `joints`, with their own vmax and posture weights (WBC's `reg`, `posture`);
- `tools`: a second arm's tool link and pinch site (WBC's `site2`), the left arm's joints and gripper;
- `edit`: a callable MjSpec -> None for what a URDF cannot say (malo_spec's base split, pad geoms, head cameras,
  gravcomp, keyframes); malo_spec's body then becomes Malo's `edit`, and dm.duo builds its WBC from `emb.wbc()`.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np

from dm.wbc import D_WORLD, WBC, SetGoal, _damper, cloud_tree, fit_capsules, subtree

FINE = 0.012  # m: the tool subtree's surface spheres, one per cell of this size (radius <= 0.87 FINE + 2 mm)


@dataclass(frozen=True)
class Gripper:
    fingers: tuple[str, ...]  # finger joints, fixed at `open_q` in the model
    open_q: tuple[float, ...]  # their values with the fingers fully open
    max_open: float  # m between the pads, fully open
    pads: tuple  # dm.graph.PADS' layout about the pinch point: the open gap's half, pad thickness, width, ahead, behind


@dataclass(frozen=True)
class Camera:
    link: str
    T: tuple  # 4x4, link from the optical frame (z forward, x right, y down)
    box: tuple = (0.090, 0.025, 0.025)  # m, the camera body along the optical x, y, z, centred on the optical frame
    body: str | None = None  # the URDF link that is the camera's body (with its mount and plug): then no `box` is added


@dataclass(frozen=True)
class Embodiment:
    name: str
    urdf: str
    joints: tuple[str, ...]  # the arm, base to tool
    tool: str  # the link the gripper is on
    tcp: tuple  # pinch point in the tool link (m)
    approach: tuple  # tool-link axis the hand moves along into a thing
    closing: tuple  # tool-link axis the fingers close along
    gripper: Gripper
    home: tuple  # rad
    meshdir: str | None = None  # (default: the URDF's folder)
    limits: tuple | None = None  # (n, 2) rad, the firmware's when narrower than the URDF's
    camera: Camera | None = None
    vmax: float | tuple = 0.7  # rad/s
    amax: float | tuple = 2.6  # rad/s^2
    kp: float = 100.0  # position actuators (simulation only: the QP is kinematic)
    apart: tuple = ()  # (link, link) pairs the joint limits already keep apart: no self-collision rows between them
    extra: dict = field(default_factory=dict)  # preset-specific facts (e.g. the hand-eye file it was read from)

    # ---- model -----------------------------------------------------------------------------
    def spec(self, grip: bool = False) -> mujoco.MjSpec:
        """The arm as MuJoCo's spec. `grip`: the finger joints kept (a physics world that closes them: exp/nero_sim.py);
        else the fingers stand fixed open (the QP's model) and the key `home` is there."""
        txt = Path(self.urdf).read_text()
        meshdir = self.meshdir or str(Path(self.urdf).parent)
        # URDF mesh paths (package://, /web/paths) are reduced to their file names and looked up in meshdir
        tag = f'<mujoco><compiler meshdir="{meshdir}" strippath="true" fusestatic="false" discardvisual="true"/></mujoco>'
        spec = mujoco.MjSpec.from_string(re.sub(r"(<robot\b[^>]*>)", lambda mo: mo.group(1) + tag, txt, count=1))
        spec.compiler.discardvisual = False  # (the URDF's visuals are gone at parse; keep the ones made visual below)
        # fingers fixed open: each finger body moved by its open value along its joint axis, the joint removed
        for name, v in zip(self.gripper.fingers, () if grip else self.gripper.open_q):
            j = spec.joint(name)
            b = j.parent
            ax = np.empty(3)
            mujoco.mju_rotVecQuat(ax, np.asarray(j.axis, float), np.asarray(b.quat, float))
            b.pos = np.asarray(b.pos, float) + v * ax
            spec.delete(j)
        lim = self.limits if self.limits is not None else [None] * len(self.joints)
        for name, r in zip(self.joints, lim):
            j = spec.joint(name)
            if r is not None:
                j.range, j.limited = list(r), mujoco.mjtLimited.mjLIMITED_TRUE
            spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, gainprm=[self.kp] + [0] * 9,
                              biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0, -self.kp, -0.1 * self.kp] + [0] * 7)
        for g in spec.geoms:  # robot-robot contacts off (contype 2 never meets conaffinity 1): the QP keeps them apart
            g.contype, g.conaffinity = 2, 1
        for b1, b2 in self.apart:  # (dm.wbc.WBC._self_pairs skips the model's excluded pairs)
            spec.add_exclude(bodyname1=b1, bodyname2=b2)
        tool = spec.body(self.tool)
        if self.camera is not None:
            T = np.asarray(self.camera.T, float)
            if self.camera.body is None:
                spec.body(self.camera.link).add_geom(name="camera", type=mujoco.mjtGeom.mjGEOM_BOX, pos=T[:3, 3],
                                                     quat=_quat(T[:3, :3]), size=np.asarray(self.camera.box) / 2,
                                                     contype=2, conaffinity=1, rgba=[0.2, 0.2, 0.22, 1])  # fmt: skip
            # MuJoCo cameras look along -z with y up: the optical frame turned about its x
            spec.body(self.camera.link).add_camera(name="wrist", pos=T[:3, 3], quat=_quat(T[:3, :3] @ np.diag([1, -1, -1])),
                                                   fovy=42.5)  # fmt: skip
        z, c = np.asarray(self.approach, float), np.asarray(self.closing, float)
        tool.add_site(name="pinch_site", pos=self.tcp, quat=_quat(np.stack([c, np.cross(z, c), z], 1)), group=4)
        tool.add_site(name="tcp", pos=self.tcp, group=4)
        if not grip:
            spec.add_key(name="home", qpos=list(self.home), ctrl=list(self.home))
        return spec

    @cached_property
    def _models(self) -> tuple[mujoco.MjModel, mujoco.MjModel]:
        spec = self.spec()
        m0 = spec.compile()
        mesh = mujoco.mjtGeom.mjGEOM_MESH
        for b in subtree(m0, self.tool):  # the tool subtree's meshes -> surface spheres (module docstring)
            body = spec.body(m0.body(b).name)
            for g in np.flatnonzero((m0.geom_bodyid == b) & (m0.geom_type == mesh)):
                for p, r in _surface_spheres(m0, g, FINE):
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=p, size=[r, 0, 0], contype=2, conaffinity=1,
                                  group=3, rgba=[1, 0.5, 0, 0.3])  # fmt: skip
            for g in spec.geoms:
                if g.parent.name == body.name and g.type == mesh:
                    g.contype = g.conaffinity = 0
        m = spec.compile()
        mf = fit_capsules(spec).compile()
        return m, mf

    def model(self) -> tuple[mujoco.MjModel, mujoco.MjModel]:
        """(m, mf): the model and its capsule-fitted twin (dm.wbc.body_spheres' pair). Built once per embodiment."""
        return self._models

    @property
    def dof(self) -> int:
        return len(self.joints)

    def wbc(self, dt: float = 0.01, floor_z: float | None = None, support_z: float | None = None, **kw) -> WBC:
        """dm.wbc.WBC on this arm (the subtree from the first arm joint's link; the base never moves), its tool the
        pinch site, the tool subtree the fine margin (1 cm), the arm's speed and acceleration limits, and `floor_z` (a
        table under the arm) as a plane every sphere keeps off, the tool's spheres off `support_z` instead (ArmWBC)."""
        m, mf = self.model()
        root = m.body(m.jnt_bodyid[m.joint(self.joints[0]).id]).name
        w = ArmWBC(m, mf, root, list(self.joints), "pinch_site", np.asarray(self.home, float), fine_root=self.tool,
                   vmax=self.vmax, dt=dt, **kw)  # fmt: skip
        w.amax = np.broadcast_to(np.asarray(self.amax, float), (self.dof,)).copy()
        w.floor_z, w.support_z = floor_z, support_z
        return w

    # ---- kinematics -----------------------------------------------------------------------
    @cached_property
    def _d(self) -> mujoco.MjData:
        return mujoco.MjData(self.model()[0])

    def pose(self, q: np.ndarray, d: mujoco.MjData | None = None, site: str = "tcp") -> np.ndarray:
        """4x4 pose of a site (default "tcp") or, with `site=None`, of the tool link, at joint values q (rad)."""
        m = self.model()[0]
        d = self._d if d is None else d
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        T = np.eye(4)
        if site is None:
            T[:3, :3], T[:3, 3] = d.xmat[m.body(self.tool).id].reshape(3, 3), d.xpos[m.body(self.tool).id]
        else:
            T[:3, :3], T[:3, 3] = d.site_xmat[m.site(site).id].reshape(3, 3), d.site_xpos[m.site(site).id]
        return T

    def ik(self, p: np.ndarray, z: np.ndarray, x: np.ndarray | None, q0: np.ndarray, maxit: int = 200,
           restarts: int = 0, d: mujoco.MjData | None = None, usable=None) -> np.ndarray | None:  # fmt: skip
        """Joint values (rad) putting the pinch site at p with its z (approach) along `z` and its x (closing axis)
        along `x` either way (None: free), from q0; damped least squares within the joint limits; None if it does not
        converge (0.3 mm, ~0.2 deg). From q0 alone a 6-dof arm misses most grasps it can reach (Piper, recorded box:
        2 of 12 cells from the look pose, 8 with 30 random starts), so with `restarts` it also starts from that many
        fixed random postures and returns the solution nearest q0. `usable` (q -> bool, the caller's: what its
        controller can hold): the usable solution nearest q0, else the nearest. (NERO, 300 table grasps: 153 have a
        solution, 38 of those the QP can get to: the others inside its self-collision margin or on a joint limit;
        119 with the choice among 24 starts.)"""
        q = self._ik(p, z, x, q0, maxit, d)
        if not restarts or (q is not None and (usable is None or usable(q))):
            return q
        m = self.model()[0]
        seeds = np.random.default_rng(0).uniform(m.jnt_range[: self.dof, 0], m.jnt_range[: self.dof, 1], (restarts, self.dof))
        sols = ([] if q is None else [q]) + [q for s in seeds if (q := self._ik(p, z, x, s, maxit, d)) is not None]
        return min(sols, key=lambda q: (usable is not None and not usable(q), np.abs(q - q0).sum()), default=None)

    def _ik(self, p, z, x, q0, maxit, d):
        m = self.model()[0]
        d = self._d if d is None else d
        s = m.site("pinch_site").id
        lo, hi = m.jnt_range[: self.dof, 0], m.jnt_range[: self.dof, 1]
        q = np.clip(np.asarray(q0, float), lo, hi)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        k = 9 if x is not None else 6
        e, J = np.empty(k), np.empty((k, m.nv))
        best, since = np.inf, 0
        for _ in range(maxit):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.site_xmat[s].reshape(3, 3)
            sz = _skew(R[:, 2])
            e[:3], e[3:6] = d.site_xpos[s] - p, R[:, 2] - z
            if x is not None:
                sx = _skew(R[:, 0])
                e[6:] = sx @ x
            if e[:3] @ e[:3] < 9e-8 and e[3:] @ e[3:] < 9e-6:
                return q
            ee = e @ e
            best, since = (ee, 0) if ee < 0.98 * best else (best, since + 1)
            if since > 20:  # stalled (a joint limit, out of reach): no point in the rest
                return None
            mujoco.mj_jacSite(m, d, jp, jr, s)
            J[:3], J[3:6] = jp, -sz @ jr
            if x is not None:
                J[6:] = _skew(x) @ sx @ jr
            step = -J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(k), e)
            q = np.clip(q + np.clip(step, -0.1, 0.1), lo, hi)
        return None


# m the tool keeps off the plane the thing stands on. At the cloud's 1 cm the fingertips stopped 16-19 mm over the
# table and closed over a 17 mm die, a lying marker, a lying brick (0 of 6 held). The plane is known to +-4 mm.
PLANE_M = 0.004


class ArmWBC(WBC):
    """dm.wbc.WBC plus a floor plane (`floor_z`, None: none): every sphere that the joints can move up or down gets
    the same velocity damper against it as against the cloud. (A table as points needs ~15k of them within reach and
    still only bounds the plane to the grid's spacing; the plane is one row per sphere near it.) The last step's rows
    are kept (`rows`) for the diagnostics.

    `support_z`: where the thing stands on something else than the arm's floor (a shelf over its table), that plane,
    for the tool's spheres (the 1 cm margin ones, and what it carries) in place of the floor.
    ponytail: the links behind the tool only keep off the floor and the shelf's edge as the cloud has it, not off the
    shelf's top; give them the plane over the shelf's extent if a forearm ever lies on one."""

    floor_z: float | None = None
    support_z: float | None = None
    rows: tuple = (np.zeros((0, 0)), np.zeros(0))

    @property
    def plane_m(self):
        """Each sphere's margin to its plane: PLANE_M for the tool (the fingers go down round a small thing), the
        links' own."""
        return np.where(self.margin < 0.015, PLANE_M, self.margin)

    @property
    def plane(self):
        """The plane each sphere keeps off (None: none)."""
        return self.floor_z if self.support_z is None else np.where(self.margin < 0.015, self.support_z, self.floor_z)

    def collision_rows(self, m, d):
        a, b = super().collision_rows(m, d)
        if self.floor_z is not None:
            c = self.centers(d)
            gap = c[:, 2] - self.sr - self.plane
            s = np.flatnonzero(gap < D_WORLD)
            if len(s):
                jz = self.sphere_jacs(m, d, c, s)[:, 2, :]
                ok = np.abs(jz).sum(1) > 1e-9  # the first link turns about z: a zero row's push-out has no solution
                a = np.vstack([a, jz[ok]])
                b = np.concatenate([b, _damper(gap[s][ok], self.plane_m[s][ok], D_WORLD)])
        self.rows = a, b
        return a, b


class Realtime:
    """The whole-body QP on a real (or simulated) arm at the caller's rate (50-100 Hz): measured joints in, the next
    joint command out, everything in rad. The arm follows the command with a lag: the QP integrates its own command
    and keeps it within 0.05 rad of the measurement (dm.wbc.WBC.step).

    The cloud (base frame, the environment: the thing itself and the fingers' own points taken out by the caller)
    is rebuilt only when a new array arrives (camera rate, `ingest_ms`), on 1 cm voxels, without what lies within 1.5
    cm of the floor or over the tool's plane, 8 mm under that (the planes cover them), and without what lies within `free_r` of the goal (0: off). Set `free_r`
    for the last few cm in: what the mask missed of the thing (its rim, stereo bleed) is not an obstacle there."""

    def __init__(self, emb: Embodiment, floor_z: float | None = None, free_r: float = 0.0, dt: float = 0.01, **kw):
        self.emb, self.free_r = emb, free_r
        self.m, _ = emb.model()
        self.d = mujoco.MjData(self.m)
        self.wbc = emb.wbc(dt=dt, floor_z=floor_z, **kw)
        self._src, self._free = None, None
        self.diag: dict = {}

    def _see(self, pts: np.ndarray, goal: SetGoal, t: float) -> None:
        t0 = time.perf_counter()
        p = np.asarray(pts, float)
        if self.wbc.floor_z is not None:
            p = p[p[:, 2] > self.wbc.floor_z + 0.015]
        if self.wbc.support_z is not None:  # (the shelf's top; its front edge, lower, stays)
            p = p[(p[:, 2] > self.wbc.support_z + 0.015) | (p[:, 2] < self.wbc.support_z - 0.008)]
        if self.free_r > 0 and goal.pos is not None:
            p = p[np.linalg.norm(p - goal.pos, axis=1) > self.free_r]
        _, keep = np.unique(np.floor(p / 0.01).astype(np.int64), axis=0, return_index=True)
        p = p[keep] if len(keep) else np.full((1, 3), 1e3)  # (an empty cloud: one point far away)
        self.wbc.see(cloud_tree(p), t)
        self._src = pts
        self._free = (self.free_r, None if goal.pos is None else goal.pos.copy())
        self.diag["ingest_ms"] = 1e3 * (time.perf_counter() - t0)
        self.diag["ingests"] = self.diag.get("ingests", 0) + 1
        self.diag["cloud_n"] = len(p)

    def step(self, q_meas: np.ndarray, goal: SetGoal, cloud_pts_base: np.ndarray | None, dt: float,
             t: float | None = None) -> np.ndarray:  # fmt: skip
        t0 = time.perf_counter()
        t = time.monotonic() if t is None else t
        if cloud_pts_base is not None:
            fr, fp = self._free or (None, None)
            moved = self.free_r != fr or (self.free_r > 0 and goal.pos is not None and (fp is None or np.linalg.norm(goal.pos - fp) > 0.01))
            if cloud_pts_base is not self._src or moved:
                self._see(cloud_pts_base, goal, t)
        t1 = time.perf_counter()
        w, m, d = self.wbc, self.m, self.d
        d.qpos[w.qadr] = q_meas
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        w.dt = dt
        if w.q_cmd is None:
            w.q_cmd = np.asarray(q_meas, float).copy()
        dq = w.step(m, d, goal)
        a, b = w.rows
        c = w.centers(d)
        gap = np.inf
        if w.cloud is not None:
            gap = float((w.cloud.query(c, distance_upper_bound=1.0)[0] - w.sr).min())
        if w.floor_z is not None:
            gap = min(gap, float((c[:, 2] - w.sr - w.plane).min()))
        self.diag.update(step_ms=1e3 * (time.perf_counter() - t1), total_ms=1e3 * (time.perf_counter() - t0),
                         solve_ms=1e3 * w.prof[4], flag=int(w.prof[5]), rows=len(b),
                         active=int(np.sum(a @ dq <= b + 1e-6)) if len(b) else 0, min_dist=gap, err=float(w.err[0]))  # fmt: skip
        return w.q_cmd.copy()


class Route:
    """A planned grasp for Realtime, one goal per tick: the joint waypoints (`path`, from dm.grip's candidate) as
    joint-space goals one after another, each waypoint's posture the null space's (the QP's cloud rows stay on
    throughout: the plan saw one frame, the QP sees every one); then the straight line in as a Cartesian goal on the
    grasp, `free_r` set on the Realtime once the pinch is within `free_from` of it.

        route = Route(cand)                           # cand["path"], cand["pos"], ["approach"], ["closing"], ["q_grasp"]
        while not route.done:
            q_cmd = rt.step(q, route.goal(rt, q), cloud, dt)

    A waypoint is passed within `tol` (rad, every joint) of it, the last one (the line's start) within `tol` / 3;
    the grasp is reached within 3 mm. `stage`: "path i/n", "in", "done"."""

    def __init__(self, cand: dict, tol: float = np.radians(6), free_r: float = 0.03, free_from: float = 0.04):
        self.wps = [np.asarray(q, float) for q in cand["path"][1:]]  # (path[0] is where the arm was)
        self.pos, self.a = np.asarray(cand["pos"], float), np.asarray(cand["approach"], float)
        self.perp = np.cross(self.a, np.asarray(cand["closing"], float))
        self.q_grasp = np.asarray(cand["q_grasp"], float)
        self.tol, self.free_r, self.free_from = tol, free_r, free_from
        self.k, self.done = 0, False

    @property
    def stage(self) -> str:
        return "done" if self.done else f"path {self.k + 1}/{len(self.wps)}" if self.k < len(self.wps) else "in"

    def goal(self, rt: Realtime, q: np.ndarray) -> SetGoal:
        while self.k < len(self.wps):
            last = self.k == len(self.wps) - 1
            if np.abs(q - self.wps[self.k]).max() > (self.tol / 3 if last else self.tol):
                return SetGoal(None, posture=self.wps[self.k])
            self.k += 1
        x = rt.emb.pose(q, site="pinch_site")[:3, 3]
        rt.free_r = self.free_r if np.linalg.norm(x - self.pos) < self.free_from else 0.0
        self.done = bool(np.linalg.norm(x - self.pos) < 0.003)
        return SetGoal(self.pos, self.a, np.radians(5), perp=self.perp, posture=self.q_grasp)


# ---- presets --------------------------------------------------------------------------------
PIPER_URDF = Path(os.environ.get("PIPER_URDF", Path(__file__).parents[1] / "assets/piper_description.urdf"))
PIPER_HAND_EYE = Path(os.environ.get("PIPER_HAND_EYE", Path(__file__).parents[1] / "config/handeye_piper.json"))


def piper() -> Embodiment:
    """AgileX Piper 6-DoF with its parallel gripper and a wrist D435i (hand-eye: PIPER_HAND_EYE, gripper_base from the
    colour optical frame). Limits: the firmware's (j5 4 deg inside the URDF's). Pads from link7's mesh: the fingers
    open to 7 cm; a finger's inner face is flat over its whole 7.3 cm from the tip to the palm, 2.6 cm wide and 1 cm
    thick over its last 3 cm, wider and thicker toward the palm. So the "pads" (dm.graph.PADS' layout) are the whole
    fingers: from 1.8 cm ahead of the pinch point (11.8 cm along the gripper base's z) to 5.5 cm behind it, where the
    gripper base begins: dm.graph's palm box (behind the pads) is then the real palm, not the fingers' own roots."""
    lim = np.radians([(-150, 150), (0, 180), (-170, 0), (-100, 100), (-66, 66), (-120, 120)])
    cam = None
    if PIPER_HAND_EYE.exists():
        cam = Camera("gripper_base", tuple(map(tuple, json.loads(PIPER_HAND_EYE.read_text())["tip_from_camera"])))
    return Embodiment(
        name="piper",
        urdf=str(PIPER_URDF),
        meshdir=str(PIPER_URDF.parent.parent / "meshes"),
        joints=tuple(f"joint{i}" for i in range(1, 7)),
        limits=tuple(map(tuple, lim)),
        tool="gripper_base",
        tcp=(0.0, 0.0, 0.118),
        approach=(0.0, 0.0, 1.0),
        closing=(0.0, 1.0, 0.0),
        gripper=Gripper(("joint7", "joint8"), (0.035, -0.035), 0.070, (0.035, 0.010, 0.026, 0.018, 0.055)),
        camera=cam,
        home=tuple(np.radians([-4.54, 29.32, -38.06, 6.32, 58.32, -4.79])),  # the look pose
        vmax=np.radians(80.0),  # what the arm follows smoothly as a stream (the console ran these for a week)
        amax=np.radians(300.0),
        extra={"hand_eye": str(PIPER_HAND_EYE), "tip": 0.136},
    )


NERO_HOME = (0.0, -86.0, 0.0, 121.0, 0.0, 0.0, 70.0)  # deg, the look pose, the arm folded back over its base (upper arm back, forearm up, hand level): the camera about 38 deg below level toward -x (the side joint 4 bends to)
NERO_URDF = Path(os.environ.get("NERO_URDF", Path(__file__).parents[1] / "assets/nero_gripper.urdf"))
NERO_MESHES = Path(os.environ.get("NERO_MESHES", Path(__file__).parents[1] / "assets/meshes"))
NERO_HAND_EYE = Path(os.environ.get("NERO_HAND_EYE", Path(__file__).parents[1] / "config/handeye_nero.json"))  # not the Piper's: that one holds the Piper's joint-zero error (7 deg)


def nero() -> Embodiment:
    """AgileX NERO 7-DoF with the Piper's gripper and wrist D435i on its flange (dm/nero_gripper.urdf: the tool link
    is the Piper's gripper_base frame, so the pinch point, pads and hand-eye are the Piper preset's). Limits: the
    URDF's, which are the firmware's (pyAgxArm's ROBOT_JOINT_LIMIT_PRESET_RAD). Joints 6 and 7 are the wrist's two
    bends (the tool axis is perpendicular to joint 7's), joint 5 its roll.

    `apart`: links 5 and 6 against the gripper. Only joints 6 and 7 move between them, and over those joints' whole
    range the meshes stay 7-24 mm apart (surface-sampled at 2 mm), while link 5's covering spheres (r up to 79 mm)
    reach the gripper's from joint 7 = 51 deg on: with those rows the QP held joint 7 under 60 deg and took the
    folded rest posture for a collision."""
    p = piper()
    cam = p.camera
    if NERO_HAND_EYE.exists():  # (the body, bracket and plug are the URDF's wrist_camera link: not in `apart`)
        cam = Camera("gripper_base", tuple(map(tuple, json.loads(NERO_HAND_EYE.read_text())["tip_from_camera"])), body="wrist_camera")
    return Embodiment(
        name="nero",
        urdf=str(NERO_URDF),
        meshdir=str(NERO_MESHES),
        joints=tuple(f"joint{i}" for i in range(1, 8)),
        tool="gripper_base",
        tcp=p.tcp,
        approach=p.approach,
        closing=p.closing,
        gripper=Gripper(("finger_joint1", "finger_joint2"), p.gripper.open_q, p.gripper.max_open, p.gripper.pads),
        camera=cam,
        home=tuple(np.radians(NERO_HOME)),
        vmax=np.radians(60.0),
        amax=np.radians(200.0),
        extra={**p.extra, "hand_eye": str(NERO_HAND_EYE)},
        apart=(*((a, b) for a in ("link5", "link6") for b in ("gripper_base", "finger1", "finger2")), ("link6", "wrist_camera")),
    )


PRESETS = {"piper": piper, "nero": nero}


def embodiment(name: str) -> Embodiment:
    """A preset by name, or a JSON file of Embodiment's fields (gripper and camera as nested objects; camera.T a 4x4
    list) next to an uploaded URDF (relative paths are taken from the JSON's folder)."""
    if name in PRESETS:
        return PRESETS[name]()
    path = Path(name)
    cfg = json.loads(path.read_text())
    for k in ("urdf", "meshdir"):
        if cfg.get(k) and not Path(cfg[k]).is_absolute():
            cfg[k] = str(path.parent / cfg[k])
    cfg["gripper"] = Gripper(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg["gripper"].items()})
    if cfg.get("camera"):
        cfg["camera"] = Camera(**{k: tuple(map(tuple, v)) if k == "T" else tuple(v) if isinstance(v, list) else v
                                  for k, v in cfg["camera"].items()})  # fmt: skip
    for k in ("joints", "tcp", "approach", "closing", "home", "limits"):
        if isinstance(cfg.get(k), list):
            cfg[k] = tuple(tuple(v) if isinstance(v, list) else v for v in cfg[k])
    return Embodiment(**cfg)


# ---- helpers --------------------------------------------------------------------------------
def _quat(R: np.ndarray) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def _surface_spheres(m: mujoco.MjModel, g: int, cell: float) -> list[tuple[np.ndarray, float]]:
    """Spheres covering a mesh geom's surface (body frame): points sampled on its triangles every ~cell/4, one sphere
    per cell-sized voxel at their centroid, its radius their farthest + 2 mm (the samples' spacing)."""
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    f = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    v = m.geom_pos[g] + v @ rot.reshape(3, 3).T
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    n = np.maximum(1, np.ceil(area / (cell / 4) ** 2)).astype(int)
    k = np.repeat(np.arange(len(tri)), n)
    r = rng.random((len(k), 2))
    r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
    p = np.vstack([v, tri[k, 0] + r[:, :1] * (tri[k, 1] - tri[k, 0]) + r[:, 1:] * (tri[k, 2] - tri[k, 0])])
    _, inv = np.unique(np.floor(p / cell).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    out = []
    for i in range(inv.max() + 1):
        q = p[inv == i]
        c = q.mean(0)
        out.append((c, float(np.linalg.norm(q - c, axis=1).max()) + 0.002))
    return out
