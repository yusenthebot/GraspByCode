"""Reactive whole-body controller: one small QP per control tick.

Goals are sets, not poses: a tool position, an approach axis that may sit anywhere in a cone,
and optionally a closing axis that must stay perpendicular to a direction. Whatever the goal
leaves free (yaw about the approach axis, which joints move, base vs arm) the QP may use.
Obstacles arrive as a point cloud; every robot sphere near it gets a velocity-damper row, so
the arm slows, slides around or backs off from what the cameras see, at control rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import time

import daqp
import mujoco
import numpy as np
from scipy.spatial import cKDTree

G = mujoco.mjtGeom


@dataclass
class SetGoal:
    pos: np.ndarray | None  # None: a straight joint-space move to `posture` (what the layer above predicted)
    approach: np.ndarray | None = None  # tool z must lie within `cone` of this
    cone: float = np.deg2rad(10.0)
    perp: np.ndarray | None = None  # tool x (closing axis) must stay perpendicular to this
    vel: np.ndarray | None = None  # feed-forward velocity of a moving target (from the tracker)
    posture: np.ndarray | None = None  # joint configuration the null space drifts to (default: home)
    axis: np.ndarray | None = None  # the tool-frame axis that `approach` and `cone` apply to (default: tool z)
    weight: float = 1.0  # of this tool's rows: a hand holding something open outranks the other hand's goal
    # (k, 3) world directions the tool gives along (a remote-centre compliance): there the joints may lead the
    # measured position by `lead` m at most, so a push along them moves the hand (the servos push back with about their
    # stiffness x lead) while across them it stays as stiff as ever; unpushed it still holds its goal there. (Weighting
    # the error there down instead let the other hand's moves, through the shared lift and waist, drag it 1-2 cm.)
    give: np.ndarray | None = None
    lead: float = 0.001


def cloud_tree(pts: np.ndarray) -> cKDTree:
    """The obstacle cloud's KD-tree for WBC.see and Duo.kin_rollout: sliding-midpoint splits, not the median ones
    cKDTree builds by default (on PLAN 20's 50k-point clouds a query of 105 spheres took 25 us, not 222; the same
    nearest distances)."""
    return cKDTree(pts, balanced_tree=False, compact_nodes=False)


def fit_capsules(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Replace every colliding mesh geom with the capsule MuJoCo fits to it (controller model only)."""
    for g in spec.geoms:
        if g.type == G.mjGEOM_MESH and (g.contype or g.conaffinity):
            g.type = G.mjGEOM_CAPSULE
    return spec


def subtree(m: mujoco.MjModel, root: str) -> list[int]:
    ids = [m.body(root).id]
    for b in range(ids[0] + 1, m.nbody):  # bodies are stored depth-first
        if m.body_parentid[b] in ids:
            ids.append(b)
    return ids


def _mesh_points(m: mujoco.MjModel, g: int, n: int = 2000) -> np.ndarray:
    """A mesh geom's vertices and n points on its triangles (by area), in its body's frame."""
    mid = m.geom_dataid[g]
    v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    v = m.geom_pos[g] + v @ rot.reshape(3, 3).T
    tri = v[m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    k, r = rng.choice(len(tri), n, p=area / area.sum()), rng.random((n, 2))
    r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
    return np.vstack([v, tri[k, 0] + r[:, :1] * (tri[k, 1] - tri[k, 0]) + r[:, 1:] * (tri[k, 2] - tri[k, 0])])


def _ball(p: np.ndarray) -> tuple[np.ndarray, float]:
    """A ball round the points p, within a few percent of the smallest (Badoiu-Clarkson): centre, radius."""
    c = (p.min(0) + p.max(0)) / 2
    for k in range(50):
        c = c + (p[np.linalg.norm(p - c, axis=1).argmax()] - c) / (k + 2)
    return c, float(np.linalg.norm(p - c, axis=1).max())


def body_spheres(
    m: mujoco.MjModel, mf: mujoco.MjModel, bodies: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spheres covering the colliding geoms of `bodies`, as (body id, offset in body frame, radius).

    Spheres sit on the spine of the capsule MuJoCo fits to each geom (`mf`). A mesh's are then moved off it: each
    the smallest ball round the part of the surface nearest it, the parts and the balls refitted in turn (the NERO's
    forearm links bend: on the spine and grown to the slice's farthest vertex the balls stood 44 and 48 mm off links 3
    and 5 at the 95th percentile, radii to 79 mm; like this 20 and 26 mm, to 49 mm, as many balls).
    """
    sb, so, sr = [], [], []
    for g in range(mf.ngeom):
        if mf.geom_bodyid[g] not in bodies or not (mf.geom_contype[g] or mf.geom_conaffinity[g]):
            continue
        t, s = G(mf.geom_type[g]), mf.geom_size[g]
        if t == G.mjGEOM_SPHERE:
            axis, r, h = 2, s[0], 0.0
        elif t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
            axis, r, h = 2, s[0], s[1]
        elif t == G.mjGEOM_BOX:
            axis = int(np.argmax(s))
            r, h = np.hypot(*np.delete(s, axis)), s[axis]
        else:
            continue
        rot = np.empty(9)
        mujoco.mju_quat2Mat(rot, mf.geom_quat[g])
        spine = mf.geom_pos[g] + np.outer(
            np.linspace(-h, h, int(np.ceil(h / r)) + 1 if h > 0 else 1), rot.reshape(3, 3)[:, axis]
        )
        rad = np.full(len(spine), r)
        if G(m.geom_type[g]) == G.mjGEOM_MESH:
            v = _mesh_points(m, g)
            for _ in range(10):
                near = np.linalg.norm(v[:, None] - spine[None], axis=2).argmin(1)
                spine = np.array([_ball(v[near == i])[0] for i in np.unique(near)])
            near = np.linalg.norm(v[:, None] - spine[None], axis=2).argmin(1)
            rad = np.array([_ball(v[near == i])[1] for i in range(len(spine))]) + 0.002
        sb += [mf.geom_bodyid[g]] * len(spine)
        so.append(spine)
        sr.append(rad)
    return np.array(sb), np.vstack(so), np.concatenate(sr)


class WBC:
    """Velocity-level QP over the listed 1-dof joints (base slides/hinge + arm).

    ponytail: Python + daqp holds 500 Hz (p99 0.75-1.1 ms); 1 kHz wants the same QP in C++ (Pinocchio + daqp).
    ponytail: 1-dof joints only; a floating base (humanoid) needs quaternion integration via mj_integratePos.
    """

    def __init__(
        self,
        m: mujoco.MjModel,
        mf: mujoco.MjModel,
        root: str,
        joints: list[str],
        site: str,
        home: np.ndarray,
        fine_root: str | None = None,
        vmax: np.ndarray | float = 1.2,
        reg: np.ndarray | float = 1e-3,
        posture: np.ndarray | float = 1e-2,
        dt: float = 0.002,
        qpos: np.ndarray | None = None,  # where the joints not in `joints` are held (default: qpos0)
        site2: str | None = None,  # a second tool (the other arm), steered by step(..., goal2)
    ):
        jid = [m.joint(j).id for j in joints]
        assert all(
            mujoco.mjtJoint(m.jnt_type[j]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
            for j in jid
        )
        self.dof = np.array([m.jnt_dofadr[j] for j in jid])
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.act = np.array(
            [np.flatnonzero((m.actuator_trntype == 0) & (m.actuator_trnid[:, 0] == j))[0] for j in jid]
        )
        lim = m.jnt_limited[jid].astype(bool)
        self.qmin = np.where(lim, m.jnt_range[jid, 0], -np.inf)
        self.qmax = np.where(lim, m.jnt_range[jid, 1], np.inf)
        n = len(jid)
        self.vmax, self.dt, self.home = np.broadcast_to(vmax, n), dt, home
        self.reg, self.wpost = np.diag(np.broadcast_to(reg, n)), np.broadcast_to(posture, n)
        self.site = m.site(site).id
        self.site2 = None if site2 is None else m.site(site2).id
        self.tool_body = int(m.site_bodyid[self.site])
        self.sb, self.so, self.sr = body_spheres(m, mf, subtree(m, root))
        # per body, a ball round its own spheres (offset in the body frame, radius): what is farther than D_WORLD from a
        # body's ball or D_SELF between two balls has no sphere near it, so no sphere of it is queried (PLAN 22)
        self._s0 = len(self.sb)  # (attached spheres come after these and are always queried)
        self._bodies, self._binv = np.unique(self.sb, return_inverse=True)
        lo = np.array([self.so[self.sb == b].min(0) for b in self._bodies])
        hi = np.array([self.so[self.sb == b].max(0) for b in self._bodies])
        self._bo = (lo + hi) / 2
        self._br = np.array([(np.linalg.norm(self.so[self.sb == b] - o, axis=1) + self.sr[self.sb == b]).max()
                             for b, o in zip(self._bodies, self._bo)])  # fmt: skip
        self._pairs_of = None  # (the pairs array the body-pair index is for: exp/real.py's free_wrists replaces it)
        # each body's chain over the controlled dofs and its tree's root (mj_jac's terms, for sphere_jacs at once)
        self._chain = np.array([[dof in _chain_dofs(m, b) for dof in self.dof] for b in range(m.nbody)])
        self._root = m.body_rootid.copy()
        fine = [b for r in ([fine_root] if isinstance(fine_root, str) else fine_root or []) for b in subtree(m, r)]
        # The spheres cover every mesh vertex, so the margins only absorb tracking error and cloud sampling.
        self.margin = np.where(np.isin(self.sb, fine), 0.01, 0.02)
        self.cloud: cKDTree | None = None
        self.seen: list[tuple[float, cKDTree]] = []
        # obstacles closing in get out of the way of (`_closing`). Off: a hand committed to the last cm of a grasp, its
        # camera 12-20 cm from the things: what the cloud gained from one frame to the next read as an obstacle coming
        # at the fingers at 0.6 m/s, and the hand backed 1-4 cm off its grasp (7 of 30 things at a 3 s descend)
        self.anticipate = True
        self.q_cmd: np.ndarray | None = None
        # (opt-in, PLAN 16 step 6) joint acceleration bounds (n,) per second: each step's speeds within amax * dt of the
        # last step's, so a goal that jumps ramps the joints up instead of commanding vmax within one 2 ms step
        self.amax: np.ndarray | None = None
        self.dq_prev: np.ndarray | None = None
        self.n_att = 0
        self.pairs = self._self_pairs(m, qpos)
        # the last step's wall time by part (s): task rows, sphere kinematics + Jacobians, cloud distances, self pairs and
        # stacking, the daqp solve; then daqp's exit flag (< 0: no solution, every joint stopped)
        self.prof = np.zeros(6)
        self.err = np.full(2, np.nan)  # the last step's tool position errors (m; nan: no position goal)

    # ---- geometry -------------------------------------------------------------------------
    def centers(self, d: mujoco.MjData) -> np.ndarray:
        return d.xpos[self.sb] + np.einsum("nij,nj->ni", d.xmat[self.sb].reshape(-1, 3, 3), self.so)

    def _self_pairs(self, m: mujoco.MjModel, qpos: np.ndarray | None) -> np.ndarray:
        """Sphere pairs to keep apart: skip same/adjacent bodies, body pairs the model excludes from contact,
        pairs already touching at home, and pairs the QP cannot move apart (moved by the same controlled joints,
        e.g. the torso and an arm that is not in `joints`: a zero row whose push-out could never be met)."""
        d = mujoco.MjData(m)
        if qpos is not None:
            d.qpos[:] = qpos
        d.qpos[self.qadr] = self.home
        mujoco.mj_kinematics(m, d)
        c = self.centers(d)
        i, j = np.triu_indices(len(c), 1)
        b1, b2 = self.sb[i], self.sb[j]
        near = (b1 == b2) | (m.body_parentid[b1] == b2) | (m.body_parentid[b2] == b1)
        ex = m.exclude_signature
        ex = (np.minimum(ex >> 16, ex & 0xFFFF) << 16) | np.maximum(ex >> 16, ex & 0xFFFF)
        excluded = np.isin((np.minimum(b1, b2) << 16) | np.maximum(b1, b2), ex)
        moved_by = {b: frozenset(_chain_dofs(m, b)) & frozenset(self.dof) for b in np.unique(self.sb)}
        group = {s: k for k, s in enumerate(set(moved_by.values()))}
        g = np.array([group[moved_by[b]] for b in self.sb])
        gap = np.linalg.norm(c[i] - c[j], axis=1) - self.sr[i] - self.sr[j]
        keep = ~near & ~excluded & (g[i] != g[j]) & (gap > 0.02)
        return np.stack([i[keep], j[keep]], 1)

    def attach(self, d: mujoco.MjData, centers: np.ndarray, radius: float, body: int | None = None) -> None:
        """A carried object becomes part of the robot: spheres fixed on the tool body (or `body`: the other hand)."""
        b = self.tool_body if body is None else body
        off = (centers - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
        self.sb = np.append(self.sb, [b] * len(off))
        self.so = np.vstack([self.so, off])
        self.sr = np.append(self.sr, [radius] * len(off))
        self.margin = np.append(self.margin, [0.01] * len(off))
        self.n_att += len(off)

    def detach(self) -> None:
        if self.n_att:
            k = -self.n_att
            self.sb, self.so, self.sr, self.margin = self.sb[:k], self.so[:k], self.sr[:k], self.margin[:k]
            self.n_att = 0

    def see(self, tree: cKDTree, t: float) -> None:
        """New obstacle cloud; one about 0.1 s older is kept to tell which obstacles are closing in."""
        self.seen.append((t, tree))
        while len(self.seen) > 2 and t - self.seen[1][0] >= 0.1:
            self.seen.pop(0)
        self.cloud = tree

    # ---- control --------------------------------------------------------------------------
    def sphere_jacs(self, m: mujoco.MjModel, d: mujoco.MjData, c: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """(len(idx),3,n) translational Jacobians of the spheres `idx` (centres c of all): mj_jac's sum over each body's
        chain of the dofs' motion axes (d.cdof: angular, linear about the tree's centre of mass), all spheres at once
        (one mj_jacBody per body took 2x as long; the same to 1e-15)."""
        sb = self.sb[idx]
        cd = d.cdof[self.dof]
        off = c[idx] - d.subtree_com[self._root[sb]]
        j = cd[None, :, 3:] + np.cross(cd[None, :, :3], off[:, None, :])  # (N, n, 3)
        return (j * self._chain[sb][:, :, None]).transpose(0, 2, 1)

    def step(self, m: mujoco.MjModel, d: mujoco.MjData, goal: SetGoal, goal2: SetGoal | None = None) -> np.ndarray:
        """`goal2` (pos required) is the second tool's: both share the base, lift and waist, the null-space
        posture is `goal`'s."""
        t0 = time.perf_counter()
        q = d.qpos[self.qadr]
        if self.q_cmd is None:
            self.q_cmd = q.copy()
        n = len(self.dof)
        rows, errs, ws = [], [], []
        if goal.pos is None:
            v = 4.0 * (goal.posture - q)  # straight in q at <= half the limits: what the layer above predicted (scaled by
            free = self.vmax > 0  # the joints that may move: a locked one, vmax 0, stays where its bounds hold it)
            rows, errs, ws = [np.eye(n)], [v / max(1.0, np.max(np.abs(v[free]) / (0.5 * self.vmax[free]), initial=0.0))], [1.0]
        self.err[:] = np.nan
        self._tool_rows(m, d, self.site, goal, rows, errs, ws, 0)
        if goal2 is not None:
            self._tool_rows(m, d, self.site2, goal2, rows, errs, ws, 1)
        h = self.reg + np.diag(self.wpost)
        f = -self.wpost * ((self.home if goal.posture is None else goal.posture) - q)
        for jt, e, w in zip(rows, errs, ws):
            h += w * jt.T @ jt
            f -= w * jt.T @ e

        # clipped both ways: a joint pushed past its limit (a weak wrist pressed on the table) is brought back at up
        # to vmax; unclipped, lo > hi, the QP has no solution and every joint stops until it comes back by itself
        lo = np.clip(0.5 * (self.qmin - q) / self.dt, -self.vmax, self.vmax)
        hi = np.clip(0.5 * (self.qmax - q) / self.dt, -self.vmax, self.vmax)
        if self.amax is not None:  # (from rest the first time; a joint limit wins over the acceleration bound)
            prev = np.zeros(n) if self.dq_prev is None else self.dq_prev
            lo = np.minimum(np.maximum(lo, prev - self.amax * self.dt), hi)
            hi = np.maximum(np.minimum(hi, prev + self.amax * self.dt), lo)
        self.prof[0] = time.perf_counter() - t0
        a_mat, b_lo = self.collision_rows(m, d)
        bl = np.concatenate([lo, b_lo])
        bu = np.concatenate([hi, np.full(len(b_lo), 1e30)])
        sense = np.concatenate([np.zeros(n), np.full(len(b_lo), 8)]).astype(np.int32)
        t0 = time.perf_counter()
        dq, _, flag, _ = daqp.solve(h, f, a_mat, bu, bl, sense)
        self.prof[4:] = time.perf_counter() - t0, flag
        if flag < 0:
            dq = np.zeros(n)
        if self.amax is not None:
            self.dq_prev = dq
        self.q_cmd = np.clip(self.q_cmd + dq * self.dt, q - 0.05, q + 0.05)
        for site, g in ((self.site, goal), (self.site2, goal2)):
            if g is not None and g.give is not None:
                self._give(m, d, site, g, q)
        d.ctrl[self.act] = self.q_cmd
        return dq

    def _tool_rows(self, m, d, site: int, goal: SetGoal, rows: list, errs: list, ws: list, k: int = 0) -> None:
        """Append one tool's task rows: position (unless goal.pos is None), approach cone, closing axis."""
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, site)
        jp, jr = jp[:, self.dof], jr[:, self.dof]
        x = d.site_xpos[site]
        rot = d.site_xmat[site].reshape(3, 3)
        if goal.pos is not None:
            self.err[k] = np.linalg.norm(goal.pos - x)
            ff = 0.0 if goal.vel is None else goal.vel
            rows.append(jp)
            errs.append(_clip(ff + 4.0 * (goal.pos - x), 0.5))
            ws.append(goal.weight)
        if goal.approach is not None:
            a = rot[:, 2] if goal.axis is None else rot @ goal.axis
            ang = np.arccos(np.clip(a @ goal.approach, -1, 1))
            ax = np.cross(a, goal.approach)
            ax /= np.linalg.norm(ax) + 1e-9
            rows.append((np.eye(3) - np.outer(a, a)) @ jr)  # turning about that axis stays free
            errs.append(3.0 * max(ang - goal.cone + np.deg2rad(1.0), 0.0) * ax)  # aim 1 deg inside the cone
            ws.append(0.3 * goal.weight)
        if goal.perp is not None:
            c = rot[:, 0]
            rows.append(np.cross(c, goal.perp)[None] @ jr)
            errs.append(np.array([-3.0 * (c @ goal.perp)]))
            ws.append(0.3 * goal.weight)

    def wrench(self, m: mujoco.MjModel, d: mujoco.MjData, site: int, cols: np.ndarray) -> np.ndarray:
        """What pushes on the tool (force, moment about the site; world frame) as the joints `cols` (into the WBC's
        joints) feel it: their servos hold it, actuator_force = -J^T w (gravity compensated), least squares. A real arm
        reads the same off its joint torques or motor currents."""
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, site)
        j = np.vstack([jp, jr])[:, self.dof[cols]]
        return -np.linalg.lstsq(j.T, d.actuator_force[self.act[cols]], rcond=None)[0]

    def _give(self, m, d, site: int, goal: SetGoal, q: np.ndarray) -> None:
        """Along goal.give the commanded joints' lead over the measured ones, seen at the tool, held within goal.lead:
        the excess is taken back by the least motion of the tool's own joints (free to move, and with two tools not
        moving the other one: taken back through the base too, it rolled the base and dragged the other hand's held part
        1.5 cm). Pushed along a give direction the hand moves and the command follows; across, the lead stays."""
        jp, jo = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, None, site)
        j = jp[:, self.dof]
        own = self.vmax > 0
        if self.site2 is not None:
            mujoco.mj_jacSite(m, d, jo, None, self.site2 if site == self.site else self.site)
            own &= ~np.abs(jo[:, self.dof]).any(0)
        c = np.linalg.qr(np.atleast_2d(goal.give).T)[0].T  # orthonormal rows
        lead = c @ (j @ (self.q_cmd - q))
        over = lead - np.clip(lead, -goal.lead, goal.lead)
        if np.any(over):
            j = j[:, own]
            self.q_cmd[own] -= j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(3), c.T @ over)

    def collision_rows(self, m: mujoco.MjModel, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Velocity dampers n.J dq >= -xi (gap - margin)/(d_infl - margin), a firm push-out inside the margin. Only
        the spheres of bodies whose ball is near the cloud are queried, only the pairs of balls near each other
        computed, and only the spheres in a row get a Jacobian (the rows and their order as if all were)."""
        t0 = time.perf_counter()
        c = self.centers(d)
        xb = d.xpos[self._bodies] + np.einsum("bij,bj->bi", d.xmat[self._bodies].reshape(-1, 3, 3), self._bo)
        s = np.zeros(0, int)
        if self.cloud is not None:
            dist, idx = self._near(c)
            gap = dist - self.sr
            s = np.flatnonzero(gap < D_WORLD)
            dist, idx, gap = dist[s], idx[s], gap[s]
        if self.pairs is not self._pairs_of:  # (each pair's body pair)
            bi, bj = self._binv[self.pairs[:, 0]], self._binv[self.pairs[:, 1]]
            u, self._pb = np.unique(bi * len(self._bodies) + bj, return_inverse=True)
            self._bpi, self._bpj, self._pairs_of = u // len(self._bodies), u % len(self._bodies), self.pairs
        gb = np.linalg.norm(xb[self._bpi] - xb[self._bpj], axis=1) - self._br[self._bpi] - self._br[self._bpj]
        i, j = self.pairs[np.flatnonzero((gb < D_SELF + 1e-9)[self._pb])].T
        diff = c[i] - c[j]
        dp = np.linalg.norm(diff, axis=1)
        gp = dp - self.sr[i] - self.sr[j]
        k = np.flatnonzero((gp < D_SELF) & (dp > 1e-9))
        i, j, diff, dp, gp = i[k], j[k], diff[k], dp[k], gp[k]
        need = np.unique(np.r_[s, i, j])
        at = np.empty(len(c), int)
        at[need] = np.arange(len(need))
        jac = self.sphere_jacs(m, d, c, need)
        t1 = time.perf_counter()
        rows, rhs = [np.zeros((0, len(self.dof)))], [np.zeros(0)]
        if self.cloud is not None:
            nrm = (c[s] - self.cloud.data[idx]) / dist[:, None]
            rows.append(np.einsum("si,sij->sj", nrm, jac[at[s]]))
            closing = self._closing(c[s], dist, self.cloud.data[idx]) if self.anticipate else 0.0
            rhs.append(_damper(gap, self.margin[s], D_WORLD) + closing)
        t2 = time.perf_counter()
        nrm = diff / dp[:, None]
        rows.append(np.einsum("si,sij->sj", nrm, jac[at[i]] - jac[at[j]]))
        rhs.append(_damper(gp, 0.01, D_SELF))
        out = np.vstack(rows), np.concatenate(rhs)
        self.prof[1:4] = t1 - t0, t2 - t1, time.perf_counter() - t2
        return out

    def _near(self, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each sphere's nearest cloud point (distance, index; inf, n beyond D_WORLD of its surface), the spheres in
        three groups by radius each with its own bound (one bound by the largest sphere searched 0.4 m round every
        small one: half the time on PLAN 20's clouds)."""
        lab = np.digitize(self.sr, (0.05, 0.14))
        dist, idx = np.full(len(c), np.inf), np.full(len(c), self.cloud.n)
        for k in range(3):
            i = np.flatnonzero(lab == k)
            if len(i):
                dist[i], idx[i] = self.cloud.query(c[i], distance_upper_bound=D_WORLD + self.sr[i].max())
        return dist, idx

    def _closing(self, c: np.ndarray, dist: np.ndarray, near: np.ndarray) -> np.ndarray:
        """Speed at which obstacles approach these points. Both clouds are queried at the *current* sphere
        centres, so the robot's own motion cancels. A nearest point with no old point within 6 cm has just
        come out from behind an occluder (often the robot itself): unknown motion, not counted (and the old cloud's
        distance is looked up only for the others: within their new distance + 6 cm)."""
        (t0, old), (t1, _) = self.seen[0], self.seen[-1]
        if t1 - t0 < 0.05:
            return np.zeros(len(c))
        moved, _ = old.query(near, distance_upper_bound=0.06)
        ok = np.flatnonzero(np.isfinite(moved))
        d0 = np.full(len(c), np.inf)
        if len(ok):
            d0[ok] = old.query(c[ok], distance_upper_bound=float(dist[ok].max()) + 0.06 + 1e-9)[0]
        rate = np.where(np.isfinite(d0), (dist - d0) / (t1 - t0), 0.0)
        return np.where(rate < -0.1, np.minimum(-rate, 0.6), 0.0)  # 1 cm voxels jitter ~8 cm/s over 0.12 s


D_WORLD = 0.12  # obstacles start to constrain a sphere this far away (m)
D_SELF = 0.05  # same for robot-robot sphere pairs
XI = 0.4  # fastest allowed approach at the edge of the influence zone (m/s)
K_OUT = 10.0  # push-out gain inside the margin (1/s)


def _chain_dofs(m: mujoco.MjModel, b: int) -> set[int]:
    """Every dof between body `b` and the world."""
    dofs = set()
    while b:
        dofs.update(range(m.body_dofadr[b], m.body_dofadr[b] + m.body_dofnum[b]))
        b = m.body_parentid[b]
    return dofs


def _damper(gap: np.ndarray, margin: np.ndarray | float, d_infl: float) -> np.ndarray:
    approach = -XI * (gap - margin) / (d_infl - margin)
    return np.where(gap > margin, approach, K_OUT * (margin - gap)).clip(None, 0.5)


def _clip(v: np.ndarray, vmax: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n <= vmax else v * (vmax / n)
