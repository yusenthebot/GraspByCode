"""Moving obstacles, and the target object: what perception tracks over time.

Obstacle instances come from geometry (`Instances`: connected components with ids carried across frames;
segmentation ids are kept as an ablation). Each instance's velocity comes from translation-only ICP of its
points against its own points ~0.1 s earlier; a centroid would move whenever the robot occludes part of the
instance (a static post read up to 0.18 m/s that way, ICP reads 0). Prediction is constant velocity, so it
is only trusted for about a second; the layer above re-checks at 10 Hz, which is what closes the loop.
The target (`Target`) is tracked by fitting its known model to its points (stand-in for FoundationPose).
"""

from __future__ import annotations

import mujoco
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


class Movers:
    def __init__(self, lag: float = 0.09, v_min: float = 0.05, min_pts: int = 30):
        # min_pts: smaller instances get no velocity (still obstacles). The noisy cloud has slivers of ~10-25
        # points (a table face seen edge-on) whose ICP "velocity" is noise, up to 0.47 m/s.
        self.lag, self.v_min, self.min_pts = lag, v_min, min_pts
        self.v_last: dict[int, np.ndarray] = {}
        self.hist: list[tuple[float, dict[int, cKDTree]]] = []
        self.moving: dict[int, tuple[cKDTree, np.ndarray]] = {}  # id -> (points now, velocity)

    def update(self, pts: np.ndarray, ids: np.ndarray, t: float) -> None:
        order = np.argsort(ids, kind="stable")
        u, start, n = np.unique(ids[order], return_index=True, return_counts=True)
        cur = {int(i): cKDTree(pts[order[s : s + k]]) for i, s, k in zip(u, start, n) if k >= self.min_pts}
        self.hist.append((t, cur))
        while len(self.hist) > 2 and t - self.hist[1][0] >= self.lag:
            self.hist.pop(0)
        t0, old = self.hist[0]
        self.moving = {}
        if t - t0 < 0.5 * self.lag:
            return
        v_last, self.v_last = self.v_last, {}
        for i, tree in cur.items():
            if i in old:
                v = self.v_last[i] = _icp(tree.data[:: max(1, tree.n // 200)], old[i]) / (t - t0)
                # moving if it was last frame too, about the same way: noise on a sliver of a surface seen
                # edge-on reads 0.1-0.2 m/s in a new direction every frame
                if np.linalg.norm(v) > self.v_min and v @ v_last.get(i, 0 * v) > 0.5 * v @ v:
                    self.moving[i] = (tree, v)

    def gap(self, c: np.ndarray, r: np.ndarray, tau: np.ndarray) -> np.ndarray:
        """Clearance of spheres (centres c[..., 3], radii r) at times tau[...] from now to the moving instances."""
        g = np.full(c.shape[:-1], np.inf)
        for tree, v in self.moving.values():
            d, _ = tree.query(c - tau[..., None] * v, distance_upper_bound=1.0)  # move the robot, not the cloud
            g = np.minimum(g, d - r)
        return g


def motion_gap(
    m: mujoco.MjModel, scratch: mujoco.MjData, wbc, movers: Movers, q0, q1, hold: float, static: cKDTree | None = None
) -> float:
    """Smallest predicted clearance while moving from q0 to q1 (straight in joint space, at half the
    velocity limits) and then holding q1 for `hold` seconds; with `static`, also to that cloud along the way."""
    s = np.linspace(0.0, 1.0, 6)
    t_move = np.max(np.abs(q1 - q0) / (0.5 * wbc.vmax))
    tau = np.r_[s * t_move, t_move + hold * np.array([0.25, 0.5, 0.75, 1.0])]
    c = []
    for si in s:
        scratch.qpos[wbc.qadr] = q0 + si * (q1 - q0)
        mujoco.mj_kinematics(m, scratch)
        c.append(wbc.centers(scratch))
    gap = np.inf
    if static is not None:  # from the first step on: where the arm starts is the reactive layer's business
        d, _ = static.query(np.concatenate(c[1:]), distance_upper_bound=0.5)
        gap = (d - np.tile(wbc.sr, len(c) - 1)).min()
    c = np.stack(c + [c[-1]] * 4)
    return min(gap, float(movers.gap(c, wbc.sr, np.broadcast_to(tau[:, None], c.shape[:2])).min(initial=np.inf)))


class Instances:
    """Class-agnostic obstacle instances whose ids last across frames (what a mask tracker's ids give Movers).

    The cloud is binned into 3 cm cells (2 cm cut a table face seen edge-on into dozens of slivers). Each frame:
    connected components of the occupied cells (26-neighbourhood); a cell keeps the id it had last frame
    (things move < 1 cm per frame), a new cell grows the id of its labelled neighbours, else takes its
    component's most common id, else the component gets a new id. Ids are per cell, so when the bar sweeps
    through the post their shared component keeps both; an old id found in two components afterwards stays
    with the one holding more of it, the leftover joins its own component's id.
    ponytail: geometry only, so things that touch from the start are one instance (the post and the table it
    stands on); fine while only the movers need telling apart.
    """

    def __init__(self, cell: float = 0.03):
        self.cell, self.prev, self.next = cell, None, 0

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        key = np.floor(pts / self.cell).astype(np.int64) + 2**20
        cells, inv = np.unique((key[:, 0] << 42) | (key[:, 1] << 21) | key[:, 2], return_inverse=True)
        comp, n = _components(cells), np.bincount(inv, minlength=len(cells))
        ids = np.full(len(cells), -1)
        if self.prev is not None:
            old, old_ids = self.prev
            j = np.minimum(np.searchsorted(old, cells), len(old) - 1)
            ids = np.where(old[j] == cells, old_ids[j], -1)
        # new cells grow from their labelled neighbours (the leading edge of the bar is next to the bar, even
        # inside the component it shares with the post and table); what is still unlabelled after 12 cm takes
        # its component's most common old id (by points)
        for _ in range(4):
            miss, grown = np.flatnonzero(ids < 0), ids.copy()
            for o in _NB:
                j = np.minimum(np.searchsorted(cells, cells[miss] + o), len(cells) - 1)
                hit = (cells[j] == cells[miss] + o) & (ids[j] >= 0) & (grown[miss] < 0)
                grown[miss[hit]] = ids[j[hit]]
            ids = grown
        major = np.full(comp.max() + 1, -1)
        c, i = _heaviest(comp[ids >= 0], ids[ids >= 0], n[ids >= 0])
        major[c] = i
        ids = np.where(ids >= 0, ids, major[comp])
        # an old id found in two components stays with the bigger share; elsewhere its cells join the main id
        # of their component (leftovers of a merge), and a component with no id of its own gets a new one
        pair, back = np.unique(np.c_[comp, ids], axis=0, return_inverse=True)
        back, w = back.ravel(), np.bincount(back.ravel(), weights=n)
        owner = dict(zip(*_heaviest(pair[:, 1], pair[:, 0], w)))
        own = np.array([i >= 0 and owner[i] == c for c, i in pair])
        main = np.full(comp.max() + 1, -1)
        c, i = _heaviest(pair[own, 0], pair[own, 1], w[own])
        main[c] = i
        lab = np.where(own, pair[:, 1], main[pair[:, 0]])
        new = np.unique(pair[lab < 0, 0])
        lab[lab < 0] = self.next + np.searchsorted(new, pair[lab < 0, 0])
        self.next += len(new)
        ids = lab[back]
        self.prev = (cells, ids)
        return ids[inv]


def _heaviest(group: np.ndarray, label: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each distinct `group`, the `label` with the largest total `weight`."""
    if len(group) == 0:
        return group, label
    pair, back = np.unique(np.c_[group, label], axis=0, return_inverse=True)
    w = np.bincount(back.ravel(), weights=weight)
    o = np.lexsort((w, pair[:, 0]))  # by group, heaviest last
    last = o[np.r_[pair[o[1:], 0] != pair[o[:-1], 0], True]]
    return pair[last, 0], pair[last, 1]


_NB = [(a << 42) + (b << 21) + c for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if a or b or c]


def _components(cells: np.ndarray) -> np.ndarray:
    """Connected-component label per occupied cell (sorted packed keys), touching in the 26-neighbourhood."""
    rows, cols = [], []
    for o in _NB[13:]:  # half of the 26: each pair once
        nb = cells + o
        j = np.minimum(np.searchsorted(cells, nb), len(cells) - 1)
        ok = cells[j] == nb
        rows.append(np.flatnonzero(ok))
        cols.append(j[ok])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cells),) * 2)
    return connected_components(graph, directed=False)[1]


class Target:
    """Pose and velocity of the known target object from its points (stand-in for FoundationPose tracking).

    Each frame: ICP of the points against surface samples of the object model, started from the predicted pose;
    an alpha-beta (steady-state constant-velocity Kalman) filter on the position gives velocity; a frame with
    too few points or a bad fit (the gripper hides the object) is skipped and the filter predicts through it;
    `t_fit` says how long that has been going on.
    While carried, the pose is held in the tool frame (the grasp is the measurement).
    `model` is (surface points, normals) in the object frame.
    """

    def __init__(self, model: tuple, alpha: float = 0.3, beta: float = 0.05, min_pts: int = 15, upright: bool = False):  # fmt: skip
        self.model, self.alpha, self.beta, self.min_pts = (cKDTree(model[0]), model[1]), alpha, beta, min_pts
        # upright: the model is the thing as it stood when modelled (its frame the world's then), and only its place
        # and its turn about the vertical are fitted. Stereo's depth of a 5 cm thing bends by millimetres from frame
        # to frame, and the free fit took that for tilt: a standing lemon's rotation wandered 5-13 deg and ran to 45
        # as the camera came near, its origin 14 mm with it, then the model no longer lay on the points: lost.
        self.upright = upright
        self.est: tuple | None = None  # (t, position, rotation, velocity)
        self.held = None  # (position, rotation) in the tool frame while carried
        self.rms, self.t_fit, self.fresh = np.nan, 0.0, False  # fresh: seeded by a detection, not fitted since

    def update(self, pts: np.ndarray, t: float, tool: tuple | None = None) -> tuple | None:
        if self.held is not None:  # carried: where the hand is; velocity by finite difference, like a measurement
            p, r = tool[0] + tool[1] @ self.held[0], tool[1] @ self.held[1]
            # what is seen of it still corrects its position in the hand (a can tilts 2-15 deg between the
            # fingers); the rotation stays as grasped: from the 25-60 points left visible it is 5-10 deg noisy
            low = p[2] + (self.model[0].data @ r[2]).min() + 0.01
            pts = pts[pts[:, 2] > low]
            if len(pts) >= self.min_pts:
                pf, _, rms = _fit(pts, self.model, p, r)
                if rms < 0.012 and np.linalg.norm(pf - p) < 0.02:
                    p = p + self.alpha * (pf - p)
                    self.held = (tool[1].T @ (p - tool[0]), self.held[1])
            v = (p - self.est[1]) / (t - self.est[0]) if t > self.est[0] else self.est[3]
            self.est = (t, p, r, v)
            return self.est
        if self.est is None:
            if len(pts) < self.min_pts:
                return None
            p, r, self.rms = self._scratch(pts)
            self.est, self.t_fit = (t, p, r, np.zeros(3)), t
            return self.est
        t0, p0, r0, v0 = self.est
        dt = t - t0
        p_pred = p0 + v0 * dt
        # its lowest centimetre is left out of the fit: there the support (table) is close to the model too (of a
        # model under 2 cm tall, its lower half: one that is a box's top seen from over it lost all its points)
        low = self.model[0].data @ r0[2]
        pts = pts[pts[:, 2] > p_pred[2] + low.min() + min(0.01, np.ptp(low) / 2)]
        if len(pts) >= self.min_pts:
            p, r, self.rms = _fit(pts, self.model, p_pred, r0, upright=self.upright)
            # a fit more than 2 cm off the prediction is something else nearby (the bar passing over it pulled
            # the track 0.25 m/s upwards within 0.3 s, and it then coasted off for 2 s); a detection is a
            # detector latency old, so the first fit after one may be further off (57 mm/s x 0.35 s on the
            # conveyor: with the gate on, that track was lost again every time)
            if self.rms < 0.012 and (self.fresh or np.linalg.norm(p - p_pred) < 0.02):
                e = p - p_pred
                # (a frame taken before the estimate it meets, dt <= 0, used to count as 1 ms: 1 mm of error became
                # 50 mm/s, the next prediction missed the gate and the track was lost within 0.4 s)
                dv = self.beta * e / dt if dt > 0.01 else 0.0
                self.est = (t, p if self.fresh else p_pred + self.alpha * e, r, v0 + dv)
                self.t_fit, self.fresh = t, False
                return self.est
            # points where it should be, but they are not it: lost. Not when nothing is near the model at all
            # (rms inf): then it is out of view, as when the arm's way to the pre-grasp swings the wrist camera
            # off it for 2 s; a few stray points in its place lost it there, and the re-seed put a hammer 10 cm off
            if not self.fresh and t - self.t_fit > 0.3 and np.isfinite(self.rms):
                self.est = None
                return None
        self.est = (t, p_pred, r0, v0 if t - self.t_fit < 1.0 else 0 * v0)  # unseen: coasts a second, then stands
        return self.est

    def associate(self, pts: np.ndarray, t: float, near: float = 0.03) -> np.ndarray:
        """Which points are the target: those within `near` of the model at the predicted pose (the mask
        tracker between detections; while carried, a model-based filter that keeps it out of the obstacles).
        `near` is ~4 sigma of the depth noise at 1.5 m: at 1.5 cm the object's noisy outliers stayed in the
        obstacle cloud right where the fingers go, and every side cell looked blocked. The set includes a ring of
        the support around its foot; `update` leaves that out of the fit."""
        out = np.zeros(len(pts), bool)
        if self.est is None:
            return out
        t0, p, r, v = self.est
        p = p + v * (t - t0)
        close = np.flatnonzero(np.abs(pts - p).max(1) < 0.15)
        out[close] = self.model[0].query((pts[close] - p) @ r, distance_upper_bound=near)[0] < near
        return out

    def detect(self, pts: np.ndarray, t: float) -> bool:
        """Points a detector says are the target, in the frame taken at `t`. They re-seed the track unless the
        track explains them (they fit the model at its predicted pose); returns whether they did. Checking the
        track first matters: with the fingers around the object only its top is seen, and a fit from scratch
        lays the cylinder on its side through that disc."""
        if self.held is not None or len(pts) < self.min_pts:
            return False
        if self.est is not None:
            pred = self.est[1] + self.est[3] * (t - self.est[0])
            p, r, rms = _fit(pts, self.model, pred, self.est[2], upright=self.upright)
            # (most of them on the model: of a thing pushed 5 cm the overlapping part alone fitted well)
            on = np.isfinite(self.model[0].query((pts - p) @ r, distance_upper_bound=0.02)[0]).mean()
            if rms < 0.012 and np.linalg.norm(p - pred) < 0.03 and on > 0.8:
                return False
        p, r, rms = self._scratch(pts)
        if rms > 0.012:  # not shaped like the object: a wrong mask
            return False
        self.est, self.t_fit, self.fresh = (t, p, r, np.zeros(3)), t, True
        return True

    def _scratch(self, pts: np.ndarray):
        """Pose from scratch. Upright: as it was modelled, the model's middle on the points', then ICP.
        ponytail: a long thing seen in part (a hammer from 30 cm) lands up to 10 cm along itself; match the seen
        end to the model's when a moved thing has to be found from a partial view."""
        if self.upright:
            return _fit(pts, self.model, pts.mean(0) - self.model[0].data.mean(0), np.eye(3), 30, True)
        return _init(pts, self.model)

    def hold(self, tool: tuple, est: tuple) -> None:
        """Grasped: from now on the pose is `est` (the last known one, also when the track was just lost) held in
        the tool frame."""
        self.est = est
        self.held = (tool[1].T @ (est[1] - tool[0]), tool[1].T @ est[2])

    def drift(self, pts: np.ndarray, tool: tuple, grip: tuple) -> tuple | None:
        """While carried: how far the thing has moved in the hand since `grip` (its pose in the tool frame when the
        fingers closed). Its seen points (`pts`, world) fitted by ICP from where the grip says it is now, rotation
        free (update() holds the rotation as grasped); returns (m moved, deg turned, inlier rms) or None when too
        few points or a bad fit. The slip check of a closed grasp (PLAN 16 step 5)."""
        p, r = tool[0] + tool[1] @ grip[0], tool[1] @ grip[1]
        if len(pts) < self.min_pts:
            return None
        pf, rf, rms = _fit(pts, self.model, p, r)
        if not np.isfinite(rms) or rms > 0.012:
            return None
        cos = np.clip((np.trace(rf.T @ r) - 1) / 2, -1, 1)
        return float(np.linalg.norm(pf - p)), float(np.degrees(np.arccos(cos))), rms

    def lose(self) -> None:
        """It fell: find it again from scratch."""
        self.est, self.held = None, None


def cylinder_surface(r: float, hh: float, step: float = 0.003) -> tuple[np.ndarray, np.ndarray]:
    """Points every ~`step` on a closed cylinder about z, and their outward normals (the tracker's model)."""
    a = np.linspace(0, 2 * np.pi, int(2 * np.pi * r / step), endpoint=False)
    a, z = [g.ravel() for g in np.meshgrid(a, np.linspace(-hh, hh, int(2 * hh / step) + 1))]
    n = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1)
    g = np.mgrid[-r:r:step, -r:r:step].reshape(2, -1).T
    g = g[np.linalg.norm(g, axis=1) < r]
    caps = [(np.c_[g, np.full(len(g), s * hh)], np.tile([0, 0, s], (len(g), 1))) for s in (-1.0, 1.0)]
    pts = np.vstack([r * n + np.c_[0 * a, 0 * a, z], *(c[0] for c in caps)])
    return pts, np.vstack([n, *(c[1] for c in caps)])


def body_model(m: mujoco.MjModel, body: int, n: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    """The tracker's model of a body: surface points and normals of its first geom (the one cameras see), in the
    body frame. A mesh is sampled over its faces by area (a RoboCasa can: the cylinder its bounding box makes
    left the fit 18 mm high); a cylinder is `cylinder_surface`. Normals' signs do not matter to the fit."""
    g = m.body_geomadr[body]
    if m.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        pts, nrm = cylinder_surface(*m.geom_size[g][:2])
    else:  # a mesh
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        a, b, c = v[m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]]].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        area = np.linalg.norm(cross, axis=1)
        rng = np.random.default_rng(0)
        i = rng.choice(len(area), n, p=area / area.sum())
        u, w = rng.random((2, n))
        u, w = np.where(u + w > 1, 1 - u, u), np.where(u + w > 1, 1 - w, w)
        pts, nrm = a[i] + u[:, None] * (b - a)[i] + w[:, None] * (c - a)[i], cross[i] / area[i, None]
    rot = np.empty(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    rot = rot.reshape(3, 3)
    return pts @ rot.T + m.geom_pos[g], nrm @ rot.T


def _init(pts: np.ndarray, model: tuple):
    """Pose from scratch: the long axis of the points (taller than wide), pointing up, then ICP."""
    ax = np.linalg.svd(pts - pts.mean(0))[2][0]
    return _fit(pts, model, pts.mean(0), _rot_onto(np.eye(3), ax if ax[2] >= 0 else -ax), 30)


def _fit(pts: np.ndarray, model: tuple, p: np.ndarray, r: np.ndarray, it: int = 10, upright: bool = False):
    """Damped point-to-plane ICP of world points onto the model (KD-tree, normals) from pose (p, r); returns
    the pose and the inlier rms. The damping holds whatever the view does not pin down (yaw of a symmetric
    object, height when no cap is seen) at the prediction; plain point-to-point ICP slid off into a degenerate
    fit within 5 frames on a partial view. `upright`: of the rotation only the turn about the world's vertical."""
    tree, normals = model
    for _ in range(it):
        y = (pts - p) @ r  # object frame
        dist, nn = tree.query(y, distance_upper_bound=0.02)
        ok = np.isfinite(dist)
        if ok.sum() < 10:
            return p, r, np.inf
        n = normals[nn[ok]]
        e = np.einsum("ij,ij->i", n, y[ok] - tree.data[nn[ok]])
        keep = np.abs(e) <= np.percentile(np.abs(e), 80)
        jac = np.c_[np.cross(y[ok], n), n][keep]
        if upright:  # (the world's vertical in the object frame is r[2])
            jac = np.c_[jac[:, :3] @ r[2], jac[:, 3:]]
        xi = np.linalg.solve(jac.T @ jac + 1e-4 * keep.sum() * np.eye(jac.shape[1]), jac.T @ e[keep])
        if upright:
            xi = np.r_[xi[0] * r[2], xi[1:]]
        r, p = r @ Rotation.from_rotvec(xi[:3]).as_matrix(), p + r @ xi[3:]
        if np.linalg.norm(xi) < 1e-4:
            break
    return p, r, float(np.sqrt(np.mean(e[keep] ** 2)))


def _rot_onto(r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """`r` turned by the smallest rotation that takes its z axis onto `z` (unit)."""
    a = r[:, 2]
    c, ax = a @ z, np.cross(a, z)
    s = np.linalg.norm(ax)
    if s < 1e-9:
        return r
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]) / s
    return (np.eye(3) + s * k + (1 - c) * k @ k) @ r


def _icp(new: np.ndarray, old: cKDTree, it: int = 8) -> np.ndarray:
    """Translation taking `old` onto `new`. Starts from zero every time: a warm start drifts along directions
    the shape does not pin down (the axis of a bar). Zero if the points do not land on each other (median
    miss > 1 cm): a sparse sliver of a surface seen edge-on is sampled anew each frame; that is its "motion"."""
    t = np.zeros(3)
    for _ in range(it):
        q = new - t
        d, nn = old.query(q, distance_upper_bound=0.05)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            return np.zeros(3)
        keep = d[ok] <= np.percentile(d[ok], 80)
        t -= (old.data[nn[ok]] - q[ok])[keep].mean(0)
    return t if np.median(d[ok]) < 0.01 else np.zeros(3)
