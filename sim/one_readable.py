"""Point-cloud to actuator setpoints. All planning uses a separate, empty robot model."""

import itertools

import mujoco as mj
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation


def flat(x):
    return np.array([*x, 0.0])


def norm(x):
    return np.linalg.norm(x)


def norm2(x):
    return np.linalg.norm(x, axis=1)


def perp(n):
    return np.array([-n[1], n[0]])


def frame(n, tilt):
    x = flat(perp(n))
    y = flat(n)
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, z]) @ Rotation.from_rotvec([0, tilt, 0.0]).as_matrix()


class Arm:
    def __init__(self, model):
        self.m = model
        # Guard against small servo lag beside a wall. This model contains only the workcell.
        model.geom_margin[model.geom_bodyid == model.body("bin").id] = 0.0012
        self.f = mj.MjData(model)
        self.k = model.body("gripper_base").id
        self.lo, self.hi = model.jnt_range[:7].T + np.array([[0.025], [-0.025]])
        self.jp, self.jr = np.empty((2, 3, model.nv))

    def fk(self, q):
        f = self.f
        f.qpos[:7] = q
        mj.mj_kinematics(self.m, f)
        r = f.xmat[self.k].reshape(3, 3).copy()
        return f.xpos[self.k] + r[:, 2] * 0.118, r

    def ik(self, pos, rot, q, m=47):
        q = np.clip(q, self.lo, self.hi)
        for _ in range(m):
            p, r = self.fk(q)
            dp = pos - p
            w = Rotation.from_matrix(rot @ r.T).as_rotvec()
            if dp @ dp < 0.00028**2 and w @ w < 0.002**2:
                return q
            mj.mj_comPos(self.m, self.f)
            mj.mj_jac(self.m, self.f, self.jp, self.jr, p, self.k)
            J = np.vstack((self.jp, self.jr * 0.16))[:, :7]
            goal = np.concatenate([dp, 0.16 * w])
            h = J.T @ J
            h.flat[::8] += 0.00013
            dq = np.linalg.solve(h, J.T @ goal)
            new = np.clip(q + dq / max(1, abs(dq).max() / 0.36), self.lo, self.hi)
            if abs(new - q).max() < 1e-6:
                break
            q = new
        return None

    def seeds(self, xy):
        yaw = np.degrees(np.arctan2(-xy[1], -xy[0]))
        for roll in [0, 90, -90, 135, -135, 45, -45]:
            yield np.radians([yaw, 32, 0, 80, roll, 5, 30])

    def follow(self, p, r, q):
        """Translate the pinch point and relax wrist attitude near joint limits."""
        q = q.copy()
        for it in range(50):
            x, w = self.fk(q)
            dp = p - x
            if norm(dp) < 0.00025:
                return q
            mj.mj_comPos(self.m, self.f)
            mj.mj_jac(self.m, self.f, self.jp, self.jr, x, self.k)
            a = self.jp[:, :7]
            b = self.jr[:, :7]
            z = Rotation.from_matrix(r @ w.T).as_rotvec()
            free = np.ones(7, bool)
            for _ in range(4):
                j = a * free
                k = (b * free) * (0.065 if it < 15 else 0.005)
                h = j.T @ j + k.T @ k
                h.flat[::8] += 0.00008
                v = np.linalg.solve(h, j.T @ dp + k.T @ (0.015 * z))
                bad = ((q < self.lo + 0.003) & (v < 0)) | (
                    (q > self.hi - 0.003) & (v > 0)
                )
                if not bad.any():
                    break
                free[bad] = False
            q = np.clip(q + v / max(1, abs(v).max() / 0.25), self.lo, self.hi)
        return None

    def safe(self, seq, width):
        f = self.f
        f.qpos[7:9] = [width / 2, -width / 2]
        for start, end in itertools.pairwise(seq):
            for q in np.linspace(
                start, end, max(6, int(np.ceil(abs(end - start).max() / 0.045)) + 1)
            ):
                f.qpos[:7] = q
                mj.mj_fwdPosition(self.m, f)
                if f.ncon:
                    return False
        return True

    def pose(self, xy, n, tip, height, opening, origin):
        if n @ perp(xy) < 0:
            n = -n
        for tilt in [0, -0.18, 0.18, -0.32, 0.32, 0.45, -0.45, 0.61, -0.61]:
            for flip in [1, -1]:
                r = frame(n * flip, tilt * flip)
                bottom = max(tip, 0.001 + 0.013 * abs(r[2, 0]))
                if bottom >= height - 0.0004 or (
                    abs(r[2, 0]) > 0.39 and bottom > 0.49 * height
                ):
                    continue
                p = flat(xy) + [0, 0, bottom] - 0.0178 * r[:, 2]
                for seed in list(self.seeds(xy))[:3]:
                    q = self.ik(p, r, seed, 30)
                    if q is None:
                        continue
                    a = self.follow(p + [0, 0, 0.052], r, q)
                    if a is None or max(abs(a - q)) > 0.6:
                        continue
                    up = self.follow(p + [0, 0, 0.181], r, a)
                    if (
                        up is not None
                        and abs(up - a).max() < 1.25
                        and self.safe([q, a, up, origin], opening)
                    ):
                        return q, a, up
        return None

    def clear_fingers(self, others, plan, w):
        # Estimate collisions with surrounding clutter in the instantaneous hand frame.
        # Sampling along descent catches the downhill corner of an inclined pad.
        if not len(others):
            return True
        for u in [0, 0.20, 0.46, 0.72]:
            q, pre, _ = plan
            t, r = self.fk(q + (pre - q) * u)
            v = (others - t) @ r
            v[:, 1] = abs(v[:, 1]) - 0.5 * w
            if np.any(
                (abs(v[:, 0]) < 0.016)
                & (v[:, 2] > 0.0178 - 0.038)
                & (v[:, 2] < 0.0181)
                & (v[:, 1] > -0.0018)
                & (v[:, 1] < 0.013)
            ):
                return False
        return True

    def sweep(self, xy, out, length):
        # Rake from the safe side of the box with a narrow, inclined gripper.
        for tilt in [1.04, 0.88, 0.7, 0.56]:
            for flip in [-1, 1]:
                r = frame(perp(out) * flip, tilt * flip)
                tip = 0.001 + 0.013 * abs(r[2, 0])
                p = flat(xy) + [0, 0, tip] - 0.0178 * r[:, 2]
                for seed in self.seeds(xy):
                    q = self.ik(p, r, seed, 24)
                    if q is None:
                        continue
                    pre = self.follow(p - r[:, 2] * 0.055, r, q)
                    if pre is None:
                        continue
                    up = self.follow(p - r[:, 2] * 0.13, r, pre)
                    end = p + flat(out) * length
                    go = self.ik(end, r, q)
                    if go is None or up is None:
                        continue
                    away = self.follow(end + [0, 0, 0.091], r, go)
                    if away is not None and self.safe([up, pre, q, go, away], 0.001):
                        return up, pre, q, go, away

    def delivery(self, bin, offset, up):
        """Transform the inferred support offset into the release frame."""
        xy = bin[:2]
        n = perp(xy) / norm(xy)
        for tilt in (-0.31, -0.42, -0.55):
            r = frame(n, tilt)
            d = r @ offset
            goal = bin - d + [0, 0, 0.082 + max(0, d[2])]
            q = self.ik(goal, r, next(self.seeds(xy)))
            if q is not None and self.safe([up, q, self.home], 0.07):
                return q


class Motor:
    def __init__(self, io):
        self.io = io
        self.z = Arm(io.arm)  # robot-only planning model
        self.z.home = io.home
        self.q = io.home
        self.width = 0.070
        self.state = np.r_[self.q, 0.035, -0.035]

    def hold(self, t):
        self.state = self.io.tick(
            np.r_[self.q, self.width / 2, -self.width / 2], round(t / self.io.dt)
        )

    def move(self, n, v, t, w=None, s=2.2):
        # n, v, t, w and s denote phase, target, duration, jaw opening and speed.
        self.io.phase(n)
        w = self.width if w is None else w
        start = np.r_[self.q, self.width / 2, -self.width / 2]
        delta = np.r_[v, w / 2, -w / 2] - start
        n = int(
            np.ceil(
                max(t, 1.88 * max(abs(delta[:7])) / s, abs(w - self.width) / 0.18)
                / self.io.dt
            )
        )
        for x in np.arange(1, n + 1) / n:
            self.state = self.io.tick(start + (x**3 * (10 + x * (-15 + 6 * x))) * delta)
        self.q = v
        self.width = w

    def separate(self, label, p):
        delta = p[:, :2] - self.io.bin[:2]
        center = np.median(delta, axis=0)
        bounds = np.array([0.085, 0.09])
        a = np.argmax(abs(center) - bounds)
        out = np.eye(2)[a] * np.sign(center[a])
        gap = np.min(delta @ out) - bounds[a]
        if gap > 0.08 or gap < 0.012:
            return False
        xy = (
            self.io.bin[:2]
            + center
            + out * (bounds[a] + max(0.016, gap - 0.021) - center @ out)
        )
        plan = self.z.sweep(xy, out, 0.074)
        if plan is None or not self.z.safe([self.q, *plan, self.io.home], 0.001):
            return False
        self.io.start_attempt(
            label,
            {"xy": xy, "axis": out, "rule": "sweep", "opening": 0.001, "tip": 0.001},
        )
        up, pre, q, go, away = plan
        self.move("approach", up, 0.7, 0.001)
        self.move("align", pre, 0.55)
        self.move("descend", q, 0.58)
        self.hold(0.15)
        self.move("slide", go, 0.75)
        self.hold(0.07)
        self.move("clear", away, 0.44)
        self.move("home", self.io.home, 0.7, 0.07)
        self.hold(0.2)
        self.io.finish_attempt()
        return True

    def pick(self, plan, width, drop, cloud, cam):
        q, pre, up = plan
        self.move("approach", up, 0.65, width)
        # Revalidate the contact patch in a new image. Masks have no persistent identity.
        point = self.z.fk(q)[0][:2]
        old = cloud[norm2(cloud[:, :2] - point) < 0.041]
        depth, _, f, xyz, r = self.io.sense(cam, True)
        # Compare only points that should still be visible at the new optical pose.
        loc = (old - xyz) @ r
        hh, ww = depth.shape
        u, v = (
            loc[:, :2] * [-f, f] / np.minimum(loc[:, 2:], -1e-5) + [ww / 2, hh / 2]
        ).T.astype(int)
        i = (u > 3) & (u < ww - 4) & (v > 3) & (v < hh - 4) & (loc[:, 2] < 0)
        # Compare predicted surface depth directly, discarding foreground occlusion.
        residual = depth[v[i], u[i]] + loc[i, 2]
        residual = residual[residual > -0.006]
        if len(residual) > 40:
            miss = float(np.quantile(residual, 0.55))
            self.io.report(mismatch_mm=round(miss * 1000, 2))
            if miss > 0.006:
                self.io.report(cancel="view changed", rescan=self.io.now)
                self.move("rescan", self.io.home, 0.85, 0.07)
                self.hold(0.22)
                return
        self.move("align", pre, 0.56)
        self.move("descend", q, 0.47)
        self.hold(0.125)
        self.move("close", q, 0.36, 0.0004)
        self.hold(0.11)
        measured = self.state[7] - self.state[8]
        self.io.report(measured=round(float(measured) * 1e3, 2), close=self.io.now)
        self.move("extract", pre, 0.46)
        self.move("lift", up, 0.68)
        self.hold(0.08)
        if self.state[7] - self.state[8] < 0.0012:
            self.io.report(abort="empty", empty=self.io.now)
            self.move("home", self.io.home, 0.85, 0.07)
            self.hold(0.22)
            return
        self.move("transfer", drop, 1.18, None, 1.75)
        self.hold(0.14)
        self.io.report(release=self.io.now)
        self.move("release", drop, 0.32, 0.07)
        self.hold(0.2)
        self.move("home", self.io.home, 0.85, 0.07)
        self.hold(0.22)


def candidates(p):
    """Search connected intervals under a pad footprint, in millimetres.

    The point cloud is the only observation. Weight the centre by the third
    moment of depth above the table. Tall material attracts the grip.
    A candidate is a material run that can fit between the pads.
    """
    xy = p[:, :2] * 1000
    h = np.quantile(p[:, 2], 0.98)
    # A filled vertical column has second moment integral z^2 dz = h^3 / 3.
    # This is a proxy for grip support, not the physical centre of mass.
    c = np.average(xy, axis=0, weights=p[:, 2] ** 3)
    angles = np.arange(90) * np.pi / 90
    normals = np.array([np.cos(angles), np.sin(angles)]).T
    L = np.ptp(xy @ normals.T, 0)
    # Align the search lattice to the cloud, then cover a half turn.
    j = (L * np.roll(L, 45)).argmin()
    hits = []
    for n in np.roll(normals, -j, 0)[::2]:
        K = np.array([n, perp(n)])
        u, v = K @ (xy - c).T
        for y in range(-56, 57, 7):
            dY = abs(v - y)
            ok = (p[:, 2] > 0.68 * h) & (dY < 15)
            x = np.sort(u[ok])
            # A gap large enough for a finger splits the material into local runs.
            edges = np.r_[0, np.where(np.diff(x) > 12)[0] + 1, len(x)]
            for A, B in itertools.pairwise(edges):
                if B - A < 10:
                    continue
                a, b = x[A], x[B - 1]
                w = b - a
                if 2 < w < 65:
                    # Nearest empty corridor on either side of the run.
                    gap = min(a - x[A - 1] if A else 40, x[B] - b if B < len(x) else 40)
                    d = (a + b) / 2
                    offset = np.array([d, y]) @ K
                    # Test for an open corridor over 30 mm. Reward contact only within
                    # the central 20 mm, so that corner-only grazes score poorly.
                    strip = u[ok & (dY < 10)]
                    counts = np.array([(abs(strip - t) < 3).sum() for t in (a, b)])
                    # Keep support and distance paired on each side before
                    # taking the worse cost. All distances are in millimetres.
                    radii = np.hypot([a, b], y)
                    loss = max(radii * radii / (counts + 1))
                    # Each pad uses 10 mm, with 0.5 mm margin on each side.
                    span = min(70, w + min(max(16, 35 - w), 2 * gap - 21))
                    hits.append(
                        (
                            loss,
                            (c + offset) * 0.001,
                            n,
                            h * 0.24,
                            h,
                            span * 0.001,
                            -offset * 0.001,
                            "patch",
                        )
                    )
    for hit in sorted(hits, key=lambda a: a[0])[:48]:
        _, point, n, tip, h, opening, off, rule = hit
        delta = p[:, :2] - point
        u = abs(delta @ n) - opening / 2
        # The lower points under an open pad set a lower limit on the fingertip.
        floor = p[
            (abs(delta @ perp(n)) < 0.013)
            & (u < 0.010)
            & (u > -0.001)
            & (p[:, 2] < 0.68 * h),
            2,
        ]
        yield (
            point,
            n,
            max(0.0012, tip, floor.max(initial=0) + 0.001),
            h,
            opening,
            off,
            rule,
        )


def plan(io, n=12, camera="wrist"):
    motor = Motor(io)
    motor.hold(0.7)
    past = []
    swept = 0
    searched = False
    for _ in range(n):
        hidden = set()
        groups = scan(io, camera, hidden)
        if not groups and not searched:
            # A finger can hide an *entire* small object. Certify an empty desk from both sides.
            searched = True
            for offset in [0.48, -0.48, 0]:
                view = io.home.copy()
                view[0] += offset
                motor.move("look", view, 0.56)
                motor.hold(0.18)
                hidden = set()
                groups = scan(io, camera, hidden)
                if groups:
                    break
        if groups and all(l in hidden for l, _ in groups):
            _, cloud = max(groups, key=lambda t: len(t[1]))
            xy = cloud[:, :2].mean(0)
            view = io.home.copy()
            view[0] = np.clip(np.arctan2(-xy[1], -xy[0]), -0.78, 0.78)
            motor.move("look", view, 0.55)
            motor.hold(0.18)
            hidden = set()
            groups = scan(io, camera, hidden)

        def skip(p):
            return max(
                (i for x, i in past if norm(p[:, :2].mean(0) - x) < 0.032), default=0
            )

        for label, p in sorted(
            groups, key=lambda x: (x[0] in hidden, skip(x[1]), -priority(x[1]))
        ):
            chosen = None
            scene = np.concatenate(
                [np.empty((0, 3))] + [g for l, g in groups if l != label]
            )
            for idx, (xy, axis, tip, h, w, offset, tag) in enumerate(candidates(p)):
                if idx < skip(p):
                    continue
                # Sweep of the pad, including the occupied space behind a fully open finger.
                uv = scene[:, :2] - xy
                near = scene[
                    (abs(uv @ axis) < w / 2 + 0.011) & (abs(uv @ perp(axis)) < 0.014), 2
                ]
                if len(near) > 10:
                    tip = max(tip, np.quantile(near, 0.96) + 0.00125)
                    if tip > h - 0.003:
                        continue
                plan = motor.z.pose(xy, axis, tip, h, w, motor.q)
                if plan is None:
                    continue
                if not motor.z.clear_fingers(scene, plan, w):
                    continue
                _, rot = motor.z.fk(plan[0])
                if tip > h * 0.32 and abs(rot[2, 0]) > 0.1:
                    continue
                drop = motor.z.delivery(io.target, rot.T @ flat(offset), plan[2])
                if drop is None:
                    continue
                chosen = plan, w, drop
                break
            if chosen:
                break
        else:
            if swept < 2 and any(motor.separate(label, p) for label, p in groups):
                swept += 1
                continue
            return
        io.start_attempt(
            label,
            {
                "xy": xy,
                "axis": axis,
                "rule": tag,
                "tip": tip,
                "opening": w,
                "index": idx,
            },
        )
        motor.pick(*chosen, p, camera)
        past.append((p[:, :2].mean(0), idx + 1))
        io.finish_attempt()


DEPTH_ONLY = True


def scan(io, cam, hidden):
    """Unproject once and carry the anonymous pixel indices through to scoring."""
    depth, _, f, eye, r = io.sense(cam)
    h, w = depth.shape
    a = (np.arange(w) + 0.5 - w / 2) / f
    b = (h / 2 - np.arange(h)[:, None] - 0.5) / f
    z = eye[2] + depth * (a * r[2, 0] + b * r[2, 1] - r[2, 2])
    near = abs(z[abs(z) < 0.003])
    cut = (
        np.clip(4.2 * np.median(near), 0.00155, 0.0036) if near.size > 200 else 0.00155
    )
    y, x = np.where((depth > 0.215) & (z > cut) & (z < 0.2))
    pts = (
        np.column_stack((a[x], b[y, 0], -np.ones(len(y)))) * depth[y, x, None] @ r.T
        + eye
    )
    box = abs(pts[:, :2] - io.bin[:2])
    # Assign less load to the side of the bin already above its midplane.
    load = (box < 0.064).all(1) * (pts[:, 2] - 0.061).clip(0) ** 1
    io.target = io.bin - flat(
        (1 * load @ (pts[:, :2] - io.bin[:2]) / (0.1 + load.sum())).clip(-0.02, 0.02)
    )
    good = (
        (pts[:, 0] < -0.155)
        & (pts[:, 0] > -0.6)
        & (abs(pts[:, 1]) < 0.30)
        & (box > [0.093, 0.102]).any(1)
    )
    mask = np.zeros_like(depth, dtype="f")
    mask[y[good], x[good]] = 1
    labels, _count = ndimage.label(mask * (ndimage.uniform_filter(mask, 3) > 0.33))
    ids = labels[y, x]
    groups = [(k, pts[ids == k]) for k in np.where(np.bincount(ids) > 50)[0] if k]
    hidden.update(
        np.unique(labels[ndimage.maximum_filter((depth > 0) & (depth < 0.235), 7)])
    )
    io.packet = {k: ((y * w + x)[ids == k], p) for k, p in groups}
    return groups


def priority(p):
    xy = p[:, :2]
    a, b = np.ptp(xy @ np.linalg.eigh(np.cov(xy.T))[1], 0)
    return len(p) * (4 if b > max(0.102, 2.15 * a) else 1)


class Reader:
    def __init__(self, io):
        self.io = io

    def __getattr__(self, name):
        return getattr(self.io, name)

    def start_attempt(self, k, info):
        ids, p = self.packet[k]
        v = p[:, :2] - info["xy"]
        n = info["axis"]
        m = (
            (abs(v @ n) < info["opening"] / 2 + 0.002)
            & (abs(v @ perp(n)) < 0.0128)
            & (p[:, 2] > info["tip"] - 0.0008)
        )
        self.io.start_attempt(ids[m] if m.any() else ids, info)


def clear(io, n=12, camera="wrist"):
    plan(Reader(io), n, camera)
