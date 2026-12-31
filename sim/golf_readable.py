"""Point-cloud to actuator setpoints. All planning uses a separate, empty robot model."""

import mujoco as mj
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation


def flat(x):
    return np.r_[x, 0]


def perp(n):
    return use_array([-n[1], n[0]])


def frame(n, tilt):
    x, y = n
    return [[-y, x, 0], [x, y, 0], [0, 0, -1]] @ Rotation.from_rotvec(
        [0, tilt, 0]
    ).as_matrix()


norm = np.linalg.norm


class Arm:
    def __init__(self, model):
        self.m = model
        # Guard against small servo lag beside a wall. This model contains only the workcell.
        model.geom_margin[model.geom_bodyid == model.body("bin").id] = 0.0012
        self.f = mj.MjData(model)
        self.k = model.body("gripper_base").id
        self.lo, self.hi = model.jnt_range[:7].T + [[0.025], [-0.025]]
        self.jp, self.jr = np.empty((2, 3, model.nv))

    def fk(self, q):
        f = self.f
        f.qpos[:7] = q
        mj.mj_kinematics(self.m, f)
        r = f.xmat[self.k].reshape(3, 3).copy()
        return f.xpos[self.k] + r[:, 2] * 0.118, r

    def jacobian(self, p):
        mj.mj_comPos(self.m, self.f)
        mj.mj_jac(self.m, self.f, self.jp, self.jr, p, self.k)

    def clamp(self, q):
        return use_clip(q, self.lo, self.hi)

    def ik(self, pos, rot, q, m=47, /):
        q = self.clamp(q)
        for _ in range(m):
            p, r = self.fk(q)
            dp = pos - p
            w = rv(rot @ r.T)
            if dp @ dp < 0.00028**2 and w @ w < 0.002**2:
                return q
            self.jacobian(p)
            J = np.vstack((self.jp, self.jr * 0.16))[:, :7]
            goal = np.r_[dp, 0.16 * w]
            h = J.T @ J
            h.flat[::8] += 0.00013
            dq = use_linalg_solve(h, J.T @ goal)
            new = self.clamp(q + dq / max(1, max(abs(dq)) / 0.36))
            if abs(new - q).max() < 1e-6:
                break
            q = new
        return None

    def seeds(self, xy):
        yaw = np.degrees(az(xy))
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
            self.jacobian(x)
            a = self.jp[:, :7]
            b = self.jr[:, :7]
            z = rv(r @ w.T)
            free = np.ones(7, bool)
            for _ in range(4):
                j = a * free
                k = (b * free) * (0.065 if it < 15 else 0.005)
                h = j.T @ j + k.T @ k
                h.flat[::8] += 0.00008
                v = use_linalg_solve(h, j.T @ dp + k.T @ (0.015 * z))
                bad = ((q < self.lo + 0.003) & (v < 0)) | (
                    (q > self.hi - 0.003) & (v > 0)
                )
                if not bad.any():
                    break
                free[bad] = False
            q = self.clamp(q + v / max(1, max(abs(v)) / 0.25))
        return None

    def safe(self, seq, width):
        f = self.f
        f.qpos[7:9] = [width / 2, -width / 2]
        for start, end in zip(seq, seq[1:]):  # noqa: RUF007 - shared compact form avoids another import
            for q in np.linspace(
                start, end, max(6, int(use_ceil(abs(end - start).max() / 0.045)) + 1)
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
            if q is not None and self.safe([up, q, self.home_angles], 0.07):
                return q


class Motor:
    def begin_attempt(self, k, info):
        ids, p = self.packet[k]
        v = p[:, :2] - info["xy"]
        n = info["axis"]
        m = (
            (abs(v @ n) < info["opening"] / 2 + 0.002)
            & (abs(v @ perp(n)) < 0.0128)
            & (p[:, 2] > info["tip"] - 0.0008)
        )
        self.io.start_attempt(ids[m] if m.any() else ids, info)

    def __init__(self, io):
        self.io = io
        self.arm_model = Arm(io.arm)  # robot-only planning model
        self.arm_model.home_angles = self.q = io.home
        self.width = 0.070
        self.state = self.setpoint()

    def setpoint(self):
        return np.r_[self.q, self.width / 2, -self.width / 2]

    def hold(self, t):
        self.state = self.io.tick(self.setpoint(), round(t / self.io.dt))

    def move(self, n, v, t, w=None, s=2.2, /):
        # n, v, t, w and s denote phase, target, duration, jaw opening and speed.
        self.io.phase(n)
        w = self.width if w is None else w
        start = self.setpoint()
        delta = np.r_[v, w / 2, -w / 2] - start
        n = int(
            use_ceil(
                max(t, 1.88 * max(abs(delta[:7])) / s, abs(w - self.width) / 0.18)
                / self.io.dt
            )
        )
        for x in use_arange(1, n + 1) / n:
            self.state = self.io.tick(start + (x**3 * (10 + x * (-15 + 6 * x))) * delta)
        self.q = v
        self.width = w

    def separate(self, label, p):
        move, hold = self.move, self.hold
        delta = p[:, :2] - self.io.bin[:2]
        center = use_median(delta, 0)
        bounds = use_array([0.085, 0.09])
        a = (abs(center) - bounds).argmax()
        out = np.eye(2)[a] * np.sign(center[a])
        gap = min(delta @ out) - bounds[a]
        if not 0.012 <= gap <= 0.08:
            return False
        xy = (
            self.io.bin[:2]
            + center
            + out * (bounds[a] + max(0.016, gap - 0.021) - center @ out)
        )
        plan = self.arm_model.sweep(xy, out, 0.074)
        if not plan or not self.arm_model.safe([self.q, *plan, self.io.home], 0.001):
            return False
        self.begin_attempt(
            label,
            {"xy": xy, "axis": out, "rule": "sweep", "opening": 0.001, "tip": 0.001},
        )
        up, pre, q, go, away = plan
        move("approach", up, 0.7, 0.001)
        move("align", pre, 0.55)
        move("descend", q, 0.58)
        hold(0.15)
        move("slide", go, 0.75)
        hold(0.07)
        move("clear", away, 0.44)
        move("home", self.io.home, 0.7, 0.07)
        hold(0.2)
        self.io.finish_attempt()
        return True

    def pick(self, plan, width, drop, cloud, cam):
        def home(tag="home"):
            move(tag, self.io.home, 0.85, 0.07)
            hold(0.22)

        move, hold = self.move, self.hold
        q, pre, up = plan
        move("approach", up, 0.65, width)
        # Revalidate the contact patch in a new image. Masks have no persistent identity.
        point = self.arm_model.fk(q)[0][:2]
        old = cloud[norm(cloud[:, :2] - point, axis=1) < 0.041]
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
            miss = float(use_quantile(residual, 0.55))
            self.io.report(mismatch_mm=round(miss * 1000, 2))
            if miss > 0.006:
                self.io.report(cancel="view changed", rescan=self.io.now)
                return home("rescan")
        move("align", pre, 0.56)
        move("descend", q, 0.47)
        hold(0.125)
        move("close", q, 0.36, 0.0004)
        hold(0.11)
        measured = self.state[7] - self.state[8]
        self.io.report(measured=round(float(measured) * 1e3, 2), close=self.io.now)
        move("extract", pre, 0.46)
        move("lift", up, 0.68)
        hold(0.08)
        if self.state[7] - self.state[8] < 0.0012:
            self.io.report(abort="empty", empty=self.io.now)
            return home()
        move("transfer", drop, 1.18, None, 1.75)
        hold(0.14)
        self.io.report(release=self.io.now)
        move("release", drop, 0.32, 0.07)
        hold(0.2)
        home()


def candidates(p):
    """Yield grips in cost order from a segmented wrist point cloud in metres.

    In the jaw frame r is a pair of positions on the closing axis, j is
    the strip offset and n counts supporting samples. Distances in the
    projection are in mm. Heights h and t and all returned lengths use m.
    The final integer tie breaker is the original enumeration order.
    """
    # A half turn of complex phasors becomes 90 pairs of real coordinates.
    x = p[:, :2] * 1e3
    z = p.T[2]
    h = use_quantile(z, 0.98)
    c = np.average(x, 0, z**3)
    A = np.exp(use_arange(90)[:, None] * np.pi / 90 * 1j).view("d")
    l = use_ptp(x @ A.T, 0)
    H = []
    m = z > 0.68 * h

    # Start at the tightest oriented box. Visit alternate directions.
    for a in use_roll(A, -(l * use_roll(l, 45)).argmin(), 0)[::2]:
        K = use_array([a, perp(a)])
        u, v = K @ (x - c).T
        for j in range(-56, 57, 7):
            y = abs(v - j)
            U = np.r_[-np.inf, np.sort(u[m & (y < 15)]), np.inf]
            D = np.diff(U)
            (E,) = use_where(D > 12)

            # Consecutive gaps bound one possible pinch.
            for i, k in zip(E, E[1:]):  # noqa: RUF007 - keep the standalone kernel NumPy-only
                l, b = r = U[[i + 1, k]]
                if k - i > 9 and 2 < (w := b - l) < 65:
                    n = (abs(r - u[m & (y < 10), None]) < 3).sum(0)
                    w = min(70, w + min(max(16, 35 - w), 2 * min(D[[i, k]]) - 21))
                    b = r.mean()
                    o = [b, j] @ K
                    t = max(
                        h * 0.24,
                        0.0012,
                        z[
                            (y < 13)
                            & (abs(abs(u - b) - w / 2 - 4.5) < 5.5)
                            & (z < 0.68 * h)
                        ].max(initial=0)
                        + 0.001,
                    )

                    # Signed integer counts give ~n == -(n+1).
                    H += (
                        (
                            -min((r * r + j * j) / ~n),
                            len(H),
                            min(h / 2, h - t),
                            ((c + o) * 0.001, a, t, h, w * 0.001, -o * 0.001, "patch"),
                        ),
                    )

    # First minimize the weaker side's cost. Rerank 48 by usable depth.
    for *_, g in sorted((q / d, q, i, g) for q, i, d, g in sorted(H)[:48] if d > 0):
        yield g


def clear(io, n=12, camera="wrist"):
    """Observe, plan and execute at most n attempts through the depth-only port."""
    motor = Motor(io)
    motor.hold(0.7)

    def observe(angle, time):
        view = io.home.copy()
        view[0] = angle
        motor.move("look", view, time)
        motor.hold(0.18)
        return scan(motor, camera)

    past = []
    swept = 0
    searched = False
    for _ in range(n):
        groups, hidden = scan(motor, camera)
        if not groups and not searched:
            # A finger can hide an *entire* small object. Certify an empty desk from both sides.
            searched = True
            for offset in [0.48, -0.48, 0]:
                groups, hidden = observe(io.home[0] + offset, 0.56)
                if groups:
                    break
        if groups and all(l in hidden for l, _ in groups):
            _, cloud = max(groups, key=lambda t: len(t[1]))
            xy = cloud[:, :2].mean(0)
            groups, hidden = observe(use_clip(az(xy), -0.78, 0.78), 0.55)

        def skip(p):
            return max(
                (i for x, i in past if norm(p[:, :2].mean(0) - x) < 0.032), default=0
            )

        for label, p in sorted(
            groups, key=lambda x: (x[0] in hidden, skip(x[1]), -priority(x[1]))
        ):
            chosen = None
            scene = np.concatenate([p[:0]] + [g for l, g in groups if l != label])
            for idx, (xy, axis, tip, h, w, offset, tag) in enumerate(candidates(p)):
                if idx < skip(p):
                    continue
                # Sweep of the pad, including the occupied space behind a fully open finger.
                uv = scene[:, :2] - xy
                near = scene[
                    (abs(uv @ axis) < w / 2 + 0.011) & (abs(uv @ perp(axis)) < 0.014), 2
                ]
                if len(near) > 10:
                    tip = max(tip, use_quantile(near, 0.96) + 0.00125)
                    if tip > h - 0.003:
                        continue
                plan = motor.arm_model.pose(xy, axis, tip, h, w, motor.q)
                if not plan or not motor.arm_model.clear_fingers(scene, plan, w):
                    continue
                _, rot = motor.arm_model.fk(plan[0])
                if tip > h * 0.32 and abs(rot[2, 0]) > 0.1:
                    continue
                drop = motor.arm_model.delivery(
                    motor.drop_target, rot.T @ flat(offset), plan[2]
                )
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
        motor.begin_attempt(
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


def scan(io, cam, /):
    """Unproject once and carry the anonymous pixel indices through to scoring."""
    depth, _, f, eye, r = io.io.sense(cam)
    h, w = depth.shape
    a = (use_arange(w) + 0.5 - w / 2) / f
    b = (h / 2 - use_arange(h)[:, None] - 0.5) / f
    z = eye[2] + depth * (a * r[2, 0] + b * r[2, 1] - r[2, 2])
    near = abs(z[abs(z) < 0.003])
    cut = (
        use_clip(4.2 * use_median(near), 0.00155, 0.0036)
        if near.size > 200
        else 0.00155
    )
    y, x = use_where((depth > 0.215) & (z > cut) & (z < 0.2))
    pts = np.c_[a[x], b[y, 0], -np.ones(len(y))] * depth[y, x, None] @ r.T + eye
    delta = pts[:, :2] - io.io.bin[:2]
    box = abs(delta)
    # Assign less load to the side of the bin already above its midplane.
    load = (box < 0.064).all(1) * (pts[:, 2] - 0.061).clip(0)
    io.drop_target = io.io.bin - flat(
        (load @ delta / (0.1 + load.sum())).clip(-0.02, 0.02)
    )
    good = (
        (pts[:, 0] < -0.155)
        & (pts[:, 0] > -0.6)
        & (abs(pts[:, 1]) < 0.30)
        & (box > [0.093, 0.102]).any(1)
    )
    mask = np.zeros(depth.shape, "f")
    mask[y[good], x[good]] = 1
    labels, _count = ndimage.label(mask * (ndimage.uniform_filter(mask, 3) > 0.33))
    ids = labels[y, x]
    groups = [(k, pts[ids == k]) for k in use_where(np.bincount(ids) > 50)[0] if k]

    io.packet = {k: ((y * w + x)[ids == k], p) for k, p in groups}
    return groups, set(labels[ndimage.maximum_filter((depth > 0) & (depth < 0.235), 7)])


def priority(p):
    xy = p[:, :2]
    a, b = use_ptp(xy @ np.linalg.eigh(np.cov(xy.T))[1], 0)
    return len(p) * (4 if b > max(0.102, 2.15 * a) else 1)


def az(v):
    return np.arctan2(*-v[::-1])


def rv(r):
    return Rotation.from_matrix(r).as_rotvec()


use_quantile = np.quantile
use_arange = np.arange
use_clip = np.clip
use_array = np.array
use_linalg_solve = np.linalg.solve
use_roll = np.roll
use_ptp = np.ptp
use_where = np.where
use_median = np.median
use_ceil = np.ceil
