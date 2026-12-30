"""NERO 7-DoF (the Piper's gripper and wrist D435i moved onto its flange as one piece) console
core, on the bundled embodiment interface (dm.embodiment, dm.grip, dm.track). ARM=piper: the Piper's model for the
offline scripts (the driver below is the NERO's).

Perception: Fast-FoundationStereo (dm-ffs-d435, :8775) on the IR pair -> points in the IR1 frame -> colour frame ->
the arm's base (the embodiment's hand-eye, nero_handeye.py's + FK of the joints at the frame's exposure); SAM 3 (dm-sam3,
:8115) on the colour image picks the thing. Grasps: dm.grip.score_grasps with the embodiment's whole hand
against the environment's points. Motion: dm.embodiment.Realtime (dm.wbc's QP, the arm's covering spheres kept off
the cloud and the table) at 100 Hz on the tracked target (dm.track.Target). Force-limited grip (Arm.grip_soft).
Angles: the driver (Arm) speaks degrees (pyAgxArm's rad converted in it); dm speaks radians: converted at the calls
below.
"""
from __future__ import annotations

import collections
import concurrent.futures
import io
import json
import os
import pickle
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

HERE = Path(__file__).resolve().parent
DM = HERE
os.environ.setdefault("NERO_URDF", str(HERE / "assets/nero_gripper.urdf"))
os.environ.setdefault("NERO_MESHES", str(HERE / "assets/meshes"))
os.environ.setdefault("NERO_HAND_EYE", str(HERE / "config/handeye_nero.json"))
if str(DM) not in sys.path:
    sys.path.insert(0, str(DM))
from dm.embodiment import Realtime, Route, embodiment  # noqa: E402
from dm.grip import PRE, normals, score_grasps  # noqa: E402
from dm.perceive import _flying, outline, whole  # noqa: E402
from dm.plan import Planner  # noqa: E402
from dm.wbc import SetGoal, cloud_tree  # noqa: E402

FFS_URL = "http://127.0.0.1:8775/infer"
TIP, PINCH = 0.136, 0.118  # m along the gripper base's z: fingertips; where the pads' middle closes
OPEN_MAX = 0.070  # m, the fingers' full gap
EDGE_PX = 1  # px of depth dropped round every depth edge (Camera.cloud); -1: none
OUTLINE = 1.0  # a thing's sides carried on to its outline (dm.perceive.outline): no farther back than this, of its width; -1: no sides
TABLE_Z = 0.0  # m, the table in the arm's base before a plan has measured it (nero_handeye.py: 0.4 +- 1.5 mm from HOME's height)

EMB = embodiment(os.environ.get("ARM", "nero"))
_calibration = Path(EMB.extra["hand_eye"])
if not _calibration.is_file():
    raise FileNotFoundError("Missing NERO_HAND_EYE calibration. For offline testing use scripts/run_tests.sh.")
_calibration_data = json.loads(_calibration.read_text())
SIMULATION_ONLY = bool(_calibration_data.get("simulation_only"))
X = np.asarray(_calibration_data["tip_from_camera"], dtype=float)
if X.shape != (4, 4) or not np.isfinite(X).all():
    raise ValueError("Expected a finite 4x4 tip_from_camera matrix")  # camera (colour, optical) in the gripper base
HOME = np.degrees(EMB.home)  # the look pose; deg
REST = np.array([0, -99.5, 0, 122.3, 0, 0, 89.5])  # deg, folded: just inside the stops joints 2, 4 and 7 lie on once disabled
_local = threading.local()  # a MjData per thread: fk is called from the camera, servo and HTTP threads


class Stopped(Exception):
    pass


def fk(q):
    """The gripper base's pose in the arm's base at the joints q (deg): the embodiment model's."""
    if not hasattr(_local, "d"):
        import mujoco
        _local.d = mujoco.MjData(EMB.model()[0])
    return EMB.pose(np.radians(q), d=_local.d, site=None)


def skeleton(q):
    """Base, every joint's link origin, the gripper base, the two fingertips: points to draw the arm."""
    T = fk(q)
    pts = [np.zeros(3)] + [_local.d.xpos[b].copy() for b in EMB.model()[0].jnt_bodyid[:len(HOME)]] + [T[:3, 3]]
    tips = [T[:3, 3] + TIP * T[:3, 2] + s * 0.02 * T[:3, 1] for s in (-1, 1)]
    return np.array(pts), np.array(tips)


def ffs(left, right):
    buf = io.BytesIO()
    np.savez(buf, left=left, right=right)
    req = urllib.request.Request(FFS_URL, data=buf.getvalue(), method="POST")
    out = np.load(io.BytesIO(urllib.request.urlopen(req, timeout=10).read()))
    return out["depth"], float(out["ms"])


Z_RANGE = (0.12, 1.2)  # m: the depths a cloud is made of (the D435i's nearest; beyond the arm's reach is nothing to it)


class Camera:
    """The wrist D435i: colour 1280x720 and the IR pair 848x480, 30 Hz."""

    def __init__(self):
        import pyrealsense2 as rs
        self.rs = rs
        self._pipe_lock = threading.Lock()
        self.pipe = None
        self.prof = None
        self.color_frame_num = 0
        self._last_color_sig: bytes | None = None
        self._last_color_change_t = time.time()
        self._stale_grabs = 0
        self.color_stale_s = 0.0
        self.color_stale = False
        self._start_pipeline()

    def _start_pipeline(self):
        rs = self.rs
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 30)
        cfg.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 30)
        cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 30)
        for attempt in range(3):  # after an unclean stop the first start may deliver nothing
            try:
                self.prof = self.pipe.start(cfg)
                self.pipe.wait_for_frames(8000)
                break
            except RuntimeError:
                try:
                    self.pipe.stop()
                except RuntimeError:
                    pass
                if attempt == 2:
                    raise
                time.sleep(0.5)
        self.depth_scale = float(self.prof.get_device().first_depth_sensor().get_depth_scale())
        ir = self.prof.get_stream(rs.stream.infrared, 1)
        co = self.prof.get_stream(rs.stream.color)
        self.ii = ir.as_video_stream_profile().get_intrinsics()
        self.ci = co.as_video_stream_profile().get_intrinsics()
        e = ir.get_extrinsics_to(co)
        self.ir_R, self.ir_t = np.array(e.rotation).reshape(3, 3), np.array(e.translation)  # rows of R^T
        self._last_color_sig = None
        self._last_color_change_t = time.time()
        self._stale_grabs = 0
        self.color_stale_s = 0.0
        self.color_stale = False

    def reset(self, hardware: bool = False) -> None:
        """Recover from a frozen D435i RGB stream (soft pipeline restart, or USB hardware_reset)."""
        with self._pipe_lock:
            dev = None
            if self.prof is not None:
                try:
                    dev = self.prof.get_device()
                except Exception:
                    dev = None
            if self.pipe is not None:
                try:
                    self.pipe.stop()
                except Exception:
                    pass
            if hardware and dev is not None:
                try:
                    dev.hardware_reset()
                except Exception:
                    pass
                time.sleep(2.5)
            else:
                time.sleep(0.35)
            self._start_pipeline()

    def start_imu(self):
        """The wrist accelerometer on its own pipeline (200 Hz): where shaking is felt. self.imu: (t, ax, ay, az)."""
        rs = self.rs
        self.imu = collections.deque(maxlen=24000)  # 2 min (20 s lost the start of every grasp's log)
        dev = self.prof.get_device().get_info(rs.camera_info.serial_number)
        self.ipipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(dev)
        cfg.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, 200)
        self.ipipe.start(cfg)

        def run():
            t0 = None  # host time of the device clock's zero: the samples keep the device's spacing (this thread
            while True:  # waits on the GIL like any other, and time.time() here put that into the spectrum)
                for f in self.ipipe.wait_for_frames(2000):
                    m, ts = f.as_motion_frame().get_motion_data(), f.get_timestamp() / 1000.0
                    t0 = time.time() - ts if t0 is None else t0
                    self.imu.append((t0 + ts, m.x, m.y, m.z))
        threading.Thread(target=run, daemon=True).start()

    def grab_rgbd(self):
        """Colour (1280x720 RGB), IR left/right (848x480 Y8), native D435i depth (848x480 m, IR1 frame), and IR1 timestamp."""
        with self._pipe_lock:
            fs = self.pipe.wait_for_frames(5000)
            irf = fs.get_infrared_frame(1)
            cf = fs.get_color_frame()
            color = np.asanyarray(cf.get_data()).copy()
            ir = [np.asanyarray(fs.get_infrared_frame(i).get_data()).copy() for i in (1, 2)]
            depth_m = np.asanyarray(fs.get_depth_frame().get_data(), dtype=np.float32) * self.depth_scale
            c_fnum = int(cf.get_frame_number())
        # Detect D435i RGB-only hardware freeze (where IR1/IR2 keep streaming while wait_for_frames repeats 1 stale color frame!)
        now_t = time.time()
        sy_sig, sx_sig = max(1, color.shape[0] // 16), max(1, color.shape[1] // 16)
        sig = color[::sy_sig, ::sx_sig].tobytes()
        if self._last_color_sig is not None and sig == self._last_color_sig:
            self._stale_grabs += 1
            self.color_stale_s = now_t - self._last_color_change_t
            self.color_stale = bool(self._stale_grabs >= 10 and self.color_stale_s >= 1.5)
        else:
            self._last_color_sig = sig
            self._last_color_change_t = now_t
            self._stale_grabs = 0
            self.color_stale_s = 0.0
            self.color_stale = False
        self.color_frame_num = c_fnum
        if irf.get_frame_timestamp_domain() == self.rs.timestamp_domain.global_time:
            t = irf.get_timestamp() / 1000.0
        else:  # hardware clock only: arrival time less a frame's transfer
            t = time.time() - 0.035
        return color, ir[0], ir[1], depth_m, t

    def grab(self):
        """Colour, IR left, IR right, and when the IR pair was exposed (s, this host's clock)."""
        color, ir1, ir2, _depth_m, t = self.grab_rgbd()
        return color, ir1, ir2, t

    def cloud(self, z, q, color=None):
        """FFS depth (IR1) -> points in the base, their colour pixel (u, v), their RGB if `color`. Not the pixels on a
        depth edge, nor EDGE_PX more: stereo smears the depth across a silhouette, and a bottle at the table's edge
        (the floor 0.7 m behind it) grew a veil of points along both sides, where the fingers pass. Of the obstacle
        voxels within 8 cm of it 32 / 24 / 33 were left after the plan had taken the bottle's own out (three views),
        with the edges dropped 0; its points below the table 456 -> 169; the cloud 18 % smaller. The fifth: the points
        the colour image does not show (the IR pair sees 87 x 58 deg, the colour camera 69 x 42), obstacles as any
        other, with no pixel to mask. (A cabinet's ceiling, 23 deg off the axis of the look into it, was in the depth
        image and never in the QP's cloud: the wrist camera went 36 mm into the board.)"""
        ok = (z > Z_RANGE[0]) & (z < Z_RANGE[1])
        if EDGE_PX >= 0:
            edge = _flying(z).reshape(z.shape)
            ok &= ~(binary_dilation(edge, iterations=EDGE_PX) if EDGE_PX else edge)
        v, u = np.nonzero(ok)
        d = z[v, u]
        ii, ci = self.ii, self.ci
        p_ir = np.stack([(u - ii.ppx) / ii.fx * d, (v - ii.ppy) / ii.fy * d, d], 1)
        p_c = p_ir @ self.ir_R + self.ir_t
        uc = np.round(p_c[:, 0] / p_c[:, 2] * ci.fx + ci.ppx).astype(int)
        vc = np.round(p_c[:, 1] / p_c[:, 2] * ci.fy + ci.ppy).astype(int)
        inside = (uc >= 0) & (uc < ci.width) & (vc >= 0) & (vc < ci.height)
        B = fk(q) @ X
        P = p_c @ B[:3, :3].T + B[:3, 3]
        pts, uc, vc = P[inside], uc[inside], vc[inside]
        rgb = color[vc, uc] if color is not None else None
        return pts, uc, vc, rgb, P[~inside]

    def project(self, pts, q):
        """Base-frame points -> colour pixels (N x 2) and their depth in the camera."""
        B = np.linalg.inv(fk(q) @ X)
        p = pts @ B[:3, :3].T + B[:3, 3]
        ci = self.ci
        return np.stack([p[:, 0] / p[:, 2] * ci.fx + ci.ppx, p[:, 1] / p[:, 2] * ci.fy + ci.ppy], 1), p[:, 2]

    def stop(self):
        self.pipe.stop()


MIN_SCORE = 0.15  # SAM 3's score an instance needs
GUESS_SCORE = 0.05  # with none at MIN_SCORE, its best one from this on is shown as a guess (on the table from HOME: things
# not there score under 0.01; 'sign' 0.10 was the name tag, 'white case' 0.12 the bit set's box - right as often as wrong)


TIE = 0.82  # a second instance at MIN_SCORE and this much of the best's score, a thing's size (no more than 4 times
# the best's pixels): the prompt singles out none, and none is taken. (First looks from HOME, 80 seeds: where the best
# was another thing than the one asked for, the one asked for scored 0.86-0.99 of it: 'tuna fish can' 0.178 the spam
# can / 0.175 the tuna can, 0.243 the mug / 0.233 the can, 0.738 / 0.633; 'chocolate pudding box' 0.645 the sugar box /
# 0.566 the pudding box. Where the best was the thing, the second scored 0.12-0.78 of it, but 'tomato soup can' 0.887 /
# the spam can 0.863: that one is not taken either. A look from over them tells them apart no better (a can's lid 0.01-
# 0.06, the box's plain face 0.13-0.17 against the other's 0.45-0.56), nor do other words for them. 'lego brick' on a
# bare table: the brick 0.58 on 3174 px, two stretches of table 0.55 and 0.53 on 44 thousand px each: not things.)
LOW_SCORE = 0.001  # what SAM 3 is asked down to when a judge looks through its instances: with none at GUESS_SCORE the
# judge may still find the thing among them. Asked for 'milk' and not 'milk carton' SAM 3 offers nothing on 66 of 300
# first looks (HOPE scans; right 147, wrong 45 with the TIE rule); judged 217 and 7, with this 270 and 7 (300 more
# looks: 213 and 2 -> 266 and 2). Named as the pack has it +3 and +6 right of 300, on the 64 px YCB scans +1, none
# more wrong.
# Asked for a thing that is not there: 12 of 300 more false ones.
SAME = 0.06  # m: an instance of a second look is the first look's thing within this of its middle (2.6-4.0 cm on 24
# second looks; the nearest other thing 8.8-21.6 cm: a first look's pudding box, its second look 12.6 cm off on
# the sugar box with the box itself under MIN_SCORE). (redetect's 8 cm is the tracker's, level only.)


JUDGE = "http://127.0.0.1:8117"  # services/judge_server.py: a small VLM's yes or no about each instance
SURE = 0.9  # of the judged instances' shares of belief (softmax of its log-odds + ln SAM 3's score), the best one's
# lead over the next that singles it out; and the judge says yes to it (log-odds over 0). Else none is taken.
# SAM 3 names a thing by its kind, not by what is printed on it: of 300 first looks at a grocery among two more of
# its kind (HOPE scans, 12 kinds) its best instance is the thing in 227 and another in 67; declining on a TIE 155 and
# 16, 129 not taken. Judged: 279 and 4, 17 not taken (300 more looks: 282 / 2 / 16; the frame blurred 1.2 px with
# noise and JPEG: 263 / 8; the textures at 64 px: 232 / 5; asked as 'box of ...': 276 / 5). At 0.5: 4 more right,
# 2 more wrong (on the YCB scans below 6 and 5); at 0.99: 7 fewer right. Judging only on a TIE leaves the 16 wrong
# ones SAM 3 scores apart.
# Asked for a thing that is not there, one of 2 or more is still taken in 92 of 300 (unjudged 159; without the
# judge's yes 160: it took the least unlike of three it said no to). The yes costs 2-4 right ones of 300 on those
# scans and 8 of 300 on ManiSkill's YCB scans (64 px textures: nothing printed to read; 267 and 1 against SAM 3 alone
# 275 and 2). A single instance SAM 3 offers is not judged: with the yes asked of it too, 23 fewer false ones of 300
# and 2 fewer right, but 10 more right ones lost on the YCB scans and 3 of 20 small things (a 64 px padlock is none).


def ask(color, labels, ids, prompt):
    """The judge's log-odds (yes over no) that each of the instances `ids` is a <prompt>; OSError with no judge."""
    buf = io.BytesIO()
    np.savez(buf, image=color, labels=labels, ids=np.array(ids), prompt=prompt)
    with urllib.request.urlopen(urllib.request.Request(JUDGE, data=buf.getvalue(), method="POST"), timeout=20) as r:
        return np.load(io.BytesIO(r.read()))["logodds"]


def choose(sc, lo):
    """Of instances SAM 3 scores `sc` and the judge `lo` (log-odds): the one singled out (SURE), else None."""
    s = np.asarray(lo, float) + np.log(sc)
    p = np.exp(s - s.max())
    p /= p.sum()
    o = np.argsort(-p)
    return int(o[0]) if p[o[0]] - p[o[1]] >= SURE else None


def find(prompt, color, judge=False):
    """SAM 3 instance labels (H x W, 0 none, 1 the one to take, 2, ...) on the colour image, its ms, instance 1's
    score (under MIN_SCORE, label 1 is a guess, from GUESS_SCORE on, or there is none), whether none is singled out
    (a TIE, or the judge is not SURE) and a note on what the judge did.
    `judge` (a look that picks by the prompt alone): with 2 or more instances of a thing's size from HOME (300-60000
    px, the first 5 from GUESS_SCORE on, SAM 3's best among them) the judge chooses, and its choice is instance 1.
    With none from GUESS_SCORE on, it looks through what SAM 3 marked under that (the first 8 of a thing's size) and
    takes one it says yes to. With no judge answering: SAM 3's best and the TIE rule."""
    from dm.eyes import SAM3, _post
    out = _post(SAM3, images=color[None], prompt=prompt, min_score=LOW_SCORE if judge else GUESS_SCORE)
    labels, sc = out["labels"][0], out["inst_scores"][0]
    px = np.bincount(labels.ravel(), minlength=len(sc) + 1)[1:]
    g = int((sc >= GUESS_SCORE).sum())  # the instances SAM 3 offers
    tie, note = bool(g > 1 and sc[1] >= max(MIN_SCORE, TIE * sc[0]) and 0 < px[1] <= 4 * px[0]), ""
    k = np.flatnonzero((px > 300) & (px < 60000)) if judge else np.zeros(0, int)
    k = k[k < g][:5] if g else k[:8]
    if len(k) > 1 and k[0] == 0 or len(k) and not g:
        try:
            lo = ask(color, labels, (k + 1).tolist(), prompt)
        except OSError as e:
            note = f"no judge ({e}): SAM 3's best"
        else:
            j = choose(sc[k], lo) if len(k) > 1 else 0
            if j is not None and lo[j] <= 0:
                j = None  # (only one the judge says yes to: the least unlike of three it says no to is not the thing)
            tie, rest = g > 0 and j is None, ", ".join(f"{x:+.1f}" for i, x in enumerate(lo) if i != j)
            note = "the judge " + (f"singles out none ({rest})" if j is None else f"takes SAM 3's " + (
                "best" if k[j] == 0 else f"number {k[j] + 1}") + f" ({lo[j]:+.1f}" + (f"; the others {rest})" if rest else ")"))
            if j is not None:  # its choice first, the others as SAM 3 scored them
                order = [k[j]] + [i for i in range(len(sc)) if i != k[j]]
                lut = np.zeros(len(sc) + 1, np.uint8)
                lut[np.array(order) + 1] = np.arange(1, len(sc) + 1)
                labels, sc, g = lut[labels], sc[order], max(g, 1)
    labels[labels > (1 + int((sc[1:] >= MIN_SCORE).sum()) if g else 0)] = 0
    return labels, float(out["ms"]), float(sc[0]), tie, note


def pick(ins, near=None, tie=False):
    """The instance to take of `instances`: by the prompt alone the best scored, none on a TIE; on a second look the
    one nearest `near` (the first look's middle) within SAME of it, else none."""
    if near is None:
        return None if tie or not ins else ins[0]
    d = {i["id"]: np.linalg.norm(np.array(i["centre"]) - near) for i in ins if i["centre"] is not None}
    return min((i for i in ins if d.get(i["id"], 1.0) < SAME), key=lambda i: d[i["id"]], default=None)


PART_SCORE = 0.5  # SAM 3's score a part needs ('handle of the mug': 0.82 or more on the 27 frames where the handle
# shows; 0.24 or less on 30 frames of a hammer, screwdriver, bowl, bottle and banana, and those pass MIN_SCORE)


def handle(prompt, color, mask):
    """The thing's handle as SAM 3 marks it on the colour image ('handle of the <prompt>'): its best scored instance
    (PART_SCORE or more) lying mostly on the thing's own mask, as a mask; None without one. (From over a mug, in
    every pose: 15 of 15 found, IoU 0.95 with the true handle; its 250-1050 points 73-100 % on the handle, the rest
    on the wall beside its roots. ponytail: a call of its own, +0.2 s a plan; the service takes both prompts in one
    call, the image encoded once, +0.09 s.)"""
    from dm.eyes import SAM3, _post
    lab = _post(SAM3, images=color[None], prompt=f"handle of the {prompt}", min_score=PART_SCORE)["labels"][0]
    return next((m for m in (lab == i for i in range(1, int(lab.max()) + 1)) if (m & mask).sum() > 0.5 * m.sum()), None)


def instances(lab, pts, uc, vc):
    """Per SAM instance: id, pixels, image centre (px) and the 3D median of its points (base frame)."""
    out = []
    for i in range(1, int(lab.max()) + 1):
        m = lab == i
        if not m.any():
            continue
        v, u = np.nonzero(m)
        on = m[vc, uc]
        c3 = np.median(pts[on], 0).tolist() if on.sum() > 20 else None
        cut = int(m[[0, -1]].sum() + m[:, [0, -1]].sum()) > 10  # on the image's border: the rest of it is out of view
        out.append({"id": i, "px": int(m.sum()), "uv": [float(u.mean()), float(v.mean())], "centre": c3, "cut": cut})
    return out


def arm_floor(tz):
    """The arm's own table under a thing that stands 5 cm or more over it (on a shelf: tz is then the hand's plane
    only, the links may be under it), else None: tz is every sphere's plane."""
    return TABLE_Z if tz >= TABLE_Z + 0.05 else None


def planes(tz):
    """dm's plane arguments for a thing standing at tz (see arm_floor)."""
    f = arm_floor(tz)
    return dict(floor_z=tz) if f is None else dict(floor_z=f, support_z=tz)


def qp_reaches(q_from, q_to):
    """Whether the QP reaches q_to from q_from (rad), without a cloud but with floor and self-collision constraints."""
    rt, at = Realtime(EMB, floor_z=TABLE_Z, dt=0.01), np.array(q_from, float)
    for _ in range(600):
        at = rt.step(at, SetGoal(None, posture=q_to), None, 0.01)
        if np.abs(at - q_to).max() < np.radians(0.5):
            return True
    return False


def straight(q_from, q_to, env):
    """Whether the straight line in the joints from q_from to q_to (rad: the QP's joint move) keeps the arm's spheres
    2 cm off the points `env`, or as far off as each is at its two ends (those are checked by who chose them). The QP
    only pushes away from what is near, it finds no way round: with a cabinet's front edge between the hand and where
    it was to look from, or its pre-grasp posture, it stood 20 s 17 mm from it."""
    from scipy.spatial import cKDTree
    if not len(env):
        return True
    f = _local.sf = getattr(_local, "sf", None) or SelfFilter()  # (its own MjData a thread, as fk's: the UI plans in several)
    # (not a point alone, with under two others within 3 cm: stereo noise, as dm.grip's HIT_PTS. One such point 28 cm
    # over the table, 21 mm off the arm where it looked from, stood in the fingers' way to a mug's handle: no way, 2
    # plans of 6. 3 cm: `dark`'s grid is 2 cm, 2.8 across a cell's face, and a sheet of it one cell thick stays)
    env = env[cKDTree(env).query(env, k=3)[0][:, -1] < 0.03] if len(env) > 2 else env[:0]
    if not len(env):
        return True
    tree, n = cKDTree(env), max(2, int(np.ceil(np.abs(q_to - q_from).max() / np.radians(2))))
    room = np.array([f.room(tree, np.degrees(q_from + (q_to - q_from) * s)) for s in np.linspace(0, 1, n + 1)])
    # (each sphere against its own ends: the hand 3 mm from a neighbour at the pre-grasp says nothing of the wrist)
    return bool((room.min(0) > np.minimum(0.02, np.minimum(room[0], room[-1])) - 0.002).all())


LOOK_R = 0.45  # m, the camera's range in the second look at a thing the image's border cut
LOOK = ((45, LOOK_R), (60, LOOK_R), (30, LOOK_R))  # (elevation deg, range m), the first the arm reaches
# from over the thing: every level closing line lies across the view, so both sides a pad would touch are on the
# mask's outline (from HOME, 0.42 m over the table's middle, a thing 25 cm off is seen 30 deg off the vertical and its
# far side not at all: 39 mm read for a 47 mm box, 27 for a 46 mm banana). All 58 things of the sim's pool are reached.
OVER = ((90, 0.35), (90, 0.28), (75, 0.35), (60, 0.35))


# a look into what the image's top cuts (a cabinet): the most level the arm reaches first. From the opening's own
# height the IR pair sees its whole frame and the room under its ceiling; from 30 deg over it the ceiling's top and
# nothing of what is under that
UP = ((10, 0.6), (20, 0.5), (30, 0.5))


def look_at(c, q_deg, az=0.0, views=LOOK, seen=None):
    """Joints (deg) whose camera looks at the point c (m, base) from `views`, back toward the arm's base and up, the
    image level; of the elevations and the two rolls the first the QP takes the arm to (its self-collision spheres
    stop the elbow 10 deg short of what the joint limits allow), else None.
    `seen` (Seen): only a view whose arm and line of sight are clear of what the looks so far showed and hid, with
    a straight way there in the joints. (From
    HOME, 0.42 m straight above the table, a 24 cm bottle 25 cm off the image's middle showed its lower 15 cm only:
    taken for the whole thing, a top grasp was planned through its middle and closed on nothing.)"""
    K = np.linalg.inv(fk(HOME) @ X) @ EMB.pose(np.radians(HOME), site="pinch_site")  # the pinch site in the camera
    back = -np.array([c[0], c[1], 0.0]) / np.linalg.norm(c[:2])
    back = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]]) @ back  # `az` rad round
    for el, r in views:
        z = -(np.cos(np.radians(el)) * back + np.sin(np.radians(el)) * np.array([0, 0, 1.0]))  # the optical axis
        for s in (1, -1):
            x = s * np.cross([0, 0, 1.0], back)  # (level, and defined straight down too)
            B = np.eye(4)
            B[:3, :3], B[:3, 3] = np.stack([x, np.cross(z, x), z], 1), c - r * z
            P = B @ K
            q = EMB.ik(P[:3, 3], P[:3, 2], P[:3, 0], np.radians(q_deg), restarts=30)
            if q is None or (fk(np.degrees(q)) @ X)[:3, 2] @ z < 0.999:  # (the pinch's x fits either way round)
                continue
            if seen is not None and not (seen.free(q, c) and straight(np.radians(q_deg), q, np.vstack([seen.pts, seen.dark]))):
                continue
            if qp_reaches(np.radians(q_deg), q):
                return np.degrees(q)
    return None


def voxel_first(pts, cell):
    """Index of the first point in every `cell` m voxel, in the voxels' sorted order: one int64 key per voxel (21 bits
    an axis, +-8 km at 8 mm). np.unique(axis=0) on the same 166k points took 58-74 ms holding the GIL, and the 100 Hz
    servo thread stood still for it 3-4 times a second (the arm's shake); this is 4-7 ms."""
    k = np.floor(pts / cell).astype(np.int64) + 2 ** 20
    # (no points: a frame with no depth, the camera 2 cm from a wall; min() of nothing stopped the capture for 1 s)
    assert not len(k) or (k.min() >= 0 and k.max() < 2 ** 21), "points outside the voxel key's range"
    return np.unique((k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2], return_index=True)[1]


class Arm:
    """NERO over CAN (pyAgxArm, firmware 1.20); the gripper on its flange is the SDK's AgxGripper (the Piper's: the
    same frames). Every wait checks `stop` (a threading.Event): set it and the arm holds."""

    def __init__(self, port="can0"):
        if SIMULATION_ONLY:
            raise RuntimeError("Cannot initialize a real arm with a simulation fixture")
        from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config
        self.r = AgxArmFactory.create_arm(
            create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V120, channel=port))
        self.g = self.r.init_effector(self.r.OPTIONS.EFFECTOR.AGX_GRIPPER)
        self.r.connect()
        t0 = time.time()
        while (self.r.get_joint_angles() is None or self.r.get_arm_status() is None
               or self.r.get_driver_states(len(HOME)) is None):  # (the enable flags: the slow frames)
            assert time.time() - t0 < 3, f"no feedback from the arm on {port}"
            time.sleep(0.02)
        self.speed = None  # the MOVE J % the firmware was last given
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.hist = collections.deque(maxlen=600)  # (t, joints) at ~200 Hz: the joints at a camera frame's moment
        threading.Thread(target=self._record, daemon=True).start()

    def _record(self):
        while True:
            m = self.r.get_joint_angles()
            if not self.hist or self.hist[-1][0] != m.timestamp:
                self.hist.append((m.timestamp, np.degrees(m.msg)))
            time.sleep(0.004)

    def joints_at(self, t):
        """Joint readings at time t (interpolated), and the joint speed there (deg/s, max over joints)."""
        h = list(self.hist)
        if len(h) < 2:
            return self.joints(), 0.0
        ts = np.array([x[0] for x in h])
        Q = np.array([x[1] for x in h])
        q = np.array([np.interp(t, ts, Q[:, k]) for k in range(Q.shape[1])])
        i = int(np.clip(np.searchsorted(ts, t), 5, len(ts) - 1))
        sp = float(np.max(np.abs(Q[i] - Q[i - 5]) / max(1e-3, ts[i] - ts[i - 5])))
        return q, sp

    def joints(self):
        return np.degrees(self.r.get_joint_angles().msg)

    def gripper_m(self):
        g = self.g.get_gripper_status()
        return g.msg.value if g is not None else 0.0  # (no gripper frame yet)

    def status(self):
        s = self.r.get_arm_status().msg
        return {"ctrl_mode": str(s.ctrl_mode), "arm_status": str(s.arm_status), "err": int(s.arm_status),
                "ok": int(s.arm_status) == 0, "enabled": list(self.r.get_joints_enable_status_list())}

    def hold_here(self):
        q = self.joints()
        for _ in range(10):
            self.send(q, 10)
            time.sleep(0.02)

    def send(self, q, speed):
        """MOVE J to q (deg) at speed % of the joints' maximum (the SDK clamps q to the joint limits)."""
        if speed != self.speed:
            self.r.set_speed_percent(int(speed))
            self.speed = speed
        self.r.move_j(np.radians(q).tolist())

    def ramp(self, b, T, speed=20):
        """Min-jerk joint move to b (deg) over T s, streamed at 100 Hz. No collision check: power_up.py's and
        power_down.py's known paths only. Returns the joints' error at the end (deg)."""
        a, t0 = self.joints(), time.time()
        while (t := time.time() - t0) < T + 0.5 and not self.stop.is_set():
            tau = min(1.0, t / T)
            self.send(a + (b - a) * (10 * tau**3 - 15 * tau**4 + 6 * tau**5), speed)
            time.sleep(0.01)
        return self.joints() - b

    def efforts(self):
        return np.array([self.r.get_motor_states(i).msg.torque for i in range(1, len(HOME) + 1)])  # N m

    def gripper_effort(self):
        g = self.g.get_gripper_status()
        return g.msg.force if g is not None else 0.0  # the SDK's "N": the Piper driver's N m, the same frame

    def grip_soft(self, effort=0.6, squeeze=0.002, speed=0.02, log=print):
        """Close by force, not by position: the fingers' command walks shut at `speed` m/s under a torque limit of
        `effort` N m; contact is where the fingers stop following it (4 mm behind for 0.1 s); then the command goes
        `squeeze` m past contact, so the thing is pressed by at most `effort` and not crushed to the closed position.
        Returns (width, contact?)."""
        w_cmd = self.gripper_m()
        blocked = 0
        while w_cmd > 0:
            if self.stop.is_set():
                raise Stopped()
            w_cmd = max(0.0, w_cmd - speed * 0.02)
            self.g.move_gripper_m(w_cmd, effort)
            time.sleep(0.02)
            wm = self.gripper_m()
            blocked = blocked + 1 if wm - w_cmd > 0.004 else 0
            if blocked >= 5:
                target = self.w_set = max(0.0, wm - squeeze)  # (grip_on's start)
                for _ in range(25):
                    self.g.move_gripper_m(target, effort)
                    time.sleep(0.02)
                w = self.gripper_m()
                log(f"contact at {1000 * wm:.1f} mm; holding {1000 * w:.1f} mm, torque {self.gripper_effort():.2f} N m "
                    f"(limit {effort:.2f})")
                return w, True
        time.sleep(0.3)
        w = self.gripper_m()
        tau = self.gripper_effort()
        # Objects thinner than 4 mm cannot trigger `wm - w_cmd > 0.004` since w_cmd bottoms out at 0.
        # Verified on NERO hardware: empty-air closes stay at w <= 0.25 mm & |tau| <= 0.19 N m,
        # while thin paper/cloth/rim/spoon/screw grasps hold w >= 0.35 mm & |tau| >= 0.26 N m.
        thin_contact = bool(w >= 0.00035 and abs(tau) >= 0.26)
        log(
            f"{'thin contact' if thin_contact else 'closed without contact'} at {1000 * w:.1f} mm, "
            f"torque {tau:.2f} N m (limit {effort:.2f})"
        )
        return w, thin_contact

    def grip_on(self, w_cmd, f0, effort=0.6, squeeze=0.002, slack=0.5):
        """Holding on, a servo tick: the fingers' command goes on to `squeeze` m inside where they are, and never
        opens (returned, to pass in again). What they hold may turn square to the pads or slide out from between
        them with something narrower still there, and a command left where they first stopped then holds nothing:
        closed at 38.7 mm on a lying mug's body either side of its handle, they stayed 37 mm apart as the hand went
        up, the handle untouched between them; followed in, they slide up the body onto the handle, 15 mm.
        `f0`: None for a thing that stood up to the close (the fingers stopped 1 mm or more short of grip_soft's
        squeeze); for one that gave to it (a sponge, a paper cup) the effort it was closed with, and the fingers are
        followed only where they have lost it (under `slack` of it): followed in under load, that one is pressed
        shut. `slack`: to be set on the arm, its effort reading is not calibrated."""
        wm = self.gripper_m()
        w = max(0.0, wm - squeeze)
        # (a reading inside their own command is not the fingers': 0.0 before the gripper's first frame, and the
        # command would go to 0 at the full effort and, never opening, stay there)
        if wm < w_cmd - 0.002 or w > w_cmd - 1e-4 or (f0 is not None and self.gripper_effort() > slack * f0):
            return w_cmd
        self.g.move_gripper_m(w, effort)
        return w

    def grip(self, width, effort=1500, secs=2.0):
        t_end = time.time() + secs
        while time.time() < t_end:
            if self.stop.is_set():
                raise Stopped()
            self.g.move_gripper_m(width, effort / 1000)
            time.sleep(0.02)


class SelfFilter:
    """The arm's own points out of the cloud: within its covering spheres (the QP's) + `pad` at the frame's joints."""

    def __init__(self, pad=0.02):
        import mujoco
        self.mujoco, self.pad = mujoco, pad
        self.m, _ = EMB.model()
        self.d = mujoco.MjData(self.m)
        self.w = EMB.wbc()

    def __call__(self, pts, q_deg, pad=None):
        from scipy.spatial import cKDTree
        self.d.qpos[self.w.qadr] = np.radians(q_deg)
        self.mujoco.mj_kinematics(self.m, self.d)
        bad = np.zeros(len(pts), bool)
        if len(pts):
            c = self.w.centers(self.d)
            r = self.w.sr + (self.pad if pad is None else pad)
            for ids in cKDTree(pts).query_ball_point(c, r):
                bad[ids] = True
        return ~bad

    def room(self, tree, q_deg):
        """Each of the arm's spheres' distance (m) at q_deg to the nearest point of a cKDTree."""
        self.d.qpos[self.w.qadr] = np.radians(q_deg)
        self.mujoco.mj_kinematics(self.m, self.d)
        return tree.query(self.w.centers(self.d))[0] - self.w.sr


class Seen:
    """What the still looks so far have shown, for a hand camera that goes where it sees little of the scene (into a
    cabinet): their obstacle voxels (`pts`), and `dark`, a 2 cm grid of the space behind what they show that none of
    them saw into (a cabinet's ceiling, seen edge-on: its front strip and nothing of the board behind). Unknown is
    not free: where the scene is `tall` the arm keeps off both and looks from neither (on an open table the frame
    alone is what it keeps off). A frame that looks through one takes it out, and so does
    the arm where it is. `tall` (the scene went on over the first image's top: there may be boards anywhere over
    it): within R of the thing to grasp, where the hand and the wrist go, the space no look has shown at all is dark
    too, but for where a frame has looked through since or the arm has been (`clear`)."""

    R = 0.35  # m round the thing: the fingertips to the wrist camera's back, and the pre-grasp distance

    def __init__(self, cam):
        self.cam, self.selff = cam, SelfFilter()
        self.pts = self.dark = np.zeros((0, 3))
        self.looks, self.near, self.tall = [], None, False  # (near: the thing to grasp, m)
        g = np.mgrid[-0.8:0.2:0.02, -0.45:0.45:0.02, TABLE_Z + 0.03:0.75:0.02].reshape(3, -1).T
        self.grid = g[np.linalg.norm(g, axis=1) < 0.9]
        self.clear = np.zeros(len(self.grid), bool)  # (tall: looked through by any frame, or the arm was there)

    def _at(self, p, z, q):
        """The points' depth in the IR camera at joints q (deg), and the depth image z at their pixels (0: none)."""
        B, ii = fk(q) @ X, self.cam.ii
        pi = ((p - B[:3, 3]) @ B[:3, :3] - self.cam.ir_t) @ self.cam.ir_R.T
        d, m = pi[:, 2], np.zeros(len(p))
        ok = d > 0.05
        u = np.round(pi[ok, 0] / d[ok] * ii.fx + ii.ppx).astype(int)
        v = np.round(pi[ok, 1] / d[ok] * ii.fy + ii.ppy).astype(int)
        inside = (u >= 0) & (u < ii.width) & (v >= 0) & (v < ii.height)
        ok[ok] = inside
        m[ok] = z[v[inside], u[inside]]
        return d, m

    def __call__(self, env, z, q):
        """A frame's voxels with what is remembered and out of its sight. A remembered point the frame looks through
        (the depth 3 cm or more behind it over 21 px round its pixel: a thin edge off by the hand-eye error between
        two postures is not looked through) is forgotten; one within 3 cm of the frame's own is the same surface."""
        from scipy.ndimage import minimum_filter
        from scipy.spatial import cKDTree
        through = minimum_filter(np.where(z > 0, z, 0), 21)
        for k in ("pts", "dark"):
            p = getattr(self, k)
            d, m = self._at(p, through, q)
            # (m 0: not in the image. Behind the camera too: the hand in the cabinet, its ceiling's points went behind
            # the camera, were dropped as looked through, and the wrist camera went 36 mm into the board on the way out)
            setattr(self, k, p[(m <= d + 0.03) | (m == 0)])
        # ponytail: 5 cm round the arm's spheres is taken as free with them (the QP stands still next to a point
        # 2 cm off, and the way back is the way in, give or take 1-2 cm): a board that near and never seen is not
        self.dark = self.dark[self.selff(self.dark, q, pad=0.05)]
        if self.tall:  # (kept, for `_hide`: 19 ms a frame for the grid)
            d, m = self._at(self.grid, through, q)
            self.clear |= (m > d + 0.03) | ~self.selff(self.grid, q, pad=0.05)
        pts, dark = self.pts, self.dark
        if len(env) and len(pts):
            pts = pts[np.isinf(cKDTree(env).query(pts, distance_upper_bound=0.03)[0])]
        if self.near is not None:
            dark = dark[np.linalg.norm(dark - self.near, axis=1) > 0.10]
        # (not tall, an open table: the frame alone, as the camera sees all the hand goes to. With what is remembered
        # and dark there too, 13 of 59 simulated grasps in clutter held against 19 of 60: a neighbour's points came back
        # as the hand hid it, 3-5 mm from where they were now, and pushed the hand 2 cm off or stopped it)
        return np.vstack([env, pts, dark]) if self.tall else env

    def look(self, env, z, q):
        """A frame taken with the arm still: its voxels remembered, and the grid points behind what the looks show
        (3 cm or more, over 9 px) that none of them shows or looks through. The arm's own pixels and the depth edges
        show nothing."""
        from scipy.ndimage import maximum_filter, minimum_filter
        from scipy.spatial import cKDTree
        self(env, z, q)
        v, u = np.nonzero(z > 0)
        ii, B = self.cam.ii, fk(q) @ X
        p = np.stack([(u - ii.ppx) / ii.fx, (v - ii.ppy) / ii.fy, np.ones(len(u))], 1) * z[v, u, None]
        # (5 cm round the arm: the stereo's fringe of the fingers, 9 cm from the camera and 2-3 cm off the spheres, hid
        # 78 grid points from HOME down to the table before the base, one 20 mm from link 3: the QP stood still 20 s)
        arm = ~self.selff((p @ self.cam.ir_R + self.cam.ir_t) @ B[:3, :3].T + B[:3, 3], q, pad=0.05)
        z = np.where(binary_dilation(_flying(z).reshape(z.shape), iterations=2), 0, z)
        z[v[arm], u[arm]] = 0
        lo = minimum_filter(np.where(z > 0, z, np.inf), 9)
        lo[np.isinf(lo)] = 0  # (the arm's own pixels: nothing shown through them, as out of the image)
        self.looks = self.looks[-5:] + [(lo, maximum_filter(z, 9), q)]
        # what this look shows again: as it shows it now, not as from 0.6 m before (within the depths `env` is made
        # of: nearer, the look has no points to put in its place)
        d, m = self._at(self.pts, np.where((z > Z_RANGE[0]) & (z < Z_RANGE[1]), z, 0), q)
        self.pts = np.vstack([self.pts[(m == 0) | (np.abs(d - m) > 0.03)], env])
        self.pts = self.pts[voxel_first(self.pts, 0.008)]
        self._hide()

    def _hide(self):
        from scipy.spatial import cKDTree
        behind = np.zeros(len(self.grid), bool)
        shown = behind.copy()
        for lo, hi, ql in self.looks:
            d, m = self._at(self.grid, hi, ql)
            behind |= (m > 0) & (d > m + 0.03)
            d, m = self._at(self.grid, lo, ql)
            shown |= (m > 0) & (d < m + 0.03)
        if self.tall and self.near is not None:
            behind |= np.linalg.norm(self.grid - self.near, axis=1) < self.R
        dark = self.grid[behind & ~shown & ~self.clear]
        # (not the ones just under a surface seen at a low angle: the surface's own points keep the arm off it)
        self.dark = dark[np.isinf(cKDTree(self.pts).query(dark, distance_upper_bound=0.025)[0])] if len(self.pts) else dark

    def through(self, pts, q):
        """Which of `pts` (a frame's, taken at joints q, deg) a still look from elsewhere saw through, 3 cm or more
        behind them over 9 px: with the scene as it was then, they are not there. (What the stereo makes of the arm's
        own fingers hangs 2-14 cm past them in each frame, where the hand is to go next: 117 such points over a mug's
        handle, and the wrist camera's way to it read as blocked in 3 plans of 4.) For a plan's check, not the QP's
        cloud. ponytail: a look from 0.6 m has a thing under 1 cm thick as depth edges alone (dropped), sees the
        table round it, and so takes a rod's or a cable's points out too (the QP still keeps off them); then: mark
        the arm's own fringe by casting its model's rays instead."""
        out = np.zeros(len(pts), bool)
        for lo, _, ql in self.looks:
            if np.abs(np.asarray(ql) - q).max() > 0.5:  # (not the frame's own look, wherever it is in the list)
                d, m = self._at(pts, lo, ql)
                out |= m > d + 0.03
        return out

    def about(self, c):
        """The thing to grasp is at c (m): what it hides behind itself is its own, and what is dark is counted from it."""
        self.near = np.array(c, float)
        self._hide()

    def forget(self, obj):
        """The thing to grasp (its points): not an obstacle, nor what it hides."""
        from scipy.spatial import cKDTree
        self.pts = self.pts[np.isinf(cKDTree(obj).query(self.pts, distance_upper_bound=0.03)[0])]
        self.about(obj.mean(0))

    def free(self, q, c):
        """Whether the arm at q (rad) is clear of all that and its camera sees c (m): none of it in the arm's spheres
        (2 cm round them) nor within 2 cm of the line from the camera to 12 cm before c (c's own thing)."""
        from scipy.spatial import cKDTree
        P = np.vstack([self.pts, self.dark])
        P = P[np.linalg.norm(P - c, axis=1) > 0.12]
        cam = (fk(np.degrees(q)) @ X)[:3, 3]
        r = np.linalg.norm(c - cam)
        line = cam + (c - cam) * np.arange(0.05, r - 0.12, 0.01)[:, None] / r
        if not len(P) or not len(line):
            return True
        return bool(self.selff(P, np.degrees(q)).all() and np.isinf(cKDTree(P).query(line, distance_upper_bound=0.02)[0]).all())


def plan(prompt, pts, uc, vc, q_deg, lab, inst, env, log=print, trail=(), color=None, seen=None):
    """Instance `inst` of the labels -> its points over the table, and dm.grip.score_grasps with the whole hand
    against `env` (the cloud without the thing and the arm). JSON-able dict (the UI's); the best passing one chosen.
    `trail`: the postures (deg) the arm came through to this one, the newest first: it gets back to them the way it
    came, and a grasp's pre-grasp posture may be gone to from any of them (`straight`).
    `color`: the image the labels are of: with it the thing's handle, if SAM 3 sees one, is a place to take it by.
    `seen` (Seen; None once the scene may have changed since its looks, after a try): `env` without what its looks
    from elsewhere saw through (`Seen.through`)."""
    t0 = time.time()
    out = {"prompt": prompt, "ok": False, "start": list(map(float, q_deg)), "inst": inst, "cands": [],
           "instances": instances(lab, pts, uc, vc)}
    mask = lab == inst
    on = mask[vc, uc]
    if any(i["cut"] for i in out["instances"] if i["id"] == inst):
        log(f"instance {inst} is cut by the image's border: the grasps are checked on the part in view only")
    if on.sum() < 50:
        out["reason"] = f"instance {inst}: too few points ({int(on.sum())})"
        log(out["reason"])
        return out
    obj = pts[on]
    c2 = np.median(obj[:, :2], 0)
    ring = pts[~on & (np.linalg.norm(pts[:, :2] - c2, axis=1) < 0.20)]
    # what it stands on: the ring's most common height at or under its own lowest points (on a shelf the ring has the
    # walls and the table under it too; from over a box only its top shows, and the ring's lowest 30 % did for both)
    rz = ring[ring[:, 2] < np.percentile(obj[:, 2], 2) + 0.01, 2]
    if len(rz) > 50:
        b = np.floor(rz / 0.01).astype(int)
        rz = rz[np.abs(b - b.min() - np.bincount(b - b.min()).argmax()) <= 1]
    table_z = float(np.percentile(rz, 30)) if len(rz) > 50 else float(obj[:, 2].min())
    keep = obj[:, 2] > table_z + 0.006
    if keep.sum() < 50:  # (a name tag: none of its points, and np.percentile raised)
        out["reason"] = f"instance {inst}: it lies flat on the table ({int(keep.sum())} of its {len(obj)} points 6 mm over it), nothing to close on"
        log(out["reason"])
        return out
    lo, hi = np.percentile(obj[keep], 2, 0), np.percentile(obj[keep], 98, 0)
    keep &= np.all((obj >= lo - 0.005) & (obj <= hi + 0.005), 1)
    try:  # (its handle is one place more to take it by: with SAM 3 not answering the plan goes on without)
        part = None if color is None else handle(prompt, color, mask)
    except OSError as e:
        log(f"its handle was not looked for: {e}")
        part = None
    part = None if part is None else obj[keep & part[vc, uc][on]]
    obj = obj[keep]
    full = obj  # with its sides at its outline: for the grasps, not the tracker
    if OUTLINE >= 0:
        B = fk(q_deg) @ X
        c = (pts - B[:3, 3]) @ B[:3, :3]
        fx = 1 / np.polyfit(uc, c[:, 0] / c[:, 2], 1)[0]  # the colour camera's, from the cloud's own pixels
        uv = np.c_[uc[on][keep], vc[on][keep]]
        rim = outline(mask, obj, uv, B, fx, OUTLINE)
        rim = rim[rim[:, 2] > table_z + 0.006]
        full = np.vstack([obj, whole(mask, obj, uv, B, fx, table_z, rim)])  # and its far side, where the view leaves room
    from scipy.spatial import cKDTree
    d, _ = cKDTree(full).query(env, distance_upper_bound=0.015)
    env = env[~np.isfinite(d)]  # not the thing (its unmasked rim within 1.5 cm)
    if seen is not None:
        env = env[~seen.through(env, q_deg)]
    out.update(table_z=table_z, centre=obj.mean(0).tolist(), size_cm=(100 * (hi - lo)).tolist(), n_obj=int(len(obj)),
               height=float(hi[2] - table_z), n_env=int(len(env)))
    log(f"'{prompt}' #{inst}: {len(obj)} points, centre {np.round(obj.mean(0), 3)} m, size {np.round(100 * (hi - lo), 1)} cm")
    if part is not None:
        log(f"its handle: {len(part)} points")
    cands = score_grasps(EMB, full, env, table_z, np.radians(q_deg), floor_z=arm_floor(table_z), seen=len(obj), part=part)
    # (from over a cabinet's front edge no pre-grasp under its ceiling has a straight way; from before its opening,
    # where the arm looked into it, most have: `via` the postures back to that one, `home` those from it on)
    T, eye = [np.radians(q_deg), *(np.radians(t) for t in trail)], (fk(q_deg) @ X)[:3, 3]
    # from over the thing (45 deg or more over level: this plan's own look), not from its side: there its far half
    # is hidden, any grasp has a side that was not measured, and a cabinet's 2 holds of 20, both such, went to 0
    over = (eye - obj.mean(0))[2] > 0.7 * np.linalg.norm(eye - obj.mean(0))
    for c in cands:
        if c["ok"] and not c["holds"] and c["measured"] < 20 and over:
            # a grasp the thing may widen past is still gone to (of 131 executed tries those held 19 of 39, the
            # certified 66 of 92, and on a flat table going to certified ones alone held 21 of 60 against 26), but,
            # planned from over the thing, not one with a side the pads close on that was not measured (20 points
            # within 5 mm: from over it the thing's whole outline is seen, and its measured points reach to 1-3 mm of
            # it; on 20 plans the sound grasps had 40 or more, a made-up corner 0, or 5-16 with the pinch 4-8 mm aside).
            # Pinches on a corner the completion made up closed on air, and one on the corner of a lying mug's foot,
            # which the owner saw in a video, lifted the mug, which slid 19 mm and fell at a shake, 0 of 9.
            c["ok"], c["reason"] = False, "not certified, and a side the pads close on was not measured"
        if c["ok"]:
            k = next((k for k, t in enumerate(T) if straight(t, np.array(c["q_pre"]), env)), None)
            if k is None:
                c["ok"], c["reason"] = False, "no straight way to its pre-grasp posture"
            else:
                c["via"], c["home"] = [t.tolist() for t in T[1:k + 1]], [t.tolist() for t in T[k:]]
    out["cands"] = cands
    out["obj_pts"] = obj[:: max(1, len(obj) // 600)].tolist()
    out["rim_pts"] = full[len(obj) :: max(1, (len(full) - len(obj)) // 600)].tolist()  # its sides as completed
    out["part_pts"] = [] if part is None else part[:: max(1, len(part) // 300)].tolist()  # its handle as SAM 3 marked it
    out["obj_all"] = obj  # (not JSON) the tracker's start
    # its middle, with its far side; in height from what it stands on to its top (its completed sides end where the
    # camera saw the table beside it: by their lowest points the middle of a 46 mm cube read 14-18 mm too high, the
    # tracker turned it about that point, and of 12 soft things 3 were lost on the way in and 6 held against 8-9)
    mid = (np.percentile(full, 2, 0) + np.percentile(full, 98, 0)) / 2
    out["obj_mid"] = [float(mid[0]), float(mid[1]), float(table_z + np.percentile(full[:, 2], 98)) / 2]
    out["ms"] = 1e3 * (time.time() - t0)
    ok = [i for i, c in enumerate(cands) if c["ok"]]
    if ok:
        out["ok"], out["chosen"] = True, ok[0]
        log(f"{len(cands)} grasps checked with the whole hand, {len(ok)} pass; best: {cands[ok[0]]['kind']} total "
            f"{cands[ok[0]]['total']:.2f} ({out['ms']:.0f} ms)")
    else:
        why = collections.Counter(c["reason"].split(" (")[0] for c in cands).most_common(3)
        out["reason"] = f"{len(cands)} grasps, none passes: " + "; ".join(f"{n}x {r}" for r, n in why)
        log(out["reason"])
    return out


LIM = EMB.model()[0].jnt_range[:len(HOME)].copy()  # rad


def tick(arm, rt, sm, goal, env, t_last):
    """One servo step: the QP on the measured joints, smoothed, sent. The time since the last one is measured, up to
    20 ms: a tick the camera thread delays by 70 ms shakes the arm whatever is integrated after it (simulated arm,
    3-30 Hz at the wrist, a stall every 25th tick: 0.21 m/s^2 counting it as 10 or 20 ms, 0.30 as all 70; 0.02
    without stalls), so the fix for those is not here. Returns (q_meas, q_cmd, q_out, now), rad."""
    now = time.time()
    dt = min(now - t_last, 0.02)
    if arm.stop.is_set():
        arm.hold_here()
        raise Stopped()
    st = arm.status()
    if not st["ok"]:
        raise RuntimeError(f"arm fault: {st}")
    q = np.radians(arm.joints())
    q_cmd = rt.step(sm.state(q, rt), goal, env, dt)
    q_out, q_ahead, speed = sm.send(q_cmd, dt)
    arm.send(np.degrees(q_ahead), speed)
    return q, q_cmd, q_out, now


class Smooth:
    """What reaches the arm, between dm's QP and the driver (the arm follows a stream best when it is smooth):
    - the QP integrates its own reference, not the measurement: fed the lagging measured joints (the arm runs 5-30 ms
      behind its command over CAN) it kept correcting a lag that is not an error, back and forth, and the arm (and the
      table) shook; it re-syncs to the measurement only when the two part by more than RESYNC (blocked, pushed);
    - the goal is low-passed (TAU): the tracker moves it in steps at the camera's ~6 Hz;
    - the command goes through a critically damped filter with speed / acceleration limits (jerk-limited):
      the QP bounds acceleration only (bang-bang)."""

    RESYNC, TAU = np.radians(4.0), 0.25
    W, VMAX, AMAX = 8.0, EMB.vmax, EMB.amax  # rad/s; rad/s, rad/s^2

    def __init__(self, q0):
        self.ref = np.array(q0, float)  # the QP's state (rad)
        self.out = np.array(q0, float)  # what is sent
        self.v = np.zeros(len(q0))
        self.g = None  # the filtered goal (pos, approach, closing)

    def goal(self, p, a, cl, dt, vel=None):
        if self.g is None:
            self.g = [np.array(p, float), np.array(a, float), np.array(cl, float)]
        if vel is not None:  # a moving target: the filter moves with it, so it lags only what the speed misses
            self.g[0] = self.g[0] + vel * dt
        k = 1 - np.exp(-dt / self.TAU)
        for i, x in enumerate((p, a, cl)):
            self.g[i] = self.g[i] + k * (np.asarray(x, float) - self.g[i])
        a, cl = self.g[1] / np.linalg.norm(self.g[1]), self.g[2]
        cl = cl - (cl @ a) * a
        return self.g[0], a, cl / np.linalg.norm(cl)

    def state(self, q_meas, rt):
        """The arm is tracking a target LOOK s ahead, so it is anywhere between `out` and that target; only outside
        that band by RESYNC (blocked, pushed) is it 'not where it was sent': then the reference restarts from it,
        keeping the speed (resetting it stalled every joint at once mid-move)."""
        ahead = self.out + self.v * self.LOOK
        lo, hi = np.minimum(self.out, ahead), np.maximum(self.out, ahead)
        if np.max(np.maximum(lo - q_meas, q_meas - hi)) > self.RESYNC:
            self.ref, self.out = np.array(q_meas, float), np.array(q_meas, float)
            rt.wbc.q_cmd = self.ref.copy()
        return self.ref

    # s: what the arm's MOVE J is sent is this far ahead along the command's velocity. The NERO runs 0.106 s behind a
    # 30 deg/s command (shake_check.py): at 0.1 it is 0.011 s behind and at most 0.9 deg off; at the Piper's 0.2 it
    # led by 0.079 s, 2.6 deg; at 0, 3.9 deg behind. The wrist's shake is the same for all (0.08-0.12 m/s^2 rms).
    LOOK = 0.1
    SPEED = 30  # MOVE J %: 30, 60 and 100 follow alike

    def send(self, q_cmd, dt):
        """The smoothed command, and what to give MOVE J for it: a target LOOK s ahead at SPEED %. MOVE J replans to
        every new target: fed targets a few tenths of a degree ahead it rushed (up to 170 deg/s) and waited, stop-go,
        the arm and the table shaking; a target that keeps LOOK s ahead it follows. (A speed % recomputed every tick
        was no better: the stalls were the resync below, now fixed.)"""
        self.ref = np.array(q_cmd, float)
        acc = np.clip(self.W ** 2 * (self.ref - self.out) - 2 * self.W * self.v, -self.AMAX, self.AMAX)
        self.v = np.clip(self.v + acc * dt, -self.VMAX, self.VMAX)
        self.out = self.out + self.v * dt
        # (ahead of j5 at its limit the target was up to 0.6 deg outside it for seconds, in 3 of 6 logs)
        return self.out, np.clip(self.out + self.v * self.LOOK, LIM[:, 0], LIM[:, 1]), self.SPEED


class Servo:
    """dm.embodiment.Realtime (dm.wbc's QP: the covering spheres kept off the environment cloud and the table, joint
    speed / acceleration bounded) at 100 Hz on the tracked grasp. Far from it: the straight joint move to the
    pre-grasp posture the grasp check solved (still off the cloud), then the pre-grasp PRE m out along the approach as
    a Cartesian goal that moves with the target; mode 'grasp': in along the approach on a min-jerk timing (the last
    4 cm with the target's own points not obstacles, `free_r`), close by force, back out along the approach, hold,
    put it down, open, back out, home. Mode 'track': hover over it and follow until Stop; kept off the hover point by
    what is in the way (the QP only pushes away from what is near, it finds no way round): `_round`."""

    DT = 0.01
    # s: the last 10 cm in, the 10 cm lifts and lines out (4 and 3 until 11-11: it looked hesitant; at 2.5 in, the
    # descend stopped 19 mm short of a screwdriver on the table twice, at 3.0 not). To be set on the arm.
    DESCEND_S, LINE_S = 3.0, 2.0
    # s a thing is held up before the fingers close on it again to see it is still there. (3 until 11-11: in 60
    # simulated grasps all 13 empty ones had lost the thing at the lift, 0.0 cm up, none while held.)
    HOLD_S = 1.0
    # s the goal is taken ahead of a moving target, for the command filter's lag (2 / Smooth.W = 0.25): on the
    # simulated arm at 5 cm/s 0.25 took the hand from 18 to 9 mm behind and its overshoot when the thing stops from 7
    # to 18 mm. To be set on the arm.
    LEAD = 0.0
    # Stop and hold: the hand FAR m from its goal for 0.5 s (following 10 cm/s it is 2-6 cm behind; in servo log
    # 115234 it was 0.2 m off and going to 0.6), or the target lost for LOST_S while hovering over it.
    FAR, LOST_S = 0.2, 2.0
    TRIES = 3  # closes on the same grasp before giving up (1: the caller looks and plans again)
    # Track: blocked is the hand BLOCK m or more from its hover point for BLOCK_S, by what is in the way or by its own
    # joints (a grasp carried to where the arm does not reach it that way: 11 cm off for 3 s, no obstacle row on).
    # (Following 3-5 cm/s it is 1-3 cm behind in the open and up to 7.6 cm sliding past a post, where at 0.05 it went
    # round three times for nothing and was up to 30 cm off meanwhile: sim_track_obstacles.py). To be set on the arm.
    BLOCK, BLOCK_S = 0.10, 1.0
    # s the thing is taken ahead, at its speed now, for the plan of a way round: the plan takes 1-3 s and the way 2-4,
    # and it goes on meanwhile. HARD in sim_track_obstacles.py (3 and 5 cm/s), blocked until hovering again: 8.8 and
    # 10.2 s at 0 (5 plans, 3 of them "no grasp passes": it is still behind the post), 8.6 and 7.0 at 1.5, 5.0 and
    # 5.4 at 3 (every plan found a way). ponytail: a straight line; a thing that turns or stops within AHEAD is planned
    # for where it is not, and the way ends that far off (the QP goes on from there). To be set on the arm.
    AHEAD = 3.0
    # m a held thing is lifted, straight up. (Back out along the approach, as with nothing held: a standing bottle
    # held from the side went 10.7 cm over the table towards the base, servo log 172441.) Under a ceiling the QP's
    # cloud stops the hand: as far up as it gets, then out along the approach, and home the way it came (in a
    # cabinet straight up put the wrist camera 36 mm into the board over it). To be set on the arm.
    LIFT = 0.10

    def __init__(self, arm, tracker, cand, mode, env_src, effort=0.6, squeeze=0.002, log=print):
        self.arm, self.tr, self.cand, self.mode, self.env_src = arm, tracker, cand, mode, env_src
        self.effort, self.squeeze, self.log = effort, squeeze, log
        self.rt = Realtime(EMB, dt=self.DT, **planes(tracker.tz))
        self.q_pre, self.q_grasp = np.array(cand["q_pre"]), np.array(cand["q_grasp"])
        self.via, self.home = ([np.array(q) for q in cand.get(k, [])] for k in ("via", "home"))  # (plan's)
        self.phase, self.err_mm, self.result, self.why, self.target_tip, self.diag = "start", None, None, "", None, {}
        self.sm = Smooth(np.radians(arm.joints()))
        self.t_tick = 0.0
        self.t_near = self.t_seen = None  # the last tick the hand was near its goal / the target was fitted
        # track: the last tick it was not blocked; blocked: the posture it waits in, (the plan asked for, the tracker's
        # estimate it is made on), the last reason there was none
        self.t_free = self.hold = self.job = self.said = None
        self.at = None  # something held: the grasp where the fingers closed (the track rides with the hand from then)
        self.back = self.rise = 0.0  # m: where the last line left the hand, out along the approach and up
        self.w_cmd = self.f0 = None  # the fingers' command (m) while they hold something, and grip_on's f0
        self.submit = WAY.submit  # (sim_track_obstacles.py: its own)
        self.rec = []  # per tick, for local servo logs: see the names in run()

    def _goal(self, back, joint_to=None, up=0.0):
        """The grasp `back` m out along its approach and `up` m above (or the posture `joint_to`)."""
        if joint_to is not None:
            return SetGoal(None, posture=joint_to)
        vel = self.tr.vel()
        p, a, cl = self.sm.goal(*(self.at or self.tr.grasp(time.time() + self.LEAD)), self.DT, vel)
        p = p - back * a + [0, 0, up]
        self.target_tip = (p + (TIP - PINCH) * a).tolist()
        # (no pull to the planned posture: with it the hand stayed 2 cm short of a thing that had moved 15 cm)
        return SetGoal(p, a, np.radians(5), perp=np.cross(a, cl), vel=vel, posture=self.sm.ref)

    def _tick(self, goal):
        q, q_cmd, q_out, self.t_tick = tick(self.arm, self.rt, self.sm, goal, self.env_src(), self.t_tick)
        if self.w_cmd is not None:
            self.w_cmd = self.arm.grip_on(self.w_cmd, self.f0, self.effort, self.squeeze)
        self.diag = dict(self.rt.diag)
        g = np.full(3, np.nan) if goal.pos is None else goal.pos
        self.rec.append((time.time(), self.phase, q, q_cmd.copy(), q_out.copy(), np.array(g, float),
                         self.diag.get("min_dist", np.nan), self.diag.get("active", 0), self.tr.ok, self.rt.free_r,
                         self.arm.gripper_m(), self.arm.gripper_effort(), self.arm.efforts()))
        self.err_mm = None if not np.isfinite(self.diag.get("err", np.nan)) else 1000 * self.diag["err"]
        T = fk(np.degrees(q))
        if goal.pos is None or self.t_near is None or np.linalg.norm(T[:3, 3] + PINCH * T[:3, 2] - goal.pos) < self.FAR:
            self.t_near = self.t_tick
        elif self.t_tick - self.t_near > 0.5:
            raise RuntimeError(f"{self.phase}: the hand is over {100 * self.FAR:.0f} cm from its goal: stopped")
        time.sleep(max(0.0, self.DT - (time.time() - self.t_tick)))
        return q

    def run(self):
        try:
            if self.mode == "track":
                WAY.start()
            self._run()
            self.result = "done"
        except Stopped:
            self.result = "STOPPED: the arm holds where it is"
        except Exception as e:
            self.result = f"ERROR: {e}"
            self.arm.hold_here()
        self.phase = "idle"
        self.tr.frozen = False
        self.log(f"servo: {self.result}")
        if self.rec:
            log_dir = HERE / "logs/servo_logs"
            os.makedirs(log_dir, exist_ok=True)
            r = self.rec
            path = str(log_dir / f"{time.strftime('%H%M%S')}_{self.mode}.npz")
            imu = np.array([x for x in getattr(self, "imu_src", lambda: [])() if r[0][0] <= x[0] <= r[-1][0]])
            np.savez(path, imu=imu, t=np.array([x[0] for x in r]), phase=np.array([x[1] for x in r]),
                     q_meas=np.array([x[2] for x in r]), q_qp=np.array([x[3] for x in r]),
                     q_sent=np.array([x[4] for x in r]), goal=np.array([x[5] for x in r]),
                     min_dist=np.array([x[6] for x in r], float), active=np.array([x[7] for x in r]),
                     target_ok=np.array([x[8] for x in r]), free_r=np.array([x[9] for x in r]),
                     grip_w=np.array([x[10] for x in r]), grip_eff=np.array([x[11] for x in r]),
                     effort=np.array([x[12] for x in r]),
                     env=np.asarray(self.env_src(), np.float32))  # the QP's cloud at the end: what stopped it
            self.log(f"servo log: {path}")

    def _until(self, goal_fn, done, secs, what):
        """A joint move until `done`: not there after `secs`, or no nearer for 3 s (blocked), is an error."""
        t0 = t_best = time.time()
        best = np.inf
        while not done():
            goal = goal_fn()
            e = np.max(np.abs(self._tick(goal) - goal.posture))
            if e < best - np.radians(0.5) or e < np.radians(2):
                best, t_best = min(e, best), time.time()
            if time.time() - t0 > secs or time.time() - t_best > 3:
                raise RuntimeError(f"{what}: not there after {time.time() - t0:.0f} s, {np.degrees(e):.0f} deg off "
                                   f"(nearest obstacle {1000 * self.diag.get('min_dist', np.nan):.0f} mm)")

    def _close_in(self, on):
        """Within 4 cm of the grasp: the thing's own unmasked points are no obstacles (`free_r`), and the hand's
        spheres keep 5 mm, not 1 cm, off the rest. At 1 cm the QP stopped 2-4 mm short of the grasp it was given
        (the grasp check passes the hand at less) and the fingers closed there. Nor does the hand get out of the way of
        what the cloud gains there (`anticipate`): the camera is 12-20 cm from the things, each frame adds voxels next
        to the fingers, and the hand backed 1-4 cm off the grasp (a 3 s descend: 7 of 30 things stopped short)."""
        self.rt.free_r = 0.03 if on else 0.0
        self.rt.wbc.anticipate = not on
        m = self.rt.wbc.margin
        m[m < 0.015] = 0.005 if on else 0.01

    def _line(self, frm, to, secs, freeze_at=None, up=False):
        """Along the approach from `frm` to `to` m back from the grasp (`up`: above it), min-jerk over `secs`, then
        until the arm itself (the measured joints' pinch point, not the QP's reference: that one arrives 0.3 s
        earlier, and the fingers closed 2-4 mm short and still moving) is within 1 mm or gets no nearer for 0.3 s (it
        waited for ever: put down took 8 s of a 3 s line). In to the grasp and more than 8 mm short: blocked. Out
        from it, or `up`: where it got is `back`, `rise`. (A tilted grasp with j6 and j7 at their limits got 9.1 of
        the 10 cm up, test_golden's 4 cm box; under a cabinet's ceiling it is the cloud that stops it.)"""
        t0, best, t_best = time.time(), np.inf, 0.0
        while True:
            tau = min(1.0, (time.time() - t0) / secs)
            s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
            if freeze_at is not None and s > freeze_at and not self.tr.frozen:
                self.tr.freeze()
            back = frm + (to - frm) * s
            self._close_in(back < 0.04)
            goal = self._goal(self.back, up=back) if up else self._goal(back, up=self.rise)
            T = fk(np.degrees(self._tick(goal)))
            e = 1000 * np.linalg.norm(T[:3, 3] + PINCH * T[:3, 2] - goal.pos)
            if tau < 1.0:
                continue
            if e < best - 0.2:
                best, t_best = e, time.time()
            if e < 1 or time.time() - t_best > 0.3:
                if up:
                    self.rise = max(0.0, to - e / 1000) if to > frm else to
                    return
                if e > 8 and to < frm:  # (in to the grasp. Out from it, where it got is where it is: `back`)
                    raise RuntimeError(f"{self.phase}: stopped {e:.0f} mm short (nearest obstacle "
                                       f"{1000 * self.diag.get('min_dist', np.nan):.0f} mm)")
                self.back = max(0.0, to - e / 1000) if to > frm else to
                return

    def _round(self):
        """Track, every tick of the hover. Blocked (`BLOCK`): wait in this posture (a joint goal: no push at the
        obstacle, not FAR's case, and where the way round starts) while `way_round` plans in its own process on what is
        seen now (`WAY`); none: the next plan at once, on what is seen then; a way: `_detour`."""
        if self.hold is None:
            if self.t_free is None or (self.err_mm or 0) < 1000 * self.BLOCK:
                self.t_free = self.t_tick
            if self.t_tick - self.t_free <= self.BLOCK_S:
                return
            self.hold, self.phase = self.sm.ref.copy(), "planning"
        elif self.job is not None:
            if not self.job[0].done():
                return
            (job, est), self.job = self.job, None
            way = job.result()
            if not isinstance(way, str):
                return self._detour(*way, est)
            if way != self.said:
                self.log(f"blocked: {way}; waiting here, planning again")
            self.said = way
        est, v = self.tr.est, self.tr.vel()
        if est is not None and self.tr.ok:  # (not fitted: next tick; LOST_S stops it)
            est = est[0], est[1] + (0 if v is None else self.AHEAD * v), est[2]
            self.job = self.submit(est[1] + self.tr.model_pts @ est[2].T, self.env_src(),
                                   np.radians(self.arm.joints()), self.tr.tz), est

    def _detour(self, cand, path, est):
        """`way_round`'s way to another grasp's hover posture, followed as dm.embodiment.Route's joint waypoints (the
        QP's obstacle rows stay on), then on to that grasp's hover point where the thing is by then; from then that
        grasp is the one tracked."""
        self.log(f"blocked: round to grasp {cand['i']} ({cand['kind']}), {len(path) - 1} waypoints, "
                 f"{np.abs(np.diff(path, axis=0)).max(1).sum():.2f} rad")
        self.tr.regrasp(cand, est)
        self.cand, self.sm.g = cand, None  # (the goal's filter: not from the grasp left behind)
        self.hold = self.said = None
        route, q, t0 = Route({**cand, "path": path}), np.radians(self.arm.joints()), time.time()
        # (10 s: a waypoint the scene has closed since, or the thing going on faster than the hand: back to following)
        while time.time() - t0 < 10:
            goal = route.goal(self.rt, q)
            if goal.pos is not None:  # round: on to its hover point, which went on meanwhile (not FAR's case)
                goal, self.t_near = self._goal(PRE), self.t_tick
            self.phase = f"detour {route.stage}"
            q = self._tick(goal)
            if goal.pos is not None and (self.err_mm or 1e9) < 500 * self.FAR:
                break
        self.rt.free_r = 0.0  # (Route's, for the grasp as it was planned)
        self.phase, self.t_free = "approach", self.t_tick

    def _run(self):
        q0 = np.radians(self.arm.joints())
        self.arm.grip(OPEN_MAX, effort=int(self.effort * 1000), secs=0.6)
        self.phase = "to pre-grasp"
        for to in [*self.via, self.q_pre]:
            far = lambda: np.max(np.abs(np.radians(self.arm.joints()) - to)) > np.radians(4)
            if far():
                self._until(lambda: self._goal(0, joint_to=to), lambda: not far(), 20, "to the pre-grasp posture")
        for left in range(self.TRIES - 1, -1, -1):
            self.phase, near, best, t_best = "approach", 0, np.inf, time.time()
            while True:  # hover PRE out along the approach, following the target
                self.why = "" if self.tr.ok or self.tr.frozen else f"target: {self.tr.why}"
                self._tick(self._goal(PRE) if self.hold is None else SetGoal(None, posture=self.hold))
                # (a grasp: no nearer for 3 s is a stop. A joint at its limit held the hand 11-12 mm from a sponge's
                # pre-grasp, the hover waits for 8, and the arm stood there until the episode's 900 s were over)
                e = self.err_mm or 0.0
                if e < best - 1 or e < 8 or self.mode != "grasp":
                    best, t_best = min(e, best), time.time()
                elif time.time() - t_best > 3:
                    raise RuntimeError(f"approach: stopped {e:.0f} mm from the pre-grasp (nearest obstacle "
                                       f"{1000 * self.diag.get('min_dist', np.nan):.0f} mm)")
                if self.tr.ok or self.t_seen is None:
                    self.t_seen = self.t_tick
                elif self.t_tick - self.t_seen > self.LOST_S:
                    raise RuntimeError(f"approach: the target is lost for {self.LOST_S:.0f} s ({self.tr.why}): stopped")
                near = near + 1 if (self.err_mm or 1e9) < 8 and np.linalg.norm(self.tr.v) < 0.03 and self.tr.ok else 0
                if self.mode == "grasp" and near >= 30:  # 0.3 s over it, it nearly still
                    break
                if self.mode == "track":
                    self._round()
            self.phase = "descend"
            self._line(PRE, 0.0, self.DESCEND_S, freeze_at=0.5)  # the last 5 cm the fingers hide it: frozen
            self.phase = "close"
            w, contact = self.arm.grip_soft(self.effort, self.squeeze, log=self.log)
            if contact:  # held: up from here, its track carried with the hand (its points not the QP's obstacles)
                self.at, self.w_cmd = self.tr.grasp(), self.arm.w_set
                self.f0 = None if w - self.w_cmd > 0.5 * self.squeeze else self.arm.gripper_effort()  # (grip_on's)
                self.tr.carry(self.arm.joints())
            self.phase = "lift"
            if contact:
                self._line(0.0, self.LIFT, self.LINE_S, up=True)
            # nothing held, or a ceiling over the hand (the cloud stopped it; a joint at its limit: it stays where it
            # got, with the thing): out the way it came in,
            if not contact or (self.rise < self.LIFT - 0.02 and self.diag.get("min_dist", np.inf) < 0.025):
                if self.rise > 0.02:  # 2 cm over it at most (the room the arm's own way in has shown to be free)
                    self._line(self.rise, 0.02, self.LINE_S, up=True)
                self._line(0.0, PRE, self.LINE_S)
            self.phase = "hold"
            t_end = time.time() + (self.HOLD_S if contact else 0.0)
            while time.time() < t_end:
                self._tick(self._goal(self.back, up=self.rise))
            # still there? The fingers have gone on closing since (grip_on): shut, nothing is between them. (Until
            # 11-11 they stayed where commanded and were closed again by force here: a second squeeze, and a sponge
            # held by its upper half popped out of it. ponytail: a wall under 3 mm reads as nothing; then the
            # fingers' lag behind their command says it.)
            w2 = self.arm.gripper_m()
            if contact and w2 > 0.003:
                self.log(f"after {self.HOLD_S:.0f} s held up: {1000 * w2:.1f} mm (HOLDING)")
                break
            self.log(f"EMPTY ({1000 * w2:.1f} mm between the fingers)" + ("; again" if left else ""))
            self.w_cmd = None
            self.arm.grip(OPEN_MAX, effort=int(self.effort * 1000), secs=0.6)
            self.at, self.rise = None, 0.0
            self.tr.carry(None)
            self.tr.frozen = False
            self.t_seen = None  # a new try, a new clock for a lost target
            if not left:
                raise RuntimeError(f"nothing held after {self.TRIES} tries")
        self.phase = "put down"
        way = [self.q_pre, *(self.home or [q0])] if self.back else []  # (a ceiling: home by the postures it came through)
        if self.back:
            self._line(self.back, 0.0, self.LINE_S)
        self._line(self.rise, 0.0, self.LINE_S, up=True)
        self.phase = "open"
        self.w_cmd = None
        self.arm.grip(OPEN_MAX, effort=int(self.effort * 1000), secs=0.8)
        self.tr.carry(None)
        self.phase = "back out"
        self._line(0.0, PRE, self.LINE_S)
        if self.back < PRE - 0.008:  # (the open fingers still round what they let go, which is not in the QP's cloud:
            raise RuntimeError(f"back out: stopped {1000 * (PRE - self.back):.0f} mm short (nearest obstacle "  # home
                               f"{1000 * self.diag.get('min_dist', np.nan):.0f} mm)")  # from here turns the wrist through it)
        self._close_in(False)
        self.phase = "home"
        home = np.radians(HOME)
        for to in way:
            self._until(lambda: SetGoal(None, posture=to),
                        lambda: np.max(np.abs(np.radians(self.arm.joints()) - to)) < np.radians(4), 20, "home")
        self._until(lambda: SetGoal(None, posture=home),
                    lambda: np.max(np.abs(np.radians(self.arm.joints()) - home)) < np.radians(1)
                    and np.max(np.abs(self.sm.v)) < np.radians(1), 20, "home")  # as go_home


def way_round(obj, env, q, tz):
    """The grasps of a thing (its points `obj`), the whole hand against the cloud `env` (dm.grip.score_grasps, as
    Find), and dm.plan.Planner's way from the posture q to the hover posture of the nearest passing one (of the best
    5): (the grasp, the waypoints), or why there is none."""
    cands = [c for c in score_grasps(EMB, obj, env, tz, q, floor_z=arm_floor(tz)) if c["ok"]][:5]
    if not cands:
        return "no grasp of it passes where it is"
    m, _ = EMB.model()
    planner = Planner(m, EMB.wbc(**planes(tz)), np.zeros(m.nq), np.random.default_rng(0))
    path = planner.plan(q, [np.array(c["q_pre"]) for c in cands], cloud_tree(np.vstack([env, obj])),
                        span=np.full(EMB.dof, np.pi))
    if path is None:
        return f"no way to any of {len(cands)} grasps"
    return min(cands, key=lambda c: np.abs(path[-1] - c["q_pre"]).max()), path


class Way:
    """`way_round` in a process of its own (`serve`), kept for the next call. In a thread of this one the servo's tick
    took 2.3 ms for 1.1 and 3 of 490 came 35-42 ms late (the GIL; a late tick shakes the arm: `tick`); beside the
    process, nothing. Not multiprocessing: its children import __main__, which is the console and opens the arm and
    the camera. submit(obj, env, q, tz) -> a Future of way_round's answer (a failed process: a reason, as no way)."""

    def __init__(self):
        self.p, self.pool = None, concurrent.futures.ThreadPoolExecutor(1)

    def start(self):
        if self.p is None or self.p.poll() is not None:
            self.p = subprocess.Popen([sys.executable, "-c", "import nero_hw; nero_hw.serve()"],
                                      cwd=Path(__file__).parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def submit(self, *a):
        return self.pool.submit(self._call, a)

    def _call(self, a):
        try:
            self.start()
            pickle.dump(a, self.p.stdin)
            self.p.stdin.flush()
            return pickle.load(self.p.stdout)
        except (OSError, EOFError, pickle.PickleError) as e:
            if self.p is not None:
                self.p.kill()
            self.p = None
            return f"the planner's process failed ({e!r})"


WAY = Way()


def serve():
    """`Way`'s process: way_round on every pickled (obj, env, q, tz) from stdin, the answer pickled to stdout, until
    stdin closes (the console is gone)."""
    out, sys.stdout = sys.stdout.buffer, sys.stderr  # (a print in there would go into the answers)
    EMB.model()
    while True:
        try:
            a = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        try:
            way = way_round(*a)
        except Exception as e:
            way = f"the planner failed ({e!r})"
        pickle.dump(way, out)
        out.flush()


def go_home(arm, env_src, table_z=TABLE_Z, log=print, state=None, to=HOME):
    """Back to the look pose (or to the joints `to`, deg): dm.wbc's straight joint move, kept off the cloud and the
    table."""
    if np.shape(to) != (EMB.dof,) or not np.isfinite(to).all():
        raise ValueError(f"home: expected {EMB.dof} finite joint angles")
    rt = Realtime(EMB, floor_z=table_z, dt=Servo.DT)
    home, goal = np.radians(to), SetGoal(None, posture=np.radians(to))
    sm = Smooth(np.radians(arm.joints()))
    t0 = time.time()
    t = t0 - Servo.DT  # The first step has no previous tick, including under a virtual clock.
    # (until the command has stopped too: left 1 deg from home, still at 10 deg/s, the firmware ran the rest by itself,
    # and in 3 of 9 such ends on the arm the wrist shook 0.5-0.8 m/s^2 against 0.2-0.3 while moving)
    best, t_best = np.inf, t0
    while np.max(np.abs(np.radians(arm.joints()) - home)) > np.radians(1) or np.max(np.abs(sm.v)) > np.radians(1):
        *_, t = tick(arm, rt, sm, goal, env_src(), t)
        if state is not None:
            state.diag = dict(rt.diag)
        time.sleep(max(0.0, Servo.DT - (time.time() - t)))
        e = np.max(np.abs(np.radians(arm.joints()) - home))
        if e < best - np.radians(0.5) or e < np.radians(2):
            best, t_best = min(e, best), time.time()
        if time.time() - t_best > 3 or time.time() - t0 > 20:  # (20 s only until 11-11: blocked, it stood them out)
            raise RuntimeError(f"home: not there after {time.time() - t0:.0f} s, {np.degrees(e):.0f} deg off (nearest obstacle "
                               f"{1000 * rt.diag.get('min_dist', np.nan):.0f} mm)")
    log("home")


def backed_out(q, ds=(0.08, 0.06, 0.04)):
    """The joints (deg) with the hand back along its own axis from the joints q (deg), by the first of `ds` (m) the QP
    takes the arm to: the first leg home from a grasp (straight home from one turns the wrist where the fingers are:
    j7 by 103 deg round a bottle between them, and the QP does not see the tracked thing). None: no such posture within
    30 deg of q that the QP reaches; IK alone does not check the camera against the arm."""
    q0 = np.radians(q)
    P = EMB.pose(q0, site="pinch_site")
    for d in ds:
        qb = EMB.ik(P[:3, 3] - d * P[:3, 2], P[:3, 2], P[:3, 0], q0)
        if qb is not None and np.abs(qb - q0).max() <= np.radians(30) and qp_reaches(q0, qb):
            return np.degrees(qb)
    return None


class Tracker:
    """The chosen thing, frame to frame, through dm.track.Target (point-to-plane ICP of its own model,
    alpha-beta velocity, re-seeded by detections). The model is its first points with normals about their centre,
    grown with the points of new faces as the camera comes round (a fit that explains most of a frame but leaves a
    patch of points next to the model). The grasp (pinch, approach, closing axis) is held in its frame, so it turns
    and moves with it. Lost: `detect` with SAM 3's points of it (the console runs that at ~1 Hz while lost)."""

    ROT_MAX = np.radians(30)

    def __init__(self, pl, cand):
        from dm.track import Target
        obj = pl["obj_all"]
        self.tz = pl["table_z"]
        # its frame: the middle of the whole thing (the far side `whole` gave it), not of the seen shell, 1-2 cm
        # nearer the camera: a fit that turns a ball's shell about the ball then leaves this point where it is
        # (about the shell's own middle it went 14 mm, and the pinch with it)
        c = np.array(pl.get("obj_mid", obj.mean(0)))
        self.c0, self.r0 = c.copy(), np.eye(3)  # where it is taken to be while lost
        m = obj - c
        keep = voxel_first(m, 0.004)
        self.model_pts, self.model_n = m[keep], normals(obj)[keep]
        # at the console's ~8 frames/s dm's 0.3 / 0.05 is 12 mm behind a thing at 5 cm/s and loses it at 10 cm/s;
        # 0.5 / 0.2: 0.1 mm, follows 10 cm/s, and a grasp after it moved 10 cm closes 1 mm off (44 mm before)
        self.T = Target((self.model_pts, self.model_n), alpha=0.5, beta=0.2, min_pts=20, upright=True)
        self.T.est, self.T.t_fit = (time.time(), c, np.eye(3), np.zeros(3)), time.time()
        self.off = np.array(cand["pos"]) - c  # in the object frame (its rotation is identity at the start)
        self.a0 = np.array(cand["approach"])
        self.y0 = np.array(cand["closing"])
        self.frozen, self.why, self.t_grow, self.n = False, "", 0.0, len(self.model_pts)

    @property
    def est(self):
        return self.T.est

    @property
    def ok(self):
        return self.T.est is not None and (self.T.est[0] - self.T.t_fit) < 0.25

    @property
    def c(self):
        return self.T.est[1] if self.T.est is not None else self.c0

    @property
    def v(self):
        return self.T.est[3] if self.T.est is not None else np.zeros(3)

    def vel(self):
        """Its speed for the servo to move along with, or None: standing (under 1 cm/s is the fit's noise), frozen,
        or not fitted in the last frames."""
        return self.v if self.ok and not self.frozen and np.linalg.norm(self.v) > 0.01 else None

    def _crop(self, pts, grip_q, grip_w):
        """The cloud's points within 15 cm of it, one per 4 mm voxel (the model's own spacing): 28k points -> 3.3k,
        crop + ICP 44 -> 8.5 ms a frame, the fitted pose within 0.3 mm and 0.4 deg of the full crop's (6 frames)."""
        near = np.abs(pts[:, 0] - self.c[0]) < 0.15
        for i in (1, 2):
            near &= np.abs(pts[:, i] - self.c[i]) < 0.15
        sel = pts[near]
        sel = sel[voxel_first(sel, 0.004)] if len(sel) else sel
        sel = sel[np.linalg.norm(sel[:, :2], axis=1) > 0.12]  # never the arm's own base
        if grip_q is not None:  # nor the fingers
            T = fk(grip_q)
            for s in (-1, 1):
                a = T[:3, 3] + 0.06 * T[:3, 2] + s * grip_w / 2 * T[:3, 1]
                b = T[:3, 3] + TIP * T[:3, 2] + s * grip_w / 2 * T[:3, 1]
                ab = b - a
                u = np.clip((sel - a) @ ab / (ab @ ab), 0, 1)
                sel = sel[np.linalg.norm(sel - (a + u[:, None] * ab), axis=1) > 0.02]
        return sel

    def freeze(self):
        """Stop following (the fingers hide it): where it is, standing still. (Its last speed, up to 3 cm/s, went on
        moving `associate`'s box of it for the rest of the grasp: its points came back into the QP's cloud.)"""
        self.frozen = True
        if self.T.est is not None:
            self.T.est = (*self.T.est[:3], np.zeros(3))

    def carry(self, q):
        """Held between the fingers (the joints q, deg): from now its pose rides with the hand (dm.track's `hold`), so
        `associate` keeps its points out of the QP's cloud where it is carried (left at its first place they came back
        next to the hand and the QP pushed the hand 14 mm off its goal: servo log 172441). None: let go, it stands
        where it is."""
        if q is None:
            self.T.held = None
            if self.T.est is not None:
                self.T.est = (*self.T.est[:3], np.zeros(3))
            return
        T = fk(q)
        self.T.hold((T[:3, 3], T[:3, :3]), self.T.est)

    def update(self, pts, q, t, grip_w=OPEN_MAX):
        if self.T.held is not None:
            # ponytail: by the hand alone; what the camera sees of it 5-10 cm away (dm.track corrects its place in
            # the hand with that) is not depth to fit to here. A thing that slips in the fingers is carried as grasped.
            T = fk(q)
            self.T.update(np.zeros((0, 3)), t, (T[:3, 3], T[:3, :3]))
            return
        if self.frozen:
            return
        sel = self._crop(pts, q, grip_w)
        sel = sel[sel[:, 2] > self.tz + 0.008]
        if self.T.est is None:
            self.why = "lost: waiting for a detection"
            return
        est = self.T.update(sel, t)
        if est is None:
            self.why = "lost: the fit stopped matching"
            return
        self.why = "" if self.ok else "not fitted (predicting)"
        self.c0, self.r0 = est[1], est[2]  # lost: where it was last (back at its first place the goal jumped 8-24 cm)
        if self.ok and t - self.t_grow > 0.5:  # grow the model with what is seen next to it
            self.t_grow = t
            _, p, r, _ = est
            y = (sel - p) @ r
            d, _ = self.T.model[0].query(y, distance_upper_bound=0.03)
            new = y[(d > 0.006) & np.isfinite(d)]
            if len(new) > 20 and self.T.rms < 0.008:
                pts_m = np.vstack([self.model_pts, new])
                keep = voxel_first(pts_m, 0.004)[:4000]
                self.model_pts = pts_m[keep]
                self.model_n = normals(self.model_pts)
                from scipy.spatial import cKDTree
                self.T.model = (cKDTree(self.model_pts), self.model_n)
        self.n = len(self.model_pts)

    def detect(self, obj_pts, t):
        """SAM 3's points of it (above the table): re-seed the track if it does not explain them."""
        return self.T.detect(obj_pts[obj_pts[:, 2] > self.tz + 0.008], t)

    def _yaw(self, r):
        yaw = np.clip(np.arctan2(r[1, 0] - r[0, 1], r[0, 0] + r[1, 1]), -self.ROT_MAX, self.ROT_MAX)
        return np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])

    def regrasp(self, cand, est):
        """Another grasp of it, checked on its points as of `est`: from now the one `grasp` carries."""
        r = self._yaw(est[2])
        self.off, self.a0 = r.T @ (np.array(cand["pos"]) - est[1]), r.T @ np.array(cand["approach"])
        self.y0 = r.T @ np.array(cand["closing"])

    def grasp(self, now=None):
        """The grasp: pinch point, approach, closing axis (the fingers close along it), carried in the thing's frame;
        as of the last frame, or at `now`: the frame is 0.1-0.25 s old when the servo reads it, 5-12 mm at 5 cm/s."""
        r = self.T.est[2] if self.T.est is not None else self.r0
        # ponytail: of its fitted rotation only the turn about the vertical, at most ROT_MAX. On the arm the fit's
        # rotation of a standing thing wandered 6-11 deg and once ran away: the approach tipped over, the goal went
        # 10 cm sideways and 9 cm down and j6 to its limit (servo log 115234). A thing tipped over or turned further
        # needs Find again; the whole rotation back once the fit holds still on a still thing (track_replay.py).
        r = self._yaw(r)
        c = self.c
        if now is not None and self.vel() is not None:
            c = c + self.v * min(now - self.T.est[0], 0.6)
        return c + r @ self.off, r @ self.a0, None if self.y0 is None else r @ self.y0
