"""Standalone NERO 7-DoF real-time manipulation console & control server.

Holds single ownership of the wrist D435i and can0, serves the 3-pane real-time Web UI on
http://127.0.0.1:8780/ (RGB/Depth/IR feeds, interactive 3D point cloud + arm FK skeleton,
7-joint manual jog + safe HOME/power-down, SAM 3 / cell-graph / QP controls), and exposes
safe QP-guarded HTTP control endpoints (/api/ctrl/*) for manipulation scripts.

Usage:
    python ui_server.py [--port 8780] [--depth-mode auto|d435i|ffs]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

hw = None  # Load the hardware module only after parsing console options.
from manual_ctrl import ManualController, validate_joints  # noqa: E402
from pipeline.force import ForceEstimator  # noqa: E402

PORT = 8780
TURBO = np.array(
    [
        [48, 18, 59],
        [70, 107, 227],
        [40, 187, 236],
        [49, 242, 153],
        [162, 252, 60],
        [237, 208, 58],
        [251, 128, 34],
        [208, 47, 4],
        [122, 4, 3],
    ],
    float,
)
PALETTE = [(63, 181, 103), (106, 147, 224), (214, 165, 60), (229, 89, 95), (170, 120, 220), (90, 200, 200)]


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpg, self.cloud, self.frame, self.tel = {}, b"", None, {}
        self.rgbd = None  # latest synchronized (color, z, q, T_tip, T_cam, t_frame, depth_source)
        self.env = np.zeros((0, 3))
        self.found = None
        self.plan, self.tracker, self.servo = None, None, None
        self.pipeline_viz = None  # latest segmented objects + RL grasp candidates pushed by pipeline/
        self.grip = {"effort": 0.6, "squeeze": 0.002}
        self.planning, self.t_detect = False, 0.0
        self.log = []

    def say(self, msg):
        with self.lock:
            self.log.append(f"{time.strftime('%H:%M:%S')} {msg}")
            self.log = self.log[-200:]
        print(msg, flush=True)


S = State()
cam = None
arm = None
selff = None
manual: ManualController | None = None
DEPTH_MODE = "auto"
HTML_BYTES = b""


def build_html() -> bytes:
    html = (HERE / "web/index.html").read_text(encoding="utf-8")
    fragment = (HERE / "web/manual_panel.html").read_text(encoding="utf-8")
    marker = '        <div>\n          <div class="eyebrow">1 · Find'
    if html.count(marker) == 1:
        html = html.replace(marker, fragment + "\n" + marker)
    return html.encode("utf-8")


_URDF_LOCK = threading.Lock()
_URDF_MODEL = None
_URDF_DATA = None
_URDF_GEOMS: list[tuple[int, str]] = []
_URDF_MESH_BYTES: bytes | None = None


def _ensure_urdf_viz():
    global _URDF_MODEL, _URDF_DATA, _URDF_GEOMS, _URDF_MESH_BYTES
    if _URDF_MESH_BYTES is not None:
        return
    with _URDF_LOCK:
        if _URDF_MESH_BYTES is not None:
            return
        m, _ = hw.EMB.model()
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)

        # Serve full-resolution original CAD STL meshes (max <20k verts/link -> native Uint16, ~30 ms build)
        # with crisp area-weighted vertex normals (zero lumpy voxel decimation!).
        color_map = {
            "base_link": [0.21, 0.23, 0.26, 1.0],
            "link1": [0.25, 0.27, 0.31, 1.0],
            "link2": [0.87, 0.89, 0.92, 1.0],
            "link3": [0.25, 0.27, 0.31, 1.0],
            "link4": [0.87, 0.89, 0.92, 1.0],
            "link5": [0.25, 0.27, 0.31, 1.0],
            "link6": [0.85, 0.87, 0.91, 1.0],
            "link7": [0.24, 0.26, 0.30, 1.0],
            "flange_link": [0.76, 0.79, 0.84, 1.0],
            "gripper_base": [0.19, 0.21, 0.24, 1.0],
            "finger1": [0.16, 0.18, 0.21, 1.0],
            "finger2": [0.16, 0.18, 0.21, 1.0],
        }
        meshes_out = []
        geoms_out: list[tuple[int, str]] = []
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or f"geom_{g}"
            vadr, vnum = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            fadr, fnum = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            nv = m.mesh_vert[vadr : vadr + vnum].astype(np.float32)
            nf = m.mesh_face[fadr : fadr + fnum].astype(np.uint16)
            v0, v1, v2 = nv[nf[:, 0]], nv[nf[:, 1]], nv[nf[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            vn = np.zeros_like(nv)
            for k in range(3):
                np.add.at(vn, nf[:, k], fn)
            nrm = np.linalg.norm(vn, axis=1, keepdims=True)
            nn = np.where(nrm > 1e-12, vn / np.maximum(nrm, 1e-12), np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)
            meshes_out.append(
                {
                    "id": int(g),
                    "name": bname,
                    "rgba": color_map.get(bname, [0.45, 0.48, 0.52, 1.0]),
                    "v_b64": base64.b64encode(nv.tobytes()).decode("ascii"),
                    "n_b64": base64.b64encode(nn.tobytes()).decode("ascii"),
                    "i_b64": base64.b64encode(nf.tobytes()).decode("ascii"),
                }
            )
            geoms_out.append((int(g), bname))
        _URDF_MODEL = m
        _URDF_DATA = d
        _URDF_GEOMS = geoms_out
        _URDF_MESH_BYTES = json.dumps({"meshes": meshes_out}).encode("utf-8")


def _robot_geom_poses(q_deg: np.ndarray, w_m: float, T_gripper: np.ndarray) -> list[dict]:
    _ensure_urdf_viz()
    with _URDF_LOCK:
        _URDF_DATA.qpos[:7] = np.radians(q_deg[:7])
        mujoco.mj_kinematics(_URDF_MODEL, _URDF_DATA)
        # Compute pose-invariant unit closing vector directly from finger2 -> finger1 (never sign-inverted!).
        # In the AgileX Piper gripper STL meshes, nominal inner-pad gap is 69.74 mm (+/-34.87 mm from midpoint),
        # so shifting finger1 by +dw and finger2 by -dw with dw = 0.5 * (w_m - 0.06974) makes pads touch cleanly at w_m=0!
        p_f1 = next((_URDF_DATA.geom_xpos[g] for g, b in _URDF_GEOMS if b == "finger1"), None)
        p_f2 = next((_URDF_DATA.geom_xpos[g] for g, b in _URDF_GEOMS if b == "finger2"), None)
        if p_f1 is not None and p_f2 is not None:
            dv = p_f1 - p_f2
            dn = float(np.linalg.norm(dv))
            axis_2_to_1 = dv / dn if dn > 1e-6 else np.asarray(T_gripper[:3, 1], dtype=np.float64)
        else:
            axis_2_to_1 = np.asarray(T_gripper[:3, 1], dtype=np.float64)
        dw = 0.5 * (float(np.clip(w_m, 0.0, 0.072)) - 0.06974)
        poses = []
        for gid, bname in _URDF_GEOMS:
            p = _URDF_DATA.geom_xpos[gid].copy()
            if bname == "finger1":
                p = p + dw * axis_2_to_1
            elif bname == "finger2":
                p = p - dw * axis_2_to_1
            R = _URDF_DATA.geom_xmat[gid]
            poses.append({"id": gid, "p": np.round(p, 4).tolist(), "R": np.round(R, 4).tolist()})
        return poses


def jpeg(a, q=80):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=q)
    return buf.getvalue()


def colorize(z, lo=0.12, hi=0.9):
    t = np.clip((z - lo) / (hi - lo), 0, 1) * (len(TURBO) - 1)
    i = np.minimum(t.astype(int), len(TURBO) - 2)
    f = (t - i)[..., None]
    rgb = TURBO[i] * (1 - f) + TURBO[i + 1] * f
    rgb[z <= 0] = 0
    return rgb.astype(np.uint8)


def overlay(color, q):
    img = Image.fromarray(color)
    with S.lock:
        found, pl, tr, sv = S.found, S.plan, S.tracker, S.servo
    if found is not None and np.max(np.abs(found[1][4] - q)) < 0.5:
        lab = found[0]
        a = np.array(img).astype(float)
        for i in range(1, int(lab.max()) + 1):
            m = lab == i
            col = np.array(PALETTE[0] if pl is not None and pl.get("inst") == i else (120, 120, 120))
            a[m] = 0.55 * a[m] + 0.45 * col
        img = Image.fromarray(a.astype(np.uint8))
        d = ImageDraw.Draw(img)
        for ins in found[3]:
            u, v = ins["uv"]
            d.rectangle([u - 16, v - 14, u + 16, v + 14], fill=(0, 0, 0))
            d.text((u - 4, v - 6), str(ins["id"]), fill=(255, 255, 255))
    d = ImageDraw.Draw(img)
    if pl is not None and pl.get("cands") and tr is None:
        for c in pl["cands"]:
            p, a = np.array(c["pos"]), np.array(c["approach"])
            uv, z = cam.project(np.array([p - 0.04 * a, p]), q)
            if (z > 0.03).all():
                col = (63, 181, 103) if c["ok"] else (229, 89, 95)
                d.line([tuple(uv[0]), tuple(uv[1])], fill=col, width=2)
    if tr is not None:
        p, a, cl = tr.grasp()
        uv, z = cam.project(np.array([p - 0.08 * a, p, p - 0.035 * cl, p + 0.035 * cl]), q)
        if (z > 0.03).all():
            col = (255, 215, 64) if tr.ok else (229, 89, 95)
            d.line([tuple(uv[0]), tuple(uv[1])], fill=col, width=4)
            d.line([tuple(uv[2]), tuple(uv[3])], fill=col, width=3)
            d.ellipse([uv[1][0] - 8, uv[1][1] - 8, uv[1][0] + 8, uv[1][1] + 8], outline=col, width=3)
    if sv is not None and getattr(sv, "target_tip", None) is not None and sv.phase != "idle":
        uv, z = cam.project(np.array([sv.target_tip]), q)
        if z[0] > 0.03:
            u, v = uv[0]
            d.line([u - 10, v, u + 10, v], fill=(106, 147, 224), width=2)
            d.line([u, v - 10, u, v + 10], fill=(106, 147, 224), width=2)
    return np.array(img.resize((640, 360)))


def capture_loop():
    n, t_rate, fps = 0, time.time(), 0.0
    ffs_retry_at = 0.0
    announced_fallback = False
    consec_cam_resets = 0
    while True:
        try:
            color, ir1, ir2, depth_hw, t_frame = cam.grab_rgbd()
            if getattr(cam, "color_stale", False):
                use_hw_reset = consec_cam_resets >= 1
                S.say(
                    f"WARN: D435i RGB stream frozen ({cam.color_stale_s:.1f}s) -> "
                    f"{'USB hardware_reset' if use_hw_reset else 'pipeline restart'}"
                )
                cam.reset(hardware=use_hw_reset)
                consec_cam_resets += 1
                continue
            consec_cam_resets = 0
            q, arm_speed = arm.joints_at(t_frame)
            depth_source = "d435i"
            ffs_ms, gpu_ms = 0.0, 0.0
            z = depth_hw
            use_ffs = DEPTH_MODE == "ffs" or (DEPTH_MODE == "auto" and time.time() >= ffs_retry_at)
            if use_ffs:
                t0 = time.time()
                try:
                    z, gpu_ms = hw.ffs(np.repeat(ir1[..., None], 3, 2), np.repeat(ir2[..., None], 3, 2))
                    ffs_ms = 1e3 * (time.time() - t0)
                    depth_source = "ffs"
                    if announced_fallback:
                        S.say("depth: FFS stereo online (:8775)")
                        announced_fallback = False
                except Exception as e:
                    if DEPTH_MODE == "ffs":
                        raise
                    ffs_retry_at = time.time() + 15.0
                    if not announced_fallback:
                        S.say(f"depth: FFS offline ({type(e).__name__}), using native D435i depth")
                        announced_fallback = True
            pts, uc, vc, rgb, beside = cam.cloud(z, q, color)
            w = arm.gripper_m()
            env = np.vstack([pts, beside]) if len(pts) or len(beside) else np.zeros((0, 3))
            if len(env):
                env = env[hw.voxel_first(env, 0.008)]
                env = env[np.linalg.norm(env, axis=1) < 0.9]
                env = env[selff(env, q)]
            with S.lock:
                tr = S.tracker
            if tr is not None:
                tr.update(pts, q, t_frame, max(w, 0.02))
                if tr.est is not None:
                    env = env[~tr.T.associate(env, t_frame, near=0.02)]
                if not tr.ok and not tr.frozen and time.time() - S.t_detect > 1.0:
                    S.t_detect = time.time()
                    threading.Thread(target=redetect, args=(tr, color, pts, uc, vc, t_frame), daemon=True).start()
            if len(pts):
                pick = np.random.default_rng(n).choice(len(pts), min(len(pts), 9000), replace=False)
                cloud = np.uint32(len(pick)).tobytes() + pts[pick].astype(np.float32).tobytes() + rgb[pick].tobytes()
            else:
                cloud = np.uint32(0).tobytes()
            sk, tips = hw.skeleton(q)
            T = hw.fk(q)
            T_cam = T @ hw.X
            pinch_pos = T[:3, 3] + hw.PINCH * T[:3, 2]
            try:
                eff = arm.efforts()
                f_est = force_est.update(q, eff)
            except Exception:
                eff = np.zeros(7, dtype=np.float64)
                f_est = np.zeros(3, dtype=np.float64)
            tel = {
                "t": time.time(),
                "joints": q.round(3).tolist(),
                "joint_efforts_nm": eff.round(3).tolist(),
                "tau_grav_nm": force_est.tau_grav_last.round(3).tolist(),
                "force_n": f_est.round(2).tolist(),
                "force_norm_n": round(float(np.linalg.norm(f_est)), 2),
                "gripper_mm": round(1000 * w, 1),
                "gripper_nm": round(arm.gripper_effort(), 3),
                "tip": (T[:3, 3] + hw.TIP * T[:3, 2]).round(4).tolist(),
                "pinch": pinch_pos.round(4).tolist(),
                "approach": T[:3, 2].round(4).tolist(),
                "closing": T[:3, 1].round(4).tolist(),
                "T_gripper": T.round(5).tolist(),
                "T_camera": T_cam.round(5).tolist(),
                "status": arm.status(),
                "depth_source": depth_source,
                "ffs_ms": round(ffs_ms, 1),
                "ffs_gpu_ms": round(gpu_ms, 1),
                "fps": round(fps, 1),
                "skeleton": sk.round(4).tolist(),
                "fingertips": tips.round(4).tolist(),
                "robot_geom_poses": _robot_geom_poses(q, w, T),
                "camera": T_cam[:3, 3].round(4).tolist(),
                "n_cloud": int(len(pts)),
                "n_env": int(len(env)),
                "arm_speed": round(arm_speed, 1),
                "frame_lag_ms": round(1000 * (time.time() - t_frame), 1),
                "color_frame_num": int(getattr(cam, "color_frame_num", 0)),
                "color_stale": bool(getattr(cam, "color_stale", False)),
                "color_stale_s": round(float(getattr(cam, "color_stale_s", 0.0)), 2),
            }
            if tr is not None:
                p, a, cl = tr.grasp()
                tel["target"] = {
                    "pinch": p.round(4).tolist(),
                    "approach": a.round(3).tolist(),
                    "closing": cl.round(3).tolist(),
                    "centre": tr.c.round(4).tolist(),
                    "speed_cm_s": round(100 * float(np.linalg.norm(tr.v)), 1),
                    "pts": tr.n,
                    "ok": tr.ok,
                    "why": tr.why,
                    "frozen": tr.frozen,
                    "rms_mm": round(1000 * float(tr.T.rms), 2) if np.isfinite(tr.T.rms) else None,
                }
            ov = overlay(color, q)
            with S.lock:
                S.frame = (color, pts, uc, vc, q, env)
                S.rgbd = (color, z, q, T, T_cam, t_frame, depth_source)
                S.env = env
                S.jpg.update(color=jpeg(ov), depth=jpeg(colorize(z)), ir=jpeg(ir1))
                S.cloud, S.tel = cloud, tel
            n += 1
            if time.time() - t_rate > 1.0:
                fps, n, t_rate = n / (time.time() - t_rate), 0, time.time()
        except Exception as e:
            S.say(f"capture: {e!r}")
            traceback.print_exc()
            time.sleep(1.0)


def redetect(tr, color, pts, uc, vc, t):
    with S.lock:
        found = S.found
    if found is None:
        return
    lab, *_ = hw.find(found[2], color)
    best = None
    for i in range(1, int(lab.max()) + 1):
        on = (lab == i)[vc, uc]
        if on.sum() < 50:
            continue
        p = pts[on]
        d = np.linalg.norm(np.median(p, 0)[:2] - tr.c[:2])
        if d < 0.08 and (best is None or d < best[0]):
            best = (d, p)
    if best is not None and tr.detect(best[1], t):
        S.say(f"target found again by SAM 3 ({100 * best[0]:.0f} cm from where it was lost)")


def do_find(prompt, near=None):
    with S.lock:
        frame = S.frame
    if frame is None:
        return
    S.say(f"find '{prompt}'")
    try:
        lab, ms, best, tie, note = hw.find(prompt, frame[0], judge=near is None)
    except Exception as e:
        S.say(f"SAM 3 unavailable: {e}")
        return
    ins = hw.instances(lab, frame[1], frame[2], frame[3])
    with S.lock:
        S.found, S.tracker, S.plan = (lab, frame, prompt, ins), None, None
    S.say(
        f"SAM 3: {len(ins)} instance(s) of '{prompt}', score {best:.2f} ({ms:.0f} ms)"
        + (
            ""
            if best >= hw.MIN_SCORE
            else f" - under {hw.MIN_SCORE}: a guess, check its mask before grasping"
            if ins
            else " - nothing to grasp; try another name for it"
        )
    )
    if note:
        S.say(note)
    it = hw.pick(ins, near, tie)
    if it is None:
        if ins:
            S.say("none is singled out: pick one" if near is None else f"not seen within {100 * hw.SAME:.0f} cm")
        return
    if it["cut"] and near is None and it["centre"] is not None:
        q = hw.look_at(np.array(it["centre"]), frame[4])
        if q is None:
            S.say(f"instance {it['id']} is cut by border, and the arm reaches no second look at it")
        else:
            S.say(f"instance {it['id']} is cut by border: looking again from {hw.LOOK_R} m")
            if not run_home(q, "LOOK"):
                return
            time.sleep(1.0)
            return do_find(prompt, near=np.array(it["centre"]))
    do_target(it["id"])


def do_target(inst):
    with S.lock:
        found = S.found
        S.planning = True
    try:
        if found is None:
            return
        lab, (color, pts, uc, vc, q, env), prompt, _ = found
        S.say(f"target: instance {inst}; checking grasps with the whole hand (no motion)")
        pl = hw.plan(prompt, pts, uc, vc, q, lab, inst, env, log=S.say, color=color)
        tr = hw.Tracker(pl, pl["cands"][pl["chosen"]]) if pl.get("ok") else None
        with S.lock:
            S.plan, S.tracker = pl, tr
    except Exception as e:
        S.say(f"plan failed: {e!r}")
        traceback.print_exc()
    finally:
        with S.lock:
            S.planning = False


def run_servo(mode):
    with S.lock:
        tr, g, pl = S.tracker, dict(S.grip), S.plan
    arm.stop.clear()
    sv = hw.Servo(
        arm, tr, pl["cands"][pl["chosen"]], mode, lambda: S.env, effort=g["effort"], squeeze=g["squeeze"], log=S.say
    )
    sv.imu_src = lambda: list(cam.imu)
    with S.lock:
        S.servo = sv
    S.say(f"{mode.upper()}: start (grip limit {g['effort']:.2f} N m, squeeze {1000 * g['squeeze']:.0f} mm)")
    sv.run()


class Homing:
    mode, phase, err_mm, result, target_tip, why = "home", "home", None, None, None, ""

    def __init__(self, mode="home", phase="home"):
        self.mode, self.phase = mode, phase
        self.diag = {}


def run_home(to=None, what="HOME"):
    target = hw.HOME if to is None else to
    h = Homing("home", "home")
    with S.lock:
        S.servo = h
        tz = S.plan["table_z"] if S.plan and S.plan.get("table_z") is not None else hw.TABLE_Z
    arm.stop.clear()
    S.say(f"{what}: start")
    try:
        q = arm.joints()
        if what == "HOME" and np.abs(q - target).max() > 20:
            qb = hw.backed_out(q)
            if qb is None:
                raise RuntimeError("home: no reachable retreat")
            hw.go_home(arm, lambda: S.env, table_z=tz, log=lambda *_: None, state=h, to=qb)
        hw.go_home(arm, lambda: S.env, table_z=tz, log=lambda *_: None, state=h, to=target)
        h.result = "done"
    except hw.Stopped:
        h.result = "STOPPED: the arm holds where it is"
    except Exception as e:
        h.result = f"ERROR: {e}"
        arm.hold_here()
    h.phase = "idle"
    S.say(f"{what}: {h.result}")
    return h.result == "done"


# ---------- Programmatic QP-guarded Control API (for manipulation scripts) ----------
_RT_CACHE: dict[float, object] = {}


def _get_rt(floor_z: float | None, max_speed_deg_s: float):
    fz = hw.TABLE_Z if floor_z is None else float(floor_z)
    key = round(fz, 3)
    rt = _RT_CACHE.get(key)
    if rt is None:
        rt = hw.Realtime(hw.EMB, floor_z=key, dt=0.01)
        _RT_CACHE[key] = rt
    rt._src = None
    rt.wbc.vmax = np.full_like(rt.wbc.vmax, np.radians(max_speed_deg_s))
    return rt


def _require_enabled():
    st = arm.status()
    if not st["ok"] or not all(st["enabled"]):
        raise RuntimeError(f"arm not enabled or faulted: {st}")


def ctrl_move_joints(q_target_deg, max_speed_deg_s=15.0, timeout_s=20.0, use_cloud=True, tol_deg=0.6, floor_z=None):
    _require_enabled()
    q_goal = validate_joints(q_target_deg, np.degrees(hw.LIM))
    max_speed = float(np.clip(max_speed_deg_s, 1.0, 65.0))
    h = Homing("ctrl", "move_joints")
    with S.lock:
        S.servo = h
    arm.stop.clear()
    S.say(f"CTRL move_joints -> {np.round(q_goal, 1).tolist()} (vmax={max_speed:.1f}°/s)")
    try:
        rt = _get_rt(floor_z, max_speed)
        sm = hw.Smooth(np.radians(arm.joints()))
        sm.VMAX = np.radians(max_speed)
        sm.AMAX = np.radians(min(max_speed * 3.5, 210.0))
        sm.SPEED = int(np.clip(max_speed * 1.35, 10, 70))
        t0, t_last = time.time(), time.time() - 0.01
        goal = hw.SetGoal(None, posture=np.radians(q_goal))
        q_goal_rad = np.radians(q_goal)
        precision_mode = tol_deg <= 0.85
        v_settle = np.radians(2.0 if tol_deg >= 1.5 else 0.9)
        q_trim = np.zeros(len(q_goal_rad), dtype=np.float64)
        q_prev = np.radians(arm.joints())
        settled_ticks = 0
        need_ticks = 5 if precision_mode else 1
        while time.time() - t0 < timeout_s:
            if arm.stop.is_set():
                raise hw.Stopped()
            st = arm.status()
            if not st["ok"]:
                raise RuntimeError(f"arm fault: {st}")
            now = time.time()
            dt_step = float(np.clip(now - t_last, 0.005, 0.02))
            t_last = now
            env = S.env if use_cloud else np.zeros((0, 3))
            q_meas = np.radians(arm.joints())
            q_cmd = rt.step(sm.state(q_meas, rt), goal, env, dt_step)
            q_out, q_ahead, spd = sm.send(q_cmd, dt_step)
            h.diag = dict(rt.diag)
            err = float(np.max(np.abs(np.degrees(q_meas) - q_goal)))
            h.err_mm = err
            # Single clean CAN command per tick: add gentle anti-sag trim ONLY near stop in precision mode!
            if precision_mode and err < 2.2 and float(np.max(np.abs(sm.v))) < np.radians(4.5):
                q_trim = np.clip(q_trim + 1.4 * (q_goal_rad - q_meas) * dt_step, -np.radians(1.6), np.radians(1.6))
                arm.send(np.degrees(q_out + q_trim), max(14, min(26, spd)))
            else:
                arm.send(np.degrees(q_ahead), spd)
            dq_meas_deg_s = float(np.max(np.abs(np.degrees(q_meas - q_prev)))) / dt_step
            q_prev = q_meas
            if err < tol_deg and np.max(np.abs(sm.v)) < v_settle and (not precision_mode or dq_meas_deg_s < 1.2):
                settled_ticks += 1
                if settled_ticks >= need_ticks:
                    h.result = "done"
                    break
            else:
                settled_ticks = 0
            time.sleep(max(0.0, 0.01 - (time.time() - t_last)))
        else:
            h.result = f"TIMEOUT: max_err={h.err_mm:.2f} deg"
            arm.hold_here()
    except hw.Stopped:
        h.result = "STOPPED: holding"
        arm.hold_here()
    except Exception as e:
        h.result = f"ERROR: {e}"
        arm.hold_here()
    finally:
        h.phase = "idle"
        S.say(f"CTRL move_joints: {h.result}")
    return {"ok": h.result == "done", "result": h.result, "joints_deg": arm.joints().round(3).tolist()}


def ctrl_move_traj(
    waypoints_deg,
    max_speed_deg_s=58.0,
    blend_deg=9.0,
    tol_deg=2.2,
    timeout_s=25.0,
    use_cloud=False,
    floor_z=None,
):
    """Fluid multi-waypoint joint trajectory with seamless fly-through blending (zero inter-waypoint stops)."""
    _require_enabled()
    if not waypoints_deg:
        return {"ok": True, "result": "done", "joints_deg": arm.joints().round(3).tolist()}
    wps = [validate_joints(w, np.degrees(hw.LIM)) for w in waypoints_deg]
    max_speed = float(np.clip(max_speed_deg_s, 1.0, 65.0))
    blend = float(np.clip(blend_deg, 1.5, 25.0))
    h = Homing("ctrl", "move_traj")
    with S.lock:
        S.servo = h
    arm.stop.clear()
    S.say(f"CTRL move_traj ({len(wps)} wps, vmax={max_speed:.0f}°/s, blend={blend:.0f}°)")
    idx = 0
    try:
        rt = _get_rt(floor_z, max_speed)
        sm = hw.Smooth(np.radians(arm.joints()))
        sm.VMAX = np.radians(max_speed)
        sm.AMAX = np.radians(min(max_speed * 3.6, 220.0))
        sm.SPEED = int(np.clip(max_speed * 1.35, 10, 72))
        t0, t_last = time.time(), time.time() - 0.01
        v_settle = np.radians(2.2 if tol_deg >= 1.5 else 1.0)
        goal = hw.SetGoal(None, posture=np.radians(wps[idx]))
        while time.time() - t0 < timeout_s:
            if arm.stop.is_set():
                raise hw.Stopped()
            env = S.env if use_cloud else np.zeros((0, 3))
            q_meas, _, _, t_last = hw.tick(arm, rt, sm, goal, env, t_last)
            h.diag = dict(rt.diag)
            err = float(np.max(np.abs(np.degrees(q_meas) - wps[idx])))
            h.err_mm = err
            if idx < len(wps) - 1:
                if err < blend:
                    idx += 1
                    goal = hw.SetGoal(None, posture=np.radians(wps[idx]))
            else:
                if err < tol_deg and np.max(np.abs(sm.v)) < v_settle:
                    h.result = "done"
                    break
            time.sleep(max(0.0, 0.01 - (time.time() - t_last)))
        else:
            h.result = f"TIMEOUT at wp {idx + 1}/{len(wps)}: max_err={h.err_mm:.2f} deg"
            arm.hold_here()
    except hw.Stopped:
        h.result = "STOPPED: holding"
        arm.hold_here()
    except Exception as e:
        h.result = f"ERROR: {e}"
        arm.hold_here()
    finally:
        h.phase = "idle"
        S.say(f"CTRL move_traj: {h.result}")
    return {
        "ok": h.result == "done",
        "result": h.result,
        "reached_wp": idx + 1,
        "joints_deg": arm.joints().round(3).tolist(),
    }


def ctrl_push(
    p_start,
    p_end,
    approach=None,
    speed_m_s=0.055,
    max_force_n=12.0,
    cone_deg=8.0,
    posture_deg=None,
    tare=True,
    floor_z=-0.03,
):
    """Force-guarded linear Cartesian push/slide stroke from `p_start` to `p_end` (for clutter singulation & scoop)."""
    _require_enabled()
    p0 = np.asarray(p_start, dtype=np.float64)
    p1 = np.asarray(p_end, dtype=np.float64)
    delta = p1 - p0
    dist = float(np.linalg.norm(delta))
    if dist < 1e-4:
        return {"ok": True, "result": "done", "travel_mm": 0.0, "max_force_n": 0.0, "force_limit": False}
    u_dir = delta / dist
    T_cur = hw.fk(arm.joints())
    a_goal = T_cur[:3, 2].copy() if approach is None else np.asarray(approach, dtype=np.float64)
    a_goal /= np.linalg.norm(a_goal) + 1e-12
    speed = float(np.clip(speed_m_s, 0.01, 0.12))
    f_lim = float(np.clip(max_force_n, 2.0, 18.0))
    q_post = (
        np.radians(arm.joints())
        if posture_deg is None
        else np.radians(validate_joints(posture_deg, np.degrees(hw.LIM)))
    )

    h = Homing("ctrl", "push")
    h.target_tip = p1
    with S.lock:
        S.servo = h
    arm.stop.clear()
    S.say(f"CTRL push {dist*1000:.0f}mm (v={speed*1000:.0f}mm/s, Fmax={f_lim:.1f}N)")
    force_limit = False
    f_peak = 0.0
    s_prog = 0.0
    try:
        if tare:
            _tare_force_avg(samples=8, dt=0.010)
        rt = _get_rt(floor_z, 35.0)
        sm = hw.Smooth(np.radians(arm.joints()))
        sm.VMAX = np.radians(35.0)
        sm.AMAX = np.radians(120.0)
        sm.SPEED = 35
        t0, t_last = time.time(), time.time() - 0.01
        timeout_s = max(4.0, dist / speed + 4.0)
        consec_f = 0
        while time.time() - t0 < timeout_s:
            if arm.stop.is_set():
                raise hw.Stopped()
            dt = float(np.clip(time.time() - t_last, 0.005, 0.025))
            s_prog = min(dist, s_prog + speed * dt)
            p_cmd = p0 + s_prog * u_dir
            goal = hw.SetGoal(p_cmd, approach=a_goal, cone=np.radians(cone_deg), posture=q_post)
            q_meas, _, _, t_last = hw.tick(arm, rt, sm, goal, np.zeros((0, 3)), t_last)
            h.diag = dict(rt.diag)
            f_vec = force_est.update(np.degrees(q_meas), arm.efforts())
            f_norm = float(np.linalg.norm(f_vec))
            if time.time() - t0 > 0.25:
                f_peak = max(f_peak, f_norm)
                if f_norm >= f_lim:
                    consec_f += 1
                    if consec_f >= 3:
                        force_limit = True
                        h.result = f"force_limit({f_norm:.1f}N)"
                        break
                else:
                    consec_f = 0
            T = hw.fk(np.degrees(q_meas))
            p_cur = T[:3, 3] + hw.PINCH * T[:3, 2]
            if s_prog >= dist - 1e-4 and float(np.linalg.norm(p_cur - p1)) < 0.008:
                h.result = "done"
                break
            time.sleep(max(0.0, 0.01 - (time.time() - t_last)))
        else:
            h.result = "done" if s_prog >= 0.7 * dist else "TIMEOUT"
        arm.hold_here()
    except hw.Stopped:
        h.result = "STOPPED: holding"
        arm.hold_here()
    except Exception as e:
        h.result = f"ERROR: {e}"
        arm.hold_here()
    finally:
        h.phase = "idle"
        S.say(f"CTRL push: {h.result} (s={s_prog*1000:.0f}mm, Fpeak={f_peak:.1f}N)")
    return {
        "ok": h.result == "done" or force_limit,
        "result": h.result,
        "travel_mm": round(s_prog * 1000.0, 1),
        "max_force_n": round(f_peak, 2),
        "force_limit": force_limit,
        "joints_deg": arm.joints().round(3).tolist(),
    }


def ctrl_move_pose(
    pos,
    approach=None,
    perp=None,
    cone_deg=5.0,
    posture_deg=None,
    max_speed_deg_s=15.0,
    timeout_s=20.0,
    use_cloud=True,
    pos_tol_m=0.005,
    ang_tol_deg=6.0,
    floor_z=None,
):
    _require_enabled()
    p_goal = np.asarray(pos, dtype=float)
    if p_goal.shape != (3,) or not np.isfinite(p_goal).all():
        raise ValueError("pos must be finite [x, y, z] in meters (base frame)")
    T_cur = hw.fk(arm.joints())
    if approach is None:
        a_goal = T_cur[:3, 2].copy()
    else:
        a_goal = np.asarray(approach, dtype=float)
        a_goal = a_goal / np.linalg.norm(a_goal)
    perp_vec = None
    if perp is not None:
        perp_vec = np.asarray(perp, dtype=float)
        perp_vec = perp_vec / np.linalg.norm(perp_vec)
    q_post = np.radians(validate_joints(posture_deg, np.degrees(hw.LIM))) if posture_deg is not None else np.radians(arm.joints())
    max_speed = float(np.clip(max_speed_deg_s, 1.0, 58.0))
    h = Homing("ctrl", "move_pose")
    h.target_tip = p_goal
    with S.lock:
        S.servo = h
    arm.stop.clear()
    S.say(f"CTRL move_pose -> pinch={np.round(p_goal, 4).tolist()} a={np.round(a_goal, 3).tolist()} (vmax={max_speed:.1f}°/s)")
    try:
        rt = _get_rt(floor_z, max_speed)
        sm = hw.Smooth(np.radians(arm.joints()))
        sm.VMAX = np.radians(max_speed)
        sm.AMAX = np.radians(min(max_speed * 3.5, 200.0))
        sm.SPEED = int(np.clip(max_speed * 1.35, 10, 65))
        t0, t_last = time.time(), time.time() - 0.01
        goal = hw.SetGoal(p_goal, approach=a_goal, cone=np.radians(cone_deg), perp=perp_vec, posture=q_post)
        precision_pose = pos_tol_m <= 0.0022
        q_trim = np.zeros(len(q_post), dtype=np.float64)
        q_prev = np.radians(arm.joints())
        settled_ticks = 0
        need_ticks = 5 if precision_pose else 1
        ang_err = 999.0
        while time.time() - t0 < timeout_s:
            if arm.stop.is_set():
                raise hw.Stopped()
            st = arm.status()
            if not st["ok"]:
                raise RuntimeError(f"arm fault: {st}")
            now = time.time()
            dt_step = float(np.clip(now - t_last, 0.005, 0.02))
            t_last = now
            env = S.env if use_cloud else np.zeros((0, 3))
            q_meas = np.radians(arm.joints())
            q_cmd = rt.step(sm.state(q_meas, rt), goal, env, dt_step)
            q_out, q_ahead, spd = sm.send(q_cmd, dt_step)
            h.diag = dict(rt.diag)
            T = hw.fk(np.degrees(q_meas))
            p_cur = T[:3, 3] + hw.PINCH * T[:3, 2]
            pos_err = float(np.linalg.norm(p_cur - p_goal))
            ang_err = float(np.degrees(np.arccos(np.clip(np.dot(T[:3, 2], a_goal), -1.0, 1.0))))
            perp_ok = True
            if perp_vec is not None:
                c_dot = abs(float(np.dot(T[:3, 1], perp_vec)))
                perp_err = float(np.degrees(np.arcsin(np.clip(c_dot, 0.0, 1.0))))
                perp_ok = perp_err < max(3.0, ang_tol_deg)
            h.err_mm = 1000.0 * pos_err

            # Smooth 2-stage velocity taper in final 16 mm (fast approach, zero-overshoot precision landing!)
            if precision_pose and pos_err < 0.016:
                taper_deg_s = max(9.0, min(max_speed, 9.0 + (max_speed - 9.0) * (pos_err / 0.016)))
                sm.VMAX = np.radians(taper_deg_s)
            else:
                sm.VMAX = np.radians(max_speed)

            # Single clean CAN command per tick: smooth anti-sag integral trim ONLY near stop (no dual-send jitter!)
            if precision_pose and pos_err < 0.018 and float(np.max(np.abs(sm.v))) < np.radians(4.5):
                q_trim = np.clip(q_trim + 1.4 * (sm.ref - q_meas) * dt_step, -np.radians(1.8), np.radians(1.8))
                arm.send(np.degrees(q_out + q_trim), max(14, min(24, spd)))
            else:
                arm.send(np.degrees(q_ahead), spd)

            dq_meas_deg_s = float(np.max(np.abs(np.degrees(q_meas - q_prev)))) / dt_step
            q_prev = q_meas
            v_lim = np.radians(0.9 if precision_pose else 1.5)
            if (
                pos_err < pos_tol_m
                and ang_err < max(ang_tol_deg, cone_deg + 0.8)
                and perp_ok
                and np.max(np.abs(sm.v)) < v_lim
                and (not precision_pose or dq_meas_deg_s < 1.2)
            ):
                settled_ticks += 1
                if settled_ticks >= need_ticks:
                    h.result = "done"
                    break
            else:
                settled_ticks = 0
            time.sleep(max(0.0, 0.01 - (time.time() - t_last)))
        else:
            h.result = f"TIMEOUT: pos_err={h.err_mm:.1f} mm, ang_err={ang_err:.1f} deg"
            arm.hold_here()
    except hw.Stopped:
        h.result = "STOPPED: holding"
        arm.hold_here()
    except Exception as e:
        h.result = f"ERROR: {e}"
        arm.hold_here()
    finally:
        h.phase = "idle"
        S.say(f"CTRL move_pose: {h.result}")
    T_end = hw.fk(arm.joints())
    return {
        "ok": h.result == "done",
        "result": h.result,
        "err_mm": h.err_mm,
        "pinch": (T_end[:3, 3] + hw.PINCH * T_end[:3, 2]).round(4).tolist(),
        "joints_deg": arm.joints().round(3).tolist(),
    }


def ctrl_gripper(width_m=None, effort_nm=0.6, squeeze_m=0.002, soft=False, secs=1.2):
    _require_enabled()
    h = Homing("ctrl", "gripper")
    with S.lock:
        S.servo = h
    arm.stop.clear()
    contact = None
    try:
        if soft:
            w, contact = arm.grip_soft(effort=float(effort_nm), squeeze=float(squeeze_m), log=S.say)
            h.result = "done"
        else:
            w_cmd = float(np.clip(hw.OPEN_MAX if width_m is None else width_m, 0.0, hw.OPEN_MAX))
            arm.grip(w_cmd, effort=int(float(effort_nm) * 1000), secs=float(secs))
            w = arm.gripper_m()
            h.result = "done"
    except hw.Stopped:
        h.result = "STOPPED: holding"
        w = arm.gripper_m()
    except Exception as e:
        h.result = f"ERROR: {e}"
        w = arm.gripper_m()
    finally:
        h.phase = "idle"
    return {
        "ok": h.result == "done",
        "result": h.result,
        "width_mm": round(1000 * w, 1),
        "gripper_nm": round(arm.gripper_effort(), 3),
        "contact": contact,
    }


def _tare_force_avg(samples: int = 12, dt: float = 0.015):
    qs, effs = [], []
    for _ in range(max(1, samples)):
        qs.append(arm.joints())
        effs.append(arm.efforts())
        time.sleep(dt)
    q_m = np.mean(qs, axis=0)
    e_m = np.mean(effs, axis=0)
    tau_tare = force_est.tare(q_m, e_m)
    return q_m, e_m, tau_tare


def ctrl_touch_down(
    approach=None,
    speed_m_s=0.015,
    force_thresh_n=3.5,
    max_travel_m=0.10,
    backoff_m=0.001,
    cone_deg=5.0,
    posture_deg=None,
    tare=True,
    floor_z=-0.04,
):
    """Guarded force touch-down: descends gently along `approach` until normal force >= `force_thresh_n`."""
    _require_enabled()
    a_goal = np.array([0.0, 0.0, -1.0] if approach is None else approach, dtype=np.float64)
    a_goal /= np.linalg.norm(a_goal)
    speed = float(np.clip(speed_m_s, 0.003, 0.04))
    f_thresh = float(np.clip(force_thresh_n, 0.8, 12.0))
    max_travel = float(np.clip(max_travel_m, 0.005, 0.25))
    q_post = None if posture_deg is None else np.radians(validate_joints(posture_deg, np.degrees(hw.LIM)))

    h = Homing("ctrl", "touch_down")
    with S.lock:
        S.servo = h
    arm.stop.clear()
    S.say(f"CTRL touch_down (F_thresh={f_thresh:.1f} N, v={speed*1000:.0f} mm/s)")

    contact = False
    f_normal = 0.0
    travel = 0.0
    f_vec = np.zeros(3)
    try:
        if tare:
            _tare_force_avg(samples=10, dt=0.012)
        q_start = arm.joints()
        T0 = hw.fk(q_start)
        p_cmd = T0[:3, 3] + hw.PINCH * T0[:3, 2]
        p_start = p_cmd.copy()

        rt = hw.Realtime(hw.EMB, floor_z=float(floor_z), dt=0.01)
        rt.wbc.vmax = np.minimum(rt.wbc.vmax, np.radians(20.0))
        sm = hw.Smooth(np.radians(q_start))
        sm.VMAX = np.radians(20.0)
        sm.AMAX = np.radians(60.0)
        sm.SPEED = 20
        t_last = time.time() - 0.01
        consec = 0
        t0 = time.time()
        timeout_s = max(5.0, max_travel / speed + 4.0)

        while time.time() - t0 < timeout_s:
            if arm.stop.is_set():
                raise hw.Stopped()
            dt = float(np.clip(time.time() - t_last, 0.005, 0.03))
            p_cmd = p_cmd + speed * dt * a_goal
            travel = float(np.dot(p_cmd - p_start, a_goal))
            goal = hw.SetGoal(p_cmd, approach=a_goal, cone=np.radians(cone_deg), posture=q_post)
            q_meas, _, _, t_last = hw.tick(arm, rt, sm, goal, np.zeros((0, 3)), t_last)
            h.diag = dict(rt.diag)
            f_vec = force_est.update(np.degrees(q_meas), arm.efforts())
            f_normal = float(np.dot(f_vec, -a_goal))
            # Skip initial 0.40s gearbox breakaway-friction spike before arming contact trigger
            if time.time() - t0 > 0.40 and f_normal >= f_thresh:
                consec += 1
                if consec >= 6:
                    contact = True
                    break
            else:
                consec = 0
            if travel >= max_travel:
                break
            time.sleep(max(0.0, 0.01 - (time.time() - t_last)))

        if contact and backoff_m > 0:
            T_c = hw.fk(arm.joints())
            p_back = T_c[:3, 3] + hw.PINCH * T_c[:3, 2] - float(backoff_m) * a_goal
            goal_b = hw.SetGoal(p_back, approach=a_goal, cone=np.radians(cone_deg), posture=q_post)
            for _ in range(25):
                if arm.stop.is_set():
                    raise hw.Stopped()
                _, _, _, t_last = hw.tick(arm, rt, sm, goal_b, np.zeros((0, 3)), t_last)
                time.sleep(0.01)

        arm.hold_here()
        h.result = "done" if contact else f"NO_CONTACT: travel={travel*1000:.1f}mm F={f_normal:.2f}N"
    except hw.Stopped:
        h.result = "STOPPED: holding"
        arm.hold_here()
    except Exception as e:
        h.result = f"ERROR: {e}"
        arm.hold_here()
    finally:
        h.phase = "idle"
        S.say(f"CTRL touch_down: {h.result}")

    T_end = hw.fk(arm.joints())
    tip_end = T_end[:3, 3] + hw.TIP * T_end[:3, 2]
    pinch_end = T_end[:3, 3] + hw.PINCH * T_end[:3, 2]
    return {
        "ok": contact,
        "contact": contact,
        "result": h.result,
        "f_normal_n": round(f_normal, 2),
        "force_n": f_vec.round(2).tolist(),
        "travel_mm": round(travel * 1000.0, 2),
        "tip": tip_end.round(4).tolist(),
        "pinch": pinch_end.round(4).tolist(),
        "joints_deg": arm.joints().round(3).tolist(),
    }


def ctrl_wipe(
    waypoints_xy,
    approach=None,
    target_fz_n=5.0,
    max_fz_n=14.0,
    speed_m_s=0.06,
    k_adm=0.0035,
    dz_bounds=(-0.025, 0.025),
    retract_m=0.06,
    cone_deg=6.0,
    posture_deg=None,
    floor_z=-0.04,
):
    """Force-controlled admittance surface wiping along `waypoints_xy` maintaining `target_fz_n`."""
    _require_enabled()
    wps = [np.asarray(p, dtype=np.float64)[:2] for p in waypoints_xy]
    if len(wps) < 2:
        raise ValueError("waypoints_xy needs at least 2 [x, y] points")
    a_goal = np.array([0.0, 0.0, -1.0] if approach is None else approach, dtype=np.float64)
    a_goal /= np.linalg.norm(a_goal)
    f_des = float(np.clip(target_fz_n, 1.0, 11.0))
    f_max = float(np.clip(max_fz_n, f_des + 3.0, 18.0))
    v_xy = float(np.clip(speed_m_s, 0.01, 0.14))
    k_a = float(np.clip(k_adm, 0.0005, 0.012))
    q_post = None if posture_deg is None else np.radians(validate_joints(posture_deg, np.degrees(hw.LIM)))

    h = Homing("ctrl", "wipe")
    with S.lock:
        S.servo = h
    arm.stop.clear()
    S.say(f"CTRL wipe: {len(wps)} pts, Fz_des={f_des:.1f} N, v={v_xy*100:.0f} cm/s")

    trace = []
    f_hist = []
    z_hist = []
    try:
        # 1. Tare in free air at current hover posture above start point
        _tare_force_avg(samples=12, dt=0.012)
        q_cur = arm.joints()
        T0 = hw.fk(q_cur)
        p_cmd = T0[:3, 3] + hw.PINCH * T0[:3, 2]
        p_cmd[0], p_cmd[1] = wps[0][0], wps[0][1]

        rt = hw.Realtime(hw.EMB, floor_z=float(floor_z), dt=0.01)
        rt.wbc.vmax = np.minimum(rt.wbc.vmax, np.radians(28.0))
        sm = hw.Smooth(np.radians(q_cur))
        sm.VMAX = np.radians(28.0)
        sm.AMAX = np.radians(85.0)
        sm.SPEED = 28
        t_last = time.time() - 0.01
        t_start = time.time()

        # 2. Guarded touch-down at waypoints_xy[0] until F_normal >= touch_thresh (skipping 0.40s breakaway spike)
        touch_thresh = max(4.5, 0.90 * f_des)
        consec = 0
        z_start = p_cmd[2]
        t_td0 = time.time()
        contacted = False
        while p_cmd[2] > z_start - 0.10:
            if arm.stop.is_set():
                raise hw.Stopped()
            dt = float(np.clip(time.time() - t_last, 0.005, 0.03))
            p_cmd[2] -= 0.018 * dt
            goal = hw.SetGoal(p_cmd, approach=a_goal, cone=np.radians(cone_deg), posture=q_post)
            q_meas, _, _, t_last = hw.tick(arm, rt, sm, goal, np.zeros((0, 3)), t_last)
            h.diag = dict(rt.diag)
            f_vec = force_est.update(np.degrees(q_meas), arm.efforts())
            fz = float(np.dot(f_vec, -a_goal))
            if time.time() - t_td0 > 0.40 and fz >= touch_thresh:
                consec += 1
                if consec >= 6:
                    contacted = True
                    break
            else:
                consec = 0
            time.sleep(max(0.0, 0.01 - (time.time() - t_last)))

        if not contacted:
            raise RuntimeError("wipe touch-down did not detect surface contact within 10 cm")

        z_contact = float(p_cmd[2])
        z_lo = z_contact + float(dz_bounds[0])
        z_hi = z_contact + float(dz_bounds[1])
        S.say(f"CTRL wipe: contact at pinch_z={z_contact:.4f} m, sweeping...")

        # 3. 100 Hz Admittance Wiping Sweep across all segments
        t_log = time.time()
        for seg_idx in range(len(wps) - 1):
            a_xy = wps[seg_idx]
            b_xy = wps[seg_idx + 1]
            dist = float(np.linalg.norm(b_xy - a_xy))
            if dist < 1e-4:
                continue
            seg_T = dist / v_xy
            t_seg0 = time.time()
            while True:
                if arm.stop.is_set():
                    raise hw.Stopped()
                now = time.time()
                dt = float(np.clip(now - t_last, 0.005, 0.03))
                alpha = min(1.0, (now - t_seg0) / seg_T)
                xy = a_xy + alpha * (b_xy - a_xy)
                p_cmd[0], p_cmd[1] = xy[0], xy[1]

                # Admittance Z update: fz > f_des -> yield UP (+z); fz < f_des -> press DOWN (-z)
                f_vec = force_est.update(arm.joints(), arm.efforts())
                fz = float(np.dot(f_vec, -a_goal))
                if fz > max(f_max + 8.0, 24.0):
                    S.say(f"CTRL wipe: hard safety force limit hit ({fz:.1f} N), stopping sweep")
                    p_cmd[2] = min(z_hi, p_cmd[2] + 0.020)
                    break
                err_f = fz - f_des
                if abs(err_f) < 0.6:
                    err_f = 0.0
                # Extra-fast upward compliance whenever force exceeds soft limit f_max (never aborts stroke!)
                if fz > f_max:
                    vz = 0.035
                else:
                    vz = float(np.clip(k_a * err_f, -0.022, 0.030))
                p_cmd[2] = float(np.clip(p_cmd[2] + vz * dt, z_lo, z_hi))

                goal = hw.SetGoal(p_cmd, approach=a_goal, cone=np.radians(cone_deg), posture=q_post)
                q_meas, _, _, t_last = hw.tick(arm, rt, sm, goal, np.zeros((0, 3)), t_last)
                h.diag = dict(rt.diag)
                f_hist.append(fz)
                z_hist.append(p_cmd[2])
                if now - t_log >= 0.08:
                    t_log = now
                    T_now = hw.fk(np.degrees(q_meas))
                    tip_now = T_now[:3, 3] + hw.TIP * T_now[:3, 2]
                    trace.append(
                        {
                            "t": round(now - t_start, 2),
                            "tip": tip_now.round(4).tolist(),
                            "f": f_vec.round(2).tolist(),
                            "fz": round(fz, 2),
                        }
                    )
                if alpha >= 1.0:
                    break
                time.sleep(max(0.0, 0.01 - (time.time() - t_last)))

        # 4. Smooth upward retract off the surface
        p_ret = p_cmd.copy()
        p_ret[2] = max(p_cmd[2], z_contact) + float(retract_m)
        t_r0 = time.time()
        while time.time() - t_r0 < 1.2:
            if arm.stop.is_set():
                raise hw.Stopped()
            goal = hw.SetGoal(p_ret, approach=a_goal, cone=np.radians(cone_deg), posture=q_post)
            q_meas, _, _, t_last = hw.tick(arm, rt, sm, goal, np.zeros((0, 3)), t_last)
            T_now = hw.fk(np.degrees(q_meas))
            if (T_now[:3, 3] + hw.PINCH * T_now[:3, 2])[2] >= p_ret[2] - 0.008:
                break
            time.sleep(max(0.0, 0.01 - (time.time() - t_last)))

        arm.hold_here()
        h.result = "done"
    except hw.Stopped:
        h.result = "STOPPED: holding"
        arm.hold_here()
    except Exception as e:
        h.result = f"ERROR: {e}"
        arm.hold_here()
    finally:
        h.phase = "idle"
        S.say(f"CTRL wipe: {h.result}")

    return {
        "ok": h.result == "done",
        "result": h.result,
        "target_fz_n": f_des,
        "mean_fz_n": round(float(np.mean(f_hist)), 2) if f_hist else None,
        "p95_fz_n": round(float(np.percentile(f_hist, 95)), 2) if f_hist else None,
        "max_fz_n": round(float(np.max(f_hist)), 2) if f_hist else None,
        "z_adapt_mm": round(float((np.max(z_hist) - np.min(z_hist)) * 1000.0), 2) if z_hist else 0.0,
        "n_samples": len(f_hist),
        "trace": trace,
    }


def _diag(d):
    keys = ("min_dist", "active", "rows", "solve_ms", "step_ms", "flag", "err", "cloud_n")
    out = {}
    for k in keys:
        v = d.get(k)
        out[k] = (
            round(float(v), 4)
            if isinstance(v, (float, np.floating)) and np.isfinite(v)
            else (None if isinstance(v, (float, np.floating)) else v)
        )
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(json.dumps(obj).encode(), code=code)

    def _local_request(self) -> bool:
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        host = self.headers.get("Host")
        if host not in hosts or (origin is not None and origin != f"http://{host}"):
            self.send_error(403)
            return False
        return True

    def do_GET(self):  # noqa: N802
        if not self._local_request():
            return
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send(build_html(), "text/html; charset=utf-8")
        if path.startswith("/api/") and path.endswith(".jpg"):
            with S.lock:
                body = S.jpg.get(path[5:-4])
            return self._send(body, "image/jpeg") if body else self._send(b"", code=404)
        if path == "/api/cloud.bin":
            with S.lock:
                body = S.cloud
            return self._send(body, "application/octet-stream")
        if path == "/api/robot_meshes.json":
            _ensure_urdf_viz()
            return self._send(_URDF_MESH_BYTES, "application/json")
        if path == "/api/manual/state":
            return self._json(manual.state())
        if path == "/api/ctrl/rgbd.npz":
            with S.lock:
                rgbd, env = S.rgbd, S.env.copy()
            if rgbd is None:
                return self._json({"ok": False, "error": "no camera frame yet"}, 503)
            color, z, q, T, T_cam, t_frame, depth_source = rgbd
            ci, ii = cam.ci, cam.ii
            buf = io.BytesIO()
            np.savez(
                buf,
                color=color,
                depth=z.astype(np.float32),
                q_deg=np.asarray(q, dtype=np.float64),
                T_gripper=T,
                T_camera=T_cam,
                color_intrinsics=np.array([ci.fx, ci.fy, ci.ppx, ci.ppy, ci.width, ci.height], dtype=np.float64),
                depth_intrinsics=np.array([ii.fx, ii.fy, ii.ppx, ii.ppy, ii.width, ii.height], dtype=np.float64),
                ir_R=cam.ir_R,
                ir_t=cam.ir_t,
                env=env.astype(np.float32),
                t_frame=np.array(t_frame, dtype=np.float64),
                depth_source=np.array(depth_source),
                color_frame_num=np.array(int(getattr(cam, "color_frame_num", 0)), dtype=np.int64),
                color_stale=np.array(bool(getattr(cam, "color_stale", False))),
            )
            return self._send(buf.getvalue(), "application/octet-stream")
        if path == "/api/state":
            with S.lock:
                pl, sv, found = S.plan, S.servo, S.found
                tel_out = dict(S.tel) if isinstance(S.tel, dict) else S.tel
                pviz_out = S.pipeline_viz
                log_out = S.log[-40:]
                grip_out = dict(S.grip)
                planning_out = S.planning
            # Refresh live joint angles, gripper width & URDF geom poses directly from CAN (~0.15 ms)
            # so finger closing & held-object 3D motion animate smoothly at full UI poll rate even during FFS!
            if isinstance(tel_out, dict) and tel_out and arm is not None:
                try:
                    q_live = arm.joints()
                    w_live = arm.gripper_m()
                    T_live = hw.fk(q_live)
                    T_cam_live = T_live @ hw.X
                    tel_out["joints"] = q_live.round(3).tolist()
                    tel_out["gripper_mm"] = round(1000.0 * w_live, 1)
                    tel_out["gripper_nm"] = round(arm.gripper_effort(), 3)
                    tel_out["tip"] = (T_live[:3, 3] + hw.TIP * T_live[:3, 2]).round(4).tolist()
                    tel_out["pinch"] = (T_live[:3, 3] + hw.PINCH * T_live[:3, 2]).round(4).tolist()
                    tel_out["approach"] = T_live[:3, 2].round(4).tolist()
                    tel_out["closing"] = T_live[:3, 1].round(4).tolist()
                    tel_out["T_gripper"] = T_live.round(5).tolist()
                    tel_out["T_camera"] = T_cam_live.round(5).tolist()
                    tel_out["robot_geom_poses"] = _robot_geom_poses(q_live, w_live, T_live)
                except Exception:
                    pass
            out = {
                "tel": tel_out,
                "log": log_out,
                "grip": grip_out,
                "planning": planning_out,
                "instances": found[3] if found else [],
                "prompt": found[2] if found else None,
                "servo": None
                if sv is None
                else {
                    "phase": sv.phase,
                    "mode": sv.mode,
                    "err_mm": sv.err_mm,
                    "result": sv.result,
                    "why": getattr(sv, "why", ""),
                    "qp": _diag(getattr(sv, "diag", {}) or {}),
                },
                "plan": None
                if pl is None
                else {
                    k: pl.get(k)
                    for k in ("prompt", "ok", "reason", "chosen", "ms", "centre", "size_cm", "table_z", "inst")
                },
                "pipeline_viz": pviz_out,
            }
            return self._json(out)
        if path == "/api/plan":
            with S.lock:
                pl = None if S.plan is None else {k: v for k, v in S.plan.items() if k != "obj_all"}
            return self._json(pl)
        self._send(b"", code=404)

    def do_POST(self):  # noqa: N802
        if not self._local_request():
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}") if n > 0 else {}
        if self.path == "/api/stop":
            arm.stop.set()
            S.say("STOP pressed: holding")
            return self._json({"ok": True})
        if self.path == "/api/grip":
            with S.lock:
                S.grip["effort"] = float(np.clip(body.get("effort", S.grip["effort"]), 0.1, 3.0))
                S.grip["squeeze"] = float(np.clip(body.get("squeeze", S.grip["squeeze"]), 0.0, 0.006))
            return self._json({"ok": True, "grip": S.grip})
        if self.path == "/api/home":
            try:
                manual.start_home()
                return self._json({"ok": True})
            except (RuntimeError, ValueError) as e:
                return self._json({"ok": False, "error": str(e)}, 409)
        if self.path == "/api/cam/reset":
            try:
                hw_reset = bool(body.get("hardware", False))
                S.say(f"Camera reset requested (hardware={hw_reset})")
                cam.reset(hardware=hw_reset)
                return self._json({"ok": True, "hardware": hw_reset})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 500)
        if self.path == "/api/pipeline/viz":
            try:
                if body.pop("patch", False):
                    with S.lock:
                        cur = dict(S.pipeline_viz) if isinstance(S.pipeline_viz, dict) else {}
                        cur.update(body)
                        cur["ts"] = round(time.time(), 3)
                        S.pipeline_viz = cur
                    return self._json({"ok": True})
                ov_b64 = body.pop("overlay_b64", None)
                now_ts = round(time.time(), 3)
                body["ts"] = now_ts
                with S.lock:
                    if ov_b64:
                        S.jpg["pipeline"] = base64.b64decode(ov_b64)
                        body["has_overlay"] = True
                        body["overlay_ts"] = now_ts
                    else:
                        body["has_overlay"] = "pipeline" in S.jpg
                        prev = S.pipeline_viz if isinstance(S.pipeline_viz, dict) else {}
                        body["overlay_ts"] = prev.get("overlay_ts", now_ts)
                    S.pipeline_viz = body
                return self._json({"ok": True})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/pipeline/analyze":
            def _run_analyze():
                try:
                    from pipeline.executor import build_pipeline_viz_payload
                    from pipeline.grasp_learner import RealRobotGraspBandit
                    from pipeline.perception import (
                        detect_white_box,
                        fit_table_plane,
                        segment_tabletop_objects,
                        unproject_obs,
                    )
                    from pipeline.planner import plan_pick_and_place

                    with S.lock:
                        rgbd = S.rgbd
                        env_c = S.env.copy()
                    if rgbd is None:
                        S.say("Analyze 3D: waiting for camera frame")
                        return
                    color, z, q, T_g, T_c, _, _ = rgbd
                    obs = {
                        "color": color,
                        "depth": z,
                        "q_deg": q,
                        "T_gripper": T_g,
                        "T_camera": T_c,
                        "color_intrinsics": np.array(
                            [cam.ci.fx, cam.ci.fy, cam.ci.ppx, cam.ci.ppy, cam.ci.width, cam.ci.height],
                            dtype=np.float64,
                        ),
                        "depth_intrinsics": np.array(
                            [cam.ii.fx, cam.ii.fy, cam.ii.ppx, cam.ii.ppy, cam.ii.width, cam.ii.height],
                            dtype=np.float64,
                        ),
                        "ir_R": cam.ir_R,
                        "ir_t": cam.ir_t,
                        "env": env_c,
                    }
                    pre = unproject_obs(obs)
                    pts_base, _, _, rgb_p = pre
                    t_coef, tz = fit_table_plane(pts_base)
                    wbox = detect_white_box(pts_base, rgb_p, tz, table_coef=t_coef)
                    rim_z = wbox["rim_z"] if wbox is not None else 0.115
                    objs = segment_tabletop_objects(obs, table_z=tz, exclude_box=wbox, extra_prompts=(), precomputed=pre)
                    bandit = RealRobotGraspBandit()
                    tgt = objs[0] if objs else None
                    pl = (
                        plan_pick_and_place(tgt, obs=obs, table_z=tz, rim_z=rim_z, bandit=bandit)
                        if tgt is not None
                        else None
                    )
                    payload = build_pipeline_viz_payload(
                        obs=obs,
                        all_objs=objs,
                        target_obj=tgt,
                        plan=pl,
                        table_coef=t_coef,
                        white_box=wbox,
                        stage="plan" if pl is not None else "scan",
                        note=f"live 3D analyze · {len(objs)} obj(s)",
                        bandit=bandit,
                    )
                    ov_b64 = payload.pop("overlay_b64", None)
                    now_ts = round(time.time(), 3)
                    payload["ts"] = now_ts
                    with S.lock:
                        if ov_b64:
                            S.jpg["pipeline"] = base64.b64decode(ov_b64)
                            payload["has_overlay"] = True
                            payload["overlay_ts"] = now_ts
                        S.pipeline_viz = payload
                    S.say(f"Analyze 3D: {len(objs)} obj(s), plane slope={payload.get('table_slope_deg')}°")
                except Exception as e:
                    S.say(f"Analyze 3D error: {e}")

            threading.Thread(target=_run_analyze, daemon=True).start()
            return self._json({"ok": True})
        if self.path.startswith("/api/manual/"):
            try:
                if self.path == "/api/manual/start":
                    return self._json(dict(ok=True, token=manual.start()))
                if self.path == "/api/manual/target":
                    manual.command(body.get("token"), body["joints"])
                elif self.path == "/api/manual/heartbeat":
                    manual.command(body.get("token"))
                elif self.path == "/api/manual/stop":
                    manual.command(body.get("token"))
                    manual.arm.stop.set()
                elif self.path == "/api/manual/set-home":
                    return self._json(dict(ok=True, home=manual.save_home()))
                elif self.path == "/api/manual/reset-home":
                    manual.start_home(reset=True)
                    return self._json(dict(ok=True, home=manual.home.tolist()))
                elif self.path == "/api/manual/power-down":
                    manual.start_power_down()
                else:
                    return self._json(dict(ok=False, error="Unknown manual command"), 404)
                return self._json(dict(ok=True))
            except (KeyError, TypeError, ValueError, RuntimeError, OSError) as e:
                return self._json(dict(ok=False, error=str(e)), 409)
        with S.lock:
            busy = S.servo is not None and S.servo.phase != "idle"
            planning = S.planning
        if busy:
            return self._json({"ok": False, "error": "the arm is moving; press Stop first"}, 409)
        if self.path == "/api/ctrl/recover":
            try:
                arm.stop.clear()
                t0 = time.time()
                while not all(arm.status()["enabled"]):
                    arm.r.enable()
                    if time.time() - t0 > 5.0:
                        raise RuntimeError(f"re-enable timeout: {arm.status()}")
                    time.sleep(0.05)
                arm.hold_here()
                S.say(f"CTRL recover: all joints enabled at {arm.joints().round(1).tolist()}")
                return self._json({"ok": True, "status": arm.status(), "joints_deg": arm.joints().round(2).tolist()})
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 409)
        if self.path == "/api/ctrl/move_joints":
            try:
                res = ctrl_move_joints(
                    body["joints_deg"],
                    max_speed_deg_s=body.get("max_speed_deg_s", 15.0),
                    timeout_s=body.get("timeout_s", 20.0),
                    use_cloud=body.get("use_cloud", True),
                    tol_deg=body.get("tol_deg", 0.6),
                    floor_z=body.get("floor_z"),
                )
                return self._json(res, 200 if res["ok"] else 409)
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/ctrl/move_traj":
            try:
                res = ctrl_move_traj(
                    body["waypoints_deg"],
                    max_speed_deg_s=body.get("max_speed_deg_s", 58.0),
                    blend_deg=body.get("blend_deg", 9.0),
                    tol_deg=body.get("tol_deg", 2.2),
                    timeout_s=body.get("timeout_s", 25.0),
                    use_cloud=body.get("use_cloud", False),
                    floor_z=body.get("floor_z"),
                )
                return self._json(res, 200 if res["ok"] else 409)
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/ctrl/push":
            try:
                res = ctrl_push(
                    body["p_start"],
                    body["p_end"],
                    approach=body.get("approach"),
                    speed_m_s=body.get("speed_m_s", 0.055),
                    max_force_n=body.get("max_force_n", 12.0),
                    cone_deg=body.get("cone_deg", 8.0),
                    posture_deg=body.get("posture_deg"),
                    tare=bool(body.get("tare", True)),
                    floor_z=body.get("floor_z", -0.03),
                )
                return self._json(res, 200 if res["ok"] else 409)
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/ctrl/move_pose":
            try:
                res = ctrl_move_pose(
                    body["pos"],
                    approach=body.get("approach"),
                    perp=body.get("perp"),
                    cone_deg=body.get("cone_deg", 5.0),
                    posture_deg=body.get("posture_deg"),
                    max_speed_deg_s=body.get("max_speed_deg_s", 15.0),
                    timeout_s=body.get("timeout_s", 20.0),
                    use_cloud=body.get("use_cloud", True),
                    pos_tol_m=body.get("pos_tol_m", 0.005),
                    ang_tol_deg=body.get("ang_tol_deg", 6.0),
                    floor_z=body.get("floor_z"),
                )
                return self._json(res, 200 if res["ok"] else 409)
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/ctrl/gripper":
            try:
                res = ctrl_gripper(
                    width_m=body.get("width_m"),
                    effort_nm=body.get("effort_nm", 0.6),
                    squeeze_m=body.get("squeeze_m", 0.002),
                    soft=bool(body.get("soft", False)),
                    secs=body.get("secs", 1.2),
                )
                return self._json(res, 200 if res["ok"] else 409)
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/ctrl/tare_force":
            try:
                q_m, e_m, tau_t = _tare_force_avg(
                    samples=int(body.get("samples", 12)),
                    dt=float(body.get("dt", 0.015)),
                )
                S.say(f"CTRL tare_force: zeroed at q={q_m.round(1).tolist()}")
                return self._json(
                    {
                        "ok": True,
                        "joints_deg": q_m.round(2).tolist(),
                        "tau_meas_nm": e_m.round(3).tolist(),
                        "tau_grav_nm": force_est.tau_grav_last.round(3).tolist(),
                        "tau_tare_nm": tau_t.round(3).tolist(),
                    }
                )
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/ctrl/touch_down":
            try:
                res = ctrl_touch_down(
                    approach=body.get("approach"),
                    speed_m_s=body.get("speed_m_s", 0.015),
                    force_thresh_n=body.get("force_thresh_n", 3.5),
                    max_travel_m=body.get("max_travel_m", 0.10),
                    backoff_m=body.get("backoff_m", 0.001),
                    cone_deg=body.get("cone_deg", 5.0),
                    posture_deg=body.get("posture_deg"),
                    tare=bool(body.get("tare", True)),
                    floor_z=body.get("floor_z", -0.04),
                )
                return self._json(res, 200 if res["ok"] else 409)
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/ctrl/wipe":
            try:
                res = ctrl_wipe(
                    waypoints_xy=body["waypoints_xy"],
                    approach=body.get("approach"),
                    target_fz_n=body.get("target_fz_n", 5.0),
                    max_fz_n=body.get("max_fz_n", 14.0),
                    speed_m_s=body.get("speed_m_s", 0.06),
                    k_adm=body.get("k_adm", 0.0035),
                    dz_bounds=tuple(body.get("dz_bounds", (-0.025, 0.025))),
                    retract_m=body.get("retract_m", 0.06),
                    cone_deg=body.get("cone_deg", 6.0),
                    posture_deg=body.get("posture_deg"),
                    floor_z=body.get("floor_z", -0.04),
                )
                return self._json(res, 200 if res["ok"] else 409)
            except Exception as e:
                return self._json({"ok": False, "error": str(e)}, 400)
        if self.path == "/api/open":
            arm.stop.clear()
            arm.grip(hw.OPEN_MAX, secs=1.0)
            with S.lock:
                tr = S.tracker
            if tr is not None:
                tr.carry(None)
            S.say("gripper opened")
            return self._json({"ok": True})
        if planning:
            return self._json({"ok": False, "error": "still checking grasps; wait a moment"}, 409)
        if self.path == "/api/find":
            prompt = str(body.get("prompt", "")).strip()[:80]
            if not prompt:
                return self._json({"ok": False, "error": "empty prompt"}, 400)
            threading.Thread(target=do_find, args=(prompt,), daemon=True).start()
            return self._json({"ok": True})
        if self.path == "/api/target":
            with S.lock:
                found = S.found
            if found is None:
                return self._json({"ok": False, "error": "Find first"}, 400)
            inst = body.get("inst")
            if inst is None:
                u, v = int(body["u"] * 2), int(body["v"] * 2)
                inst = int(found[0][min(v, 719), min(u, 1279)])
                if inst == 0:
                    return self._json({"ok": False, "error": "no instance there"}, 400)
            threading.Thread(target=do_target, args=(int(inst),), daemon=True).start()
            return self._json({"ok": True, "inst": int(inst)})
        if self.path == "/api/select":
            with S.lock:
                pl = S.plan
            i = int(body.get("index", -1))
            if pl is None or not 0 <= i < len(pl["cands"]) or not pl["cands"][i]["ok"]:
                return self._json({"ok": False, "error": "that grasp did not pass the checks"}, 400)
            tr = hw.Tracker(pl, pl["cands"][i])
            with S.lock:
                pl["chosen"], pl["ok"], S.tracker = i, True, tr
            S.say(f"grasp {i} chosen ({pl['cands'][i]['kind']}, total {pl['cands'][i]['total']:.2f})")
            return self._json({"ok": True})
        if self.path in ("/api/track", "/api/grasp"):
            with S.lock:
                tr, tel = S.tracker, S.tel
            if tr is None:
                return self._json({"ok": False, "error": "no target with a passing grasp"}, 400)
            if not tel["status"]["ok"]:
                return self._json({"ok": False, "error": f"arm not ok: {tel['status']}"}, 409)
            threading.Thread(target=run_servo, args=(self.path[5:],), daemon=True).start()
            return self._json({"ok": True})
        self._send(b"", code=404)

    def log_message(self, *args):
        pass


def init_hardware(port: str, home_file: Path):
    global cam, arm, selff, manual, force_est, HTML_BYTES
    HTML_BYTES = build_html()
    cam = hw.Camera()
    cam.start_imu()
    arm = hw.Arm(port=port)
    selff = hw.SelfFilter()
    force_est = ForceEstimator(alpha=0.28, damping=0.035)
    try:
        force_est.tare(arm.joints(), arm.efforts())
    except Exception:
        pass
    manual = ManualController(sys.modules[__name__], home_file)


def main():
    global DEPTH_MODE, PORT, hw
    ap = argparse.ArgumentParser(description="Standalone NERO 7-DoF real-time manipulation UI & control server")
    ap.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--can", default="can0")
    ap.add_argument("--depth-mode", choices=["auto", "d435i", "ffs"], default="auto")
    ap.add_argument("--home-file", type=Path, default=HERE / "config/robot_home.json")
    args = ap.parse_args()
    DEPTH_MODE = args.depth_mode
    PORT = args.port

    try:
        import nero_hw as hw
    except (FileNotFoundError, ValueError, KeyError) as exc:
        ap.error(str(exc))
    if hw.SIMULATION_ONLY:
        ap.error("A simulation fixture cannot be used with the hardware console.")
    init_hardware(args.can, args.home_file)
    threading.Thread(target=capture_loop, daemon=True).start()
    S.say(f"NERO standalone console on http://{args.host}:{PORT}/ (depth={DEPTH_MODE}, can={args.can})")
    ThreadingHTTPServer((args.host, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
