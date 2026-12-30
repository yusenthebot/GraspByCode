"""Non-prehensile interactive primitives & post-pick visual verification (cross-embodiment).

Handles the hardest real-world clutter & flat-object failure modes:
  1. Push-to-Singulate (`plan_push_singulate` / `execute_push_singulate`):
     When objects are tightly packed, stacked, or blocked by walls/neighbors so no collision-free
     grasp exists, closes the gripper into a rigid pusher blade and performs a force-guarded
     lateral push stroke (6-8 cm) toward open table space to separate objects before grasping.
  2. Flush-Flat Scoop-Slide (`plan_and_execute_flat_scoop`):
     When an ultra-flat rigid object (<= 6.5 mm: flush card, coin, thin badge) fails a normal
     pinch, tilts the fingers 20 deg, performs a gentle force touch-down onto the tabletop,
     executes a 24 mm micro-scoop slide into the object, and closes immediately.
  3. Post-Pick / Post-Drop Visual Verification (`PickSnapshot` / `verify_object_cleared`):
     Compares the pre-pick 3D point cloud & RGB patch against the post-pick table scan to
     confirm the object truly left the desk (catches false grasps or bin bounce-outs and
     provides ground-truth RL bandit reward correction!).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.embodiment import EmbodimentAdapter, RobotInterface, get_default_embodiment
from pipeline.perception import (
    ObjectCluster,
    build_obstacle_tree,
    filter_arm_halo_mask,
    plane_z,
    project_pts,
    unproject_obs,
)
from pipeline.planner import solve_ik_so3


@dataclass
class PushPlan:
    direction_xy: np.ndarray
    p_pre: np.ndarray
    p_start: np.ndarray
    p_end: np.ndarray
    approach: np.ndarray
    closing: np.ndarray
    q_pre: np.ndarray
    q_start: np.ndarray
    q_end: np.ndarray
    q_retract: np.ndarray
    stroke_mm: float
    open_score: float


@dataclass
class PickSnapshot:
    label: str
    ctr_xy: np.ndarray
    w_thin_m: float
    w_wide_m: float
    height_mm: float
    n_fg_pts: int
    rgb_mean: np.ndarray | None
    local_tz: float
    bg_rgb_mean: np.ndarray | None = None
    color_sig: bytes | None = None
    pre_q_deg: np.ndarray | None = None
    pre_slide_vox: int = 0
    obj_footprint_vox: int = 0


def _in_box(xy: np.ndarray, exclude_box: dict | None, pad: float = 0.04) -> bool:
    if exclude_box is None:
        return False
    bl = np.asarray(exclude_box["lo"], dtype=np.float64)
    bh = np.asarray(exclude_box["hi"], dtype=np.float64)
    return bool(bl[0] - pad <= xy[0] <= bh[0] + pad and bl[1] - pad <= xy[1] <= bh[1] + pad)


def plan_push_singulate(
    obj: ObjectCluster,
    obs: dict,
    table_z: float,
    exclude_box: dict | None = None,
    stroke_m: float = 0.072,
    embodiment: EmbodimentAdapter | None = None,
) -> PushPlan | None:
    """Plan a collision-verified lateral push-to-singulate stroke toward the clearest open table space."""
    emb = embodiment or get_default_embodiment()
    n = emb.n_dof
    tz = obj.local_tz if obj.local_tz != 0.0 else table_z
    wx, wy = emb.arm.workspace_x, emb.arm.workspace_y
    ws_center = np.array([0.5 * (wx[0] + wx[1]), 0.5 * (wy[0] + wy[1])], dtype=np.float64)
    q0 = np.radians(np.asarray(obs["q_deg"], dtype=np.float64)[:n])

    # Build obstacle tree EXCLUDING the target cluster so we detect external neighbors/walls accurately
    tree_ext = build_obstacle_tree(obs, tz, obj.ctr_xy, excl_radius_m=0.055, excl_pts=obj.pts, embodiment=emb)
    gaps = emb.make_collision_checker(tz, tree_ext)

    # Sweep height: fingertips ~14 mm above local tabletop (clears desk cleanly, catches objects >= 15 mm tall)
    tip_clear_m = 0.012 if obj.height_mm >= 18.0 else 0.006
    z_push = tz + emb.gripper.tip_minus_pinch_m + tip_clear_m

    # Evaluate 12 candidate push directions around the compass (30 deg steps)
    cand_dirs: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    rel_xy = obj.pts[:, :2] - obj.ctr_xy
    for deg in range(0, 360, 30):
        th = np.radians(deg)
        u = np.array([np.cos(th), np.sin(th)], dtype=np.float64)
        proj = rel_xy @ u
        back_ext = max(0.018, float(-np.percentile(proj, 5)))
        front_ext = max(0.018, float(np.percentile(proj, 95)))

        start_xy = obj.ctr_xy - (back_ext + 0.024) * u
        end_xy = obj.ctr_xy + min(stroke_m, front_ext + 0.045) * u
        dest_xy = end_xy + 0.04 * u

        # Keep both start and destination comfortably inside workspace & outside white box
        if not (wx[0] + 0.03 <= start_xy[0] <= wx[1] - 0.02 and wy[0] + 0.03 <= start_xy[1] <= wy[1] - 0.03):
            continue
        if not (wx[0] + 0.04 <= end_xy[0] <= wx[1] - 0.03 and wy[0] + 0.04 <= end_xy[1] <= wy[1] - 0.04):
            continue
        if _in_box(start_xy, exclude_box, pad=0.03) or _in_box(dest_xy, exclude_box, pad=0.04):
            continue

        # Score direction by open clearance at BOTH entry (`start_xy`) and destination (`dest_xy`).
        # Closed pusher blade is only ~16 mm thick, so entry fits safely in >= 28 mm slots while
        # pushing the object out into wide-open space (d_dest >= 55 mm)!
        d_dest = float(tree_ext.query(np.array([dest_xy[0], dest_xy[1], tz + 0.04]))[0]) if tree_ext is not None else 0.25
        d_start = float(tree_ext.query(np.array([start_xy[0], start_xy[1], tz + 0.04]))[0]) if tree_ext is not None else 0.25
        if d_start < 0.028 or d_dest < 0.055:
            continue
        to_center = float(np.dot(u, (ws_center - obj.ctr_xy) / (np.linalg.norm(ws_center - obj.ctr_xy) + 1e-6)))
        open_score = min(d_dest, 0.22) * 4.0 + min(d_start, 0.18) * 3.5 + 0.35 * to_center
        cand_dirs.append((open_score, u, start_xy, end_xy))

    cand_dirs.sort(key=lambda x: x[0], reverse=True)
    if not cand_dirs:
        return None

    lo, hi, mid = emb.joint_limits_rad()
    rng = np.random.default_rng(91)
    seeds = [q0, mid] + [rng.uniform(lo, hi) for _ in range(18)]

    for open_score, u, start_xy, end_xy in cand_dirs:
        cl = np.array([-u[1], u[0], 0.0], dtype=np.float64)
        p_start = np.array([start_xy[0], start_xy[1], z_push], dtype=np.float64)
        p_end = np.array([end_xy[0], end_xy[1], z_push], dtype=np.float64)

        # Outward-from-base radial tilt keeps 7-DOF wrist out of vertical elbow singularity!
        r_xy = start_xy / (float(np.linalg.norm(start_xy)) + 1e-9)
        approaches = [
            np.array([np.sin(np.radians(16.0)) * r_xy[0], np.sin(np.radians(16.0)) * r_xy[1], -np.cos(np.radians(16.0))], dtype=np.float64),
            np.array([np.sin(np.radians(24.0)) * r_xy[0], np.sin(np.radians(24.0)) * r_xy[1], -np.cos(np.radians(24.0))], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            np.array([np.sin(np.radians(16.0)) * u[0], np.sin(np.radians(16.0)) * u[1], -np.cos(np.radians(16.0))], dtype=np.float64),
        ]
        # Floor collision checker during push stroke allows fingertips down to tz + 4 mm
        gaps_push = emb.make_collision_checker(tz - 0.012, tree_ext)
        min_clr = emb.arm.min_clearance_mm
        min_self = emb.arm.min_self_clearance_mm
        for approach in approaches:
            approach = approach / (np.linalg.norm(approach) + 1e-12)
            p_pre = p_start - 0.075 * approach
            p_retract = p_end - 0.075 * approach
            for s in seeds[:10]:
                q_start = solve_ik_so3(p_start, approach, cl, s, embodiment=emb)
                if q_start is None:
                    q_start = solve_ik_so3(p_start, approach, -cl, s, embodiment=emb)
                if q_start is None:
                    q_start = solve_ik_so3(p_start, approach, None, s, embodiment=emb)
                if q_start is None:
                    continue
                q_pre = solve_ik_so3(p_pre, approach, None, q_start, q_pref=q_start, embodiment=emb)
                if q_pre is None:
                    q_pre = solve_ik_so3(p_pre, approach, None, mid, q_pref=q_start, embodiment=emb)
                q_end = solve_ik_so3(p_end, approach, None, q_start, q_pref=q_start, embodiment=emb)
                if q_pre is None or q_end is None:
                    continue
                if float(np.max(np.abs(q_end - q_start))) > np.radians(55.0):
                    continue
                q_retract = solve_ik_so3(p_retract, approach, None, q_end, q_pref=q_end, embodiment=emb)
                if q_retract is None:
                    q_retract = q_pre.copy()

                # Check entry, stroke & transit clearance against external obstacles & self.
                # Force-guarded closed-blade entry/push uses 4 mm obstacle margin (closed fingers are ~16 mm wide).
                g1 = gaps(np.linspace(q0, q_pre, 10))
                if g1[0] < min_clr or g1[1] < min_self:
                    continue
                g2 = gaps_push(np.linspace(q_pre, q_start, 6))
                if g2[0] < 4.0 or g2[1] < min_self:
                    continue
                g3 = gaps_push(np.linspace(q_start, q_end, 6))
                if g3[0] < 4.0 or g3[1] < min_self:
                    continue
                return PushPlan(
                    direction_xy=u,
                    p_pre=p_pre,
                    p_start=p_start,
                    p_end=p_end,
                    approach=approach,
                    closing=cl,
                    q_pre=q_pre,
                    q_start=q_start,
                    q_end=q_end,
                    q_retract=q_retract,
                    stroke_mm=float(np.linalg.norm(end_xy - start_xy) * 1000.0),
                    open_score=float(open_score),
                )
    return None


def execute_push_singulate(
    client: RobotInterface,
    plan: PushPlan,
    table_z: float,
    max_force_n: float = 12.0,
    transit_speed_deg_s: float = 54.0,
) -> dict:
    """Execute a force-guarded closed-blade push-to-singulate stroke."""
    # 1. Close fingers into a rigid pusher blade
    client.set_gripper(0.002, effort_nm=1.0, secs=0.30)

    # 2. Move to pre-push -> descend to start height
    if hasattr(client, "move_traj"):
        r = client.move_traj(
            [np.degrees(plan.q_pre).tolist(), np.degrees(plan.q_start).tolist()],
            max_speed_deg_s=transit_speed_deg_s,
            blend_deg=7.0,
            tol_deg=1.8,
            use_cloud=False,
            floor_z=table_z - 0.02,
        )
    else:
        r = client.move_joints(np.degrees(plan.q_pre), max_speed_deg_s=transit_speed_deg_s, use_cloud=True, floor_z=table_z)
        if r.get("ok"):
            r = client.move_joints(np.degrees(plan.q_start), max_speed_deg_s=28.0, use_cloud=False, floor_z=table_z - 0.02)
    if not r.get("ok"):
        client.open_gripper(effort_nm=1.0, secs=0.30)
        return {"ok": False, "reason": f"push_entry_failed:{r}"}

    # 3. Force-guarded lateral push stroke
    if hasattr(client, "push_stroke"):
        rp = client.push_stroke(
            plan.p_start.tolist(),
            plan.p_end.tolist(),
            approach=plan.approach.tolist(),
            speed_m_s=0.060,
            max_force_n=max_force_n,
            posture_deg=np.degrees(plan.q_end).tolist(),
            tare=True,
            floor_z=table_z - 0.03,
        )
    else:
        rp = client.move_pose(
            plan.p_end.tolist(),
            approach=plan.approach.tolist(),
            posture_deg=np.degrees(plan.q_end).tolist(),
            max_speed_deg_s=24.0,
            use_cloud=False,
            floor_z=table_z - 0.03,
        )

    # 4. Retract cleanly above pushed object & re-open gripper
    client.move_joints(
        np.degrees(plan.q_retract).tolist(),
        max_speed_deg_s=46.0,
        use_cloud=False,
        tol_deg=2.5,
        floor_z=table_z,
    )
    client.open_gripper(effort_nm=1.0, secs=0.25)
    return {
        "ok": bool(rp.get("ok")),
        "travel_mm": rp.get("travel_mm", plan.stroke_mm),
        "max_force_n": rp.get("max_force_n"),
        "force_limit": rp.get("force_limit", False),
    }


def plan_and_execute_flat_scoop(
    client: RobotInterface,
    obj: ObjectCluster,
    obs: dict,
    table_z: float,
    drop_pair: tuple[np.ndarray, np.ndarray] | None,
    embodiment: EmbodimentAdapter | None = None,
    snap: PickSnapshot | None = None,
    table_coef: np.ndarray | None = None,
) -> dict:
    """Bevel-tilt + force-guarded touch-down + micro-scoop slide for flush ultra-flat cards/coins (<= 6.5 mm)."""
    emb = embodiment or get_default_embodiment()
    n = emb.n_dof
    tz = obj.local_tz if obj.local_tz != 0.0 else table_z
    q0 = np.radians(np.asarray(obs["q_deg"], dtype=np.float64)[:n])

    # Tilt 18 deg along the long edge (so BOTH fingertips remain level while leading edge scoops cleanly)
    cl = np.array([obj.thin_xy[0], obj.thin_xy[1], 0.0], dtype=np.float64)
    cl /= np.linalg.norm(cl) + 1e-12
    wide = np.array([obj.wide_xy[0], obj.wide_xy[1], 0.0], dtype=np.float64)
    wide /= np.linalg.norm(wide) + 1e-12
    # Choose slide direction along wide_xy pointing toward workspace center
    wx, wy = emb.arm.workspace_x, emb.arm.workspace_y
    to_ctr = np.array([0.5 * (wx[0] + wx[1]) - obj.ctr_xy[0], 0.5 * (wy[0] + wy[1]) - obj.ctr_xy[1], 0.0])
    if float(np.dot(wide, to_ctr)) < 0:
        wide = -wide

    th = np.radians(18.0)
    a_scoop = np.sin(th) * wide - np.cos(th) * np.array([0.0, 0.0, 1.0])
    a_scoop /= np.linalg.norm(a_scoop)

    p_above = np.array(
        [obj.ctr_xy[0] - 0.012 * wide[0], obj.ctr_xy[1] - 0.012 * wide[1], tz + emb.gripper.tip_minus_pinch_m + 0.022],
        dtype=np.float64,
    )
    p_pre = p_above - 0.070 * a_scoop
    lo, hi, mid = emb.joint_limits_rad()
    q_above = None
    for s in (q0, mid):
        q_above = solve_ik_so3(p_above, a_scoop, cl, s, embodiment=emb)
        if q_above is not None:
            break
        q_above = solve_ik_so3(p_above, a_scoop, -cl, s, embodiment=emb)
        if q_above is not None:
            break
    if q_above is None:
        return {"ok": False, "reason": "no_scoop_ik"}

    q_pre = solve_ik_so3(p_pre, a_scoop, cl, q_above, q_pref=q_above, embodiment=emb)
    if q_pre is None:
        q_pre = solve_ik_so3(p_pre, a_scoop, None, q_above, q_pref=q_above, embodiment=emb)
    if q_pre is None:
        return {"ok": False, "reason": "no_scoop_pre_ik"}

    # Open jaws generously around narrow width (+22 mm, min 52 mm so border-clipped cards still clear cleanly)
    pre_open = min(emb.gripper.max_open_m, max(0.052, obj.w_thin_mm / 1000.0 + 0.022))
    client.set_gripper(pre_open, effort_nm=1.0, secs=0.30)
    r = client.move_joints(np.degrees(q_pre).tolist(), max_speed_deg_s=48.0, use_cloud=False, tol_deg=2.2, floor_z=tz)
    if not r.get("ok"):
        return {"ok": False, "reason": "scoop_pre_failed"}
    r = client.move_joints(np.degrees(q_above).tolist(), max_speed_deg_s=28.0, use_cloud=False, tol_deg=1.5, floor_z=tz - 0.03)
    if not r.get("ok"):
        return {"ok": False, "reason": "scoop_above_failed"}

    # Flush force touch-down onto table surface (backoff=0 so leading bevel edge wedges under card/paper!)
    try:
        client.touch_down(
            approach=a_scoop.tolist(),
            speed_m_s=0.014,
            force_thresh_n=5.0,
            max_travel_m=0.036,
            backoff_m=0.0,
            posture_deg=np.degrees(q_above).tolist(),
            tare=True,
            floor_z=tz - 0.035,
        )
    except RuntimeError:
        pass

    # Micro-scoop slide 26 mm forward along tabletop while keeping force bounded
    tel = client.telemetry()
    p_cur = np.asarray(tel.get("pinch", p_above), dtype=np.float64)
    p_slide = p_cur + 0.026 * wide
    if hasattr(client, "push_stroke"):
        client.push_stroke(
            p_cur.tolist(),
            p_slide.tolist(),
            approach=a_scoop.tolist(),
            speed_m_s=0.035,
            max_force_n=9.5,
            posture_deg=np.degrees(q_above).tolist(),
            tare=False,
            floor_z=tz - 0.035,
        )

    # Compliant firm pinch + lift + visual-tactile confirmation for thin paper/cards (`w <= 0.6 mm`)
    rg = client.grip_soft(effort_nm=max(1.25, emb.gripper.default_effort_nm), squeeze_m=0.015)
    w_g = rg.get("width_mm")
    tau_g = abs(float(rg.get("gripper_nm") or 0.0))
    got_it = bool(
        rg.get("ok")
        and w_g is not None
        and (w_g >= emb.gripper.thin_contact_min_width_mm and tau_g >= emb.gripper.thin_contact_min_torque_nm)
    )
    can_visual_verify = bool((not got_it) and rg.get("ok") and w_g is not None and w_g <= 0.6 and snap is not None and table_coef is not None)
    client.move_joints(np.degrees(q_pre).tolist(), max_speed_deg_s=38.0, use_cloud=False, tol_deg=2.5, floor_z=tz)
    if not got_it and not can_visual_verify:
        client.open_gripper(effort_nm=1.0, secs=0.25)
        return {"ok": False, "reason": f"scoop_no_contact(w={w_g},tau={tau_g:.2f})", "width_mm": w_g}

    tel_l = client.telemetry()
    w_l = tel_l.get("gripper_mm")
    tau_l = abs(float(tel_l.get("gripper_nm") or 0.0))
    if can_visual_verify:
        obs_l = client.rgbd()
        vis_ok, vis_r = verify_in_hand_or_lifted(snap, obs_l, table_coef, embodiment=emb)
        if not vis_ok:
            client.open_gripper(effort_nm=1.0, secs=0.25)
            return {"ok": False, "reason": f"scoop_visual_empty({vis_r})", "width_mm": w_l}
        print(f"[scoop] CONFIRMED HELD thin '{obj.label}' ({vis_r})!", flush=True)
    elif w_l is not None and w_l < emb.gripper.empty_air_max_width_mm and tau_l < emb.gripper.empty_air_max_torque_nm:
        client.open_gripper(effort_nm=1.0, secs=0.25)
        return {"ok": False, "reason": f"scoop_slipped(w={w_l},tau={tau_l:.2f})", "width_mm": w_l}

    if drop_pair is not None:
        qh, ql = drop_pair
        if hasattr(client, "move_traj"):
            client.move_traj(
                [np.degrees(qh).tolist(), np.degrees(ql).tolist()],
                max_speed_deg_s=58.0,
                blend_deg=9.0,
                tol_deg=2.5,
                use_cloud=False,
                floor_z=tz,
            )
        else:
            client.move_joints(np.degrees(qh).tolist(), max_speed_deg_s=52.0, use_cloud=False, floor_z=tz)
            client.move_joints(np.degrees(ql).tolist(), max_speed_deg_s=38.0, use_cloud=False, floor_z=tz)
        client.open_gripper(effort_nm=1.0, secs=0.26)
        client.move_joints(np.degrees(qh).tolist(), max_speed_deg_s=52.0, use_cloud=False, floor_z=tz)

    return {"ok": True, "width_mm": w_l, "torque_nm": tau_l, "reason": "scoop_done"}


def _count_xy_voxels(xy: np.ndarray, vox_m: float = 0.005) -> int:
    """Count unique 2D tabletop voxels (distance- & camera-zoom-invariant physical area proxy)."""
    if len(xy) == 0:
        return 0
    q = np.floor(xy / float(vox_m)).astype(np.int64)
    return int(len(np.unique(q, axis=0)))


def snapshot_object(obj: ObjectCluster, obs: dict, table_coef: np.ndarray) -> PickSnapshot:
    """Capture a lightweight pre-pick visual & 3D footprint snapshot for post-drop verification."""
    rgb_mean = None
    bg_rgb_mean = None
    color_sig = None
    pre_q_deg = None
    pre_slide_vox = 0
    obj_footprint_vox = _count_xy_voxels(obj.pts[:, :2]) if len(obj.pts) >= 5 else 0
    if "q_deg" in obs:
        pre_q_deg = np.asarray(obs["q_deg"], dtype=np.float64).copy()
    if "color" in obs and len(obj.pts) >= 5:
        color = obs["color"]
        sy_sig, sx_sig = max(1, color.shape[0] // 16), max(1, color.shape[1] // 16)
        color_sig = color[::sy_sig, ::sx_sig].tobytes()
        h_img, w_img = color.shape[:2]
        sub = obj.pts[:: max(1, len(obj.pts) // 120)]
        uv, zz = project_pts(sub, obs)
        ok = (zz > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < w_img) & (uv[:, 1] >= 0) & (uv[:, 1] < h_img)
        if int(ok.sum()) >= 5:
            u_i = uv[ok, 0].astype(int)
            v_i = uv[ok, 1].astype(int)
            rgb_mean = color[v_i, u_i].astype(np.float64).mean(axis=0)
            # Sample immediate surrounding background ring for illumination-shift normalization under arm shadow
            u0, u1 = max(0, int(u_i.min()) - 28), min(w_img, int(u_i.max()) + 28)
            v0, v1 = max(0, int(v_i.min()) - 28), min(h_img, int(v_i.max()) + 28)
            pad_patch = color[v0:v1, u0:u1]
            if pad_patch.size > 0:
                bg_rgb_mean = np.percentile(pad_patch.reshape(-1, 3).astype(np.float64), 25, axis=0)
        # For flat/thin objects (< 11 mm), also measure pre-pick tabletop foreground area inside the
        # anti-slide neighborhood `r_slide` so we can detect if a failed grasp merely slid the paper 3-7 cm!
        if float(obj.height_mm) < 11.0 and rgb_mean is not None and "depth" in obs:
            try:
                pts_p, uc_p, vc_p, rgb_p = unproject_obs(obs)
                z_ab_p = pts_p[:, 2] - plane_z(table_coef, pts_p[:, :2])
                d_xy_p = np.linalg.norm(pts_p[:, :2] - obj.ctr_xy, axis=1)
                r_slide = max(0.088, min(0.135, 0.85 * float(obj.w_wide_mm) / 1000.0 + 0.035))
                ring_p = (np.abs(z_ab_p) < 0.018) & (d_xy_p > r_slide) & (d_xy_p < r_slide + 0.055)
                if int(ring_p.sum()) < 20:
                    r_chk = max(0.034, 0.45 * float(obj.w_thin_mm) / 1000.0)
                    ring_p = (np.abs(z_ab_p) < 0.018) & (d_xy_p > r_chk + 0.015) & (d_xy_p < r_chk + 0.075)
                in_sl = (np.abs(z_ab_p) < 0.018) & (d_xy_p <= r_slide)
                if int(ring_p.sum()) >= 20 and int(in_sl.sum()) >= 20:
                    bg_p = np.median(rgb_p[ring_p].astype(np.float64), axis=0)
                    d_ob = float(np.linalg.norm(rgb_mean - bg_p))
                    if d_ob > min(20.0, max(9.0, 0.42 * float(bg_p.mean()))):
                        s_rgb = rgb_p[in_sl].astype(np.float64)
                        pix_bg_floor = min(18.0, max(8.0, 0.36 * float(bg_p.mean())))
                        m_fg = (np.linalg.norm(s_rgb - bg_p, axis=1) > max(pix_bg_floor, 0.40 * d_ob)) & (
                            np.linalg.norm(s_rgb - rgb_mean, axis=1) < max(36.0, 0.78 * d_ob)
                        )
                        pre_slide_vox = _count_xy_voxels(pts_p[in_sl][m_fg, :2])
            except Exception:
                pre_slide_vox = 0
    return PickSnapshot(
        label=obj.label,
        ctr_xy=obj.ctr_xy.copy(),
        w_thin_m=float(obj.w_thin_mm) / 1000.0,
        w_wide_m=float(obj.w_wide_mm) / 1000.0,
        height_mm=float(obj.height_mm),
        n_fg_pts=int(len(obj.pts)),
        rgb_mean=rgb_mean,
        local_tz=float(plane_z(table_coef, obj.ctr_xy)),
        bg_rgb_mean=bg_rgb_mean,
        color_sig=color_sig,
        pre_q_deg=pre_q_deg,
        pre_slide_vox=pre_slide_vox,
        obj_footprint_vox=obj_footprint_vox,
    )


def verify_object_cleared(
    snap: PickSnapshot,
    obs_after: dict,
    table_coef: np.ndarray,
    precomputed: tuple | None = None,
    embodiment: EmbodimentAdapter | None = None,
) -> tuple[bool, str]:
    """Post-pick visual verification: confirm the object truly disappeared from its original tabletop spot."""
    emb = embodiment or get_default_embodiment()
    pts, uc, vc, rgb = precomputed if precomputed is not None else unproject_obs(obs_after)
    not_arm = filter_arm_halo_mask(
        pts, q_deg=obs_after.get("q_deg"), pad_m=emb.arm.self_filter_pad_m, uv=(uc, vc), embodiment=emb
    )
    r_check = max(0.034, 0.45 * snap.w_thin_m)
    in_spot = not_arm & (np.linalg.norm(pts[:, :2] - snap.ctr_xy, axis=1) <= r_check)

    # 1. For 3D objects (>= 11 mm tall): check remaining 3D foreground points above tilted tabletop plane
    z_above = pts[:, 2] - plane_z(table_coef, pts[:, :2])
    if snap.height_mm >= 11.0:
        # Guard against gripper/SelfFilter completely occluding the original spot when lifted straight overhead!
        if int(in_spot.sum()) < 45:
            return True, "inconclusive_3d_occluded"
        rem_fg = int((in_spot & (z_above > 0.007) & (z_above < 0.26)).sum())
        thr = max(30, int(0.28 * snap.n_fg_pts))
        if rem_fg <= thr:
            return True, f"cleared_3d(rem={rem_fg}<={thr})"
        return False, f"still_present_3d(rem={rem_fg}>{thr})"

    # 2. For flat objects (< 11 mm tall): inspect ONLY tabletop-level pixels (|z_above| < 18 mm)
    # so a lifted paper hanging right above its original XY is never confused with one still on the desk.
    in_spot_tbl = in_spot & (np.abs(z_above) < 0.018)
    if snap.rgb_mean is None or int(in_spot_tbl.sum()) < 10:
        return True, "inconclusive_flat_occluded"

    d_xy = np.linalg.norm(pts[:, :2] - snap.ctr_xy, axis=1)
    ring = not_arm & (np.abs(z_above) < 0.018) & (d_xy > r_check + 0.015) & (d_xy < r_check + 0.075)
    if int(ring.sum()) < 20:
        return True, "inconclusive_flat_no_ring"

    bg_rgb = np.median(rgb[ring].astype(np.float64), axis=0)
    bg_lum = float(bg_rgb.mean())
    # Compensate for evening / arm-cast illumination drop between pre-pick snapshot and post-lift frame!
    exp_obj_rgb = snap.rgb_mean.copy()
    if snap.bg_rgb_mean is not None:
        prev_bg_lum = float(snap.bg_rgb_mean.mean())
        if prev_bg_lum >= 8.0 and bg_lum >= 4.0:
            gain = float(np.clip(bg_lum / prev_bg_lum, 0.45, 1.40))
            exp_obj_rgb = snap.rgb_mean * gain

    d_before_bg = float(np.linalg.norm(exp_obj_rgb - bg_rgb))
    low_c_thr = min(20.0, max(9.0, 0.42 * bg_lum))
    if d_before_bg <= low_c_thr:
        return True, f"inconclusive_flat_low_contrast(d_bg={d_before_bg:.1f})"

    # Pixel-level foreground color match (robust under dim lighting & arm-cast shadow!)
    spot_rgb = rgb[in_spot_tbl].astype(np.float64)
    d_pix_bg = np.linalg.norm(spot_rgb - bg_rgb, axis=1)
    d_pix_obj = np.minimum(
        np.linalg.norm(spot_rgb - exp_obj_rgb, axis=1),
        np.linalg.norm(spot_rgb - snap.rgb_mean, axis=1),
    )
    pix_bg_floor = min(18.0, max(8.0, 0.36 * bg_lum))
    # A tabletop pixel still belongs to the flat object if it contrasts with bg AND stays closer to expected object color
    still_obj = (d_pix_bg > max(pix_bg_floor, 0.40 * d_before_bg)) & (d_pix_obj < max(36.0, 0.78 * d_before_bg))
    frac_obj = float(still_obj.mean())
    n_still = int(still_obj.sum())
    if frac_obj >= 0.20 and n_still >= 15:
        return False, f"still_present_flat(frac={frac_obj:.2f},n={n_still},d_bg={d_before_bg:.0f})"

    # Anti-slide neighborhood check: if a failed grasp nudged/slid the paper 3-8 cm sideways on the desk,
    # the original `r_check` circle looks empty while the paper's full tabletop footprint is still sitting nearby!
    r_slide = max(0.088, min(0.135, 0.85 * snap.w_wide_m + 0.035))
    in_slide_tbl = not_arm & (np.abs(z_above) < 0.018) & (d_xy <= r_slide)
    if int(in_slide_tbl.sum()) >= 30:
        sl_rgb = rgb[in_slide_tbl].astype(np.float64)
        sl_bg = np.linalg.norm(sl_rgb - bg_rgb, axis=1)
        sl_obj = np.minimum(
            np.linalg.norm(sl_rgb - exp_obj_rgb, axis=1),
            np.linalg.norm(sl_rgb - snap.rgb_mean, axis=1),
        )
        sl_still = (sl_bg > max(pix_bg_floor, 0.40 * d_before_bg)) & (sl_obj < max(36.0, 0.78 * d_before_bg))
        after_slide_vox = _count_xy_voxels(pts[in_slide_tbl][sl_still, :2])
        obj_vox = max(snap.obj_footprint_vox, int(round((snap.w_thin_m * snap.w_wide_m) / (0.005 ** 2))))
        if obj_vox >= 6:
            if snap.pre_slide_vox >= max(6, int(0.5 * obj_vox)):
                # Compare drop against pre-pick neighborhood count (immune to stationary white neighbors!)
                dropped_vox = snap.pre_slide_vox - after_slide_vox
                if dropped_vox < max(4, int(0.45 * min(obj_vox, snap.pre_slide_vox))):
                    return (
                        False,
                        f"slid_on_table(pre_vox={snap.pre_slide_vox},after_vox={after_slide_vox},obj_vox={obj_vox})",
                    )
            elif after_slide_vox >= max(8, int(0.55 * obj_vox)):
                return False, f"slid_on_table(after_vox={after_slide_vox},obj_vox={obj_vox})"

    return True, f"cleared_flat_ok(frac={frac_obj:.2f},d_bg={d_before_bg:.0f})"


def verify_in_hand_or_lifted(
    snap: PickSnapshot,
    obs_lifted: dict,
    table_coef: np.ndarray,
    embodiment: EmbodimentAdapter | None = None,
) -> tuple[bool, str]:
    """Visual-tactile confirmation for fully-closed (w <= 0.45 mm) ultra-thin paper/tissue/film grasps.

    When grasping a 0.1 mm sheet of paper, tissue, or plastic film, the parallel gripper MUST
    close completely (w = 0.1-0.3 mm), which width encoders alone cannot distinguish from empty air.
    Instead of falsely opening & dropping the paper, lift cleanly to `ql` while still closed and
    check whether the original tabletop spot AND its +-9 cm anti-slide neighborhood are now visibly empty.
    """
    emb = embodiment or get_default_embodiment()
    # Hard safety guard: NEVER trust visual verification from a frozen/stale RGB camera stream!
    if bool(obs_lifted.get("color_stale", False)):
        return False, "stale_rgb_frame"
    if (
        snap.color_sig is not None
        and snap.pre_q_deg is not None
        and "color" in obs_lifted
        and "q_deg" in obs_lifted
    ):
        dq = float(
            np.linalg.norm(
                np.asarray(obs_lifted["q_deg"], dtype=np.float64)[: emb.n_dof]
                - np.asarray(snap.pre_q_deg, dtype=np.float64)[: emb.n_dof]
            )
        )
        c_l = obs_lifted["color"]
        sy_sig, sx_sig = max(1, c_l.shape[0] // 16), max(1, c_l.shape[1] // 16)
        if dq >= 3.0 and c_l[::sy_sig, ::sx_sig].tobytes() == snap.color_sig:
            return False, "stale_rgb_frame"

    pre = unproject_obs(obs_lifted)

    # Confirm the original tabletop spot is actually visible inside the lifted camera FOV.
    uv_spot, zz_spot = project_pts(np.array([[snap.ctr_xy[0], snap.ctr_xy[1], snap.local_tz]]), obs_lifted)
    h_img, w_img = obs_lifted["color"].shape[:2] if "color" in obs_lifted else (720, 1280)
    spot_visible = bool(
        zz_spot[0] > 0.08
        and (20 <= uv_spot[0, 0] < w_img - 20)
        and (20 <= uv_spot[0, 1] < h_img - 20)
    )
    if spot_visible:
        cleared, c_reason = verify_object_cleared(
            snap, obs_lifted, table_coef, precomputed=pre, embodiment=emb
        )
        if c_reason.startswith("inconclusive_flat_occluded") or c_reason.startswith("inconclusive_3d_occluded"):
            return False, "visual_spot_occluded"
        # Guard against black-on-black / near-zero-contrast false confirmations when jaws closed completely empty:
        # require meaningful foreground-vs-tabletop color signal (`d_bg >= 40`) for flat RGB confirmation!
        if cleared and c_reason.startswith("cleared_flat_ok") and "d_bg=" in c_reason:
            try:
                d_bg_val = float(c_reason.split("d_bg=")[1].rstrip(")"))
                if d_bg_val < 40.0:
                    return False, f"low_contrast_unconfirmed({c_reason})"
            except Exception:
                pass
        if cleared and not c_reason.startswith("inconclusive"):
            return True, f"visual_lifted_spot_empty({c_reason})"
        return False, f"visual_not_cleared({c_reason})"

    return False, "visual_spot_out_of_fov"

