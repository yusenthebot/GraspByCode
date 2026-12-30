"""Offline verification for Direction C (Analytical Hover-Plane IBVS) & Direction B (Push-Singulate + Visual Verify)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from pipeline.embodiment import get_default_embodiment  # noqa: E402
from pipeline.ibvs import ray_plane_contour_pose  # noqa: E402
from pipeline.interactive import (  # noqa: E402
    PickSnapshot,
    plan_push_singulate,
    verify_object_cleared,
)
from pipeline.perception import plane_z, summarize_cluster  # noqa: E402


def test_tilted_ray_plane_ibvs():
    print("=== Test 1: Tilted-Plane Analytical Hover-Plane IBVS ===")
    # 2.5 deg tilted tabletop plane: z = 0.043 * x - 0.015 * y + 0.005
    table_coef = np.array([0.043, -0.015, 0.005], dtype=np.float64)
    true_ctr = np.array([-0.36, -0.04], dtype=np.float64)
    yaw_deg = 28.0
    L_m, W_m = 0.086, 0.040  # 86x40 mm flat card

    # Oblique wrist camera hovering ~28 cm above & slightly offset
    p_cam = np.array([-0.31, -0.01, 0.28], dtype=np.float64)
    z_c = np.array([true_ctr[0], true_ctr[1], plane_z(table_coef, true_ctr)]) - p_cam
    z_c /= np.linalg.norm(z_c)
    x_c = np.cross(z_c, np.array([-1.0, 0.0, 0.0]))
    x_c /= np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    T_wc = np.eye(4)
    T_wc[:3, 0], T_wc[:3, 1], T_wc[:3, 2], T_wc[:3, 3] = x_c, y_c, z_c, p_cam
    T_cw = np.linalg.inv(T_wc)

    fx, fy, cx, cy = 910.0, 910.0, 640.0, 360.0
    h_img, w_img = 720, 1280

    # Render exact binary mask of the 3D tilted card in the oblique camera
    yy, xx = np.mgrid[0:h_img, 0:w_img]
    # Fast ray-plane render of card pixels
    rays_c = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1)
    rays_w = rays_c @ T_wc[:3, :3].T
    n_p = np.array([-table_coef[0], -table_coef[1], 1.0])
    s = (table_coef[2] - np.dot(n_p, p_cam)) / (rays_w @ n_p)
    pts_w = p_cam + s[..., None] * rays_w
    dxy = pts_w[..., :2] - true_ctr
    th = np.radians(yaw_deg)
    wide_true = np.array([np.cos(th), np.sin(th)])
    thin_true = np.array([-np.sin(th), np.cos(th)])
    pw = dxy @ wide_true
    pt = dxy @ thin_true
    mask = ((np.abs(pw) <= L_m / 2) & (np.abs(pt) <= W_m / 2)).astype(np.uint8) * 255

    pose = ray_plane_contour_pose(mask, (fx, fy, cx, cy), T_wc, table_coef)
    assert pose is not None, "ray_plane_contour_pose returned None"
    err_mm = float(np.hypot(pose.x_m - true_ctr[0], pose.y_m - true_ctr[1]) * 1000.0)
    ang_err_deg = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(pose.thin_xy, thin_true))), 0.0, 1.0))))
    print(
        f"  Recovered ctr=({pose.x_m:.4f}, {pose.y_m:.4f}) vs true=({true_ctr[0]:.4f}, {true_ctr[1]:.4f}) "
        f"| err={err_mm:.2f}mm, ang_err={ang_err_deg:.2f}deg, dims={pose.w_thin_mm:.1f}x{pose.w_wide_mm:.1f}mm"
    )
    assert err_mm < 1.0, f"Expected < 1.0 mm error on tilted plane, got {err_mm:.2f}mm"
    assert ang_err_deg < 2.0, f"Expected < 2.0 deg yaw error, got {ang_err_deg:.2f}deg"
    assert not pose.touches_border
    print("  [PASS] Analytical tilted-plane IBVS recovers sub-millimeter 3D pose!\n")


def test_push_singulate_avoids_obstacle():
    print("=== Test 2: Clutter Push-to-Singulate Planner ===")
    emb = get_default_embodiment()
    tz = -0.005
    rng = np.random.default_rng(7)
    # Cluster sitting near a synthetic neighbor wall on its +y side (y = +0.06..+0.12)
    obj_pts = np.column_stack([
        rng.uniform(-0.39, -0.33, 400),
        rng.uniform(-0.04, 0.02, 400),
        tz + rng.uniform(0.01, 0.04, 400),
    ])
    wall_pts = np.column_stack([
        rng.uniform(-0.44, -0.30, 500),
        rng.uniform(0.055, 0.14, 500),
        tz + rng.uniform(0.02, 0.12, 500),
    ])
    obj = summarize_cluster(obj_pts, table_z=tz, label="blocked_cluster", source="geo")
    obs = {"q_deg": emb.home_deg, "env": np.vstack([obj_pts, wall_pts])}

    p_plan = plan_push_singulate(obj, obs, table_z=tz, embodiment=emb)
    assert p_plan is not None, "plan_push_singulate failed to find open push stroke"
    print(
        f"  Push plan: dir={p_plan.direction_xy.round(2).tolist()}, stroke={p_plan.stroke_mm:.1f}mm, "
        f"open_score={p_plan.open_score:.2f}"
    )
    # Must NOT push into the +y wall!
    assert p_plan.direction_xy[1] <= 0.2, f"Push pushed INTO +y wall! dir={p_plan.direction_xy}"
    assert len(p_plan.q_start) == emb.n_dof and len(p_plan.q_end) == emb.n_dof
    print("  [PASS] Push-to-Singulate steers cleanly away from obstacle with valid IK!\n")


def test_post_pick_visual_verify():
    print("=== Test 3: Post-Pick Visual Verification (3D + Flat) ===")
    emb = get_default_embodiment()
    table_coef = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    rng = np.random.default_rng(5)

    # Synthetic 3D object at (-0.36, -0.05)
    table_pts = np.column_stack([rng.uniform(-0.50, -0.22, 2000), rng.uniform(-0.20, 0.20, 2000), np.zeros(2000)])
    obj_pts = np.column_stack([rng.uniform(-0.38, -0.34, 250), rng.uniform(-0.07, -0.03, 250), rng.uniform(0.015, 0.045, 250)])
    uv_all = np.zeros(len(table_pts) + len(obj_pts), dtype=int)
    rgb_all = np.full((len(table_pts) + len(obj_pts), 3), 120, dtype=np.uint8)

    snap_3d = PickSnapshot(
        label="cube",
        ctr_xy=np.array([-0.36, -0.05]),
        w_thin_m=0.04,
        w_wide_m=0.04,
        height_mm=45.0,
        n_fg_pts=250,
        rgb_mean=np.array([200.0, 50.0, 50.0]),
        local_tz=0.0,
    )
    obs_stub = {"q_deg": emb.home_deg}

    # Case A: object STILL present -> must return False!
    pre_still = (np.vstack([table_pts, obj_pts]), uv_all, uv_all, rgb_all)
    ok_still, r_still = verify_object_cleared(snap_3d, obs_stub, table_coef, precomputed=pre_still, embodiment=emb)
    print(f"  3D still present -> cleared={ok_still} ({r_still})")
    assert not ok_still

    # Case B: object GONE -> must return True!
    pre_gone = (table_pts, uv_all[: len(table_pts)], uv_all[: len(table_pts)], rgb_all[: len(table_pts)])
    ok_gone, r_gone = verify_object_cleared(snap_3d, obs_stub, table_coef, precomputed=pre_gone, embodiment=emb)
    print(f"  3D removed       -> cleared={ok_gone} ({r_gone})")
    assert ok_gone
    print("  [PASS] Post-pick visual verification accurately distinguishes cleared vs missed objects!\n")


def test_fine_3d_primitives_cap_and_paper():
    print("=== Test 4: Fine 3D Point-Line-Edge Primitives (Bottle Cap Rim + Curled Paper Edge) ===")
    from pipeline.geom_primitives import detect_hollow_rim_primitives, extract_3d_primitives
    from pipeline.grasp_strategies import generate_grasp_candidates
    from pipeline.perception import summarize_cluster

    rng = np.random.default_rng(11)
    tz = 0.0

    # A. Open-top hollow bottle cap (diameter 42 mm, height 15 mm, wall 3 mm, hollow floor at 3 mm)
    th = rng.uniform(0.0, 2.0 * np.pi, 420)
    r_rim = rng.uniform(0.018, 0.021, 420)
    z_rim = rng.uniform(0.008, 0.0155, 420)
    rim_pts = np.column_stack([-0.36 + r_rim * np.cos(th), 0.04 + r_rim * np.sin(th), z_rim])
    r_fl = np.sqrt(rng.uniform(0.0, 1.0, 160)) * 0.015
    th_fl = rng.uniform(0.0, 2.0 * np.pi, 160)
    fl_pts = np.column_stack([-0.36 + r_fl * np.cos(th_fl), 0.04 + r_fl * np.sin(th_fl), rng.uniform(0.002, 0.004, 160)])
    cap_obj = summarize_cluster(np.vstack([rim_pts, fl_pts]), table_z=tz, label="obj_cap", source="sam3")
    cap_obj.local_tz = tz

    rim_prims = detect_hollow_rim_primitives(cap_obj, table_z=tz)
    assert len(rim_prims) >= 1 and rim_prims[0].kind == "rim_edge", f"Failed to detect hollow cap rim! {rim_prims}"
    cap_cands = generate_grasp_candidates(cap_obj, table_z=tz)
    print(f"  Hollow cap top cand: {cap_cands[0].strategy}, eff={cap_cands[0].effort_nm}Nm, open={cap_cands[0].pre_open_m*1000:.0f}mm")
    assert cap_cands[0].strategy.startswith("rim_edge_pinch"), f"Expected rim_edge_pinch first, got {cap_cands[0].strategy}"
    assert cap_cands[0].effort_nm <= 0.90 and cap_cands[0].pre_open_m <= 0.038

    # B. Solid flat-top cylinder of identical outer diameter -> MUST NOT false-trigger hollow rim_edge!
    r_sol = np.sqrt(rng.uniform(0.0, 1.0, 450)) * 0.021
    th_sol = rng.uniform(0.0, 2.0 * np.pi, 450)
    sol_pts = np.column_stack([-0.36 + r_sol * np.cos(th_sol), 0.04 + r_sol * np.sin(th_sol), rng.uniform(0.014, 0.0155, 450)])
    sol_obj = summarize_cluster(sol_pts, table_z=tz, label="obj_solid", source="sam3")
    sol_obj.local_tz = tz
    assert detect_hollow_rim_primitives(sol_obj, table_z=tz) == [], "Solid block falsely triggered hollow rim_edge!"

    # C. Wide paper sheet (95x110 mm) flat at 3 mm with one curled protruding edge sticking up 22 mm!
    px = rng.uniform(-0.42, -0.32, 500)
    py = rng.uniform(-0.10, 0.01, 500)
    pz = np.where(px > -0.34, 0.004 + (px + 0.34) / 0.02 * 0.020, rng.uniform(0.002, 0.004, 500))
    paper_obj = summarize_cluster(np.column_stack([px, py, pz]), table_z=tz, label="obj_paper", source="sam3")
    paper_obj.local_tz = tz
    p_prims = extract_3d_primitives(paper_obj, table_z=tz)
    assert len(p_prims) >= 1 and p_prims[0].kind in ("ridge", "edge", "peak")
    p_cands = generate_grasp_candidates(paper_obj, table_z=tz)
    print(f"  Curled paper top cand: {p_cands[0].strategy}, p_xy={p_cands[0].pg[:2].round(3).tolist()}, eff={p_cands[0].effort_nm}Nm")
    assert p_cands[0].strategy.startswith("ridge_edge_pinch"), f"Expected ridge_edge_pinch first, got {p_cands[0].strategy}"
    assert p_cands[0].pg[0] > -0.36, f"Paper pinch should anchor on curled +x edge (>-0.36), got {p_cands[0].pg[0]:.3f}"
    assert p_cands[0].effort_nm <= 0.95
    print("  [PASS] Bottle cap rim_edge_pinch & curled paper ridge_edge_pinch verified!\n")


if __name__ == "__main__":
    test_tilted_ray_plane_ibvs()
    test_push_singulate_avoids_obstacle()
    test_post_pick_visual_verify()
    test_fine_3d_primitives_cap_and_paper()
    print("ALL FAST IBVS + INTERACTIVE + PRIMITIVE TESTS PASSED (4/4)!")
