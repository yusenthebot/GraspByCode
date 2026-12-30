"""Regression tests for D435i RGB-freeze watchdog, anti-slide paper verification, and glance box merging."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.embodiment import ArmSpec, GripperSpec
from pipeline.executor import PickAndPlacePipeline
from pipeline.interactive import PickSnapshot, verify_in_hand_or_lifted, verify_object_cleared
from pipeline.perception import (
    ObjectCluster,
    _complete_flat_mask_on_plane,
    detect_drop_bin,
    detect_white_box,
    merge_white_box,
    set_segmenter,
)
from pipeline.planner import solve_drop_pair


def _make_synthetic_flat_scene(
    card_xy: tuple[float, float] | None,
    neighbor_xy: tuple[float, float] | None = None,
    q_deg: tuple[float, ...] = (0.0, -86.0, 0.0, 121.0, 0.0, 0.0, 70.0),
    cam_pos: tuple[float, float, float] = (0.0, 0.0, 0.45),
    table_z: float = 0.0,
) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Build an exact synthetic tabletop obs + precomputed (pts, uc, vc, rgb) for flat-paper verify tests."""
    xs = np.linspace(-0.55, -0.18, 95)
    ys = np.linspace(-0.08, 0.30, 95)
    gx, gy = np.meshgrid(xs, ys)
    gx = gx.ravel()
    gy = gy.ravel()
    gz = np.full_like(gx, table_z)
    pts = np.stack([gx, gy, gz], axis=1)

    rgb = np.full((len(pts), 3), [32, 34, 36], dtype=np.uint8)
    if card_xy is not None:
        m = (np.abs(gx - card_xy[0]) <= 0.018) & (np.abs(gy - card_xy[1]) <= 0.040)
        rgb[m] = [235, 235, 232]
    if neighbor_xy is not None:
        m2 = (np.abs(gx - neighbor_xy[0]) <= 0.018) & (np.abs(gy - neighbor_xy[1]) <= 0.025)
        rgb[m2] = [230, 230, 228]

    # Top-down pinhole camera looking straight down (-Z) at (-0.36, 0.11, table_z)
    T_cam = np.eye(4, dtype=np.float64)
    T_cam[:3, 0] = [0.0, 1.0, 0.0]
    T_cam[:3, 1] = [1.0, 0.0, 0.0]
    T_cam[:3, 2] = [0.0, 0.0, -1.0]
    T_cam[:3, 3] = [-0.36, 0.11, cam_pos[2]]

    fx, fy, ppx, ppy, W, H = 900.0, 900.0, 640.0, 360.0, 1280, 720
    pc = (pts - T_cam[:3, 3]) @ T_cam[:3, :3]
    uc = np.clip(np.round(pc[:, 0] / pc[:, 2] * fx + ppx).astype(int), 0, W - 1)
    vc = np.clip(np.round(pc[:, 1] / pc[:, 2] * fy + ppy).astype(int), 0, H - 1)

    color = np.full((H, W, 3), 34, dtype=np.uint8)
    color[vc, uc] = rgb
    obs = {
        "color": color,
        "q_deg": np.asarray(q_deg, dtype=np.float64),
        "T_camera": T_cam,
        "color_intrinsics": np.array([fx, fy, ppx, ppy, W, H], dtype=np.float64),
        "color_stale": False,
    }
    return obs, (pts, uc, vc, rgb)


def test_frozen_rgb_watchdog_and_reset():
    print("=== Test 1: D435i Frozen-RGB Watchdog + Auto-Reset ===")
    frozen_img = np.full((720, 1280, 3), 77, dtype=np.uint8)
    live_img = np.full((720, 1280, 3), 123, dtype=np.uint8)

    class MockStaleClient:
        def __init__(self):
            self.resets = []
            self.calls = 0

        def rgbd(self):
            self.calls += 1
            if self.calls == 1:
                return {"color": frozen_img.copy(), "q_deg": np.zeros(7), "color_stale": False}
            if not self.resets:
                # Arm moved 18 deg, but RGB frame is byte-identical (D435i RGB freeze!)
                return {"color": frozen_img.copy(), "q_deg": np.array([18.0, 0, 0, 0, 0, 0, 0]), "color_stale": False}
            return {"color": live_img.copy(), "q_deg": np.array([18.0, 0, 0, 0, 0, 0, 0]), "color_stale": False}

        def reset_camera(self, hardware: bool = False):
            self.resets.append(hardware)
            return {"ok": True}

    cli = MockStaleClient()
    pipe = PickAndPlacePipeline(cli, log_root=ROOT / "logs/test_watchdog", use_rl_bandit=False)
    assert pipe.rescan_every == 1, f"Expected closed-loop rescan_every=1, got {pipe.rescan_every}"
    obs1 = pipe._grab_fresh_rgbd()
    assert int(obs1["color"][0, 0, 0]) == 77
    obs2 = pipe._grab_fresh_rgbd(prev_obs=obs1)
    assert len(cli.resets) == 1, f"Expected automatic camera reset on frozen RGB, got resets={cli.resets}"
    assert int(obs2["color"][0, 0, 0]) == 123
    print("  [PASS] Frozen RGB after arm motion triggered reset_camera() and recovered live frame.")


def test_anti_slide_paper_verification():
    print("=== Test 2: Thin-Paper Anti-Slide & Frozen-Frame Visual Verification ===")
    table_coef = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    obs_pre, pre_pre = _make_synthetic_flat_scene(card_xy=(-0.34, 0.10))
    pts_pre, _, _, rgb_pre = pre_pre
    card_mask = (np.abs(pts_pre[:, 0] + 0.34) <= 0.018) & (np.abs(pts_pre[:, 1] - 0.10) <= 0.040)
    card_pts = pts_pre[card_mask]
    # Count pre-pick slide voxels directly (5 mm grid)
    q_vox = np.floor(card_pts[:, :2] / 0.005).astype(np.int64)
    obj_vox = int(len(np.unique(q_vox, axis=0)))

    snap = PickSnapshot(
        label="card",
        ctr_xy=np.array([-0.34, 0.10]),
        w_thin_m=0.036,
        w_wide_m=0.080,
        height_mm=2.5,
        n_fg_pts=len(card_pts),
        rgb_mean=np.array([235.0, 235.0, 232.0]),
        local_tz=0.0,
        bg_rgb_mean=np.array([32.0, 34.0, 36.0]),
        color_sig=obs_pre["color"][::45, ::80].tobytes(),
        pre_q_deg=obs_pre["q_deg"].copy(),
        pre_slide_vox=obj_vox,
        obj_footprint_vox=obj_vox,
    )

    # Case A: Truly lifted (empty table)
    obs_clear, pre_clear = _make_synthetic_flat_scene(card_xy=None, q_deg=(0, -60, 0, 100, 0, 0, 70))
    ok_a, r_a = verify_object_cleared(snap, obs_clear, table_coef, precomputed=pre_clear)
    assert ok_a, f"Case A should be cleared, got {(ok_a, r_a)}"

    # Case B: Still at original spot
    obs_stay, pre_stay = _make_synthetic_flat_scene(card_xy=(-0.34, 0.10), q_deg=(0, -60, 0, 100, 0, 0, 70))
    ok_b, r_b = verify_object_cleared(snap, obs_stay, table_coef, precomputed=pre_stay)
    assert not ok_b and "still_present_flat" in r_b, f"Case B should fail still_present, got {(ok_b, r_b)}"

    # Case C: Card SLID 6 cm sideways during failed touch-down/close (original r_check is EMPTY, but card is 6 cm away!)
    obs_slid, pre_slid = _make_synthetic_flat_scene(card_xy=(-0.40, 0.10), q_deg=(0, -60, 0, 100, 0, 0, 70))
    ok_c, r_c = verify_object_cleared(snap, obs_slid, table_coef, precomputed=pre_slid)
    assert not ok_c and "slid_on_table" in r_c, f"Case C MUST detect slid paper, got {(ok_c, r_c)}"

    # Case D: Truly lifted while a stationary white neighbor sits 7.5 cm away inside r_slide
    obs_nb_pre, pre_nb_pre = _make_synthetic_flat_scene(card_xy=(-0.34, 0.10), neighbor_xy=(-0.415, 0.10))
    pts_nb, _, _, rgb_nb = pre_nb_pre
    nb_fg = np.linalg.norm(rgb_nb.astype(float) - np.array([32, 34, 36]), axis=1) > 80.0
    in_sl_nb = np.linalg.norm(pts_nb[:, :2] - np.array([-0.34, 0.10]), axis=1) <= 0.103
    snap_nb = PickSnapshot(**{**snap.__dict__, "pre_slide_vox": int(len(np.unique(np.floor(pts_nb[in_sl_nb & nb_fg, :2] / 0.005).astype(int), axis=0)))})
    obs_nb_after, pre_nb_after = _make_synthetic_flat_scene(card_xy=None, neighbor_xy=(-0.415, 0.10), q_deg=(0, -60, 0, 100, 0, 0, 70))
    ok_d, r_d = verify_object_cleared(snap_nb, obs_nb_after, table_coef, precomputed=pre_nb_after)
    assert ok_d, f"Case D should confirm cleared despite white neighbor, got {(ok_d, r_d)}"

    # Case E: Frozen RGB frame during verify_in_hand_or_lifted
    obs_frozen = dict(obs_pre)
    obs_frozen["q_deg"] = np.array([15.0, -60.0, 0.0, 100.0, 0.0, 0.0, 70.0])
    ok_e, r_e = verify_in_hand_or_lifted(snap, obs_frozen, table_coef)
    assert not ok_e and r_e == "stale_rgb_frame", f"Case E must reject frozen RGB, got {(ok_e, r_e)}"

    print(f"  [PASS] Clear={r_a} | Stay={r_b} | Slid={r_c} | NeighborOK={r_d} | Frozen={r_e}")


def test_merge_white_box_glance_sliver_guard():
    print("=== Test 3: Glance Partial-FOV Sliver Never Overwrites Full HOME Drop Box ===")
    home_box = {
        "lo": [-0.59, 0.26, 0.0],
        "hi": [-0.39, 0.44, 0.12],
        "rim_z": 0.12,
        "drop_xy": [-0.49, 0.33],
    }
    glance_sliver = {
        "lo": [-0.57, 0.275, 0.0],
        "hi": [-0.542, 0.44, 0.122],
        "rim_z": 0.122,
        "drop_xy": [-0.52, 0.343],
    }
    merged = merge_white_box(home_box, glance_sliver)
    assert merged["drop_xy"] == home_box["drop_xy"], f"Glance sliver corrupted HOME box: {merged}"

    moved_left_box = {
        "lo": [-0.58, -0.44, 0.0],
        "hi": [-0.40, -0.26, 0.12],
        "rim_z": 0.12,
        "drop_xy": [-0.49, -0.33],
    }
    switched = merge_white_box(home_box, moved_left_box)
    assert switched["drop_xy"] == moved_left_box["drop_xy"], f"Full moved box should switch: {switched}"
    print("  [PASS] Glance sliver preserved HOME box; full moved left-side box switched cleanly.")


def test_cross_embodiment_and_cross_scene_scalability():
    print("=== Test 4: Cross-Embodiment (+X 6-DoF, Left-Side Drop, 640x480 Cam, Ray-Plane Completion) ===")
    # 4a. +X tabletop embodiment (e.g. Franka/UR5/YAM with workspace_x=[+0.20, +0.68]) detects box in +X!
    class _FakePlusXEmb:
        arm = ArmSpec(
            name="plus_x_6dof",
            workspace_x=(0.20, 0.68),
            workspace_y=(-0.40, 0.40),
            home_deg=[0.0, -30.0, 60.0, 0.0, 60.0, 0.0],
            use_home_2d_finger_mask=False,
        )
        gripper = GripperSpec()

    # Build a synthetic +X tabletop + white+blue drop box at x=[0.42, 0.60], y=[-0.38, -0.20]
    gx, gy = np.meshgrid(np.linspace(0.22, 0.66, 60), np.linspace(-0.42, 0.42, 60))
    tbl_pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    tbl_rgb = np.full((len(tbl_pts), 3), [45, 45, 48], dtype=np.uint8)
    bx, by, bz = np.meshgrid(np.linspace(0.42, 0.60, 14), np.linspace(-0.38, -0.20, 14), np.linspace(0.02, 0.12, 8))
    perim = (bx <= 0.435) | (bx >= 0.585) | (by <= -0.365) | (by >= -0.215)
    box_pts = np.stack([bx[perim], by[perim], bz[perim]], axis=1)
    box_rgb = np.where(box_pts[:, 2:3] > 0.068, np.array([[240, 240, 240]]), np.array([[35, 95, 220]])).astype(np.uint8)
    pts_all = np.vstack([tbl_pts, box_pts])
    rgb_all = np.vstack([tbl_rgb, box_rgb])
    wb_px = detect_white_box(pts_all, rgb_all, table_z=0.0, embodiment=_FakePlusXEmb())
    assert wb_px is not None, "Failed to detect drop bin on +X robot workspace!"
    assert 0.44 <= wb_px["drop_xy"][0] <= 0.58 and -0.34 <= wb_px["drop_xy"][1] <= -0.24, f"Bad +X drop_xy: {wb_px}"

    # 4b. NERO left-side drop box (y = -0.33) solves front_facing drop pair cleanly (no +20 deg j1 clamp!)
    qh_l, ql_l = solve_drop_pair([-0.48, -0.33], rim_z=0.12, table_z=0.0, front_facing=True)
    assert qh_l is not None and ql_l is not None and float(np.degrees(qh_l[0])) > 15.0

    # 4c. Non-720p (640x480) camera resolution: normalized _needs_closeup + ray-plane flat completion
    obs_vga = {
        "color": np.full((480, 640, 3), 40, dtype=np.uint8),
        "T_camera": np.array([[0, 1, 0, -0.30], [1, 0, 0, 0.10], [0, 0, -1, 0.45], [0, 0, 0, 1]], dtype=np.float64),
        "color_intrinsics": np.array([500.0, 500.0, 320.0, 240.0, 640.0, 480.0], dtype=np.float64),
    }
    dummy_obj = ObjectCluster(
        label="tag",
        source="sam3_obj",
        pts=np.zeros((10, 3)),
        ctr_xy=np.array([-0.30, 0.10]),
        median_z=0.0,
        top_z=0.03,
        lo=np.array([-0.33, 0.06, 0.0]),
        hi=np.array([-0.27, 0.14, 0.03]),
        height_mm=30.0,
        w_thin_mm=60.0,
        w_wide_mm=80.0,
        thin_xy=np.array([1.0, 0.0]),
        wide_xy=np.array([0.0, 1.0]),
        uv_mean=(40.0, 240.0),  # 6.25% from left border on 640x480!
    )
    assert PickAndPlacePipeline._needs_closeup(dummy_obj, obs=obs_vga), "VGA border object must trigger close-up!"
    # Ray-plane flat mask completion on 640x480 recovering 40x80 mm card
    m_vga = np.zeros((480, 640), dtype=bool)
    m_vga[218:262, 276:364] = True  # ~44x88 px at z=0.45m, f=500 -> ~39.6x79.2 mm!
    comp = _complete_flat_mask_on_plane(m_vga, obs_vga, np.array([0.0, 0.0, 0.0]), stride=1)
    assert comp is not None
    r_pts = comp[0]
    span_x_mm = float((r_pts[:, 0].max() - r_pts[:, 0].min()) * 1000.0)
    span_y_mm = float((r_pts[:, 1].max() - r_pts[:, 1].min()) * 1000.0)
    assert 35.0 <= span_x_mm <= 44.0 and 74.0 <= span_y_mm <= 84.0, f"Bad ray-plane span: {span_x_mm:.1f}x{span_y_mm:.1f}"
    assert not dummy_obj.near_base  # r = 0.316 m >= 0.28 m

    # 4d. Non-white dark brown cardboard drop bin detected via universal `detect_drop_bin(bin_prompt="cardboard box")`
    obs_cb = {
        "color": np.full((480, 640, 3), 45, dtype=np.uint8),
        "depth": np.full((480, 640), 0.45, dtype=np.float32),
        "q_deg": np.array([0.0, -86.0, 0.0, 121.0, 0.0, 0.0, 70.0]),
        "T_camera": np.array([[0, 1, 0, -0.45], [1, 0, 0, 0.28], [0, 0, -1, 0.45], [0, 0, 0, 1]], dtype=np.float64),
        "color_intrinsics": np.array([500.0, 500.0, 320.0, 240.0, 640.0, 480.0], dtype=np.float64),
        "depth_intrinsics": np.array([500.0, 500.0, 320.0, 240.0, 640.0, 480.0], dtype=np.float64),
        "ir_R": np.eye(3),
        "ir_t": np.zeros(3),
    }
    # Place a 18x18x11 cm dark brown cardboard box in depth & RGB right under camera
    obs_cb["depth"][140:340, 220:420] = 0.34  # z_base = 0.45 - 0.34 = 0.11 m above table!
    obs_cb["color"][140:340, 220:420] = np.array([110, 75, 42], dtype=np.uint8)
    cb_mask = np.zeros((480, 640), dtype=np.int32)
    cb_mask[140:340, 220:420] = 1
    set_segmenter(lambda prompt, color: cb_mask if "cardboard" in prompt else np.zeros((480, 640), dtype=np.int32))
    try:
        cb_box = detect_drop_bin(
            np.array([[-0.45, 0.28, 0.0]]),
            np.array([[45, 45, 45]], dtype=np.uint8),
            table_z=0.0,
            obs=obs_cb,
            bin_prompt="cardboard box",
            table_coef=np.array([0.0, 0.0, 0.0]),
        )
    finally:
        set_segmenter(None)
    assert cb_box is not None, "detect_drop_bin failed on dark brown cardboard box!"
    assert -0.52 <= cb_box["drop_xy"][0] <= -0.38 and 0.20 <= cb_box["drop_xy"][1] <= 0.36, f"Bad cardboard bin: {cb_box}"

    print(
        f"  [PASS] +X 6-DoF box={wb_px['drop_xy']} | Left-side NERO j1={np.degrees(qh_l[0]):+.1f}deg | "
        f"640x480 ray-plane={span_x_mm:.1f}x{span_y_mm:.1f}mm | Cardboard bin={cb_box['drop_xy']}"
    )


def test_nametag_obb_and_ibvs_hint_lock():
    print("[Test 5] Nametag OBB edge alignment, IBVS hint-contour lock, & centered flat grasp")
    from pipeline.grasp_strategies import generate_grasp_candidates
    from pipeline.ibvs import ray_plane_contour_pose
    from pipeline.perception import ObjectCluster, _min_area_rect_2d, summarize_cluster

    # 5a. _min_area_rect_2d & summarize_cluster recover exact orientation (<1.5 deg) & center (<1.5 mm)
    # despite heavily skewed internal point density that pulls PCA >10 deg off-axis
    rng = np.random.default_rng(7)
    true_ang = np.radians(28.0)
    ca, sa = np.cos(true_ang), np.sin(true_ang)
    R = np.array([[ca, -sa], [sa, ca]])
    ux = rng.uniform(-0.042, 0.042, 400)
    uy = rng.uniform(-0.019, 0.019, 400)
    # Heavy asymmetric blob in one quadrant to simulate glare / partial occlusion
    bx = rng.uniform(0.010, 0.042, 800)
    by = rng.uniform(-0.019, 0.004, 800)
    corners = np.array([[-0.042, -0.019], [0.042, -0.019], [0.042, 0.019], [-0.042, 0.019]])
    local = np.vstack([np.column_stack([ux, uy]), np.column_stack([bx, by]), corners])
    pts_xy = local @ R.T + np.array([-0.50, -0.10])

    ctr, thin_ax, wide_ax, w_thin_mm, w_wide_mm = _min_area_rect_2d(pts_xy)
    true_wide = np.array([ca, sa])
    ang_err_deg = float(np.degrees(np.arccos(np.clip(abs(np.dot(wide_ax, true_wide)), 0.0, 1.0))))
    assert ang_err_deg < 1.5, f"OBB angle error too high: {ang_err_deg:.2f} deg"
    assert 36.5 <= w_thin_mm <= 39.5 and 81.0 <= w_wide_mm <= 85.5, (
        f"OBB size mismatch: {w_thin_mm:.1f}x{w_wide_mm:.1f} mm"
    )
    assert np.linalg.norm(ctr - np.array([-0.50, -0.10])) < 0.002, f"OBB center offset: {ctr}"

    # Verify summarize_cluster actually activates MAR and does NOT double-shift ctr_xy!
    pts_3d = np.column_stack([pts_xy, rng.uniform(0.0005, 0.0020, len(pts_xy))])
    cl = summarize_cluster(pts_3d, table_z=0.0, label="name tag", source="sam3")
    cl_ang_err = float(np.degrees(np.arccos(np.clip(abs(np.dot(cl.wide_xy, true_wide)), 0.0, 1.0))))
    cl_ctr_err_mm = float(np.linalg.norm(cl.ctr_xy - np.array([-0.50, -0.10])) * 1000.0)
    assert cl_ang_err < 1.5, f"summarize_cluster MAR angle err too high: {cl_ang_err:.2f} deg"
    assert cl_ctr_err_mm < 2.0, f"summarize_cluster MAR center err too high: {cl_ctr_err_mm:.2f} mm"

    # 5b. ray_plane_contour_pose with hint_uv stays locked on target instead of jumping to 3x larger neighbor
    H, W = 480, 640
    mask = np.zeros((H, W), dtype=bool)
    # Target (small spoon-like contour centered at u=300, v=240)
    mask[228:252, 260:340] = True
    # Neighbor (much larger white nametag centered at u=470, v=240)
    mask[190:290, 410:530] = True
    T_cam = np.array([[0, 1, 0, -0.50], [1, 0, 0, 0.0], [0, 0, -1, 0.30], [0, 0, 0, 1]], dtype=np.float64)
    intr = (500.0, 500.0, 320.0, 240.0)
    res = ray_plane_contour_pose(
        mask, intr, T_cam, table_coef=np.array([0.0, 0.0, 0.0]), hint_uv=(302.0, 238.0), max_hint_dist_px=65.0
    )
    assert res is not None, "ray_plane_contour_pose failed to lock onto hinted contour!"
    assert abs(res.u_px - 300.0) < 8.0 and abs(res.v_px - 240.0) < 8.0, (
        f"IBVS jumped to neighbor! got ({res.u_px:.1f}, {res.v_px:.1f})"
    )

    # 5c. Compact flat nametag uses centered flat_antipodal without corner shift; long pen keeps shift
    nt_pts = np.column_stack([
        rng.uniform(-0.5185, -0.4815, 400),
        rng.uniform(-0.0915, -0.0085, 400),
        rng.uniform(0.0005, 0.0020, 400),
    ])
    nametag = summarize_cluster(
        nt_pts, table_z=0.0, label="paper", source="sam3", rgb=np.full((400, 3), 230, dtype=np.uint8)
    )
    nt_strats = [c.strategy for c in generate_grasp_candidates(nametag, table_z=0.0)]
    assert nt_strats[0] == "flat_antipodal", f"Nametag primary strategy wrong: {nt_strats}"
    assert not any("shift" in s for s in nt_strats), f"Compact nametag must not corner-shift: {nt_strats}"

    pen_pts = np.column_stack([
        rng.uniform(-0.506, -0.494, 400),
        rng.uniform(-0.0175, 0.1175, 400),
        rng.uniform(0.001, 0.005, 400),
    ])
    pen = summarize_cluster(
        pen_pts, table_z=0.0, label="pen", source="sam3", rgb=np.full((400, 3), 60, dtype=np.uint8)
    )
    pen_strats = [c.strategy for c in generate_grasp_candidates(pen, table_z=0.0)]
    assert any("flat_antipodal_shift+" in s for s in pen_strats), f"Long pen should retain flat_antipodal_shift+: {pen_strats}"

    print(
        f"  [PASS] OBB err={ang_err_deg:.2f}deg (cluster={cl_ang_err:.2f}deg, ctr_err={cl_ctr_err_mm:.2f}mm, {w_thin_mm:.1f}x{w_wide_mm:.1f}mm) | "
        f"IBVS locked uv=({res.u_px:.1f},{res.v_px:.1f}) | nametag={nt_strats[:2]}"
    )


def test_holistic_accuracy_upgrades():
    print("[Test 6] C-bracket non-hollow guard, bilateral centering, monotonic 16-D bandit, retry diversity & IBVS 3D cloud")
    import tempfile
    from pipeline.geom_primitives import detect_hollow_rim_primitives
    from pipeline.grasp_learner import FEATURE_NAMES, MONOTONIC_MIN_THETA, RealRobotGraspBandit, extract_grasp_features
    from pipeline.grasp_strategies import eval_antipodal_contact_3d, generate_grasp_candidates
    from pipeline.ibvs import segment_closeup_target
    from pipeline.perception import summarize_cluster

    rng = np.random.default_rng(19)

    # 6a. Curved C-shaped metal bracket (31x53x32mm, spans 160 deg arc -> NOT a closed hollow cup!)
    th_arc = rng.uniform(-0.45 * np.pi, 0.45 * np.pi, 500)
    r_arc = rng.uniform(0.017, 0.026, 500)
    c_pts = np.column_stack([
        -0.45 + r_arc * np.cos(th_arc),
        0.08 + 1.3 * r_arc * np.sin(th_arc),
        rng.uniform(0.004, 0.032, 500),
    ])
    c_bracket = summarize_cluster(c_pts, table_z=0.0, label="obj_1", source="sam3_obj")
    assert detect_hollow_rim_primitives(c_bracket, table_z=0.0) == [], (
        "C-shaped rigid bracket MUST NOT false-trigger hollow rim_edge_pinch!"
    )
    cb_cands = generate_grasp_candidates(c_bracket, table_z=0.0)
    assert cb_cands[0].strategy.startswith("rigid_antipodal"), (
        f"C-bracket primary grasp must be rigid_antipodal, got {[c.strategy for c in cb_cands[:3]]}"
    )

    # True 360-deg hollow bottle cap (even with 1/8 sector occluded -> 7/8 sectors, 3 opposite pairs) STILL detects rim!
    th_cap = rng.uniform(0.0, 1.75 * np.pi, 500)
    r_cap = rng.uniform(0.017, 0.020, 500)
    cap_rim = np.column_stack([
        -0.40 + r_cap * np.cos(th_cap),
        0.02 + r_cap * np.sin(th_cap),
        rng.uniform(0.014, 0.018, 500),
    ])
    cap_floor = np.column_stack([
        -0.40 + rng.uniform(-0.010, 0.010, 80),
        0.02 + rng.uniform(-0.010, 0.010, 80),
        rng.uniform(0.001, 0.003, 80),
    ])
    hollow_cap = summarize_cluster(np.vstack([cap_rim, cap_floor]), table_z=0.0, label="cap", source="sam3_obj")
    cap_prims = detect_hollow_rim_primitives(hollow_cap, table_z=0.0)
    assert len(cap_prims) >= 1 and cap_prims[0].kind == "rim_edge", f"True hollow cap missed rim: {cap_prims}"

    # 6b. Bilateral midpoint re-centering eliminates single-finger lateral offset + detects flange at wide pre_open
    bar_pts = np.column_stack([
        rng.uniform(-0.510, -0.490, 350),  # 20 mm thick bar centered at x=-0.500
        rng.uniform(-0.040, 0.040, 350),
        rng.uniform(0.002, 0.025, 350),
    ])
    bar_obj = summarize_cluster(bar_pts, table_z=0.0, label="bar", source="sam3_obj")
    c_bal, w_sl, pad_clr, _ = eval_antipodal_contact_3d(
        bar_obj, np.array([-0.493, 0.0]), np.array([1.0, 0.0, 0.0]), pre_open_m=0.044, table_z=0.0, tip_z_m=0.006
    )
    assert abs(float(c_bal[0]) - (-0.500)) < 0.0015, f"Bilateral centering off: {c_bal[0]:.4f}"
    assert 18.0 <= w_sl <= 21.0 and pad_clr >= 0.9, f"Bad bar eval: w={w_sl:.1f}, clr={pad_clr:.2f}"

    # 6c. Physics-Monotonic Discounted 16-D RL Bandit NEVER flips physics signs under 40 flat failures!
    with tempfile.TemporaryDirectory() as td:
        bandit = RealRobotGraspBandit(state_path=Path(td) / "bandit_v2.json")
        nt_pts = np.column_stack([
            rng.uniform(-0.5185, -0.4815, 400),
            rng.uniform(-0.0915, -0.0085, 400),
            rng.uniform(0.0005, 0.0020, 400),
        ])
        nametag = summarize_cluster(nt_pts, table_z=0.0, label="name tag", source="sam3")
        nt_cands = generate_grasp_candidates(nametag, table_z=0.0)
        c0 = next(c for c in nt_cands if c.strategy == "flat_antipodal")
        c15 = next(c for c in nt_cands if c.strategy == "flat_antipodal_rot+15")
        q_dummy = np.zeros(7)
        a_down = np.array([0.0, 0.0, -1.0])
        phi0 = extract_grasp_features(nametag, c0, a_down, c0.closing, q_dummy, 18.0, table_z=0.0, used_closeup=True)
        phi15 = extract_grasp_features(nametag, c15, a_down, c15.closing, q_dummy, 18.0, table_z=0.0, used_closeup=True)
        assert len(phi0) == len(FEATURE_NAMES) == 16
        # Poison with 40 consecutive flat failures!
        for _ in range(40):
            bandit.update(phi0, -1.0)
        th = bandit.theta
        assert np.all(th >= MONOTONIC_MIN_THETA - 1e-9), "Monotonic lower bound violated!"
        assert th[FEATURE_NAMES.index("narrow_align")] >= 0.14
        assert th[FEATURE_NAMES.index("tip_levelness")] >= 0.14
        assert bandit.score(phi0, explore=False).q_mean > bandit.score(phi15, explore=False).q_mean, (
            "Aligned flat_antipodal MUST outrank rot+15 even after failures!"
        )

    # 6d. Retry strategy diversity + use_touch_down preservation
    cap_retry = generate_grasp_candidates(hollow_cap, table_z=0.0, attempt=1, avoid_strategies={"rim_edge_pinch"})
    assert not cap_retry[0].strategy.startswith("rim_edge_pinch"), (
        f"avoid_strategies failed to demote rim_edge_pinch: {[c.strategy for c in cap_retry[:3]]}"
    )
    nt_retry = generate_grasp_candidates(nametag, table_z=0.0, attempt=1)
    assert nt_retry[0].use_touch_down is True, "Retry lost use_touch_down=True on flat nametag!"

    # 6e. IBVS segment_closeup_target reconstructs FRESH rotated 3D cloud matching 33-deg card orientation!
    H, W = 480, 640
    img = np.full((H, W, 3), 38, dtype=np.uint8)
    T_cam = np.array([[0, 1, 0, -0.50], [1, 0, 0, 0.0], [0, 0, -1, 0.30], [0, 0, 0, 1]], dtype=np.float64)
    intr = np.array([500.0, 500.0, 320.0, 240.0, 640.0, 480.0], dtype=np.float64)
    # Draw crisp white 38x84 mm card rotated by 33 deg in base XY
    ang_c = np.radians(33.0)
    Rc = np.array([[np.cos(ang_c), -np.sin(ang_c)], [np.sin(ang_c), np.cos(ang_c)]])
    yy, xx = np.mgrid[0:H, 0:W]
    # Invert camera projection at z=0: cam_x = (u-320)/500*0.30 = y_world, cam_y = (v-240)/500*0.30 = x_world + 0.50
    xw = -0.50 + (yy - 240.0) / 500.0 * 0.30
    yw = (xx - 320.0) / 500.0 * 0.30
    loc_x = Rc[0, 0] * (xw + 0.50) + Rc[1, 0] * yw
    loc_y = Rc[0, 1] * (xw + 0.50) + Rc[1, 1] * yw
    card_px = (np.abs(loc_x) <= 0.042) & (np.abs(loc_y) <= 0.019)
    img[card_px] = np.array([235, 235, 235], dtype=np.uint8)
    obs_c = {
        "color": img,
        "depth": np.full((H, W), 0.30, dtype=np.float32),
        "T_camera": T_cam,
        "color_intrinsics": intr,
        "depth_intrinsics": intr,
        "ir_R": np.eye(3),
        "ir_t": np.zeros(3),
    }
    # Deliberately give a 0-deg unrotated stale hint!
    stale_pts = np.column_stack([rng.uniform(-0.519, -0.481, 150), rng.uniform(-0.042, 0.042, 150), np.full(150, 0.001)])
    stale_hint = summarize_cluster(stale_pts, table_z=0.0, label="name tag", source="sam3")
    ref_c, pose_c = segment_closeup_target(obs_c, stale_hint, table_coef=np.array([0.0, 0.0, 0.0]), table_z=0.0)
    assert ref_c is not None and pose_c is not None, "segment_closeup_target failed on 33-deg card!"
    true_wide = np.array([np.cos(ang_c), np.sin(ang_c)])
    ibvs_ang_err = float(np.degrees(np.arccos(np.clip(abs(np.dot(ref_c.wide_xy, true_wide)), 0.0, 1.0))))
    assert ibvs_ang_err < 1.5, f"IBVS OBB orientation err too high: {ibvs_ang_err:.2f} deg"
    # Verify ref_c.pts itself was freshly reconstructed along 33 deg (not stale 0-deg pts!)
    ref_re = summarize_cluster(ref_c.pts, table_z=0.0, label="check", source="sam3")
    pts_ang_err = float(np.degrees(np.arccos(np.clip(abs(np.dot(ref_re.wide_xy, true_wide)), 0.0, 1.0))))
    assert pts_ang_err < 1.5, f"IBVS ref.pts was NOT rotated/reconstructed! err={pts_ang_err:.2f} deg"

    print(
        f"  [PASS] C-bracket={cb_cands[0].strategy} | cap_retry={cap_retry[0].strategy} | "
        f"16-D bandit monotonic OK | IBVS 33deg OBB={ibvs_ang_err:.2f}deg, pts={pts_ang_err:.2f}deg"
    )


if __name__ == "__main__":
    test_frozen_rgb_watchdog_and_reset()
    test_anti_slide_paper_verification()
    test_merge_white_box_glance_sliver_guard()
    test_cross_embodiment_and_cross_scene_scalability()
    test_nametag_obb_and_ibvs_hint_lock()
    test_holistic_accuracy_upgrades()
    print("\nALL CLOSED-LOOP, WATCHDOG & SCALABILITY TESTS PASSED (6/6)!")
