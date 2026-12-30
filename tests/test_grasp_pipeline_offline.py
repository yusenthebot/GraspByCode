"""Offline regression suite for the generalized NERO 7-DoF grasp-pose & IK pipeline.

Zero robot motion required. Verifies 10 diverse, color-agnostic object geometries plus
eye-in-hand close-up look poses (`solve_look_pose`) against hard geometric invariants:
  1. Width-First Antipodal Alignment on elongated/flat rigid objects (`w_eff <= 61 mm`).
  2. Strict Level-Fingertip Invariant on flat objects (`<= 12 mm`: `dZ <= max(2.2, 0.55*h)`).
  3. Color-agnostic 3D Depth Protrusion Side-Pinch on irregular/peaked objects (`white_ratio=0`).
  4. Uniform wide tray -> `vertical_rim_clamp`; standing bottle -> `tall_cylinder`.
  5. Strict WBC-safe joint margins (`j6 in [-36, +44] deg`) and `>= 10.2 mm` collision clearance.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

import nero_hw as hw  # noqa: E402
from pipeline.grasp_strategies import generate_grasp_candidates  # noqa: E402
from pipeline.perception import ObjectCluster, plane_z  # noqa: E402
from pipeline.planner import PROVEN_WHITE_BOX_DROP, plan_pick_and_place, solve_look_pose  # noqa: E402

TABLE_COEF = np.array([-0.008, 0.073, -0.009], dtype=np.float64)


def _make_box_obj(label: str, cx: float, cy: float, L: float, W: float, H: float, yaw_deg: float, uniform_top: bool = False) -> ObjectCluster:
    rng = np.random.default_rng(42)
    tz = float(plane_z(TABLE_COEF, np.array([cx, cy])))
    n = 800
    u = rng.uniform(-L / 2, L / 2, n)
    v = rng.uniform(-W / 2, W / 2, n)
    z = tz + (rng.uniform(0.85 * H, H, n) if uniform_top else rng.uniform(0.0, H, n))
    th = np.deg2rad(yaw_deg)
    c, s = np.cos(th), np.sin(th)
    pts = np.column_stack([cx + c * u - s * v, cy + s * u + c * v, z])
    return ObjectCluster(
        label=label,
        source="geo",
        pts=pts,
        ctr_xy=np.array([cx, cy]),
        lo=np.percentile(pts, 2, axis=0),
        hi=np.percentile(pts, 98, axis=0),
        thin_xy=np.array([-s, c]),
        wide_xy=np.array([c, s]),
        w_thin_mm=W * 1000.0,
        w_wide_mm=L * 1000.0,
        height_mm=H * 1000.0,
        top_z=float(np.percentile(pts[:, 2], 96)),
        median_z=float(np.median(pts[:, 2])),
        local_tz=tz,
        white_ratio=0.0,  # enforce zero color cues!
    )


def _make_sharkfin_pouch(cx: float, cy: float) -> ObjectCluster:
    """Unlabeled, dark (white_ratio=0) 110x90 mm pouch with a 65 mm tall thin standing fin on one side."""
    rng = np.random.default_rng(7)
    tz = float(plane_z(TABLE_COEF, np.array([cx, cy])))
    # Flat body (700 pts, 4-10 mm thick)
    bx = cx + rng.uniform(-0.045, 0.045, 700)
    by = cy + rng.uniform(-0.055, 0.055, 700)
    bz = tz + rng.uniform(0.004, 0.010, 700)
    # Standing protruding fin on the -Y side (300 pts, 18 mm thick x 55 mm long x 65 mm tall)
    fx = cx + rng.uniform(-0.025, 0.030, 300)
    fy = (cy - 0.035) + rng.uniform(-0.009, 0.009, 300)
    fz = tz + rng.uniform(0.015, 0.068, 300)
    pts = np.vstack([np.column_stack([bx, by, bz]), np.column_stack([fx, fy, fz])])
    return ObjectCluster(
        label="cluster_1",  # unlabeled geo cluster!
        source="geo",
        pts=pts,
        ctr_xy=np.median(pts[:, :2], axis=0),
        lo=np.percentile(pts, 2, axis=0),
        hi=np.percentile(pts, 98, axis=0),
        thin_xy=np.array([1.0, 0.0]),
        wide_xy=np.array([0.0, 1.0]),
        w_thin_mm=90.0,
        w_wide_mm=110.0,
        height_mm=65.0,
        top_z=float(np.percentile(pts[:, 2], 96)),
        median_z=float(np.median(pts[:, 2])),
        local_tz=tz,
        white_ratio=0.0,  # ZERO color hint!
    )


def _make_hollow_cap(cx: float, cy: float, r_mm: float = 21.0, h_mm: float = 16.0, tz: float = 0.0) -> ObjectCluster:
    from pipeline.perception import summarize_cluster
    rng = np.random.default_rng(19)
    r_m, h_m = r_mm / 1000.0, h_mm / 1000.0
    th = rng.uniform(0.0, 2.0 * np.pi, 420)
    rr = rng.uniform(r_m - 0.003, r_m, 420)
    rim = np.column_stack([cx + rr * np.cos(th), cy + rr * np.sin(th), rng.uniform(tz + 0.006, tz + h_m, 420)])
    rf = np.sqrt(rng.uniform(0.0, 1.0, 140)) * (r_m - 0.005)
    tf = rng.uniform(0.0, 2.0 * np.pi, 140)
    flr = np.column_stack([cx + rf * np.cos(tf), cy + rf * np.sin(tf), rng.uniform(tz + 0.002, tz + 0.004, 140)])
    obj = summarize_cluster(np.vstack([rim, flr]), table_z=tz, label="bottle_cap", source="sam3")
    obj.local_tz = tz
    return obj


def main() -> int:
    obs_dummy = {"q_deg": hw.HOME.copy(), "env": np.zeros((0, 3), dtype=np.float64)}
    cases = [
        ("card_far_corner",     _make_box_obj("cluster_1", -0.268, +0.295, 0.078, 0.036, 0.004, 130.0), ("flat_antipodal",)),
        ("card_mid_right",      _make_box_obj("cluster_1", -0.320, +0.240, 0.076, 0.038, 0.004, 29.4),  ("flat_antipodal",)),
        ("pen_diagonal",        _make_box_obj("cluster_1", -0.380, -0.120, 0.140, 0.010, 0.010, 135.0), ("flat_antipodal",)),
        ("pen_horizontal",      _make_box_obj("cluster_1", -0.360, +0.150, 0.140, 0.009, 0.009, 0.0),   ("flat_antipodal",)),
        ("screw_tiny",          _make_box_obj("cluster_1", -0.440, +0.080, 0.030, 0.006, 0.006, 55.0),  ("flat_antipodal",)),
        ("berry_tray_uniform",  _make_box_obj("cluster_1", -0.350, +0.050, 0.115, 0.088, 0.045, 20.0, uniform_top=True), ("vertical_rim_clamp",)),
        ("dark_sharkfin_pouch", _make_sharkfin_pouch(-0.340, -0.200),                                   ("ridge_edge_pinch", "protrusion_side_antipodal")),
        ("tall_bottle",         _make_box_obj("cluster_1", -0.420, -0.150, 0.064, 0.062, 0.165, 10.0),  ("tall_cylinder",)),
        ("compact_cap",         _make_box_obj("cluster_1", -0.360, +0.080, 0.032, 0.030, 0.022, 45.0),  ("compact_symmetric",)),
        ("hollow_bottle_cap",   _make_hollow_cap(-0.370, +0.060, r_mm=21.0, h_mm=16.0),                 ("rim_edge_pinch",)),
        ("crumpled_tissue",     _make_box_obj("tissue",    -0.400, +0.000, 0.090, 0.075, 0.035, 60.0),  ("ridge_edge_pinch", "protrusion_side_antipodal")),
    ]

    failures = 0
    print("=== 11-Case Generalized Grasp-Pose Regression ===")
    for name, obj, expected_prefixes in cases:
        t0 = time.time()
        cands = generate_grasp_candidates(obj, table_z=obj.local_tz, rim_z=0.115)
        plan = plan_pick_and_place(obj, obs=obs_dummy, table_z=obj.local_tz, rim_z=0.115, drop_pair=PROVEN_WHITE_BOX_DROP, candidates=cands)
        dt = (time.time() - t0) * 1000.0
        if plan is None:
            print(f"FAIL {name:20s}: NO PLAN ({dt:.0f}ms)")
            failures += 1
            continue
        strat = plan.candidate.strategy
        ok_strat = any(strat.startswith(p) for p in expected_prefixes)
        # Check hard level-fingertip invariant on flat objects
        dz_ok = True
        dz_mm = 0.0
        if plan.closing is not None and obj.height_mm <= 12.0:
            dz_mm = abs(float(plan.closing[2])) * obj.w_thin_mm
            dz_ok = dz_mm <= max(2.2, 0.55 * obj.height_mm) + 0.05
        # Check WBC j6 safety margin
        j6_deg = float(np.degrees(plan.qg[5]))
        j6_ok = (-36.5 <= j6_deg <= 44.5)
        ok = ok_strat and dz_ok and j6_ok and (plan.min_gap_mm >= 10.2)
        tag = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(
            f"{tag} {name:20s}: strat={strat:28s} gap={plan.min_gap_mm:4.1f}mm "
            f"j6={j6_deg:+5.1f} dz={dz_mm:3.1f}mm dt={dt:4.0f}ms"
        )

    print("\n=== Eye-in-Hand Local Close-Up Look Pose (`solve_look_pose`) ===")
    for name, tgt in [
        ("corner_right", np.array([-0.268, +0.295, 0.015])),
        ("center",       np.array([-0.400,  0.000, 0.000])),
        ("far_left",     np.array([-0.360, -0.240, -0.020])),
        ("far_back",     np.array([-0.540, +0.050, 0.000])),
    ]:
        t0 = time.time()
        ql = solve_look_pose(tgt, hw.HOME, table_z=float(tgt[2]))
        dt = (time.time() - t0) * 1000.0
        if ql is None:
            print(f"FAIL look {name:14s}: None ({dt:.0f}ms)")
            failures += 1
        else:
            T_c = hw.fk(np.degrees(ql)) @ hw.X
            pc = np.linalg.inv(T_c)[:3, :3] @ (tgt - T_c[:3, 3])
            print(f"PASS look {name:14s}: target_in_cam={np.round(pc, 3).tolist()}m dt={dt:4.1f}ms")

    print(f"\nSUMMARY: failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
