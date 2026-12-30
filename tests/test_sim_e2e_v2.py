"""Closed-loop MuJoCo EGL RGB-D end-to-end verification & refinement suite for Pipeline V2.

Tests ALL 4 real-world capabilities in closed-loop headless MuJoCo simulation (ZERO real arm motion):
  1. Ultra-thin paper full-close (`w=0.14mm, contact=False`) -> Visual-Tactile Confirmation (positive & negative).
  2. Geometry-triggered 2-view 3D point-cloud reconstruction on tall self-occluded objects vs flat cards.
  3. Full multi-object `clear_table` with:
       - Hollow White+Blue Drop Box (must have ZERO false detections even when objects pile inside!)
       - Dynamic mid-run bump (`+22mm, -18mm` shift on neighbor object while arm is running!)
       - Overlapped async background pre-planning + periodic rescan + active 3D reconstruction!
  4. Clutter Push-to-Singulate physically sliding a blocked object into open workspace.
"""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import sys
import tempfile

import numpy as np

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))

from pipeline.embodiment import get_default_embodiment  # noqa: E402
from pipeline.executor import PickAndPlacePipeline  # noqa: E402
from pipeline.interactive import (  # noqa: E402
    execute_push_singulate,
    plan_push_singulate,
    snapshot_object,
    verify_in_hand_or_lifted,
)
from pipeline.perception import (  # noqa: E402
    detect_white_box,
    fit_table_plane,
    segment_tabletop_objects,
    summarize_cluster,
    unproject_obs,
)
from pipeline.planner import plan_pick_and_place, solve_drop_pair  # noqa: E402
from pipeline.recon3d import needs_multiview_recon, reconstruct_object_active  # noqa: E402
from tests.sim_tabletop_harness import SimNeroClient, SimObj  # noqa: E402


def test_scenario_1_thin_paper_full_close():
    print("\n=== Scenario 1: Ultra-Thin Paper Full-Close Visual-Tactile Verification ===")
    paper = SimObj(
        name="paper_sheet",
        shape="box",
        size_m=(0.052, 0.082, 0.002),
        pos=np.array([-0.36, -0.04, 0.0]),
        yaw_rad=0.25,
        rgba=(0.95, 0.95, 0.92, 1.0),
        is_paper_thin=True,
    )
    sim = SimNeroClient([paper], include_drop_box=True)
    obs = sim.rgbd()
    pts, uc, vc, rgb = unproject_obs(obs)
    t_coef, tz = fit_table_plane(pts)
    wbox = detect_white_box(pts, rgb, tz, table_coef=t_coef)
    assert wbox is not None, "Failed to detect white+blue drop box in sim!"

    # Build paper ObjectCluster from bright pixels on dark table (matching SAM3 paper mask)
    bright_p = (rgb[:, 0] > 180) & (pts[:, 1] < 0.12) & (pts[:, 0] > -0.48) & (pts[:, 0] < -0.24)
    p_pts = pts[bright_p]
    assert len(p_pts) >= 40, f"Paper not visible in sim RGB-D ({len(p_pts)} pts)"
    obj_paper = summarize_cluster(p_pts, table_z=tz, label="paper", source="sam3", rgb=rgb[bright_p], uv=(uc[bright_p], vc[bright_p]))
    obj_paper.height_mm = 2.0
    snap = snapshot_object(obj_paper, obs, t_coef)

    # 1a. Positive test: execute_plan MUST accept full-close (w=0.14mm, contact=False) via visual confirmation & drop in bin!
    with tempfile.TemporaryDirectory() as td:
        pipe = PickAndPlacePipeline(sim, log_root=td, use_rl_bandit=False, fast_mode=True)
        dp = solve_drop_pair(wbox["drop_xy"], rim_z=wbox["rim_z"], table_z=tz, obs=obs, embodiment=pipe.emb)
        pl = plan_pick_and_place(obj_paper, obs, table_z=tz, rim_z=wbox["rim_z"], drop_pair=dp, embodiment=pipe.emb)
        assert pl is not None, "Failed to plan grasp on thin paper sheet"
        res = pipe.execute_plan(pl, out_dir=Path(td) / "paper_ok", snap=snap, table_coef=t_coef)
        print(f"  Positive full-close paper pick: ok={res.ok}, w={res.grip_width_mm}mm, in_bin={paper.in_bin}, reason={res.reason}")
        assert res.ok and paper.in_bin, f"Paper full-close grasp should succeed via visual confirmation! {res}"

    # 1b. Negative test: if paper is STILL sitting on the table when arm lifts empty, visual check MUST return False!
    paper2 = SimObj(
        name="paper_still",
        shape="box",
        size_m=(0.052, 0.082, 0.002),
        pos=np.array([-0.36, -0.04, 0.0]),
        yaw_rad=0.25,
        rgba=(0.95, 0.95, 0.92, 1.0),
        is_paper_thin=True,
    )
    sim2 = SimNeroClient([paper2], include_drop_box=True)
    obs2 = sim2.rgbd()
    vis_ok, vis_r = verify_in_hand_or_lifted(snap, obs2, t_coef, embodiment=sim2.emb)
    print(f"  Negative empty-air check (paper still on table): held={vis_ok} ({vis_r})")
    assert not vis_ok, f"Should reject empty air when paper is visibly still on table! ({vis_r})"

    # 1c. Occluded-spot safety test: when close-range depth (like robot's own closed fingers!) blocks
    # the tabletop spot, verify_in_hand_or_lifted MUST safely reject (never false-positive on own fingers!)
    obs_occ = dict(obs2)
    z_occ = obs2["depth"].copy()
    zh, zw = z_occ.shape[:2]
    z_occ[int(zh * 0.50) : int(zh * 0.95), int(zw * 0.30) : int(zw * 0.70)] = 0.14
    obs_occ["depth"] = z_occ
    vis_ok3, vis_r3 = verify_in_hand_or_lifted(snap, obs_occ, t_coef, embodiment=sim2.emb)
    print(f"  Closed-finger occlusion safety check (must reject false positive): held={vis_ok3} ({vis_r3})")
    assert not vis_ok3, f"Must NEVER false-positive on closed-finger depth occlusion! ({vis_r3})"
    print("  [PASS] Scenario 1: Thin-paper full-close visual-tactile confirmation works across all 3 cases!")


def test_scenario_2_multiview_3d_recon():
    print("\n=== Scenario 2: Geometry-Triggered 2-View 3D Point-Cloud Reconstruction ===")
    bottle = SimObj(
        name="tall_bottle",
        shape="cylinder",
        size_m=(0.054, 0.054, 0.095),
        pos=np.array([-0.38, -0.06, 0.0]),
        rgba=(0.15, 0.65, 0.85, 1.0),
    )
    flat_card = SimObj(
        name="flat_card",
        shape="box",
        size_m=(0.036, 0.084, 0.003),
        pos=np.array([-0.34, 0.06, 0.0]),
        rgba=(0.92, 0.80, 0.15, 1.0),
    )
    sim = SimNeroClient([bottle, flat_card], include_drop_box=True)
    obs1 = sim.rgbd()
    pre1 = unproject_obs(obs1)
    pts1, _, _, rgb1 = pre1
    t_coef, tz = fit_table_plane(pts1)
    wbox = detect_white_box(pts1, rgb1, tz, table_coef=t_coef)

    # Pure 3D segmentation (use_sam3_objects=False so test runs purely in sim without live SAM3 dependency!)
    objs = segment_tabletop_objects(obs1, table_z=tz, exclude_box=wbox, precomputed=pre1, use_sam3_objects=False)
    assert len(objs) == 1, f"Expected 1 tall 3D object (zero drop box!), got {len(objs)}: {[o.ctr_xy.round(3) for o in objs]}"
    obj_b = objs[0]

    # Single-view front-face bias check
    err_v1_mm = float(np.linalg.norm(obj_b.ctr_xy - bottle.pos[:2]) * 1000.0)
    dec_b = needs_multiview_recon(obj_b, obs1)
    print(f"  Tall bottle View #1: err={err_v1_mm:.1f}mm, w_thin={obj_b.w_thin_mm:.1f}mm, h={obj_b.height_mm:.1f}mm | recon_trigger={dec_b.needed} ({dec_b.reason})")
    assert dec_b.needed, "Tall occluded bottle MUST trigger multi-view 3D reconstruction!"

    # Active 2nd-view reconstruction
    rr = reconstruct_object_active(sim, obj_b, obs1, table_coef=t_coef, table_z=tz)
    assert rr.ok, f"Active 3D reconstruction failed: {rr.reason}"
    err_v2_mm = float(np.linalg.norm(rr.fused_obj.ctr_xy - bottle.pos[:2]) * 1000.0)
    print(
        f"  Tall bottle Fused 2-View: err={err_v2_mm:.1f}mm (was {err_v1_mm:.1f}mm), "
        f"w_thin={rr.fused_obj.w_thin_mm:.1f}mm (true 54mm), added={rr.added_pts}pts, dt={rr.elapsed_ms:.0f}ms"
    )
    assert err_v2_mm < err_v1_mm or err_v2_mm < 10.0, f"Expected 2-view fusion to improve/bound center error: v1={err_v1_mm:.1f} -> v2={err_v2_mm:.1f}"

    # Verify flat card does NOT trigger active 3D reconstruction
    obj_card_dummy = summarize_cluster(
        np.column_stack([
            np.random.default_rng(1).uniform(-0.36, -0.32, 100),
            np.random.default_rng(2).uniform(0.02, 0.10, 100),
            np.full(100, tz + 0.003),
        ]),
        table_z=tz,
        label="card",
        source="sam3",
    )
    obj_card_dummy.height_mm = 3.0
    dec_c = needs_multiview_recon(obj_card_dummy, obs1)
    print(f"  Flat card recon_trigger={dec_c.needed} ({dec_c.reason})")
    assert not dec_c.needed, "Flat 3 mm card must NOT waste time on active 2-view 3D recon!"
    print("  [PASS] Scenario 2: Geometry-triggered 2-view 3D reconstruction verified!")


def test_scenario_3_dynamic_bump_and_async_clear():
    print("\n=== Scenario 3: Full Closed-Loop Clear + White/Blue Drop-Box Exclusion + Dynamic Mid-Run Bump ===")
    objs_sim = [
        SimObj("red_bar", "box", (0.032, 0.082, 0.030), np.array([-0.36, -0.14, 0.0]), yaw_rad=0.3, rgba=(0.88, 0.22, 0.22, 1.0)),
        SimObj("green_cube", "box", (0.038, 0.044, 0.034), np.array([-0.35, -0.02, 0.0]), yaw_rad=-0.2, rgba=(0.20, 0.80, 0.35, 1.0)),
        SimObj("orange_bar", "box", (0.030, 0.074, 0.028), np.array([-0.42, 0.08, 0.0]), yaw_rad=0.6, rgba=(0.95, 0.55, 0.15, 1.0)),
        SimObj("tall_can", "cylinder", (0.048, 0.048, 0.082), np.array([-0.44, -0.10, 0.0]), rgba=(0.20, 0.55, 0.90, 1.0)),
    ]
    bumped = {"done": False}

    def _on_sim_event(ev: str, client: SimNeroClient):
        # Simulate a real-world dynamic disturbance: RIGHT AFTER the 1st drop, bump `orange_bar` by (+24mm, -18mm)!
        if ev == "open_gripper" and client.stats["n_drops"] == 1 and not bumped["done"]:
            bumped["done"] = True
            client.shift_object("orange_bar", dx=+0.024, dy=-0.018)
            print("  [SIM PERTURBATION] Dynamically bumped 'orange_bar' by (+24mm, -18mm) mid-run!", flush=True)

    sim = SimNeroClient(objs_sim, include_drop_box=True, on_event=_on_sim_event, sim_motion_delay_s=0.05)

    # Disable SAM3 inside unit test so it runs 100% deterministically on headless MuJoCo depth+RGB
    import pipeline.perception as perc_mod
    orig_seg = perc_mod.segment_tabletop_objects

    def _seg_no_sam3(*args, **kwargs):
        kwargs["use_sam3_objects"] = False
        return orig_seg(*args, **kwargs)

    perc_mod.segment_tabletop_objects = _seg_no_sam3
    import pipeline.executor as exec_mod
    exec_mod.segment_tabletop_objects = _seg_no_sam3
    try:
        with tempfile.TemporaryDirectory() as td:
            pipe = PickAndPlacePipeline(
                sim,
                log_root=td,
                use_rl_bandit=False,
                fast_mode=True,
                enable_recon3d=True,
                enable_async_replan=True,
                rescan_every=2,
            )
            results = pipe.clear_table(extra_prompts=(), max_items=10, max_attempts_per_item=2)
    finally:
        perc_mod.segment_tabletop_objects = orig_seg
        exec_mod.segment_tabletop_objects = orig_seg

    in_bin = [o.name for o in objs_sim if o.in_bin]
    missed = [o.name for o in objs_sim if not o.in_bin]
    print(f"  Cleared into drop bin: {len(in_bin)}/{len(objs_sim)} {in_bin} | missed={missed}")
    print(f"  Sim stats: {sim.stats} | total PickResults={len(results)}")
    assert len(in_bin) == len(objs_sim), f"Expected 4/4 objects in drop bin, missed={missed}"
    assert sim.stats["n_drops"] == 4, f"Expected exact 4 drops (0 drop-box picks!), got {sim.stats['n_drops']}"
    assert sim.stats["n_home"] <= 1, f"Expected ZERO mid-run HOME returns (only final verify <=1), got {sim.stats['n_home']}"
    print("  [PASS] Scenario 3: 4/4 cleared (0 mid-run HOME, async preplan + fast glance 37cm stereo fusion + bumped item!), 0 drop-box false picks!")


def test_scenario_5_cluttered_recon_no_neighbor_swallow():
    print("\n=== Scenario 5: Tall Object 2-View 3D Recon Near Close Neighbor (No Swallowing + 3D Cells) ===")
    from pipeline.executor import _build_object_3d_cells

    tall_box = SimObj("tall_box", "box", (0.050, 0.056, 0.090), np.array([-0.38, -0.05, 0.0]), yaw_rad=0.15, rgba=(0.18, 0.62, 0.88, 1.0))
    # Close neighbor sitting ONLY 52 mm center-to-center gap (edge-to-edge ~15 mm!)
    neighbor = SimObj("close_nb", "box", (0.036, 0.036, 0.032), np.array([-0.38, -0.125, 0.0]), rgba=(0.88, 0.25, 0.25, 1.0))
    sim = SimNeroClient([tall_box, neighbor], include_drop_box=True)
    obs1 = sim.rgbd()
    pre1 = unproject_obs(obs1)
    t_coef, tz = fit_table_plane(pre1[0])
    wbox = detect_white_box(pre1[0], pre1[3], tz, table_coef=t_coef)
    objs = segment_tabletop_objects(obs1, table_z=tz, exclude_box=wbox, precomputed=pre1, use_sam3_objects=False)
    obj_tb = min(objs, key=lambda o: float(np.linalg.norm(o.ctr_xy - tall_box.pos[:2])))
    err_v1 = float(np.linalg.norm(obj_tb.ctr_xy - tall_box.pos[:2]) * 1000.0)

    rr = reconstruct_object_active(sim, obj_tb, obs1, table_coef=t_coef, table_z=tz)
    assert rr.ok, f"Cluttered 3D recon failed: {rr.reason}"
    err_v2 = float(np.linalg.norm(rr.fused_obj.ctr_xy - tall_box.pos[:2]) * 1000.0)
    # Check that fused cloud did NOT swallow neighbor at y=-0.125 (max extent in -y must stay > -0.100!)
    y_min = float(rr.fused_obj.pts[:, 1].min())
    cells = _build_object_3d_cells(rr.fused_obj)
    print(
        f"  Cluttered tall box: v1 err={err_v1:.1f}mm -> v2 err={err_v2:.1f}mm | "
        f"dims={rr.fused_obj.w_thin_mm:.1f}x{rr.fused_obj.w_wide_mm:.1f}mm (true 50x56mm) | "
        f"y_min={y_min:.3f}m (neighbor at -0.125m) | 3D polyhedral cells={len(cells)}"
    )
    assert err_v2 < 8.0, f"Expected fused error < 8 mm, got {err_v2:.1f}mm"
    assert y_min > -0.102, f"Fused 3D cloud swallowed close neighbor! y_min={y_min:.3f}m"
    assert len(cells) >= 1 and len(cells[0]["v"]) >= 6, f"Expected valid 3D convex polyhedral cells, got {cells}"
    print("  [PASS] Scenario 5: Connected-3D multi-view recon recovered back wall (<8mm err) without swallowing neighbor!")


def test_scenario_4_push_singulate_sim():
    print("\n=== Scenario 4: Clutter Push-to-Singulate Physical Execution in MuJoCo ===")
    target = SimObj("stuck_cube", "box", (0.042, 0.042, 0.035), np.array([-0.36, -0.02, 0.0]), rgba=(0.9, 0.3, 0.3, 1.0))
    wall = SimObj("tall_wall", "box", (0.14, 0.06, 0.11), np.array([-0.36, 0.075, 0.0]), rgba=(0.5, 0.5, 0.5, 1.0))
    sim = SimNeroClient([target, wall], include_drop_box=False)
    obs = sim.rgbd()
    pts, _, _, _ = unproject_obs(obs)
    t_coef, tz = fit_table_plane(pts)

    # Extract target cluster near (-0.36, -0.02)
    sel = (np.linalg.norm(pts[:, :2] - target.pos[:2], axis=1) < 0.032) & (pts[:, 2] > tz + 0.008)
    obj_t = summarize_cluster(pts[sel], table_z=tz, label="stuck_cube", source="geo")
    p_before = target.pos[:2].copy()

    p_plan = plan_push_singulate(obj_t, obs, table_z=tz, embodiment=sim.emb)
    assert p_plan is not None, "plan_push_singulate failed in MuJoCo scene!"
    rp = execute_push_singulate(sim, p_plan, table_z=tz)
    disp_mm = float(np.linalg.norm(target.pos[:2] - p_before) * 1000.0)
    print(f"  Push result: ok={rp.get('ok')}, dir={p_plan.direction_xy.round(2).tolist()}, object moved {disp_mm:.1f}mm away from wall!")
    assert rp.get("ok") and disp_mm >= 35.0, f"Expected object to slide >= 35mm, moved {disp_mm:.1f}mm"
    print("  [PASS] Scenario 4: Push-to-Singulate physically displaced cluttered object into open space!")


if __name__ == "__main__":
    test_scenario_1_thin_paper_full_close()
    test_scenario_2_multiview_3d_recon()
    test_scenario_3_dynamic_bump_and_async_clear()
    test_scenario_4_push_singulate_sim()
    test_scenario_5_cluttered_recon_no_neighbor_swallow()
    print("\nALL 5 CLOSED-LOOP MUJOCO E2E SCENARIOS PASSED (5/5)!")
