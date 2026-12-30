"""Observability, 3D polyhedral visualization, and stage-by-stage diagnostic artifacts.

Separated cleanly from closed-loop execution (`pipeline/executor.py`) so live Web Console
3D overlays, offline audit screenshots (`scan_*_raw.png`, `scan_*_seg.png`, `scan_*_meta.json`),
and post-run RL parameter tuning (`scripts/tune_after_run.py`) stay modular and independently testable.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from pipeline.embodiment import EmbodimentAdapter, get_default_embodiment
from pipeline.geom_primitives import extract_3d_primitives
from pipeline.grasp_learner import RealRobotGraspBandit
from pipeline.grasp_strategies import _find_protruding_peak_and_ridge
from pipeline.perception import ObjectCluster, _wrist_finger_mask_2d, project_pts
from pipeline.planner import GraspPlan, render_pipeline_overlay_jpg, sample_plan_trajectory_3d


def _hull_to_cell_dict(pts_3d: np.ndarray, max_verts: int = 28) -> dict | None:
    """Compute a compact 3D irregular convex polyhedral cell (vertices, faces, edges) from a 3D point cloud."""
    if len(pts_3d) < 8:
        return None
    # Trim 2% extreme depth outliers so stray stereo spikes never stretch the polyhedron
    lo = np.percentile(pts_3d, 2, axis=0)
    hi = np.percentile(pts_3d, 98, axis=0)
    ok = np.all((pts_3d >= lo - 0.004) & (pts_3d <= hi + 0.004), axis=1)
    p = pts_3d[ok] if int(ok.sum()) >= 8 else pts_3d
    # Ensure non-degenerate 3D thickness for flat items (min 3 mm slab so 3D ConvexHull always succeeds)
    z_span = float(p[:, 2].max() - p[:, 2].min())
    if z_span < 0.003:
        p = np.vstack([p, p + np.array([0.0, 0.0, 0.0035])])
    if len(p) > 220:
        p = p[:: max(1, len(p) // 220)]
    try:
        hull = ConvexHull(p)
    except Exception:
        return None
    v_idx = np.unique(hull.simplices.ravel())
    # If hull has too many tiny sliver vertices, downsample via 7 mm voxel grid and refit once
    if len(v_idx) > max_verts:
        keys = np.floor(p[v_idx] / 0.007).astype(np.int64)
        _, keep = np.unique(keys, axis=0, return_index=True)
        p2 = p[v_idx[keep]]
        if len(p2) >= 6:
            try:
                hull = ConvexHull(p2)
                p = p2
                v_idx = np.unique(hull.simplices.ravel())
            except Exception:
                pass
    remap = {int(old): new_i for new_i, old in enumerate(v_idx)}
    verts = p[v_idx].round(4).tolist()
    faces = [[remap[int(a)], remap[int(b)], remap[int(c)]] for a, b, c in hull.simplices]
    edge_set: set[tuple[int, int]] = set()
    for a, b, c in faces:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_set.add((u, v) if u < v else (v, u))
    return {"v": verts, "f": faces, "e": [list(e) for e in sorted(edge_set)]}


def build_object_3d_cells(obj: ObjectCluster) -> list[dict]:
    """Decompose an object's 3D point cloud into 1-4 irregular convex polyhedral cells (hugging concavities & folds)."""
    pts = obj.pts
    if len(pts) < 12:
        return []
    span_mm = max(obj.w_wide_mm, obj.w_thin_mm)
    # Compact items -> 1 crisp 3D polyhedral hull; wide/irregular items -> 2-4 spatial convex sub-cells
    if span_mm >= 115.0 and len(pts) >= 120:
        k = 4
    elif span_mm >= 78.0 and len(pts) >= 80:
        k = 3
    elif (span_mm >= 55.0 or obj.w_wide_mm / max(obj.w_thin_mm, 1.0) >= 1.9) and len(pts) >= 50:
        k = 2
    else:
        k = 1

    if k == 1:
        c = _hull_to_cell_dict(pts)
        return [c] if c is not None else []

    # Fast deterministic farthest-point initialization + 6-step k-means in 3D (zero randomness, ~1 ms)
    sub = pts[:: max(1, len(pts) // 360)]
    centers = [sub[int(np.argmax(np.linalg.norm(sub - sub.mean(axis=0), axis=1)))]]
    for _ in range(k - 1):
        d2 = np.min([np.sum((sub - c) ** 2, axis=1) for c in centers], axis=0)
        centers.append(sub[int(np.argmax(d2))])
    C = np.asarray(centers, dtype=np.float64)
    for _ in range(6):
        d2 = np.sum((sub[:, None, :] - C[None, :, :]) ** 2, axis=2)
        lab = np.argmin(d2, axis=1)
        for j in range(k):
            m = lab == j
            if int(m.sum()) >= 6:
                C[j] = sub[m].mean(axis=0)

    d2_full = np.sum((pts[:, None, :] - C[None, :, :]) ** 2, axis=2)
    lab_full = np.argmin(d2_full, axis=1)
    cells: list[dict] = []
    for j in range(k):
        c_pts = pts[lab_full == j]
        cell = _hull_to_cell_dict(c_pts, max_verts=22)
        if cell is not None:
            cells.append(cell)
    if not cells:
        c = _hull_to_cell_dict(pts)
        if c is not None:
            cells.append(c)
    return cells


# Backward-compatible private alias
_build_object_3d_cells = build_object_3d_cells


def build_held_object_payload(
    obj: ObjectCluster,
    T_gripper: np.ndarray,
    obs: dict | None = None,
    width_mm: float | None = None,
) -> dict:
    """Serialize a grasped object's 3D convex cells in `gripper_base` local frame for live 3D lift/drop rendering."""
    T = np.asarray(T_gripper, dtype=np.float64)
    R = T[:3, :3]
    p = T[:3, 3]
    cells_world = build_object_3d_cells(obj)
    cells_local = []
    for c in cells_world:
        vw = np.asarray(c["v"], dtype=np.float64)
        vl = (vw - p) @ R  # R^T @ (v - p)
        cells_local.append({"v": vl.round(4).tolist(), "f": c["f"], "e": c["e"]})
    ctr_w = np.array([float(obj.ctr_xy[0]), float(obj.ctr_xy[1]), 0.5 * (float(obj.local_tz) + float(obj.top_z))])
    ctr_l = ((ctr_w - p) @ R).round(4).tolist()

    obj_rgb = [190, 232, 208]
    if obs is not None and "color" in obs and len(obj.pts) > 0:
        try:
            col_img = obs["color"]
            h_c, w_c = col_img.shape[:2]
            uv_c, zz_c = project_pts(obj.pts[:: max(1, len(obj.pts) // 120)], obs)
            in_b = (zz_c > 0.06) & (uv_c[:, 0] >= 0) & (uv_c[:, 0] < w_c) & (uv_c[:, 1] >= 0) & (uv_c[:, 1] < h_c)
            if int(in_b.sum()) >= 5:
                med_c = np.median(col_img[uv_c[in_b, 1].astype(int), uv_c[in_b, 0].astype(int)], axis=0)
                obj_rgb = [int(round(float(v))) for v in med_c[:3]]
        except Exception:
            pass
    elif getattr(obj, "rgb", None) is not None and len(obj.rgb) > 0:
        try:
            med_c = np.median(np.asarray(obj.rgb, dtype=np.float64), axis=0)
            if np.all(np.isfinite(med_c)):
                obj_rgb = [int(round(float(np.clip(v, 0, 255)))) for v in med_c[:3]]
        except Exception:
            pass

    return {
        "label": obj.label,
        "rgb": obj_rgb,
        "w_thin_mm": round(float(obj.w_thin_mm), 1),
        "w_wide_mm": round(float(obj.w_wide_mm), 1),
        "height_mm": round(float(obj.height_mm), 1),
        "grip_width_mm": None if width_mm is None else round(float(width_mm), 1),
        "ctr_local": ctr_l,
        "cells_local": cells_local,
    }


def save_scan_diagnostics(
    obs: dict,
    objs: list[ObjectCluster],
    white_box: dict | None,
    diag: dict,
    out_dir: Path,
    tag: str,
    embodiment: EmbodimentAdapter | None = None,
) -> dict:
    """Save raw tabletop RGB + annotated 3D-geometry/segmentation/primitive/rejection overlay + JSON metadata."""
    out_dir.mkdir(parents=True, exist_ok=True)
    color = obs.get("color")
    meta = {
        "tag": tag,
        "n_accepted": len(objs),
        "n_rejected": len(diag.get("rejected", [])),
        "white_box": white_box,
        "params": diag.get("params", {}),
        "accepted": diag.get("accepted", []),
        "rejected": diag.get("rejected", []),
        "q_deg": np.asarray(obs.get("q_deg", []), dtype=np.float64).round(2).tolist(),
    }
    if color is None:
        (out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        return meta

    raw_path = out_dir / f"{tag}_raw.png"
    Image.fromarray(color).save(raw_path)

    im_arr = color.copy()
    h_im, w_im = im_arr.shape[:2]
    emb = embodiment or get_default_embodiment()
    if emb.arm.use_home_2d_finger_mask:
        vg, ug = np.mgrid[0:h_im, 0:w_im]
        fm = _wrist_finger_mask_2d(ug, vg, img_wh=(w_im, h_im), params=diag.get("params"))
        im_arr[fm] = np.clip(im_arr[fm].astype(np.int32) + np.array([70, -25, -25]), 0, 255).astype(np.uint8)
    im = Image.fromarray(im_arr)
    dr = ImageDraw.Draw(im)

    if white_box is not None and "lo" in white_box and "hi" in white_box:
        lo, hi = white_box["lo"], white_box["hi"]
        corners = np.array(
            [
                [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
            ],
            dtype=np.float64,
        )
        uv_b, zz_b = project_pts(corners, obs)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            if zz_b[a] > 0.08 and zz_b[b] > 0.08:
                dr.line([tuple(uv_b[a]), tuple(uv_b[b])], fill=(60, 210, 255), width=2)
        if zz_b[4] > 0.08:
            dr.text((float(uv_b[4, 0]) + 4, max(4, float(uv_b[4, 1]) - 14)), "DROP BOX (EXCL)", fill=(60, 210, 255))

    for rej in diag.get("rejected", []):
        bb = rej.get("bbox_uv")
        if bb and len(bb) == 4 and (bb[2] > bb[0]) and (bb[3] > bb[1]):
            reason = str(rej.get("reason", "?"))
            # Use dim grey for expected out-of-workspace background exclusions so they never look like targets
            is_bg = reason in ("out_of_ws", "drop_box_pad", "border_clipped")
            r_col = (135, 140, 150) if is_bg else (255, 130, 50)
            t_col = (165, 170, 180) if is_bg else (255, 150, 70)
            dr.rectangle(bb, outline=r_col, width=1)
            val_s = f"({rej['val']})" if "val" in rej else ""
            prefix = "IGN" if is_bg else "rej"
            dr.text((bb[0] + 2, max(2, bb[1] - 12)), f"{prefix}:{reason}{val_s}", fill=t_col)

    palette = [(80, 255, 120), (255, 220, 60), (255, 110, 210), (120, 220, 255), (180, 150, 255), (100, 255, 210)]
    prim_summary: list[dict] = []
    for i, o in enumerate(objs):
        col = palette[i % len(palette)]
        for cell in build_object_3d_cells(o):
            verts = np.asarray(cell["v"], dtype=np.float64)
            if len(verts) < 3:
                continue
            uv_v, zz_v = project_pts(verts, obs)
            for e0, e1 in cell["e"]:
                if zz_v[e0] > 0.08 and zz_v[e1] > 0.08:
                    dr.line([tuple(uv_v[e0]), tuple(uv_v[e1])], fill=col, width=1)
        uv_o, zz_o = project_pts(o.pts[:: max(1, len(o.pts) // 250)], obs)
        ok = zz_o > 0.08
        if ok.any():
            u0, v0, u1, v1 = float(uv_o[ok, 0].min()), float(uv_o[ok, 1].min()), float(uv_o[ok, 0].max()), float(uv_o[ok, 1].max())
            dr.rectangle([u0, v0, u1, v1], outline=col, width=2)
            med_h = float((o.median_z - o.local_tz) * 1000.0)
            dr.text(
                (u0 + 2, max(2, v0 - 14)),
                f"{o.label}({o.source}) {o.w_thin_mm:.0f}x{o.w_wide_mm:.0f}x{o.height_mm:.0f}(m{med_h:.0f})",
                fill=col,
            )

        # Draw extracted fine 3D point-line-edge primitives (rim_edge in magenta, ridge/edge in yellow + cyan pinch bar)
        try:
            prims = extract_3d_primitives(o, table_z=o.local_tz, max_primitives=2)
        except Exception:
            prims = []
        if prims:
            prim_summary.append(
                {
                    "label": o.label,
                    "top_primitives": [
                        {
                            "kind": pr.kind,
                            "w_local_mm": round(pr.w_local_mm, 1),
                            "h_peak_mm": round(pr.h_peak_mm, 1),
                            "h_local_mm": round(pr.h_local_mm, 1),
                            "open_score": round(pr.open_score, 2),
                            "score": round(pr.score, 2),
                        }
                        for pr in prims
                    ],
                }
            )
            for pi, pr in enumerate(prims):
                half_t = min(0.016, max(0.008, 0.45 * pr.span_mm / 1000.0))
                half_n = 0.5 * (pr.w_local_mm / 1000.0) + 0.006
                zp = pr.z_local_m
                pts_line = np.array(
                    [
                        [pr.p_xy[0] - half_t * pr.tangent_xy[0], pr.p_xy[1] - half_t * pr.tangent_xy[1], zp],
                        [pr.p_xy[0] + half_t * pr.tangent_xy[0], pr.p_xy[1] + half_t * pr.tangent_xy[1], zp],
                        [pr.p_xy[0] - half_n * pr.normal_xy[0], pr.p_xy[1] - half_n * pr.normal_xy[1], zp],
                        [pr.p_xy[0] + half_n * pr.normal_xy[0], pr.p_xy[1] + half_n * pr.normal_xy[1], zp],
                        [pr.p_xy[0], pr.p_xy[1], zp],
                    ],
                    dtype=np.float64,
                )
                uv_p, zz_p = project_pts(pts_line, obs)
                if np.all(zz_p > 0.08):
                    line_col = (255, 50, 220) if pr.kind == "rim_edge" else (255, 240, 40)
                    dr.line([tuple(uv_p[0]), tuple(uv_p[1])], fill=line_col, width=3 if pi == 0 else 2)
                    dr.line([tuple(uv_p[2]), tuple(uv_p[3])], fill=(0, 255, 255), width=2)
                    cx_p, cy_p = float(uv_p[4, 0]), float(uv_p[4, 1])
                    dr.ellipse([cx_p - 3, cy_p - 3, cx_p + 3, cy_p + 3], fill=line_col)
                    if pi == 0:
                        dr.text((cx_p + 4, cy_p + 2), f"{pr.kind}:{pr.w_local_mm:.0f}mm", fill=line_col)

    seg_path = out_dir / f"{tag}_seg.png"
    im.save(seg_path)
    meta["raw_img"] = str(raw_path.name)
    meta["seg_img"] = str(seg_path.name)
    meta["primitives"] = prim_summary
    (out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def build_pipeline_viz_payload(
    obs: dict,
    all_objs: list[ObjectCluster],
    target_obj: ObjectCluster | None = None,
    plan: GraspPlan | None = None,
    table_coef: np.ndarray | None = None,
    white_box: dict | None = None,
    stage: str = "plan",
    note: str = "",
    bandit: RealRobotGraspBandit | None = None,
    last_reward: float | None = None,
    push_plan=None,
    ibvs_info: dict | None = None,
    embodiment: EmbodimentAdapter | None = None,
) -> dict:
    """Build rich 3D geometric reasoning + 2D overlay payload for the live NERO Web Console."""
    emb = embodiment or get_default_embodiment()
    max_w_mm = emb.gripper.max_rigid_grasp_width_mm
    obj_list = []
    for o in all_objs:
        is_act = target_obj is not None and (
            o is target_obj or float(np.linalg.norm(o.ctr_xy - target_obj.ctr_xy)) < 0.025
        )
        # Sample real median RGB color of the object for realistic 3D digital-twin shading
        obj_rgb = [210, 214, 222]
        if "color" in obs and len(o.pts) > 0:
            try:
                col_img = obs["color"]
                h_c, w_c = col_img.shape[:2]
                uv_c, zz_c = project_pts(o.pts[:: max(1, len(o.pts) // 120)], obs)
                in_b = (zz_c > 0.06) & (uv_c[:, 0] >= 0) & (uv_c[:, 0] < w_c) & (uv_c[:, 1] >= 0) & (uv_c[:, 1] < h_c)
                if int(in_b.sum()) >= 5:
                    med_c = np.median(col_img[uv_c[in_b, 1].astype(int), uv_c[in_b, 0].astype(int)], axis=0)
                    obj_rgb = [int(round(float(v))) for v in med_c[:3]]
            except Exception:
                pass
        entry = {
            "label": o.label,
            "source": o.source,
            "rgb": obj_rgb,
            "ctr_xy": o.ctr_xy.round(4).tolist(),
            "lo": o.lo.round(4).tolist(),
            "hi": o.hi.round(4).tolist(),
            "thin_xy": o.thin_xy.round(4).tolist(),
            "wide_xy": o.wide_xy.round(4).tolist(),
            "w_thin_mm": round(float(o.w_thin_mm), 1),
            "w_wide_mm": round(float(o.w_wide_mm), 1),
            "height_mm": round(float(o.height_mm), 1),
            "local_tz": round(float(o.local_tz), 4),
            "top_z": round(float(o.top_z), 4),
            "active": is_act,
            "cells": build_object_3d_cells(o),
        }
        try:
            top_pr = extract_3d_primitives(o, table_z=o.local_tz, max_primitives=1)
            if top_pr:
                pr0 = top_pr[0]
                entry["primitive"] = {
                    "kind": pr0.kind,
                    "p": [round(float(pr0.p_xy[0]), 4), round(float(pr0.p_xy[1]), 4), round(float(pr0.z_local_m), 4)],
                    "tangent_xy": pr0.tangent_xy.round(3).tolist(),
                    "normal_xy": pr0.normal_xy.round(3).tolist(),
                    "w_local_mm": round(float(pr0.w_local_mm), 1),
                }
        except Exception:
            pass
        if is_act and len(o.pts) > 0:
            step = max(1, len(o.pts) // 180)
            entry["pts"] = o.pts[::step].round(4).tolist()
            try:
                pk_xy, pk_z, _, _, out_3d, w_p = _find_protruding_peak_and_ridge(o, o.local_tz)
                relief_mm = float((pk_z - o.median_z) * 1000.0)
                if (pk_z - o.local_tz) * 1000.0 >= 22.0 and relief_mm >= 11.0:
                    entry["protrusion"] = {
                        "peak": [round(float(pk_xy[0]), 4), round(float(pk_xy[1]), 4), round(float(pk_z), 4)],
                        "relief_mm": round(relief_mm, 1),
                        "w_thin_mm": round(float(w_p), 1),
                        "out_xy": out_3d[:2].round(3).tolist(),
                    }
            except Exception:
                pass
        obj_list.append(entry)

    cands = plan.all_evaluated if plan is not None else []
    traj = sample_plan_trajectory_3d(plan, obs.get("q_deg"), embodiment=emb) if plan is not None else None
    jpg_bytes = render_pipeline_overlay_jpg(obs, all_objs, target_obj=target_obj, plan=plan, candidates_list=cands)

    bandit_info = {}
    if bandit is not None:
        bandit_info = {
            "n_updates": len(bandit.history),
            "rolling_sr": round(bandit.rolling_success_rate(20), 4),
            "last_reward": last_reward
            if last_reward is not None
            else (bandit.history[-1]["reward"] if bandit.history else None),
        }

    # Build human-readable geometric decision summary
    reasoning = ""
    if push_plan is not None and target_obj is not None:
        reasoning = (
            f"Clutter blocked -> Push-to-Singulate '{target_obj.label}' "
            f"{push_plan.stroke_mm:.0f}mm toward open space"
        )
    elif plan is not None and target_obj is not None:
        w_cmp = "≤" if target_obj.w_thin_mm <= max_w_mm else ">"
        n_ok = sum(1 for c in cands if c.get("ok"))
        reasoning = (
            f"w_thin={target_obj.w_thin_mm:.0f}mm {w_cmp} {max_w_mm:.0f}mm jaw · h={target_obj.height_mm:.0f}mm "
            f"→ {plan.candidate.strategy} · {n_ok}/{len(cands)} IK ok · "
            f"gap={plan.min_gap_mm:.1f}mm · Q={plan.q_pred:+.2f} (+{plan.ucb_bonus:.2f} UCB)"
        )
    elif target_obj is not None:
        reasoning = (
            f"Segmented '{target_obj.label}': {target_obj.w_thin_mm:.0f}×{target_obj.w_wide_mm:.0f}×{target_obj.height_mm:.0f}mm"
        )

    slope_deg = None
    tc_list = None
    if table_coef is not None:
        tc = np.asarray(table_coef, dtype=np.float64)
        tc_list = tc.round(5).tolist()
        slope_deg = round(float(np.degrees(np.arctan(np.hypot(tc[0], tc[1])))), 2)

    push_dict = None
    if push_plan is not None:
        push_dict = {
            "p_start": push_plan.p_start.round(4).tolist(),
            "p_end": push_plan.p_end.round(4).tolist(),
            "direction_xy": push_plan.direction_xy.round(3).tolist(),
            "stroke_mm": round(float(push_plan.stroke_mm), 1),
        }

    return {
        "stage": stage,
        "table_coef": tc_list,
        "table_slope_deg": slope_deg,
        "white_box": white_box,
        "gripper_max_open_mm": round(float(emb.gripper.max_open_m * 1000.0), 1),
        "max_rigid_width_mm": round(float(max_w_mm), 1),
        "objects": obj_list,
        "candidates": cands,
        "trajectory": traj,
        "push": push_dict,
        "ibvs": ibvs_info,
        "reasoning": reasoning,
        "bandit": bandit_info,
        "note": note,
        "holding": None,
        "overlay_b64": base64.b64encode(jpg_bytes).decode("ascii"),
    }


__all__ = [
    "_build_object_3d_cells",
    "_hull_to_cell_dict",
    "build_held_object_payload",
    "build_object_3d_cells",
    "build_pipeline_viz_payload",
    "save_scan_diagnostics",
]
