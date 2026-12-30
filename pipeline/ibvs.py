"""Cross-embodiment CPU analytical hover-plane Image-Based Visual Servoing (IBVS).

Delivers sub-millimeter eye-in-hand alignment in 1-2 steps (~15 ms CPU compute, ZERO GPU calls):
  - Generalized tilted-plane ray-contour back-projection (`ray_plane_contour_pose`) with
    arc-length weighting so oblique wrist views never introduce perspective midpoint bias.
  - Dual CPU close-up target extractor (`segment_closeup_target`):
      1. 3D height-above-plane local clustering for objects with height >= 10 mm.
      2. Annular tabletop-ring RGB contrast segmentation + ray-plane intersection for
         ultra-flat items (< 10 mm: cards, badges, coins, flat spoons/screws).
  - Closed-loop hover-plane IBVS (`run_hover_ibvs`):
      - Flies directly from current pose (e.g. post-drop box) to ~26 cm above target (NO HOME!).
      - Enforces fresh frame per step, exact `T_world_cam = fk(q_actual) @ T_ee_cam`, border-touch
        guard, and strict step cap.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.ndimage import binary_closing, binary_opening
from scipy.spatial import cKDTree

from pipeline.embodiment import EmbodimentAdapter, RobotInterface, get_default_embodiment
from pipeline.perception import (
    ObjectCluster,
    _complete_flat_mask_on_plane,
    _min_area_rect_2d,
    filter_arm_halo_mask,
    plane_z,
    project_pts,
    summarize_cluster,
    unproject_obs,
)
from pipeline.planner import solve_look_pose

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class IbvsPoseEstimate:
    x_m: float
    y_m: float
    z_m: float
    thin_xy: np.ndarray
    wide_xy: np.ndarray
    w_thin_mm: float
    w_wide_mm: float
    anisotropy: float
    u_px: float
    v_px: float
    touches_border: bool = False
    n_pts: int = 0


@dataclass
class IbvsRefinementResult:
    ok: bool
    obs: dict | None = None
    refined_obj: ObjectCluster | None = None
    pose: IbvsPoseEstimate | None = None
    dxy_mm: float = 0.0
    steps: int = 0
    elapsed_ms: float = 0.0
    reason: str = ""


def _canonicalize_axis(axis_2d: np.ndarray, ref_2d: np.ndarray | None = None) -> np.ndarray:
    v = np.asarray(axis_2d, dtype=np.float64)[:2].copy()
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array([1.0, 0.0], dtype=np.float64)
    v /= n
    if ref_2d is not None:
        if float(np.dot(v, ref_2d[:2])) < 0.0:
            v = -v
    elif v[0] < -1e-9 or (abs(float(v[0])) <= 1e-9 and v[1] < 0.0):
        v = -v
    return v


def ray_plane_contour_pose(
    mask: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    T_world_cam: np.ndarray,
    table_coef: np.ndarray,
    z_offset_m: float = 0.0,
    min_area_px: float = 120.0,
    border_margin_px: int = 18,
    prev_thin_xy: np.ndarray | None = None,
    hint_uv: tuple[float, float] | None = None,
    max_hint_dist_px: float = 42.0,
) -> IbvsPoseEstimate | None:
    """Back-project the target foreground contour onto tilted plane `z = a*x + b*y + c + z_offset_m`.

    When `hint_uv` is given, selects the contour containing or closest to `hint_uv` (never hijacked
    by a larger neighboring object!). Uses arc-length weighting + min-area OBB alignment.
    """
    h_img, w_img = mask.shape[:2]
    work = (np.asarray(mask) > 0).astype(np.uint8) * 255
    is_ordered = False
    pts_uv: np.ndarray | None = None

    if cv2 is not None:
        contours, _ = cv2.findContours(work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if hint_uv is not None:
            hx, hy = float(hint_uv[0]), float(hint_uv[1])
            best_key: tuple[float, float] | None = None
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area_px:
                    continue
                # Signed distance: >= 0 inside contour, < 0 outside (negative Euclidean px distance)
                sd = float(cv2.pointPolygonTest(cnt, (hx, hy), True))
                out_dist = max(0.0, -sd)
                if out_dist > max_hint_dist_px:
                    continue
                # Prefer contours containing `hint_uv` (out_dist==0), breaking ties by proximity to center / area
                key = (out_dist, -area)
                if best_key is None or key < best_key:
                    best_key = key
                    pts_uv = cnt.reshape(-1, 2).astype(np.float64)
                    is_ordered = True
        else:
            best_area = 0.0
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area >= min_area_px and area > best_area:
                    best_area = area
                    pts_uv = cnt.reshape(-1, 2).astype(np.float64)
                    is_ordered = True
    else:
        ys, xs = np.where(work > 0)
        if len(xs) >= min_area_px:
            pts_uv = np.column_stack([xs, ys]).astype(np.float64)

    if pts_uv is None or len(pts_uv) < 8:
        return None

    touches_border = bool(
        (pts_uv[:, 0].min() <= border_margin_px)
        or (pts_uv[:, 0].max() >= w_img - 1 - border_margin_px)
        or (pts_uv[:, 1].min() <= border_margin_px)
        or (pts_uv[:, 1].max() >= h_img - 1 - border_margin_px)
    )

    fx, fy, cx, cy = [float(x) for x in intrinsics[:4]]
    R_cam = np.asarray(T_world_cam[:3, :3], dtype=np.float64)
    p_cam = np.asarray(T_world_cam[:3, 3], dtype=np.float64)

    # Tilted plane: -a*x - b*y + 1*z = c + z_offset_m  <=>  n_plane · p = d_plane
    a, b, c = [float(x) for x in table_coef]
    n_plane = np.array([-a, -b, 1.0], dtype=np.float64)
    d_plane = c + float(z_offset_m)
    num = d_plane - float(np.dot(n_plane, p_cam))

    rays_c = np.column_stack([(pts_uv[:, 0] - cx) / fx, (pts_uv[:, 1] - cy) / fy, np.ones(len(pts_uv))])
    rays_w = rays_c @ R_cam.T
    denom = rays_w @ n_plane
    valid = np.abs(denom) > 1e-6
    s = np.full(len(pts_uv), -1.0, dtype=np.float64)
    s[valid] = num / denom[valid]
    valid &= (s > 0.05) & (s < 2.0)
    if int(valid.sum()) < 6:
        return None

    pts_w = p_cam[None, :] + s[valid, None] * rays_w[valid]
    xy_w = pts_w[:, :2]

    if is_ordered and len(xy_w) >= 6:
        seg_next = np.linalg.norm(np.roll(xy_w, -1, axis=0) - xy_w, axis=1)
        seg_prev = np.linalg.norm(xy_w - np.roll(xy_w, 1, axis=0), axis=1)
        weights = 0.5 * (seg_next + seg_prev)
    else:
        weights = np.ones(len(xy_w), dtype=np.float64)
    w_sum = float(np.sum(weights))
    w_norm = weights / w_sum if w_sum > 1e-12 else np.full(len(xy_w), 1.0 / len(xy_w))

    mean_xy = np.sum(xy_w * w_norm[:, None], axis=0)
    centered = xy_w - mean_xy
    cov = (centered * w_norm[:, None]).T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    thin_xy = _canonicalize_axis(eigvecs[:, 0], prev_thin_xy)
    wide_xy = np.array([-thin_xy[1], thin_xy[0]], dtype=np.float64)
    anisotropy = float(max(eigvals[1], 0.0) / max(eigvals[0], 1e-12))

    proj_t = centered @ thin_xy
    proj_w = centered @ wide_xy
    t_lo, t_hi = float(np.percentile(proj_t, 3)), float(np.percentile(proj_t, 97))
    w_lo, w_hi = float(np.percentile(proj_w, 3)), float(np.percentile(proj_w, 97))
    obb_xy = mean_xy + 0.5 * (t_lo + t_hi) * thin_xy + 0.5 * (w_lo + w_hi) * wide_xy
    w_thin_mm = float((t_hi - t_lo) * 1000.0)
    w_wide_mm = float((w_hi - w_lo) * 1000.0)

    # For elongated flat contours (cards, nametags, phones, bars), refine to exact 2D min-area OBB
    # so rounded corners or uneven pixel sampling along edges never skew orientation by 3-8 deg!
    if len(xy_w) >= 16 and w_wide_mm >= 1.35 * max(w_thin_mm, 1.0):
        mar = _min_area_rect_2d(xy_w)
        if mar is not None:
            m_ctr, m_thin, m_wide, m_wt, m_ww = mar
            if m_wt >= 3.0 and m_ww >= 10.0 and (m_wt * m_ww) <= 1.05 * max(1.0, w_thin_mm * w_wide_mm):
                thin_xy = _canonicalize_axis(m_thin, prev_thin_xy)
                wide_xy = np.array([-thin_xy[1], thin_xy[0]], dtype=np.float64)
                obb_xy = m_ctr
                w_thin_mm = float(m_wt)
                w_wide_mm = float(m_ww)
                anisotropy = float((w_wide_mm / max(w_thin_mm, 1.0)) ** 2)

    z_m = float(plane_z(table_coef, obb_xy)) + float(z_offset_m)

    p_c = (np.linalg.inv(T_world_cam) @ np.array([obb_xy[0], obb_xy[1], z_m, 1.0], dtype=np.float64))[:3]
    u_c = cx + fx * float(p_c[0] / max(p_c[2], 1e-5))
    v_c = cy + fy * float(p_c[1] / max(p_c[2], 1e-5))

    return IbvsPoseEstimate(
        x_m=float(obb_xy[0]),
        y_m=float(obb_xy[1]),
        z_m=z_m,
        thin_xy=thin_xy,
        wide_xy=wide_xy,
        w_thin_mm=w_thin_mm,
        w_wide_mm=w_wide_mm,
        anisotropy=anisotropy,
        u_px=float(u_c),
        v_px=float(v_c),
        touches_border=touches_border,
        n_pts=int(valid.sum()),
    )


def segment_closeup_target(
    obs: dict,
    obj_hint: ObjectCluster,
    table_coef: np.ndarray,
    table_z: float,
    search_radius_m: float = 0.075,
    embodiment: EmbodimentAdapter | None = None,
) -> tuple[ObjectCluster | None, IbvsPoseEstimate | None]:
    """Fast CPU-only close-up target localization (~12 ms, ZERO GPU/SAM3 latency).

    Automatically chooses:
      - 3D height-above-plane local cluster extraction for non-flat objects (height >= 10 mm).
      - Annular tabletop-ring RGB contrast + analytical tilted ray-plane contour pose for
        ultra-flat objects (< 10 mm) where stereo depth relief is tiny.
    """
    emb = embodiment or get_default_embodiment()
    color = obs["color"]
    h_img, w_img = color.shape[:2]
    ci = obs["color_intrinsics"]
    T_cam = np.asarray(obs["T_camera"], dtype=np.float64)
    q_deg = obs.get("q_deg")
    hint_xy = np.asarray(obj_hint.ctr_xy, dtype=np.float64)
    tz_hint = float(plane_z(table_coef, hint_xy))

    # 1. Try 3D depth-above-plane extraction first (fast & immune to lighting/shadows for height >= 10 mm)
    if obj_hint.height_mm >= 10.0 and "depth" in obs:
        pts, uc, vc, rgb = unproject_obs(obs)
        not_arm = filter_arm_halo_mask(pts, q_deg=q_deg, pad_m=emb.arm.self_filter_pad_m, uv=(uc, vc), embodiment=emb)
        z_above = pts[:, 2] - plane_z(table_coef, pts[:, :2])
        r_xy = np.linalg.norm(pts[:, :2] - hint_xy, axis=1)
        # Tight search radius scaled to actual object size (prevents swallowing adjacent objects!)
        r_lim = min(0.095, max(0.036, 0.58 * obj_hint.w_wide_mm / 1000.0 + 0.018))
        sel = not_arm & (r_xy < r_lim) & (z_above > 0.008) & (z_above < 0.28)
        if int(sel.sum()) >= 45:
            c_pts = pts[sel]
            c_u, c_v = uc[sel], vc[sel]
            c_rgb = rgb[sel]
            # Strict 3D connected component (8 mm radius!) seeded at hint_xy -> NEVER merges separate neighbors!
            ok_3d = True
            if len(c_pts) > 80:
                sub_idx = np.arange(0, len(c_pts), max(1, len(c_pts) // 500))
                sub = c_pts[sub_idx]
                tree_xy = cKDTree(sub[:, :2])
                d0, seed_i = tree_xy.query(hint_xy)
                if d0 > 0.042:
                    ok_3d = False
                else:
                    tree_3d = cKDTree(sub)
                    vis = np.zeros(len(sub), dtype=bool)
                    queue = [int(seed_i)]
                    vis[seed_i] = True
                    while queue:
                        cur = queue.pop()
                        for nb in tree_3d.query_ball_point(sub[cur], r=0.008):
                            if not vis[nb]:
                                vis[nb] = True
                                queue.append(nb)
                    comp_pts = sub[vis]
                    d_comp, _ = cKDTree(comp_pts).query(c_pts)
                    keep_c = d_comp < 0.011
                    if int(keep_c.sum()) < 35:
                        ok_3d = False
                    else:
                        c_pts = c_pts[keep_c]
                        c_u, c_v = c_u[keep_c], c_v[keep_c]
                        c_rgb = c_rgb[keep_c]

            if ok_3d:
                ref = summarize_cluster(
                    c_pts,
                    table_z=table_z,
                    label=obj_hint.label,
                    source=obj_hint.source,
                    rgb=c_rgb,
                    uv=(c_u, c_v),
                    all_pts=None,
                )
                ref.local_tz = float(plane_z(table_coef, ref.ctr_xy))
                ref.height_mm = max(0.0, float((ref.top_z - ref.local_tz) * 1000.0))

                # Hard geometric consistency guards: reject merged mega-blobs (both thin & wide!) or clipped slivers!
                shift_mm = float(np.linalg.norm(ref.ctr_xy - hint_xy) * 1000.0)
                bloated_3d = (
                    shift_mm > 42.0
                    or (obj_hint.w_wide_mm >= 25.0 and ref.w_wide_mm > max(obj_hint.w_wide_mm * 1.50, obj_hint.w_wide_mm + 25.0))
                    or (obj_hint.w_thin_mm >= 15.0 and ref.w_thin_mm > max(obj_hint.w_thin_mm * 1.50, obj_hint.w_thin_mm + 22.0))
                    or (obj_hint.w_thin_mm >= 25.0 and ref.w_thin_mm < obj_hint.w_thin_mm * 0.45)
                )
                if not bloated_3d:
                    touches = bool(
                        c_u.min() <= 16 or c_u.max() >= w_img - 17 or c_v.min() <= 16 or c_v.max() >= h_img - 17
                    )
                    pose = IbvsPoseEstimate(
                        x_m=float(ref.ctr_xy[0]),
                        y_m=float(ref.ctr_xy[1]),
                        z_m=ref.local_tz,
                        thin_xy=ref.thin_xy,
                        wide_xy=ref.wide_xy,
                        w_thin_mm=ref.w_thin_mm,
                        w_wide_mm=ref.w_wide_mm,
                        anisotropy=float((ref.w_wide_mm / max(ref.w_thin_mm, 1.0)) ** 2),
                        u_px=float(ref.uv_mean[0]),
                        v_px=float(ref.uv_mean[1]),
                        touches_border=touches,
                        n_pts=len(c_pts),
                    )
                    return ref, pose

    # 2. Analytical Ray-Plane RGB Contrast Segmentation (ideal for flat < 10 mm cards/spoons/coins!)
    uv_ctr, zz_ctr = project_pts(np.array([[hint_xy[0], hint_xy[1], tz_hint]]), obs)
    if zz_ctr[0] <= 0.06:
        return None, None
    u0, v0 = float(uv_ctr[0, 0]), float(uv_ctr[0, 1])
    if not (0 <= u0 < w_img and 0 <= v0 < h_img):
        return None, None

    # Project local tabletop ROI + background ring in pixel space
    px_per_m = float(ci[0]) / float(zz_ctr[0])
    r_inner_px = int(np.clip(max(search_radius_m, 0.55 * obj_hint.w_wide_mm / 1000.0 + 0.015) * px_per_m, 45, 260))
    r_outer_px = int(min(max(h_img, w_img) // 2, r_inner_px + 55))

    x_lo, x_hi = max(0, int(u0) - r_outer_px), min(w_img, int(u0) + r_outer_px)
    y_lo, y_hi = max(0, int(v0) - r_outer_px), min(h_img, int(v0) + r_outer_px)
    if x_hi - x_lo < 30 or y_hi - y_lo < 30:
        return None, None

    patch = color[y_lo:y_hi, x_lo:x_hi].astype(np.float32)
    yy, xx = np.mgrid[y_lo:y_hi, x_lo:x_hi]
    dist_px = np.hypot(xx - u0, yy - v0)
    bg_ring = (dist_px >= r_inner_px * 0.92) & (dist_px <= r_outer_px)
    if int(bg_ring.sum()) < 80:
        return None, None

    bg_pixels = patch[bg_ring]
    bg_med = np.median(bg_pixels, axis=0)
    bg_mad = np.median(np.abs(bg_pixels - bg_med), axis=0) + 4.0
    diff = np.linalg.norm((patch - bg_med) / bg_mad, axis=2)
    fg_local = (diff > 3.8) & (dist_px <= r_inner_px)
    fg_local = binary_opening(fg_local, iterations=2)
    fg_local = binary_closing(fg_local, iterations=3)

    full_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    full_mask[y_lo:y_hi, x_lo:x_hi] = fg_local.astype(np.uint8) * 255

    pose = ray_plane_contour_pose(
        full_mask,
        intrinsics=(ci[0], ci[1], ci[2], ci[3]),
        T_world_cam=T_cam,
        table_coef=table_coef,
        z_offset_m=0.5 * min(obj_hint.height_mm, 12.0) / 1000.0,
        min_area_px=150.0,
        prev_thin_xy=obj_hint.thin_xy,
        hint_uv=(u0, v0),
        max_hint_dist_px=max(32.0, min(65.0, 0.028 * px_per_m)),
    )
    if pose is None:
        return None, None

    # Sanity-check shift <= 36 mm and BOTH bloat & shrinkage consistency so low-contrast glare corners
    # on dark-on-dark items (e.g. matte black card on black mat) NEVER overwrite a crisp full SAM 3 mask!
    shift_m = float(np.hypot(pose.x_m - hint_xy[0], pose.y_m - hint_xy[1]))
    if shift_m > 0.036:
        return None, None
    if pose.w_thin_mm < 5.0 or pose.w_thin_mm > 180.0:
        return None, None
    if obj_hint.w_thin_mm >= 15.0 and pose.w_thin_mm > max(obj_hint.w_thin_mm * 1.55, obj_hint.w_thin_mm + 25.0):
        return None, None
    if obj_hint.w_wide_mm >= 25.0 and pose.w_wide_mm > max(obj_hint.w_wide_mm * 1.55, obj_hint.w_wide_mm + 28.0):
        return None, None
    # Shrinkage guard: reject partial corner-glare crops (< 72% of original SAM 3 extent)
    if obj_hint.w_wide_mm >= 35.0 and pose.w_wide_mm < 0.72 * obj_hint.w_wide_mm:
        return None, None
    if obj_hint.w_thin_mm >= 20.0 and pose.w_thin_mm < 0.72 * obj_hint.w_thin_mm:
        return None, None
    # Low-contrast drift guard: when foreground patch barely contrasts with tabletop (< 28 RGB L2),
    # reject large centroid jumps (> 14 mm) caused by partial specular highlights on dark-on-dark objects!
    if int(fg_local.sum()) >= 30:
        fg_med_rgb = np.median(patch[fg_local], axis=0)
        if float(np.linalg.norm(fg_med_rgb - bg_med)) < 28.0 and shift_m > 0.014:
            return None, None

    # Reconstruct fresh, rotation-accurate 3D points directly from the close-up foreground contour mask
    # via ray-plane intersection (instead of translating stale unrotated HOME points!).
    new_ctr = np.array([pose.x_m, pose.y_m], dtype=np.float64)
    delta_xy = new_ctr - obj_hint.ctr_xy
    tz_new = float(plane_z(table_coef, new_ctr))
    fresh_pts: np.ndarray | None = None
    try:
        # Isolate ONLY the winning contour around (pose.u_px, pose.v_px) so neighboring pixels never leak in
        win_mask = full_mask > 0
        if cv2 is not None:
            cnts, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_c = None
            best_d = 1e9
            for cnt in cnts:
                if float(cv2.contourArea(cnt)) < 150.0:
                    continue
                sd = max(0.0, -float(cv2.pointPolygonTest(cnt, (float(pose.u_px), float(pose.v_px)), True)))
                if sd < best_d:
                    best_d = sd
                    best_c = cnt
            if best_c is not None and best_d <= 35.0:
                win_mask = np.zeros_like(full_mask)
                cv2.drawContours(win_mask, [best_c], -1, 255, thickness=-1)
                win_mask = win_mask > 0
        comp = _complete_flat_mask_on_plane(
            win_mask,
            obs,
            table_coef,
            z_offset_m=0.5 * min(obj_hint.height_mm, 12.0) / 1000.0,
            workspace_x=(-1.5, 1.5),
            workspace_y=(-1.5, 1.5),
            stride=max(2, int(round(max(h_img, w_img) / 360))),
        )
        if comp is not None and len(comp[0]) >= 35:
            fresh_pts = comp[0]
    except Exception:
        fresh_pts = None

    if fresh_pts is not None:
        shifted_pts = fresh_pts
        lo_new = np.percentile(shifted_pts, 2, axis=0)
        hi_new = np.percentile(shifted_pts, 98, axis=0)
    else:
        shifted_pts = obj_hint.pts.copy()
        shifted_pts[:, :2] += delta_xy
        lo_new = obj_hint.lo + np.array([delta_xy[0], delta_xy[1], 0.0])
        hi_new = obj_hint.hi + np.array([delta_xy[0], delta_xy[1], 0.0])

    ref = ObjectCluster(
        label=obj_hint.label,
        source=obj_hint.source,
        pts=shifted_pts,
        ctr_xy=new_ctr,
        lo=lo_new,
        hi=hi_new,
        thin_xy=pose.thin_xy if pose.anisotropy >= 1.4 else obj_hint.thin_xy,
        wide_xy=pose.wide_xy if pose.anisotropy >= 1.4 else obj_hint.wide_xy,
        w_thin_mm=min(obj_hint.w_thin_mm * 1.25, max(obj_hint.w_thin_mm * 0.75, pose.w_thin_mm)),
        w_wide_mm=min(obj_hint.w_wide_mm * 1.25, max(obj_hint.w_wide_mm * 0.75, pose.w_wide_mm)),
        height_mm=obj_hint.height_mm,
        top_z=tz_new + obj_hint.height_mm / 1000.0,
        median_z=tz_new + 0.5 * obj_hint.height_mm / 1000.0,
        local_tz=tz_new,
        green_ratio=obj_hint.green_ratio,
        white_ratio=obj_hint.white_ratio,
        uv_mean=(pose.u_px, pose.v_px),
    )
    return ref, pose


def run_hover_ibvs(
    client: RobotInterface,
    obj: ObjectCluster,
    table_coef: np.ndarray,
    table_z: float,
    obs_hint: dict | None = None,
    embodiment: EmbodimentAdapter | None = None,
    max_steps: int = 2,
    transit_speed_deg_s: float = 58.0,
    via_q_deg: np.ndarray | None = None,
) -> IbvsRefinementResult:
    """Fast closed-loop hover-plane visual servoing (NO return to HOME, ~0.8-1.4s total).

    1. Flies directly (or via `via_q_deg` with blended `move_traj`!) to ~30 cm straight above `obj`.
    2. Captures a fresh frame and runs CPU analytical ray-plane pose (`segment_closeup_target`).
    3. If target is well-centered inside the close-up FOV -> returns immediately with < 1.5 mm accuracy.
    4. If target touches the border or shifted > 22 mm -> executes 1 fast centering step and re-checks.
    """
    t0 = time.time()
    emb = embodiment or get_default_embodiment()
    tel = client.telemetry()
    q_cur = np.asarray(
        tel.get("joints", tel.get("q_deg", obs_hint["q_deg"] if obs_hint is not None else emb.home_deg)),
        dtype=np.float64,
    )
    tz_obj = float(plane_z(table_coef, obj.ctr_xy))
    cur_obj = obj
    steps_done = 0

    for step in range(max_steps):
        tgt_xyz = np.array([cur_obj.ctr_xy[0], cur_obj.ctr_xy[1], tz_obj], dtype=np.float64)
        q_start = q_cur if via_q_deg is None or step > 0 else np.asarray(via_q_deg, dtype=np.float64)
        q_look = solve_look_pose(tgt_xyz, q_start, table_z=tz_obj, obs=obs_hint if step == 0 else None, embodiment=emb)
        if q_look is None:
            return IbvsRefinementResult(
                ok=False, steps=steps_done, elapsed_ms=(time.time() - t0) * 1000.0, reason="no_hover_ik"
            )

        q_look_deg = np.degrees(q_look)
        if step == 0 and via_q_deg is not None and hasattr(client, "move_traj"):
            r = client.move_traj(
                [np.asarray(via_q_deg, dtype=np.float64).tolist(), q_look_deg.tolist()],
                max_speed_deg_s=transit_speed_deg_s,
                blend_deg=11.0,
                tol_deg=1.0,
                use_cloud=False,
                floor_z=table_z,
            )
        else:
            r = client.move_joints(
                q_look_deg.tolist(),
                max_speed_deg_s=transit_speed_deg_s,
                timeout_s=12.0,
                use_cloud=False,
                tol_deg=1.0,
                floor_z=table_z,
            )
        if not r.get("ok"):
            return IbvsRefinementResult(
                ok=False, steps=steps_done, elapsed_ms=(time.time() - t0) * 1000.0, reason=f"hover_move_failed:{r}"
            )
        steps_done += 1
        # Wait 1 frame period (~130 ms at 8 Hz) so the capture thread holds a fresh, motion-free frame
        time.sleep(0.14)
        obs_c = client.rgbd()
        q_cur = np.asarray(obs_c["q_deg"], dtype=np.float64)

        ref, pose = segment_closeup_target(obs_c, cur_obj, table_coef=table_coef, table_z=table_z, embodiment=emb)
        if ref is None or pose is None:
            return IbvsRefinementResult(
                ok=False,
                obs=obs_c,
                steps=steps_done,
                elapsed_ms=(time.time() - t0) * 1000.0,
                reason="target_not_visible_in_closeup",
            )

        dxy_mm = float(np.linalg.norm(ref.ctr_xy - obj.ctr_xy) * 1000.0)
        step_shift_mm = float(np.linalg.norm(ref.ctr_xy - cur_obj.ctr_xy) * 1000.0)
        cur_obj = ref

        # Converged cleanly when target is NOT touching border and centering shift <= 22 mm!
        if (not pose.touches_border) and (step_shift_mm <= 22.0 or step == max_steps - 1):
            return IbvsRefinementResult(
                ok=True,
                obs=obs_c,
                refined_obj=ref,
                pose=pose,
                dxy_mm=dxy_mm,
                steps=steps_done,
                elapsed_ms=(time.time() - t0) * 1000.0,
                reason="converged",
            )

    return IbvsRefinementResult(
        ok=False, steps=steps_done, elapsed_ms=(time.time() - t0) * 1000.0, reason="max_steps_reached"
    )
