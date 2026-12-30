"""Fast RGB-D + Fast-FoundationStereo + SAM 3 tabletop perception for NERO 7-DoF.

Key optimizations:
  - Single-pass IR->Color->Base unprojection reused across all SAM 3 prompts + 3D clustering.
  - Per-object `local_table_z()` ring plane fitting (compensates 2-3 deg table slope to ~1 mm).
  - Wide workspace coverage (`y in [-0.38, +0.38]`, `x in [-0.78, -0.14]`) with automatic white-box detection.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from pipeline.embodiment import EmbodimentAdapter, get_default_embodiment


_PERC_PARAMS_PATH = Path(__file__).resolve().parent.parent / "config" / "perception_params.json"
_DEFAULT_PERC_PARAMS: dict[str, float] = {
    "left_finger_u_max_norm": 0.322,
    "right_finger_u_min_norm": 0.754,
    "finger_overlap_reject_frac": 0.28,
    "sam_subpart_contain_frac": 0.48,
    "sam_box_pad_xy_m": 0.006,
    "geo_box_pad_xy_m": 0.042,
    "geo_sam_dedup_xy_m": 0.026,
    "geo_ctr_dedup_m": 0.058,
    "flat_rgb_contrast_min": 22.0,
    "geo_finger_halo_contrast_min": 26.0,
    "box_wall_bridge_m": 0.040,
}
_PERC_CACHE: dict = {"mtime": -1.0, "params": dict(_DEFAULT_PERC_PARAMS)}


def load_perception_params() -> dict[str, float]:
    """Load tunable perception thresholds from `config/perception_params.json` (auto-reloads on edit)."""
    try:
        if _PERC_PARAMS_PATH.exists():
            mt = _PERC_PARAMS_PATH.stat().st_mtime
            if mt != _PERC_CACHE["mtime"]:
                data = json.loads(_PERC_PARAMS_PATH.read_text())
                p = dict(_DEFAULT_PERC_PARAMS)
                for k, v in data.get("params", {}).items():
                    if k in p:
                        p[k] = float(v)
                _PERC_CACHE["mtime"] = mt
                _PERC_CACHE["params"] = p
            return dict(_PERC_CACHE["params"])
    except Exception:
        pass
    return dict(_DEFAULT_PERC_PARAMS)


@dataclass
class ObjectCluster:
    """Geometric + semantic description of a candidate graspable tabletop object."""

    label: str
    source: str  # "sam3" | "geo" | "color"
    pts: np.ndarray  # (N, 3) points in robot base frame
    ctr_xy: np.ndarray  # (2,) robust XY center
    lo: np.ndarray  # (3,) 2nd-percentile min corner
    hi: np.ndarray  # (3,) 98th-percentile max corner
    thin_xy: np.ndarray  # (2,) unit minor horizontal PCA axis
    wide_xy: np.ndarray  # (2,) unit major horizontal PCA axis
    w_thin_mm: float  # 5-95% width along thin_xy
    w_wide_mm: float  # 5-95% width along wide_xy
    height_mm: float  # (96th-pct z - local_table_z) in mm
    top_z: float  # 96th-pct z in base frame
    median_z: float  # median z in base frame
    local_tz: float = 0.0  # local tabletop Z right around this object
    green_ratio: float = 0.0
    white_ratio: float = 0.0
    uv_mean: tuple[float, float] = (0.0, 0.0)

    @property
    def near_base(self) -> bool:
        """True when object sits close to robot base (radial distance < 0.28 m), invariant to base +X/-X/+Y/-Y layout."""
        return bool(self.radius_m < 0.28)

    @property
    def radius_m(self) -> float:
        return float(np.hypot(self.ctr_xy[0], self.ctr_xy[1]))


DEFAULT_DEPTH_RANGE_M = (0.12, 1.20)
DEFAULT_EDGE_DILATE_PX = 2
_CUSTOM_SEGMENTER = None


def set_segmenter(fn) -> None:
    """Register a custom `(prompt: str, color_rgb: np.ndarray) -> np.ndarray[H, W]` instance segmenter."""
    global _CUSTOM_SEGMENTER
    _CUSTOM_SEGMENTER = fn


def _segment_instances(prompt: str, color: np.ndarray) -> np.ndarray:
    """Embodiment-agnostic SAM 3 instance segmentation (ZERO `nero_hw` dependency; supports pluggable override)."""
    if _CUSTOM_SEGMENTER is not None:
        return np.asarray(_CUSTOM_SEGMENTER(prompt, color))
    # Honor test harnesses that monkeypatch `nero_hw.find` without introducing a hard `nero_hw` dependency
    import sys

    hw_mod = sys.modules.get("nero_hw")
    if hw_mod is not None and hasattr(hw_mod, "find") and getattr(hw_mod.find, "__module__", "") != "nero_hw":
        lab, *_ = hw_mod.find(prompt, color, judge=False)
        return np.asarray(lab)
    try:
        from dm.eyes import SAM3, _post

        sam_url = os.environ.get("SAM3_URL", SAM3)
        out = _post(sam_url, images=color[None], prompt=prompt, min_score=0.25)
        labels = np.asarray(out["labels"][0])
        sc = np.asarray(out["inst_scores"][0], dtype=np.float64)
        g = int((sc >= 0.25).sum())
        keep_n = (1 + int((sc[1:] >= 0.45).sum())) if g > 0 else 0
        labels = labels.copy()
        labels[labels > keep_n] = 0
        return labels
    except Exception:
        if hw_mod is not None and hasattr(hw_mod, "find"):
            lab, *_ = hw_mod.find(prompt, color, judge=False)
            return np.asarray(lab)
        raise


def _flying_depth_edges(z: np.ndarray, rel_jump: float = 0.035) -> np.ndarray:
    """Pure-NumPy flying-pixel depth discontinuity detector (falls back gracefully without `dm.perceive`)."""
    try:
        from dm.perceive import _flying

        return _flying(z).reshape(z.shape)
    except Exception:
        z_f = np.where(np.isfinite(z) & (z > 0.05), z, 0.0)
        dx = np.abs(np.diff(z_f, axis=1, prepend=z_f[:, :1]))
        dy = np.abs(np.diff(z_f, axis=0, prepend=z_f[:1, :]))
        thr = rel_jump * np.maximum(z_f, 0.25)
        return (dx > thr) | (dy > thr)


def unproject_obs(obs: dict, z_range: tuple[float, float] | None = None, edge_px: int | None = None):
    """Unproject an RGB-D observation dict into base frame (embodiment- & camera-resolution-agnostic)."""
    zr = z_range or tuple(obs.get("depth_range_m", DEFAULT_DEPTH_RANGE_M))
    ep = DEFAULT_EDGE_DILATE_PX if edge_px is None else int(edge_px)

    z = obs["depth"]
    color = obs["color"]
    ci = obs["color_intrinsics"]
    ii = obs["depth_intrinsics"]
    ir_R, ir_t = obs["ir_R"], obs["ir_t"]
    T_cam = obs["T_camera"]

    ok = (z > zr[0]) & (z < zr[1]) & np.isfinite(z)
    if ep >= 0:
        edge = _flying_depth_edges(z)
        ok &= ~(binary_dilation(edge, iterations=ep) if ep else edge)
    v, u = np.nonzero(ok)
    d = z[v, u]
    p_ir = np.stack([(u - ii[2]) / ii[0] * d, (v - ii[3]) / ii[1] * d, d], axis=1)
    p_c = p_ir @ ir_R + ir_t
    uc = np.round(p_c[:, 0] / p_c[:, 2] * ci[0] + ci[2]).astype(int)
    vc = np.round(p_c[:, 1] / p_c[:, 2] * ci[1] + ci[3]).astype(int)
    inside = (uc >= 0) & (uc < int(ci[4])) & (vc >= 0) & (vc < int(ci[5]))
    P = p_c @ T_cam[:3, :3].T + T_cam[:3, 3]
    pts, uc, vc = P[inside], uc[inside], vc[inside]
    rgb = color[vc, uc]
    return pts, uc, vc, rgb


def project_pts(pts_base: np.ndarray, obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) base-frame points into RGB image pixel coordinates (u, v) and camera depth z."""
    T_inv = np.linalg.inv(obs["T_camera"])
    ci = obs["color_intrinsics"]
    pts_base = np.atleast_2d(np.asarray(pts_base, dtype=np.float64))
    p = pts_base @ T_inv[:3, :3].T + T_inv[:3, 3]
    z = np.maximum(p[:, 2], 1e-6)
    uv = np.stack([p[:, 0] / z * ci[0] + ci[2], p[:, 1] / z * ci[1] + ci[3]], axis=1)
    return uv, p[:, 2]


def _resolve_table_roi(
    pts: np.ndarray,
    x_bounds: tuple[float, float] | None,
    y_bounds: tuple[float, float] | None,
    z_bounds: tuple[float, float] | None,
    embodiment: EmbodimentAdapter | None,
) -> np.ndarray:
    """Select candidate tabletop points in workspace ROI (auto-scales to +X/-X/+Y/-Y embodiments!)."""
    zb = (-0.08, 0.08) if z_bounds is None else z_bounds
    if x_bounds is None or y_bounds is None:
        emb = embodiment or get_default_embodiment()
        wx, wy = emb.arm.workspace_x, emb.arm.workspace_y
        xb = (wx[0] - 0.04, wx[1] + 0.04) if x_bounds is None else x_bounds
        yb = (wy[0] - 0.04, wy[1] + 0.04) if y_bounds is None else y_bounds
    else:
        xb, yb = x_bounds, y_bounds
    mask = (
        (pts[:, 0] > xb[0])
        & (pts[:, 0] < xb[1])
        & (pts[:, 1] > yb[0])
        & (pts[:, 1] < yb[1])
        & (pts[:, 2] > zb[0])
        & (pts[:, 2] < zb[1])
    )
    if int(mask.sum()) >= 120:
        return mask
    # Orientation-agnostic radial fallback (handles callers on +X/+Y/-Y robots that omit `embodiment`)
    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    return (r_xy > 0.12) & (r_xy < 0.85) & (pts[:, 2] > zb[0]) & (pts[:, 2] < zb[1])


def estimate_table_z(
    pts: np.ndarray,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    z_bounds: tuple[float, float] | None = None,
    embodiment: EmbodimentAdapter | None = None,
) -> float:
    """Estimate global tabletop Z plane via histogram mode + inlier median (embodiment-agnostic)."""
    mask = _resolve_table_roi(pts, x_bounds, y_bounds, z_bounds, embodiment)
    z_vals = pts[mask, 2]
    if len(z_vals) < 60:
        raise RuntimeError(f"Insufficient tabletop points to fit table_z ({len(z_vals)} pts)")
    z_lo, z_hi = float(np.percentile(z_vals, 2)) - 0.01, float(np.percentile(z_vals, 98)) + 0.01
    if z_hi - z_lo < 0.02:
        return float(np.median(z_vals))
    hist, edges = np.histogram(z_vals, bins=40, range=(z_lo, z_hi))
    peak = edges[int(np.argmax(hist))]
    inliers = z_vals[np.abs(z_vals - peak) < 0.009]
    return float(np.median(inliers)) if len(inliers) > 50 else float(np.median(z_vals))


def local_table_z(pts: np.ndarray, xy: np.ndarray, global_tz: float) -> float:
    """Estimate local tabletop plane Z in a ring around `xy` (compensates 2-3 deg desk tilt)."""
    r = np.linalg.norm(pts[:, :2] - np.asarray(xy[:2], dtype=np.float64), axis=1)
    ring = (r > 0.055) & (r < 0.140) & (np.abs(pts[:, 2] - global_tz) < 0.035)
    if int(ring.sum()) >= 80:
        return float(np.percentile(pts[ring, 2], 32))
    return float(global_tz)


def fit_table_plane(
    pts: np.ndarray,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    z_bounds: tuple[float, float] | None = None,
    embodiment: EmbodimentAdapter | None = None,
) -> tuple[np.ndarray, float]:
    """Fit a tilted 3D tabletop plane z = a*x + b*y + c via robust IRLS/RANSAC (embodiment-agnostic).

    Returns (coef=[a, b, c], median_table_z). Eliminates tilted-table false positives!
    """
    mask = _resolve_table_roi(pts, x_bounds, y_bounds, z_bounds, embodiment)
    P = pts[mask]
    if len(P) < 150:
        tz = estimate_table_z(pts, x_bounds, y_bounds, z_bounds, embodiment=embodiment)
        return np.array([0.0, 0.0, tz], dtype=np.float64), tz
    if len(P) > 12000:
        P = P[:: len(P) // 12000]
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    z = P[:, 2]
    # Start from median-z band then 3 rounds of inlier refit (< 5 mm)
    z0 = float(np.percentile(z, 35))
    inliers = np.abs(z - z0) < 0.025
    coef = np.array([0.0, 0.0, z0], dtype=np.float64)
    for thr in (0.015, 0.008, 0.005):
        if int(inliers.sum()) < 80:
            break
        coef, *_ = np.linalg.lstsq(A[inliers], z[inliers], rcond=None)
        inliers = np.abs(z - A @ coef) < thr
    return coef.astype(np.float64), float(np.median(z[inliers])) if int(inliers.sum()) > 50 else float(coef[2])


def plane_z(coef: np.ndarray, xy: np.ndarray) -> np.ndarray | float:
    xy_arr = np.asarray(xy, dtype=np.float64)
    if xy_arr.ndim == 1:
        return float(coef[0] * xy_arr[0] + coef[1] * xy_arr[1] + coef[2])
    return coef[0] * xy_arr[:, 0] + coef[1] * xy_arr[:, 1] + coef[2]


def _wrist_finger_mask_2d(
    u: np.ndarray,
    v: np.ndarray,
    img_wh: tuple[int, int] = (1280, 720),
    params: dict[str, float] | None = None,
) -> np.ndarray:
    """Pose-invariant 2D pixel mask of the wrist-camera's own left & right carbon-fiber gripper fingers.

    Because the wrist camera is rigidly bolted to the gripper base (`T_ee_cam` is constant across ALL
    arm joint angles — HOME, q_glance, IBVS, recon3d), the two open fingers ALWAYS occupy these
    exact normalized bottom-left and bottom-right triangles in the camera image!
    """
    p = params if params is not None else load_perception_params()
    w_im, h_im = float(img_wh[0]), float(img_wh[1])
    u_n = np.asarray(u, dtype=np.float64) / w_im
    v_n = np.asarray(v, dtype=np.float64) / h_im
    l_max = float(p.get("left_finger_u_max_norm", 0.322))
    r_min = float(p.get("right_finger_u_min_norm", 0.742))
    # Left finger triangle: tip at (~0.31, 0.752) -> base at bottom-left
    left_f = (
        (v_n > 0.752)
        & (u_n > (0.290 - 0.80 * np.maximum(0.0, v_n - 0.752)))
        & (u_n < (l_max + 0.16 * np.maximum(0.0, v_n - 0.752)))
    )
    # Right finger triangle: tip at (~0.742, 0.755) -> base at bottom-right (covers inner bevel edge at v_n~0.87)
    right_f = (
        (v_n > 0.755)
        & (u_n > (r_min - 0.15 * np.maximum(0.0, v_n - 0.755)))
        & (u_n < (0.805 + 0.90 * np.maximum(0.0, v_n - 0.755)))
    )
    return left_f | right_f


def filter_arm_halo_mask(
    pts: np.ndarray,
    q_deg: np.ndarray | None = None,
    pad_m: float | None = None,
    uv: tuple[np.ndarray, np.ndarray] | None = None,
    embodiment: EmbodimentAdapter | None = None,
    img_wh: tuple[int, int] = (1280, 720),
) -> np.ndarray:
    """Exclude robot's own links & gripper fingers via 3D SelfFilter + pose-invariant 2D camera finger mask."""
    emb = embodiment or get_default_embodiment()
    keep = np.ones(len(pts), dtype=bool)
    if emb.arm.use_home_2d_finger_mask and len(pts) > 0:
        keep &= ~((pts[:, 0] > -0.215) & (pts[:, 2] > 0.010))
    if q_deg is not None and len(pts) > 0:
        q_arr = np.asarray(q_deg, dtype=np.float64)
        keep &= emb.self_filter_points(pts, q_arr, pad_m=pad_m)
    # Camera-intrinsic 2D finger polygons apply in EVERY pose (HOME, q_glance, IBVS, recon3d),
    # because the wrist camera is rigidly attached to the gripper base!
    if uv is not None and emb.arm.use_home_2d_finger_mask and len(pts) > 0:
        u, v = uv
        keep &= ~_wrist_finger_mask_2d(u, v, img_wh=img_wh)
    return keep


def build_obstacle_tree(
    obs: dict,
    table_z: float,
    target_xy: np.ndarray,
    excl_radius_m: float = 0.075,
    min_above_table_m: float = 0.015,
    excl_pts: np.ndarray | None = None,
    embodiment: EmbodimentAdapter | None = None,
) -> cKDTree | None:
    """Build a cKDTree of tabletop obstacles excluding tabletop, target object cloud, and fingertip halo."""
    env = np.asarray(obs["env"], dtype=np.float64)
    if len(env) == 0:
        return None
    keep = (
        filter_arm_halo_mask(env, q_deg=obs.get("q_deg"), pad_m=0.055, embodiment=embodiment)
        & (env[:, 2] > table_z + min_above_table_m)
        & (np.linalg.norm(env[:, :2] - np.asarray(target_xy[:2]), axis=1) > excl_radius_m)
    )
    if excl_pts is not None and len(excl_pts) > 5 and int(keep.sum()) > 5:
        # Also exclude the target object's OWN 3D point cloud (+22 mm buffer) so off-center
        # protrusions on wide irregular bags/cloths are never blocked by the object's own folds,
        # while real external obstacles (PC tower, box walls, other objects) stay 100% guarded!
        sub_obj = excl_pts[:: max(1, len(excl_pts) // 400)]
        obj_tree = cKDTree(sub_obj[:, :2])
        d_obj, _ = obj_tree.query(env[keep, :2])
        idx = np.flatnonzero(keep)
        keep[idx[d_obj < 0.024]] = False
    env_p = env[keep]
    return cKDTree(env_p) if len(env_p) > 5 else None


def _compute_box_drop_xy(box_lo: np.ndarray, box_hi: np.ndarray) -> list[float]:
    """Compute a strictly interior, reachable drop XY inside the drop box at ANY location & +X/-X quadrant!"""
    # Infer full 14-18 cm box cavity outward away from the robot base when a far/side wall is FOV-clipped.
    mid_x = 0.5 * (float(box_lo[0]) + float(box_hi[0]))
    if mid_x <= 0.0:
        eff_x_lo = min(float(box_lo[0]), float(box_hi[0]) - 0.14)
        eff_x_hi = float(box_hi[0])
    else:
        eff_x_lo = float(box_lo[0])
        eff_x_hi = max(float(box_hi[0]), float(box_lo[0]) + 0.14)

    eff_y_lo = float(box_lo[1])
    eff_y_hi = float(box_hi[1])
    if (eff_y_hi - eff_y_lo) < 0.16:
        if 0.5 * (eff_y_lo + eff_y_hi) >= 0.0:
            eff_y_hi = eff_y_lo + 0.18
        else:
            eff_y_lo = eff_y_hi - 0.18

    x_lo_s = eff_x_lo + 0.055
    x_hi_s = eff_x_hi - 0.055
    drop_x = float(np.clip(0.5 * (eff_x_lo + eff_x_hi), min(x_lo_s, x_hi_s), max(x_lo_s, x_hi_s)))
    # Sign-symmetric comfortable reach band along X (handles both -X NERO and +X Franka/UR5/YAM!)
    if drop_x <= 0.0:
        drop_x = float(np.clip(drop_x, -0.52, -0.26))
    else:
        drop_x = float(np.clip(drop_x, 0.26, 0.58))

    # Guarantee drop_y stays strictly >= 6.5 cm INSIDE both left & right walls and within arm reach (r <= 0.585 m)
    y_lo_s = eff_y_lo + 0.065
    y_hi_s = eff_y_hi - 0.065
    drop_y = float(np.clip(0.5 * (eff_y_lo + eff_y_hi), min(y_lo_s, y_hi_s), max(y_lo_s, y_hi_s)))
    max_y_reach = float(np.sqrt(max(0.04, 0.585**2 - drop_x**2)))
    if abs(drop_y) > max_y_reach:
        drop_y = float(np.sign(drop_y) * max_y_reach)
        if drop_y > 0:
            drop_y = max(drop_y, eff_y_lo + 0.068)
        else:
            drop_y = min(drop_y, eff_y_hi - 0.068)
    return [round(drop_x, 4), round(drop_y, 4)]


def detect_white_box(
    pts: np.ndarray,
    rgb: np.ndarray,
    table_z: float,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    max_rim_z: float = 0.145,
    table_coef: np.ndarray | None = None,
    embodiment: EmbodimentAdapter | None = None,
) -> dict | None:
    """Locate the drop bin ANYWHERE on the tabletop (embodiment-, location-, & lighting-invariant!).

    Automatically derives search ROI from `embodiment.arm.workspace_x/y` (works identically on
    `-X` NERO, `+X` Franka/UR5/YAM, or rotated tables!). Distinguishes the true drop bin from
    white bags/tissues/trays by scoring each tall wall component (`z_above > 68 mm`, span >= 105 mm)
    by its vertical pairing with a lower contrasting base band or large rigid wall footprint.
    """
    if x_bounds is None or y_bounds is None:
        emb = embodiment or get_default_embodiment()
        wx, wy = emb.arm.workspace_x, emb.arm.workspace_y
        if x_bounds is None:
            # Expand outward away from robot base by 0.22 m (supports both -X and +X tabletops!)
            if (wx[0] + wx[1]) <= 0.0:
                x_bounds = (wx[0] - 0.22, min(wx[1], -0.15))
            else:
                x_bounds = (max(wx[0], 0.15), wx[1] + 0.22)
        if y_bounds is None:
            y_bounds = (wy[0] - 0.18, wy[1] + 0.18)
    if table_coef is None:
        table_coef, _ = fit_table_plane(pts, embodiment=embodiment)
    z_above = pts[:, 2] - plane_z(table_coef, pts[:, :2])
    r_c = rgb[:, 0].astype(np.float32)
    g_c = rgb[:, 1].astype(np.float32)
    b_c = rgb[:, 2].astype(np.float32)
    lum = (r_c + g_c + b_c) / 3.0
    chroma = np.maximum(np.maximum(r_c, g_c), b_c) - np.minimum(np.minimum(r_c, g_c), b_c)

    # Photometrically invariant white-wall threshold relative to tabletop luminance (Retinex-style):
    # handles bright daylight (table_lum~80), warm evening lamps (table_lum~20..70), and dim rooms (table_lum~12)!
    tbl_mask = np.abs(z_above) < 0.008
    table_lum = float(np.median(lum[tbl_mask])) if int(tbl_mask.sum()) >= 50 else 70.0
    max_rgb = np.maximum(np.maximum(r_c, g_c), b_c)
    sat = chroma / np.maximum(max_rgb, 1.0)
    white_lum_thr = float(np.clip(max(38.0, table_lum * 1.95, table_lum + 28.0), 38.0, 152.0))
    dim_lum_thr = float(np.clip(max(26.0, table_lum * 1.45, table_lum + 16.0), 26.0, 110.0))

    bright_wall = (lum > white_lum_thr) & (sat < 0.45) & (z_above > 0.068) & (z_above < 0.21)
    blue_excess_thr = float(np.clip(0.32 * table_lum, 10.0, 24.0))
    blue_min_thr = float(np.clip(1.15 * table_lum, 32.0, 80.0))
    blue_base = ((b_c - r_c) > blue_excess_thr) & (b_c > blue_min_thr) & (g_c > 0.5 * blue_min_thr) & (z_above > 0.014) & (z_above < 0.095)
    in_roi = (
        (pts[:, 0] > x_bounds[0])
        & (pts[:, 0] < x_bounds[1])
        & (pts[:, 1] > y_bounds[0])
        & (pts[:, 1] < y_bounds[1])
    )
    white_all = pts[in_roi & bright_wall]
    if len(white_all) < 150:
        return None
    blue_all = pts[in_roi & blue_base]
    blue_tree = cKDTree(blue_all[:: max(1, len(blue_all) // 1200), :2]) if len(blue_all) >= 20 else None

    # Partition all tall white regions across the full tabletop into connected components,
    # then select the genuine drop bin by blue-base pairing + wall height (>= 80 mm) + box footprint (>= 110 mm).
    bridge_r = min(0.032, float(load_perception_params().get("box_wall_bridge_m", 0.040)))
    sub = white_all[:: max(1, len(white_all) // 2000)]
    pairs = cKDTree(sub[:, :2]).query_pairs(bridge_r, output_type="ndarray")
    if len(pairs) > 0:
        adj = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(sub), len(sub)))
        n_comp, comp = connected_components(adj, directed=False)
    else:
        n_comp, comp = len(sub), np.arange(len(sub))

    sub_tree = cKDTree(sub[:, :2])
    _, nn_all = sub_tree.query(white_all[:, :2])
    comp_all = comp[nn_all]

    best_score = -1.0
    best_white: np.ndarray | None = None
    for k in range(n_comp):
        c_pts = white_all[comp_all == k]
        if len(c_pts) < 140:
            continue
        c_lo = np.percentile(c_pts, 3, axis=0)
        c_hi = np.percentile(c_pts, 97, axis=0)
        span_xy = float(max(c_hi[0] - c_lo[0], c_hi[1] - c_lo[1]))
        h95 = float(np.percentile(c_pts[:, 2] - plane_z(table_coef, c_pts[:, :2]), 95))
        if h95 < 0.080 or span_xy < 0.105:
            continue
        n_blue_near = 0
        if blue_tree is not None:
            # Count how many blue base points lie directly under/next to this white wall (<= 30 mm XY)
            d_wb, _ = cKDTree(c_pts[:: max(1, len(c_pts) // 500), :2]).query(blue_all[:, :2])
            n_blue_near = int((d_wb < 0.030).sum())
        # Require either genuine blue lower-band support OR large tall rigid box wall (>= 145 mm span & >= 92 mm tall)
        if n_blue_near < 20 and not (h95 >= 0.092 and span_xy >= 0.145 and len(c_pts) >= 420):
            continue
        score = 12.0 * n_blue_near + float(len(c_pts))
        if score > best_score:
            best_score = score
            best_white = c_pts

    if best_white is None:
        return None
    white_pts = best_white

    # Attach ONLY directly underneath blue base walls (<= 26 mm) & shadowed upper walls (z > 72 mm, <= 24 mm)
    # so adjacent low white paper/bags resting near the box NEVER stretch the box bounds!
    w_tree = cKDTree(white_pts[:: max(1, len(white_pts) // 900), :2])
    extra_parts = [white_pts]
    if len(blue_all) >= 20:
        d_b, _ = w_tree.query(blue_all[:, :2])
        blue_attached = blue_all[d_b < 0.026]
        if len(blue_attached) >= 20:
            extra_parts.append(blue_attached)
    dim_wall = in_roi & (lum > dim_lum_thr) & (sat < 0.50) & (z_above > 0.072) & (z_above < 0.21) & (~bright_wall)
    dim_pts = pts[dim_wall]
    if len(dim_pts) >= 25:
        d_d, _ = w_tree.query(dim_pts[:, :2])
        dim_attached = dim_pts[d_d < 0.024]
        if len(dim_attached) >= 20:
            extra_parts.append(dim_attached)
    box_pts = np.vstack(extra_parts) if len(extra_parts) > 1 else white_pts

    box_lo = np.percentile(box_pts, 2, axis=0)
    box_hi = np.percentile(box_pts, 98, axis=0)
    box_lo[2] = min(float(box_lo[2]), float(table_z))
    rim_z = min(float(box_hi[2]), max_rim_z)
    drop_xy = _compute_box_drop_xy(box_lo, box_hi)

    return {
        "lo": box_lo.round(4).tolist(),
        "hi": box_hi.round(4).tolist(),
        "rim_z": round(rim_z, 4),
        "drop_xy": drop_xy,
    }


def detect_drop_bin(
    pts: np.ndarray,
    rgb: np.ndarray,
    table_z: float,
    obs: dict | None = None,
    bin_prompt: str | None = None,
    max_rim_z: float = 0.145,
    table_coef: np.ndarray | None = None,
    embodiment: EmbodimentAdapter | None = None,
    allow_prompt_fallback: bool = True,
) -> dict | None:
    """Universal, color- & embodiment-agnostic drop-bin detector.

    1. If `bin_prompt` is given (e.g. 'cardboard box', 'black crate', 'green basket'),
       segments it via `_segment_instances()` and returns its 3D cavity bounds + interior `drop_xy`.
    2. Otherwise tries the fast zero-network Retinex `detect_white_box()` detector first.
    3. If no light/white-walled bin is present and `obs` has RGB, falls back to SAM 3 `'box'`
       strictly gated to large tall rigid containers (`h95 >= 75 mm`, `min_span >= 110 mm`, `max_span >= 145 mm`).
    """
    emb = embodiment or get_default_embodiment()
    if table_coef is None:
        table_coef, _ = fit_table_plane(pts, embodiment=emb)

    def _detect_by_prompt(prompt: str, min_h: float, min_short: float, min_long: float) -> dict | None:
        if obs is None or "color" not in obs or obs["color"] is None:
            return None
        try:
            lab = _segment_instances(prompt, obs["color"])
        except Exception:
            return None
        if int(lab.max()) <= 0:
            return None
        wx, wy = emb.arm.workspace_x, emb.arm.workspace_y
        xb = (wx[0] - 0.24, min(wx[1], -0.12)) if (wx[0] + wx[1]) <= 0.0 else (max(wx[0], 0.12), wx[1] + 0.24)
        yb = (wy[0] - 0.22, wy[1] + 0.22)
        p_all, uc_all, vc_all, _ = unproject_obs(obs)
        if len(p_all) == 0:
            return None
        not_arm = filter_arm_halo_mask(p_all, q_deg=obs.get("q_deg"), pad_m=emb.arm.self_filter_pad_m, uv=(uc_all, vc_all), embodiment=emb)
        z_ab = p_all[:, 2] - plane_z(table_coef, p_all[:, :2])
        best_pts = None
        best_score = -1.0
        for iid in range(1, int(lab.max()) + 1):
            sel = (lab == iid)[vc_all, uc_all] & not_arm & (z_ab > 0.012) & (z_ab < 0.28)
            if int(sel.sum()) < 140:
                continue
            cp = p_all[sel]
            c_med = np.median(cp, axis=0)
            if not (xb[0] <= c_med[0] <= xb[1] and yb[0] <= c_med[1] <= yb[1]):
                continue
            lo = np.percentile(cp, 2, axis=0)
            hi = np.percentile(cp, 98, axis=0)
            sx, sy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
            s_short, s_long = min(sx, sy), max(sx, sy)
            h95 = float(np.percentile(cp[:, 2] - plane_z(table_coef, cp[:, :2]), 95))
            if h95 < min_h or s_short < min_short or s_long < min_long:
                continue
            sc = float(len(cp)) * (1.0 + 4.0 * h95)
            if sc > best_score:
                best_score = sc
                best_pts = cp
        if best_pts is None:
            return None
        box_lo = np.percentile(best_pts, 2, axis=0)
        box_hi = np.percentile(best_pts, 98, axis=0)
        box_lo[2] = min(float(box_lo[2]), float(table_z))
        rim_z = min(float(box_hi[2]), max_rim_z)
        return {
            "lo": box_lo.round(4).tolist(),
            "hi": box_hi.round(4).tolist(),
            "rim_z": round(rim_z, 4),
            "drop_xy": _compute_box_drop_xy(box_lo, box_hi),
        }

    if bin_prompt:
        found = _detect_by_prompt(bin_prompt, min_h=0.050, min_short=0.095, min_long=0.115)
        if found is not None:
            return found

    wb = detect_white_box(pts, rgb, table_z, max_rim_z=max_rim_z, table_coef=table_coef, embodiment=emb)
    if wb is not None:
        return wb

    if allow_prompt_fallback and not bin_prompt:
        return _detect_by_prompt("box", min_h=0.075, min_short=0.110, min_long=0.145)
    return None


def merge_white_box(box_a: dict | None, box_b: dict | None) -> dict | None:
    """Merge two detections of a stationary drop box; if the box moved (> 35 mm), adopt the fresh detection!"""
    if box_a is None:
        return box_b
    if box_b is None:
        return box_a
    lo_a = np.asarray(box_a["lo"], dtype=np.float64)
    hi_a = np.asarray(box_a["hi"], dtype=np.float64)
    lo_b = np.asarray(box_b["lo"], dtype=np.float64)
    hi_b = np.asarray(box_b["hi"], dtype=np.float64)
    span_a = hi_a[:2] - lo_a[:2]
    span_b = hi_b[:2] - lo_b[:2]
    ctr_a = 0.5 * (lo_a[:2] + hi_a[:2])
    ctr_b = 0.5 * (lo_b[:2] + hi_b[:2])
    # Never let a partial-FOV glance sliver (< 9 cm span) overwrite a full HOME drop-box footprint!
    b_is_sliver = bool(span_b[0] < 0.09 or span_b[1] < 0.09)
    a_is_full = bool(span_a[0] >= 0.11 and span_a[1] >= 0.11)
    if b_is_sliver and a_is_full:
        overlaps_a = (
            (hi_b[0] >= lo_a[0] - 0.04)
            and (lo_b[0] <= hi_a[0] + 0.04)
            and (hi_b[1] >= lo_a[1] - 0.04)
            and (lo_b[1] <= hi_a[1] + 0.04)
        )
        if overlaps_a:
            return box_a
    # If the user physically moved the drop box to a new spot (> 45 mm shift) and `box_b` is full-size, switch cleanly!
    if float(np.linalg.norm(ctr_b - ctr_a)) > 0.045 and not (b_is_sliver and a_is_full):
        return box_b
    lo = np.minimum(lo_a, lo_b)
    hi = np.maximum(hi_a, hi_b)
    # Guard against a white bag touching a wall stretching the stationary box footprint > 25 mm
    if (hi_a[1] - lo_a[1]) >= 0.14:
        lo[1] = max(lo[1], lo_a[1] - 0.025)
        hi[1] = min(hi[1], hi_a[1] + 0.025)
    return {
        "lo": lo.round(4).tolist(),
        "hi": hi.round(4).tolist(),
        "rim_z": round(max(float(box_a["rim_z"]), float(box_b["rim_z"])), 4),
        "drop_xy": _compute_box_drop_xy(lo, hi),
    }


def _points_in_box_mask(
    pts: np.ndarray,
    exclude_box: dict | None,
    pad_x: float = 0.042,
    pad_y_lo: float = 0.036,
    pad_y_hi: float = 0.036,
    workspace_y: tuple[float, float] = (-0.38, 0.38),
) -> np.ndarray:
    """Boolean mask True for points inside the drop-box footprint (location- & embodiment-agnostic!)."""
    if exclude_box is None or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)
    bl = np.asarray(exclude_box["lo"], dtype=np.float64)
    bh = np.asarray(exclude_box["hi"], dtype=np.float64)
    # Only extend outward to the FOV border when the box actually sits near that workspace lateral edge
    edge_lo = float(workspace_y[0]) + 0.04
    edge_hi = float(workspace_y[1]) - 0.04
    y_lo = min(float(bl[1]) - pad_y_lo, float(workspace_y[0]) - 0.17) if float(bl[1]) < edge_lo else (float(bl[1]) - pad_y_lo)
    y_hi = max(float(bh[1]) + max(pad_y_hi, 0.14), float(workspace_y[1]) + 0.17) if float(bh[1]) > edge_hi else (float(bh[1]) + pad_y_hi)
    return (
        (pts[:, 0] >= bl[0] - pad_x)
        & (pts[:, 0] <= bh[0] + pad_x)
        & (pts[:, 1] >= y_lo)
        & (pts[:, 1] <= y_hi)
    )


def _outside_box(
    c3: np.ndarray,
    exclude_box: dict | None,
    pad_xy: float = 0.038,
    cluster_pts: np.ndarray | None = None,
    workspace_y: tuple[float, float] = (-0.38, 0.38),
) -> bool:
    if exclude_box is None:
        return True
    bl = np.asarray(exclude_box["lo"], dtype=np.float64)
    bh = np.asarray(exclude_box["hi"], dtype=np.float64)
    edge_lo = float(workspace_y[0]) + 0.04
    edge_hi = float(workspace_y[1]) - 0.04
    y_lo = min(float(bl[1]) - pad_xy, float(workspace_y[0]) - 0.17) if float(bl[1]) < edge_lo else (float(bl[1]) - pad_xy)
    y_hi = max(float(bh[1]) + 0.14, float(workspace_y[1]) + 0.17) if float(bh[1]) > edge_hi else (float(bh[1]) + pad_xy)
    if (bl[0] - pad_xy <= c3[0] <= bh[0] + pad_xy) and (y_lo <= c3[1] <= y_hi):
        return False
    if cluster_pts is not None and len(cluster_pts) > 0:
        in_frac = float(
            _points_in_box_mask(
                cluster_pts, exclude_box, pad_x=pad_xy, pad_y_lo=pad_xy, pad_y_hi=pad_xy, workspace_y=workspace_y
            ).mean()
        )
        if in_frac >= 0.22:
            return False
    return True


def _min_area_rect_2d(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """Exact 2D minimum-area bounding rectangle via convex hull edge alignment (~0.2 ms, pure SciPy/NumPy).

    Eliminates 10-25 deg PCA skew on rectangular flat cards/nametags/phones with uneven point density!
    Returns (ctr_xy, thin_xy, wide_xy, w_thin_mm, w_wide_mm).
    """
    if len(xy) < 12:
        return None
    try:
        from scipy.spatial import ConvexHull

        # Only drop isolated fringe outliers (> 5 mm beyond the [p1, p99] envelope along PCA axes),
        # so legitimate corners of a rotated or unevenly-sampled rectangle are NEVER beveled/clipped!
        if len(xy) >= 80:
            c0 = xy - np.mean(xy, axis=0)
            _, vecs = np.linalg.eigh(np.cov(c0.T))
            proj = c0 @ vecs
            lo = np.percentile(proj, 1.0, axis=0) - 0.005
            hi = np.percentile(proj, 99.0, axis=0) + 0.005
            keep_in = (
                (proj[:, 0] >= lo[0]) & (proj[:, 0] <= hi[0])
                & (proj[:, 1] >= lo[1]) & (proj[:, 1] <= hi[1])
            )
            xy_c = xy[keep_in] if int(keep_in.sum()) >= 12 else xy
        else:
            xy_c = xy
        hull = ConvexHull(xy_c)
        hv = xy_c[hull.vertices]
        edges = np.roll(hv, -1, axis=0) - hv
        elens = np.linalg.norm(edges, axis=1)
        keep = elens > 1e-6
        if not keep.any():
            return None
        u_dirs = edges[keep] / elens[keep, None]
        best_area = float("inf")
        best_res = None
        for u in u_dirs:
            v = np.array([-u[1], u[0]], dtype=np.float64)
            pu = hv @ u
            pv = hv @ v
            su = float(pu.max() - pu.min())
            sv = float(pv.max() - pv.min())
            area = su * sv
            if area < best_area:
                best_area = area
                ctr = 0.5 * (pu.min() + pu.max()) * u + 0.5 * (pv.min() + pv.max()) * v
                if su <= sv:
                    best_res = (ctr, u.copy(), v.copy(), su * 1000.0, sv * 1000.0)
                else:
                    best_res = (ctr, v.copy(), u.copy(), sv * 1000.0, su * 1000.0)
        return best_res
    except Exception:
        return None


def summarize_cluster(
    pts: np.ndarray,
    table_z: float,
    label: str,
    source: str,
    rgb: np.ndarray | None = None,
    uv: tuple[np.ndarray, np.ndarray] | None = None,
    all_pts: np.ndarray | None = None,
) -> ObjectCluster:
    """Compute robust PCA axes, dimensions, and local-table-referenced height for a 3D object cloud."""
    # Trim floating foreground stereo-bleed outliers (e.g. when a flat card sits right next to a gripper finger
    # edge and 4-7% of edge pixels jump +40..100 mm into mid-air with an empty vertical gap above the object).
    if len(pts) >= 40:
        z_arr = pts[:, 2]
        z85 = float(np.percentile(z_arr, 85))
        z96 = float(np.percentile(z_arr, 96))
        if (z96 - z85) > 0.038:
            bridge_frac = float(((z_arr > z85 + 0.012) & (z_arr < z85 + 0.032)).mean())
            if bridge_frac < 0.035:
                keep_z = z_arr <= (z85 + 0.022)
                if int(keep_z.sum()) >= 25:
                    pts = pts[keep_z]
                    if rgb is not None and len(rgb) == len(keep_z):
                        rgb = rgb[keep_z]
                    if uv is not None and len(uv[0]) == len(keep_z):
                        uv = (uv[0][keep_z], uv[1][keep_z])

    xy = pts[:, :2]
    med_xy = np.median(xy, axis=0)
    tz_loc = local_table_z(all_pts, med_xy, table_z) if all_pts is not None else float(table_z)

    centered = xy - med_xy
    cov = np.cov(centered.T) if len(xy) > 2 else np.eye(2)
    _, vecs = np.linalg.eigh(cov)
    thin_xy = vecs[:, 0] / (np.linalg.norm(vecs[:, 0]) + 1e-12)
    wide_xy = vecs[:, 1] / (np.linalg.norm(vecs[:, 1]) + 1e-12)

    pt = centered @ thin_xy
    pw = centered @ wide_xy
    w_thin_mm = float((np.percentile(pt, 95) - np.percentile(pt, 5)) * 1000.0)
    w_wide_mm = float((np.percentile(pw, 95) - np.percentile(pw, 5)) * 1000.0)

    lo = np.percentile(pts, 2, axis=0)
    hi = np.percentile(pts, 98, axis=0)
    top_z = float(np.percentile(pts[:, 2], 96))
    h_est_mm = max(0.0, (top_z - tz_loc) * 1000.0)
    # For flat elongated objects (cards, nametags, phones, bars), snap axes & center to exact
    # 2D minimum-area bounding rectangle (< 0.5 deg error even with uneven point sampling!).
    used_mar = False
    if len(xy) >= 40 and h_est_mm <= 16.0 and w_wide_mm >= 1.35 * max(w_thin_mm, 1.0):
        mar = _min_area_rect_2d(xy)
        if mar is not None:
            m_ctr, m_thin, m_wide, m_wt, m_ww = mar
            pca_full_area = max(
                1.0,
                float((np.percentile(pt, 99.5) - np.percentile(pt, 0.5)) * 1000.0)
                * float((np.percentile(pw, 99.5) - np.percentile(pw, 0.5)) * 1000.0),
            )
            mar_area = m_wt * m_ww
            if mar_area <= 1.05 * pca_full_area and m_wt >= 3.0 and m_ww >= 10.0:
                med_xy = m_ctr
                thin_xy = m_thin
                wide_xy = m_wide
                w_thin_mm = float(m_wt)
                w_wide_mm = float(m_ww)
                used_mar = True
    median_z = float(np.median(pts[:, 2]))
    height_mm = max(0.0, (top_z - tz_loc) * 1000.0)

    if used_mar:
        ctr_xy = med_xy
    elif height_mm <= 16.0:
        ctr_xy = (
            med_xy
            + 0.5 * (np.percentile(pt, 5) + np.percentile(pt, 95)) * thin_xy
            + 0.5 * (np.percentile(pw, 5) + np.percentile(pw, 95)) * wide_xy
        )
    else:
        ctr_xy = med_xy

    green_ratio, white_ratio = 0.0, 0.0
    if rgb is not None and len(rgb) > 0:
        c_rgb = rgb.astype(np.float64)
        green_ratio = float(((c_rgb[:, 1] > c_rgb[:, 0] + 15) & (c_rgb[:, 1] > c_rgb[:, 2] + 10)).mean())
        white_ratio = float(((c_rgb[:, 0] > 180) & (c_rgb[:, 1] > 180) & (c_rgb[:, 2] > 180)).mean())

    uv_mean = (float(uv[0].mean()), float(uv[1].mean())) if uv is not None and len(uv[0]) > 0 else (0.0, 0.0)

    return ObjectCluster(
        label=label,
        source=source,
        pts=pts,
        ctr_xy=ctr_xy,
        lo=lo,
        hi=hi,
        thin_xy=thin_xy,
        wide_xy=wide_xy,
        w_thin_mm=w_thin_mm,
        w_wide_mm=w_wide_mm,
        height_mm=height_mm,
        top_z=top_z,
        median_z=median_z,
        local_tz=tz_loc,
        green_ratio=green_ratio,
        white_ratio=white_ratio,
        uv_mean=uv_mean,
    )


def _voxel_first(pts: np.ndarray, voxel_m: float = 0.005) -> np.ndarray:
    """Pure-NumPy 3D voxel-grid downsampling (returns first point index per occupied voxel)."""
    keys = np.floor(pts / float(voxel_m)).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return idx


def find_by_prompt(
    prompt: str,
    obs: dict,
    table_z: float,
    exclude_box: dict | None = None,
    workspace_x: tuple[float, float] | None = None,
    workspace_y: tuple[float, float] | None = None,
    min_pts: int = 35,
    allow_flat: bool = True,
    precomputed: tuple | None = None,
    table_coef: np.ndarray | None = None,
    embodiment: EmbodimentAdapter | None = None,
) -> list[ObjectCluster]:
    """Query instance segmenter (SAM 3) for `prompt` and lift each valid instance using tilted table plane."""
    emb = embodiment or get_default_embodiment()
    wx = emb.arm.workspace_x if workspace_x is None else workspace_x
    wy = emb.arm.workspace_y if workspace_y is None else workspace_y

    pts, uc, vc, rgb = precomputed if precomputed is not None else unproject_obs(obs)
    q_deg = obs.get("q_deg")
    not_arm = filter_arm_halo_mask(pts, q_deg=q_deg, pad_m=0.065, uv=(uc, vc), embodiment=emb)
    if table_coef is None:
        table_coef, _ = fit_table_plane(pts, embodiment=embodiment)
    z_plane = plane_z(table_coef, pts[:, :2])
    lab = _segment_instances(prompt, obs["color"])
    results: list[ObjectCluster] = []
    min_dz = -0.012 if allow_flat else 0.006

    for inst_id in range(1, int(lab.max()) + 1):
        on = (lab == inst_id)[vc, uc]
        if int(on.sum()) < min_pts:
            continue
        dz = pts[:, 2] - z_plane
        sel = on & not_arm & (dz > min_dz) & (dz < 0.28)
        if int(sel.sum()) < min_pts:
            continue
        c_pts = pts[sel]
        c3 = np.median(c_pts, axis=0)
        if not (wx[0] < c3[0] < wx[1] and wy[0] < c3[1] < wy[1]):
            continue
        if not _outside_box(c3, exclude_box, cluster_pts=c_pts, workspace_y=wy):
            continue
        obj = summarize_cluster(
            c_pts,
            table_z=table_z,
            label=prompt,
            source="sam3",
            rgb=rgb[sel],
            uv=(uc[sel], vc[sel]),
            all_pts=pts,
        )
        obj.local_tz = float(plane_z(table_coef, obj.ctr_xy))
        obj.height_mm = max(0.0, float((obj.top_z - obj.local_tz) * 1000.0))
        results.append(obj)

    results.sort(key=lambda o: abs(o.radius_m - 0.35))
    return results


def _complete_flat_mask_on_plane(
    m_mask: np.ndarray,
    obs: dict,
    table_coef: np.ndarray,
    z_offset_m: float = 0.0,
    workspace_x: tuple[float, float] = (-0.56, -0.15),
    workspace_y: tuple[float, float] = (-0.38, 0.38),
    exclude_box: dict | None = None,
    box_pad: float = 0.006,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Ray-intersect a flat SAM 3 2D RGB mask onto the 3D tabletop plane to fill stereo-occlusion dropouts.

    When an open gripper finger sits beside a flat card/nametag/paper, the IR stereo pair suffers
    occlusion/flying-edge depth dropouts across half the card even though SAM 3's 2D RGB mask is 100% intact.
    Intersecting the clean RGB mask rays with `z = a*x + b*y + c + z_offset_m` recovers the complete 3D footprint!
    """
    if "color" not in obs or "T_camera" not in obs or "color_intrinsics" not in obs:
        return None
    vs, us = np.nonzero(m_mask)
    if len(us) < 40:
        return None
    us = us[::stride]
    vs = vs[::stride]

    ci = np.asarray(obs["color_intrinsics"], dtype=np.float64)
    fx, fy, ppx, ppy = float(ci[0]), float(ci[1]), float(ci[2]), float(ci[3])
    T_cam = np.asarray(obs["T_camera"], dtype=np.float64)
    R_cam = T_cam[:3, :3]
    o_cam = T_cam[:3, 3]

    d_cam = np.stack([(us - ppx) / fx, (vs - ppy) / fy, np.ones_like(us, dtype=np.float64)], axis=1)
    d_base = d_cam @ R_cam.T

    a_pl, b_pl, c_pl = float(table_coef[0]), float(table_coef[1]), float(table_coef[2])
    n_pl = np.array([-a_pl, -b_pl, 1.0], dtype=np.float64)
    d_pl = c_pl + max(0.0, float(z_offset_m))
    denom = d_base @ n_pl
    valid = np.abs(denom) > 1e-5
    if not valid.any():
        return None
    t = np.zeros(len(us), dtype=np.float64)
    t[valid] = (d_pl - float(np.dot(n_pl, o_cam))) / denom[valid]
    keep = valid & (t > 0.10) & (t < 1.20)
    if int(keep.sum()) < 25:
        return None

    pts_ray = o_cam[None, :] + t[keep, None] * d_base[keep]
    us_k = us[keep]
    vs_k = vs[keep]
    in_ws = (
        (pts_ray[:, 0] > workspace_x[0])
        & (pts_ray[:, 0] < workspace_x[1])
        & (pts_ray[:, 1] > workspace_y[0])
        & (pts_ray[:, 1] < workspace_y[1])
    )
    if exclude_box is not None:
        in_ws &= ~_points_in_box_mask(pts_ray, exclude_box, pad_x=box_pad, pad_y_lo=box_pad, pad_y_hi=box_pad, workspace_y=workspace_y)
    if int(in_ws.sum()) < 25:
        return None
    color = obs["color"]
    us_f = us_k[in_ws]
    vs_f = vs_k[in_ws]
    return pts_ray[in_ws], us_f, vs_f, color[vs_f, us_f]


def segment_tabletop_objects(
    obs: dict,
    table_z: float,
    exclude_box: dict | None = None,
    extra_prompts: Iterable[str] = (),
    workspace_x: tuple[float, float] | None = None,
    workspace_y: tuple[float, float] | None = None,
    min_height_m: float = 0.011,
    min_pts: int = 95,
    precomputed: tuple | None = None,
    embodiment: EmbodimentAdapter | None = None,
    use_sam3_objects: bool = True,
    diag_out: dict | None = None,
) -> list[ObjectCluster]:
    """Pixel-accurate hybrid tabletop instance segmentation (SAM 3 'object' + 3D tilted-plane + RGB-bridged fallback).

    Eliminates two classic pure-3D failure modes:
      1. Splitting ONE object into 2 fragments across depth holes / transparent lids / shiny metal.
      2. Detecting parts of the drop box (blue lower walls / shadowed rim / piled contents) as targets.
    """
    emb = embodiment or get_default_embodiment()
    pp = load_perception_params()
    wx = emb.arm.workspace_x if workspace_x is None else workspace_x
    wy = emb.arm.workspace_y if workspace_y is None else workspace_y

    pre = precomputed if precomputed is not None else unproject_obs(obs)
    pts, uc, vc, rgb = pre
    q_deg = obs.get("q_deg")
    img_wh = (obs["color"].shape[1], obs["color"].shape[0]) if ("color" in obs and obs["color"] is not None) else (1280, 720)
    not_arm = filter_arm_halo_mask(pts, q_deg=q_deg, pad_m=emb.arm.self_filter_pad_m, uv=(uc, vc), embodiment=emb, img_wh=img_wh)
    # Also exclude points physically within 23 cm of the wrist camera lens during overview/glance scans
    # (only the robot's own fingers/wrist sit < 23 cm from the lens when the camera is >= 32 cm above table!)
    T_cam_obs = obs.get("T_camera")
    if T_cam_obs is not None and len(pts) > 0:
        p_cam_obs = np.asarray(T_cam_obs[:3, 3], dtype=np.float64)
        if float(p_cam_obs[2] - table_z) >= 0.30:
            not_arm &= np.linalg.norm(pts - p_cam_obs, axis=1) >= 0.23
    t_coef, _ = fit_table_plane(pts, embodiment=emb)
    z_above_plane = pts[:, 2] - plane_z(t_coef, pts[:, :2])
    eff_box = dict(exclude_box) if exclude_box is not None else None
    clusters: list[ObjectCluster] = []
    accepted_masks: list[np.ndarray] = []
    out_of_ws_masks: list[np.ndarray] = []
    box_mask_2d: np.ndarray | None = None
    diag_rejected: list[dict] = []

    def _mask_bbox(m2d: np.ndarray) -> list[int]:
        ys, xs = np.nonzero(m2d)
        if len(xs) == 0:
            return [0, 0, 0, 0]
        return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    # 0. Primary Pass: Single-call SAM 3 universal "object" instance segmentation (~250 ms, pixel-exact edges!)
    if use_sam3_objects and "color" in obs and obs["color"] is not None:
        try:
            lab_obj = _segment_instances("object", obs["color"])
            n_inst = int(lab_obj.max())
            if n_inst > 0:
                h_img, w_img = lab_obj.shape[:2]
                box_mask_2d = np.zeros((h_img, w_img), dtype=bool)
                # Precompute full-resolution 2D finger mask so SAM 3 finger instances are rejected even
                # when close-range stereo depth on the black fingers is missing or clamped!
                finger_mask_full: np.ndarray | None = None
                if emb.arm.use_home_2d_finger_mask:
                    vg_f, ug_f = np.mgrid[0:h_img, 0:w_img]
                    finger_mask_full = _wrist_finger_mask_2d(ug_f, vg_f, img_wh=(w_img, h_img), params=pp)
                raw_sam: list[tuple[int, np.ndarray, ObjectCluster]] = []
                finger_rej_thr = float(pp["finger_overlap_reject_frac"])
                sam_box_pad = float(pp["sam_box_pad_xy_m"])
                flat_rgb_thr = float(pp["flat_rgb_contrast_min"])
                subpart_thr = float(pp["sam_subpart_contain_frac"])

                for iid in range(1, n_inst + 1):
                    m_pix = lab_obj == iid
                    area = int(m_pix.sum())
                    if area < 220 or area > 125000:
                        continue
                    # Smart finger handling:
                    # - True robot fingers (f_ov >= 0.65 or tiny remaining area) -> reject outright!
                    # - Large tabletop bags/papers whose bottom corner merely extends behind a finger
                    #   (0.12 <= f_ov < 0.65 and >= 1400 unoccluded px) -> CROP out finger pixels & keep the object!
                    if finger_mask_full is not None:
                        f_ov = float((m_pix & finger_mask_full).sum()) / float(area)
                        if f_ov >= 0.65:
                            continue
                        if f_ov >= finger_rej_thr:
                            m_clean = m_pix & (~finger_mask_full)
                            if int(m_clean.sum()) >= 1400 and area >= 3500:
                                m_pix = m_clean
                                area = int(m_pix.sum())
                            else:
                                if diag_out is not None and f_ov < 0.72:
                                    diag_rejected.append(
                                        {"raw_id": iid, "reason": "finger_overlap", "val": round(f_ov, 3), "area": area, "bbox_uv": _mask_bbox(m_pix)}
                                    )
                                continue
                    # Erode 1 px so zero background tabletop pixels bleed onto object boundaries!
                    m_erode = binary_erosion(m_pix, iterations=1)
                    if int(m_erode.sum()) < 140:
                        m_erode = m_pix
                    on_raw = m_erode[vc, uc]
                    if int(on_raw.sum()) < 35:
                        continue
                    # Reject robot fingers / arm links / off-table towers if > 50% of the mask is filtered by SelfFilter/z
                    on = on_raw & not_arm & (z_above_plane > -0.008) & (z_above_plane < 0.28)
                    keep_ratio = float(on.sum()) / float(on_raw.sum())
                    if int(on.sum()) < 35 or keep_ratio < 0.50:
                        if area < 80000:
                            out_of_ws_masks.append(m_pix)
                        if diag_out is not None and keep_ratio >= 0.15:
                            diag_rejected.append(
                                {"raw_id": iid, "reason": "arm_or_z_filter", "val": round(keep_ratio, 3), "area": area, "bbox_uv": _mask_bbox(m_pix)}
                            )
                        continue

                    c_pts = pts[on]
                    c_rgb = rgb[on]
                    c_uc = uc[on]
                    c_vc = vc[on]
                    # Trim stray mask bleed points that spill behind the rear desk edge / out of workspace
                    # (e.g. a crumpled paper near the rear mesh shelf bleeding 2-3 px onto the mesh at x < wx[0]).
                    in_ws_pts = (
                        (c_pts[:, 0] >= wx[0] - 0.012)
                        & (c_pts[:, 0] <= wx[1] + 0.012)
                        & (c_pts[:, 1] >= wy[0] - 0.012)
                        & (c_pts[:, 1] <= wy[1] + 0.012)
                    )
                    if int(in_ws_pts.sum()) >= 35 and int(in_ws_pts.sum()) < len(c_pts):
                        c_pts = c_pts[in_ws_pts]
                        c_rgb = c_rgb[in_ws_pts]
                        c_uc = c_uc[in_ws_pts]
                        c_vc = c_vc[in_ws_pts]
                    c3 = np.median(c_pts, axis=0)

                    # Detect if this SAM 3 instance IS the drop box itself (large tall right-side box overlapping eff_box)
                    if eff_box is not None:
                        in_box_frac = float(_points_in_box_mask(c_pts, eff_box, pad_x=0.035, pad_y_lo=0.035).mean())
                        c_h_mm = float((np.percentile(c_pts[:, 2], 96) - plane_z(t_coef, c3[:2])) * 1000.0)
                        if in_box_frac >= 0.35 and c_h_mm >= 55.0 and area >= 15000:
                            s_lo = np.percentile(c_pts, 2, axis=0)
                            s_hi = np.percentile(c_pts, 98, axis=0)
                            s_lo[2] = min(float(s_lo[2]), float(table_z))
                            eff_box = merge_white_box(
                                eff_box,
                                {
                                    "lo": s_lo.round(4).tolist(),
                                    "hi": s_hi.round(4).tolist(),
                                    "rim_z": eff_box["rim_z"],
                                    "drop_xy": eff_box["drop_xy"],
                                },
                            )
                            box_mask_2d |= m_pix
                            continue

                    if not (wx[0] < c3[0] < wx[1] and wy[0] < c3[1] < wy[1]):
                        out_of_ws_masks.append(m_pix)
                        if diag_out is not None and (wx[0] - 0.08 < c3[0] < wx[1] + 0.05) and (wy[0] - 0.08 < c3[1] < wy[1] + 0.08):
                            diag_rejected.append(
                                {"raw_id": iid, "reason": "out_of_ws", "ctr_xy": c3[:2].round(3).tolist(), "area": area, "bbox_uv": _mask_bbox(m_pix)}
                            )
                        continue
                    if not _outside_box(c3, eff_box, pad_xy=sam_box_pad, cluster_pts=c_pts, workspace_y=wy):
                        if diag_out is not None:
                            diag_rejected.append(
                                {"raw_id": iid, "reason": "drop_box_pad", "ctr_xy": c3[:2].round(3).tolist(), "area": area, "bbox_uv": _mask_bbox(m_pix)}
                            )
                        continue

                    # For flat/thin SAM 3 objects (cards/nametags/paper), stereo occlusion near open gripper fingers
                    # can drop 50-80% of depth points even when the 2D RGB mask is 100% complete! Ray-intersect the
                    # clean RGB mask directly onto the fitted 3D tabletop plane to recover the complete 3D footprint.
                    dz_c = c_pts[:, 2] - plane_z(t_coef, c_pts[:, :2])
                    med_h_c = float(np.median(dz_c) * 1000.0)
                    p90_h_c = float(np.percentile(dz_c, 90) * 1000.0)
                    if med_h_c < 6.0 and p90_h_c < 12.0 and len(c_pts) < int(0.80 * area * 0.44):
                        m_flat_clean = m_erode & (~finger_mask_full) if finger_mask_full is not None else m_erode
                        comp = _complete_flat_mask_on_plane(
                            m_flat_clean,
                            obs,
                            t_coef,
                            z_offset_m=max(0.0, float(np.median(dz_c))),
                            workspace_x=wx,
                            workspace_y=wy,
                            exclude_box=eff_box,
                            box_pad=sam_box_pad,
                            stride=2,
                        )
                        if comp is not None:
                            r_pts, r_uc, r_vc, r_rgb = comp
                            # Keep clean flat stereo points (strip >15 mm finger stereo-bleed spikes) + ray-plane completion
                            flat_ok = np.abs(dz_c) < 0.015
                            if int(flat_ok.sum()) >= 20:
                                c_pts = np.vstack([c_pts[flat_ok], r_pts])
                                c_rgb = np.vstack([c_rgb[flat_ok], r_rgb])
                                c_uc = np.concatenate([c_uc[flat_ok], r_uc])
                                c_vc = np.concatenate([c_vc[flat_ok], r_vc])
                            else:
                                c_pts, c_uc, c_vc, c_rgb = r_pts, r_uc, r_vc, r_rgb

                    obj = summarize_cluster(
                        c_pts,
                        table_z=table_z,
                        label=f"obj_{iid}",
                        source="sam3_obj",
                        rgb=c_rgb,
                        uv=(c_uc, c_vc),
                        all_pts=pts,
                    )
                    obj.local_tz = float(plane_z(t_coef, obj.ctr_xy))
                    obj.height_mm = max(0.0, float((obj.top_z - obj.local_tz) * 1000.0))

                    # Reject whole-desk background masks or tiny specular noise (keep slender screws/bolts/pens >= 3.5x12 mm!)
                    if obj.w_thin_mm > 190.0 or obj.w_wide_mm > 245.0 or obj.w_thin_mm < 3.5 or obj.w_wide_mm < 12.0:
                        if diag_out is not None and obj.w_thin_mm <= 260.0:
                            diag_rejected.append(
                                {"raw_id": iid, "reason": "size_filter", "dims": [round(obj.w_thin_mm, 1), round(obj.w_wide_mm, 1)], "area": area, "bbox_uv": _mask_bbox(m_pix)}
                            )
                        continue
                    # Reject tiny slivers clipped by the extreme left/right FOV border (resolution-normalized 1.8%)
                    border_px = max(12.0, 0.018 * float(w_img))
                    if obj.uv_mean is not None and (obj.uv_mean[0] < border_px or obj.uv_mean[0] > w_img - border_px) and obj.w_thin_mm < 25.0:
                        out_of_ws_masks.append(m_pix)
                        if diag_out is not None:
                            diag_rejected.append(
                                {"raw_id": iid, "reason": "border_clipped", "uv": [round(float(obj.uv_mean[0]), 1), round(float(obj.uv_mean[1]), 1)], "area": area, "bbox_uv": _mask_bbox(m_pix)}
                            )
                        continue
                    # For ultra-flat masks (< 8 mm), verify real RGB foreground contrast vs surrounding TABLETOP
                    # and reject cast shadows / evening overhead glare patches (including subtly tinted shadows
                    # under colored objects where low-luminance chrominance ratios amplify sensor noise!)
                    if obj.height_mm < 8.0:
                        r_xy = np.linalg.norm(pts[:, :2] - obj.ctr_xy, axis=1)
                        ring = (
                            not_arm
                            & (np.abs(z_above_plane) < 0.006)
                            & (r_xy > max(0.055, 0.55 * obj.w_wide_mm / 1000.0))
                            & (r_xy < max(0.11, 0.55 * obj.w_wide_mm / 1000.0 + 0.05))
                        )
                        if int(ring.sum()) >= 30:
                            bg_rgb = np.median(rgb[ring].astype(np.float64), axis=0)
                            fg_rgb = np.median(c_rgb.astype(np.float64), axis=0)
                            d_rgb = float(np.linalg.norm(fg_rgb - bg_rgb))
                            d_p90_rgb = float(np.percentile(np.linalg.norm(c_rgb.astype(np.float64) - bg_rgb, axis=1), 90))
                            med_h_mm = float((obj.median_z - obj.local_tz) * 1000.0)
                            bg_lum = float(bg_rgb.mean())
                            fg_lum = float(fg_rgb.mean())
                            bg_chr = bg_rgb / (float(bg_rgb.sum()) + 1e-3)
                            fg_chr = fg_rgb / (float(fg_rgb.sum()) + 1e-3)
                            d_chr = float(np.linalg.norm(fg_chr - bg_chr))
                            fg_std = float(np.std(c_rgb.astype(np.float64)))
                            # 1. Dark smooth cast shadow: reject flat zero-height shadows (`h < 2.0 mm`) OR low/mid-contrast
                            #    shadows (`d_rgb < 55`); preserve real high-contrast jet-black screws/caps (`d_rgb >= 55, h >= 2.0 mm`)!
                            is_real_black_obj = (obj.height_mm >= 2.0 and d_rgb >= 55.0)
                            is_dark_shadow = (
                                med_h_mm <= 1.8
                                and obj.height_mm <= 6.5
                                and fg_lum <= bg_lum + 4.0
                                and fg_std < 20.0
                                and (not is_real_black_obj)
                            )
                            # 2. Achromatic tabletop shadow / blotch
                            is_achrom_shadow = (
                                med_h_mm <= 1.5
                                and fg_lum <= bg_lum + min(10.0, max(4.0, 0.22 * bg_lum))
                                and d_chr < 0.055
                                and fg_std < 24.0
                                and (not is_real_black_obj)
                            )
                            # 3. Smooth achromatic evening overhead glare / specular reflection on dark table
                            is_glare_patch = (
                                med_h_mm <= 0.9
                                and obj.height_mm <= 4.0
                                and fg_lum <= bg_lum + 32.0
                                and d_chr < 0.055
                                and fg_std < 16.0
                                and d_rgb < 54.0
                            )
                            is_cast_shadow = is_dark_shadow or is_achrom_shadow or is_glare_patch
                            eff_flat_thr = min(flat_rgb_thr, max(11.0, 0.45 * bg_lum))
                            # Multi-colored packages (e.g. yellow+black+clear blister card) may have dark median
                            # `d_rgb < eff_flat_thr` while exhibiting strong 90th-pct color contrast (`d_p90_rgb >= 44`)!
                            is_low_contrast = (d_rgb < eff_flat_thr) and (d_p90_rgb < 44.0) and (fg_std < 26.0)
                            if is_low_contrast or is_cast_shadow:
                                if diag_out is not None:
                                    diag_rejected.append(
                                        {
                                            "raw_id": iid,
                                            "reason": "cast_shadow" if is_cast_shadow else "low_contrast",
                                            "val": round(d_rgb, 1),
                                            "area": area,
                                            "bbox_uv": _mask_bbox(m_pix),
                                        }
                                    )
                                continue

                    raw_sam.append((area, m_pix, obj))

                # Second box-mask check + containment deduplication (largest whole-object masks first -> NEVER splits 1 obj into 2!)
                raw_sam.sort(key=lambda x: x[0], reverse=True)
                accepted_bboxes: list[list[int]] = []
                for area, m_pix, obj in raw_sam:
                    if box_mask_2d is not None and float((m_pix & box_mask_2d).sum()) / float(area) >= 0.25:
                        continue
                    if not _outside_box(np.array([obj.ctr_xy[0], obj.ctr_xy[1], obj.top_z]), eff_box, pad_xy=sam_box_pad, cluster_pts=obj.pts):
                        continue
                    # Suppress sub-part masks contained inside an already accepted whole-object mask
                    # (handles BOTH pixel overlap AND specular/glare holes inside bags/containers!)
                    is_subpart = False
                    max_sub = 0.0
                    bb = _mask_bbox(m_pix)
                    bb_area = max(1, (bb[2] - bb[0] + 1) * (bb[3] - bb[1] + 1))
                    for prev_m, prev_bb, prev_o in zip(accepted_masks, accepted_bboxes, clusters):
                        inter = int((m_pix & prev_m).sum())
                        ov = inter / float(area)
                        if ov > max_sub:
                            max_sub = ov
                        if ov >= min(subpart_thr, 0.42):
                            is_subpart = True
                            break
                        # 2D bbox containment + 3D XY footprint proximity catches glare-split sub-parts
                        ix0, iy0 = max(bb[0], prev_bb[0]), max(bb[1], prev_bb[1])
                        ix1, iy1 = min(bb[2], prev_bb[2]), min(bb[3], prev_bb[3])
                        if ix1 > ix0 and iy1 > iy0:
                            bb_ov = float((ix1 - ix0 + 1) * (iy1 - iy0 + 1)) / float(bb_area)
                            if bb_ov >= 0.72 and len(prev_o.pts) > 0:
                                sub_p = prev_o.pts[:: max(1, len(prev_o.pts) // 250), :2]
                                d_xy = float(np.min(np.linalg.norm(sub_p - obj.ctr_xy, axis=1)))
                                if d_xy <= 0.015:
                                    is_subpart = True
                                    max_sub = max(max_sub, bb_ov)
                                    break
                    if is_subpart:
                        if diag_out is not None:
                            diag_rejected.append(
                                {"raw_id": obj.label, "reason": "subpart_dedup", "val": round(max_sub, 2), "area": area, "bbox_uv": bb}
                            )
                        continue
                    obj.label = f"obj_{len(clusters) + 1}"
                    clusters.append(obj)
                    accepted_masks.append(m_pix)
                    accepted_bboxes.append(bb)
        except Exception:
            pass

    # 1. Explicit SAM 3 prompted instances (handles user-specified prompts not caught above)
    for prompt in extra_prompts:
        for obj in find_by_prompt(
            prompt,
            obs,
            table_z=table_z,
            exclude_box=eff_box,
            workspace_x=wx,
            workspace_y=wy,
            min_pts=20 if prompt in ("screw", "bolt", "pen", "spoon") else 55,
            allow_flat=True,
            precomputed=pre,
            table_coef=t_coef,
            embodiment=emb,
        ):
            if obj.w_thin_mm > 190.0:
                continue
            if all(np.linalg.norm(obj.ctr_xy - prev.ctr_xy) > 0.042 for prev in clusters):
                clusters.append(obj)

    # 2. Unclaimed 3D Geometry Fallback (catches anything SAM 3 missed, with RGB-bridged hole merging!)
    geo_box_pad = float(pp["geo_box_pad_xy_m"])
    geo_sam_dedup = float(pp["geo_sam_dedup_xy_m"])
    geo_ctr_dedup = float(pp["geo_ctr_dedup_m"])
    geo_halo_rgb = float(pp["geo_finger_halo_contrast_min"])
    fg_mask = (
        not_arm
        & (pts[:, 0] > wx[0])
        & (pts[:, 0] < wx[1])
        & (pts[:, 1] > wy[0])
        & (pts[:, 1] < wy[1])
        & (z_above_plane > min_height_m)
        & (z_above_plane < 0.26)
        & (~_points_in_box_mask(pts, eff_box, pad_x=geo_box_pad, pad_y_lo=max(0.025, geo_box_pad - 0.004), workspace_y=wy))
    )
    if box_mask_2d is not None:
        fg_mask &= ~binary_dilation(box_mask_2d, iterations=5)[vc, uc]
    for oow_m in out_of_ws_masks:
        # Exclude out-of-workspace SAM 3 objects (e.g. trays / mesh monitor stand on rear shelf!) with 12-px
        # stereo-bleed margin so geo fallback never spawns phantom edge ridges on the bare desk in front of them!
        fg_mask &= ~binary_dilation(oow_m, iterations=12)[vc, uc]
    for prev_m in accepted_masks:
        # Dilate SAM 3 masks by 6 px so vertical-shadow halo pixels NEVER spawn a duplicate `cluster_k`!
        fg_mask &= ~binary_dilation(prev_m, iterations=6)[vc, uc]
    # Also strip any residual 3D points within geo_sam_dedup of already-accepted SAM 3 object clouds
    if clusters:
        sam_xy = np.vstack([o.pts[:: max(1, len(o.pts) // 200), :2] for o in clusters])
        d_sam, _ = cKDTree(sam_xy).query(pts[:, :2])
        fg_mask &= d_sam > geo_sam_dedup

    fg_idx = np.flatnonzero(fg_mask)
    if len(fg_idx) >= min_pts:
        fg = pts[fg_idx]
        vox_keep = _voxel_first(fg, 0.005)
        fg_v = fg[vox_keep]
        tree = cKDTree(fg_v)
        pairs = tree.query_pairs(r=0.013, output_type="ndarray")
        if len(pairs) > 0:
            adj = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(fg_v), len(fg_v)))
            n_comp, v_labels = connected_components(adj, directed=False)
        else:
            n_comp, v_labels = len(fg_v), np.arange(len(fg_v))
        _, nn = tree.query(fg)
        p_labels = v_labels[nn]

        geo_raw: list[ObjectCluster] = []
        for k in range(n_comp):
            sel = fg_idx[p_labels == k]
            if len(sel) < min_pts:
                continue
            c_pts = pts[sel]
            c3 = np.median(c_pts, axis=0)
            if not _outside_box(c3, eff_box, pad_xy=geo_box_pad, cluster_pts=c_pts, workspace_y=wy):
                continue
            obj = summarize_cluster(
                c_pts,
                table_z=table_z,
                label=f"cluster_{len(clusters) + len(geo_raw) + 1}",
                source="geo",
                rgb=rgb[sel],
                uv=(uc[sel], vc[sel]),
                all_pts=pts,
            )
            h_plane_mm = float((obj.top_z - plane_z(t_coef, obj.ctr_xy)) * 1000.0)
            obj.local_tz = float(plane_z(t_coef, obj.ctr_xy))
            obj.height_mm = max(0.0, h_plane_mm)
            if obj.height_mm < 11.0 or obj.w_thin_mm < 12.0 or obj.w_wide_mm < 20.0 or obj.w_thin_mm > 190.0:
                continue
            # Reject tall white drop-box wall slivers sitting just outside `geo_box_pad` (e.g. oblique glance view!)
            if (
                eff_box is not None
                and obj.height_mm >= 52.0
                and obj.white_ratio >= 0.28
                and (not _outside_box(c3, eff_box, pad_xy=max(0.072, geo_box_pad + 0.030), cluster_pts=c_pts, workspace_y=wy))
            ):
                continue
            # Reject half-visible objects clipped at the outer image border (matches SAM 3 border_clipped guard!)
            w_im_g = float(img_wh[0]) if img_wh[0] > 0 else 1280.0
            h_im_g = float(img_wh[1]) if img_wh[1] > 0 else 720.0
            u_g, v_g = uc[sel], vc[sel]
            border_frac_g = float(
                ((u_g <= 10) | (u_g >= w_im_g - 11) | (v_g <= 10) | (v_g >= h_im_g - 11)).mean()
            )
            if border_frac_g > 0.14 or (
                obj.uv_mean is not None
                and (obj.uv_mean[0] <= 24 or obj.uv_mean[0] >= w_im_g - 25 or obj.uv_mean[1] <= 18 or obj.uv_mean[1] >= h_im_g - 19)
            ):
                continue
            # Reject off-table near-corner tall background hardware (workspace-relative, invariant to +X/-X layout)
            near_x_edge = (wx[1] - 0.095) if (wx[0] + wx[1]) <= 0.0 else (wx[0] + 0.095)
            is_near_base_x = (obj.ctr_xy[0] > near_x_edge) if (wx[0] + wx[1]) <= 0.0 else (obj.ctr_xy[0] < near_x_edge)
            wy_mid = 0.5 * (wy[0] + wy[1])
            wy_half = 0.5 * max(0.20, wy[1] - wy[0])
            if is_near_base_x and abs(obj.ctr_xy[1] - wy_mid) > 0.63 * wy_half and obj.height_mm > 90.0:
                continue
            # Reject bare-table stereo refraction / desk-cutout depth ghosts (resolution- & embodiment-normalized!)
            med_h_geo = float((obj.median_z - obj.local_tz) * 1000.0)
            h_img_g = float(img_wh[1]) if img_wh[1] > 0 else 720.0
            near_fg_finger = obj.uv_mean is not None and (obj.uv_mean[1] / h_img_g) > 0.68 and obj.radius_m < 0.36
            r_xy_g = np.linalg.norm(pts[:, :2] - obj.ctr_xy, axis=1)
            ring_g = (
                not_arm
                & (np.abs(z_above_plane) < 0.006)
                & (r_xy_g > max(0.045, 0.55 * obj.w_wide_mm / 1000.0))
                & (r_xy_g < max(0.105, 0.55 * obj.w_wide_mm / 1000.0 + 0.055))
            )
            if int(ring_g.sum()) >= 25:
                bg_g = np.median(rgb[ring_g].astype(np.float64), axis=0)
                fg_g = np.median(rgb[sel].astype(np.float64), axis=0)
                d_rgb_g = float(np.linalg.norm(fg_g - bg_g))
                fg_std_g = float(np.std(rgb[sel].astype(np.float64)))
                fg_chr_g = fg_g / (float(fg_g.sum()) + 1e-6)
                bg_chr_g = bg_g / (float(bg_g.sum()) + 1e-6)
                d_chr_g = float(np.linalg.norm(fg_chr_g - bg_chr_g))
                shallow_halo = (obj.height_mm < 24.0 or med_h_geo < 11.0) and fg_std_g < 22.0
                achromatic_edge_bleed = (obj.height_mm < 28.0) and (d_chr_g < 0.06) and (fg_std_g < 34.0)
                uniform_table_ghost = (obj.height_mm < 55.0) and fg_std_g < 19.0
                if d_rgb_g < geo_halo_rgb and (near_fg_finger or shallow_halo or achromatic_edge_bleed or uniform_table_ghost):
                    if diag_out is not None:
                        diag_rejected.append(
                            {
                                "raw_id": obj.label,
                                "reason": "geo_table_halo",
                                "val": round(d_rgb_g, 1),
                                "area": int(len(sel)),
                                "bbox_uv": [int(uc[sel].min()), int(vc[sel].min()), int(uc[sel].max()), int(vc[sel].max())],
                            }
                        )
                    continue
            if all(np.linalg.norm(obj.ctr_xy - prev.ctr_xy) > geo_ctr_dedup for prev in clusters):
                geo_raw.append(obj)
        clusters.extend(geo_raw)

    # Order: easiest compact rigid objects in sweet spot first; flat/thin next; wide containers last
    wide_thr = emb.gripper.max_rigid_grasp_width_mm + 3.0

    def _priority(o: ObjectCluster):
        if o.w_thin_mm > wide_thr:
            tier = 2
        elif o.height_mm < 15.0 or o.near_base:
            tier = 1
        else:
            tier = 0
        return (tier, abs(o.radius_m - 0.35))

    clusters.sort(key=_priority)
    if diag_out is not None:
        diag_out["params"] = pp
        diag_out["white_box"] = eff_box
        diag_out["rejected"] = diag_rejected
        diag_out["accepted"] = [
            {
                "label": o.label,
                "source": o.source,
                "ctr_xy": o.ctr_xy.round(4).tolist(),
                "dims_mm": [round(o.w_thin_mm, 1), round(o.w_wide_mm, 1), round(o.height_mm, 1)],
                "med_h_mm": round(float((o.median_z - o.local_tz) * 1000.0), 1),
                "n_pts": int(len(o.pts)),
                "uv_mean": [round(float(o.uv_mean[0]), 1), round(float(o.uv_mean[1]), 1)] if o.uv_mean is not None else None,
            }
            for o in clusters
        ]
    return clusters
