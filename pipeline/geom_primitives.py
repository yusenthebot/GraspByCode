"""Fine-grained 3D Point / Line-Ridge / Rim-Edge geometric primitive extraction for delicate manipulation.

Instead of crushing compact hollow caps across their full diameter or approximating curved paper strips
and crumpled bags with one coarse global box, this module decomposes an object's 3D point cloud into
fine local graspable geometric primitives:
  - `rim_edge`: raised thin perimeter wall of a hollow open-top cap, cup, bowl, or tray (one finger
                inside the hollow cavity, one outside the thin wall -> gentle rim pinch!).
  - `ridge`   : narrow elongated protruding spine / crease / paper ribbon strip (closing strictly
                perpendicular to the local ridge tangent).
  - `edge`    : protruding lifted edge / corner / flap of a paper sheet or plastic bag.
  - `peak`    : compact protruding crumple crest.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from pipeline.embodiment import GripperSpec
from pipeline.perception import ObjectCluster


@dataclass(frozen=True)
class PrimitiveConfig:
    """Embodiment-scalable geometric thresholds for fine 3D rim/ridge/edge primitive extraction."""

    # Hollow open-top rim wall detection (caps, cups, bowls, trays)
    min_rim_height_mm: float = 8.5
    max_rim_height_mm: float = 65.0
    max_rim_aspect_h_over_w: float = 1.25
    min_cavity_thin_mm: float = 20.0
    min_cavity_wide_mm: float = 24.0
    min_cavity_depth_mm: float = 4.2
    min_top_p75_delta_mm: float = 2.8
    min_top_p90_delta_mm: float = 2.2
    max_wall_thickness_mm: float = 18.0
    min_raised_sectors: int = 5
    min_opposite_pairs: int = 2
    max_compact_aspect: float = 1.50
    r_bar_compact_max: float = 0.62
    r_bar_wide_max: float = 0.55
    voxel_rim_m: float = 0.0025

    # Local protruding ridge / paper edge / peak extraction
    voxel_ridge_m: float = 0.0040
    local_radius_m: float = 0.019
    pad_clearance_offset_m: float = 0.014
    max_width_mm: float = 46.0
    min_sep_m: float = 0.026

    @classmethod
    def from_gripper(cls, gripper: GripperSpec | None = None) -> "PrimitiveConfig":
        """Adapt cavity & width ceilings automatically to any parallel `GripperSpec`."""
        if gripper is None:
            return cls()
        max_w = min(float(gripper.max_rigid_grasp_width_mm), max(44.0, 0.68 * float(gripper.max_open_m * 1000.0)))
        return cls(max_width_mm=max_w)


DEFAULT_PRIMITIVE_CONFIG = PrimitiveConfig()


@dataclass
class GeomPrimitive:
    """A single local 3D point/line-ridge/rim-edge pinch feature on an object."""

    kind: str  # "rim_edge" | "ridge" | "edge" | "peak"
    p_xy: np.ndarray  # (2,) 3D anchor XY on real object material
    z_peak_m: float  # local 95th-percentile height (base frame)
    z_local_m: float  # local 75th-percentile height (base frame)
    h_peak_mm: float  # height above table_z
    h_local_mm: float  # local 75th-pct height above table_z
    tangent_xy: np.ndarray  # (2,) unit vector ALONG the ridge/edge line
    normal_xy: np.ndarray  # (2,) unit vector ACROSS the ridge/edge (gripper closing axis!)
    w_local_mm: float  # true local wall/ridge thickness along normal_xy
    span_mm: float  # local length along tangent_xy
    open_score: float  # 0..1 two-sided finger clearance score
    score: float  # overall geometric pinch quality score


def _voxel_downsample_3d(pts: np.ndarray, cell_m: float = 0.0035) -> np.ndarray:
    if len(pts) <= 60:
        return pts
    keys = np.floor(pts / float(cell_m)).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx]


def detect_hollow_rim_primitives(
    obj: ObjectCluster,
    table_z: float,
    max_primitives: int = 3,
    env_tree: cKDTree | None = None,
    config: PrimitiveConfig | None = None,
) -> list[GeomPrimitive]:
    """Detect raised thin perimeter walls on hollow open-top caps, cups, bowls, or trays purely from 3D depth.

    Works on BOTH small bottle caps (diameter 26-65 mm) AND wide containers (> 65 mm):
    checks whether the outer rim ring sits clearly higher than the hollow center cavity (or center is empty),
    then extracts delicate thin-wall radial pinch poses (one finger inside cavity, one outside wall!).
    """
    cfg = config or DEFAULT_PRIMITIVE_CONFIG
    pts = obj.pts
    if len(pts) < 35 or obj.height_mm < cfg.min_rim_height_mm or obj.height_mm > cfg.max_rim_height_mm:
        return []
    # Reject tall standing boxes/tins/bottles (h / w_wide > 1.25) so beveled tops never mimic hollow bottle caps!
    if (obj.height_mm / max(obj.w_wide_mm, 1.0)) > cfg.max_rim_aspect_h_over_w:
        return []
    # Need enough cavity width for one fingertip to enter cleanly inside the hollow rim
    if min(obj.w_thin_mm, obj.w_wide_mm) < cfg.min_cavity_thin_mm or max(obj.w_thin_mm, obj.w_wide_mm) < cfg.min_cavity_wide_mm:
        return []
    # Reject elongated compact C/L-brackets (e.g. 31x53mm metal bracket, aspect=1.71) that aren't true caps/cups!
    if max(obj.w_thin_mm, obj.w_wide_mm) <= 65.0:
        if (max(obj.w_thin_mm, obj.w_wide_mm) / max(min(obj.w_thin_mm, obj.w_wide_mm), 1.0)) > cfg.max_compact_aspect:
            return []

    vpts = _voxel_downsample_3d(pts, cell_m=cfg.voxel_rim_m)
    xy = vpts[:, :2]
    z = vpts[:, 2]
    # Use XY bounding midpoint as cavity center (immune to one-sided camera density bias!)
    ctr = np.array(
        [0.5 * (float(np.percentile(xy[:, 0], 4)) + float(np.percentile(xy[:, 0], 96))),
         0.5 * (float(np.percentile(xy[:, 1], 4)) + float(np.percentile(xy[:, 1], 96)))],
        dtype=np.float64,
    )
    rel = xy - ctr
    rad = np.linalg.norm(rel, axis=1)
    r_max = float(np.percentile(rad, 95))
    if r_max < 0.012:
        return []

    inner = rad < 0.50 * r_max
    outer = rad >= 0.58 * r_max
    if int(outer.sum()) < 16:
        return []

    z_outer_90 = float(np.percentile(z[outer], 90))
    h_rim_mm = float((z_outer_90 - table_z) * 1000.0)
    if h_rim_mm < cfg.min_rim_height_mm:
        return []

    # Hollow-cavity geometric test:
    # Either center has very few points (open through-ring/hollow cup shadow) OR center sits clearly below rim!
    if int(inner.sum()) < 6:
        cavity_depth_mm = h_rim_mm
        z_inner_ref = table_z + 0.002
    else:
        z_inner_50 = float(np.percentile(z[inner], 50))
        z_inner_75 = float(np.percentile(z[inner], 75))
        z_inner_90 = float(np.percentile(z[inner], 90))
        cavity_depth_mm = float((z_outer_90 - z_inner_50) * 1000.0)
        z_inner_ref = z_inner_50
        # Top-surface vs top-surface check (z_outer_90 - z_inner_90) guarantees a TRUE depression/cavity
        # and rejects solid flat-top/volumetric blocks where inner_90 == outer_90 even if inner_50 < outer_90!
        if (
            cavity_depth_mm < cfg.min_cavity_depth_mm
            or (z_outer_90 - z_inner_75) * 1000.0 < cfg.min_top_p75_delta_mm
            or (z_outer_90 - z_inner_90) * 1000.0 < cfg.min_top_p90_delta_mm
        ):
            return []

    # Isolate raised rim ring points and verify perimeter coverage
    rim_z_thr = max(
        table_z + 0.006,
        z_inner_ref + max(0.0028, 0.45 * cavity_depth_mm / 1000.0),
        z_outer_90 - max(0.008, 0.50 * cavity_depth_mm / 1000.0),
    )
    rim_mask = outer & (z >= rim_z_thr)
    rim_pts = vpts[rim_mask]
    if len(rim_pts) < 10:
        return []

    ang = np.arctan2(rim_pts[:, 1] - ctr[1], rim_pts[:, 0] - ctr[0])
    sector_occ = [
        int(((ang >= (-np.pi + k * np.pi / 4.0)) & (ang < (-np.pi + (k + 1) * np.pi / 4.0))).sum()) >= 2
        for k in range(8)
    ]
    n_raised_sectors = sum(1 for occ in sector_occ if occ)
    n_opposite_pairs = sum(1 for k in range(4) if sector_occ[k] and sector_occ[k + 4])
    # True hollow caps/cups/trays enclose a cavity on diametrically opposite sides (>=2 opposite pairs, >=5 octants);
    # C-shaped / L-shaped rigid brackets only occupy one arc (0-1 opposite pairs) and MUST use antipodal grasping!
    r_bar = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean()))
    r_bar_max = cfg.r_bar_compact_max if max(obj.w_thin_mm, obj.w_wide_mm) <= 65.0 else cfg.r_bar_wide_max
    if n_raised_sectors < cfg.min_raised_sectors or n_opposite_pairs < cfg.min_opposite_pairs or r_bar > r_bar_max:
        return []
    out: list[GeomPrimitive] = []
    for k in range(8):
        a0 = -np.pi + k * (2.0 * np.pi / 8.0)
        a1 = a0 + (2.0 * np.pi / 8.0)
        sec = rim_pts[(ang >= a0) & (ang < a1)]
        if len(sec) < 3:
            continue
        p_rim = np.median(sec[:, :2], axis=0)
        n_rad = p_rim - ctr
        rn = float(np.linalg.norm(n_rad))
        if rn < 0.010:
            continue
        n_rad /= rn  # radial normal across thin rim wall (gripper closing axis!)
        t_tan = np.array([-n_rad[1], n_rad[0]], dtype=np.float64)

        # Measure radial thickness of the rim wall at this sector (strictly on the SAME side of the cavity!)
        rel_p = rim_pts[:, :2] - p_rim
        same_side = ((rim_pts[:, :2] - ctr) @ n_rad) > 0.2 * rn
        d_tan = np.abs(rel_p @ t_tan)
        wall_sl = rim_pts[same_side & (d_tan <= min(0.012, 0.55 * rn))]
        if len(wall_sl) < 3:
            wall_sl = sec
        r_proj = (wall_sl[:, :2] - p_rim) @ n_rad
        w_wall_mm = max(2.0, float((np.percentile(r_proj, 95) - np.percentile(r_proj, 5)) * 1000.0))
        if w_wall_mm > cfg.max_wall_thickness_mm:
            continue

        z_pk = float(np.percentile(wall_sl[:, 2], 95))
        z_lc = float(np.percentile(wall_sl[:, 2], 75))
        # Prefer rims with comfortable reach & external clearance (front/side rims closest to arm sweet spot!)
        ext_pen = 0.0
        if env_tree is not None:
            p_out = p_rim + 0.018 * n_rad
            d_ext = float(env_tree.query(np.array([p_out[0], p_out[1], max(table_z + 0.015, z_lc)]))[0])
            if d_ext < 0.038:
                ext_pen = (0.038 - d_ext) / 0.038
        # Strongly prefer rims facing toward robot base origin (orientation-agnostic +X/-X/+Y/-Y) & workspace center
        ctr_n = float(np.linalg.norm(ctr))
        to_base = (-ctr / ctr_n) if ctr_n > 1e-4 else np.array([1.0, 0.0], dtype=np.float64)
        base_pref = 0.50 * float(np.dot(n_rad, to_base)) - 0.60 * abs(float(p_rim[0] * to_base[1] - p_rim[1] * to_base[0]))
        score = 4.6 + 0.8 * min(cavity_depth_mm, 25.0) / 25.0 + 0.6 * (1.0 - w_wall_mm / 20.0) + base_pref - 2.0 * ext_pen
        out.append(
            GeomPrimitive(
                kind="rim_edge",
                p_xy=p_rim.astype(np.float64),
                z_peak_m=z_pk,
                z_local_m=z_lc,
                h_peak_mm=max(0.0, float((z_pk - table_z) * 1000.0)),
                h_local_mm=max(0.0, float((z_lc - table_z) * 1000.0)),
                tangent_xy=t_tan,
                normal_xy=n_rad,
                w_local_mm=w_wall_mm,
                span_mm=max(12.0, 0.5 * r_max * 1000.0),
                open_score=0.95,
                score=score,
            )
        )

    out.sort(key=lambda g: g.score, reverse=True)
    selected: list[GeomPrimitive] = []
    min_sep = max(0.018, 0.75 * r_max)
    for pr in out:
        if all(float(np.linalg.norm(pr.p_xy - prev.p_xy)) >= min_sep for prev in selected):
            selected.append(pr)
            if len(selected) >= max_primitives:
                break
    return selected


def extract_3d_primitives(
    obj: ObjectCluster,
    table_z: float,
    max_width_mm: float | None = None,
    max_primitives: int = 4,
    min_sep_m: float | None = None,
    env_tree: cKDTree | None = None,
    config: PrimitiveConfig | None = None,
) -> list[GeomPrimitive]:
    """Decompose `obj.pts` into ranked local 3D rim_edge / ridge / edge / peak primitives for delicate pinching."""
    cfg = config or DEFAULT_PRIMITIVE_CONFIG
    w_lim = cfg.max_width_mm if max_width_mm is None else float(max_width_mm)
    sep_m = cfg.min_sep_m if min_sep_m is None else float(min_sep_m)
    pts = obj.pts
    if len(pts) < 18:
        return []

    # 0. First check if this object has a hollow open-top rim (bottle cap, bowl, cup, container) -> delicate rim_edge!
    rim_prims = detect_hollow_rim_primitives(
        obj, table_z=table_z, max_primitives=min(3, max_primitives), env_tree=env_tree, config=cfg
    )

    vpts = _voxel_downsample_3d(pts, cell_m=cfg.voxel_ridge_m)
    if len(vpts) < 12:
        vpts = pts
    xy = vpts[:, :2]
    z = vpts[:, 2]
    z_ab = z - float(table_z)
    tree_xy = cKDTree(xy)

    # 1. Build a diverse set of up to 18 seed points:
    #    - Top elevation peaks (protruding paper edges, folds, rims, creases)
    #    - Farthest-point skeleton coverage across the entire 2D shape (covers EVERY arm of a Z-ribbon or bag!)
    n_v = len(vpts)
    top_k = min(6, n_v)
    top_idx = np.argsort(z_ab)[-top_k:][::-1].tolist()

    fps_idx = [top_idx[0]]
    min_d2 = np.sum((xy - xy[fps_idx[0]]) ** 2, axis=1)
    for _ in range(min(12, n_v - 1)):
        nxt = int(np.argmax(min_d2))
        if min_d2[nxt] < 0.015 ** 2:
            break
        fps_idx.append(nxt)
        d2_new = np.sum((xy - xy[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    seed_ids: list[int] = []
    for idx in top_idx + fps_idx:
        if idx not in seed_ids:
            seed_ids.append(idx)

    raw_prims: list[GeomPrimitive] = list(rim_prims)
    r_loc = cfg.local_radius_m

    for sid in seed_ids:
        p0 = xy[sid]
        nb = tree_xy.query_ball_point(p0, r=r_loc)
        if len(nb) < 6:
            continue
        loc_pts = vpts[nb]
        loc_xy = loc_pts[:, :2]
        loc_z = loc_pts[:, 2]

        z_cut = float(np.percentile(loc_z, 45))
        up = loc_z >= z_cut - 0.0025
        u_xy = loc_xy[up] if int(up.sum()) >= 6 else loc_xy
        u_z = loc_z[up] if int(up.sum()) >= 6 else loc_z

        c_xy = np.median(u_xy, axis=0)
        d_mat, _ = tree_xy.query(c_xy)
        if d_mat > 0.007:
            _, nn_i = tree_xy.query(c_xy)
            c_xy = xy[int(nn_i)]

        rel = u_xy - c_xy
        if len(rel) >= 4:
            cov = np.cov(rel.T)
            _, evecs = np.linalg.eigh(cov)
            n_xy = evecs[:, 0] / (float(np.linalg.norm(evecs[:, 0])) + 1e-12)
            t_xy = evecs[:, 1] / (float(np.linalg.norm(evecs[:, 1])) + 1e-12)
        else:
            n_xy = obj.thin_xy.copy()
            t_xy = obj.wide_xy.copy()

        rel_all = xy - c_xy
        in_slice = (np.abs(rel_all @ t_xy) <= 0.016) & (np.abs(rel_all @ n_xy) <= 0.032)
        sl_pts = vpts[in_slice]
        if len(sl_pts) < 6:
            continue
        z_peak = float(np.percentile(u_z, 95))
        z_loc = float(np.percentile(u_z, 75))
        h_peak_mm = max(0.0, float((z_peak - table_z) * 1000.0))
        h_loc_mm = max(0.0, float((z_loc - table_z) * 1000.0))
        if h_peak_mm >= 18.0:
            # Isolate upper 18 mm crest on puffy bags/paper so the wider bag base below never rejects a crisp top fold!
            sl_hi = sl_pts[sl_pts[:, 2] >= max(table_z + 0.008, z_peak - 0.018)]
            if len(sl_hi) >= 6:
                sl_pts = sl_hi

        proj_n = (sl_pts[:, :2] - c_xy) @ n_xy
        proj_t = (sl_pts[:, :2] - c_xy) @ t_xy
        n_lo, n_hi = float(np.percentile(proj_n, 4)), float(np.percentile(proj_n, 96))
        t_lo, t_hi = float(np.percentile(proj_t, 5)), float(np.percentile(proj_t, 95))
        w_local_mm = max(2.0, (n_hi - n_lo) * 1000.0)
        span_mm = max(4.0, (t_hi - t_lo) * 1000.0)
        if w_local_mm > w_lim:
            continue

        c_mid = c_xy + 0.5 * (n_lo + n_hi) * n_xy
        if tree_xy.query(c_mid)[0] <= 0.007:
            c_xy = c_mid

        # Two-sided finger-pad openness check at +/- (0.5*w_local + pad_clearance_offset_m) along `n_xy`
        pad_off = 0.5 * (w_local_mm / 1000.0) + cfg.pad_clearance_offset_m
        z_block_thr = max(table_z + 0.007, z_loc - 0.012)
        side_open = []
        for sgn in (1.0, -1.0):
            p_side = c_xy + sgn * pad_off * n_xy
            nb_s = tree_xy.query_ball_point(p_side, r=0.011)
            if not nb_s:
                side_open.append(1.0)
            else:
                n_blk = int((z[nb_s] >= z_block_thr).sum())
                side_open.append(max(0.0, 1.0 - n_blk / 6.0))
        open_both = 0.5 * (side_open[0] + side_open[1])
        if min(side_open[0], side_open[1]) < 0.25 and w_local_mm > 22.0:
            continue

        ext_pen = 0.0
        if env_tree is not None:
            d_ext = float(env_tree.query(np.array([c_xy[0], c_xy[1], max(table_z + 0.02, z_loc)]))[0])
            if d_ext < 0.045:
                ext_pen = (0.045 - d_ext) / 0.045

        aspect = span_mm / max(w_local_mm, 6.0)
        if aspect >= 1.40 and w_local_mm <= 36.0:
            kind = "ridge"
        elif h_peak_mm >= 12.0 and (abs(side_open[0] - side_open[1]) >= 0.25 or (open_both >= 0.75 and w_local_mm <= 28.0)):
            kind = "edge"
        else:
            kind = "peak"

        h_term = min(h_peak_mm, 55.0) / 55.0
        w_term = max(0.0, 1.0 - w_local_mm / 52.0)
        kind_bonus = 0.30 if kind in ("ridge", "edge") else 0.0
        # Prefer substantial standing folds/edges (h_local >= 12 mm) over razor-thin trailing corners barely grazing table
        standing_bonus = 0.40 if h_loc_mm >= 12.0 else (0.15 if h_loc_mm >= 7.0 else -0.25)
        score = 2.0 * open_both + 2.0 * h_term + 0.9 * w_term + kind_bonus + standing_bonus - 1.8 * ext_pen

        raw_prims.append(
            GeomPrimitive(
                kind=kind,
                p_xy=c_xy.astype(np.float64),
                z_peak_m=z_peak,
                z_local_m=z_loc,
                h_peak_mm=h_peak_mm,
                h_local_mm=h_loc_mm,
                tangent_xy=t_xy.astype(np.float64),
                normal_xy=n_xy.astype(np.float64),
                w_local_mm=w_local_mm,
                span_mm=span_mm,
                open_score=open_both,
                score=score,
            )
        )

    # Always prioritize genuine hollow `rim_edge` primitives ahead of generic corner ridges
    raw_prims.sort(key=lambda g: (1 if g.kind == "rim_edge" else 0, g.score), reverse=True)
    selected: list[GeomPrimitive] = []
    for pr in raw_prims:
        sep_req = 0.018 if pr.kind == "rim_edge" else sep_m
        if all(float(np.linalg.norm(pr.p_xy - prev.p_xy)) >= sep_req for prev in selected):
            selected.append(pr)
            if len(selected) >= max_primitives:
                break
    return selected


__all__ = [
    "DEFAULT_PRIMITIVE_CONFIG",
    "GeomPrimitive",
    "PrimitiveConfig",
    "detect_hollow_rim_primitives",
    "extract_3d_primitives",
]
