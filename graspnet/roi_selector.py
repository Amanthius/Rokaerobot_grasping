# -*- coding: utf-8 -*-
"""
2D-3D 视锥 ROI 点云裁剪与非对称深度门控选择器

设计目的：
1. 解决全局点云下小目标采样点稀疏的问题（在裁剪后的高密局部点云上推理）。
2. 解决 2D 检测框视锥穿透问题：以物体前表面核心区深度中位数 z_obj 为锚点，
   采用前紧 (-6cm) 后宽 (+12cm) 的非对称深度门控，兼顾大物体侧后方抓点与背景桌面拦截。
3. 核心几何函数仅依赖 NumPy，不强依赖 Open3D，便于离线单元测试与跨平台验证。
"""

import numpy as np

try:
    import open3d as o3d
except ImportError:
    o3d = None

CORE_BOX_SHRINK = 0.25

ROI_PAD_PX = 30
ROI_DEPTH_FRONT_MARGIN = 0.15
ROI_DEPTH_BACK_MARGIN = 0.20
MIN_ROI_POINTS = 128

GATE_BOX_PAD_PX = 15
GATE_DEPTH_FRONT_TOL = 0.06
GATE_DEPTH_BACK_TOL = 0.12


def estimate_object_depth(
    depth_m,
    bbox,
    core_shrink=CORE_BOX_SHRINK,
    min_valid_depth=0.10,
    max_valid_depth=2.0,
):
    """
    从米制深度图中估计目标物体前表面的核心区深度中位数 (单位: 米)。
    优先取内缩 core_shrink 的核心子窗口以抵抗边缘背景干扰；若有效像素不足则回退全框。
    """
    if depth_m is None:
        return None
    depth_arr = np.asarray(depth_m, dtype=np.float64)
    if depth_arr.ndim != 2:
        return None

    h, w = depth_arr.shape
    x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h, y1))
    y2 = max(0, min(h, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    box_w = x2 - x1
    box_h = y2 - y1
    dx = int(round(box_w * core_shrink))
    dy = int(round(box_h * core_shrink))

    cx1 = min(x2 - 1, x1 + dx)
    cx2 = max(cx1 + 1, x2 - dx)
    cy1 = min(y2 - 1, y1 + dy)
    cy2 = max(cy1 + 1, y2 - dy)

    core_patch = depth_arr[cy1:cy2, cx1:cx2]
    core_valid = core_patch[
        np.isfinite(core_patch)
        & (core_patch > min_valid_depth)
        & (core_patch < max_valid_depth)
    ]
    if core_valid.size >= 10:
        return float(np.median(core_valid))

    full_patch = depth_arr[y1:y2, x1:x2]
    full_valid = full_patch[
        np.isfinite(full_patch)
        & (full_patch > min_valid_depth)
        & (full_patch < max_valid_depth)
    ]
    if full_valid.size >= 10:
        return float(np.median(full_valid))

    return None


def crop_frustum_point_cloud(
    points,
    colors,
    K,
    bbox,
    z_obj=None,
    pad_px=ROI_PAD_PX,
    front_margin=ROI_DEPTH_FRONT_MARGIN,
    back_margin=ROI_DEPTH_BACK_MARGIN,
):
    """
    基于相机内参 K 与 2D 检测框，裁剪局部高密视锥点云（可选叠加粗深度窗）。
    返回: (roi_points, roi_colors)
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        empty_pts = pts[:0] if pts.ndim == 2 else np.zeros((0, 3), dtype=np.float64)
        empty_cols = None if colors is None else np.asarray(colors)[:0]
        return empty_pts, empty_cols

    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]

    z = pts[:, 2]
    valid_z = np.isfinite(z) & (z > 1e-6)

    u = np.empty(len(pts), dtype=np.float64)
    v = np.empty(len(pts), dtype=np.float64)
    u.fill(-1.0)
    v.fill(-1.0)

    if np.any(valid_z):
        z_v = z[valid_z]
        u[valid_z] = K_mat[0, 0] * (pts[valid_z, 0] / z_v) + K_mat[0, 2]
        v[valid_z] = K_mat[1, 1] * (pts[valid_z, 1] / z_v) + K_mat[1, 2]

    mask = (
        valid_z
        & (u >= (x1 - pad_px))
        & (u <= (x2 + pad_px))
        & (v >= (y1 - pad_px))
        & (v <= (y2 + pad_px))
    )

    if z_obj is not None:
        z_min = max(0.05, float(z_obj) - float(front_margin))
        z_max = float(z_obj) + float(back_margin)
        mask = mask & (z >= z_min) & (z <= z_max)

    roi_pts = pts[mask]
    roi_cols = np.asarray(colors)[mask] if colors is not None else None
    return roi_pts, roi_cols


def crop_open3d_point_cloud(
    pcd,
    K,
    bbox,
    z_obj=None,
    pad_px=ROI_PAD_PX,
    front_margin=ROI_DEPTH_FRONT_MARGIN,
    back_margin=ROI_DEPTH_BACK_MARGIN,
):
    """
    Open3D PointCloud 视锥裁剪封装。
    返回: (roi_pcd, point_count)
    """
    if pcd is None or o3d is None:
        return None, 0

    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors) if pcd.has_colors() else None
    roi_pts, roi_cols = crop_frustum_point_cloud(
        pts,
        cols,
        K,
        bbox,
        z_obj=z_obj,
        pad_px=pad_px,
        front_margin=front_margin,
        back_margin=back_margin,
    )

    roi_pcd = o3d.geometry.PointCloud()
    roi_pcd.points = o3d.utility.Vector3dVector(roi_pts)
    if roi_cols is not None and len(roi_cols) == len(roi_pts):
        roi_pcd.colors = o3d.utility.Vector3dVector(roi_cols)
    return roi_pcd, int(len(roi_pts))


def select_grasp_in_roi(
    grasps,
    K,
    bbox,
    z_obj=None,
    box_pad_px=GATE_BOX_PAD_PX,
    front_tol=GATE_DEPTH_FRONT_TOL,
    back_tol=GATE_DEPTH_BACK_TOL,
):
    """
    在已按置信度排序的抓取候选集中，结合 2D 投影框与非对称深度门控筛选最佳抓取。
    返回: (best_grasp_or_None, stats_dict)
    """
    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]

    stats = {
        "total": 0,
        "behind_cam": 0,
        "outside_2d_box": 0,
        "depth_rejected": 0,
        "z_obj": z_obj,
    }

    for g in grasps:
        stats["total"] += 1
        pt = np.asarray(g.translation, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(pt)) or pt[2] <= 1e-6:
            stats["behind_cam"] += 1
            continue

        px = (K_mat @ pt.reshape(3, 1)).flatten()
        u = float(px[0] / px[2])
        v = float(px[1] / px[2])

        if not (
            (x1 - box_pad_px <= u <= x2 + box_pad_px)
            and (y1 - box_pad_px <= v <= y2 + box_pad_px)
        ):
            stats["outside_2d_box"] += 1
            continue

        if z_obj is not None:
            z_min = float(z_obj) - float(front_tol)
            z_max = float(z_obj) + float(back_tol)
            if not (z_min <= pt[2] <= z_max):
                stats["depth_rejected"] += 1
                continue

        return g, stats

    return None, stats
