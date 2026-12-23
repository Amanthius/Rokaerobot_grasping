# -*- coding: utf-8 -*-
"""
三级物理二分诊断探针 (Three-Stage Physical Bisection Probes)

1. 起飞前自检 (Preflight Check):
   校验手眼矩阵 SO(3) 合法性与尺度、3D 安全围栏与放置点自洽性、LLM 密钥与 YOLO 服务健康状态。
2. 视觉黑匣子快照 (Visual Debug Snapshot):
   在 WSL2 无头环境下将 YOLO 2D 框、测深核心区、被深度锁拦截的红点与最终命中抓点渲染至 JPEG。
3. 标定指哪打哪验算 (Board Touch Test):
   剔除 YOLO 与 GraspNet 干扰，直接通过手眼矩阵计算棋盘格原点正上方 5cm 悬停位姿，
   配合直尺实测快速锁定偏差来源（标定矩阵 vs TCP_Z_OFFSET）。
"""

import argparse
import os
import sys
import numpy as np
import requests

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None
    ImageDraw = None

try:
    import cv2
except ImportError:
    cv2 = None

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _derive_yolo_health_url():
    detect_url = os.getenv("YOLO_SERVER_URL", "http://127.0.0.1:5000/detect").strip()
    if detect_url.endswith("/detect"):
        return detect_url[:-len("/detect")] + "/health"
    return detect_url.rstrip("/") + "/health"


def run_preflight_check(
    hand_eye_path=os.path.join("config", "hand_eye_result.txt"),
    tcp_z_offset=0.20,
    workspace_bounds=None,
    drop_pose_xyz=None,
    yolo_health_url=None,
    api_key_file=os.path.join("config", "keys.txt"),
    check_network=True,
):
    """
    第 1 级探针：真机上电前全链路配置与环境自检。
    返回: {"passed": bool, "items": [{"name": str, "status": "PASS|WARN|FAIL", "detail": str}, ...]}
    """
    from robot_grasping import (
        DROP_POSE_XYZ,
        WORKSPACE_BOUNDS,
        check_pose_safety,
        rokae_pose_to_matrix,
    )

    bounds = WORKSPACE_BOUNDS if workspace_bounds is None else workspace_bounds
    drop_pose = DROP_POSE_XYZ if drop_pose_xyz is None else drop_pose_xyz
    health_url = _derive_yolo_health_url() if yolo_health_url is None else yolo_health_url
    items = []

    # 1. 手眼标定矩阵校验
    if not os.path.exists(hand_eye_path):
        items.append({
            "name": "hand_eye_matrix",
            "status": "FAIL",
            "detail": f"未找到标定文件 {hand_eye_path}，请先运行 calibration.py",
        })
    else:
        try:
            mat = np.loadtxt(hand_eye_path, dtype=np.float64)
            if mat.shape != (4, 4):
                raise ValueError(f"维度错误 {mat.shape}，期望 (4, 4)")
            if not np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-3):
                raise ValueError(f"齐次矩阵底行非法: {mat[3, :]}")
            rot = mat[:3, :3]
            if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-2) or abs(np.linalg.det(rot) - 1.0) > 1e-2:
                raise ValueError("旋转子矩阵非合法 SO(3)")
            dist_mm = float(np.linalg.norm(mat[:3, 3]) * 1000.0)
            if dist_mm > 350.0:
                items.append({
                    "name": "hand_eye_matrix",
                    "status": "WARN",
                    "detail": f"矩阵合法，但相机距法兰平移偏大 ({dist_mm:.1f} mm > 350 mm)，请核对单位是否为米",
                })
            else:
                items.append({
                    "name": "hand_eye_matrix",
                    "status": "PASS",
                    "detail": f"4x4 SO(3) 合法，相机距法兰 {dist_mm:.1f} mm",
                })
        except Exception as e:
            items.append({
                "name": "hand_eye_matrix",
                "status": "FAIL",
                "detail": f"标定矩阵校验失败: {e}",
            })

    # 2. 3D 电子围栏与预设放置点自洽性
    try:
        T_drop_flange = rokae_pose_to_matrix(drop_pose)
        T_flange_tcp = np.eye(4, dtype=np.float64)
        T_flange_tcp[2, 3] = float(tcp_z_offset)
        T_drop_tcp = T_drop_flange @ T_flange_tcp
        ok, reason = check_pose_safety(T_drop_flange, T_drop_tcp, bounds)
        if ok:
            items.append({
                "name": "workspace_and_drop_pose",
                "status": "PASS",
                "detail": f"DROP_POSE_XYZ 与 TCP_Z_OFFSET={tcp_z_offset:.2f}m 处于围栏安全区内",
            })
        else:
            items.append({
                "name": "workspace_and_drop_pose",
                "status": "FAIL",
                "detail": f"放置点越界: {reason}",
            })
    except Exception as e:
        items.append({
            "name": "workspace_and_drop_pose",
            "status": "FAIL",
            "detail": f"围栏校验异常: {e}",
        })

    # 3. LLM API 密钥检查
    env_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    file_key = ""
    if not env_key and os.path.exists(api_key_file):
        try:
            with open(api_key_file, "r", encoding="utf-8") as f:
                file_key = f.read().strip()
        except OSError:
            file_key = ""

    if env_key:
        items.append({"name": "llm_api_key", "status": "PASS", "detail": "已配置环境变量 DEEPSEEK_API_KEY"})
    elif file_key:
        items.append({"name": "llm_api_key", "status": "PASS", "detail": f"已从 {api_key_file} 读取密钥（建议迁移至环境变量）"})
    else:
        items.append({"name": "llm_api_key", "status": "WARN", "detail": "未检测到 DEEPSEEK_API_KEY，自然语言规划不可用"})

    # 4. YOLO-World 视觉检测服务连通性
    if check_network:
        try:
            resp = requests.get(health_url, timeout=1.5)
            if resp.status_code == 200:
                items.append({"name": "yolo_service", "status": "PASS", "detail": f"服务在线 ({health_url})"})
            else:
                items.append({"name": "yolo_service", "status": "WARN", "detail": f"服务返回 HTTP {resp.status_code} ({health_url})"})
        except Exception as e:
            items.append({"name": "yolo_service", "status": "WARN", "detail": f"服务未响应 ({health_url}): {e}；真机前请先启动 yolo_world.py"})

    passed = all(it["status"] != "FAIL" for it in items)
    return {"passed": passed, "items": items}


def format_preflight_report(report):
    """格式化起飞前自检报告"""
    lines = ["=" * 56, "  ROKAE 视觉抓取系统 · 起飞前自检报告 (Preflight)", "=" * 56]
    for it in report.get("items", []):
        lines.append(f"[{it['status']:4s}] {it['name']}: {it['detail']}")
    lines.append("-" * 56)
    lines.append(f"总体结论: {'PASS (可进入真机低速联调)' if report.get('passed') else 'FAIL (存在阻断项，严禁上电)'}")
    lines.append("=" * 56)
    return "\n".join(lines)


def render_grasp_debug_snapshot(
    color_bgr,
    K,
    bbox,
    candidates=(),
    best_grasp=None,
    z_obj=None,
    out_path=os.path.join("logs", "latest_grasp_debug.jpg"),
    front_tol=0.06,
    back_tol=0.12,
    box_pad_px=15,
    core_shrink=0.25,
):
    """
    第 2 级探针：WSL2 友好的无头视觉黑匣子快照渲染器。
    标注 YOLO 检测框、核心测深区、被深度锁拦截的红点以及最终命中的绿十字抓点。
    """
    if color_bgr is None:
        return None

    img_arr = np.asarray(color_bgr, dtype=np.uint8)
    if img_arr.ndim != 3 or img_arr.shape[2] < 3:
        return None

    parent_dir = os.path.dirname(out_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
    x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
    dx = int(round((x2 - x1) * core_shrink))
    dy = int(round((y2 - y1) * core_shrink))
    cx1, cx2 = min(x2 - 1, x1 + dx), max(x1 + 1, x2 - dx)
    cy1, cy2 = min(y2 - 1, y1 + dy), max(y1 + 1, y2 - dy)

    if Image is not None and ImageDraw is not None:
        rgb = img_arr[:, :, :3][:, :, ::-1].copy()
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)

        # 1. YOLO 检测框 (青蓝) 与核心测深内框 (浅黄)
        draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 255), width=2)
        draw.rectangle([cx1, cy1, cx2, cy2], outline=(255, 220, 0), width=1)

        if z_obj is not None:
            header = f"ROI z_obj={z_obj:.3f}m | gate=[{z_obj - front_tol:.3f}, {z_obj + back_tol:.3f}]m"
        else:
            header = "ROI z_obj=N/A (depth gate off)"
        draw.text((10, 10), header, fill=(0, 255, 255))

        # 2. 绘制前 50 个候选抓点投影状态
        for g in list(candidates)[:50]:
            pt = np.asarray(g.translation, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(pt)) or pt[2] <= 1e-6:
                continue
            px = (K_mat @ pt.reshape(3, 1)).flatten()
            u, v = int(round(px[0] / px[2])), int(round(px[1] / px[2]))

            in_2d = (x1 - box_pad_px <= u <= x2 + box_pad_px) and (y1 - box_pad_px <= v <= y2 + box_pad_px)
            if not in_2d:
                draw.ellipse([u - 2, v - 2, u + 2, v + 2], fill=(150, 150, 150))
            elif z_obj is not None and not (z_obj - front_tol <= pt[2] <= z_obj + back_tol):
                # 被非对称深度锁拦截的穿透点：红点 + X
                draw.ellipse([u - 4, v - 4, u + 4, v + 4], fill=(255, 50, 50))
                draw.line([u - 5, v - 5, u + 5, v + 5], fill=(255, 50, 50), width=2)
                draw.line([u - 5, v + 5, u + 5, v - 5], fill=(255, 50, 50), width=2)
            else:
                draw.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(255, 180, 0))

        # 3. 绘制最终命中抓点：亮绿圆环 + 十字准星 + 接近轴方向线
        if best_grasp is not None:
            pt = np.asarray(best_grasp.translation, dtype=np.float64).reshape(3)
            if np.all(np.isfinite(pt)) and pt[2] > 1e-6:
                px = (K_mat @ pt.reshape(3, 1)).flatten()
                ub, vb = int(round(px[0] / px[2])), int(round(px[1] / px[2]))
                draw.ellipse([ub - 8, vb - 8, ub + 8, vb + 8], outline=(0, 255, 80), width=2)
                draw.line([ub - 12, vb, ub + 12, vb], fill=(0, 255, 80), width=2)
                draw.line([ub, vb - 12, ub, vb + 12], fill=(0, 255, 80), width=2)

                if hasattr(best_grasp, "rotation_matrix"):
                    approach = np.asarray(best_grasp.rotation_matrix, dtype=np.float64)[:, 0]
                    pt_tip = pt + 0.05 * approach
                    if pt_tip[2] > 1e-6:
                        px_tip = (K_mat @ pt_tip.reshape(3, 1)).flatten()
                        ut, vt = int(round(px_tip[0] / px_tip[2])), int(round(px_tip[1] / px_tip[2]))
                        draw.line([ub, vb, ut, vt], fill=(0, 255, 80), width=2)

                score_val = float(getattr(best_grasp, "score", 0.0))
                draw.text((ub + 12, max(10, vb - 12)), f"BEST s={score_val:.2f} z={pt[2]:.3f}m", fill=(0, 255, 80))

        pil_img.save(out_path, format="JPEG", quality=92)
        return out_path

    if cv2 is not None:
        vis = img_arr[:, :, :3].copy()
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.imwrite(out_path, vis)
        return out_path

    return None


def compute_board_touch_test_pose(
    T_base_flange_current,
    T_flange_cam,
    tvec_cam,
    tcp_z_offset=0.20,
    hover_height=0.05,
    workspace_bounds=None,
):
    """
    第 3 级探针：棋盘格原点“指哪打哪”悬停验证位姿解算器。
    剔除 YOLO 与 GraspNet 干扰，仅凭手眼矩阵将闭爪指尖悬停至棋盘格原点正上方 hover_height (默认 5cm)。
    """
    from scipy.spatial.transform import Rotation as R
    from robot_grasping import WORKSPACE_BOUNDS, check_pose_safety

    T_bf = np.asarray(T_base_flange_current, dtype=np.float64)
    T_fc = np.asarray(T_flange_cam, dtype=np.float64)
    if T_bf.shape != (4, 4) or T_fc.shape != (4, 4):
        raise ValueError("T_base_flange_current 与 T_flange_cam 必须为 4x4 矩阵")

    p_cam = np.asarray(tvec_cam, dtype=np.float64).reshape(3)
    p_cam_h = np.array([p_cam[0], p_cam[1], p_cam[2], 1.0], dtype=np.float64)
    p_base_board = (T_bf @ T_fc @ p_cam_h)[:3]

    p_tcp_hover = p_base_board + np.array([0.0, 0.0, float(hover_height)], dtype=np.float64)

    # 构造垂直朝下 (+Z = [0, 0, -1]) 且就近对齐当前法兰朝向的无缠绕右手正交姿态
    z_new = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_curr = np.asarray(T_bf[:3, 1], dtype=np.float64)
    x_new = np.cross(y_curr, z_new)
    if np.linalg.norm(x_new) < 1e-6:
        y_curr = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_new = np.cross(y_curr, z_new)
    x_new = x_new / np.linalg.norm(x_new)
    y_new = np.cross(z_new, x_new)
    R_hover = np.column_stack((x_new, y_new, z_new))

    yaw_deg = float(R.from_matrix(R_hover).as_euler("ZYX", degrees=True)[0])
    if abs(yaw_deg) > 90.0:
        R_hover = R_hover @ R.from_euler("z", 180.0, degrees=True).as_matrix()

    T_tcp_hover = np.eye(4, dtype=np.float64)
    T_tcp_hover[:3, :3] = R_hover
    T_tcp_hover[:3, 3] = p_tcp_hover

    T_flange_tcp = np.eye(4, dtype=np.float64)
    T_flange_tcp[2, 3] = float(tcp_z_offset)
    T_flange_hover = T_tcp_hover @ np.linalg.inv(T_flange_tcp)

    bounds = WORKSPACE_BOUNDS if workspace_bounds is None else workspace_bounds
    is_safe, reason = check_pose_safety(T_flange_hover, T_tcp_hover, bounds)

    return {
        "board_origin_base": p_base_board,
        "T_tcp_hover": T_tcp_hover,
        "T_flange_hover": T_flange_hover,
        "hover_height": float(hover_height),
        "is_safe": bool(is_safe),
        "safety_reason": reason,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ROKAE 视觉抓取系统起飞前自检探针")
    parser.add_argument("--no-network", action="store_true", help="跳过 YOLO 服务 HTTP 连通性检查")
    args = parser.parse_args()

    rep = run_preflight_check(check_network=not args.no_network)
    print(format_preflight_report(rep))
    sys.exit(0 if rep["passed"] else 1)
