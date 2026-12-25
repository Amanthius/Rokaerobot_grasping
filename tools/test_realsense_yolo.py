# -*- coding: utf-8 -*-
"""
YOLO-World HTTP 服务 + Intel RealSense D435i 联合视觉校验脚本。
不连接或驱动机械臂与夹爪，仅测试：
  1) /health 与 /detect 接口连通性及推理耗时；
  2) RealSense 彩色/深度对齐帧与内参；
  3) 检测框核心区 3D 深度与相机坐标反投影；
  4) 输出带框选、类别、置信度与深度的可视化图片。

用法：
  # 实时采集 RealSense D435i 并检测
  python tools/test_realsense_yolo.py --classes "cup,bottle,box,pen,phone"

  # 仅用静态图片测试 YOLO-World 服务
  python tools/test_realsense_yolo.py --image yolo_world/2.jpg --classes "cup" --save logs/yolo_sample_check.jpg
"""

import argparse
import base64
import os
import sys
import time

import cv2
import numpy as np
import requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from graspnet.roi_selector import estimate_object_depth  # noqa: E402

DEFAULT_CLASSES = "cup,bottle,mouse,keyboard,box,phone,pen,cube,scissors,tape,person,hand,table,object"


def check_health(detect_url: str) -> bool:
    base_url = detect_url.rsplit("/", 1)[0]
    health_url = f"{base_url}/health"
    try:
        resp = requests.get(health_url, timeout=3)
        ok = resp.status_code == 200
        print(f"[1/3] 健康检查 {health_url} -> HTTP {resp.status_code}: {resp.text.strip()}")
        return ok
    except Exception as e:
        print(f"[1/3] 健康检查失败 ({health_url}): {e}")
        return False


def call_yolo_detect(detect_url: str, color_bgr: np.ndarray, classes: list, conf: float, timeout: int = 120):
    ok, buf = cv2.imencode(".jpg", color_bgr)
    if not ok:
        raise RuntimeError("BGR 图像 JPEG 编码失败")
    img_b64 = base64.b64encode(buf).decode("utf-8")

    payload = {
        "image": img_b64,
        "classes": classes,
        "conf": conf,
    }
    t0 = time.perf_counter()
    resp = requests.post(detect_url, json=payload, timeout=timeout)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if resp.status_code != 200:
        raise RuntimeError(f"YOLO 服务返回 HTTP {resp.status_code}: {resp.text}")
    detections = resp.json().get("detections", [])
    return detections, elapsed_ms


def annotate_and_summarize(
    color_bgr: np.ndarray,
    detections: list,
    classes: list,
    depth_m: np.ndarray = None,
    K: np.ndarray = None,
):
    vis = color_bgr.copy()
    print(f"[3/3] 检测到 {len(detections)} 个目标：")
    for idx, det in enumerate(detections, 1):
        x1, y1, x2, y2, score, cls_idx = det
        x1_i, y1_i, x2_i, y2_i = map(int, [x1, y1, x2, y2])
        cls_id = int(cls_idx)
        cls_name = classes[cls_id] if 0 <= cls_id < len(classes) else f"cls_{cls_id}"

        depth_str = ""
        coord_str = ""
        if depth_m is not None:
            z_obj = estimate_object_depth(depth_m, (x1, y1, x2, y2))
            if z_obj is not None:
                depth_str = f" Z={z_obj:.3f}m"
                if K is not None:
                    u = 0.5 * (x1 + x2)
                    v = 0.5 * (y1 + y2)
                    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
                    x_cam = (u - cx) * z_obj / fx
                    y_cam = (v - cy) * z_obj / fy
                    coord_str = f" | cam_xyz=({x_cam:+.3f}, {y_cam:+.3f}, {z_obj:.3f})m"

        label = f"{cls_name} {score:.2f}{depth_str}"
        print(f"  #{idx}: {cls_name} | conf={score:.3f} | bbox=[{x1_i}, {y1_i}, {x2_i}, {y2_i}]{coord_str}")

        cv2.rectangle(vis, (x1_i, y1_i), (x2_i, y2_i), (0, 255, 0), 2)
        text_y = max(20, y1_i - 8)
        cv2.putText(vis, label, (x1_i, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return vis


def main():
    parser = argparse.ArgumentParser(description="YOLO-World + RealSense D435i 联合视觉校验")
    parser.add_argument("--url", default=os.getenv("YOLO_SERVER_URL", "http://127.0.0.1:5000/detect"))
    parser.add_argument("--classes", default=DEFAULT_CLASSES, help="逗号分隔的英文类别列表")
    parser.add_argument("--conf", type=float, default=0.10, help="置信度阈值 (0~1]")
    parser.add_argument("--save", default=os.path.join("logs", "realsense_yolo_check.jpg"), help="输出可视化图片路径")
    parser.add_argument("--image", default=None, help="可选：使用本地静态图片代替 RealSense 实时采帧")
    args = parser.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if not classes:
        raise SystemExit("错误: --classes 不能为空")

    if not check_health(args.url):
        raise SystemExit("错误: YOLO-World 服务不可用，请先启动 yolo_world/yolo_world.py")

    depth_m = None
    K = None

    if args.image:
        color_bgr = cv2.imread(args.image)
        if color_bgr is None:
            raise SystemExit(f"错误: 无法读取图片 {args.image}")
        print(f"[2/3] 读取静态图片 {args.image}: shape={color_bgr.shape}")
    else:
        from drivers.camera_realsense import RealsenseCamera

        cam = RealsenseCamera(640, 480, 30)
        if not cam.start():
            raise SystemExit("错误: RealSense D435i 启动失败")
        try:
            K, _D = cam.get_intrinsics()
            _df, _cf, depth_raw, color_bgr = cam.get_frames()
            if color_bgr is None or depth_raw is None:
                raise SystemExit("错误: 未能获取到有效 RGB-D 帧")
            depth_m = depth_raw.astype(np.float32) * cam.depth_scale
            valid_ratio = 100.0 * np.count_nonzero((depth_m > 0.05) & (depth_m < 5.0)) / depth_m.size
            print(
                f"[2/3] RealSense D435i 采帧成功: color={color_bgr.shape}, "
                f"有效深度={valid_ratio:.1f}%, "
                f"K=(fx={K[0,0]:.2f}, fy={K[1,1]:.2f}, cx={K[0,2]:.2f}, cy={K[1,2]:.2f})"
            )
        finally:
            cam.stop()

    detections, elapsed_ms = call_yolo_detect(args.url, color_bgr, classes, args.conf)
    print(f"      YOLO-World 推理耗时: {elapsed_ms:.1f} ms | 类别数: {len(classes)} | conf={args.conf}")

    vis = annotate_and_summarize(color_bgr, detections, classes, depth_m=depth_m, K=K)

    save_dir = os.path.dirname(args.save)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    cv2.imwrite(args.save, vis)
    print(f">>> 可视化结果已保存至: {args.save}")


if __name__ == "__main__":
    main()
