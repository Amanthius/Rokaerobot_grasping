# -*- coding: utf-8 -*-
"""
三级物理二分诊断探针单元测试：
1) 起飞前配置自检 (Preflight Check)
2) 视觉黑匣子快照渲染 (Visual Debug Snapshot)
3) 标定指哪打哪悬停验算闭环与安全围栏拦截 (Board Touch Test)
"""

import os
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from robot_grasping import rokae_pose_to_matrix  # noqa: E402
from tools.diagnostic_probes import (  # noqa: E402
    compute_board_touch_test_pose,
    render_grasp_debug_snapshot,
    run_preflight_check,
)


class _DummyGrasp:
    def __init__(self, score, translation):
        self.score = float(score)
        self.translation = np.asarray(translation, dtype=np.float64)
        self.rotation_matrix = np.eye(3, dtype=np.float64)


class TestDiagnosticProbes(unittest.TestCase):
    def test_preflight_check_detects_missing_and_valid_hand_eye(self):
        """验证起飞前自检能识别缺失标定矩阵并放行合法配置"""
        rep_missing = run_preflight_check(
            hand_eye_path="non_existent_calib_999.txt",
            check_network=False,
        )
        self.assertFalse(rep_missing["passed"])

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            T_valid = np.eye(4, dtype=np.float64)
            T_valid[:3, 3] = [0.05, -0.02, 0.04]
            np.savetxt(tf.name, T_valid, fmt="%.6f")
            valid_path = tf.name

        try:
            rep_ok = run_preflight_check(
                hand_eye_path=valid_path,
                check_network=False,
            )
            self.assertTrue(rep_ok["passed"])
        finally:
            os.remove(valid_path)

    def test_render_grasp_debug_snapshot_creates_valid_jpeg(self):
        """验证视觉黑匣子快照能稳定渲染并输出有效 JPEG 图像"""
        img_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        bbox = (200, 150, 320, 290)

        g_reject = _DummyGrasp(0.95, [0.0, 0.0, 0.78])
        g_best = _DummyGrasp(0.88, [0.0, 0.0, 0.48])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "debug_snap.jpg")
            saved = render_grasp_debug_snapshot(
                img_bgr,
                K,
                bbox,
                candidates=[g_reject, g_best],
                best_grasp=g_best,
                z_obj=0.45,
                out_path=out_path,
            )
            self.assertEqual(saved, out_path)
            self.assertTrue(os.path.exists(out_path))
            self.assertGreater(os.path.getsize(out_path), 1000)

            with Image.open(out_path) as im:
                self.assertEqual(im.size, (640, 480))
                self.assertGreater(int(np.asarray(im).sum()), 0)

    def test_board_touch_test_hover_pose_closed_loop_and_fence(self):
        """验证棋盘格原点 5cm 悬停验算的数学闭环精度及电子围栏拦截"""
        p_board_true = np.array([0.42, -0.05, 0.02], dtype=np.float64)
        T_base_flange = rokae_pose_to_matrix([0.35, 0.08, 0.48, 2.90, 0.25, -0.40])
        T_flange_cam = np.eye(4, dtype=np.float64)
        T_flange_cam[:3, 3] = [0.05, -0.02, 0.04]

        tvec_cam = (
            np.linalg.inv(T_base_flange @ T_flange_cam)
            @ np.append(p_board_true, 1.0)
        )[:3]

        res = compute_board_touch_test_pose(
            T_base_flange,
            T_flange_cam,
            tvec_cam,
            tcp_z_offset=0.20,
            hover_height=0.05,
        )
        self.assertTrue(res["is_safe"])
        self.assertTrue(np.allclose(res["board_origin_base"], p_board_true, atol=1e-9))
        self.assertTrue(np.allclose(res["T_tcp_hover"][:3, 3], [0.42, -0.05, 0.07], atol=1e-9))
        self.assertTrue(np.allclose(res["T_tcp_hover"][:3, 2], [0.0, 0.0, -1.0], atol=1e-9))
        self.assertTrue(np.allclose(res["T_flange_hover"][:3, 3], [0.42, -0.05, 0.27], atol=1e-9))

        # 构造超界棋盘格坐标，验证电子围栏拦截
        tvec_oob = (
            np.linalg.inv(T_base_flange @ T_flange_cam)
            @ np.array([1.20, 0.0, 0.02, 1.0], dtype=np.float64)
        )[:3]
        res_oob = compute_board_touch_test_pose(
            T_base_flange, T_flange_cam, tvec_oob, tcp_z_offset=0.20, hover_height=0.05
        )
        self.assertFalse(res_oob["is_safe"])


if __name__ == "__main__":
    unittest.main()
