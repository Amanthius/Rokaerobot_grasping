# -*- coding: utf-8 -*-
"""
2D-3D 非对称深度门控 ROI 融合、轴向预抓取轨迹与运动熔断专项单元测试
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from graspnet.roi_selector import (  # noqa: E402
    crop_frustum_point_cloud,
    estimate_object_depth,
    select_grasp_in_roi,
)
from robot_grasping import (  # noqa: E402
    EyeInHandTransformer,
    RoboticVisionSystem,
    compute_grasp_waypoints,
)


class _CandidateGrasp:
    def __init__(self, score, translation, rotation_matrix=None, depth=0.02):
        self.score = float(score)
        self.translation = np.asarray(translation, dtype=np.float64)
        self.rotation_matrix = (
            np.eye(3, dtype=np.float64)
            if rotation_matrix is None
            else np.asarray(rotation_matrix, dtype=np.float64)
        )
        self.depth = float(depth)


class TestRoiAndExecution(unittest.TestCase):
    def test_asymmetric_depth_gating_blocks_background_and_keeps_deep_object(self):
        """
        验证非对称深度锁：
        1) 从含边缘背景干扰的框内稳定提取前表面核心区深度 z_obj ≈ 0.45m；
        2) 拦截投影在框内但穿透到 0.75m 背景桌面的伪高分点 (score=0.98)；
        3) 放行物体侧后方 +0.10m (z=0.55m) 的有效抓取点。
        """
        depth_m = np.full((480, 640), 0.75, dtype=np.float32)
        bbox = (200, 150, 320, 290)
        # 中心核心区为 0.45m 目标物体，边缘故意保留一部分 0.75m 背景
        depth_m[170:270, 220:300] = 0.45

        z_obj = estimate_object_depth(depth_m, bbox)
        self.assertIsNotNone(z_obj)
        self.assertAlmostEqual(z_obj, 0.45, places=3)

        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        # 使 (X/Z, Y/Z) 投影正落在框中心 (u=260, v=220)
        ux = (260.0 - 320.0) / 600.0
        vy = (220.0 - 240.0) / 600.0

        g_bg = _CandidateGrasp(0.98, [ux * 0.75, vy * 0.75, 0.75])    # 背景穿透高分点
        g_side = _CandidateGrasp(0.89, [ux * 0.55, vy * 0.55, 0.55])  # 大物体侧后方 (+0.10m)
        g_front = _CandidateGrasp(0.75, [ux * 0.46, vy * 0.46, 0.46])

        best_g, stats = select_grasp_in_roi([g_bg, g_side, g_front], K, bbox, z_obj=z_obj)
        self.assertIs(best_g, g_side)
        self.assertEqual(stats["depth_rejected"], 1)

    def test_frustum_point_cloud_crop_filters_background_and_outside(self):
        """验证视锥裁剪准确保留框内局部点并剔除框外点及远处背景点"""
        K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
        bbox = (280, 200, 360, 280)
        z_obj = 0.50

        pts = np.array([
            [0.0, 0.0, 0.50],     # 框正中心，目标深度 -> 保留
            [0.0, 0.0, 0.65],     # 框正中心，物体后部 (+0.15m <= +0.20m) -> 保留
            [0.0, 0.0, 0.85],     # 框正中心，远处背景 (+0.35m > +0.20m) -> 剔除
            [0.5, 0.0, 0.50],     # 框外侧 (u=920) -> 剔除
            [0.0, 0.0, -0.20],    # 相机后方 -> 剔除
        ], dtype=np.float64)
        cols = np.arange(15, dtype=np.float64).reshape(5, 3)

        roi_pts, roi_cols = crop_frustum_point_cloud(pts, cols, K, bbox, z_obj=z_obj)
        self.assertEqual(len(roi_pts), 2)
        self.assertEqual(len(roi_cols), 2)
        self.assertTrue(np.allclose(roi_pts[:, 2], [0.50, 0.65]))

    def test_waypoints_axial_pre_grasp_and_vertical_post_lift(self):
        """验证斜向抓取时：预备点沿 TCP 局部 -Z 后退，抓后抬升沿基座 +Z 竖直上移"""
        approach = np.array([1.0, 0.0, -1.0], dtype=np.float64)
        approach /= np.linalg.norm(approach)
        y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_axis = np.cross(y_axis, approach)

        T_target_tcp = np.eye(4, dtype=np.float64)
        T_target_tcp[:3, :3] = np.column_stack((x_axis, y_axis, approach))
        T_target_tcp[:3, 3] = np.array([0.45, 0.0, 0.15])

        T_target_flange = T_target_tcp.copy()
        T_target_flange[:3, 3] = T_target_tcp[:3, 3] - 0.20 * approach

        T_pre_flange, T_pre_tcp, T_lift_flange, T_lift_tcp = compute_grasp_waypoints(
            T_target_flange, T_target_tcp, pre_offset=0.12, lift_height=0.12
        )

        # 预备点到目标点的向量严格等于 0.12 * approach_axis
        self.assertTrue(np.allclose(T_target_tcp[:3, 3] - T_pre_tcp[:3, 3], 0.12 * approach, atol=1e-9))
        self.assertTrue(np.allclose(T_target_flange[:3, 3] - T_pre_flange[:3, 3], 0.12 * approach, atol=1e-9))

        # 抓后抬升严格沿基座 +Z 轴上移 0.12m
        self.assertTrue(np.allclose(T_lift_tcp[:3, 3] - T_target_tcp[:3, 3], [0.0, 0.0, 0.12], atol=1e-9))
        self.assertTrue(np.allclose(T_lift_flange[:3, 3] - T_target_flange[:3, 3], [0.0, 0.0, 0.12], atol=1e-9))

    def test_execute_grasp_circuit_breaker_on_move_failure(self):
        """验证当 move_l 返回 False 时立即触发熔断，绝不盲目闭合夹爪或移动至放置点"""
        with patch("robot_grasping.MOCK_MODE", True):
            sys_obj = RoboticVisionSystem()
        sys_obj.mock = False
        sys_obj.bot = MagicMock()
        sys_obj.gripper = MagicMock()
        sys_obj.home_pose = [0.3, 0.0, 0.4, 3.14, 0.0, 0.0]

        # 注入合法手眼矩阵与拍照位姿，使目标点/预备点/抬升点/放置点全部通过安全围栏
        sys_obj.transformer = EyeInHandTransformer(
            hand_eye_matrix_path="unused.txt",
            tcp_z_offset=0.20,
            strict=True,
            hand_eye_matrix=np.eye(4, dtype=np.float64),
        )
        sys_obj.T_capture = np.array([
            [-1.0, 0.0, 0.0, 0.40],
            [0.0, 1.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.50],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # 预备点移动成功 (True)，下探目标点失败 (False)
        sys_obj.bot.move_l.side_effect = [True, False]

        grasp_cam = _CandidateGrasp(
            0.95,
            [0.0, 0.0, 0.35],
            rotation_matrix=np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
            depth=0.0,
        )
        ok = sys_obj.execute_grasp(grasp_cam)

        self.assertFalse(ok)
        self.assertEqual(sys_obj.bot.move_l.call_count, 2)
        sys_obj.gripper.open_gripper.assert_called_once()
        sys_obj.gripper.close_gripper.assert_not_called()


if __name__ == "__main__":
    unittest.main()
