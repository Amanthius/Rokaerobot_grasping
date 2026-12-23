# -*- coding: utf-8 -*-
"""
全链路眼在手 (Eye-in-Hand) 坐标映射与手眼标定数学闭环单元测试
不依赖真实机械臂、Realsense 相机或 GPU 环境，直接验证空间变换精度。
"""

import os
import sys
import math
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R

# 将项目内层根目录加入 sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from robot_grasping import (  # noqa: E402
    EyeInHandTransformer,
    rokae_pose_to_matrix,
    matrix_to_rokae_pose,
)
from calibration import (  # noqa: E402
    HandEyeCalibration,
    _extract_color_image,
    evaluate_hand_eye_consistency,
)


class _DummyGrasp:
    def __init__(self, rotation_matrix, translation, depth=0.0):
        self.rotation_matrix = np.asarray(rotation_matrix, dtype=np.float64)
        self.translation = np.asarray(translation, dtype=np.float64)
        self.depth = float(depth)


class TestKinematicsAndCalibration(unittest.TestCase):
    def test_euler_convention_consistency_with_calibration(self):
        """验证 rokae_pose_to_matrix / matrix_to_rokae_pose 与 calibration.euler_to_matrix 严格一致"""
        test_poses = [
            [0.35, -0.12, 0.48, 3.05, 0.25, -0.80],
            [0.42, 0.18, 0.30, -2.90, -0.35, 1.20],
            [0.25, 0.00, 0.55, 2.75, 0.40, 2.40],
        ]
        for pose in test_poses:
            T = rokae_pose_to_matrix(pose)
            # calibration.py 使用 Rz(y) @ Ry(p) @ Rx(r)
            R_calib = HandEyeCalibration.euler_to_matrix(None, pose[3], pose[4], pose[5])
            self.assertTrue(np.allclose(T[:3, :3], R_calib, atol=1e-12))

            pose_rec = matrix_to_rokae_pose(T)
            T_rec = rokae_pose_to_matrix(pose_rec)
            self.assertTrue(np.allclose(T, T_rec, atol=1e-12))

    def test_full_eye_in_hand_closed_loop_tilted_camera(self):
        """
        在倾斜拍照姿态下，验证从 Base -> Flange -> Cam -> GraspNet -> TCP -> FlangeGoal 的完整数学闭环：
        1) TCP 指尖位置精确命中目标抓取点 (< 1e-6 m)
        2) TCP +Z 轴严格指向物体接近方向 (点积 > 0.999999，绝不反向 180°)
        3) 法兰位置位于 TCP 沿 -Z 方向 tcp_offset 处
        """
        tcp_offset = 0.20
        grasp_depth = 0.02

        # 1. 构造已知手眼矩阵 T_flange_cam（相机偏置在法兰侧方并带 5° 安装倾角）
        T_flange_cam = np.eye(4, dtype=np.float64)
        T_flange_cam[:3, :3] = R.from_euler('ZYX', [0.05, -0.08, 0.04]).as_matrix()
        T_flange_cam[:3, 3] = np.array([0.06, -0.03, 0.05])

        # 2. 构造一个非垂直、带明显俯仰和偏航的拍照法兰位姿
        capture_pose = [0.35, 0.10, 0.50, 2.85, 0.35, -0.60]
        T_base_flange_cap = rokae_pose_to_matrix(capture_pose)
        T_base_cam = T_base_flange_cap @ T_flange_cam

        # 3. 在基座系下设定一个已知斜向抓取目标点与期望接近方向 (单位向量，指向物体内部)
        expected_tcp_pos_base = np.array([0.48, -0.05, 0.14])
        # 选一个不触发垂直强制修正 (z > -0.8) 的斜向接近方向
        approach_dir_base = np.array([0.45, -0.35, -0.70])
        approach_dir_base /= np.linalg.norm(approach_dir_base)

        # 构造基座系下期望的机器人 TCP 姿态 (+Z = approach_dir_base)
        y_hint = np.array([0.0, 1.0, 0.0])
        x_tcp_base = np.cross(y_hint, approach_dir_base)
        x_tcp_base /= np.linalg.norm(x_tcp_base)
        y_tcp_base = np.cross(approach_dir_base, x_tcp_base)
        R_base_tcp_expected = np.column_stack((x_tcp_base, y_tcp_base, approach_dir_base))

        # 4. 反推 GraspNet 在相机坐标系下应当输出的位姿：
        #    GraspNet +X 为接近方向，+Y 为开合方向，且 translation 位于抓点退后 grasp_depth 处
        R_grasp2robot_true = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.float64)
        R_base_grasp = R_base_tcp_expected @ R_grasp2robot_true.T
        grasp_origin_base = expected_tcp_pos_base - approach_dir_base * grasp_depth

        T_base_grasp = np.eye(4, dtype=np.float64)
        T_base_grasp[:3, :3] = R_base_grasp
        T_base_grasp[:3, 3] = grasp_origin_base

        T_cam_grasp = np.linalg.inv(T_base_cam) @ T_base_grasp
        grasp_cam = _DummyGrasp(T_cam_grasp[:3, :3], T_cam_grasp[:3, 3], depth=grasp_depth)

        # 5. 使用修复后的 EyeInHandTransformer 计算目标位姿
        transformer = EyeInHandTransformer(
            hand_eye_matrix_path="unused.txt",
            tcp_z_offset=tcp_offset,
            strict=True,
            hand_eye_matrix=T_flange_cam,
        )
        T_flange_goal, T_tcp_goal = transformer.calculate_target_poses(
            T_base_flange_cap, grasp_cam, use_grasp_depth=True
        )

        # 验证位置误差 < 1e-6 m，指向点积 > 0.999999
        pos_err = np.linalg.norm(T_tcp_goal[:3, 3] - expected_tcp_pos_base)
        z_dot = float(np.dot(T_tcp_goal[:3, 2], approach_dir_base))
        flange_to_tcp_vec = T_tcp_goal[:3, 3] - T_flange_goal[:3, 3]
        expected_flange_to_tcp = T_tcp_goal[:3, 2] * tcp_offset

        self.assertLess(pos_err, 1e-6)
        self.assertGreater(z_dot, 0.999999)
        self.assertTrue(np.allclose(flange_to_tcp_vec, expected_flange_to_tcp, atol=1e-9))

        # --- 量化对比旧版错误代码（小写 'zyx' + Ry(-90°) + 无 depth）产生的偏差 ---
        R_old_cap = R.from_euler('zyx', [capture_pose[5], capture_pose[4], capture_pose[3]], degrees=False).as_matrix()
        T_old_cap = np.eye(4)
        T_old_cap[:3, :3] = R_old_cap
        T_old_cap[:3, 3] = capture_pose[:3]
        R_old_grasp2robot = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.float64)
        T_old_aligned = T_old_cap @ T_flange_cam @ T_cam_grasp
        T_old_aligned[:3, :3] = T_old_aligned[:3, :3] @ R_old_grasp2robot
        old_pos_err_cm = np.linalg.norm(T_old_aligned[:3, 3] - expected_tcp_pos_base) * 100.0
        old_angle_err_deg = math.degrees(
            math.acos(np.clip(np.dot(T_old_aligned[:3, 2], approach_dir_base), -1.0, 1.0))
        )
        print(
            f"\n[对比报告] 旧代码误差: 位置={old_pos_err_cm:.2f} cm, 指向夹角={old_angle_err_deg:.2f}° | "
            f"新代码误差: 位置={pos_err * 100:.6f} cm, 指向夹角={math.degrees(math.acos(min(1.0, z_dot))):.6f}°"
        )
        self.assertGreater(old_pos_err_cm, 5.0)
        self.assertGreater(old_angle_err_deg, 90.0)

    def test_vertical_attack_and_cable_wrap_protection(self):
        """验证垂直下探约束：+Z 严格朝下 [0,0,-1]、右手正交且 Yaw 角在 [-90°, 90°]"""
        transformer = EyeInHandTransformer(
            hand_eye_matrix_path="unused.txt",
            tcp_z_offset=0.20,
            strict=True,
            hand_eye_matrix=np.eye(4),
        )
        # 构造一个大致朝下且 Yaw = 135° 的位姿
        T_in = np.eye(4, dtype=np.float64)
        T_in[:3, :3] = R.from_euler('ZYX', [135.0, 10.0, 175.0], degrees=True).as_matrix()
        T_out = transformer._enforce_vertical_attack(T_in)

        self.assertTrue(np.allclose(T_out[:3, 2], [0.0, 0.0, -1.0], atol=1e-9))
        self.assertAlmostEqual(np.linalg.det(T_out[:3, :3]), 1.0, places=6)
        yaw_deg = R.from_matrix(T_out[:3, :3]).as_euler('ZYX', degrees=True)[0]
        self.assertLessEqual(abs(yaw_deg), 90.0 + 1e-6)

    def test_strict_hand_eye_matrix_loading(self):
        """验证真机模式下缺失或非法手眼标定矩阵会被拒绝，防止静默回退单位阵撞机"""
        with self.assertRaises(FileNotFoundError):
            EyeInHandTransformer("non_existent_hand_eye_12345.txt", strict=True)

        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            np.savetxt(tf.name, np.zeros((4, 4)))
            bad_path = tf.name
        try:
            with self.assertRaises(ValueError):
                EyeInHandTransformer(bad_path, strict=True)
        finally:
            os.remove(bad_path)

    def test_calibration_color_frame_extraction_and_consistency(self):
        """验证标定模块正确提取 color_image（而非 depth_frame）及一致性评估函数"""
        depth_img = np.ones((480, 640), dtype=np.uint16) * 500
        color_img = np.zeros((480, 640, 3), dtype=np.uint8)
        color_img[:, :, 2] = 255
        extracted = _extract_color_image((object(), object(), depth_img, color_img))
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted.dtype, np.uint8)
        self.assertEqual(extracted.shape, (480, 640, 3))

        # 一致性残差计算测试：理想无噪声采样误差应接近 0 mm
        R_c2g = R.from_euler('ZYX', [0.1, -0.05, 0.02]).as_matrix()
        t_c2g = np.array([[0.05], [-0.02], [0.04]])
        board_origin_base = np.array([[0.45], [0.05], [0.02]])

        R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list = [], [], [], []
        for ang in [(-0.2, 0.1), (0.2, -0.1), (0.0, 0.25), (-0.15, -0.2)]:
            R_g2b = R.from_euler('ZYX', [ang[0], ang[1], 3.10]).as_matrix()
            t_g2b = np.array([[0.35 + ang[0] * 0.1], [ang[1] * 0.1], [0.45]])
            t_t2c = R_c2g.T @ (R_g2b.T @ (board_origin_base - t_g2b) - t_c2g)
            R_g2b_list.append(R_g2b)
            t_g2b_list.append(t_g2b)
            R_t2c_list.append(np.eye(3))
            t_t2c_list.append(t_t2c)

        mean_pos, std_mm, max_mm = evaluate_hand_eye_consistency(
            R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list, R_c2g, t_c2g
        )
        self.assertTrue(np.allclose(mean_pos, board_origin_base.ravel(), atol=1e-9))
        self.assertLess(std_mm, 1e-6)
        self.assertLess(max_mm, 1e-6)


if __name__ == "__main__":
    unittest.main()
