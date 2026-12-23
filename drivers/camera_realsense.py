# -*- coding: utf-8 -*-
"""
Intel RealSense D435 相机驱动封装
仅负责视频流启动、RGB-D 帧对齐采集、内参读取与安全关闭。
"""

import numpy as np
import pyrealsense2 as rs


class RealsenseCamera:
    """
    封装了 RealSense 摄像头基本操作的驱动类。
    默认输出 640x480@30fps，深度格式 z16，彩色格式 bgr8，并自动对齐到彩色坐标系。
    """

    def __init__(self, width=640, height=480, fps=30):
        self.width = width
        self.height = height
        self.fps = fps
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.align = rs.align(rs.stream.color)
        self.profile = None
        self.depth_scale = 0.0

    def start(self):
        """启动摄像头并获取深度缩放因子"""
        print("正在启动Realsense摄像头...")
        try:
            self.profile = self.pipeline.start(self.config)
            depth_sensor = self.profile.get_device().first_depth_sensor()
            self.depth_scale = depth_sensor.get_depth_scale()
            print(f"摄像头已启动。深度缩放因子: {self.depth_scale}")
            # 等待自动曝光/增益稳定
            for _ in range(30):
                self.pipeline.wait_for_frames()
            return True
        except Exception as e:
            print(f"[错误] 无法启动Realsense摄像头: {e}")
            print("请检查: 1.摄像头是否连接正常; 2.Intel RealSense SDK 2.0是否已安装。")
            return False

    def get_frames(self):
        """获取对齐的彩色帧和深度帧: (depth_frame, color_frame, depth_image, color_image)"""
        try:
            frames = self.pipeline.wait_for_frames(5000)  # 5秒超时
            aligned_frames = self.align.process(frames)

            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                return None, None, None, None

            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            return depth_frame, color_frame, depth_image, color_image
        except Exception as e:
            print(f"[错误] 获取帧失败: {e}")
            return None, None, None, None

    def get_intrinsics(self):
        """获取彩色相机内参矩阵 K (3x3) 与畸变系数 D"""
        if self.profile is None:
            print("错误: 摄像头未启动，无法获取内参。")
            return None, None
        intr = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        cam_matrix = np.array([
            [intr.fx, 0, intr.ppx],
            [0, intr.fy, intr.ppy],
            [0, 0, 1]
        ])
        dist_coeffs = np.array(intr.coeffs)
        return cam_matrix, dist_coeffs

    def stop(self):
        """安全停止摄像头管线"""
        if self.profile is not None:
            print("正在关闭摄像头...")
            try:
                self.pipeline.stop()
            finally:
                self.profile = None
