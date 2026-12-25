# -*- coding: utf-8 -*-
"""
ROKAE 机械臂 + 大寰 PGIA140 夹爪 统一驱动库
"""

import time
import sys
import signal
import math
import copy
import inspect
import platform
import numpy as np
import pymodbus
from pymodbus.client import ModbusSerialClient


def get_sdk_error_code(ec) -> int:
    """从 ROKAE SDK 错误字典中提取错误码（优先 'ec'，兼容旧版 'code'）"""
    if not isinstance(ec, dict):
        return 0
    if 'ec' in ec:
        return int(ec['ec'])
    if 'code' in ec:
        return int(ec['code'])
    return 0


def _is_valid_se3_matrix(mat: np.ndarray) -> bool:
    """检查 4x4 矩阵是否为合法 SE(3) 齐次变换矩阵"""
    if mat.shape != (4, 4):
        return False
    if not np.all(np.isfinite(mat)):
        return False
    if not np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        return False
    rot = mat[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-3):
        return False
    return abs(float(np.linalg.det(rot)) - 1.0) < 1e-3


def _pose_to_homogeneous_matrix(trans, rpy) -> np.ndarray:
    """按 ROKAE 内旋 ZYX (Rz * Ry * Rx) 将 trans + rpy 组装为 4x4 齐次矩阵"""
    rx, ry, rz = [float(v) for v in rpy]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = np.asarray(trans, dtype=np.float64).reshape(3)
    return T

# SDK 导入（跨平台自适应）
try:
    import setup_path
    if platform.system() == 'Windows':
        from Release.windows import xCoreSDK_python
    else:
        from Release.linux import xCoreSDK_python
except ImportError:
    xCoreSDK_python = None

class PGIA140:
    """大寰(DH-Robotics) PGIA-140 夹爪控制类 (自适应版)"""
    def __init__(self, port="/dev/ttyUSB0", baudrate=115200, slave_id=1):
        self.port = port
        self.slave_id = slave_id
        client_params = {'port': port, 'baudrate': baudrate, 'bytesize': 8, 'parity': 'N', 'stopbits': 1, 'timeout': 1}
        if not pymodbus.__version__.startswith('3'):
            client_params['method'] = 'rtu'
            
        self.client = ModbusSerialClient(**client_params)
        self.id_strategy = self._detect_id_strategy()
        self.strategy_fixed = False
        self.is_connected = False

    def _detect_id_strategy(self) -> str:
        """通过 inspect 签名自动探测 pymodbus 从站 ID 参数名"""
        try:
            params = inspect.signature(self.client.write_register).parameters
            for candidate in ('device_id', 'slave', 'unit'):
                if candidate in params:
                    return candidate
        except (TypeError, ValueError):
            pass
        return 'slave' if pymodbus.__version__.startswith('3') else 'unit'

    def connect(self):
        try:
            self.is_connected = self.client.connect()
            return self.is_connected
        except Exception as e:
            print(f"[夹爪] 连接异常: {e}")
            return False

    def disconnect(self):
        self.client.close()
        self.is_connected = False

    def _retry_api_call(self, func, *args, **kwargs):
        """智能兼容重试逻辑"""
        if self.strategy_fixed and self.id_strategy == 'none':
            return func(*args, **kwargs)

        api_kwargs = kwargs.copy()
        if self.id_strategy != 'none':
            api_kwargs[self.id_strategy] = self.slave_id
        
        try:
            return func(*args, **api_kwargs)
        except TypeError as e:
            if not self.strategy_fixed and "unexpected keyword argument" in str(e):
                if self.id_strategy == 'device_id': self.id_strategy = 'slave'
                elif self.id_strategy == 'slave': self.id_strategy = 'unit'
                elif self.id_strategy == 'unit': self.id_strategy = 'none'
                print(f"[夹爪] 兼容性调整 -> 策略切换为: {self.id_strategy}")
                return self._retry_api_call(func, *args, **kwargs)
            if not self.strategy_fixed:
                 self.id_strategy = 'none'
                 self.strategy_fixed = True
                 return func(*args, **kwargs)
            raise e

    def initialize(self):
        if not self.is_connected: return False
        print("[夹爪] 正在初始化...")
        try:
            res = self._retry_api_call(self.client.write_register, 0x0100, 1)
            self.strategy_fixed = True
            if res is not None and hasattr(res, 'isError') and res.isError():
                print(f"[夹爪] 初始化返回错误: {res}")
                return False
            time.sleep(3) 
            print("[夹爪] 初始化完成")
            return True
        except Exception as e:
            print(f"[夹爪] 初始化失败: {e}")
            return False

    def set_motion(self, position, force=50, speed=50):
        if not self.is_connected: return False
        position = max(0, min(1000, int(position)))
        force = max(20, min(100, int(force)))
        speed = max(1, min(100, int(speed)))
        try:
            print(f"[夹爪] 动作 -> 位置:{position}, 力量:{force}%, 速度:{speed}%")
            res = self._retry_api_call(self.client.write_registers, 0x0101, [force, speed, position])
            self.strategy_fixed = True
            if res is not None and hasattr(res, 'isError') and res.isError():
                print(f"[夹爪] 运动指令返回错误: {res}")
                return False
            return True
        except Exception as e:
            print(f"[夹爪] 运动指令失败: {e}")
            return False

    def open_gripper(self, speed=50):
        return self.set_motion(1000, 100, speed)

    def close_gripper(self, speed=50, force=40):
        return self.set_motion(0, force, speed)

    def get_status(self):
        """
        读取大寰 PGIA-140 夹爪状态寄存器 (0x0200~0x0202)：
          - 0x0200: init_state (0=未初始化, 1=初始化完成)
          - 0x0201: grip_state (0=运动中, 1=到达目标未夹到物体, 2=已夹住物体, 3=物体掉落)
          - 0x0202: position (0~1000, 当前位置)
        """
        if not self.is_connected:
            return None
        try:
            res = self._retry_api_call(self.client.read_holding_registers, 0x0200, count=3)
            self.strategy_fixed = True
            if res is None or (hasattr(res, 'isError') and res.isError()):
                print(f"[夹爪] 状态读取失败: {res}")
                return None
            init_state, grip_state, cur_pos = [int(v) for v in res.registers[:3]]
            text_map = {
                0: "运动中",
                1: "到达目标位置(未夹到物体)",
                2: "已夹住物体",
                3: "物体掉落",
            }
            return {
                "init_state": init_state,
                "grip_state": grip_state,
                "grip_state_text": text_map.get(grip_state, f"未知状态({grip_state})"),
                "caught": grip_state == 2,
                "position": cur_pos,
            }
        except Exception as e:
            print(f"[夹爪] 状态读取异常: {e}")
            return None

    def wait_for_grasp_result(self, timeout=3.0, poll_interval=0.1):
        """轮询夹爪状态直到运动结束 (grip_state != 0) 或超时，返回最终状态字典"""
        deadline = time.monotonic() + float(timeout)
        last_status = None
        while time.monotonic() < deadline:
            status = self.get_status()
            if status is None:
                return None
            last_status = status
            if status["grip_state"] != 0:
                return status
            time.sleep(poll_interval)
        return last_status

class RobotController:
    """ROKAE 机械臂控制类"""
    def __init__(self, ip, register_sigint=False):
        self.ec = {}
        self.is_running = True
        if xCoreSDK_python is None:
            raise ImportError("无法导入 xCoreSDK，请检查环境路径。")
        self.robot = xCoreSDK_python.xMateRobot(ip)
        if register_sigint:
            signal.signal(signal.SIGINT, self._emergency_stop)

    def _check_ec(self, action_name: str, raise_on_error: bool = False) -> bool:
        if get_sdk_error_code(self.ec) != 0:
            msg = f"ROKAE {action_name} 失败: {self.ec}"
            if raise_on_error:
                raise RuntimeError(msg)
            print(f"!!! {msg}")
            return False
        return True

    def connect(self, reset_toolset=True):
        print(f"[机械臂] 正在连接...")
        self.ec.clear()
        self.robot.connectToRobot(self.ec)
        self._check_ec("连接", raise_on_error=True)

        self.ec.clear()
        self.robot.setOperateMode(xCoreSDK_python.OperateMode.automatic, self.ec)
        self._check_ec("切换自动模式", raise_on_error=True)

        self.ec.clear()
        self.robot.setPowerState(True, self.ec)
        self._check_ec("上电", raise_on_error=True)

        self.ec.clear()
        self.robot.setMotionControlMode(xCoreSDK_python.MotionControlMode.NrtCommandMode, self.ec)
        self._check_ec("设置运动控制模式", raise_on_error=True)

        # 检查并重置控制器内残留的 Toolset/Wobj，避免与代码侧 TCP_Z_OFFSET 叠加造成双重偏移
        if reset_toolset and hasattr(self.robot, 'toolset'):
            try:
                self.ec.clear()
                cur_toolset = self.robot.toolset(self.ec)
                end_trans = list(getattr(cur_toolset.end, 'trans', [0, 0, 0]))
                ref_trans = list(getattr(cur_toolset.ref, 'trans', [0, 0, 0]))
                if any(abs(v) > 1e-6 for v in end_trans + ref_trans):
                    print(f"[机械臂] 检测到控制器存在非零 Toolset (end={end_trans}, ref={ref_trans})，正在重置为法兰/基座零偏...")
                self.ec.clear()
                self.robot.setToolset(xCoreSDK_python.Toolset(), self.ec)
            except Exception as e:
                print(f"[机械臂] 查询/重置 Toolset 时提示: {e}")

        print("[机械臂] 已就绪")

    def disconnect(self):
        print("[机械臂] 断开连接")
        self.ec.clear()
        self.robot.disconnectFromRobot(self.ec)

    def emergency_stop(self):
        """向控制器下发急停指令并置位停止标志，供主程序安全中断时调用"""
        print("\n!!! 触发机械臂紧急停止 !!!")
        try:
            self.ec.clear()
            self.robot.stop(self.ec)
        except Exception as e:
            print(f"[机械臂] 停止指令异常: {e}")
        self.is_running = False

    def _emergency_stop(self, sig, frame):
        self.emergency_stop()
        sys.exit(0)

    def _wait_for_idle(self):
        while self.is_running:
            self.ec.clear()
            state = self.robot.operationState(self.ec)
            if get_sdk_error_code(self.ec) != 0:
                print(f"!!! 运动报错: {self.ec}")
                self.is_running = False
                return False
            if state == xCoreSDK_python.OperationState.idle:
                return True
            time.sleep(0.05)
        return False

    def get_current_pose(self, coord_type=None):
        """获取机械臂当前笛卡尔位姿 [x, y, z, rx, ry, rz] (米/弧度)，默认 flangeInBase"""
        if coord_type is None:
            coord_type = xCoreSDK_python.CoordinateType.flangeInBase
        self.ec.clear()
        p = self.robot.cartPosture(coord_type, self.ec)
        if get_sdk_error_code(self.ec) != 0:
            print(f"!!! 获取位姿失败: {self.ec}")
        return list(p.trans) + list(p.rpy)

    def get_current_matrix(self, coord_type=None) -> np.ndarray:
        """
        获取当前 4x4 齐次变换矩阵。
        优先校验 SDK 原生 p.pos；真机 xCoreSDK_python v0.6.0 中 cartPosture().pos 常为全 0，
        此时自动由 p.trans + p.rpy 按 ROKAE 内旋 ZYX 组装标准 SE(3) 矩阵。
        """
        if coord_type is None:
            coord_type = xCoreSDK_python.CoordinateType.flangeInBase
        self.ec.clear()
        p = self.robot.cartPosture(coord_type, self.ec)
        if get_sdk_error_code(self.ec) != 0:
            print(f"!!! 获取位姿矩阵失败: {self.ec}")
        if hasattr(p, 'pos') and len(p.pos) == 16:
            mat = np.array(p.pos, dtype=np.float64).reshape(4, 4)
            if _is_valid_se3_matrix(mat):
                return mat
        return _pose_to_homogeneous_matrix(p.trans, p.rpy)

    def move_j(self, joint_list, speed=20):
        if not self.is_running: return False
        cmd = xCoreSDK_python.MoveAbsJCommand(xCoreSDK_python.JointPosition(joint_list), speed, 50)
        self.ec.clear()
        self.robot.moveAppend([cmd], xCoreSDK_python.PyString(), self.ec)
        if get_sdk_error_code(self.ec) != 0:
            print(f"!!! move_j 添加指令失败: {self.ec}")
            return False
        self.ec.clear()
        self.robot.moveStart(self.ec)
        if get_sdk_error_code(self.ec) != 0:
            print(f"!!! move_j 启动失败: {self.ec}")
            return False
        return self._wait_for_idle()

    def move_l(self, pose_or_matrix, speed=50):
        """直线运动：支持 6 元素 [x, y, z, rx, ry, rz] 或 4x4 齐次变换矩阵"""
        if not self.is_running: return False
        arr = np.asarray(pose_or_matrix, dtype=np.float64)
        if arr.shape == (4, 4):
            cart_pos = xCoreSDK_python.CartesianPosition(arr.reshape(16).tolist())
        else:
            cart_pos = xCoreSDK_python.CartesianPosition(arr.tolist())
        cmd = xCoreSDK_python.MoveLCommand(cart_pos, speed, 50)
        self.ec.clear()
        self.robot.moveAppend([cmd], xCoreSDK_python.PyString(), self.ec)
        if get_sdk_error_code(self.ec) != 0:
            print(f"!!! move_l 添加指令失败: {self.ec}")
            return False
        self.ec.clear()
        self.robot.moveStart(self.ec)
        if get_sdk_error_code(self.ec) != 0:
            print(f"!!! move_l 启动失败: {self.ec}")
            return False
        return self._wait_for_idle()

    def move_l_matrix(self, matrix, speed=50):
        """显式以 4x4 齐次变换矩阵执行直线运动"""
        return self.move_l(np.asarray(matrix, dtype=np.float64).reshape(4, 4), speed=speed)

    def move_l_relative(self, dx=0, dy=0, dz=0, speed=30):
        current_pose = self.get_current_pose()
        target_pose = copy.deepcopy(current_pose)
        target_pose[0] += dx
        target_pose[1] += dy
        target_pose[2] += dz
        return self.move_l(target_pose, speed)