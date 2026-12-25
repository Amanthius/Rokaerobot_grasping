# -*- coding: utf-8 -*-
"""
驱动层安全契约单元测试：
1) ROKAE xCoreSDK 'ec' 错误码提取与全链路熔断（不连真机，全部 Mock）
2) 大寰 PGIA-140 夹爪 pymodbus device_id/slave/unit 兼容与 Modbus 错误返回检查
"""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from drivers import robot_arm_lib  # noqa: E402
from drivers.robot_arm_lib import PGIA140, RobotController, get_sdk_error_code  # noqa: E402


def _make_fake_sdk():
    """构造离线 Fake xCoreSDK 模块，避免触碰任何真实机器人连接"""
    robot_mock = MagicMock()
    sdk = SimpleNamespace(
        xMateRobot=MagicMock(return_value=robot_mock),
        OperateMode=SimpleNamespace(automatic="automatic"),
        MotionControlMode=SimpleNamespace(NrtCommandMode="NrtCommandMode"),
        OperationState=SimpleNamespace(idle="idle", moving="moving"),
        CoordinateType=SimpleNamespace(flangeInBase="flangeInBase"),
        Toolset=MagicMock(return_value=SimpleNamespace()),
        MoveLCommand=MagicMock(side_effect=lambda *args, **kwargs: ("MoveL", args)),
        MoveAbsJCommand=MagicMock(side_effect=lambda *args, **kwargs: ("MoveAbsJ", args)),
        CartesianPosition=MagicMock(side_effect=lambda v: v),
        JointPosition=MagicMock(side_effect=lambda v: v),
        PyString=MagicMock(return_value=""),
    )
    return sdk, robot_mock


def _set_ec_error(code=-1, message="mock error"):
    def _fn(*args):
        ec = args[-1]
        ec["ec"] = code
        ec["message"] = message
    return _fn


def _set_ec_ok(*args):
    ec = args[-1]
    ec["ec"] = 0
    ec["message"] = "success"


class TestDriverSafety(unittest.TestCase):
    def test_get_sdk_error_code(self):
        self.assertEqual(get_sdk_error_code({"ec": 0, "message": "success"}), 0)
        self.assertEqual(get_sdk_error_code({"ec": -1, "message": "err"}), -1)
        self.assertEqual(get_sdk_error_code({"code": 5}), 5)
        self.assertEqual(get_sdk_error_code({"ec": 7, "code": 0}), 7)
        self.assertEqual(get_sdk_error_code({}), 0)
        self.assertEqual(get_sdk_error_code(None), 0)

    def test_robot_connect_raises_on_each_ec_error(self):
        for failing_method in (
            "connectToRobot",
            "setOperateMode",
            "setPowerState",
            "setMotionControlMode",
        ):
            with self.subTest(failing_method=failing_method):
                sdk, robot = _make_fake_sdk()
                for m in (
                    "connectToRobot",
                    "setOperateMode",
                    "setPowerState",
                    "setMotionControlMode",
                ):
                    getattr(robot, m).side_effect = (
                        _set_ec_error(-10, f"{m} failed") if m == failing_method else _set_ec_ok
                    )
                with patch.object(robot_arm_lib, "xCoreSDK_python", sdk):
                    ctrl = RobotController("127.0.0.1")
                    with self.assertRaises(RuntimeError) as ctx:
                        ctrl.connect(reset_toolset=False)
                    self.assertIn("-10", str(ctx.exception))

    def test_move_l_returns_false_on_ec_error(self):
        for failing_method in ("moveAppend", "moveStart"):
            with self.subTest(failing_method=failing_method):
                sdk, robot = _make_fake_sdk()
                robot.moveAppend.side_effect = (
                    _set_ec_error(-2, "append failed") if failing_method == "moveAppend" else _set_ec_ok
                )
                robot.moveStart.side_effect = (
                    _set_ec_error(-3, "start failed") if failing_method == "moveStart" else _set_ec_ok
                )
                with patch.object(robot_arm_lib, "xCoreSDK_python", sdk):
                    ctrl = RobotController("127.0.0.1")
                    ok = ctrl.move_l(np.eye(4, dtype=np.float64), speed=20)
                    self.assertFalse(ok)

    def test_wait_for_idle_stops_on_ec_error(self):
        sdk, robot = _make_fake_sdk()

        def _op_state(ec):
            ec["ec"] = -5
            ec["message"] = "state error"
            return sdk.OperationState.moving

        robot.operationState.side_effect = _op_state
        with patch.object(robot_arm_lib, "xCoreSDK_python", sdk):
            ctrl = RobotController("127.0.0.1")
            ok = ctrl._wait_for_idle()
            self.assertFalse(ok)
            self.assertFalse(ctrl.is_running)

    def test_pgia140_detects_device_id_strategy_under_pymodbus_311(self):
        gripper = PGIA140(port="/dev/ttyUSB0", slave_id=1)
        self.assertEqual(gripper.id_strategy, "device_id")

    def test_pgia140_retry_fallback_chain(self):
        gripper = PGIA140(port="/dev/ttyUSB0", slave_id=1)
        gripper.id_strategy = "device_id"
        gripper.strategy_fixed = False

        calls = []

        def _only_none_arg(addr, val):
            calls.append("none")
            return SimpleNamespace(isError=lambda: False)

        res = gripper._retry_api_call(_only_none_arg, 0x0100, 1)
        self.assertFalse(res.isError())
        self.assertEqual(gripper.id_strategy, "none")
        self.assertEqual(calls, ["none"])

        # 验证逐步降级顺序：device_id -> slave -> unit
        gripper2 = PGIA140(port="/dev/ttyUSB0", slave_id=1)
        gripper2.id_strategy = "device_id"
        gripper2.strategy_fixed = False

        def _accepts_unit(addr, val, unit=None):
            if unit is None:
                raise ValueError("missing unit")
            return SimpleNamespace(isError=lambda: False, unit=unit)

        res2 = gripper2._retry_api_call(_accepts_unit, 0x0100, 1)
        self.assertEqual(gripper2.id_strategy, "unit")
        self.assertEqual(res2.unit, 1)

    def test_pgia140_set_motion_checks_modbus_is_error(self):
        gripper = PGIA140(port="/dev/ttyUSB0", slave_id=1)
        gripper.is_connected = True
        gripper.client = MagicMock()
        gripper.id_strategy = "device_id"
        gripper.strategy_fixed = True

        gripper.client.write_registers.return_value = SimpleNamespace(isError=lambda: True)
        self.assertFalse(gripper.set_motion(500, force=40, speed=50))
        gripper.client.write_registers.assert_called_with(0x0101, [40, 50, 500], device_id=1)

        gripper.client.write_registers.return_value = SimpleNamespace(isError=lambda: False)
        self.assertTrue(gripper.set_motion(500, force=40, speed=50))

    def test_get_current_matrix_fallback_when_pos_is_all_zeros(self):
        from robot_grasping import rokae_pose_to_matrix

        sdk, robot = _make_fake_sdk()
        trans = [0.0387, 0.3254, 0.5232]
        rpy = [3.1381, -0.5263, 1.5453]

        def _cart_posture(_ct, ec):
            ec["ec"] = 0
            ec["message"] = "success"
            return SimpleNamespace(trans=trans, rpy=rpy, pos=[0.0] * 16)

        robot.cartPosture.side_effect = _cart_posture
        with patch.object(robot_arm_lib, "xCoreSDK_python", sdk):
            ctrl = RobotController("127.0.0.1")
            mat = ctrl.get_current_matrix()

        expected = rokae_pose_to_matrix(trans + rpy)
        self.assertEqual(mat.shape, (4, 4))
        self.assertTrue(np.allclose(mat, expected, atol=1e-9))

    def test_get_current_matrix_uses_valid_pos_directly(self):
        sdk, robot = _make_fake_sdk()
        valid_T = np.array([
            [0.0, -1.0, 0.0, 0.4],
            [1.0, 0.0, 0.0, -0.1],
            [0.0, 0.0, 1.0, 0.5],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        def _cart_posture(_ct, ec):
            ec["ec"] = 0
            ec["message"] = "success"
            return SimpleNamespace(
                trans=[0.0, 0.0, 0.0],
                rpy=[0.0, 0.0, 0.0],
                pos=valid_T.reshape(16).tolist(),
            )

        robot.cartPosture.side_effect = _cart_posture
        with patch.object(robot_arm_lib, "xCoreSDK_python", sdk):
            ctrl = RobotController("127.0.0.1")
            mat = ctrl.get_current_matrix()

        self.assertTrue(np.allclose(mat, valid_T, atol=1e-12))

    def test_pgia140_get_status_parsing(self):
        gripper = PGIA140(port="/dev/ttyUSB0", slave_id=1)
        gripper.is_connected = True
        gripper.client = MagicMock()
        gripper.id_strategy = "device_id"
        gripper.strategy_fixed = True

        # 已夹住物体 (grip_state=2)
        gripper.client.read_holding_registers.return_value = SimpleNamespace(
            isError=lambda: False, registers=[1, 2, 420]
        )
        status = gripper.get_status()
        self.assertIsNotNone(status)
        self.assertTrue(status["caught"])
        self.assertEqual(status["grip_state"], 2)
        self.assertEqual(status["position"], 420)
        self.assertEqual(status["grip_state_text"], "已夹住物体")
        gripper.client.read_holding_registers.assert_called_with(0x0200, count=3, device_id=1)

        # 空抓到位 (grip_state=1)
        gripper.client.read_holding_registers.return_value = SimpleNamespace(
            isError=lambda: False, registers=[1, 1, 0]
        )
        status = gripper.get_status()
        self.assertFalse(status["caught"])
        self.assertEqual(status["grip_state"], 1)

        # 物体掉落 (grip_state=3)
        gripper.client.read_holding_registers.return_value = SimpleNamespace(
            isError=lambda: False, registers=[1, 3, 120]
        )
        status = gripper.get_status()
        self.assertFalse(status["caught"])
        self.assertEqual(status["grip_state"], 3)

        # 读取出错返回 None
        gripper.client.read_holding_registers.return_value = SimpleNamespace(
            isError=lambda: True
        )
        self.assertIsNone(gripper.get_status())

    def test_pgia140_wait_for_grasp_result_polls_until_done(self):
        gripper = PGIA140(port="/dev/ttyUSB0", slave_id=1)
        gripper.is_connected = True
        gripper.get_status = MagicMock(side_effect=[
            {"init_state": 1, "grip_state": 0, "grip_state_text": "运动中", "caught": False, "position": 800},
            {"init_state": 1, "grip_state": 0, "grip_state_text": "运动中", "caught": False, "position": 550},
            {"init_state": 1, "grip_state": 2, "grip_state_text": "已夹住物体", "caught": True, "position": 410},
        ])
        res = gripper.wait_for_grasp_result(timeout=2.0, poll_interval=0.01)
        self.assertIsNotNone(res)
        self.assertTrue(res["caught"])
        self.assertEqual(res["position"], 410)
        self.assertEqual(gripper.get_status.call_count, 3)


if __name__ == "__main__":
    unittest.main()
