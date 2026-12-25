# -*- coding: utf-8 -*-
"""
LLM 结构化规划器、提示词注入拦截、3D 安全围栏与人工确认门控单元测试
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from robot_grasping import (  # noqa: E402
    MAX_PLAN_STEPS,
    RoboticVisionSystem,
    check_pose_safety,
    parse_and_validate_plan,
)


class TestPlannerAndPhysicalSafety(unittest.TestCase):
    def test_valid_json_plan_and_markdown_fence(self):
        raw_plain = '{"summary": "拿苹果并归位", "steps": [{"action": "pick_and_place", "target": "apple", "label_cn": "苹果"}, {"action": "return_home"}]}'
        plan = parse_and_validate_plan(raw_plain)
        self.assertEqual(plan["summary"], "拿苹果并归位")
        self.assertEqual(len(plan["steps"]), 2)
        self.assertEqual(plan["steps"][0]["target"], "apple")
        self.assertEqual(plan["steps"][1]["action"], "return_home")

        raw_fenced = '```json\n{"summary": "拿杯子", "steps": [{"action": "pick_and_place", "target": "blue cup"}]}\n```'
        plan2 = parse_and_validate_plan(raw_fenced)
        self.assertEqual(plan2["steps"][0]["target"], "blue cup")
        self.assertEqual(plan2["steps"][0]["label_cn"], "blue cup")

    def test_reject_prompt_injection_and_invalid_plans(self):
        # 1. 模型返回 Python 代码（RCE 载荷）
        with self.assertRaises(ValueError):
            parse_and_validate_plan("__import__('os').system('rm -rf /')")

        # 2. 未授权的 action
        with self.assertRaises(ValueError):
            parse_and_validate_plan('{"steps": [{"action": "exec_code", "code": "print(1)"}]}')

        # 3. 步数超限
        too_many = '{"steps": [' + ",".join(['{"action": "return_home"}'] * (MAX_PLAN_STEPS + 1)) + "]}"
        with self.assertRaises(ValueError):
            parse_and_validate_plan(too_many)

        # 4. target 含注入符号或为空
        for bad_target in ["", "   ", "apple'); os.system('id", "a" * 65]:
            with self.assertRaises(ValueError):
                parse_and_validate_plan(f'{{"steps": [{{"action": "pick_and_place", "target": "{bad_target}"}}]}}')

    def test_3d_workspace_safety_fence(self):
        T_tcp_ok = np.eye(4)
        T_tcp_ok[:3, 3] = [0.40, 0.10, 0.15]
        T_flange_ok = np.eye(4)
        T_flange_ok[:3, 3] = [0.40, 0.10, 0.35]
        ok, reason = check_pose_safety(T_flange_ok, T_tcp_ok)
        self.assertTrue(ok, reason)

        # TCP Z 过低（撞桌）
        T_tcp_low = T_tcp_ok.copy()
        T_tcp_low[2, 3] = 0.002
        ok, reason = check_pose_safety(T_flange_ok, T_tcp_low)
        self.assertFalse(ok)
        self.assertIn("TCP Z", reason)

        # X 越界
        T_tcp_far = T_tcp_ok.copy()
        T_tcp_far[0, 3] = 0.95
        ok, reason = check_pose_safety(T_flange_ok, T_tcp_far)
        self.assertFalse(ok)
        self.assertIn("TCP X", reason)

        # 法兰 Z 过高
        T_flange_high = T_flange_ok.copy()
        T_flange_high[2, 3] = 1.20
        ok, reason = check_pose_safety(T_flange_high, T_tcp_ok)
        self.assertFalse(ok)
        self.assertIn("法兰 Z", reason)

    def test_execute_plan_confirmation_gate(self):
        with patch("robot_grasping.MOCK_MODE", True):
            sys_obj = RoboticVisionSystem()
        sys_obj.select_best_grasp = MagicMock(return_value=object())
        sys_obj.execute_grasp = MagicMock()

        plan = parse_and_validate_plan(
            '{"summary": "测试门控", "steps": [{"action": "pick_and_place", "target": "orange"}]}'
        )

        # 拒绝确认时，绝不触发视觉识别或抓取动作
        executed = sys_obj.execute_plan(plan, confirm_fn=lambda _p: False)
        self.assertFalse(executed)
        sys_obj.select_best_grasp.assert_not_called()
        sys_obj.execute_grasp.assert_not_called()

        # 确认后，按白名单顺序执行
        executed = sys_obj.execute_plan(plan, confirm_fn=lambda _p: True)
        self.assertTrue(executed)
        sys_obj.select_best_grasp.assert_called_once_with("orange")
        sys_obj.execute_grasp.assert_called_once()


if __name__ == "__main__":
    unittest.main()
