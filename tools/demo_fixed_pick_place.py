# -*- coding: utf-8 -*-
"""
ROKAE XMS5 + PGIA-140 安全低速抓取-搬运-放置-归位 Demo：
  读取当前位姿 → 张开夹爪 → 夹爪垂直向下 → 沿 +Y 前移 10cm → 下探至指尖距基座 10cm
  → 轻力闭合抓取并判定是否夹住 → 竖直上抬 12cm → 向右侧 (+X，正Y顺时针90°) 平移 10cm
  → 下探至指尖距基座 10cm → 张开夹爪释放 → 竖直抬升 → 回归初始位置

安全特性：
  - 支持 --dry-run 纯只读预演（读取真实机械臂位姿 + 夹爪状态，绝不上电、不切模式、不驱动）；
  - 同时校核法兰最低高度 MIN_FLANGE_Z 与夹爪指尖(TCP)最低高度 MIN_TCP_Z；
  - 默认低速（15~20 mm/s）+ 夹爪最小力矩（20%）+ 低开合速度（20%），适合塑料圆球等轻脆物体；
  - 默认每一步动作前等待按 Enter 确认，输 q 可随时安全中止并自动下电；
  - 结束或异常时自动将机械臂下电并切回手动模式（manual）后断开连接。

用法：
  # 1) 只读预演（每次改完参数先跑这个，不动真机）
  python tools/demo_fixed_pick_place.py --dry-run

  # 2) 真机运行（交互选择：1=单步确认 / 2=连续完整执行）
  python tools/demo_fixed_pick_place.py

  # 3) 直接指定运行模式（请确认下方 / +Y / +X 净空，手握急停开关！）
  python tools/demo_fixed_pick_place.py --step
  python tools/demo_fixed_pick_place.py --continuous
"""

import argparse
import math
import os
import sys
import time
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import setup_path  # noqa: F401,E402
from Release.linux import xCoreSDK_python  # noqa: E402
from drivers.robot_arm_lib import (  # noqa: E402
    PGIA140,
    RobotController,
    _pose_to_homogeneous_matrix,
    get_sdk_error_code,
)


# ==================== 用户可调参数区（速度 / 力度 / 行程 / 安全） ====================
# 1. 通信配置
ROBOT_IP = os.getenv("ROBOT_IP", "192.168.0.160")
GRIPPER_PORT = os.getenv("GRIPPER_PORT", "/dev/ttyUSB0")

# 2. 夹爪物理长度与下探目标高度（单位：米，基于机械臂基座坐标系）
TCP_Z_OFFSET = 0.20         # 法兰盘中心到夹爪指尖末端的长度 = 20 cm
TARGET_TCP_Z = 0.00         # 抓取/放置时夹爪指尖距基座基准面的高度 (m)，已实测调优
                            # (程序自动换算法兰 Z = TARGET_TCP_Z + TCP_Z_OFFSET = 0.20 m)

# 3. 相对当前起点的水平与抬升行程（单位：米，基于机械臂基座坐标系）
FORWARD_DX = 0.00           # 向前移动 X 偏移 (m)
FORWARD_DY = 0.20           # 向前移动 Y 偏移 (m)，沿正 Y 轴前移 20 cm
LIFT_Z = 0.10               # 抓取/放置后竖直上抬高度 (m) -> 法兰 Z=0.30m，指尖 Z=0.10m
RIGHT_SHIFT_DX = 0.10       # 向正 Y 右侧（俯视顺时针 90° 即正 X 轴）平移 10 cm
RIGHT_SHIFT_DY = 0.00       # 侧向平移 Y 偏移 (m)

# 4. 机械臂速度设置（单位：mm/s，传给 MoveLCommand(cart_pos, speed, zone=50)）
ROBOT_ROTATE_SPEED = 10     # 调平使夹爪垂直向下的速度 (mm/s)
ROBOT_MOVE_SPEED = 80       # 水平前移 / 右移 / 归位速度 (mm/s)，60 mm/s = 6 cm/s
ROBOT_APPROACH_SPEED = 80   # 竖直下探 / 上抬速度 (mm/s)，60 mm/s = 6 cm/s

# 5. 大寰 PGIA-140 夹爪参数（针对塑料圆球已设为最柔轻力）
GRIPPER_SPEED = 20          # 夹爪开合速度 (1~100%)，低速可减小接触冲击
GRIPPER_FORCE = 20          # 夹爪夹持力度 (20~100%)，20% 为驱动器支持的最小力度
GRIPPER_OPEN_POS = 1000     # 张开位置 (0=全闭, 1000=全开，对应最大行程 140 mm)
GRIPPER_CLOSE_POS = 0       # 闭合目标位置 (0~1000)：
                            #   设为 0 时夹爪碰到球即触发力控停机并上报 grip_state=2（已夹住物体）；
                            #   若是特别软的空心薄壁塑料球，可按 球径(mm)/140*1000 略减小设位置下限防压扁
GRIPPER_TIMEOUT_S = 4.0     # 等待夹爪到位/判定抓取结果超时 (秒)

# 6. 安全保护开关
MIN_FLANGE_Z = 0.0        # 法兰最低安全高度硬下限 (m)
MIN_TCP_Z = 0.00            # 夹爪指尖最低安全高度硬下限 (m)
STEP_BY_STEP_CONFIRM = True # 每一步动作前按 Enter 确认（首测保持 True；熟练后可改 False）
SETTLE_TIME_S = 0.5         # 夹爪张开后短暂等待 (秒)
# =====================================================================================


def compute_waypoints(start_pose: list):
    """
    基于当前位姿 [x0, y0, z0, rx0, ry0, rz0] 生成完整搬运归位航点。
    注：当姿态设为 rx=pi, ry=0, rz=rz0 时，法兰 +Z 严格垂直向下 [0, 0, -1]。
    """
    x0, y0, z0, _rx0, _ry0, rz0 = [float(v) for v in start_pose]
    vrx, vry, vrz = math.pi, 0.0, rz0

    z_pick_flange = TARGET_TCP_Z + TCP_Z_OFFSET
    z_carry_flange = z_pick_flange + LIFT_Z

    pick_x = x0 + FORWARD_DX
    pick_y = y0 + FORWARD_DY
    place_x = pick_x + RIGHT_SHIFT_DX
    place_y = pick_y + RIGHT_SHIFT_DY

    return [
        ("夹爪垂直向下", [x0, y0, z0, vrx, vry, vrz], ROBOT_ROTATE_SPEED),
        ("沿+Y前移10cm", [pick_x, pick_y, z0, vrx, vry, vrz], ROBOT_MOVE_SPEED),
        ("下探抓取(TCP 10cm)", [pick_x, pick_y, z_pick_flange, vrx, vry, vrz], ROBOT_APPROACH_SPEED),
        ("抓后上抬(+12cm)", [pick_x, pick_y, z_carry_flange, vrx, vry, vrz], ROBOT_APPROACH_SPEED),
        ("向+X右移10cm", [place_x, place_y, z_carry_flange, vrx, vry, vrz], ROBOT_MOVE_SPEED),
        ("下探放置(TCP 10cm)", [place_x, place_y, z_pick_flange, vrx, vry, vrz], ROBOT_APPROACH_SPEED),
        ("放后上抬(+12cm)", [place_x, place_y, z_carry_flange, vrx, vry, vrz], ROBOT_APPROACH_SPEED),
        ("回归初始位置", list(start_pose), ROBOT_MOVE_SPEED),
    ]


def _flange_z_axis(pose: list) -> np.ndarray:
    T = _pose_to_homogeneous_matrix(pose[:3], pose[3:])
    return T[:3, 2]


def validate_and_print_plan(start_pose: list, waypoints: list) -> bool:
    start_z_axis = _flange_z_axis(start_pose)
    start_tcp_z = float(start_pose[2]) - TCP_Z_OFFSET
    print("\n" + "=" * 92)
    print("  ROKAE 垂直下探抓取-右移放置-归位 Demo — 航点、指尖高度与速度核对")
    print("=" * 92)
    print(
        f"  起点法兰 (base): {np.round(start_pose[:3], 4)} m | "
        f"指尖TCP Z≈{start_tcp_z:.3f} m | "
        f"法兰+Z={np.round(start_z_axis, 4)}"
    )
    print(
        f"  物理参数: 夹爪长度 TCP_Z_OFFSET={TCP_Z_OFFSET:.2f} m | "
        f"目标下探指尖高度 TARGET_TCP_Z={TARGET_TCP_Z:.2f} m (法兰 Z={TARGET_TCP_Z + TCP_Z_OFFSET:.2f} m)"
    )
    print(
        f"  速度设置: 调平={ROBOT_ROTATE_SPEED} mm/s | 平移/归位={ROBOT_MOVE_SPEED} mm/s | "
        f"下探/上抬={ROBOT_APPROACH_SPEED} mm/s"
    )
    print(
        f"  夹爪设置: 速度={GRIPPER_SPEED}% | 力度={GRIPPER_FORCE}% (轻力护球) | "
        f"开={GRIPPER_OPEN_POS} / 闭={GRIPPER_CLOSE_POS}"
    )
    print(
        f"  安全下限: MIN_FLANGE_Z={MIN_FLANGE_Z:.3f} m | "
        f"MIN_TCP_Z={MIN_TCP_Z:.3f} m | 单步确认={STEP_BY_STEP_CONFIRM}"
    )
    print("-" * 92)

    all_safe = True
    for idx, (name, pose, spd) in enumerate(waypoints, 1):
        xyz = np.round(pose[:3], 4)
        z_flange = float(pose[2])
        z_tcp = z_flange - TCP_Z_OFFSET
        ok_f = z_flange >= MIN_FLANGE_Z
        ok_t = z_tcp >= MIN_TCP_Z
        if ok_f and ok_t:
            tag = "OK"
        else:
            all_safe = False
            tag = f"越界 (flange={z_flange:.3f}m, tcp={z_tcp:.3f}m)"
        print(
            f"  {idx}. {name:<14s} | flange={xyz} m | "
            f"TCP_Z={z_tcp:.3f} m | speed={spd:2d} mm/s | {tag}"
        )
    print("=" * 92)
    return all_safe


def print_gripper_status(prefix: str, status):
    if status is None:
        print(f"  {prefix}: 读取失败（请检查夹爪串口 {GRIPPER_PORT}）")
        return
    print(
        f"  {prefix}: init={status['init_state']} | "
        f"grip_state={status['grip_state']} ({status['grip_state_text']}) | "
        f"pos={status['position']}/1000 | caught={status['caught']}"
    )


def run_dry_run():
    """纯只读预演：读取真实机械臂位姿和夹爪状态，绝不上电、不切模式、不驱动"""
    print(f">>> [只读预演 --dry-run] 连接机械臂 {ROBOT_IP}（不上电、不切自动模式）...")
    ctrl = RobotController(ROBOT_IP)
    ctrl.ec.clear()
    ctrl.robot.connectToRobot(ctrl.ec)
    if get_sdk_error_code(ctrl.ec) != 0:
        raise RuntimeError(f"连接机械臂失败: {ctrl.ec}")
    try:
        start_pose = ctrl.get_current_pose()
        ctrl.ec.clear()
        mode = ctrl.robot.operateMode(ctrl.ec)
        ctrl.ec.clear()
        power = ctrl.robot.powerState(ctrl.ec)
        print(f"    当前状态: mode={mode}, power={power}")

        waypoints = compute_waypoints(start_pose)
        safe = validate_and_print_plan(start_pose, waypoints)
    finally:
        ctrl.disconnect()

    g = PGIA140(port=GRIPPER_PORT)
    if g.connect():
        try:
            print_gripper_status("[夹爪当前只读状态]", g.get_status())
        finally:
            g.disconnect()
    else:
        print(f"  [夹爪当前只读状态]: 无法连接 {GRIPPER_PORT}")

    if safe:
        print(">>> [预演通过] 所有航点满足法兰与指尖最低高度限制（未执行任何动作）。")
    else:
        print("!!! [预演拦截] 存在低于安全下限的航点，请先调整参数！")
        sys.exit(2)


def _confirm_step(label: str, step_confirm: bool) -> bool:
    if not step_confirm:
        return True
    ans = input(f"    [单步确认] 按 Enter 执行 '{label}'，输入 q 取消并安全退出 > ").strip().lower()
    return ans != "q"


def _select_execution_mode(mode_override):
    """返回 step_confirm (bool) 或 None（用户取消）"""
    if mode_override == "step":
        print(">>> 运行模式：单步确认模式（--step）")
        return True
    if mode_override == "continuous":
        print(">>> 运行模式：连续完整执行模式（--continuous，途中按 Ctrl+C 可急停）")
        return False

    print("\n请选择本次执行模式：")
    print("  [1] 单步确认模式 — 每一步动作前按 Enter 确认（默认，调试阶段推荐）")
    print("  [2] 连续执行模式 — 一次连贯跑完整个抓取-搬运-放置-归位流程（途中可 Ctrl+C 急停）")
    ans = input("请输入 1/2（直接回车默认 1，输入 q 取消） > ").strip().lower()
    if ans in ("", "1"):
        print(">>> 已选择：单步确认模式")
        return True
    if ans == "2":
        print(">>> 已选择：连续完整执行模式（途中按 Ctrl+C 可急停）")
        return False
    return None


def _restore_robot_safe_state(bot: RobotController):
    try:
        bot.ec.clear()
        bot.robot.setPowerState(False, bot.ec)
        print(f"[安全收尾] 机械臂下电: {bot.ec}")
    except Exception as e:
        print(f"[安全收尾] 下电异常: {e}")
    try:
        bot.ec.clear()
        bot.robot.setOperateMode(xCoreSDK_python.OperateMode.manual, bot.ec)
        print(f"[安全收尾] 切回手动模式: {bot.ec}")
    except Exception as e:
        print(f"[安全收尾] 切回手动模式异常: {e}")


def run_real_demo(mode_override=None):
    bot = RobotController(ROBOT_IP, register_sigint=True)
    gripper = PGIA140(port=GRIPPER_PORT)
    connected_bot = False
    connected_gripper = False

    try:
        bot.connect(reset_toolset=True)
        connected_bot = True
        start_pose = bot.get_current_pose()
        waypoints = compute_waypoints(start_pose)

        if not validate_and_print_plan(start_pose, waypoints):
            print("!!! 安全拦截：存在低于安全下限的航点，拒绝执行！")
            return

        step_confirm = _select_execution_mode(mode_override)
        if step_confirm is None:
            print(">>> 用户取消执行。")
            return

        mode_text = "单步确认" if step_confirm else "连续完整执行"
        print("!!! 安全提示：请确认机械臂下方、+Y 前方及 +X 右侧净空无障碍物，并手握控制器急停开关 !!!")
        ans = input(f"[启动确认] 输入 y 以【{mode_text}】开始执行以上流程 (y/N) > ").strip().lower()
        if ans not in ("y", "yes"):
            print(">>> 用户取消执行。")
            return

        if not gripper.connect():
            raise RuntimeError(f"夹爪串口 {GRIPPER_PORT} 连接失败")
        connected_gripper = True
        cur_status = gripper.get_status()
        if cur_status is None or cur_status["init_state"] != 1:
            if not gripper.initialize():
                raise RuntimeError("夹爪初始化失败")

        (
            wp_vertical,
            wp_forward,
            wp_pick,
            wp_lift,
            wp_right,
            wp_place,
            wp_place_lift,
            wp_home,
        ) = waypoints

        steps = [
            ("张开夹爪准备", "open_gripper", None),
            ("夹爪垂直向下", "move", wp_vertical),
            ("沿+Y前移10cm", "move", wp_forward),
            ("下探抓取(末端距基座10cm)", "move", wp_pick),
            ("轻力闭合抓取并判定结果", "close_and_check", None),
            ("竖直上抬(+12cm)并复核", "move_and_check", wp_lift),
            ("向+X右移10cm并复核", "move_and_check", wp_right),
            ("下探放置(末端距基座10cm)", "move", wp_place),
            ("张开夹爪放下物体", "open_gripper", None),
            ("放后竖直上抬(+12cm)", "move", wp_place_lift),
            ("回归初始位置", "move", wp_home),
        ]

        for idx, (label, kind, payload) in enumerate(steps, 1):
            print(f"\n--- 步骤 {idx}/{len(steps)}: {label} ---")
            if not _confirm_step(label, step_confirm):
                print(">>> 用户提前中止 Demo。")
                break

            if kind == "open_gripper":
                if not gripper.set_motion(GRIPPER_OPEN_POS, force=GRIPPER_FORCE, speed=GRIPPER_SPEED):
                    print(f"!!! [夹爪熔断] '{label}' 失败，已中止流程。")
                    break
                gripper.wait_for_grasp_result(timeout=GRIPPER_TIMEOUT_S)
                time.sleep(SETTLE_TIME_S)

            elif kind == "move":
                _name, target_pose, speed = payload
                if not bot.move_l(target_pose, speed=speed):
                    print(f"!!! [运动熔断] '{label}' 失败，已中止流程。")
                    break

            elif kind == "close_and_check":
                if not gripper.set_motion(GRIPPER_CLOSE_POS, force=GRIPPER_FORCE, speed=GRIPPER_SPEED):
                    print("!!! [夹爪熔断] 闭合抓取失败，已中止流程。")
                    break
                status = gripper.wait_for_grasp_result(timeout=GRIPPER_TIMEOUT_S)
                print_gripper_status("[抓取结果判定]", status)
                if status and status["caught"]:
                    print(">>> 结论：检测到【已夹住物体】！")
                elif status and status["grip_state"] == 1:
                    print(">>> 结论：夹爪到达闭合终点，【未夹到物体（空抓）】。")
                elif status and status["grip_state"] == 3:
                    print(">>> 结论：检测到【物体掉落】！")

            elif kind == "move_and_check":
                _name, target_pose, speed = payload
                if not bot.move_l(target_pose, speed=speed):
                    print(f"!!! [运动熔断] '{label}' 失败，已中止流程。")
                    break
                status_after = gripper.get_status()
                print_gripper_status(f"[{label} 后夹持复核]", status_after)
                if status_after and status_after["caught"]:
                    print(">>> 复核结论：物体仍被【稳定夹持】！")
                elif status_after and status_after["grip_state"] == 3:
                    print(">>> 复核结论：移动过程中【物体掉落】！")
                elif status_after and status_after["grip_state"] == 1:
                    print(">>> 复核结论：当前为空抓状态。")

        print("\n>>> Demo 流程结束。")
    finally:
        if connected_gripper:
            gripper.disconnect()
            print("[安全收尾] 夹爪串口已断开。")
        if connected_bot:
            _restore_robot_safe_state(bot)
            bot.disconnect()


def main():
    parser = argparse.ArgumentParser(description="ROKAE 垂直下探抓取-右移放置-归位 Demo")
    parser.add_argument("--dry-run", action="store_true", help="纯只读预演：读取当前位姿与夹爪状态，不动真机")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--step", action="store_true", help="单步确认模式：每一步动作前按 Enter 确认")
    mode_group.add_argument(
        "--continuous", "--auto", dest="continuous", action="store_true",
        help="连续执行模式：无需逐步按 Enter，一次性完整连贯执行流程",
    )
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run()
    else:
        mode_override = "step" if args.step else ("continuous" if args.continuous else None)
        run_real_demo(mode_override=mode_override)


if __name__ == "__main__":
    main()
