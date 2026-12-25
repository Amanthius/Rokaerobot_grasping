# 实验室真机环境与参数存档（2026-12-25）

本文档记录 **ROKAE XMS5 + Intel RealSense D435i + 大寰 PGIA-140** 在当前实验室工位的实测参数、标准待抓取位姿与下一步衔接清单，方便下次实验直接复用。

---

## 1. 硬件与运行环境

| 项目 | 实测值 / 配置 | 说明 |
| :--- | :--- | :--- |
| **机械臂型号** | `XMS5-R800-W4G3B4C`（6 轴） | 控制器版本 `3.1.2`，`toolset` 零偏 `[0, 0, 0]` |
| **机械臂 IP** | `192.168.0.160` | Windows `RobotNET` 网卡配置 `192.168.0.100/24`（保留原 `192.168.2.140/24` 不影响 AUBO） |
| **深度相机** | `Intel RealSense D435i` | SN: `348122073414`，FW: `5.17.3.10` |
| **相机彩色内参 (`640×480`)** | `fx=605.99, fy=605.89, cx=322.55, cy=246.95` | `depth_scale = 0.001 m` |
| **夹爪** | 大寰 `PGIA-140` | 串口 `/dev/ttyUSB0`（`115200 8N1`，`pymodbus 3.11.4` 使用 `device_id=1`） |
| **GPU / CUDA** | `RTX 4060 Laptop GPU (8 GB)` | CUDA `12.1` |
| **Conda 环境** | **`rokae310`**（Python `3.10.22`） | 保留原 `Rokae`（Python 3.9 ROS Noetic）不动；已装 `torch 2.1.0+cu121`、`open3d`、`pyrealsense2`、`ultralytics`、`CLIP`、`knn_pytorch`、`pointnet2` |
| **WSL2 `usbipd` 透传** | `2-1`（FT232 夹爪）、`2-15`（D435i） | 需放行 Windows 防火墙 TCP `3240` 并关闭 **FlClash TUN 模式** |

---

## 2. 实验室桌面坐标系与物理布局

- **实验台方位**：实验操作台位于机械臂基座坐标系 **`+Y` 轴方向**。
- **侧向平移定义**：俯视 `+Y` 轴，**顺时针旋转 90°（右侧）为基座 `+X` 轴方向**。
- **夹爪物理长度**：`TCP_Z_OFFSET = 0.20 m`（法兰盘中心到夹爪指尖末端 20 cm）。
- **工作台参考高度**：经真机 Demo 实测，`TARGET_TCP_Z = 0.00 m`（即法兰 `Z = 0.20 m`）时指尖位于合适抓放高度，实验台面大致在基座 `Z ≈ 0` 平面附近。

---

## 3. 标准待抓取位姿存档（2026-12-25 只读实测）

实验结束时机械臂停在用户确认的**标准待抓取位姿**（`OperateMode.manual`，`PowerState.off`，夹爪 `init=1, pos=1000/1000` 全开）：

- **法兰位姿 (`flangeInBase`)**：
  - `trans (m)`：`[0.038811, 0.505345, 0.348339]`（配合 `TCP_Z_OFFSET = 0.20 m`，当前指尖 `TCP_Z ≈ 0.1483 m`）
  - `rpy (rad)`：`[3.141569, 0.000168, 1.545443]`
  - `rpy (deg)`：`[180.00°, 0.01°, 88.55°]`
  - `flange +Z`：`[0.00002, -0.00017, -1.00000]`（严格垂直向下）
- **6 轴关节角 (`jointPos`)**：
  - `rad`：`[1.227652, 0.286062, -2.043081, 0.004802, -0.806114, -3.464673]`
  - `deg`：`[70.34°, 16.39°, -117.06°, 0.28°, -46.19°, -198.51°]`

可直接复制到代码中的 Python 常量参考：

```python
STANDBY_FLANGE_POSE = [0.038811, 0.505345, 0.348339, 3.141569, 0.000168, 1.545443]  # m, rad
STANDBY_JOINT_POS   = [1.227652, 0.286062, -2.043081, 0.004802, -0.806114, -3.464673]  # rad
```

---

## 4. 已验证的 Demo 参数表（[demo_fixed_pick_place.py](../tools/demo_fixed_pick_place.py)）

| 参数名 | 实测最优值 | 单位 / 备注 |
| :--- | :--- | :--- |
| `TCP_Z_OFFSET` | `0.20` | `m`（夹爪长度 20 cm） |
| `TARGET_TCP_Z` | `0.00` | `m`（抓放指尖高度，对应法兰 `Z = 0.20 m`） |
| `FORWARD_DX` / `FORWARD_DY` | `0.00` / `0.10` | `m`（沿基座 `+Y` 前移 10 cm） |
| `LIFT_Z` | `0.12` | `m`（抓/放后竖直上抬 12 cm） |
| `RIGHT_SHIFT_DX` / `RIGHT_SHIFT_DY` | `0.10` / `0.00` | `m`（俯视 `+Y` 顺时针 90° 即 `+X` 右移 10 cm） |
| `ROBOT_ROTATE_SPEED` | `10` | `mm/s`（调平速度） |
| `ROBOT_MOVE_SPEED` | `40` | `mm/s`（水平前移 / 右移 / 归位速度） |
| `ROBOT_APPROACH_SPEED` | `30` | `mm/s`（竖直下探 / 上抬速度） |
| `GRIPPER_SPEED` | `20` | `%`（低速减冲击） |
| `GRIPPER_FORCE` | `20` | `%`（PGIA-140 最低力度，保护塑料圆球） |
| `GRIPPER_OPEN_POS` / `GRIPPER_CLOSE_POS` | `1000` / `0` | `0~1000`（设为 `0` 以便 `0x0201` 准确判定 `2=已夹住 / 1=空抓 / 3=掉落`） |
| `MIN_FLANGE_Z` / `MIN_TCP_Z` | `0.0` / `0.00` | `m`（当前 Demo 保护下限） |

运行方式（已支持单步 / 连续双模式）：
```bash
conda activate rokae310
cd /home/martin/Projects/rokae_ws/ROKAErobot/Rokaerobot_grasping

python tools/demo_fixed_pick_place.py --dry-run      # 纯只读预演（不动真机）
python tools/demo_fixed_pick_place.py                # 交互选择：[1] 单步确认 / [2] 连续执行
python tools/demo_fixed_pick_place.py --step         # 直接进入单步确认模式
python tools/demo_fixed_pick_place.py --continuous   # 直接进入连续完整执行模式（Ctrl+C 可急停）
```

---

## 5. 本次完成的代码修复与新增工具

- **修复** [drivers/robot_arm_lib.py](../drivers/robot_arm_lib.py)：
  - 兼容 `xCoreSDK_python` v0.6.0 返回的 `{'ec': ...}` 错误字典，并在每次 SDK 调用前清空 `self.ec`；
  - 修复真机 `cartPosture().pos` 全 0 问题（回退按内旋 `ZYX` 由 `trans + rpy` 组装合法 $SE(3)$ 矩阵）；
  - 兼容 `pymodbus 3.11.4` 的 `device_id` 参数，并校验 Modbus `isError()`；
  - 新增 `PGIA140.get_status()` 和 `PGIA140.wait_for_grasp_result()` 读取夹爪状态与抓取判定。
- **修复** [tests/test_planner_safety.py](../tests/test_planner_safety.py)、[tests/test_roi_and_execution.py](../tests/test_roi_and_execution.py)：强制 `MOCK_MODE=True`，杜绝单元测试误连/上电真机。
- **修复** [yolo_world/yolo_world.py](../yolo_world/yolo_world.py)：默认权重路径锚定到 `yolo_world/yolov8l-worldv2.pt`，删除根目录重复权重。
- **新增**：
  - [tests/test_driver_safety.py](../tests/test_driver_safety.py)（全套 29 项单元测试全部通过）
  - [tools/generate_chessboard_a4.py](../tools/generate_chessboard_a4.py) → 已生成 [config/chessboard_A4_9x6_25mm.pdf](../config/chessboard_A4_9x6_25mm.pdf) 与 `.png`
  - [tools/test_realsense_yolo.py](../tools/test_realsense_yolo.py)（RealSense D435i + YOLO-World + 核心区 3D 深度验证）
  - [tools/demo_fixed_pick_place.py](../tools/demo_fixed_pick_place.py)（垂直下探-抓取-判定-搬运-放置-归位双模式 Demo）

---

## 6. 下次实验衔接清单

1. **打印标定板并实测核验**：100% 无缩放打印 `config/chessboard_A4_9x6_25mm.pdf`，直尺核对 4 格 = `100 mm`。
2. **眼在手标定**：将 [calibration.py](../calibration.py) 中的 `SQUARE_SIZE` 改为实测值（默认模板为 `0.022`，本标定板为 `0.025`），`BOARD_SIZE` 保持 `(9, 6)`，运行 `python calibration.py` 生成 `config/hand_eye_result.txt` 并做 5 cm 指哪打哪核验。
3. **适配主程序工作空间围栏（关键）**：[robot_grasping.py](../robot_grasping.py) 目前默认 `WORKSPACE_BOUNDS` 偏向 `+X`（`x: (0.15, 0.75)`），下次正式联调前需改为适配实验台 **`+Y` 方向** 与 `z_tcp ≈ 0.00` 的安全范围（并同步更新 `DROP_POSE_XYZ`）。
4. **配置 `DEEPSEEK_API_KEY`** → 启动 `yolo_world/yolo_world.py` → 运行 `python tools/diagnostic_probes.py` 自检 → 启动 `python robot_grasping.py` 进行全流程 AI 视觉抓取。
