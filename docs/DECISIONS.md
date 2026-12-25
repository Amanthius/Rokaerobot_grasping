# 架构决策与真机排障复盘档案 (Architecture Decision Records)

> 本文档以工程主理人视角记录本项目从原型搭建到真机稳定性攻坚过程中的核心技术取舍与排障复盘，遵循 **`故障现象 -> 排除的弯路 -> 最终根因与拍板方案`** 结构。

---

## ADR-001：根治“固定点能抓、先看后抓总偏数十厘米”的多源耦合运动学误差

### 1. 故障现象
在早期联调中，使用固定示教坐标驱动机械臂能稳定完成抓取；但一旦接入 RealSense + GraspNet 执行“先看后抓”，末端位置总是严重偏离目标（偏差可达 30cm 以上），且相机拍照倾斜角度越大，偏差越离谱，仿佛机械臂完全“不知道物体在哪里”。

### 2. 排除的弯路
最初在全链路耦合的状态下，反复怀疑“手眼矩阵是不是求逆求反了”或“某一个坐标轴正负号写错了”，通过开关 `INVERT_HAND_EYE` 和手动试凑欧拉角顺序来盲调。由于多个旋转与平移误差相互叠加，改对一个角度往往又把另一个姿态拉偏，始终无法收敛。

### 3. 底层根因与拍板方案
通过剥离各环节做数学单点验算，最终锁定 **4 个叠加的底层根因**：
1. **标定源头与基准漂移**：[calibration.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/calibration.py) 早期误取了 `get_frames()` 返回四元组的第一项（`depth_frame`）送入棋盘格角点检测；同时驱动层误用 `endInRef` 且未清零示教器残留 `Toolset`，导致 `TCP_Z_OFFSET` 被双重叠加。
2. **欧拉角内外旋顺规混用**：ROKAE 控制器与手眼标定使用**内旋 `ZYX`**（$R_z R_y R_x$），而早期代码在 `scipy.spatial.transform.Rotation.from_euler` 中误用了小写 **`'zyx'`**（外旋），倾斜拍照时位姿直接发散。
3. **接近轴方向反转 180°**：GraspNet 局部 `+X` 为接近方向，ROKAE TCP `+Z` 为接近方向，早期 `R_grasp2robot` 误写为 $R_y(-90^\circ)$，导致接近轴反向 180° 且 `TCP_Z_OFFSET` 朝反方向累加。
4. **RGB/BGR 通道反转**：相机输出 `bgr8`，主程序传给 YOLO 前又误执行 `COLOR_RGB2BGR`，导致颜色失真影响目标框置信度。

**拍板方案**：
- 在 [robot_arm_lib.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/drivers/robot_arm_lib.py) 中强制 `flangeInBase` 并在连接时清零 `Toolset`，新增 `4×4` 齐次矩阵直通接口彻底规避欧拉角歧义；
- 将欧拉角转换统一为大写 **`'ZYX'`**，将 `R_grasp2robot` 修正为 $R_y(+90^\circ)$，并修复标定帧提取与 BGR/RGB 隔离。
- **量化验证**：在 [test_kinematics.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/tests/test_kinematics.py) 的倾斜拍照闭环对比中，位置误差从 **`35.35 cm`（夹角偏差 `121.07°`）** 降至 **`< 1e-6 m`（夹角偏差 `< 1e-6°`）**。

---

## ADR-002：针对视锥背景穿透与大寰夹爪行程的非对称深度门控双层感知

### 1. 故障现象
解决运动学映射后，“先看后抓”在杂乱桌面或斜拍视角下仍偶发“指鹿为马”抓向目标后方桌面边缘的空抓现象；另一方面，如果用小物体包围盒粗暴裁剪点云，又会出现抓点插进桌面或大物体侧后方抓点被误杀的问题。

### 2. 方案权衡（Why Not 纯裁剪 / 纯全局）
- **纯全局推理 + 2D 框投影**：2D 框在 3D 空间对应无限延伸的视锥射线，后方桌面的高分抓点投影同样落在框内，必然引发视锥穿透误抓；且大桌面背景点吃掉 80% 采样点，小物体点云稀疏易漏抓。
- **纯前置裁剪**：把物体周围桌面和邻近障碍物裁掉后，GraspNet 内部的 `ModelFreeCollisionDetector` 会产生“碰撞盲区”，把被裁掉的桌面当成空气。

### 3. 最终拍板方案
在 [roi_selector.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/graspnet/roi_selector.py) 与 [graspnet.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/graspnet/graspnet.py) 中实施**分层感知 + 全局碰撞复核**：
1. **核心区抗噪测深**：对 YOLO 检测框内缩 25% 取有效深度中位数 `z_obj`（测量物体朝向相机的前表面，抵抗框边缘背景像素干扰）。
2. **第一层（局部高密生成 + 全局碰撞复核）**：按框外扩 `30px` 与深度窗 `[z_obj - 0.15m, z_obj + 0.20m]` 裁剪高密局部点云送入 GraspNet 生成高质量候选，再将完整场景点云作为 `collision_cloud` 传回做碰撞检测，兼顾小目标密度与全局防碰撞。
3. **第二层（非对称深度锁）**：大寰 PGIA-140 最大行程为 `80mm`，但目标前后纵深可达 `10~15cm`。由于 `z_obj` 锚定的是物体前表面、厚度向 `+Z_cam` 后方延伸，筛选门控采用**前紧 `-0.06m`（拦截前景飞点）、后宽 `+0.12m`（兼容大物体侧后方抓点，同时拦截 20cm 外桌面背景）**的非对称设计。

---

## ADR-003：斜向避障抓取的“轴向刺入 + 竖直脱离”非对称航点与闭环熔断

### 1. 故障现象与物理隐患
1. 原预备点直接在目标法兰 Z 轴上 `+0.12m`（沿世界基座 `+Z` 抬高）。当物体上方有隔板或采用侧面斜向抓取时，机械臂从斜上方直线切入会导致夹爪侧壁横扫撞翻目标。
2. 原默认放置点 `DROP_POSE_XYZ` 的法兰高度为 `0.20m`，减去 `TCP_Z_OFFSET = 0.20m` 后指尖高度为 `0.00m`（贴桌擦撞且无法通过电子围栏）。
3. 驱动层 `move_l()` 报错后无返回值，主程序在运动失败后仍会继续闭合夹爪并向放置点移动。

### 2. 最终拍板方案
- **接近与撤离解耦**（`compute_grasp_waypoints()`）：
  - **预备 → 抓取**：沿 **TCP 自身接近轴反方向（局部 `-Z`）** 后退 `0.12m` 生成预备点，实现顺着手指指向的轴向无刮蹭刺入；
  - **抓取 → 抬升**：抓稳后**禁止原路斜退**（防止桌面静摩擦力对重物产生倾覆力矩将物体从平行指间别脱），改为沿 **世界基座 `+Z` 轴**竖直抬升 `0.12m` 瞬间脱离桌面。
- **全航点围栏与运动熔断**：将 `DROP_POSE_XYZ` 调整为 `Z = 0.25m`（指尖离桌 5cm）；目标/预备/抬升/放置 4 航点全量过 `check_pose_safety()`；`RobotController.move_l()` 统一返回 `bool`，主程序遇 `False` 立即熔断中止。

---

## ADR-004：废弃 `exec()` 转向白名单规划，建立“三级物理二分诊断探针”

### 1. 背景痛点
早期直接对 LLM 输出执行 `exec()` 存在严重 RCE 与机械臂失控风险；且真机出现抓取偏差时，缺少将“配置错误 / 标定误差 / 视觉选点误差”快速二分隔离的工具，只能靠重跑全流程猜测。

### 2. 最终拍板方案
1. **LLM 安全规划**：[robot_grasping.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/robot_grasping.py) 强制 DeepSeek 输出纯 JSON，经 `parse_and_validate_plan()` 白名单动作校验与人工 `y/N` 确认后执行。
2. **三级物理二分探针**（[diagnostic_probes.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/tools/diagnostic_probes.py)）：
   - **Level 1（起飞前自检）**：`python tools/diagnostic_probes.py` 上电前校验标定矩阵 $SO(3)$ 合法性、围栏自洽性与 YOLO 服务状态；
   - **Level 2（视觉黑匣子快照）**：WSL2 无头自动渲染 `logs/latest_grasp_debug.jpg`，红叉标出被深度锁淘汰的穿透点、绿十字标出命中点，3 秒定责视觉选点是否准确；
   - **Level 3（标定“指哪打哪”验算）**：在 [calibration.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/calibration.py) 中按 `'v'` 键，彻底剔除 YOLO 与 GraspNet，用闭合夹爪低速悬停至棋盘格左上角第 1 内角点正上方 `5.0cm`，通过直尺实测瞬间区分“手眼标定偏置（水平偏）”与“`TCP_Z_OFFSET` 偏置（水平准但高度偏）”。

---

## ADR-005：真机首次联调暴露的驱动、服务与测试隔离契约修复

### 1. 故障现象
在 **ROKAE XMS5-R800-W4G3B4C (`xCoreSDK_python` v0.6.0)** + **RealSense D435i** + **大寰 PGIA-140 (`pymodbus 3.11.4`)** 真机首次全链路联调时，暴露出 4 类与离线 Mock 假设不符的问题：
1. **SDK 错误码漏判**：真机返回错误字典为 `{'ec': <int>, 'message': <str>}`，而驱动层统一读取 `self.ec.get('code', 0)`，导致连接、上电或运动报错时无法触发熔断；且 `self.ec` 未在调用前清空，存在旧错误码残留风险。
2. **`cartPosture().pos` 真机返回全 0**：调用 `robot.cartPosture(CoordinateType.flangeInBase, ec)` 时，仅 `p.trans` 与 `p.rpy` 有真实数据，`p.pos` 为 16 个 `0.0`，导致 `get_current_matrix()` 返回全零矩阵，直接波及手眼标定、5cm 悬停验证和主程序 `T_capture`。
3. **`pymodbus 3.11+` 参数名变更与状态盲区**：`pymodbus 3.11.4` 已将从站参数 `slave=` 替换为 `device_id=`，且原 `PGIA140` 未校验返回对象的 `isError()`、也缺少抓取结果寄存器 `0x0200~0x0202` 的读取方法。
4. **单元测试真机泄漏 & YOLO 权重随 CWD 重复下载**：
   - `tests/test_planner_safety.py` 与 `tests/test_roi_and_execution.py` 未强制 `MOCK_MODE=True`，在真机连通时运行 `unittest` 会直接调用 `RoboticVisionSystem()` 触碰真实机械臂与夹爪（曾导致短暂上电与夹爪初始化/张开，未发送运动指令）；
   - `yolo_world/yolo_world.py` 默认权重路径写为相对 CWD 的 `"yolov8l-worldv2.pt"`，在项目根目录启动服务时会忽略 `yolo_world/` 下已有权重并重新下载。

### 2. 最终拍板方案与量化验证
1. **驱动层错误码与矩阵防御**（[robot_arm_lib.py](../drivers/robot_arm_lib.py)）：
   - 新增 `get_sdk_error_code(ec)` 优先读取 `'ec'`（兼容 `'code'`），每次 SDK 调用前执行 `self.ec.clear()`，并在 `connect()` 中通过 `_check_ec()` 逐一校验 `connectToRobot`、`setOperateMode`、`setPowerState`、`setMotionControlMode`。
   - `get_current_matrix()` 新增 `_is_valid_se3_matrix()` 校验 `p.pos`，无效或全 0 时自动调用 `_pose_to_homogeneous_matrix(p.trans, p.rpy)` 按内旋 **`'ZYX'`** 组装标准 $SE(3)$ 矩阵（真机只读实测与 `rokae_pose_to_matrix(pose)` 偏差为 **`5.07e-16`**）。
2. **夹爪协议兼容与闭环状态检测**（[robot_arm_lib.py](../drivers/robot_arm_lib.py)）：
   - `PGIA140` 通过 `inspect.signature` 自动探测 `('device_id', 'slave', 'unit')`，重试降级链更新为 `device_id -> slave -> unit -> none`；`initialize()` / `set_motion()` 统一检查 `isError()`；
   - 新增 `get_status()` 与 `wait_for_grasp_result()` 读取 `0x0200~0x0202`（区分 `0=运动中 / 1=未夹到物体 / 2=已夹住物体 / 3=物体掉落`），支撑轻力抓取塑料圆球后的夹持判定与上抬复核。
3. **测试隔离与权重路径锚定**：
   - 为 `test_planner_safety.py` 与 `test_roi_and_execution.py` 加上 `patch("robot_grasping.MOCK_MODE", True)`，并新增 [test_driver_safety.py](../tests/test_driver_safety.py)（9 项离线 Mock 测试）；全量单元测试扩充至 **29/29 通过**（零真机接触）。
   - 将 [yolo_world/yolo_world.py](../yolo_world/yolo_world.py) 默认权重锚定为脚本所在目录的 `yolo_world/yolov8l-worldv2.pt`（仍支持 `YOLO_WORLD_WEIGHTS` 覆盖）。
4. **配套工具与工位存档**：新增 A4 矢量棋盘格生成器、RealSense + YOLO-World 联合校验脚本、单步/连续双模式真机抓取 Demo，并将实测工位参数与标准待抓取位姿固化至 [LAB_SETUP_NOTES.md](LAB_SETUP_NOTES.md)。
