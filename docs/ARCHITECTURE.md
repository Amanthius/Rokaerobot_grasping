# 系统架构与工程契约全景 (System Architecture)

> **文档定位**：本文档定义 ROKAE 机械臂 AI 视觉抓取系统的端到端数据流契约、五大坐标系数学规范、模块边界及核心架构选型权衡（Trade-offs）。操作手册与环境搭建请参见 [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md)，真机排障与设计取舍记录请参见 [DECISIONS.md](DECISIONS.md)。

---

## 1. 系统定位与软硬件技术栈

本系统是一套面向非结构化桌面场景的**端到端具身智能视觉抓取闭环系统**：
- **硬件层**：ROKAE (珞石) 6-DoF 机械臂 (`xCoreSDK_python`) + Intel RealSense D435 RGB-D 相机 (`pyrealsense2`) + 大寰 (DH-Robotics) PGIA-140 平行电爪 (Modbus-RTU)。
- **认知与感知层**：DeepSeek LLM（结构化 JSON 白名单任务规划）+ YOLOv8-World-v2（独立 Flask 微服务，开放词汇 2D 目标检测）+ GraspNet-Baseline（PointNet++ 6-DoF 抓取候选生成与无模型碰撞检测）。
- **工程保障层**：2D-3D 非对称深度门控 ROI 融合 + Eye-in-Hand 刚体变换链 + 4 航点 3D 电子围栏与运动状态熔断 + 三级物理二分诊断探针。

---

## 2. 端到端数据流与维度契约拓扑图

```mermaid
flowchart TD
    U["用户中文指令 (stdin)"] --> LLM["DeepSeek LLM (plan_from_llm)"]
    LLM --> VAL["JSON 白名单校验 (parse_and_validate_plan)"]
    VAL --> CONF{"真机人工确认? (y/N)"}
    CONF -- "取消" --> END1["中止任务"]
    CONF -- "确认" --> CAP["同步采集: RGB-D + 法兰位姿 T_capture (4x4)"]
    CAP --> YOLO["YOLO-World HTTP (/detect) -> bbox [x1,y1,x2,y2]"]
    CAP --> PCD["Open3D 生成全局点云 (BGR->RGB, voxel=5mm)"]
    YOLO --> DEPTH["roi_selector: 核心区测深 z_obj + 视锥裁剪 (-15cm~+20cm)"]
    PCD --> DEPTH
    DEPTH --> GNET["GraspBaseline: 局部高密点云推理 + 全局点云碰撞复核"]
    GNET --> GATE["roi_selector: 2D投影 + 非对称深度锁 (-6cm~+12cm)"]
    GATE --> SNAP["诊断探针: 落盘 logs/latest_grasp_debug.jpg"]
    GATE --> TRANS["EyeInHandTransformer: T_base_tcp -> 航点生成 (轴向刺入+竖直抬升)"]
    TRANS --> FENCE{"4航点 3D 电子围栏校验 (目标/预备/抬升/放置)"}
    FENCE -- "越界" --> END2["安全拦截并熔断"]
    FENCE -- "通过" --> EXEC["ROKAE move_l (-> bool) + PGIA140 闭环执行"]
```

---

## 3. 五大坐标系定义与刚体变换链

### 3.1 坐标系物理定义与单位约定

| 坐标系符号 | 物理基准位置 | 轴向与单位约定 |
| :--- | :--- | :--- |
| `base` | 机械臂底座最下方安装底面中心（`Z=0`） | 世界固定基准，`+Z` 竖直向上；单位：米 / 弧度 |
| `flange` | 机械臂末端法兰盘中心 | `+Z` 垂直法兰盘向外，通过 `CoordinateType.flangeInBase` 读取 |
| `cam` | RealSense D435 彩色相机光心 | `+Z` 沿光轴向前，`+X` 向右，`+Y` 向下 |
| `grasp` | GraspNet 预测的夹爪局部坐标系 | `+X` 为接近方向（指向物体），`+Y` 为两指开合方向 |
| `tcp` | 闭合夹爪的物理指尖工具中心点 | `+Z` 为接近方向，位于法兰 `+Z` 方向 `TCP_Z_OFFSET`（默认 `0.20m`）处 |

### 3.2 刚体变换与航点运动学公式

在 [EyeInHandTransformer.calculate_target_poses](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/robot_grasping.py#L250-L292) 中，从相机系抓取位姿到机械臂基座目标法兰位姿的严格闭环公式为：

$$T_{\text{base\_tcp}} = T_{\text{base\_flange(capture)}} \cdot T_{\text{flange\_cam}} \cdot T_{\text{cam\_grasp}} \cdot T_{\text{depth}} \cdot T_{\text{grasp\_align}}$$

$$T_{\text{base\_flange\_goal}} = T_{\text{base\_tcp}} \cdot T_{\text{flange\_tcp}}^{-1}$$

其中：
1. **$T_{\text{depth}}$**：当 `USE_GRASP_DEPTH=True` 时，沿 `grasp` 局部 `+X` 轴前移 `grasp.depth + GRASP_DEPTH_OFFSET`；
2. **$T_{\text{grasp\_align}}$**：旋转部分为 $R_y(+90^\circ)$，将 GraspNet `+X` 接近轴严格映射至机械臂 TCP `+Z` 接近轴；
3. **垂直防缠绕约束**：当接近方向大致朝下（$z_z < -0.8$）时强制正交修正为 `[0, 0, -1]`，并在 `'ZYX'` 内旋偏航角 $|\text{yaw}| > 90^\circ$ 时旋转 $180^\circ$ 避免手腕线缆缠绕；
4. **非对称接近与撤离航点**（`compute_grasp_waypoints`）：
   - **预备点（Pre-Grasp）**：沿 TCP 局部接近轴反方向（`-Z`）后退 `0.12m`，即 $p_{\text{pre}} = p_{\text{goal}} - 0.12 \cdot \hat{z}_{\text{tcp}}$，适配上方有障碍时的斜向无刮蹭刺入；
   - **抬升点（Post-Grasp Lift）**：夹爪闭合后沿世界基座 `+Z` 轴竖直抬升 `0.12m`，即 $p_{\text{lift}} = p_{\text{goal}} + [0, 0, 0.12]^T$，消除桌面摩擦与倾覆力矩。

---

## 4. 核心模块职责与边界契约

| 模块文件 | 核心职责（只做什么） | 明确边界（不做什么） |
| :--- | :--- | :--- |
| [robot_grasping.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/robot_grasping.py) | 任务调度总控、Eye-in-Hand 变换、航点生成、4 航点围栏校核与运动熔断 | 不直接处理底层 Modbus 寄存器、不承载模型训练或 HTTP 服务路由 |
| [roi_selector.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/graspnet/roi_selector.py) | 纯 NumPy 核心区测深 `z_obj`、视锥点云裁剪、2D+非对称深度锁筛选 | 不耦合硬件驱动、不强依赖 Open3D（支持离线纯 NumPy 单测） |
| [graspnet.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/graspnet/graspnet.py) | GraspNet 推理与 `ModelFreeCollisionDetector` 碰撞复核（支持 `collision_cloud`） | 不负责相机内参投影与 2D 检测框筛选 |
| [yolo_world.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/yolo_world/yolo_world.py) | 独立 Flask HTTP 微服务（`/detect`, `/health`）、载荷校验、并发锁与限流 | 不参与 3D 坐标计算或机械臂控制 |
| [robot_arm_lib.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/drivers/robot_arm_lib.py) | ROKAE 控制器封装（`'ec'` 错误码校验、`p.pos` SE(3) 校验 + `'ZYX'` 回退、`Toolset` 归零、`move_l -> bool`）与 PGIA-140 夹爪控制（`device_id` 自适应、`isError()` 校验、`0x0200~0x0202` 抓取状态判定） | 不做业务逻辑决策或接管全局 `SIGINT` 清理链 |
| [camera_realsense.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/drivers/camera_realsense.py) | D435 RGB-D 对齐采集（输出 `bgr8` 与 `z16`）及内参读取 | 不包含任何上层 CV 实验或点云处理逻辑 |
| [calibration.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/calibration.py) | 自动/手动眼在手标定、一致性 RMS 残差校验与 `'v'` 键 5cm 悬停验证 | 不在缺失标定板时静默生成假矩阵 |
| [diagnostic_probes.py](file:///c:/Users/10956/Desktop/Rokaerobot_grasping-main/tools/diagnostic_probes.py) | 三级物理二分探针：起飞前自检、WSL2 无头视觉快照、棋盘格 5cm 悬停验算 | 不反向引入业务状态循环依赖 |
| [tools/](../tools/) 配套调试工具 | `generate_chessboard_a4.py`（A4 矢量棋盘格生成）、`test_realsense_yolo.py`（RealSense + YOLO-World 3D 联合校验）、`demo_fixed_pick_place.py`（单步/连续双模式真机抓取搬运 Demo） | 独立于主 AI 抓取闭环，不接入 LLM 调度 |

---

## 5. 关键技术选型与权衡（Why A, Not B）

1. **为什么采用「局部视锥高密推理 + 全局点云碰撞复核 + 非对称深度锁」，而不是纯前置裁剪或纯全局推理？**
   - **纯全局推理**会让桌面背景吃掉 80% 的点云采样配额，小物体表面点稀疏导致漏抓，且 2D 框投影在三维空间是一条无限延伸的视锥射线，极易误抓背后桌面高分点。
   - **纯前置裁剪**把周边桌面和邻近物体裁掉后，GraspNet 内部的碰撞检测器会陷入“碰撞盲区”（把被裁掉的桌面当成空气），导致真机下探撞桌。
   - **折中融合方案**：先用 `[-15cm, +20cm]` + 外扩 `30px` 裁剪局部高密点云保证抓姿质量，再将候选集传回**完整场景点云**做碰撞复核，最后用 `[-6cm, +12cm]` 非对称深度锁（前紧防飞点，后宽兼容大物体侧后方）精准锁定目标。
2. **为什么将 YOLO-World 拆分为独立 Flask 微服务而非与主程序同进程？**
   - 隔离 `ultralytics` 与 `PointNet2/ROKAE SDK` 的依赖及显存生命周期；主程序调试重启时无需反复冷加载大模型权重；通过 `_model_lock` 线程锁防止并发请求下 `set_classes()` 词表竞态覆盖。
3. **为什么采用「`p.pos` SE(3) 校验 + 内旋 `'ZYX'` `trans/rpy` 回退 + 控制器 `Toolset` 归零」，而非无条件信任 `p.pos` 或示教器工具坐标？**
   - 彻底消除控制器内置 `Toolset` 与 Python 侧 `TCP_Z_OFFSET` 叠加产生的双重偏置；同时真机实测 `xCoreSDK_python` v0.6.0 中 `cartPosture().pos` 返回全 0（见 `ADR-005`），通过 `_is_valid_se3_matrix()` 校验并在无效时自动按内旋 **`'ZYX'`** 由 `trans + rpy` 重建 $SE(3)$ 矩阵，兼顾矩阵直通兼容与真机可靠性。

---

## 6. 核心工程不变量红线（8 Invariants）

1. **欧拉角顺规**：ROKAE RPY 严格对应内旋 **`'ZYX'`**（大写），真机优先走 4×4 矩阵直通接口。
2. **轴向映射**：`R_grasp2robot` 严格为 $R_y(+90^\circ)$，将 GraspNet `+X` 映射至 TCP `+Z`。
3. **基准零偏**：机械臂读取 `flangeInBase`，`connect()` 时重置控制器残留 `Toolset`。
4. **色彩通道隔离**：相机输出 `bgr8`，YOLO 直接编码 BGR，Open3D 构建点云前转 RGB；标定提取第 4 项 `color_image`。
5. **安全规划白名单**：严禁使用 `exec()` / `eval()`，LLM 输出必须经 `parse_and_validate_plan()` JSON 白名单校验与人工 `y/N` 确认。
6. **标定矩阵 `strict` 校验**：真机模式缺失或非合法 $SO(3)$ 矩阵直接抛错中止，严禁回退 `np.eye(4)`。
7. **全航点围栏与运动熔断**：目标、预备、抬升、放置 4 个航点全量过 `WORKSPACE_BOUNDS`；任一 `move_l` 返回 `False` 立即中止后续序列，绝不在未到位时闭合夹爪。
8. **零静默吞错与可观测性**：禁止无日志 `except` 吞错；每次视觉筛选自动记录拒绝统计并落盘 `logs/latest_grasp_debug.jpg`。
