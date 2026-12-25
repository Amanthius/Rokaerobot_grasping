# ROKAE 机械臂 AI 视觉抓取系统 — 从零部署与真机操作手册

> **文档导航**：本文档侧重环境搭建、环境变量速查与真机首测标准操作流程（SOP）。系统架构与数学契约请参见 [ARCHITECTURE.md](ARCHITECTURE.md)，核心设计取舍与排障复盘请参见 [DECISIONS.md](DECISIONS.md)，当前实验室工位实测参数与标准待抓取位姿请参见 [LAB_SETUP_NOTES.md](LAB_SETUP_NOTES.md)。

---

## 1. 快速上下文摘要（开发者速览）

- **项目目标**：基于 **ROKAE (珞石) 机械臂 + Intel RealSense D435 相机 + 大寰 PGIA-140 电爪**，实现“中文自然语言指令 → 大模型结构化规划 → 开放词汇目标检测 → 非对称深度锁 ROI 6-DoF 抓取预测 → 眼在手坐标变换 → 物理抓取放置”的端到端视觉抓取闭环。
- **目标运行环境**：**Windows WSL2 Ubuntu（Python 3.10）** + CUDA 12.1（匹配 `Release/linux` 预编译 `cpython-310` SDK）。
- **核心技术栈**：`xCoreSDK_python` (ROKAE)、`pyrealsense2`、`pymodbus` (Modbus-RTU)、`ultralytics` (YOLOv8-world-v2 + Flask)、`GraspNet-Baseline` (PyTorch + PointNet2 + KNN)、`Open3D`、`SciPy`、`OpenAI SDK` (DeepSeek API)。

### 必须遵守的 8 条工程不变量（修改代码前必读）
1. **欧拉角顺规**：ROKAE RPY 与 `calibration.py` 均为**内旋 ZYX**（$R_z(r_z) R_y(r_y) R_x(r_x)$）。在 `scipy.spatial.transform.Rotation` 中**必须使用大写 `'ZYX'`**，严禁使用小写 `'zyx'`；真机优先使用 `get_current_matrix()` / `move_l(T_4x4)` 直通 4×4 齐次矩阵。
2. **GraspNet → ROKAE 轴向映射**：GraspNet 局部 `+X` 为接近方向、`+Y` 为开合方向；ROKAE TCP `+Z` 为接近方向。`EyeInHandTransformer.R_grasp2robot` **必须为 $R_y(+90^\circ)$**（`[[0,0,1],[0,1,0],[-1,0,0]]`）。
3. **机械臂基准坐标系**：驱动层 `get_current_pose()` / `get_current_matrix()` 默认使用 `CoordinateType.flangeInBase`，并在 `connect()` 时重置控制器 `Toolset` 为零偏，防止与 Python 侧 `TCP_Z_OFFSET` 叠加双重偏移。
4. **相机色彩通道约定**：`RealsenseCamera` 输出 `rs.format.bgr8`（BGR），`robot_grasping.py` 中 `self.current_color` 保持 BGR 供 YOLO 直接编码，仅在构建 Open3D 点云前转为 RGB；`calibration.py` 必须提取 `get_frames()` 返回四元组的第 4 项 `color_image`。
5. **安全规划红线**：**严禁恢复 `exec()` / `eval()`**。大模型只能通过 `plan_from_llm()` 输出结构化 JSON，经 `parse_and_validate_plan()` 白名单校验，并在真机人工确认后由 `execute_plan()` 执行。
6. **标定矩阵严禁盲退**：真机模式下（`strict=True`），`config/hand_eye_result.txt` 缺失或非合法 $SO(3)$ 齐次矩阵时**必须抛错中止**，禁止静默回退 `np.eye(4)`。
7. **全航点围栏与运动熔断**：目标、预备、抬升、放置 4 个航点全量过 `WORKSPACE_BOUNDS`；任一 `move_l()` 返回 `False` 立即熔断中止后续序列，严禁未到位时盲抓。
8. **零静默吞错与可观测性**：感知/推理异常必须打印诊断上下文，每次识别默认落盘 `logs/latest_grasp_debug.jpg` 视觉匹配快照。

---

## 2. 优化后的完整目录结构与文件职责字典

```text
Rokaerobot_grasping-main/
├── robot_grasping.py                 # 【核心入口】集成感知、LLM规划、坐标变换、安全围栏与抓取执行
├── calibration.py                    # 【标定入口】Eye-in-Hand 自动/手动手眼标定与 RMS 一致性校验
├── setup_path.py                     # 跨平台自动注入 Release/windows 或 Release/linux SDK 路径
├── README.md                         # 项目简介、快速导航与使用入口
├── .gitignore                        # 忽略缓存、构建产物、logs/*.log、config/keys.txt 等敏感文件
│
├── config/                           # 运行时配置与标定板目录
│   ├── keys.txt.example              # DeepSeek API 密钥文件模板（推荐优先用环境变量）
│   ├── hand_eye_result.txt.example   # 4x4 手眼标定矩阵格式示例（真机需运行 calibration.py 生成）
│   ├── chessboard_A4_9x6_25mm.pdf    # A4 1:1 矢量标定棋盘格（10x7 格，单格 25mm，供打印）
│   └── chessboard_A4_9x6_25mm.png    # 300 DPI 棋盘格位图备份
│
├── drivers/                          # 硬件驱动层（纯净无实验代码）
│   ├── robot_arm_lib.py              # RobotController (ROKAE SDK) 与 PGIA140 (Modbus-RTU 夹爪)
│   └── camera_realsense.py           # RealsenseCamera 封装 (RGB-D 对齐采集与内参读取)
│
├── yolo_world/                       # 开放词汇 2D 目标检测微服务
│   ├── yolo_world.py                 # Flask HTTP 服务 (/detect, /health)，默认锚定本目录权重
│   ├── demo.py                       # 检测服务客户端测试示例
│   └── 1.jpg, 2.jpg                  # 测试样例图片
│
├── graspnet/                         # 6-DoF 抓取位姿估计模块 (源自 GraspNet-Baseline，非商用)
│   ├── graspnet.py                   # GraspBaseline 推理封装 (支持局部推理 + 全局碰撞复核)
│   ├── roi_selector.py               # 纯 NumPy 核心区测深、视锥裁剪与非对称深度锁筛选
│   ├── grasp.py                      # Grasp / GraspGroup 数据结构与 NMS/排序/可视化
│   ├── checkpoints/checkpoint-rs.tar # 预训练模型权重
│   ├── models/                       # GraspNet 网络结构、碰撞检测、损失与解码
│   └── utils/                        # 点云/旋转工具及 dexnet 依赖库
│
├── tools/                            # 工程诊断、标定板与真机联调工具
│   ├── diagnostic_probes.py          # 三级物理二分探针（起飞前自检 / 视觉快照 / 指哪打哪）
│   ├── generate_chessboard_a4.py     # 生成标准 A4 1:1 手眼标定棋盘格 PDF/PNG
│   ├── test_realsense_yolo.py        # RealSense D435i + YOLO-World + 3D 深度联合校验脚本
│   └── demo_fixed_pick_place.py      # 垂直下探-轻力抓取-状态判定-搬运-归位双模式 Demo
│
├── libs/                             # C++/CUDA 算子源码（需在目标环境编译）
│   ├── knn/                          # KNN CUDA/CPU 扩展 (setup.py)
│   └── pointnet2/                    # PointNet++ CUDA 扩展 (setup.py)
│
├── Release/                          # ROKAE 官方 xCoreSDK 预编译库与示例依赖
│   ├── SDK_CHANGELOG.md              # xCoreSDK 版本更新日志
│   ├── linux/                        # Linux x86_64 Python 3.10 (.so + .pyi)
│   └── windows/                      # Windows amd64 Python 3.12 (.dll + .pyd + .pyi)
│
├── environments/                     # 依赖清单
│   ├── requirements.txt              # pip 依赖清单（含 PyTorch CUDA 源提示）
│   └── environment.yml               # Conda 环境定义
│
├── tests/                            # 离线自动化单元测试（强制 Mock，不触碰真机）
│   ├── test_driver_safety.py         # 'ec' 错误码、p.pos 回退、device_id 与夹爪状态解析测试
│   ├── test_kinematics.py            # 欧拉角顺规、Eye-in-Hand 闭环精度、标定一致性测试
│   ├── test_planner_safety.py        # JSON 白名单规划、注入拦截、3D 围栏、人工确认门控测试
│   ├── test_services.py              # YOLO-World 参数校验与 Flask 接口测试
│   ├── test_roi_and_execution.py     # 非对称深度锁、斜向预抓/竖直抬升与运动熔断测试
│   └── test_diagnostic_probes.py     # 起飞前自检、视觉快照渲染与指哪打哪 5cm 悬停闭环测试
│
├── example/                          # SDK 官方示例与独立视觉实验
│   ├── realsense_cv_experiments.py   # RealSense + OpenCV 视觉实验集（已从驱动层剥离）
│   └── *_example.py                  # ROKAE xCoreSDK 各类运动/力控/状态读取示例
│
├── docs/                             # 系统架构、决策档案、操作手册与实验室存档
│   ├── ARCHITECTURE.md               # 系统架构全景、五大坐标系数学规范与模块契约
│   ├── DECISIONS.md                  # 架构决策与真机排障复盘档案 (ADR-001 ~ ADR-005)
│   ├── PROJECT_OVERVIEW.md           # 本文档：从零部署与真机操作手册
│   ├── LAB_SETUP_NOTES.md            # 实验室工位实测参数、标准待抓取位姿与衔接清单
│   └── assets/demo_grasp.gif         # README 展示用真机抓取演示动图
│
└── logs/                             # 运行日志与最新视觉诊断快照 (latest_grasp_debug.jpg)
```

---

## 3. 系统架构与端到端数据流

```mermaid
flowchart TD
    U["用户中文指令 (stdin)"] --> LLM["DeepSeek LLM (plan_from_llm)"]
    LLM --> VAL["JSON 白名单校验 (parse_and_validate_plan)"]
    VAL --> CONF{"真机人工确认? (y/N)"}
    CONF -- 取消 --> END1["中止本次任务"]
    CONF -- 确认 --> CAM["RealsenseCamera 采集 RGB-D + 同步记录 T_capture"]
    CAM --> YOLO["YOLO-World HTTP 服务 (/detect, BGR->JPG)"]
    CAM --> PCD["Open3D 生成体素下采样点云 (BGR->RGB)"]
    PCD --> GNET["GraspBaseline 推理 + 碰撞检测"]
    YOLO --> MATCH["2D-3D 投影一致性筛选 (select_best_grasp)"]
    GNET --> MATCH
    MATCH --> TRANS["EyeInHandTransformer 坐标变换 + 垂直下探约束"]
    TRANS --> FENCE{"3D 安全电子围栏校验 (check_pose_safety)"}
    FENCE -- 越界 --> END2["安全拦截取消动作"]
    FENCE -- 通过 --> EXEC["ROKAE move_l + PGIA140 夹爪抓取放置"]
```

---

## 4. 核心坐标系与数学变换规范

### 4.1 关键坐标系定义
| 坐标系符号 | 物理含义 | 轴向约定 |
| :--- | :--- | :--- |
| `base` | ROKAE 机械臂基座坐标系 | 控制器固定世界基准，单位：米 / 弧度 |
| `flange` | 机械臂末端法兰中心坐标系 | `+Z` 垂直法兰盘向外，由 `flangeInBase` 读取 |
| `cam` | RealSense D435 彩色光心坐标系 | `+Z` 沿光轴向前，`+X` 向右，`+Y` 向下 |
| `grasp` | GraspNet 预测的夹爪局部坐标系 | `+X` 为接近方向（指向物体），`+Y` 为两指开合方向 |
| `tcp` | 夹爪指尖工具中心点坐标系 | `+Z` 为接近方向，位于法兰 `+Z` 方向 `TCP_Z_OFFSET` 处 |

### 4.2 全链路变换公式
在 `EyeInHandTransformer.calculate_target_poses()` 中：
$$T_{\text{base\_tcp}} = T_{\text{base\_flange(capture)}} \cdot T_{\text{flange\_cam}} \cdot T_{\text{cam\_grasp}} \cdot T_{\text{depth}} \cdot T_{\text{grasp\_align}}$$
$$T_{\text{base\_flange\_goal}} = T_{\text{base\_tcp}} \cdot T_{\text{flange\_tcp}}^{-1}$$
其中：
- $T_{\text{depth}}$ 沿 `grasp` 局部 `+X` 轴前移 `grasp.depth + GRASP_DEPTH_OFFSET`（当 `USE_GRASP_DEPTH=True` 时生效）；
- $T_{\text{grasp\_align}}$ 的旋转部分为 `R_grasp2robot` $= R_y(+90^\circ)$；
- `_enforce_vertical_attack()` 在接近方向大致朝下（$z_z < -0.8$）时将姿态正交修正为垂直向下 `[0, 0, -1]`，并在 `'ZYX'` 偏航角超过 $\pm 90^\circ$ 时旋转 $180^\circ$ 防止手腕线缆缠绕。

### 4.3 手眼标定一致性校验公式
`calibration.py` 使用 `cv2.CALIB_HAND_EYE_DANIILIDIS` 求解 $AX = XB$ 后，调用 `evaluate_hand_eye_consistency()` 对所有采样计算标定板原点在基座系下的反推位置：
$$p_{\text{base}}^{(i)} = R_{g2b}^{(i)} \left(R_{c2g} \, t_{t2c}^{(i)} + t_{c2g}\right) + t_{g2b}^{(i)}$$
若所有采样点的 **RMS 偏差 `> 10.0 mm`**，说明标定质量异常，控制台会输出高危告警。

---

## 5. 配置参数与环境变量速查表

### 5.1 环境变量（推荐在 WSL `~/.bashrc` 或启动脚本中配置）
| 变量名 | 默认值 | 作用说明 |
| :--- | :--- | :--- |
| `DEEPSEEK_API_KEY` | 无（回退 `config/keys.txt`） | DeepSeek 大模型 API 密钥 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | LLM 接口地址 |
| `DEEPSEEK_MODEL` | `deepseek-chat` | LLM 模型名称 |
| `ROBOT_IP` | `192.168.0.160` | ROKAE 机械臂控制箱 IP |
| `GRIPPER_PORT` | `/dev/ttyUSB0` | PGIA-140 夹爪串口设备路径 |
| `YOLO_SERVER_URL` | `http://127.0.0.1:5000/detect` | 主程序调用 YOLO 服务的地址 |
| `YOLO_HOST` / `YOLO_PORT` | `127.0.0.1` / `5000` | YOLO Flask 服务监听地址与端口 |
| `YOLO_CONF` | `0.05` | YOLO 默认检测置信度阈值 |
| `YOLO_WORLD_WEIGHTS` | `yolov8l-worldv2.pt` | YOLO-World 权重文件路径 |

### 5.2 核心物理与安全常量（位于 `robot_grasping.py`）
| 常量名 | 默认值 | 作用说明 |
| :--- | :--- | :--- |
| `TCP_Z_OFFSET` | `0.20` | 法兰中心到夹爪指尖的 Z 轴距离（米），**需按实测修改** |
| `USE_GRASP_DEPTH` | `True` | 是否启用 `grasp.depth` 沿接近轴深度补偿 |
| `GRASP_DEPTH_OFFSET` | `0.0` | 深度补偿额外微调量（米） |
| `WORKSPACE_BOUNDS` | `x:(0.15,0.75), y:(-0.5,0.5), z_tcp:(0.01,0.65), z_flange:(0.03,0.85)` | 3D 工作空间安全围栏，**首测前需按实际桌面调整** |
| `PRE_GRASP_OFFSET` | `0.12` | 预备点沿 TCP 局部 `-Z` 接近轴反方向后退距离（米） |
| `POST_GRASP_LIFT` | `0.12` | 抓稳后沿世界基座 `+Z` 轴竖直抬升高度（米） |
| `DROP_POSE_XYZ` | `[0.3, -0.3, 0.25, 3.14, 0, 0]` | 预设放置点位 `[x, y, z, rx, ry, rz]`（指尖距桌面约 5cm） |
| `SAVE_DEBUG_SNAPSHOT` | `1`（默认开启） | 是否自动将每次视觉筛选的 2D-3D 快照保存至 `logs/latest_grasp_debug.jpg` |
| `REQUIRE_CONFIRMATION` | `True` | 真机执行动作前是否要求人工输入 `y/N` 确认 |
| `MAX_PLAN_STEPS` | `5` | 单次 LLM 规划允许的最大动作步数 |

---

## 6. 从零部署到真机运行的完整步骤（WSL2 Ubuntu）

### 第一步：准备 Python 3.10 环境与编译 CUDA 算子
```bash
# 1. 创建并激活 Python 3.10 环境（推荐；勿混用含 ROS Noetic 的 Python 3.9 环境）
conda create -n rokae310 python=3.10 -y
conda activate rokae310

# 2. 固定 setuptools（确保 torch 2.1.0 编译 CUDA 算子时可用 pkg_resources）
pip install "setuptools==75.8.0" "wheel==0.45.1"

# 3. 安装基础依赖（含 PyTorch CUDA 12.1 源）
pip install -r environments/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

# 4. 安装 YOLO-World 文本编码器依赖（不升级 numpy/torch）
pip install ftfy regex
pip install --no-deps git+https://github.com/ultralytics/CLIP.git

# 5. 编译 GraspNet 必需的 C++/CUDA 算子
cd libs/knn && pip install --no-build-isolation --no-deps .
cd ../pointnet2 && pip install --no-build-isolation --no-deps .
cd ../..
```

### 第二步：WSL 硬件透传与串口权限
- 在 Windows 管理员 PowerShell 中先放行 `usbipd` 所需的 TCP `3240` 端口（若使用代理软件请先关闭 **FlClash TUN 模式**），再用 `usbipd` 将 RealSense D435i 与 USB-RS485 夹爪适配器附加到 WSL2：
```powershell
New-NetFirewallRule -DisplayName "usbipd WSL" -Direction Inbound -Protocol TCP -LocalPort 3240 -Action Allow
usbipd attach --wsl --busid <夹爪BUSID>
usbipd attach --wsl --busid <相机BUSID>
```
- 在 WSL Ubuntu 终端中赋予串口读写权限（若当前用户已在 `dialout` 组则无需 `chmod`；若设备漂移为 `/dev/ttyUSB1`，请通过 `export GRIPPER_PORT=/dev/ttyUSB1` 指定）：
```bash
sudo chmod 666 /dev/ttyUSB0
```
- 确认 WSL 可 `ping` 通机械臂控制箱 IP（默认 `192.168.0.160`）。

### 第三步：配置密钥并运行离线单元测试
```bash
export DEEPSEEK_API_KEY="sk-your-deepseek-api-key-here"
python -m unittest discover -s tests -p "test_*.py" -v
```
> 预期输出：`Ran 29 tests ... OK`（测试强制 Mock，即使真机已连接也不会触发上电或动作）。

### 第四步：眼在手标定与「指哪打哪」5cm 悬停验证（真机首测必做）
1. 将 `9×6`（方格边长 `0.022m`，可按实际标定板修改 `calibration.py` 顶部 `BOARD_SIZE` 与 `SQUARE_SIZE`）棋盘格平放于工作台。
2. 运行标定程序：
```bash
python calibration.py
```
3. 在可视化窗口确认棋盘格角点与三色坐标轴正确叠加后，按 `a` 自动采集（或多次移动后按 `s` 手动采集），最后按 `c` 计算结果。
4. **验收标准**：控制台输出的 `重投影一致性 RMS 误差` 应 **`< 10 mm`**（理想 `< 3 mm`），结果自动保存至 `config/hand_eye_result.txt`。
5. **指哪打哪验证（强烈建议）**：计算保存后，在窗口按 **`v`** 键并保持夹爪闭合为指针状态；核对终端算出的棋盘格原点基座高度与桌面一致后，输入 `y` 让指尖低速悬停至左上角第 1 内角点正上方 **`5.0 cm`**，用直尺实测水平对齐度与 `5.0 cm` 垂直间距，锁定手眼矩阵与 `TCP_Z_OFFSET` 精度。

### 第五步：启动 YOLO-World 视觉检测服务
在**第一个终端**启动服务并验证健康状态：
```bash
cd yolo_world
python yolo_world.py
```
在**第二个终端**验证服务就绪：
```bash
curl http://127.0.0.1:5000/health
# 返回 {"status":"ok"} 即为正常
```

### 第六步：起飞前自检与启动主抓取程序（低速首测）
1. 首测前先执行起飞前诊断探针确认标定矩阵、围栏与服务状态全部就绪：
```bash
python tools/diagnostic_probes.py
```
2. 确认 [robot_grasping.py](../robot_grasping.py) 中的 `TCP_Z_OFFSET`、`WORKSPACE_BOUNDS` 与 `DROP_POSE_XYZ` 符合当前物理环境。
3. 在项目根目录运行：
```bash
python robot_grasping.py
```
4. 输入中文指令（例如：`帮我抓取桌子上的杯子`），系统将打印 JSON 解析后的动作清单并询问 `[安全确认] 确认驱动机械臂执行以上动作? (y/N) > `，确认无误后输入 `y` 执行。若抓取偏斜，可随时打开 `logs/latest_grasp_debug.jpg` 查看 2D-3D 匹配快照定责。

---

## 7. 测试体系、常见问题排查与安全红线

### 7.1 离线测试命令
- 全量单元测试：`python -m unittest discover -s tests -p "test_*.py" -v`
- 起飞前配置自检：`python tools/diagnostic_probes.py --no-network`
- 语法快速检查：`python -m py_compile robot_grasping.py calibration.py drivers/robot_arm_lib.py drivers/camera_realsense.py yolo_world/yolo_world.py graspnet/graspnet.py graspnet/roi_selector.py tools/diagnostic_probes.py`

### 7.2 常见问题排查（Troubleshooting）
| 现象 | 可能原因 | 排查与解决方式 |
| :--- | :--- | :--- |
| 报错 `未找到手眼标定文件` | `strict=True` 禁止真机盲抓 | 先运行 `python calibration.py` 生成 `config/hand_eye_result.txt` |
| 提示 `安全拦截（目标点/预备点）` | 计算的 TCP 坐标超出 `WORKSPACE_BOUNDS` | 检查标定矩阵精度及 `TCP_Z_OFFSET`，按实际桌面调整 `WORKSPACE_BOUNDS` |
| 夹爪串口打不开 | 权限不足或 WSL 设备号漂移 | 执行 `ls /dev/ttyUSB*`、`sudo chmod 666 /dev/ttyUSB0` 或设置 `GRIPPER_PORT` |
| 机械臂抓取高度总是偏高/偏低 ~2cm | `USE_GRASP_DEPTH` 或 `TCP_Z_OFFSET` 偏差 | 实测指尖长度更新 `TCP_Z_OFFSET`，或微调 `GRASP_DEPTH_OFFSET` |
| YOLO-World 无法识别物体 | 英文类别词表或服务未启动 | 检查 `curl http://127.0.0.1:5000/health`，确认物体英文名符合 COCO/开放词汇习惯 |
| `torch.load` 在旧版 PyTorch 报错 | PyTorch `< 2.0` 不支持 `weights_only` | 代码已内置自动回退，但建议升级至 `torch>=2.1.0` |

### 7.3 安全与合规红线
- **物理安全**：首测或更改 `TCP_Z_OFFSET`/`WORKSPACE_BOUNDS` 后，操作人员必须手握控制器急停开关，确保 `DROP_POSE_XYZ` 直线路径无障碍物。
- **许可合规**：`graspnet/` 与 `libs/` 遵循 GraspNet-1Billion **非商用开源协议**，不可直接用于商业产品。
- **密钥安全**：严禁将真实 `config/keys.txt` 或含真实设备日志提交至任何公开仓库。
