# **ROKAE 机械臂 AI 视觉抓取系统 (ROKAE AI Visual Grasping System)**

基于 **ROKAE (珞石) 机械臂**、**Intel RealSense D435** 相机与 **大寰 (DH-Robotics) PGIA-140** 夹爪构建的端到端 AI 抓取部署项目。

系统深度集成了 **LLM 任务规划**、**YOLO-World 开放词汇检测** 与 **GraspNet 6-DoF 姿态生成**。项目核心亮点在于实现了严谨的眼在手（Eye-in-Hand）坐标变换链条，能够将视觉生成的抓取位姿精准转化为机械臂的执行动作。


### 🎬 真机抓取演示 (Real-Robot Demo)
<img src="docs/assets/demo_grasp.gif" width="320" />

> **📚 项目核心文档导航**
> - **[系统架构与工程契约 (ARCHITECTURE.md)](docs/ARCHITECTURE.md)** — 端到端数据流契约、五大坐标系数学推导、模块边界与核心技术选型
> - **[架构决策与排障档案 (DECISIONS.md)](docs/DECISIONS.md)** — 从多源坐标误差、视锥背景穿透到三级物理二分探针的工程复盘（ADR）
> - **[从零部署与真机操作手册 (PROJECT_OVERVIEW.md)](docs/PROJECT_OVERVIEW.md)** — 环境变量速查表、WSL2 硬件透传与真机首测标准流程
> - **[实验室真机参数与待机位姿存档 (LAB_SETUP_NOTES.md)](docs/LAB_SETUP_NOTES.md)** — 当前工位 `+Y` 方向实测参数、标准待抓取位姿与下一步衔接清单

## **🌟 核心特性**

* **LLM 语义驱动**: 集成 DeepSeek 接口，支持通过自然语言生成 JSON 白名单规划，并在真机动作前强制人工确认。  
* **2D-3D 非对称深度锁感知**: 采用 YOLOv8-world-v2 开放词汇检测 + `graspnet/roi_selector.py` 局部视锥高密推理、全局点云碰撞复核与 `[-6cm, +12cm]` 非对称深度门控，兼顾小目标精度与防背景视锥穿透。  
* **轴向刺入与运动闭环熔断**: 预备点沿 TCP 局部 `-Z` 轴向后退（适配斜向避障抓取），抓稳后沿基座 `+Z` 竖直抬升；全航点过 3D 电子围栏并实时监控 `move_l` 状态熔断。  
* **三级物理二分诊断探针**: 内置起飞前配置体检、WSL2 无头 2D-3D 匹配快照（`logs/latest_grasp_debug.jpg`）与棋盘格原点 5cm 悬停“指哪打哪”验证。

## **📂 项目结构**

```text
├── docs/                     # 系统架构、排障档案 (ADR)、操作手册、实验室存档与演示动图
├── libs/
│   ├── knn/                  # GraspNet 依赖的 KNN 算子
│   └── pointnet2/            # GraspNet 依赖的 PointNet2 算子
├── Release/                  # ROKAE xCoreSDK 预编译库与 SDK_CHANGELOG.md
├── environments/
│   ├── requirements.txt      # pip 依赖清单
│   └── environment.yml       # Conda 环境配置
├── yolo_world/
│   ├── yolo_world.py         # 基于 Flask 的目标检测服务端 (含 /detect 与 /health)
│   └── demo.py               # 检测服务调用示例
├── drivers/
│   ├── robot_arm_lib.py      # 珞石机器人与夹爪统一驱动库
│   └── camera_realsense.py   # RealSense 相机纯驱动封装
├── example/
│   ├── realsense_cv_experiments.py # RealSense 视觉实验集
│   └── *_example.py          # ROKAE SDK 官方示例
├── graspnet/                 # 抓取位姿生成与 2D-3D ROI 非对称深度锁模块
├── tools/
│   ├── diagnostic_probes.py  # 三级物理二分诊断探针（自检 / 视觉快照 / 5cm 悬停验证）
│   ├── generate_chessboard_a4.py # A4 1:1 手眼标定棋盘格生成脚本
│   ├── test_realsense_yolo.py    # RealSense D435i + YOLO-World 3D 联合校验脚本
│   └── demo_fixed_pick_place.py  # 垂直下探-抓取-判定-搬运-归位双模式 Demo
├── config/
│   ├── hand_eye_result.txt.example # 手眼标定 4x4 矩阵格式示例
│   └── keys.txt.example      # LLM API 密钥配置模板
├── tests/                    # 离线坐标闭环、ROI 深度锁、诊断探针与安全单元测试
├── calibration.py            # 眼在手自动/手动标定程序
├── robot_grasping.py         # AI 抓取系统主程序
└── setup_path.py             # 环境库路径自动配置脚本
```

## **🛠️ 环境安装与编译**

### **1. 基础依赖**

建议使用 **Python 3.10**（Linux/WSL 真机环境与 `Release/linux` 预编译 SDK 匹配）。

可以直接使用下面命令：

```bash
pip install -r environments/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

或者使用 conda：

```bash
conda env create -f environments/environment.yml
```

或者手动安装核心包：

```bash
pip install numpy opencv-python open3d scipy openai pymodbus requests flask ultralytics pyrealsense2
```

### **2\. 编译 GraspNet 关键算子 (必选)**

GraspNet 需要编译 C++/CUDA 算子。请进入相应目录执行安装：

\# 安装 KNN 模块  
cd libs/knn  
python setup.py install

\# 安装 PointNet2 模块  
cd ../pointnet2  
python setup.py install

### **3\. 环境导出 (备份)**

如需导出当前 Python 环境配置：

pip freeze \> requirements.txt

## **🚀 使用方法**

### **第一步：启动视觉检测服务**

开放词汇目标检测作为独立的服务运行。客户端将图片进行 Base64 编码并指定类别文本传给服务端。

cd yolo\_world  
python yolo\_world.py

测试检测服务:  
- 健康检查: `curl http://127.0.0.1:5000/health`（返回 `{"status": "ok"}`）
- 运行 `python yolo_world/demo.py`，确认 `classes = ['cup']` 等类别是否能被正确框选。

<img width="180" height="200" alt="image" src="https://github.com/user-attachments/assets/eb520500-73cb-48f8-b391-ea71ba7f9076" />
<img width="180" height="200" alt="image" src="https://github.com/user-attachments/assets/866d9514-1159-4ab0-9479-942ec5adfb54" />


### **第二步：配置 LLM 密钥**

推荐在 WSL/Ubuntu 终端中通过环境变量配置 **DeepSeek API Key**：

```bash
export DEEPSEEK_API_KEY="sk-your-deepseek-api-key-here"
```

如需使用文件方式，可参考 `config/keys.txt.example` 复制创建 `config/keys.txt`（已加入 `.gitignore`，切勿提交至版本库）。

* **接口地址**: `https://api.deepseek.com`（可通过 `DEEPSEEK_BASE_URL` 覆盖）
* **模型版本**: `deepseek-chat`（可通过 `DEEPSEEK_MODEL` 覆盖）
* **安全规划机制**: 系统采用结构化 JSON 白名单调度与真机执行前人工确认（`y/N`），不执行任何动态生成代码。

### **第三步：手眼标定与离线单元测试**

1. **离线单元测试**（无需连接真机或相机即可验证全链路坐标映射与安全围栏）：

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

2. **眼在手标定**（真机首次部署或相机拆装后必做）：

```bash
python calibration.py
```

标定完成后请查看控制台输出的**重投影一致性 RMS 误差**，建议确认 `< 10 mm` 后，按 **`v`** 键执行棋盘格原点正上方 `5.0 cm` **指哪打哪直尺核验**；结果自动保存至 `config/hand_eye_result.txt`。

### **第四步：起飞前自检与启动主程序**

先运行起飞前自检探针核对标定矩阵、3D 围栏与服务连通性：

```bash
python tools/diagnostic_probes.py
```

确认机械臂 IP (`192.168.0.160`) 与夹爪串口 (`/dev/ttyUSB0`) 连接正常（可通过环境变量 `ROBOT_IP`、`GRIPPER_PORT` 覆盖）后启动主程序：

```bash
python robot_grasping.py
```

程序启动后，在控制台直接输入中文指令即可生成结构化抓取计划，核对目标位置与步骤并输入 `y` 确认后开始执行。

## **⚙️ 硬件与安全注意事项**

1. **夹爪权限**: 若提示串口无法打开，请执行 `sudo chmod 666 /dev/ttyUSB0`。
2. **TCP 与深度补偿**: 在 `robot_grasping.py` 中确保 `TCP_Z_OFFSET` 匹配你的实际夹爪长度（法兰中心到指尖），并可根据夹爪指尖长度微调 `USE_GRASP_DEPTH` / `GRASP_DEPTH_OFFSET`。
3. **3D 安全电子围栏**: `WORKSPACE_BOUNDS` 限制了 TCP 的 X/Y/Z 活动范围及法兰最低高度，请根据你的实际工作台尺寸调整上下限。
4. **坐标变换**: 主程序已包含 `ZYX` 内旋欧拉角与轴向对齐逻辑，将 GraspNet 默认的 `+X` 接近方向映射为机械臂 TCP `+Z` 接近方向，并在连接时重置控制器残留 `Toolset` 零偏。

## **💬 交流与支持**

**遇到问题？** 如果你在部署过程中遇到任何疑问或 Bug，欢迎通过 Issues 提出，我会尽快回复。

**觉得有用？** 如果这个项目对你的研究或工程有所帮助，能否请你点亮右上角的 ⭐ Star？你的支持是我持续优化的动力！

## **⚖️ 致谢与版权声明 (License)**

### **GraspNet-Baseline**

本项目中 graspnet/ 模块及 libs/ 中的编译代码源自以下开源项目：

* **项目名称**: [GraspNet-1Billion](https://github.com/graspnet/graspnet-baseline)  
* **相关论文**: *"GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping" (CVPR 2020\)*  
* **版权所有**: 
* **许可协议条款**:All data, labels, code and models belong to the graspnet team, MVIG, SJTU and are freely available for free non-commercial use, and may be redistributed under these conditions. For commercial queries, please drop an email at fhaoshu at gmail\_dot\_com and cc lucewu at sjtu.edu.cn .

### **其他**

* **YOLO-World**: 遵循 Ultralytics 开源许可。  
* **ROKAE SDK**: 版权归珞石(北京)科技有限公司所有。
