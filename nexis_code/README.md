# `nexis_code/` —— Nexis Code

## 1. 目录结构

```
nexis_code/
├── nexis_core/     # ★ 核心 SDK ：nexarm/ 子包 / robotics / backend / utils / robot_model / config
├── nexis_ros2/  # ROS2 工作空间（`src/` 下六个包目录为占位，真实包 Ch10 起落地）
├── chapt/           # 章节教学示例脚本（一次性演示）
├── test/            # 六域算法离线测试、后端接入测试与整机验证
├── quick_start/     # 快速上手
├── .agents/skills/  # 4 个 skill：nexis-arm-creator / nexis-robotics-creator / nexis-ros2pkg-creator / nexis-ros2-operator
└── pyproject.toml   # 工程配置与依赖
```

## 2. 基本架构

核心包 `nexis_core` 自底向上分层，导入单向、无环：

```
   nexis_ros2/src/nexis_arm 
              ↓ 依赖
   ┌──────────────────────────────────────────────────────────────┐
   │  nexarm/   组合根：NexArm（主类） · nexArm（对象创建入口）        │
   ├──────────────────────────────────────────────────────────────┤
   │  robotics/  算法层（子包：ABC基类功能定义+子类具体功能实现+显式注册表）│
   │             ← 仅依赖 utils（按属性约定调用 arm，不反向依赖nexarm） │
   │  backend/  硬件后端通信（基类定义功能 + 子类实现具体型号功能和选型）  │
   ├──────────────────────────────────────────────────────────────┤
   │  utils/    types（共享类型） · transforms（数学） · limits（限位）│
   └──────────────────────────────────────────────────────────────┘
   robot_model/（URDF+meshes）  config/（型号配置 YAML） ← 资产，nexarm 运行期加载
```

核心概念：

- **`NexArm` 机械臂类（组合根）**：完整机械臂 = arm 本体 + end 执行器。**型号差异由配置表达**：新型号 = `config/<型号>.yaml` + `robot_model/` URDF 资产 + `backend/backend_*.py`。config 必需且构造时经类内自检。
- **型号接入与维护**见[程序代码库第 5 节](../docs/nexis_code.md#5-接入新型号的机械臂)。在 `nexis_code/` 下向 Agent 说明型号和任务，[nexis-arm-creator](.agents/skills/nexis-arm-creator/SKILL.md) 可引导新型号接入，也可单独检查或完善已有型号。缺少 URDF 和网格时，先按[第七章第 5 节](../docs/chapt7_urdf.md#5-本章实践使用-solidworks-导出并验收-nexis-机械臂-urdf)从 CAD 导出。文件齐全后由 Agent 直接核对模型。
- **对象创建入口 `nexArm`**：按型号名（唯一参数）创建机械臂——四步固定顺序校验（config 文件 / backend 注册名 / robot_model 资产路径 / 构造自检），**任一步失败抛携带具体原因的异常（不返回 None）**，错误消息附可用型号列表；型号唯一标识 = yaml 文件名，URDF 目录 `robot_model/<型号>/` 同名。`listArm()` 列出当前可用型号。
- **整臂测试**运行 `uv run python test/nexarm_test.py` 打开脚本自带的交互窗口。Agent 用 `uv run python test/nexarm_test.py --headless --model rebot_arm_b601_dm --step offline` 离线验证。用 `--step factory` 单查对象创建，用 `--list` 查看编号。完成[离线检查、后端验收和标定](../docs/nexis_code.md#54-测试硬件后端与整臂)后，整臂真机项目仅由现场人员逐项执行。
- **运动状态机 MotionFSM**（核心运动能力）：start 后自动经 HOME 进入 MOTION 运动状态，该运动状态由 plan/ctrl 两线程提供。各运动态在进入及维持时检查电机后端的模式与使能，不一致时自动恢复；失败时跳过该拍并在下拍重试。ZERO 状态运动结束、到位后保持失能，HOLD 状态则持续保持锁定位置；退出 MOTION 状态时目标帧立即清空，重新进入须重设。
- **安全监视器**：用 `arm.set_monitor_rules([rule])` 注册规则，再用 `arm.start_monitor()` 启动监视线程。关节故障、反馈超时等情况需要自行定义响应规则。[例程 07](quick_start/07_safety_monitor.py) 演示关节超速规则。
- **可视化**：只读显示机械臂实时状态；示波器支持变量勾选、目标对比与近 60 秒历史回看。
- **robotics算法**：`config/<model>.yaml` 的 `robotics:` 段按各域注册名选型（全部加载+首个激活）；六域算法需注册在各域  `init` 中的 `REGISTRY`。运行时通过 `arm.set_<域>_solver(名)` 切换算法求解器。

- **硬件后端**由 `backend.name` 选择。运行 `uv run python test/backend_test.py` 打开脚本自带的交互窗口，Agent 用 `uv run python test/backend_test.py --headless --sub backend_rebot_arm_b601_dm --step offline` 测试对应子类。连接会设置默认模式，可能写入增益，断开时可能失能。经现场人员明确许可后，Agent 仅可执行后端连接和读取测试，其他真机项目由现场人员执行。

控制器按目标与反馈所在空间分层：`JointPositionDirectController` 用 POSITION 模式直传 q；`JointPositionVelocityController` 用 MIT 跟踪 q/dq；`CartPoseDirectController` 将 pose 经 IK 转为 q；`CartPoseTwistJointController` 将 pose/twist 经 IK 与雅可比伪逆转为 q/dq 后交给 MIT；`CartPoseFeedbackPositionController` 用实测 q 的 FK 位姿误差生成 POSITION 指令；`CartPoseTwistFeedbackController` 用实测 FK/J 形成笛卡尔位姿与速度闭环（dq 先经可调一阶低通），再将 q/dq 目标交给 MIT。`CartPosePinvController` 是基于内部指令位形积分的 POSITION 实现；`CartImpedanceController` 输出笛卡尔阻抗力矩，面向后续接触任务。

## 3. 环境安装

**核心库（第 1~9 章，uv 工作流）**：

```bash
cd nexis_code
curl -LsSf https://astral.sh/uv/install.sh | sh # 若未安装uv则执行，若已安装则可跳过 
uv sync                    # 创建 .venv + 按 uv.lock 安装全部依赖
source .venv/bin/activate  # 激活后直接用 python；或免激活用 uv run <命令>
```

**ROS2 部分（第十章起）**：
工作空间 `nexis_ros2/`（ROS2 Jazzy，系统环境；`src/` 下 `nexis_arm`、`nexis_interfaces`、`nexis_teleop`、`nexis_vision`、`nexis_agent`、`nexis_demo` 六个目录为占位，真实包第十章起落地）；包创建流程与环境准备见 [`.agents/skills/nexis-ros2pkg-creator/SKILL.md`](.agents/skills/nexis-ros2pkg-creator/SKILL.md)。

## 4. 快速开始

```python
import time
from nexis_core import nexArm, MotionState   # 创建入口 + 状态枚举（型号名 = config/rebot_arm_b601_dm.yaml 文件名）

arm = nexArm("rebot_arm_b601_dm")            # 四步校验任一失败 → 抛携带具体原因的异常（不返回 None）
arm.connect_arm()                    # 连接真机本体（末端 connect_end() 同构）
arm.enable_arm()                     # 使能本体电机（状态机进入各状态时也会自动检查使能）
arm.start_motion_fsm()               # 启动运动状态机（自动迁移 DISABLE→HOME→MOTION）
arm.wait_for_motion_state(MotionState.MOTION)  # 等待就绪再发定时目标（1=到达 / 0=超时；真机行程远可传大 timeout）
arm.set_target_joint(time.time() + 3.0, arm.home_arm)  # 关节目标：3 秒后到达 home 位形
arm.stop_motion_fsm()                # 停止状态机（阻塞安全停机：回零失能；更高危事件时直接失能）
arm.close()                          # 安全退出（失能 + 断开；亦可用 with 语句）
```

完整例程清单见教程使用篇的`快速上手`章，对应程序示例位于[quick_start](./quick_start/)。

## 5. 运行教学章节示例

```bash
cd nexis_code
python chapt/chapt2/chapt2_T_demo.py                    # 运行章节示例（PySide6 GUI）
# 第三章：平面 2R、解析多解与连续位姿 IK
python chapt/chapt3/chapt3_planar_2r_ik_demo.py
python chapt/chapt3/chapt3_analytic_ik_solutions_demo.py
python chapt/chapt3/chapt3_continuous_pose_ik_demo.py rebot_arm_b601_dm
# 第四章：自包含 GUI 演示雅可比、奇异性与静力学；真机脚本估计末端负载
python chapt/chapt4/chapt4_jacobian_singularity_statics_demo.py
python chapt/chapt4/chapt4_payload_mass_estimation_hardware_demo.py rebot_arm_b601_dm
# 第六章：单关节 PID、三种关节控制方式与真机阻尼拖动
python chapt/chapt6/chapt6_joint_pid_response_demo.py
python chapt/chapt6/chapt6_joint_control_modes_hardware_demo.py rebot_arm_b601_dm
python chapt/chapt6/chapt6_drag_teach_hardware_demo.py rebot_arm_b601_dm
# 基础篇综合实践：抓取放置（先移开物块空跑，再正式运行）
python chapt/basics_pick_and_place/basics_pick_and_place.py rebot_arm_b601_dm
```

## 6. 验证第六章新增控制器

先运行不连接硬件的通用控制域回归和逐实现数学检查：

```bash
cd nexis_code
uv run python test/ctrl_test.py rebot_arm_b601_dm --headless
uv run python test/new_controllers_development_check.py
uv run python test/new_controllers_tracking_visualization.py
```

跟踪可视化默认对 5 个控制器分别运行离线闭环，输出目标/实际曲线、误差曲线和原始 CSV 到 `test/output/controller_tracking/`。可用 `--controller <名称> --show` 只运行一个控制器并显示窗口。

真机验收脚本默认仅显示计划；追加 `--execute` 后仍需在终端输入 `MOVE` 才会连接和运动。每次只测一个控制器，逐拍记录目标关节/TCP 与实测反馈，结束后在 `test/output/controller_tracking_hardware/` 保存 PNG 跟踪曲线和 CSV 原始数据；正常结束、异常或 `Ctrl+C` 都会失能：

```bash
uv run python test/new_controllers_hardware_test.py rebot_arm_b601_dm joint_position_velocity
uv run python test/new_controllers_hardware_test.py rebot_arm_b601_dm joint_position_velocity --execute
# 全关节经 MIT q/dq 平滑运动到型号配置 home_arm（建议延长时间）
uv run python test/new_controllers_hardware_test.py rebot_arm_b601_dm joint_position_velocity --home --duration 8 --hold 2 --execute --show
```

追加 `--show` 可在失能收尾后显示曲线窗口；笛卡尔控制器的实际 TCP 由真机实测 `q` 经 FK 计算，实际末端速度由 `J(q)dq` 计算。

可选控制器为 `joint_position_velocity`、`cart_pose_twist_joint`、`cart_pose_feedback_position`、`cart_pose_twist_feedback` 和 `resolved_rate`。默认动作幅度为单关节 `2°` 或 TCP 沿基座 X 轴 `5 mm`。
