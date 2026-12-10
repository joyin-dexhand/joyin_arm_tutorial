# `joyarm_code/` —— JoyArm 代码库

## 1. 目录结构

```
joyarm_code/
├── joyarm_core/     # ★ 核心 SDK ：joyarm / robotics / backend / utils / robot_model / config
├── joyarm_ros2/  # ROS2 工作空间（Ch10 落地）
├── chapt/           # 章节教学示例脚本（一次性演示）
├── test/            # 测试（fkine/ikine/jac/dyn/traj/ctrl 六域离线测试脚本，双形态）
├── quick_start/     # 快速上手
├── .agents/skills/  
└── pyproject.toml   # 工程配置与依赖
```

## 2. 基本架构

核心包 `joyarm_core` 自底向上分层，导入单向、无环：

```
   joyarm_ros2/src/joyarm_node 
              ↓ 依赖
   ┌──────────────────────────────────────────────────────────────┐
   │  joyarm/   组合根：JoyArm（主类） · joyArm（对象创建入口）        │
   ├──────────────────────────────────────────────────────────────┤
   │  robotics/  算法层（子包：ABC基类功能定义+子类具体功能实现+显式注册表）│
   │             ← 仅依赖 utils（按属性约定调用 arm，不反向依赖joyarm） │
   │  backend/  硬件后端通信（基类定义功能 + 子类实现具体型号功能和选型）  │
   ├──────────────────────────────────────────────────────────────┤
   │  utils/    types（共享类型） · transforms（数学） · limits（限位）│
   └──────────────────────────────────────────────────────────────┘
   robot_model/（URDF+meshes）  config/（型号配置 YAML） ← 资产，joyarm 运行期加载
```

核心概念：

- **`JoyArm` 机械臂类（组合根）**：完整机械臂 = arm 本体 + end 执行器。**型号差异由配置表达**：新型号 = `config/<型号>.yaml` + `robot_model/` URDF 资产 + `backend/backend_*.py`。config 必需且构造时经类内自检。
- **对象创建入口 `joyArm`**：按型号名（唯一参数）创建机械臂——四步固定顺序校验（config 文件 / backend 注册名 / robot_model 资产路径 / 构造自检），**任一步失败抛携带具体原因的异常（不返回 None）**，错误消息附可用型号列表；型号唯一标识 = yaml 文件名，URDF 目录 `robot_model/<型号>/` 同名。`listArm()` 列出当前可用型号。
- **运动状态机 MotionFSM**（核心运动能力）：start 后自动经 HOME 进入 MOTION 运动状态，该运动状态由 plan/ctrl 两线程提供。各运动态在进入及维持时检查电机后端的模式与使能，不一致时自动恢复；失败时跳过该拍并在下拍重试。ZERO 状态运动结束、到位后保持失能，HOLD 状态则持续保持锁定位置；退出 MOTION 状态时目标帧立即清空，重新进入须重设。
- **安全监视器**：状态机运行后启动，状态机运行期间自动按规则进行安全判断与事件设置，用于快速切换状态机的状态。如：某关节速度超速后自动进入状态机的 DAMP 状态，以避免失控和危险。
- **可视化**：只读显示机械臂实时状态；示波器支持变量勾选、目标对比与近 60 秒历史回看。
- **robotics算法**：`config/<model>.yaml` 的 `robotics:` 段按各域注册名选型（全部加载+首个激活）；六域算法需注册在各域  `init` 中的 `REGISTRY`。运行时通过 `arm.set_<域>_solver(名)` 切换算法求解器。

- **Backend**：`Backend` 基类（`*_arm` / `*_end` 区分）→ `Backend*` 子类；config 的 `backend:` 段 `name` 负责选硬件后端。

控制器按目标与反馈所在空间分层：`JointPositionDirectController` 用 POSITION 模式直传 q；`JointPositionVelocityController` 用 MIT 跟踪 q/dq；`CartPoseDirectController` 将 pose 经 IK 转为 q；`CartPoseTwistJointController` 将 pose/twist 经 IK 与雅可比伪逆转为 q/dq 后交给 MIT；`CartPoseFeedbackPositionController` 用实测 q 的 FK 位姿误差生成 POSITION 指令；`CartPoseTwistFeedbackController` 用实测 FK/J 形成笛卡尔位姿与速度闭环（dq 先经可调一阶低通），再将 q/dq 目标交给 MIT。`CartPosePinvController` 是基于内部指令位形积分的 POSITION 实现；`CartImpedanceController` 输出笛卡尔阻抗力矩，面向后续接触任务。

## 3. 环境安装

**核心库（第 1~9 章，uv 工作流）**：

```bash
cd joyarm_code
curl -LsSf https://astral.sh/uv/install.sh | sh # 若未安装uv则执行，若已安装则可跳过 
uv sync                    # 创建 .venv + 按 uv.lock 安装全部依赖
source .venv/bin/activate  # 激活后直接用 python；或免激活用 uv run <命令>
```

**ROS2 部分（第十章起）**：
工作空间 `joyarm_ros2/`（ROS2 Jazzy，系统环境）；包创建流程与环境准备见 [`.agents/skills/joyarm-ros2pkg-creator/SKILL.md`](.agents/skills/joyarm-ros2pkg-creator/SKILL.md)。

## 4. 快速开始

```python
import time
from joyarm_core import joyArm, MotionState   # 创建入口 + 状态枚举（型号名 = config/rebot_arm_b601_dm.yaml 文件名）

arm = joyArm("rebot_arm_b601_dm")            # 四步校验任一失败 → 抛携带具体原因的异常（不返回 None）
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
cd joyarm_code
python chapt/chapt2/chapt2_T_demo.py                    # 运行章节示例（PySide6 GUI）
# 第三章：平面 2R、解析多解与连续位姿 IK
python chapt/chapt3/chapt3_planar_2r_ik_demo.py
python chapt/chapt3/chapt3_analytic_ik_solutions_demo.py
python chapt/chapt3/chapt3_continuous_pose_ik_demo.py rebot_arm_b601_dm
# 第四章：自包含 GUI 演示雅可比、奇异性与静力学；真机脚本估计末端负载
python chapt/chapt4/chapt4_jacobian_singularity_statics_demo.py
python chapt/chapt4/chapt4_payload_mass_estimation_hardware_demo.py rebot_arm_b601_dm
# 第六章：单关节 PID、三种关节控制方式、笛卡尔 resolved-rate 与真机阻尼拖动
python chapt/chapt6/chapt6_joint_pid_response_demo.py
python chapt/chapt6/chapt6_joint_control_modes_hardware_demo.py rebot_arm_b601_dm
python chapt/chapt6/chapt6_cartesian_resolved_rate_demo.py
python chapt/chapt6/chapt6_drag_teach_hardware_demo.py rebot_arm_b601_dm
# 第三至第六章综合实验：逆解 → 雅可比 → 轨迹规划 → 离线控制
python chapt/common/motion_exercise.py
# 使用 MeshCat 播放离线控制轨迹；选用读者实现时自动显示对应章节反馈
# 第三章显示回代 TCP，第五章显示规划路径，第六章对比参考/实际路径；第四、六章同步输出实时指标
python chapt/common/motion_exercise.py --meshcat
```

## 6. 验证第六章新增控制器

先运行不连接硬件的通用控制域回归和逐实现数学检查：

```bash
cd joyarm_code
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
