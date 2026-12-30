# 程序代码库

`nexis_code`（Nexis Code）是 Nexis 机械臂及配套教程的 Python 代码库，包含核心库 `nexis_core`、快速上手例程、各章示例和测试程序。机械臂对象由核心库的工厂函数 `nexArm` 创建（类 `NexArm`）；`nexarm` 仅作为这些代码名及配置键出现，不是项目或机械臂的简称。通过 `NexArm` 对象，可以离线计算末端位姿、求解关节角，也可以连接真机，读取关节状态、控制机械臂和末端执行器。

核心库 `nexis_core` 按型号加载机械臂模型、硬件后端和机器人学算法，为不同型号机械臂提供统一的操作接口。臂运行时可切换算法、查看运动轨迹，也可设置安全监视与响应规则。接入新型号和新算法的步骤见第 5 节和第 6 节。

## 1 `nexis_code` 目录结构

```text
nexis_code/
├── .agents/
│   └── skills/                               # 型号接入、算法扩展与 ROS2 技能
├── chapt/                                    # 教程各章的配套程序
├── nexis_core/                              # 机械臂核心库
│   ├── __init__.py                           # 库介绍与功能导出
│   ├── backend/                              # 硬件后端通信
│   ├── config/                               # 机械臂型号配置
│   ├── nexarm/                               # 机械臂类
│   ├── robot_model/                          # URDF 与 Mesh 网格
│   ├── robotics/                             # 机器人学算法
│   │   ├── __init__.py                       # 算法接口与实现的导出
│   │   ├── fkine/                            # 位置正运动学
│   │   ├── ikine/                            # 位置逆运动学
│   │   ├── jacobian/                         # 雅可比矩阵：速度与静力关系
│   │   ├── dynamics/                         # 动力学求解
│   │   ├── trajectory/                       # 轨迹规划
│   │   └── control/                          # 运动控制
│   └── utils/                                # 通用工具与数据类型
├── nexis_ros2/                              # ROS2 工作空间（`src/` 下 `nexis_arm` 等六个包目录为占位，第十章起落地）
├── pyproject.toml                            # 工程配置与依赖
├── quick_start/                              # 快速上手例程
│   ├── 01_arm_create_and_print.py            # 创建对象与打印信息
│   ├── 02_connect_and_read_state.py          # 连接硬件与读取状态
│   ├── 03_set_zero_and_params.py             # 标零与参数设置
│   ├── 04_direct_motor_command.py            # 直接控制电机
│   ├── 05_robotics_solvers_and_math.py       # 在线计算与求解器设置
│   ├── 06_fsm_motion.py                      # 运动状态机
│   ├── 07_safety_monitor.py                  # 安全监视器
│   ├── 08_teach_replay.py                    # 示教与轨迹复现
│   └── 09_pick_and_place.py                  # 综合抓取演示
└── test/                                     # 算法测试与真机验证程序
```

## 2 代码库的功能

### 2.1 核心库各模块的功能

调用 `nexArm("机械臂型号")` 时，核心库根据型号名查找型号配置、URDF模型、硬件后端，并创建机械臂对象。对象创建后处于离线状态，需显示连接真机硬件。

| 模块 | 主要功能 | 示例 |
|:---:|:---:|:---:|
| `config/` | 保存每个型号的各类参数配置和算法选择 | 指定末端坐标系、关节限位和默认求解器 |
| `robot_model/` | 用 URDF 描述机械臂结构，用网格描述外形 | 确定机械臂几何结构：相邻连杆关系和关节轴 |
| `backend/` | 按真实硬件协议收发数据 | 读取编码器反馈、下发电机指令 |
| `robotics/` | 实现六类机器人学算法 | 由关节角计算末端位姿，规划运动轨迹 |
| `nexarm/` | 创建对象，管理硬件、算法和运动状态 | 用同一套接口管理和控制不同型号的机械臂 |
| `utils/` | 提供共享数据类型和计算工具 | 不同位姿表达形式间的相互转换 |

### 2.2 机器人学算法

| 算法 | 给定条件 | 计算结果 | 对应章节 |
|:---:|:---:|:---:|:---:|
| 正运动学 | 机械臂各个关节角度 | 末端执行器系位姿 | [第二章](chapt2_fkine.md) |
| 逆运动学 | 末端执行器系位姿、参考关节角 | 机械臂各关节角度 | [第三章](chapt3_ikine.md) |
| 雅可比矩阵 | 机械臂各关节角度 | 雅可比矩阵：速度与静力的映射关系 | [第四章](chapt4_jacobian.md) |
| 动力学 | 关节角度、速度、加速度 | 关节力矩、质量矩阵、科氏项和重力项 | [第八章](chapt8_dynamics_and_control.md) |
| 轨迹规划 | 起始状态、目标或路点序列 | 可按时间采样的参考轨迹 | [第五章](chapt5_trajectory.md) |
| 运动控制 | 当前时刻的轨迹参考和关节状态反馈 | 此刻要下发的电机指令 | [第六章](chapt6_control.md) |

## 3 代码库使用示例

### 3.1 创建对象与读取配置

```python
from nexis_core import nexArm, listArm

listArm()    # 查看机械臂可用型号

with nexArm("rebot_arm_b601_dm") as arm:
    print("本体关节名称", arm.get_joint_names_arm())
    print("预设关节角（rad）", arm.home_arm)
    print("末端坐标系", arm.get_config()["nexarm"]["frame_end"])
```

### 3.2 机器人学计算

从预设关节角 `q` 计算末端位姿，再以 `q` 为初值求逆解。

```python
from nexis_core import nexArm

with nexArm("rebot_arm_b601_dm") as arm:
    q = arm.home_arm
    pose = arm.solve_fkine(q)
    print("末端位置（m）", pose.position.round(3))
    result = arm.solve_ikine(pose, q0=q)
    print("逆解关节角（rad）", result.q if result.success else "求解失败")
    print("雅可比矩阵形状", arm.get_jac(q).shape)
    print("重力项（N·m）", arm.get_gravity(q).round(3))
```

以上为离线计算，在不连接硬件后端的情况下可计算正、逆运动学、雅可比矩阵和动力学四类结果。

### 3.3 连接硬件与读取状态

> ⚠️ 真机运行前，务必先阅读[操作安全须知](quick_start.md#1)，完成[整机初始化与标定](quick_start.md#6)。本部分仅展示核心调用，真机操作请运行 `quick_start\` 中的完整例程。

```python
from nexis_core import nexArm

with nexArm("rebot_arm_b601_dm") as arm:
    if not arm.connect_arm():
        raise RuntimeError("本体连接失败")
    state = arm.get_state_arm()
    if state is None:
        raise RuntimeError("读取关节状态失败")
    print("关节角（rad）", state.q)
    print("状态码", state.error)
```

### 3.4 直接控制电机与末端执行器

直接控制本体电机时，运动状态机须处于停止状态。以下片段假设本体和夹爪已连接、使能且无故障：

```python
from nexis_core import ControlMode

if not arm.set_mode_arm(ControlMode.POSITION) or arm.get_mode_arm() != ControlMode.POSITION:
    raise RuntimeError("切换位置模式失败")
state = arm.get_state_arm()
if state is None or state.q is None:
    raise RuntimeError("读取关节角失败")
arm.send_position_arm(state.q)  # 保持当前位置
arm.set_action_end("home")      # 夹爪回到 home 位置
```

### 3.5 使用运动状态机控制机械臂

连接本体后启动状态机，机械臂会自动进入到 `HOME` 状态。进入 `MOTION` 状态后，规划器、控制器按已配置的频率进行每步的计算。

```python
import time
from nexis_core import MotionState

arm.start_motion_fsm()
if not arm.wait_for_motion_state(MotionState.MOTION, timeout=10):
    raise TimeoutError("进入 MOTION 失败")
target = arm.home_arm.copy()
target[0] += 0.1  # 关节 1 的目标角增加 0.1 rad
arm.set_target_joint(time.time(), target)
time.sleep(2)     # 等待运动
print("关节是否到位：", arm.is_in_q_arm(target))
```

### 3.6 状态可视化与安全监视

连接本体后可启动状态显示。运动状态机启动后，先定义并注册安全监视规则，再启动监视器。

```python
import numpy as np
from nexis_core import SafetyEvent

def overspeed(state_arm, state_end, motion, event): # 自定义安全监视规则
    if state_arm is not None and np.all(np.isfinite(state_arm.dq)) and np.any(np.abs(state_arm.dq) > 0.5):
        return SafetyEvent.DAMPING
    return None

arm.start_state_viz()               # 启动状态可视化
arm.set_monitor_rules(overspeed)    # 注册规则
arm.start_monitor()                 # 启动监视器
input("按回车结束监视并停机，正常停机时机械臂会回零失能")
print("当前安全事件", arm.get_event().name)
arm.stop_state_viz()
arm.stop_monitor()
arm.stop_motion_fsm()
```

## 4 API 详细手册

以下用 `arm` 表示 `nexArm(name)` 创建的对象，接口定义省略前缀 `arm.`。本体和末端共用的操作仅列出本体接口。把后缀 `_arm` 换成 `_end` 即可操作末端执行器，如 `arm.get_state_end()`。

> ⚠️ API 接口规则可能会随版本更迭而发生变动，最新的 API 状态请优先以 `nexis_core/nexarm/nexarm.py` 文件头部的注释文档为准。

### 4.1 对象创建与配置查询

从 `nexis_core` 导入 `listArm` 和 `nexArm`。型号名为配置文件去掉 `.yaml` 后的名称。

| 接口定义 | 用法 | 返回值或作用 |
|:---:|:---:|:---:|
| `listArm()` | `names = listArm()` | 列出型号配置、硬件后端和数字模型三件套齐全的型号 |
| `nexArm(name)` | `arm = nexArm("<机械臂型号名>")` | 创建对象并自检，创建成功后返回 `NexArm` 对象 |
| `get_config()` | `arm.get_config()["nexarm"]["frame_end"]` | 从当前对象的配置中读取所需的配置信息 |
| `close()` | `arm.close()` 或 `with nexArm("<型号名>") as arm` 结束后自动退出 | 停止运行中的任务，失能、断连并销毁机械臂对象 |

| 属性或方法 | 用法 | 说明 |
|:---:|:---:|:---:|
| `n_arm`、`n_end` | `arm.n_arm` | 本体关节数、末端驱动关节数 |
| `pin_model` | `arm.pin_model.nq` | 锁定末端执行器关节后的 Pinocchio 模型及其位置变量个数 |
| `get_joint_names_arm(joint="all")` | `arm.get_joint_names_arm(1)` | 序号从 1 开始，默认按关节向量顺序返回全部名称 |
| `joint_limits_hard_arm`、`joint_limits_soft_arm` | `arm.joint_limits_soft_arm.q_max` | 硬限位、软限位，示例读取各关节的软限位上界 |
| `zero_arm`、`neutral_arm`、`home_arm` | `q = arm.home_arm.copy()` | 零位、中性位形和预设的 home 位形 |
| `rand_q_arm(joint_limits=None)` | `q = arm.rand_q_arm()` | 随机采样一组关节角，默认使用软限位 |
| `tcp_limits` | `arm.tcp_limits.workspace_box` | 工具中心点（TCP）的工作空间、速度和力限制 |
| `plan_hz`、`ctrl_hz` | `arm.plan_hz` | 当前规划与控制频率（Hz），对应算法未配置时为 `None` |

### 4.2 硬件通信与电机控制

先连接本体或末端执行器。电机指令按关节顺序**整组下发**，要求电机已使能且 `ControlMode` 与指令匹配。

> ⚠️ “指令直接下发”与“运动状态机节拍下发”互斥：运动状态机运行期间，程序从外部对本体执行使能、失能、切换模式、标零、清错或直接下发运动指令时，操作会被忽略并产生告警。

| 接口定义 | 用法 | 返回值或作用 |
|:---:|:---:|:---:|
| `connect_arm(channel=None, protocol=None)` | `arm.connect_arm()` | 默认使用型号配置中的通道和协议，连接成功返回 `True` |
| `disconnect_arm()` | `arm.disconnect_arm()` | 断开连接，若未失能则先失能 |
| `enable_arm()`、`disable_arm()` | `arm.enable_arm() == 1` | 整组使能或失能，成功返回 1，失败返回 0 |
| `is_connected_arm`、`is_enabled_arm` | `arm.is_enabled_arm` | 连接和使能标志，状态未知时为 `None` |
| `get_state_arm()` | `state = arm.get_state_arm()` | 主动刷新获取一次 `JointState`，读取失败返回 `None` |
| `joint_state_arm` | `arm.joint_state_arm.t` | 读取后台状态缓存，`t` 为反馈数据中最旧的时间戳 |
| `get_mode_arm()` | `mode = arm.get_mode_arm()` | 返回 `ControlMode`，读取失败或各关节模式不一致时返回 `None` |
| `set_mode_arm(mode=ControlMode.MIT)` | `arm.set_mode_arm(ControlMode.POSITION)` | 设置整组电机模式，成功返回 1 |
| `read_param_arm(key)` | `values = arm.read_param_arm(key)` | 返回逐关节参数列表，失败返回 `None` |
| `write_param_arm(key, values)` | 按关节顺序为每个电机提供一个值 | 写入参数，成功返回 1 |
| `set_zero_arm()` | 仅在机械臂处于标定零位时调用 | 将当前位置标为零位，成功返回 1 |
| `get_error_arm()` | `codes = arm.get_error_arm()` | 0 表示失能，1 表示使能，其余状态码需依具体型号而定。反馈不可用时返回 `None` |
| `check_error_arm()` | `ok = arm.check_error_arm()` | 状态码全部正常返回 `True`，故障或反馈不可用返回 `False` |
| `clear_error_arm()` | 清错后再次调用 `check_error_arm()` | 清错指令发送成功返回 `True` |

| 运动指令 | 模式与参数 | 用法示例 |
|:---:|:---:|:---:|
| `send_position_arm(q, vlim=None, flim=None)` | `POSITION`，限速和扭矩输出限制默认取型号配置 | `arm.send_position_arm(q)` |
| `send_velocity_arm(dq)` | `VELOCITY`，目标关节速度 | `arm.send_velocity_arm(dq)` |
| `send_mit_arm(q, dq=None, tau=None, kp=None, kd=None)` | `MIT`，速度和前馈力矩默认置零，增益默认取型号配置 | `arm.send_mit_arm(q, dq, tau)` |
| `set_action_end(action, **kw)` | 仅末端，动作名由型号的硬件后端 `backend` 定义。示例夹爪支持 `open`、`home`、`close`、`position` | `arm.set_action_end("open")` |

| 硬件后端接口 | 用法 |
|:---:|:---:|
| `get_backend(name)` | 从 `nexis_core` 导入，按注册名取得后端类，用型号配置的 `backend` 段创建 `backend` 实例 |
| `cfg`、`name` | 读取后端配置和注册名 |
| `n_joints_arm`、`joint_limits_arm` | 查询本体关节数与硬限位，末端使用 `_end` 后缀 |
| `send_action_end(action, **kwargs)` | 处理 `NexArm.set_action_end()` 转交的动作 |
| `close()` | 释放后端 |

### 4.3 机器人学计算

本体有 `n = arm.n_arm` 个旋转关节。`q`、`dq`、`ddq`、`tau` 为长度为 `n` 的关节角、角速度、角加速度和力矩向量，单位依次为 rad、rad/s、rad/s² 和 N·m。`frame` 默认为型号配置中的末端坐标系 `frame_end`。

离线计算时显式传入所需的 `q`、`dq` 或逆解初值 `q0`。省略这些参数时，默认从状态反馈缓存中读取。

| 接口定义 | 用法 | 结果 |
|:---:|:---:|:---:|
| `solve_fkine(q=None, frame=None)` | `pose = arm.solve_fkine(q)` | 目标系相对基座的位姿 `Pose` |
| `solve_ikine(pose, frame=None, q0=None, **kw)` | `result = arm.solve_ikine(pose, q0=q)` | `result.success` 为真时，`result.q` 是一组关节角 |
| `solve_ikine_all(pose, frame=None, **kw)` | 解析法逆解求解器特有，执行 `result = arm.solve_ikine_all(pose)` | 成功时 `result.q` 每行一组解。求解器不支持求全部解时抛 `RuntimeError` |
| `get_jac(q=None, frame=None)` | `J = arm.get_jac(q)` | 雅可比矩阵 `(6, n)`，前三行对应线速度 |
| `get_jac_pinv_damped(q=None, frame=None, damping=1e-3)` | `arm.get_jac_pinv_damped(q)` | 阻尼伪逆矩阵 `(n, 6)` |
| `solve_idyn(q=None, dq=None, ddq=None)` | `tau = arm.solve_idyn(q, dq, ddq)` | 关节力矩，缺省 `ddq` 时按零加速度计算 |
| `get_mass_matrix(q=None)` | `M = arm.get_mass_matrix(q)` | 质量矩阵 `(n, n)` |
| `get_coriolis(q=None, dq=None)` | `C = arm.get_coriolis(q, dq)` | 科氏与离心力矩 `(n,)` |
| `get_gravity(q=None)` | `G = arm.get_gravity(q)` | 重力项 `(n,)` |

### 4.4 算法查询与切换

表中 `<域>` 的可取值为 `fkine`、`ikine`、`jac`、`dyn`、`traj` 或 `ctrl`。域缩写与型号配置键的对应关系见[第 6.3 节](#63)。

| 接口定义 | 用法 | 返回值 |
|:---:|:---:|:---:|
| `get_<域>_solvers()` | `arm.get_fkine_solvers()` | 当前型号已加载的算法列表 |
| `get_activated_<域>_solver()` | `arm.get_activated_fkine_solver()` | 当前正在启用的算法 |
| `set_<域>_solver(name)` | `arm.set_fkine_solver("mdh_fkine_solver")` | 切换算法，成功返回 `True`，失败时保留原算法 |

六域中的每类算法默认启用配置中的首项。切换规划器时，新规划器先按当前目标试规划，成功后切换才生效。

### 4.5 轨迹规划与运动控制

| 接口定义 | 用法 | 返回值或作用 |
|:---:|:---:|:---:|
| `start_motion_fsm()` | `arm.start_motion_fsm()` | 非阻塞式启动，启动条件不满足时抛 `RuntimeError` |
| `get_current_motion_state()`、`get_target_motion_state()` | `arm.get_current_motion_state()` | 状态机的当前状态、目标状态，类型为 `MotionState` |
| `wait_for_motion_state(fsm_state, timeout=5.0)` | `arm.wait_for_motion_state(MotionState.MOTION)` | 成功进入指定状态返回 1，超时或状态机未运行时返回 0 |
| `is_in_q_arm(q, tol_q=None)`、`is_in_q_end(q, tol_q=None)` | `arm.is_in_q_arm(q, tol_q=0.01)` | 判断各关节是否在位置容差范围内 |
| `is_in_pose_arm(pose, tol_pos=None, tol_rot=None, frame=None)` | `arm.is_in_pose_arm(pose)` | 判断位置和姿态是否都在容差范围内 |
| `stop_motion_fsm()` | `arm.stop_motion_fsm()` | 运动状态机停机。正常状态时回零后失能，阻尼防护或失能事件下则直接失能 |

| 接口定义 | 用法 | 作用 |
|:---:|:---:|:---:|
| `set_target_joint(t, q, dq=None, ddq=None, tau=None)` | `arm.set_target_joint(t, q)` | 设置单个关节空间目标 |
| `set_target_cart(t, pose, twist=None, accel=None, wrench=None)` | `arm.set_target_cart(t, pose)` | 设置单个笛卡尔空间目标 |
| `set_target_trajframe(target)` | `arm.set_target_trajframe([p1, p2])` | 设置 `TrajFrame` 单帧或帧序列，传 `None` 时清空 |
| `get_target_trajframe()` | `arm.get_target_trajframe()` | 读取已设置的目标。退出 `MOTION` 时目标清空 |

### 4.6 状态可视化与安全监视

| 接口定义 | 用法 | 作用 |
|:---:|:---:|:---:|
| `start_state_viz(traj_points=200)`、`stop_state_viz()` | `arm.start_state_viz(traj_points=0)` | 启停只读显示。采样点数为 0 时关闭轨迹显示 |
| `set_event(event)`、`get_event()` | `arm.set_event(SafetyEvent.HOLDING)` | 设置或读取安全事件，并同步更新目标状态 |
| `set_monitor_rules(rules)` | `arm.set_monitor_rules([rule])` | 传入单个函数或函数列表，替换全部规则。传入 `[]` 清空规则，保留当前安全事件 |
| `start_monitor()`、`stop_monitor()` | `arm.start_monitor()` | 启停监视线程。运行期间可更新规则 |

**监视器默认无规则。** 仅调用 `start_monitor()` 不会触发防护。关节故障、反馈超时等条件及对应的安全事件需自定义。

规则函数 `rule(state_arm, state_end, motion, event)` 接收本体和末端的关节状态、当前运动状态和安全事件。规则命中时返回 `SafetyEvent`，否则返回 `None`。多条规则同时命中时取最严重的事件。事件升级时，监视器更新目标状态并打印规则名。

| 安全事件 `SafetyEvent` | 目标状态 `MotionState` | 机械臂动作 |
|:---:|:---:|:---:|
| `NORMAL` | `MOTION` | 按设置的目标运动 |
| `HOLDING` | `HOLD` | 保持当前位置 |
| `HOMING` | `HOME` | 回到预设中转位形 |
| `ZEROING` | `ZERO` | 回零后失能 |
| `DAMPING` | `DAMP` | 进入阻尼防护 |
| `DISABLE` | `DISABLE` | 失能停机 |

### 4.7 数据类型与通用工具

以下类型和函数可从 `nexis_core` 导入。位置单位为 m，角度单位为 rad，四元数按 `[w, x, y, z]` 排列。

| 类型 | 常用字段或用法 |
|:---:|:---:|
| `Pose` | `position` 为三维位置，`orientation` 为单位四元数。`Pose.from_T(T)` 从齐次矩阵构造位姿，`pose.T` 转回矩阵 |
| `Twist`、`Accel`、`Wrench` | 速度和加速度用 `linear`、`angular` 表示，力和力矩用 `force`、`torque` 表示 |
| `JointState` | `t`、`q`、`dq`、`tau`、`error`、`temp_mos`、`temp_rotor` 记录时间、关节反馈、状态码与温度 |
| `TcpState`、`ArmState` | `TcpState` 汇总位姿、速度、力和力矩，`ArmState` 通过 `joint` 和 `tcp` 汇总关节与工具状态 |
| `TrajFrame` | `TrajFrame(time=t, q=q)` 构造关节路点，`TrajFrame(time=t, pose=pose)` 构造位姿路点 |
| `IKResult` | `success`、`q`、`err`、`n_iter` 分别表示是否成功、逆解、误差和迭代次数 |
| `JointLimits`、`TcpLimits` | 前者记录关节位置、速度和力矩限制，后者记录工作空间、速度、力和力矩限制 |
| `ComplianceParams` | `K`、`D`、`M` 分别表示刚度、阻尼和质量参数 |
| `ControlMode`、`MotionState`、`SafetyEvent` | 分别表示电机模式、运动状态和安全事件，`STATE_FROM[event]` 给出对应的目标状态 |

下表中 `R` 表示旋转矩阵，`p` 表示位置向量，`T` 表示齐次变换矩阵，`quat` 表示四元数。

| 函数 | 用法 |
|:---:|:---:|
| `rot_x(angle)`、`rot_y(angle)`、`rot_z(angle)` | 构造绕指定坐标轴的旋转矩阵 |
| `rpy_to_R(rpy)`、`R_to_rpy(R)` | 在滚转角、俯仰角、偏航角与旋转矩阵之间转换 |
| `rodrigues(k, theta=None)`、`axis_angle_to_R(k, theta)`、`R_to_axis_angle(R)` | 在旋转轴与转角、旋转矩阵之间转换 |
| `quat_to_R(quat)`、`R_to_quat(R)` | 四元数与旋转矩阵互转 |
| `quat_to_axis_angle(quat)`、`axis_angle_to_quat(k, theta)` | 四元数与轴角互转 |
| `rpy_to_quat(rpy)`、`quat_to_rpy(quat)` | 滚转角、俯仰角、偏航角与四元数互转 |
| `quat_mul(q1, q2)`、`quat_conj(quat)`、`quat_norm(quat)`、`slerp(q0, q1, s)` | 四元数乘法、共轭、单位化和球面插值 |
| `Rp_to_T(R=None, p=None)`、`T_to_Rp(T)` | 组合或分解齐次变换矩阵 |
| `T_inv(T)`、`T_mul(T1, T2)`、`adT(T)` | 求逆、连乘和构造伴随矩阵 |
| `limits_from_joint_cfgs(joint_cfgs)`、`soft_limits_from_cfg(cfg, n)`、`tcp_limits_from_cfg(tl)` | 分别根据关节配置、软限位配置和 TCP 配置创建限位对象 |
| `rand_within_limits(limits, size=None, rng=None)` | 在位置限位内随机采样，`size=10` 时返回 10 组关节角 |

## 5 接入新型号的机械臂

新型号接入所需的三类文件：

| 文件 | 文件内容 | 文件位置（相对 `nexis_core/`） |
|:---:|:---:|:---:|
| [数字模型](#51-urdf) | 机械臂 URDF 和 STL 网格，描述外观与构型 | `robot_model/<型号>/` |
| [硬件后端](#52) | 电机型号、通信协议、ID 地址等，建立与电机的硬件通讯 | `backend/backend_*.py` 和 `backend/__init__.py` |
| [型号配置](#53) | 零位、限位、工具位置、home 位形和算法等配置，便于灵活调参 | `config/<型号>.yaml` |

以 `nexis_code/` 为工作目录，`.agents/skills/` 下的 `nexis-arm-creator` 可由 Agent 协助完成新型号的接入：

使用编程 Agent 接入新型号的参考提示词（先完善方括号中内容）：

```text
请用 nexis-arm-creator 接入 [型号名]。
URDF 和网格在 [路径]，电机厂商的 SDK 在 [路径]，电机清单和接线情况为 [路径或直接给出]。
先检查文件并列出缺失资料。电机地址、方向或限位不明确或存在冲突时，请先向我确认。
依次完善 “URDF 模型”、“硬件后端”和“型号配置”，说明各步改动拟进行操作和执行汇总。
初次完成文件后，仅离线测试后端和整臂，不连接真机。
离线自主测试通过后，向我列出真机测试步骤和需记录的结果。由我手动逐步进行真机测试并向你反馈真机情况，你来修复异常。
```

### 5.1 URDF 数字模型导出

URDF 描述连杆的连接关系、关节运动方向和范围，STL 网格描述部件外形。已有完整的 URDF 和配套网格时，可从第 3 步开始。完整导出步骤可参照[第七章](chapt7_urdf.md)。

1. **整理装配体**。在 CAD 软件中将始终一起运动的零件装配为同一连杆，建议依次装配基座、连杆和末端执行器。然后将子装配体组装为整臂装配体并置于零位，核对质量、质心和惯量，建立关节轴、原点和连杆坐标系。
2. **导出模型**。在 SolidWorks 的 SW2URDF 插件中设置父子连杆、关节类型、轴向和限位。导出 URDF 和全部 STL，补全从动关节的联动关系（`mimic`）和工具坐标系。
3. **放置文件**。在 `nexis_core/robot_model/` 下，将 URDF 保存为 `<型号>/urdf/<型号>.urdf`，STL 放入 `<型号>/meshes/`。若模型缺少部件，可先核对 URDF 中的网格路径和文件名，再考虑重新导出文件。
4. **检查核对**。用 VS Code 的 URDF Visualizer 等插件打开 URDF，对照实物检查零位、运动范围和工具位置。每次只改变一个关节角，观察转轴、转向和随动部件。

### 5.2 硬件后端接入与注册

硬件后端子类作为抽象中间件，将 `nexarm/` 设备模型层与不同厂商和型号的电机进行连接。接入步骤如下：

1. **核对接线**。按机械臂实机的关节顺序记录各关节模组的电机型号、通信适配器、通道、协议、电机 ID 和反馈 ID 等信息。
2. **准备后端文件**。先将 `backend_template.py` 复制为 `nexis_core/backend/backend_<型号>.py`。其中，原电机厂商 SDK 需放入 `nexis_core/backend/`。
3. **实现并注册后端**。参照 SDK 实现 `Backend` 子类，在同目录的 `__init__.py` 中导入并注册该后端子类。
4. **检查指令与反馈**。逐关节核对电机及转向、单位换算、零位、限位、指令参数和反馈来源等。检查通信超时或断连时的处理。

### 5.3 填写型号配置

将 `template.yaml` 复制为 `nexis_core/config/<型号>.yaml`，按驱动关节数增删条目，填写所有标为 `null` 的参数。并且，配置文件 `my_arm_v1.yaml`、模型目录 `my_arm_v1/`、模型文件 `my_arm_v1.urdf` 和 `nexArm("my_arm_v1")` 须使用同一型号名。

| 配置段 | 配置要求 |
|:---:|:---:|
| `nexarm` | `frame_end` 填 URDF 中的工具坐标系名。零位和软限位须在硬限位内，home 位形须在软限位内。按任务设置工作空间和到位容差 |
| `robotics` | 每类算法默认启用列表首项。设置规划频率 `plan_hz` 和控制频率 `ctrl_hz`（Hz），核对规划器、控制器和电机是否匹配 |
| `backend` | `name` 填硬件后端注册名。与 URDF 同顺序将驱动关节分别填入 `arm.joints` 和 `end.joints`，跳过固定关节和从动关节。`q_min`、`q_max`、`dq_max`、`tau_max` 须依次对应 URDF 的 `lower`、`upper`、`velocity`、`effort` |

### 5.4 测试硬件后端与整臂

首次运行前，先按[快速上手](quick_start.md#71)准备环境，在 `nexis_code/` 下执行 `uv sync`。

**离线测试**

以 `rebot_arm_b601_dm` 为例，运行第一条命令，确认“测试组或编号”为 `offline`，点击“运行测试”。窗口和终端均显示结果。后端测试通过后，关闭，再测试整臂。

```bash
uv run python test/backend_test.py --sub backend_rebot_arm_b601_dm --step offline
uv run python test/nexarm_test.py --model rebot_arm_b601_dm --step offline
```

| 测试对象 | 型号参数 | 离线检查内容 |
|:---:|:---:|:---:|
| 后端 | `--sub` 填配置中的 `backend.name` | 后端注册、对象创建、初始状态和硬限位 |
| 整臂 | `--model` 填型号名（不含 `.yaml`） | 模型加载、关节顺序、home 位形、算法切换和运动学等计算 |

仅在终端中运行的离线测试（--headless）：

```bash
uv run python test/backend_test.py --headless --sub backend_rebot_arm_b601_dm --step offline
uv run python test/nexarm_test.py --headless --model rebot_arm_b601_dm --step offline
```

**真机测试**

> ⚠️ 连接前务必阅读[操作安全须知](quick_start.md#1)，固定好机械臂，清空工作区，确认急停可用。

可用 `--list` 查看测试编号，`--help` 查看参数说明：

```bash
uv run python test/backend_test.py --list
uv run python test/nexarm_test.py --list
```

同样以 `rebot_arm_b601_dm` 为例，如下两条命令分别进行后端和整臂测试。

```bash
uv run python test/backend_test.py --sub backend_rebot_arm_b601_dm --step connect,read # 须先完成标定
uv run python test/nexarm_test.py --model rebot_arm_b601_dm --step 10 # 须先完成第一行测试验收
```

**结果检查与复测**

`PASS` 表示通过，`FAIL` 表示失败，`SKIP` 表示未验证。

出现失连、故障码、异常运动或超时时，立即停止测试并确认设备状态。记录型号、命令、测试编号、预期动作和实际表现，保留日志。修正后重新创建对象，先重跑离线测试，再复测失败和受影响的项目。

**成果接入**的判断标准：三类文件齐全，型号配置中无待填的 `null`，测试项全部通过，且实机运动、反馈和停机等表现均符合预期。

## 6 接入新算法

已加载的算法可按[第 4.4 节](#44)切换，无需改动。新算法以正运动学为例，介绍如何离线实现、注册、配置和测试新求解器。

本节同样以 `nexis_code/` 为工作目录（先执行 `uv sync`），使用编程 Agent 接入新型号的参考提示词（先完善方括号中内容）：

```text
请用 nexis-robotics-creator 为 [特定型号名、或全部型号] 添加 [算法名]。
输入量为 [已知量]，输出量为 [计算结果]，公式或参考代码位于 [路径]。
按现有接口实现并注册算法，保留原有的默认算法，支持切换到新算法。
运行离线测试，最后汇总新算法的实现情况和复核测试的方法。
```

### 6.1 选择算法域与接口

`nexis_core/robotics/` 下具有六个**算法域**，接入时分别继承对应的基类并实现下表中的方法（表中省略 `self`，`n` 为 arm 关节数）：。

| 算法域与目录 | 基类 | 需实现的方法 | 返回值或作用 |
|:---:|:---:|:---:|:---:|
| 正运动学 `fkine` | `FkineSolver` | `solve(arm, q, frame)` | 指定坐标系相对基座的位姿 `Pose` |
| 逆运动学 `ikine` | `IkineSolver` | `solve(arm, pose, frame, q0, *, tol=1e-4, iters=200, **kwargs)` | 返回 `IKResult`。解析法还可实现 `solve_all` 求全部解 |
| 雅可比矩阵 `jacobian` | `JacobianSolver` | `jac(arm, q, frame)` | 基座系下的 `(6, n)` 矩阵，前三行对应线速度 |
| 动力学 `dynamics` | `DynamicsSolver` | `idyn`、`mass_matrix`、`coriolis`、`gravity` | 质量矩阵形状为 `(n, n)`，其余结果为 `(n,)` |
| 轨迹规划 `trajectory` | `TrajPlanner` | `_plan(arm, target, now)`、`sample(t)` | 前者返回规划是否成功，后者返回时刻 `t` 的轨迹帧 `TrajFrame` |
| 运动控制 `control` | `Controller` | `step(arm, target, joint_state)` | 每个控制周期计算并下发指令，返回是否成功 |

特定计算方法的特有参数放在 `*` 后，并设置默认值。模型和配置在算法计算时可通过 `arm.pin_model` 和 `arm.get_config()` 读取，避免了导入 `nexarm`。

### 6.2 实现与注册求解器

以正运动学为例，新求解器 `AllFramesFkineSolver` 的实现步骤如下：

**复制模板并改名**（六类算法的模板均位于 `.agents/skills/nexis-robotics-creator/assets/`）：

```bash
cp .agents/skills/nexis-robotics-creator/assets/fkine_solver_template.py nexis_core/robotics/fkine/fkine_solver_all_frames.py
```

**实现计算函数**。将 `TemplateFkineSolver` 改为 `AllFramesFkineSolver`，将 `<new>` 和 `<New>` 分别替换为 `all_frames` 和 `AllFrames`，并实现新正运动学算法子类。

**注册求解器**。在 `nexis_core/robotics/fkine/__init__.py` 中导入新子类，在 `REGISTRY` 中注册，将类名加入 `__all__`。其中，注册名 `all_frames_fkine_solver` 由类名按单词拆分，转为小写并用下划线连接。

### 6.3 配置与切换算法

在需要使用该算法的型号配置文件的 `robotics.fkine` 列表追加新求解器的注册名。保存并重新创建对象，`NexArm` 会加载列表中的全部算法（默认启用首项）。

域缩写 `fkine`、`ikine` 与配置键同名，`jacobian`、`dynamics`、`trajectory`、`control` 分别简写为 `jac`、`dyn`、`traj`、`ctrl`。

对于控制器，机械臂的电机须支持控制器声明的 `MODE`。

### 6.4 离线测试

六类算法均可在窗口或终端离线测试：

| 测试脚本 | 检查内容 |
|:---:|:---:|
| `fkine_test.py` | 各求解器对同一组关节角算出的末端位姿是否一致 |
| `ikine_test.py` | 将逆解代回正运动学能否得到目标位姿，无解或未收敛时是否返回 `success=False` |
| `jac_test.py` | 关节角微小变化引起的末端位姿变化是否符合雅可比矩阵的预测 |
| `dyn_test.py` | 是否满足 `idyn = M·ddq + C + G`，静止时是否只剩重力项 |
| `traj_test.py` | 规划失败时是否保留原轨迹，到达终点后是否保持终点 |
| `ctrl_test.py` | 指令与电机模式是否匹配，输入异常时是否会下发无效指令 |

测试示例：

```bash
uv run python test/fkine_test.py rebot_arm_b601_dm  # 人工测试：可视化 GUI
uv run python test/fkine_test.py rebot_arm_b601_dm --headless # CLI 无头测试
```
