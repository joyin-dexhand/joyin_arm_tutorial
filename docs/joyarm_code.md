# 程序代码库

`joyarm_code` 是 JoyArm 机械臂及配套教程的 Python 代码库，包含核心库 `joyarm_core`、快速上手例程、各章示例和测试程序。通过 `JoyArm` 对象，可以离线计算末端位姿、求解关节角，也可以连接真机，读取关节状态、控制机械臂和末端执行器。

核心库 `joyarm_core` 按型号加载机械臂模型、硬件后端和机器人学算法，为不同型号机械臂提供统一的操作接口。臂运行时可切换算法、查看运动轨迹，也可设置安全监视与响应规则。接入新型号和新算法的步骤见第 5 节和第 6 节。

## 1 `joyarm_code` 目录结构

```text
joyarm_code/
├── .agents/
│   └── skills/                               # Agent-Skill 
├── chapt/                                    # 教程各章的配套程序
├── joyarm_core/                              # 机械臂核心库
│   ├── __init__.py                           # 库介绍与功能导出
│   ├── backend/                              # 硬件后端通信
│   ├── config/                               # 机械臂型号配置
│   ├── joyarm/                               # 机械臂类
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
├── joyarm_ros2/                              # ROS2 工作空间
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

调用 `joyArm("机械臂型号")` 时，核心库根据型号名查找型号配置、URDF模型、硬件后端，并创建机械臂对象。对象创建后处于离线状态，需显示连接真机硬件。

| 模块 | 主要功能 | 示例 |
|:---:|:---:|:---:|
| `config/` | 保存每个型号的各类参数配置和算法选择 | 指定末端坐标系、关节限位和默认求解器 |
| `robot_model/` | 用 URDF 描述机械臂结构，用网格描述外形 | 确定机械臂几何结构：相邻连杆关系和关节轴 |
| `backend/` | 按真实硬件协议收发数据 | 读取编码器反馈、下发电机指令 |
| `robotics/` | 实现六类机器人学算法 | 由关节角计算末端位姿，规划运动轨迹 |
| `joyarm/` | 创建对象，管理硬件、算法和运动状态 | 用同一套接口管理和控制不同型号的机械臂 |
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
from joyarm_core import joyArm, listArm

listArm()    # 查看机械臂可用型号

with joyArm("rebot_arm_b601_dm") as arm:
    print("本体关节名称", arm.get_joint_names_arm())
    print("预设关节角（rad）", arm.home_arm)
    print("末端坐标系", arm.get_config()["joyarm"]["frame_end"])
```

### 3.2 机器人学计算

从预设关节角 `q` 计算末端位姿，再以 `q` 为初值求逆解。

```python
from joyarm_core import joyArm

with joyArm("rebot_arm_b601_dm") as arm:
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
from joyarm_core import joyArm

with joyArm("rebot_arm_b601_dm") as arm:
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
from joyarm_core import ControlMode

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
from joyarm_core import MotionState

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
from joyarm_core import SafetyEvent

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

以下用 `arm` 表示 `joyArm(name)` 创建的对象，接口定义省略前缀 `arm.`。本体和末端共用的操作仅列出本体接口。把后缀 `_arm` 换成 `_end` 即可操作末端执行器，如 `arm.get_state_end()`。

> ⚠️ API 接口规则可能会随版本更迭而发生变动，最新的 API 状态请优先以 `joyarm_core/joyarm/joyarm.py` 文件头部的注释文档为准。

### 4.1 对象创建与配置查询

从 `joyarm_core` 导入 `listArm` 和 `joyArm`。型号名为配置文件去掉 `.yaml` 后的名称。

| 接口定义 | 用法 | 返回值或作用 |
|:---:|:---:|:---:|
| `listArm()` | `names = listArm()` | 列出型号配置、硬件后端和数字模型三件套齐全的型号 |
| `joyArm(name)` | `arm = joyArm("<机械臂型号名>")` | 创建对象并自检，创建成功后返回 `JoyArm` 对象 |
| `get_config()` | `arm.get_config()["joyarm"]["frame_end"]` | 从当前对象的配置中读取所需的配置信息 |
| `close()` | `arm.close()` 或 `with joyArm("<型号名>") as arm` 结束后自动退出 | 停止运行中的任务，失能、断连并销毁机械臂对象 |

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
| `get_backend(name)` | 从 `joyarm_core` 导入，按注册名取得后端类，用型号配置的 `backend` 段创建 `backend` 实例 |
| `cfg`、`name` | 读取后端配置和注册名 |
| `n_joints_arm`、`joint_limits_arm` | 查询本体关节数与硬限位，末端使用 `_end` 后缀 |
| `send_action_end(action, **kwargs)` | 处理 `JoyArm.set_action_end()` 转交的动作 |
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

以下类型和函数可从 `joyarm_core` 导入。位置单位为 m，角度单位为 rad，四元数按 `[w, x, y, z]` 排列。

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

## 5 新型号机械臂接入方法

接入一个型号，需要让同一份配置找到对应的 URDF、网格文件和硬件后端。下列路径和命令均以 `joyarm_code/` 为起点。每项 Skill 的操作说明位于 `.agents/skills/<Skill 名>/SKILL.md`。

| 步骤 | 配套 Skill | 主要文件 |
|:---:|:---:|:---:|
| 导出并检查模型 | `joyarm-model-creator` | `references/机械臂URDF格式规范.md`、`scripts/urdf_check.py` |
| 实现并测试硬件后端 | `joyarm-backend-creator` | `assets/backend_template.py`、`scripts/backend_check.py` |
| 编写型号配置 | `joyarm-config-creator` | `assets/template.yaml`、`scripts/config_check.py` |
| 验证整臂 | `joyarm-arm-creator` | `scripts/arm_check.py` |

### 5.1 URDF 模型的导出规范与步骤

先按第七章的[模型描述规则](chapt7_urdf.md#4-cad-urdf)核对 CAD 装配关系，再按[使用 SolidWorks 导出并验收 URDF](chapt7_urdf.md#5-solidworks-joyarm-urdf)完成以下步骤。

1. 将装配体置于机械臂零位。将相对固定的零件归为同一连杆，核对材料、质量、质心和惯量。
2. 建立关节轴、原点和右手坐标系。逐关节核对正方向，记录与电机正方向的对应关系。
3. 在 SW2URDF 中从基座开始建立运动树，指定父子连杆、关节类型、轴向与限位。为联动的从动关节设置 `mimic`。
4. 导出 URDF 和网格。用空 `link` 和固定关节补充工具坐标系，如 `frame_end_tcp`。加载模型，逐个改变关节角，核对运动方向和随动部件。

| 检查项 | 接入规范 |
|:---:|:---:|
| 型号名 | 模型目录名、URDF 和 YAML 的文件主名、`<robot name="...">` 中的名称一致 |
| 文件位置 | 在 `joyarm_core/robot_model/<型号>/` 下存放 `urdf/<型号>.urdf` 和 `meshes/`，网格使用相对路径，如 `../meshes/link1.STL` |
| 关节与单位 | 本体驱动关节从 `joint1` 开始，末端驱动关节从 `joint_end1` 开始。长度、质量、角度和时间使用 m、kg、rad 和 s |
| 限位 | 每个驱动关节的 `limit` 包含 `lower`、`upper`、`velocity` 和 `effort`，数值与型号配置逐项对应 |

### 5.2 硬件后端的接入与测试

1. 将后端模板复制到 `joyarm_core/backend/`。第三方型号用 `backend_<型号>.py`，官方型号 `joyarm_<版本>` 对应 `backend_<版本>.py`。文件主名就是后端注册名。
2. 按模板继承 `Backend`，分别实现本体和末端的连接、使能、模式设置及状态读取。按硬件能力实现电机指令、参数读写、标零、清错和末端动作。保留模板中全部抽象方法的定义，未支持的操作沿用模板的 `NotImplementedError`。
3. 在 `joyarm_core/backend/__init__.py` 中导入新类，在已有 `REGISTRY` 字典中加入注册名与类的对应关系。以现有型号为例，字典项为 `"backend_rebot_arm_b601_dm": BackendRebotArmB601DM`。
4. 运行后端自检，核对注册名、继承关系及离线构造结果。配置文件尚未创建时，使用型号配置构造后端的检查会显示 `SKIP`，完成下一节后再复查。

以下命令以现有型号为例。测试新型号时，`--backend` 和 `--sub` 使用后端注册名，`--model` 和例程的位置参数使用型号名。

```bash
uv run python .agents/skills/joyarm-backend-creator/scripts/backend_check.py --backend backend_rebot_arm_b601_dm
```

### 5.3 编写型号配置文件

复制 `.agents/skills/joyarm-config-creator/assets/template.yaml` 到 `joyarm_core/config/<型号>.yaml`，按实际机械臂填写三个配置段。

| 配置段 | 填写内容 | 核对方法 |
|:---:|:---:|:---:|
| `joyarm` | 末端坐标系、软限位、`home` 位形、运行参数和到位容差 | `frame_end` 在 URDF 中存在。零位在硬限位内，软限位在硬限位内，`home` 在软限位内 |
| `robotics` | 各类算法的注册名与构造参数 | 注册名与所在模块的 `REGISTRY` 一致。规划器填写 `plan_hz`，控制器填写 `ctrl_hz`，频率为不小于 1 的整数，单位 Hz |
| `backend` | 后端注册名、通信参数、本体和末端的电机列表 | `name` 匹配第 5.2 节的注册名。`arm.joints` 与 `end.joints` 按 URDF 顺序只列出驱动关节，跳过固定和从动关节 |

逐个核对 `q_min`、`q_max`、`dq_max` 和 `tau_max`，它们依次对应 URDF 的 `lower`、`upper`、`velocity` 和 `effort`。修改配置后重新创建对象，运行中的对象继续使用创建时读取的配置。

### 5.4 整臂离线和在线测试

**离线测试**需要用到 YAML 中的末端坐标系和关节列表。配置完成后，重新运行第 5.2 节的后端自检，再检查模型、配置、后端初始化和整臂对象。

```bash
uv run python .agents/skills/joyarm-model-creator/scripts/urdf_check.py --model rebot_arm_b601_dm
uv run python .agents/skills/joyarm-config-creator/scripts/config_check.py --model rebot_arm_b601_dm
uv run python joyarm_core/backend/backend_verify.py --sub=backend_rebot_arm_b601_dm --step=offline
uv run python .agents/skills/joyarm-arm-creator/scripts/arm_check.py --model rebot_arm_b601_dm
uv run python quick_start/01_arm_create_and_print.py rebot_arm_b601_dm
```

`arm_check.py` 分别检查配置文件、后端注册、模型路径和对象构造。四项通过后，对照实物核对例程 01 打印的关节顺序、限位、预设位形和算法，再按[第 6.3 节](#63)测试所选算法。

**在线测试**前，按[快速上手](quick_start.md#6)完成整机初始化与标定。先测试连接和状态读取。

```bash
uv run python joyarm_core/backend/backend_verify.py --sub=backend_rebot_arm_b601_dm --step=connect,read
```

逐项查看测试结果，`SKIP` 表示该项尚未验证。确认各关节反馈与实际姿态一致后，按[例程一览表](quick_start.md#72)的命令逐步验证。

| 例程 | 验证内容 | 通过判据 |
|:---:|:---:|:---:|
| 02、05 | 使能、状态读取和在线计算 | 状态码正常，实测关节角和计算出的末端位姿与实际姿态一致 |
| 04 | 直接控制电机和夹爪 | 支持的控制模式可切换，运动方向和夹爪动作正确 |
| 06 | 整臂运动 | 状态机进入 `MOTION`，目标可达，正常停机后回零失能 |
| 07 | 安全监视 | 规则触发后，事件和运动状态符合[第 4.6 节](#46)的映射 |

## 6 新算法的接入方法

`joyarm_core/robotics/` 按计算任务分为六个子模块，下文称为六个算法域。每个域用基类规定接口，用子类实现算法，用注册表 `REGISTRY` 将名称对应到具体的类。六类模板和测试说明见 `.agents/skills/joyarm-robotics-creator/SKILL.md`。

### 6.1 六个算法域的基类接口规则

下表第一列为子目录名，也是 YAML 中 `robotics` 下的配置键。方法定义省略 `self`，`n` 为本体关节数。

| 算法域 | 基类 | 子类实现的方法 | 返回值与要求 |
|:---:|:---:|:---:|:---:|
| `fkine` | `FkineSolver` | `solve(arm, q, frame)` | 指定坐标系相对基座的 `Pose` |
| `ikine` | `IkineSolver` | `solve(arm, pose, frame, q0, *, tol=1e-4, iters=200, **kwargs)` | 返回 `IKResult`，无解时 `success=False`。解析法可另实现 `solve_all(arm, pose, **kwargs)` |
| `jacobian` | `JacobianSolver` | `jac(arm, q, frame)` | 返回 `(6, n)` 矩阵，先线速度后角速度。基类提供 `jac_pinv_damped(arm, q, frame, damping=1e-3)` |
| `dynamics` | `DynamicsSolver` | `idyn(arm, q, dq, ddq)`、`mass_matrix(arm, q)`、`coriolis(arm, q, dq)`、`gravity(arm, q)` | 质量矩阵为 `(n, n)`，其余为 `(n,)` 向量 |
| `trajectory` | `TrajPlanner` | `_plan(arm, target, now)`、`sample(t)` | 继承公共入口 `plan(arm, target)`。规划返回布尔值，失败时保留原轨迹。按绝对时间采样返回 `TrajFrame` |
| `control` | `Controller` | `step(arm, target, joint_state)` | 用类属性 `MODE` 声明电机模式，每个控制周期通过 `arm` 下发匹配的指令，返回布尔值 |

构造函数只接收算法参数。计算时通过传入的 `arm.pin_model` 或 `arm.get_config()` 读取模型和配置，避免在算法模块中导入 `joyarm`。方法的通用参数排在前面，算法特有参数放在 `*` 后并设置默认值。

### 6.2 算法实现与注册

以新增正运动学求解器 `AllFramesFkineSolver` 为例。它先用 Pinocchio 更新模型中所有坐标系的位姿，再取出指定坐标系的结果。

**实现子类时**，参考 `.agents/skills/joyarm-robotics-creator/assets/fkine_solver_template.py`，在 `joyarm_core/robotics/fkine/` 下创建 `fkine_solver_all_frames.py`。

```python
import pinocchio as pin

from .fkine_solver import FkineSolver
from ...utils.types import Pose


class AllFramesFkineSolver(FkineSolver):
    def solve(self, arm, q, frame):
        model = arm.pin_model
        frame_id = model.getFrameId(frame) if isinstance(frame, str) else int(frame)
        if not 0 <= frame_id < model.nframes:
            raise ValueError(f"fkine_solver_all_frames.py - solve 找不到坐标系 {frame}")

        data = model.createData()
        pin.framesForwardKinematics(model, data, q)
        return Pose.from_T(data.oMf[frame_id].homogeneous)
```

在 `joyarm_core/robotics/fkine/__init__.py` 中**注册算法**。注册名由类名转成小写并用下划线分词。

| 位置 | 新增内容 |
|:---:|:---:|
| 导入区 | `from .fkine_solver_all_frames import AllFramesFkineSolver` |
| 已有的 `REGISTRY` 字典 | `"all_frames_fkine_solver": AllFramesFkineSolver,` |
| 已有的 `__all__` 列表 | `"AllFramesFkineSolver"` |

要让当前型号**加载新算法**，在 `joyarm_core/config/rebot_arm_b601_dm.yaml` 的 `robotics.fkine` 列表末尾追加一项，保留原有默认求解器。

```yaml
robotics:
  fkine:
    - { name: pin_fkine_solver }
    - { name: mdh_fkine_solver }
    - { name: all_frames_fkine_solver }
```

重新创建机械臂对象，确认 `arm.get_fkine_solvers()` 包含新注册名，再调用 `arm.set_fkine_solver("all_frames_fkine_solver")`。其他算法域按相同方式接入。配置中的 `plan_hz` 和 `ctrl_hz` 由 `JoyArm` 读取，其余除 `name` 外的参数传给算法构造函数。

### 6.3 算法测试

在 `joyarm_code/` 下先检查新算法，再与同一域中的其他算法对比。以下命令对应第 6.2 节的新增求解器。

```bash
uv run python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py --model rebot_arm_b601_dm --domain fkine --name all_frames_fkine_solver
uv run python test/fkine_test.py rebot_arm_b601_dm --headless
```

第一条命令依次检查注册与命名、实例构造、接口与计算结果、整机调用。若整机调用显示 `SKIP`，先核对当前型号的算法列表。第二条命令输出对比结果和断言统计，去掉 `--headless` 可打开图形界面。

| YAML 配置键与 `--domain` | API 中的缩写 | 离线测试脚本 | 重点检查 |
|:---:|:---:|:---:|:---:|
| `fkine` | `fkine` | `test/fkine_test.py` | 相同关节角下的位置和姿态误差 |
| `ikine` | `ikine` | `test/ikine_test.py` | 将逆解代回正运动学后的位姿误差 |
| `jacobian` | `jac` | `test/jac_test.py` | 与数值差分结果的一致性 |
| `dynamics` | `dyn` | `test/dyn_test.py` | 质量矩阵的对称性及逆动力学各项的一致性 |
| `trajectory` | `traj` | `test/traj_test.py` | 起点连续性、采样结果、终点及过期目标处理 |
| `control` | `ctrl` | `test/ctrl_test.py` | 电机模式、指令类型与模拟反馈下的控制结果 |

确认新算法已列入测试结果，再省略 `--domain` 和 `--name` 运行自检，检查全部注册算法及六类模板。

解读轨迹测试结果时，先核对目标帧的含义。例如，`cart_heart_traj_planner` 将目标位姿作为心形的绘制中心，目标时间表示到达绘制起点的时刻。检查终点时，应计入停顿和绘制时间，并将最终位置与心形起点比较。通用测试按目标位姿判断终点，会在这一项报告偏差。
