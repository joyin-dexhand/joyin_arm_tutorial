---
name: joyarm-ros2-operator
description: "AI agent 经 ROS2 操控 JoyArm 机械臂时使用：以 arm_operator.py CLI 的 JSON 进出接口读状态（status/tcp）、发关节目标（move_joints，软限位校验 + 未指定关节保持当前值 + --confirm 门控）、动夹爪（gripper）、安全事件（event hold/resume/stop/disable，stop 永远放行）、等待运动态（wait_state）；适用于第十五章 joyarm_agent 类任务编排、遥操作与抓取流程的 agent 化、以及节点异常时的安全停机处置。"
---

# joyarm-ros2-operator：agent 操控接口

把「读状态 → 发目标 → 收结果」封装成 AI agent 可直接调用的 CLI：每条命令一行 JSON（`{"ok": bool, "data"|"error": …}`，退出码 0/1），agent 用 Bash 调用并解析即可操控机械臂，无需了解 ROS2 细节。操控链路 = 本 CLI（rclpy 客户端）→ 运行中的 [joyarm_node](../joyarm-ros2pkg-creator/assets/node_pkg/joyarm_node_template/arm_node.py)（或同接口节点）→ joyarm_core → 硬件；包的创建见 [joyarm-ros2pkg-creator](../joyarm-ros2pkg-creator/)。

## 1. 前置

```bash
# ① 环境（仅首次；ROS2 Jazzy + apt 依赖 + joyarm_code.pth，见 joyarm-ros2pkg-creator SKILL.md §1）
# ② source ROS2（每次新终端）
source /opt/ros/jazzy/setup.bash
# ③ 启动目标臂的节点（另一终端；离线联调用 offline:=true，多臂加 namespace:=arm1）
ros2 launch joyarm_node arm.launch.py offline:=true
```

以下命令均在 `joyarm_code/` 目录下执行；`<ns>` 多臂时加 `--namespace <ns>`。

## 2. 工具清单

| 命令 | 危险级 | 门控 | 关键入参 | 返回 data 字段 |
|:---:|:---:|:---:|:---:|:---:|
| `status` | 只读 | 无 | — | `joint_states{name,position}`、`tcp`、`state{state,event,connected,enabled,offline}` |
| `tcp` | 只读 | 无 | — | `frame_id`、`position_m[3]`、`quaternion_xyzw[4]` |
| `move_joints` | 运动 | **--confirm** | `--joints "joint1=0.5,…"`（只写要动的关节）、`--wait --tol --arrive-timeout` | `published`、`names`、`q_goal_rad`、（--wait 时）`arrived`、`err_rad` |
| `gripper` | 运动 | **--confirm** | `open` / `close` | `action`、`message` |
| `event` | 安全 | 无（永远放行） | `hold` / `resume` / `stop` / `disable` | `action`、`message` |
| `wait_state` | 只读 | 无 | `--state motion|hold|…`、`--timeout` | `state`、`event`、`waited_s` |

失败时统一 `{"ok": false, "error": "…", "hint": "…"}`（hint 给恢复建议），退出码 1。

## 3. 安全规则（agent 必读）

1. **分级**：只读（status/tcp/wait_state）随意调用；运动级（move_joints/gripper）必须先 `status` 复核当前位形、确认目标合理，再带 `--confirm` 下发；安全类（event）无门控，`stop`/`disable` 永远放行且最优先。
2. **限位先验**：`move_joints` 在发布前用 joyarm_core 软限位校验，越限直接拒绝并列出该关节合法区间——收到此类 error 时改目标或用 `tcp`/`status` 复核，**不要**试图绕过。
3. **保持未动关节**：只写要动的关节名，未指定的关节自动保持当前值（CLI 组装完整目标），杜绝「单关节指令意外牵动整臂」。
4. **异常先停**：任何意外（到位超时、state 异常、夹爪受阻）先执行 `event stop`（安全停止：回零并失能）再排查；恢复用 `event resume`。
5. **在线/离线**：`offline:=true` 的节点拒绝一切运动类操作——服务类直接 error，`move_joints` 由 CLI 预检 `~/get_state` 的 `offline` 字段后 error 拒发（节点侧话题回调亦拒收兜底）；只读链路照常。

## 4. 典型任务剧本（读状态 → 移动 → 夹取 → 停止）

```bash
# 以下为在线（FSM 运行）流程示意；离线联调时运动级命令会被拒发（error 提示）
python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py status
# {"ok": true, "data": {"joint_states": {"name": ["joint1", ...], "position": [...]},
#                       "tcp": {"position_m": [...], "quaternion_xyzw": [...]},
#                       "state": {"state": "motion", "event": "normal", ...}}}

python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py move_joints \
    --joints joint1=0.52,joint2=0.31 --confirm                    # 首个抓取位（其余关节保持）
# {"ok": true, "data": {"published": true, "names": [...], "q_goal_rad": [...]}}

python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py wait_state --state motion
python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py gripper close --confirm
python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py event stop               # 收尾安全停止
```

在线整臂流程（启动 FSM 后 move 才真正执行）：`~/start_motion` 服务或 `event resume` 确认 `state=motion`，再 `move_joints --wait`。

## 5. 通道对应与故障排查

| CLI | ROS2 通道 | 节点侧行为 |
|:---:|:---:|:---:|
| status / wait_state | `/joint_states`、`/<ns>/arm_node/tcp_pose`、`~/get_state`（Trigger→JSON） | 被动快照发布 + 状态汇总服务 |
| move_joints | `/<ns>/arm_node/target_joint`（sensor_msgs/JointState） | 按关节名取 q → `set_target_joint`（FSM 执行） |
| gripper / event stop | `~/gripper`（SetBool）、`~/stop_motion`（Trigger） | `set_action_end` / `stop_motion_fsm`（阻塞） |
| event hold/resume/disable | `~/set_event`（Trigger，message=事件名） | `set_event`（外部通路不受限，可降级；「只升不降」仅监视线程仲裁） |

| 症状（error 文案） | 原因 | 处置 |
|:---:|:---:|:---:|
| `joint_states Ns 内无消息` | 节点未运行 / 命名空间不对 | 起 launch；核对 `--namespace`；`ros2 node list` 确认 `/arm_node` |
| `~/xxx 服务不可用或超时` | 节点未运行或旧版节点无该服务 | 升级节点（见 joyarm-ros2pkg-creator 模板） |
| `超软限位 … 已拒绝` | 目标越限 | 按提示区间改目标；勿绕过 |
| `离线模式（offline=true）不执行…` | 节点离线拒动 | 只读联调照常；动真机以 `offline:=false` 重启节点 |
| `Ns 内未到位` | FSM 未运行 / 目标不可达 / 时限过短 | `status` 查 state；`--arrive-timeout` 加长；必要时 `event stop` |

自检：[scripts/operator_check.py](scripts/operator_check.py)（静态/依赖/运行冒烟三级，无 ROS 环境时后两级 SKIP）。
