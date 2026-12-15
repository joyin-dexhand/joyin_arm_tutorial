# 综合实践：抓取放置

> 📌 **概述**：本章作为基础篇的综合实践，结合第二至六章完成一个**抓取放置**任务，实现机械臂把桌面上的物块从抓取点搬到放置点。

## 1 任务分析

把物体从一个地方拿起来，放到另一个地方，这是机械臂最经典也最常见的**抓取放置**类任务。人把杯子从桌上收进柜子，机械臂从流水线上取放工件，都是这一类。此类任务的一句话概括就是：**机械臂用夹爪夹起抓取点处的物块，搬到目标位置放下**。

在所有机械臂任务里，**抓取放置**最简单、基础，也最有代表性，恰能作为基础篇的综合实践项目。

该任务需要先说清物体在哪、朝哪边（抓取位姿），再算出路线怎么走（搬运轨迹）、各关节怎么转（逆解），最后让电机稳稳运动（电机控制）。

![图片占位：抓取放置任务示意（四个路点与九个动作段）]()

任务执行的运动过程可被拆成九个动作段：

| 序号 | 动作段 | 起点 → 终点 | 机械臂运动 | 末端动作 |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 预备 | home 姿态 → 抓取点上方 | 逆解后走关节空间 | — |
| 2 | 下探 | 抓取点上方 → 抓取点 | 笛卡尔竖直直线 | — |
| 3 | 夹紧 | — | — | 夹爪闭合 |
| 4 | 抬升 | 抓取点 → 抓取点上方 | 笛卡尔竖直直线 | — |
| 5 | 搬运 | 抓取点上方 → 放置点上方 | 逆解后走关节空间 | — |
| 6 | 下放 | 放置点上方 → 放置点 | 笛卡尔竖直直线 | — |
| 7 | 松开 | — | — | 夹爪张开 |
| 8 | 撤离 | 放置点 → 放置点上方 | 笛卡尔竖直直线 | — |
| 9 | 结束 | 放置点上方 → home 姿态 | 关节空间运动 | — |

九段里七段末端位姿要运动，下文称**运动段**，夹紧、松开两段只有夹爪动作，称**夹爪段**。

## 2 程序实现思路与步骤

程序的实现主要包括如下的六步：

```text
① 连接硬件并进入 home 预备状态
        ↓
② 获取路点位姿序列 → ③ 逆解求解 → ④ 预检      ← 机械臂停在 home 状态
        ↓
        ├─ 预检通过：⑤ 动作段逐段执行（意外时锁定当前姿态）→ ⑥ 回零收尾
        └─ 不通过：保持 home 并告警，输入 yes 后进入 ⑥ 回零收尾
```

| 步骤序号 | 步骤名称 | 步骤操作 | 代码指令 |
|:---:|:---:|:---:|:---:|
| 1 | 连接硬件并进入 home 状态 | 连接机械臂与夹爪、使能机械臂与夹爪，输入 `yes` 确认后启动状态机，等待机械臂成功进入到 home 状态 | `arm.connect_arm`<br>`arm.connect_end`<br>`arm.enable_arm`<br>`arm.enable_end`<br>`arm.start_motion_fsm`<br>`arm.wait_for_motion_state` |
| 2 | 获取路点位姿序列 | 由抓取位姿、放置位姿、抓取位姿上方点、放置位姿上方点生成四个路点位姿 | — |
| 3 | 逆解求解 | 求四个路点的逆解，取距前一路点关节角最近的解 | `arm.set_ikine_solver`<br>`arm.solve_ikine` |
| 4 | 逆解预检 | 逐路点检查位置是否在工作空间电子围栏内 | `arm.tcp_limits` |
| 5 | 逐段执行 | 切换控制器与规划器，执行九段运动。出意外时锁定当前姿态并告警 | `arm.set_ctrl_solver`<br>`arm.set_traj_solver`<br>`arm.set_target_joint`<br>`arm.set_target_cart`<br>`arm.is_in_q_arm`<br>`arm.is_in_pose_arm`<br>`arm.set_action_end` |
| 6 | 回零收尾 | 停止状态机（经 home 回到 zero 位形并失能），打印逐段汇总表，保存运行数据与统计图 | `arm.stop_motion_fsm` |

## 3 代码实现与执行

脚本位于 `joyarm_code/chapt/basics_pick_and_place/basics_pick_and_place.py`，运行说明见脚本头部注释。

### 3.1 核心代码

脚本主流程 `main` 按第二节顺序，下面六个小节依次对应第 ①~⑥ 步。

#### 3.1.1 连接硬件并进入 home 状态

```python
with joyArm(args.model) as arm:                       # 退出自动安全收尾（停FSM→失能→断连）

    # ① 连接硬件并进入 home 状态
    if arm.connect_arm() is not True or arm.connect_end() is not True:
        print("arm 或 end 总线连接失败：请检查电源与总线后重试")
        return
    if arm.enable_arm() != 1:                         # arm 使能
        print("机械臂使能失败：请检查本体电机后重试")
        return
    if arm.enable_end() != 1:                         # end 使能
        print("末端使能失败：请检查末端电机后重试")
        return
    yes = input("【确认】启动状态机后机械臂自动进入 home，输入 yes 执行，其他输入退出：")
    if yes.strip() != "yes":
        print("未确认 yes：不启动，安全退出。")
        return

    # 状态机启动：Ctrl+C 都要走 ⑥ 的回零收尾
    try:
        arm.start_motion_fsm()                        # 启动 FSM
        ok = arm.wait_for_motion_state(MotionState.MOTION, timeout=10.0)
        print(f"wait_for_motion_state(MOTION) = {ok}，当前状态 = {arm.get_current_motion_state().name}")
        if not ok:
            hold_and_confirm_zero("状态机未进入 home 状态，不执行任务。")
        else:
            poses = get_waypoint_poses()              # ② 生成四个路点位姿
            joints = None if poses is None else solve_waypoint_joints(arm, poses)   # ③ 逐路点逆解
            passed = joints is not None and check_waypoints(arm, poses)   # ④ 逆解预检
            if not passed:
                hold_and_confirm_zero("离线判断不通过，不执行任务。")
            else:
                execute_segments(arm, poses, joints, samples, rows)   # ⑤ 逐段执行
    except KeyboardInterrupt:
        hold_in_place(arm)                            # 中断时先停在当前位形
        hold_and_confirm_zero("收到 Ctrl+C，任务已中断。")

    finish_task(arm, samples, rows)                   # ⑥ 回零收尾

if rows and not args.headless:
    plt.show()                                        # 弹出三张统计图（此时机械臂已断开）
```

三种不通过的情形：没回到 home、预检不通过、运行中按了 Ctrl+C，最后都由 `hold_and_confirm_zero` 处理。它和 `hold_in_place` 是脚本里专门应对意外的两个函数：

```python
def hold_in_place(arm) -> None:
    """让机械臂停在当前位形：把实测关节角写成目标并切到关节规划器，此后不再写入新目标。"""
    q_now = arm.joint_state_arm.q                         # 实际关节角状态
    if q_now is None or not np.all(np.isfinite(q_now)):
        return                                            # 取不到有效状态时不写入
    arm.set_target_joint(t=time.time(), q=np.array(q_now, dtype=float))   # 到达时刻为现在
    arm.set_traj_solver(JOINT_PLANNER)                    # 切到关节规划器

def hold_and_confirm_zero(reason: str, carrying: bool = False) -> None:
    """打印告警并等人工输入 yes 后返回；其他输入或 Ctrl+C 会再次询问。"""
    print(f"【告警】{reason}")
    print("机械臂保持当前姿态，不再下发目标。")
    if carrying:
        print("注意：夹爪仍夹着物块，回零失能后物块会脱落，请在确认回零前用手托住。")
    while True:
        try:
            reply = input("请检查现场安全后输入 yes，回零并结束任务：")
        except KeyboardInterrupt:                         # 等待确认时按 Ctrl+C：不跳过确认，重新询问
            print()
            continue
        if reply.strip() == "yes":
            return
```

#### 3.1.2 获取路点位姿序列

抓取位姿和放置位姿都用基座系下的**六维位姿** `[x, y, z, roll, pitch, yaw]` 给出（位置单位 m，姿态用 RPY 角、单位 °），由这两个位姿和上方点高度 `LIFT_Z` 构造四个**路点**（末端要到达的地方）：

| 路点 | 位置 | 姿态 | 作用 |
|:---:|:---:|:---:|:---:|
| 抓取点 | 抓取位姿的位置 + 抓取高度偏移 | 抓取姿态 | TCP 对准物块进行抓取 |
| 抓取点上方 | $x,y$ = 抓取位置 $x,y$；$z$ = 上方点高度 `LIFT_Z` | 与抓取姿态相同 | 从正上方竖直接近或撤离 |
| 放置点 | 放置位姿的位置 + 放置高度偏移 | 放置姿态 | TCP 对准放置区位姿 |
| 放置点上方 | $x,y$ = 放置位置 $x,y$；$z$ = 上方点高度 `LIFT_Z` | 与放置姿态相同 | 从正上方竖直下放或撤离 |

> 💡 **为什么要设上方点**：直接让末端运动到抓取点或放置点，路径无法保证，易与物体或其他障碍物碰撞。先移动到正上方再竖直下探，不会扫到桌面上的其他物体。

第 ② 步是函数 `get_waypoint_poses`。六维位姿要先转换成位姿类型 `Pose`（位置加四元数，见第二章），类型转换由辅助函数 `pose_from_6d` 完成：

```python
def pose_from_6d(pose_6d, z_offset: float = 0.0) -> Pose:
    """由六维位姿 [x, y, z, roll°, pitch°, yaw°] 与高度偏移构造末端 Pose。"""
    xyz = np.array(pose_6d[:3], dtype=float) + np.array([0.0, 0.0, z_offset])
    quat = rpy_to_quat(np.deg2rad(pose_6d[3:]))           # RPY 角 (°) → 单位四元数 (wxyz)
    return Pose(position=xyz, orientation=quat)
```

接着由抓取、放置两个位姿生成四个路点：

```python
def get_waypoint_poses() -> dict | None:
    """② 生成四个路点的位姿；上方点不高于抓取点或放置点时返回 None。"""
    pick_pose = pose_from_6d(PICK_POSE, PICK_Z_OFFSET)   # 抓取位姿（加高度偏移）
    place_pose = pose_from_6d(PLACE_POSE, PLACE_Z_OFFSET)   # 放置位姿（加高度偏移）
    poses = {                                             # 路点 → 末端位姿：上方点保持对应姿态，高度取 LIFT_Z
        "抓取点上方": Pose(position=np.array([pick_pose.position[0], pick_pose.position[1], LIFT_Z]),
                      orientation=pick_pose.orientation),
        "抓取点": pick_pose,
        "放置点上方": Pose(position=np.array([place_pose.position[0], place_pose.position[1], LIFT_Z]),
                      orientation=place_pose.orientation),
        "放置点": place_pose,
    }
    for name, pose in poses.items():
        print(f"{name}：位置 {np.round(pose.position, 3)} m")
    if max(pick_pose.position[2], place_pose.position[2]) >= LIFT_Z:
        print(f"上方点高度 LIFT_Z = {LIFT_Z} m 须高于抓取点与放置点。")
        return None
    return poses
```

#### 3.1.3 逆解求解

函数 `solve_waypoint_joints` 依次求出四个路点的关节角：

```python
def solve_waypoint_joints(arm, poses: dict) -> dict | None:
    """③ 逐路点逆解：每个路点取软限位内离前一路点最近的解；任一路点无解时返回 None。"""
    arm.set_ikine_solver(IK_SOLVER_CHECK)                 # 切换运动学逆解求解器
    q_prev = np.array(arm.home_arm, dtype=float)          # 逆解的参考关节角
    joints = {}
    for name, pose in poses.items():
        q = solve_waypoint(arm, pose, q_prev)             # 路点关节角序列：离上一路点最近的一组解
        if q is None:
            print(f"{name}：软限位内无解，任务无法完成。")
            return None
        joints[name], q_prev = q, q                       # 本路点关节角作为下一路点的关节角参考
    return joints
```

`IK_SOLVER_CHECK` 是解析法逆解器的注册名，代码库按注册名查找逆解器、控制器和规划器，脚本顶部把用到的注册名都定义成了常量。

单个路点的逆解由辅助函数 `solve_waypoint` 完成：

```python
def solve_waypoint(arm, pose: Pose, q_ref) -> np.ndarray | None:
    """求一个路点的关节角：取软限位内离参考关节角最近的一组解，无解时返回 None。"""
    result = arm.solve_ikine(pose, q0=q_ref)              # 求解运动学逆解
    if not result.success:                                # 无解，或解都在软限位外
        return None
    return np.asarray(result.q, dtype=float)
```

#### 3.1.4 逆解预检

函数 `check_waypoints` 检查四个路点的位置是否都在工作空间电子围栏内：

```python
def check_waypoints(arm, poses: dict) -> bool:
    """④ 逆解预检：逐路点查工作空间电子围栏；全部在立方体内返回 True。"""
    box = np.array(arm.tcp_limits.workspace_box)          # TCP 工作空间电子围栏 (3, 2)：三行 [下界, 上界]
    failed = [name for name, pose in poses.items()        # 位置超出立方体的路点
              if np.any(pose.position < box[:, 0]) or np.any(pose.position > box[:, 1])]
    if failed:
        print(f"预检未通过：{'、'.join(failed)} 超出工作空间电子围栏，请调整路点位姿或高度偏移后重试。")
    else:
        print("预检通过。")
    return not failed
```

`arm.tcp_limits` 是型号配置里的末端限位，其中的 `workspace_box` 是**工作空间电子围栏**，末端轨迹的位置运动需始终位于该立方体内。

#### 3.1.5 逐段执行

九个动作段写在脚本顶部的 `SEGMENTS` 表里，每行是（段名, 类型, 目标），与第一节动作段表逐行对应：`joint` 关节角，`cart` 末端位姿，`grip` 夹爪动作。

两类运动分别采用 `single_joint_cubic_traj_planner` 规划器和 `single_cart_line_slerp_traj_planner` 规划器，两个规划器的参考轨迹输出均由控制器 `cart_pose_direct_controller` 跟踪。

| 名称 | 输入 | 输出 | 内部实现 |
|:---:|:---:|:---:|:---:|
| `single_joint_cubic_traj_planner` | 目标关节角、到达时刻 | 每一拍的关节角参考 | 起点取实测的关节角与速度，终点速度为零，按这四个条件给每个关节解一条三次多项式；每拍按时间比例代入求值 |
| `single_cart_line_slerp_traj_planner` | 目标末端位姿、到达时刻 | 每一拍的末端位姿参考 | 起点位姿由实测关节角正解得到；位置从起点到终点走直线，姿态在起点与终点的四元数之间做球面插值，两者各配一条终点速度为零的三次时间律 |
| `cart_pose_direct_controller` | 规划器给出的参考帧、实测关节角 | 每一拍下发给电机的关节位置 | 参考帧带末端位姿时，以实测关节角为初值逆解出关节角；带关节角时不做逆解，直接下发 |

这些求解器的注册名在脚本顶部定义为常量：`JOINT_PLANNER`、`CART_PLANNER`、`CONTROLLER`、`IK_SOLVER_RUN` 等。

函数 `execute_segments` 按 `SEGMENTS` 的顺序逐段执行：

```python
def execute_segments(arm, poses: dict, joints: dict, samples: list, rows: list) -> None:
    """⑤ 逐段执行九个动作段：任一段未完成时锁定当前姿态，待人工确认后返回退出。"""
    if not (arm.set_ikine_solver(IK_SOLVER_RUN) and arm.set_ctrl_solver(CONTROLLER)
            and arm.set_traj_solver(JOINT_PLANNER)):      # 先换规划器再发目标：默认直传规划器不做平滑
        hold_and_confirm_zero(f"逆解器、控制器或规划器切换失败：可选控制器 {arm.get_ctrl_solvers()}，"
                              f"可选规划器 {arm.get_traj_solvers()}")
        return
    arm.set_action_end("open")                            # 先张开夹爪，准备抓取
    time.sleep(GRIP_WAIT)
    joint_goals = {**joints, "home": np.array(arm.home_arm, dtype=float)}   # 关节目标：路点 + home
    carrying = False                                      # 夹爪是否正夹着物块
    for index, (name, kind, key) in enumerate(SEGMENTS):
        if kind == "grip":                                # 夹爪段：开合后等待动作完成
            start = time.monotonic()
            arm.set_action_end(key)
            time.sleep(GRIP_WAIT)
            rows.append((index, name, kind, start, time.monotonic(), None, None, None, None))
            carrying = key == "close"
            print(f"{name}：完成")
        else:
            goal = joint_goals[key] if kind == "joint" else poses[key]   # 给关节角的段取关节角，给位姿的段取位姿
            if not move_to(arm, index, goal, samples, rows):
                hold_in_place(arm)                        # 锁定当前姿态
                hold_and_confirm_zero(f"「{name}」段超时未到位或规划器切换失败，任务中止。", carrying=carrying)
                return
        time.sleep(SEGMENT_PAUSE)                         # 每段停稳后再进入下一段
    print("抓取放置完成。")
```

夹爪段只让夹爪开合并等待片刻，末端独立于状态机之外。运动段若限时未到位或规划器切换失败，`move_to` 返回 `False`，循环立即结束。抓取放置任务过程中的运行数据记入 `samples` 和 `rows`，留到第四节汇总成表和统计图：

```python
def move_to(arm, index: int, goal, samples: list, rows: list) -> bool:
    """执行第 index 个运动段并打印到位误差：运行状态采样追加到 samples、逐段结果追加到 rows，未到位返回 False。"""
    name, kind, _ = SEGMENTS[index]                       # 段名与类型
    duration = TRANSFER_TIME if kind == "joint" else LINE_TIME   # 两类运动段各配时长
    if kind == "joint":                                   # 给关节角的段
        arm.set_target_joint(t=time.time() + duration, q=goal)   # 写入关节目标，到达时刻 = 当前 + 段时长
        ok = arm.set_traj_solver(JOINT_PLANNER)           # 切到关节规划器
        target_pose = arm.solve_fkine(goal)               # 目标关节角对应的末端位姿
    else:                                                 # 给位姿的段（各操作与joint相同）
        arm.set_target_cart(t=time.time() + duration, pose=goal)
        ok = arm.set_traj_solver(CART_PLANNER)
        target_pose = goal
    if not ok:                                            # 切换失败
        print(f"{name}：规划器切换失败，可选：{arm.get_traj_solvers()}")
        return False

    start = time.monotonic()
    arrived = False
    while time.monotonic() - start < MOVE_TIMEOUT:        # 限时轮询到位，每次轮询采样一行
        state = arm.joint_state_arm                       # 实测关节状态（只读）
        pose = arm.solve_fkine(state.q)                   # 实测末端位姿
        samples.append((time.monotonic(), index, *state.q, *state.dq, *pose.position, *pose.orientation))
        arrived = arm.is_in_q_arm(goal) if kind == "joint" else arm.is_in_pose_arm(goal)
        if arrived:
            break
        time.sleep(POLL_PERIOD)
    end = time.monotonic()
    pos_mm, rot_deg = pose_error(target_pose, arm.solve_fkine())   # 实测末端位姿与目标位姿的误差
    rows.append((index, name, kind, start, end, arrived, pos_mm, rot_deg, target_pose.position))
    print(f"{name}：{'到位' if arrived else '超时未到位'}，误差 {pos_mm:.1f} mm / {rot_deg:.2f}°，"
          f"耗时 {end - start:.1f} s")
    return arrived
```

#### 3.1.6 回零收尾

九段正常执行完毕或意外退出时，主流程都会调用函数 `finish_task` 完成第 ⑥ 步：

```python
def finish_task(arm, samples: list, rows: list) -> None:
    """⑥ 回零收尾：停止状态机（经 home 回到 zero 位形并失能），再打印逐段汇总表并保存运行数据与统计图。"""
    if arm.is_connected_arm is True:
        try:
            arm.stop_motion_fsm()                         # 阻塞含回零等待：经 HOME 中转到位后失能
        except KeyboardInterrupt:                         # 回零期间再按 Ctrl+C
            print("\n回零期间再次 Ctrl+C：跳过等待直接收尾。")

    if rows:                                              # 跑过至少一个动作段：出运行报告
        report_results(arm, rows, samples)
```

### 3.2 代码运行

#### 3.2.1 准备与运行

1. 固定好装有夹爪的 JoyArm 机械臂和一个易夹取的物体。
2. 被夹取物体放在机械臂前方、夹爪能够到达、位于工作空间电子围栏范围内的位置。
3. 打开程序脚本，把 `PICK_POSE`、`PLACE_POSE` 改成实际的抓取、放置位姿。
4. 清空机械臂工作范围内的人员与障碍物，确保环境安全并备好急停措施。

```bash
cd <仓库路径>/joyarm_code && uv sync
uv run python chapt/basics_pick_and_place/basics_pick_and_place.py rebot_arm_b601_dm
```

#### 3.2.2 操作与观察

输入 `yes` 前机械臂不动，只连接和使能；输入 `yes` 后依次执行下面动作：

| 时机 | 机械臂动作 |
|:---:|:---:|
| 输入 `yes` 后 | 启动状态机，自动回 home 位形。（不经规划器） |
| 到达 home 后 | 停在 home 不动，终端打印预检结果 |
| 预检通过后 | 夹爪张开，按第一节的九个动作段依次执行，段间停顿 |
| 九段走完 | 自动回 home，再回 zero 位形，最后电机失能断连 |

默认参数下全程约一分钟，末端运动范围：正前方约 22~33 cm、两侧约 15 cm 范围、高度 8~35 cm 的范围。

> ⚠️ **中途意外停止**：预检不通过、某段超时未到位或规划器切换失败，以及运行中按 Ctrl+C，机械臂都会锁定当前姿态并打印告警原因。检查并输入 `yes` 后才回零收尾。回零过程中夹爪保持原样，失能后不再夹紧；若回零时正夹着物体，请在输入 `yes` 时注意用手接住物体。

> 💡 **进入到 home 后的正常告警现象**：机械臂停在 home、尚未写入任务目标时，日志会出现一条"目标帧无效（目标为空），已维持当前状态……"的告警，这是规划器正保持当前状态并等待目标写入中。

![图片占位：真机运行画面与逐段到位输出]()

#### 3.2.3 拓展尝试

- 把单次抓取放置改成连续搬运多个物块，码垛成塔。
- 改用带倾斜角的抓取位姿（如侧向抓取），观察逆解是否仍有解、预检是否通过。
- 给位姿的段改用 `single_cart_ik_cubic_traj_planner` 规划器，比较末端路径有什么不同。
- 增加路点并把它们连接，抓住发光灯珠并通过延迟摄影写个字（如“Hello JoyArm”）。
- 将预设的抓取、放置位姿（适用于固定的流水线搬运）接上识别方法，每次抓取放置时实时估算抓取、放置位姿（适用于更通用的任务场景）。

## 4 结果评估

真机运行结束后，生成三样结果：终端里的逐段汇总表、保存到磁盘的数据文件和三张统计图。

### 4.1 运行数据

**逐段汇总表**在终端打印，九个动作段各占一行，各列分别为：是否运动到位、位置姿态误差、运动耗时。

**数据文件**由函数 `report_results` 在机械臂回零失能之后保存到 `joyarm_code/output/basics_pick_and_place/`，每次运行时会覆盖之前的结果：

| 文件 | 内容 |
|:---:|:---:|
| `segments.csv` | 逐段汇总表的数据形式，另带各段的序号、类型与起止时刻 |
| `samples.csv` | 逐次采样的运行数据：时刻、所在段序号、各关节角与关节速度、末端位置与姿态四元数 |
| 三张统计图（`.png`） | 末端轨迹、关节运动、末端位置与误差，见下一小节 |

### 4.2 统计图分析

统计图由上面数据绘制。关节运动图和末端位置图中的灰色竖虚线是各段的分界；末端位置图顶部的数字是段序号，与第一节动作段表的序号一致。

**末端轨迹**（`tcp_path.png`）左上图前视，右上图侧视，左下图俯视，右下图三维视角，各图中的灰线为工作空间电子围栏且轨迹均按动作段着色：

![图片占位：真机运行的末端轨迹（前视、侧视、俯视与三维）]()

重点观察和分析：

- 下探、抬升、下放、撤离四段是否笔直走直线；
- 搬运途中末端的最低点是否足够高，始终高于桌面和其他障碍物；
- 轨迹是否始终位于工作空间电子围栏内，且尽可能靠近中间点。

**关节运动**（`joint_angles.png`）每个关节一行，左栏是角度、右栏是速度，左栏的两条灰色虚线是软限位，各图也均按动作段着色：

![图片占位：真机运行的关节角与关节速度曲线]()

重点观察和分析：

- 每个关节的角度曲线是否始终落在两条软限位虚线之间，且尽可能靠近中间位置；
- 相邻两段的交界处角度是否连续。若出现跳变则说明相邻路点选到了不同的解，机械臂在中途翻到了另一种构型。

**末端位置与误差**（`tcp_position.png`）左栏是末端 x、y、z 随时间的变化，右栏是末端到当前段目标的位置误差：

![图片占位：真机运行的末端位置与到位误差曲线]()

重点观察和分析：

- 每个运动段的误差是否足够小。某段误差明显升高，说明中途受阻或逐拍逆解失败。

> ⚠️ **到位不等于抓准**："到位"由电机编码器读数并经正运动学换算得到，反映的是关节转到了目标角度，但不包含机械变形、装配误差和物块自身的偏移等因素。
