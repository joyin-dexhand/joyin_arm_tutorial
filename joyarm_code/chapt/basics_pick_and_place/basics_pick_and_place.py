# ==============================================================================
# 未测试：线缆连接不稳定，一直断连
# ==============================================================================






# """
# ==============================================================================
# 基础篇综合实践：抓取放置（真机）
# ==============================================================================
# 【功能概要】
#     1. 连接硬件并进入 home 状态：连接并使能机械臂与夹爪，启动运动状态机，机械臂自动回到 home 后静止；
#     2. 获取路点位姿序列 → 逆解求解 → 逆解预检（机械臂停在 home）：由抓取/放置位姿与上方点高度生成四个路点，
#         用运动学逆解求解器逐路点求数值逆解（前一路点的解作初值参考），最后预检路点是否在工作空间电子围栏内；
#     3. 逐段执行：走关节空间搬运 + 走笛卡尔直线进退 + 夹爪开合，每路段间停顿，逐段等待到位并打印误差；
#     4. 异常处理：逆解无解、预检不过或执行中出意外时锁定当前姿态并打印告警，待人工 yes 后回零结束任务；
#     5. 记录运行数据：运行过程中采样关节与末端状态，结束后打印汇总表，并把采样数据与三张统计图覆盖式保存到脚本同级 output/ 目录。

# 【原理简介】
#     任务按「给目标 → 寻路径 → 求关节 → 控执行」展开：走关节空间用关节空间规划器，走直线用笛卡尔直线规划器；
#     控制器共用（有关节参考时直接下发，无关节参考时对位姿参考逐拍逆解）。

# 【安全须知】
#     - 固定机械臂并清理机械臂工作范围障碍物，全程准备好急停或断电手段；
#     - 连接、使能机械臂与夹爪后自动进入 home，完成离线判断后开始执行九段动作；任务结束后回 zero 并失能；
#     - 预检不通过、执行中出现异常、或 Ctrl C 时，机械臂锁定当前姿态，待人工输入 yes 后回 zero 结束；
#     - 夹着物体时若任务中止，回零失能后物块会脱落，请在确认回零时用手接住；建议首次真机运行时先空跑一遍；

# 【环境与运行】
#     # 0. 安装 uv（仅首次）
#     curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
#     # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

#     # 1. 创建虚拟环境并同步依赖
#     cd <仓库路径>/joyarm_code && uv sync

#     # 2. 运行本脚本；可加 --headless：运行结束后不弹出统计图（文件照常保存）
#     uv run python chapt/basics_pick_and_place/basics_pick_and_place.py <型号>           # 如：rebot_arm_b601_dm

# 【预期输出】
#     连接硬件并回 home → 路点位姿 → 逆解求解 → 逆解预检 → 逐段执行与到位误差 → 回零收尾
#     → 逐段汇总表与统计图（脚本同级 output/ 目录）。
# ==============================================================================
# """

# import argparse
# import logging
# from pathlib import Path
# import sys
# import time

# import matplotlib.pyplot as plt
# from matplotlib import font_manager
# import numpy as np

# sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))   # joyarm_code 目录加入模块搜索路径
# from joyarm_core import MotionState, Pose, R_to_axis_angle, joyArm, listArm, rpy_to_quat

# # ======================== 任务参数（按实际值修改） ========================
# # 抓取、放置位姿为六维 [x, y, z, roll, pitch, yaw]：位置 (m，基座系)，姿态为 RPY 角 (°)
# PICK_POSE = np.array([0.3, 0.3, 0.06, 0, 60, 45])         # 抓取位姿
# PLACE_POSE = np.array([0.3, -0.3, 0.06, 0, 60, -45])      # 放置位姿
# LIFT_Z = 0.25                                             # 上方点高度 (m，基座系 z)

# # ======================== 运动参数 ========================
# JOINT_PLANNER = "single_joint_cubic_traj_planner"         # 关节空间规划器：各关节三次多项式
# CART_PLANNER = "single_cart_line_slerp_traj_planner"      # 笛卡尔直线规划器：位置直线 + 姿态球面插值
# CONTROLLER = "cart_pose_direct_controller"                # 控制器：位姿参考逐拍逆解，有关节参考则直接下发
# TRANSFER_TIME = 6.0                                       # 关节空间运动的时长 (s)
# LINE_TIME = 3.0                                           # 竖直直线运动的时长 (s)
# SEGMENT_PAUSE = 0.5                                       # 每段结束后的停顿时长 (s)，每段一停
# GRIP_WAIT = 2.5                                           # 夹爪开合后的等待时长 (s)
# MOVE_TIMEOUT = 10.0                                       # 单段从下发到到位的最长等待 (s)，须大于段时长
# POLL_PERIOD = 0.05                                        # 到位轮询周期 (s)

# # ======================== 数据记录 ========================
# OUTPUT_DIR = Path(__file__).resolve().parent / "output"   # 脚本同级的 output 目录：存运行数据与统计图
# CJK_FONTS = ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "Droid Sans Fallback")   # 图中中文的字体候选（按优先级）

# # 动作段序列：(段名, 类型, 目标)
# SEGMENTS = [
#     ("预备", "joint", "抓取点上方"),
#     ("下探", "cart", "抓取点"),
#     ("夹紧", "grip", "close"),
#     ("抬升", "cart", "抓取点上方"),
#     ("搬运", "joint", "放置点上方"),
#     ("下放", "cart", "放置点"),
#     ("松开", "grip", "open"),
#     ("撤离", "cart", "放置点上方"),
#     ("结束", "joint", "home"),
# ]


# # ============================================================
# # 一、命令行解析：必填型号参数，缺参打印用法、列出可用型号并以退出码 1 结束
# # ============================================================
# def parse_args() -> argparse.Namespace:
#     """解析型号与可选参数；型号缺失时打印用法并列出可用型号（listArm），以退出码 1 结束。"""
#     parser = argparse.ArgumentParser(description="基础篇综合实践：抓取放置")
#     parser.add_argument("model", nargs="?", help="机械臂型号，如 rebot_arm_b601_dm")
#     parser.add_argument("--headless", action="store_true", help="运行结束后不弹出统计图")
#     args = parser.parse_args()
#     if args.model is None:
#         parser.print_usage()
#         listArm()
#         sys.exit(1)
#     return args


# # ============================================================
# # 二、② 获取路点位姿序列：六维位姿 → 末端 Pose → 四个路点
# # ============================================================
# def pose_from_6d(pose_6d) -> Pose:
#     """由六维位姿 [x, y, z, roll°, pitch°, yaw°] 构造末端 Pose。"""
#     xyz = np.array(pose_6d[:3], dtype=float)
#     quat = rpy_to_quat(np.deg2rad(pose_6d[3:]))           # RPY 角 (°) → 单位四元数 (wxyz)
#     return Pose(position=xyz, orientation=quat)


# def get_waypoint_poses() -> dict | None:
#     """② 生成四个路点的位姿；上方点不高于抓取点或放置点时返回 None。"""
#     print("=============== ② 获取路点位姿序列 ==================================")
#     pick_pose = pose_from_6d(PICK_POSE)                   # 抓取位姿
#     place_pose = pose_from_6d(PLACE_POSE)                 # 放置位姿
#     poses = {                                             # 路点 → 末端位姿
#         "抓取点上方": Pose(position=np.array([pick_pose.position[0], pick_pose.position[1], LIFT_Z]),
#                       orientation=pick_pose.orientation),
#         "抓取点": pick_pose,
#         "放置点上方": Pose(position=np.array([place_pose.position[0], place_pose.position[1], LIFT_Z]),
#                       orientation=place_pose.orientation),
#         "放置点": place_pose,
#     }
#     for name, pose in poses.items():
#         print(f"{name}：位置 {np.round(pose.position, 3)} m")
#     if max(pick_pose.position[2], place_pose.position[2]) >= LIFT_Z:
#         print(f"上方点高度 LIFT_Z = {LIFT_Z} m 须高于抓取点与放置点。")
#         return None
#     return poses


# # ============================================================
# # 三、③ 逆解求解：逐路点求数值逆解，前一路点的解作后一路点的初值参考
# # ============================================================
# def solve_waypoint_joints(arm, poses: dict) -> dict | None:
#     """③ 逐点逆解并打印各点结果，全部成功时返回关节角字典。"""
#     print("=============== ③ 逆解求解 ========================================")
#     arm.set_ikine_solver("pin_ikine_solver")              # 切换逆解器
#     q_prev = np.array(arm.home_arm, dtype=float)          # 第一个路点的初值参考
#     joints = {}
#     for name, pose in poses.items():
#         result = arm.solve_ikine(pose, q0=q_prev)
#         if result.success:
#             joints[name] = result.q
#             q_prev = result.q                             # 下一点沿用最近一次成功的解

#     print("路点逆解结果（按关节编号排列，单位 °）")
#     for name in poses:
#         if name in joints:
#             angles = ", ".join(f"{angle:.2f}" for angle in np.rad2deg(joints[name]))
#             print(f"{name}：[{angles}]")
#         else:
#             print(f"{name}：逆解未收敛")
#     return joints if len(joints) == len(poses) else None


# # ============================================================
# # 四、④ 逆解预检：逐路点查工作空间电子围栏
# # ============================================================
# def check_waypoints(arm, poses: dict) -> bool:
#     """④ 逆解预检：逐路点查工作空间电子围栏；全部在立方体内返回 True。"""
#     print("=============== ④ 逆解预检 ========================================")
#     box = np.array(arm.tcp_limits.workspace_box)          # TCP 工作空间电子围栏 (3, 2)：三行 [下界, 上界]
#     failed = [name for name, pose in poses.items()        # 位置超出立方体的路点
#               if np.any(pose.position < box[:, 0]) or np.any(pose.position > box[:, 1])]
#     if failed:
#         print(f"预检未通过：{'、'.join(failed)} 超出工作空间电子围栏，请调整路点位姿后重试。")
#     else:
#         print("预检通过。")
#     return not failed


# # ============================================================
# # 五、异常处理：锁定当前姿态 → 打印告警 → 等人工输入 yes 回零
# # ============================================================
# def hold_in_place(arm) -> None:
#     """让机械臂停在当前位形：把实测关节角写成目标并切到关节规划器，此后不再写入新目标。"""
#     q_now = arm.joint_state_arm.q                         # 实际关节角状态
#     if q_now is None or not np.all(np.isfinite(q_now)):
#         return                                            # 取不到有效状态时不写入
#     arm.set_target_joint(t=time.time(), q=np.array(q_now, dtype=float))   # 到达时刻为现在
#     arm.set_traj_solver(JOINT_PLANNER)                    # 切到关节规划器


# def hold_and_confirm_zero(reason: str, carrying: bool = False) -> None:
#     """打印告警并等人工输入 yes 后返回；其他输入或 Ctrl+C 会再次询问。"""
#     print(f"【告警】{reason}")
#     print("机械臂保持当前姿态，不再下发目标。")
#     if carrying:
#         print("注意：夹爪仍夹着物块，回零失能后物块会脱落，请在确认回零前用手托住。")
#     while True:
#         try:
#             reply = input("请检查现场安全后输入 yes，回零并结束任务：")
#         except KeyboardInterrupt:                         # 等待确认时按 Ctrl+C：不跳过确认，重新询问
#             print()
#             continue
#         if reply.strip() == "yes":
#             return


# # ============================================================
# # 六、⑤ 逐段执行：换成任务用的控制器与规划器 → 按 SEGMENTS 循环（写目标 → 切规划器 → 等待到位）
# # ============================================================
# def pose_error(target: Pose, actual: Pose) -> tuple[float, float]:
#     """返回两个末端位姿的位置误差（mm）和姿态误差（deg）。"""
#     position_mm = float(np.linalg.norm(target.position - actual.position) * 1000.0)
#     relative_rotation = target.T[:3, :3] @ actual.T[:3, :3].T   # 目标系相对实测系的旋转
#     _, angle = R_to_axis_angle(relative_rotation)
#     return position_mm, float(np.rad2deg(angle))


# def move_to(arm, index: int, goal, samples: list, rows: list) -> bool:
#     """执行第 index 个运动段并打印到位误差：运行状态采样追加到 samples、逐段结果追加到 rows，未到位返回 False。"""
#     name, kind, _ = SEGMENTS[index]                       # 段名与类型
#     duration = TRANSFER_TIME if kind == "joint" else LINE_TIME   # 两类运动段各配时长
#     if kind == "joint":                                   # 给关节角的段
#         arm.set_target_joint(t=time.time() + duration, q=goal)   # 写入关节目标，到达时刻 = 当前 + 段时长
#         ok = arm.set_traj_solver(JOINT_PLANNER)           # 切到关节规划器
#         target_pose = arm.solve_fkine(goal)               # 目标关节角对应的末端位姿
#     else:                                                 # 给位姿的段（各操作与joint相同）
#         arm.set_target_cart(t=time.time() + duration, pose=goal)
#         ok = arm.set_traj_solver(CART_PLANNER)
#         target_pose = goal
#     if not ok:                                            # 切换失败
#         print(f"{name}：规划器切换失败，可选：{arm.get_traj_solvers()}")
#         return False

#     start = time.monotonic()
#     arrived = False
#     while time.monotonic() - start < MOVE_TIMEOUT:        # 限时轮询到位，每次轮询采样一行
#         state = arm.joint_state_arm                       # 实测关节状态（只读）
#         pose = arm.solve_fkine(state.q)                   # 实测末端位姿
#         samples.append((time.monotonic(), index, *state.q, *state.dq, *pose.position, *pose.orientation))
#         arrived = arm.is_in_q_arm(goal) if kind == "joint" else arm.is_in_pose_arm(goal)
#         if arrived:
#             break
#         time.sleep(POLL_PERIOD)
#     end = time.monotonic()
#     pos_mm, rot_deg = pose_error(target_pose, arm.solve_fkine())   # 实测末端位姿与目标位姿的误差
#     rows.append((index, name, kind, start, end, arrived, pos_mm, rot_deg, target_pose.position))
#     print(f"{name}：{'到位' if arrived else '超时未到位'}，误差 {pos_mm:.1f} mm / {rot_deg:.2f}°，"
#           f"耗时 {end - start:.1f} s")
#     return arrived


# def execute_segments(arm, poses: dict, joints: dict, samples: list, rows: list) -> None:
#     """⑤ 逐段执行九个动作段：任一段未完成时锁定当前姿态，待人工确认后返回退出。"""
#     if not (arm.set_ctrl_solver(CONTROLLER) and arm.set_traj_solver(JOINT_PLANNER)):   # 先换规划器再发目标：默认直传规划器不做平滑
#         hold_and_confirm_zero(f"控制器或规划器切换失败：可选控制器 {arm.get_ctrl_solvers()}，"
#                               f"可选规划器 {arm.get_traj_solvers()}")
#         return
#     print("=============== ⑤ 逐段执行 ========================================")
#     arm.set_action_end("open")                            # 先张开夹爪，准备抓取
#     time.sleep(GRIP_WAIT)
#     joint_goals = {**joints, "home": np.array(arm.home_arm, dtype=float)}   # 关节目标：路点 + home
#     carrying = False                                      # 夹爪是否正夹着物块
#     for index, (name, kind, key) in enumerate(SEGMENTS):
#         if kind == "grip":                                # 夹爪段：开合后等待动作完成
#             start = time.monotonic()
#             arm.set_action_end(key)
#             time.sleep(GRIP_WAIT)
#             rows.append((index, name, kind, start, time.monotonic(), None, None, None, None))
#             carrying = key == "close"
#             print(f"{name}：完成")
#         else:
#             goal = joint_goals[key] if kind == "joint" else poses[key]   # 给关节角的段取关节角，给位姿的段取位姿
#             if not move_to(arm, index, goal, samples, rows):
#                 hold_in_place(arm)                        # 锁定当前姿态
#                 hold_and_confirm_zero(f"「{name}」段超时未到位或规划器切换失败，任务中止。", carrying=carrying)
#                 return
#         time.sleep(SEGMENT_PAUSE)                         # 每段停稳后再进入下一段
#     print("抓取放置完成。")


# # ============================================================
# # 七、⑥ 回零收尾：停止状态机 → 打印逐段汇总表、保存运行数据与统计图
# # ============================================================

# def finish_task(arm, samples: list, rows: list) -> None:
#     """⑥ 回零收尾：停止状态机，再打印逐段汇总表并保存运行数据与统计图。"""
#     print("=============== ⑥ 停止状态机并回零收尾 ===========================")
#     if arm.is_connected_arm is True:
#         try:
#             arm.stop_motion_fsm()                         # 阻塞回零
#         except KeyboardInterrupt:                         # 回零期间按 Ctrl+C
#             print("\n回零期间再次 Ctrl+C：跳过等待直接收尾。")

#     if rows:                                              # 出运行报告
#         report_results(arm, rows, samples)


# def report_results(arm, rows: list, samples: list) -> None:
#     """打印逐段汇总表，并把汇总表、采样数据与三张统计图存到 OUTPUT_DIR（每次运行覆盖，只留最新一次）。"""
#     def pad(text, width: int) -> str:
#         """右侧补空格到指定显示宽度（中文等全角字符占 2 列）。"""
#         shown = sum(2 if ord(char) > 0x2E7F else 1 for char in str(text))
#         return f"{text}{' ' * (width - shown)}"

#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#     t0 = rows[0][3]                                       # 时间零点：第一个动作段开始的时刻
#     n = len(arm.home_arm)                                 # 关节数
#     data = np.asarray(samples, dtype=float)               # 采样数据：每行 = 时刻、段序号、q、dq、末端位置、姿态四元数
#     data[:, 0] -= t0                                      # 时刻换成相对时间 (s)
#     times, seg_ids = data[:, 0], data[:, 1].astype(int)   # 各采样点的时刻与所在段序号
#     q_deg = np.rad2deg(data[:, 2:2 + n])                  # 关节角 (°)
#     dq_deg = np.rad2deg(data[:, 2 + n:2 + 2 * n])         # 关节速度 (°/s)
#     xyz = data[:, 2 + 2 * n:5 + 2 * n]                    # 末端位置 (m)
#     spans = [(row[0], row[3] - t0, row[4] - t0) for row in rows]   # 各段的（序号, 开始时刻, 结束时刻）
#     motion_rows = [(index, name) for index, name, kind, *_ in rows if kind != "grip"]   # 运动段（夹爪段没有采样）

#     columns = ["t_s", "segment", *(f"q{i + 1}_rad" for i in range(n)), *(f"dq{i + 1}_rad_s" for i in range(n)),
#                "x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"]
#     np.savetxt(OUTPUT_DIR / "samples.csv", data, delimiter=",", fmt="%.5f", header=",".join(columns), comments="")

#     print("=============== 逐段汇总表 =========================================")
#     print(f"{pad('段名', 16)}{pad('到位', 8)}{pad('位置误差 (mm)', 16)}{pad('姿态误差 (°)', 14)}耗时 (s)")
#     with open(OUTPUT_DIR / "segments.csv", "w", encoding="utf-8-sig") as file:   # 汇总表：每段一行
#         file.write("segment,name,kind,t_start_s,t_end_s,arrived,pos_error_mm,rot_error_deg\n")
#         for index, name, kind, start, end, arrived, pos_mm, rot_deg, _ in rows:
#             grip = arrived is None                        # 夹爪段没有到位判断与误差：终端画“—”，CSV 留空
#             verdict, error = ("", "") if grip else (str(int(arrived)), f"{pos_mm:.3f},{rot_deg:.4f}")
#             file.write(f"{index + 1},{name},{kind},{start - t0:.3f},{end - t0:.3f},{verdict},{error}\n")
#             shown = "—" if grip else ("是" if arrived else "否")
#             pos_text = "—" if grip else f"{pos_mm:.2f}"
#             rot_text = "—" if grip else f"{rot_deg:.2f}"
#             print(f"{pad(name, 16)}{pad(shown, 8)}{pad(pos_text, 16)}{pad(rot_text, 14)}{end - start:.1f}")

#     # 图中中文：只用本机已安装的候选字体（避免缺字告警与豆腐块），DejaVu Sans 兜底
#     installed = {font.name for font in font_manager.fontManager.ttflist}
#     plt.rcParams["font.sans-serif"] = [font for font in CJK_FONTS if font in installed] + ["DejaVu Sans"]
#     plt.rcParams["axes.unicode_minus"] = False
#     colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]   # 动作段配色：10 色循环，段序号 n 取第 n 种颜色
#     box = np.array(arm.tcp_limits.workspace_box)          # 工作空间电子围栏 (3, 2)：三行 [下界, 上界]
#     corners = [(x, y, z) for x in box[0] for y in box[1] for z in box[2]]   # 围栏的 8 个顶点

#     def draw_fence(axes, *columns: int, legend: bool = False) -> None:
#         """画工作空间电子围栏的灰线：两维视图画矩形边框，三维视图画长方体的 12 条棱；legend=True 的视图计入图例。"""
#         name = "工作空间电子围栏" if legend else None
#         if len(columns) == 2:
#             low, high = box[list(columns), 0], box[list(columns), 1]   # 该视图横向、纵向的 [下界, 上界]
#             axes.add_patch(plt.Rectangle(low, *(high - low), fill=False, edgecolor="gray", label=name))
#         else:
#             for k, corner in enumerate(corners):          # 只差一个坐标的两个顶点连成一条棱
#                 for other in corners[k + 1:]:
#                     if sum(a != b for a, b in zip(corner, other)) == 1:
#                         axes.plot(*zip(corner, other), color="gray", label=name)
#                         name = None                       # 图例只收一条

#     def draw_path(axes, *columns: int, legend: bool = False) -> None:
#         """按动作段着色画末端轨迹（columns 是该视图用到的坐标轴序号），并用星号标出起点。"""
#         for index, name in motion_rows:
#             path = xyz[seg_ids == index][:, list(columns)]   # 本段采样点的末端位置
#             axes.plot(*path.T, marker=".", markersize=3, color=colors[index % len(colors)],
#                       label=f"{index + 1} {name}" if legend else None)
#         axes.plot(*xyz[0, list(columns)], marker="*", color="k", markersize=12,
#                   label="起点（home）" if legend else None)

#     figure = plt.figure(figsize=(12, 10))                 # 图 1：末端轨迹——前视、侧视、俯视、三维，按动作段着色
#     grid = figure.add_gridspec(2, 2, hspace=0.3)
#     front = figure.add_subplot(grid[0, 0])
#     side = figure.add_subplot(grid[0, 1])
#     top = figure.add_subplot(grid[1, 0])
#     space = figure.add_subplot(grid[1, 1], projection="3d")
#     for axes, columns, labels, title in ((front, (1, 2), ("y (m)", "z (m)"), "前视图（Y-Z）"),
#                                          (side, (0, 2), ("x (m)", "z (m)"), "侧视图（X-Z）"),
#                                          (top, (0, 1), ("x (m)", "y (m)"), "俯视图（X-Y）")):
#         draw_fence(axes, *columns, legend=axes is top)    # 图例只收俯视图的标签，避免重复
#         draw_path(axes, *columns, legend=axes is top)
#         axes.set(xlabel=labels[0], ylabel=labels[1], title=title)
#         axes.set_aspect("equal", adjustable="datalim")    # 等比例坐标：竖直路径在图上仍是直线
#         axes.grid(True)
#     draw_fence(space, 0, 1, 2)
#     draw_path(space, 0, 1, 2)
#     space.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", title="三维视图")
#     space.set_aspect("equal")                             # 三轴等比例
#     figure.legend(loc="lower center", ncol=9)             # 图例排成一行：围栏 + 7 个运动段 + 起点
#     figure.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.08)   # 含三维视图的图不能用 tight_layout
#     figure.savefig(OUTPUT_DIR / "tcp_path.png", dpi=180)

#     figure, axes = plt.subplots(n, 2, figsize=(12.5, 1.8 * n), sharex=True)   # 图 2：各关节的角度与速度，按动作段着色
#     limits = arm.joint_limits_soft_arm
#     for joint in range(n):
#         angle_axes, speed_axes = axes[joint]
#         for index, name in motion_rows:
#             picked = seg_ids == index                     # 本段的采样点
#             color = colors[index % len(colors)]
#             angle_axes.plot(times[picked], q_deg[picked, joint], color=color,
#                             label=f"{index + 1} {name}" if joint == 0 else None)   # 图例只收第 1 关节的标签
#             speed_axes.plot(times[picked], dq_deg[picked, joint], color=color)
#         angle_axes.axhline(np.rad2deg(limits.q_min[joint]), linestyle="--", color="gray",
#                            label="软限位" if joint == 0 else None)   # 软限位
#         angle_axes.axhline(np.rad2deg(limits.q_max[joint]), linestyle="--", color="gray")
#         angle_axes.set_ylabel(f"关节 {joint + 1}\n角度 (°)")
#         speed_axes.set_ylabel("速度 (°/s)")
#     for panel in axes.flat:
#         panel.grid(True)
#         for _, begin, _ in spans:                         # 竖虚线：各段的分界
#             panel.axvline(begin, color="gray", linestyle="--", linewidth=0.8)
#     axes[-1, 0].set_xlabel("时间 (s)")
#     axes[-1, 1].set_xlabel("时间 (s)")
#     figure.legend(loc="lower center", ncol=8)             # 图例排成一行：7 个运动段 + 软限位
#     figure.tight_layout(rect=(0, 0.05, 1, 1))
#     figure.savefig(OUTPUT_DIR / "joint_angles.png", dpi=180)

#     figure, (position_axes, error_axes) = plt.subplots(1, 2, figsize=(12.5, 5.5))   # 图 3：末端位置（左）与到目标的位置误差（右）
#     for axis, label, color in zip(range(3), "xyz", ("black", "tab:pink", "tab:cyan")):   # x、y、z 用段配色里没用到的颜色
#         position_axes.plot(times, xyz[:, axis], label=label, color=color)
#     goals = {index: goal for index, _, _, _, _, _, _, _, goal in rows if goal is not None}   # 各运动段的目标位置
#     for index, name in motion_rows:
#         picked = seg_ids == index                         # 本段的采样点
#         error_axes.plot(times[picked], np.linalg.norm(xyz[picked] - goals[index], axis=1) * 1000.0,
#                         ".-", markersize=3, color=colors[index % len(colors)], label=f"{index + 1} {name}")
#     for index, begin, finish in spans:                    # 竖虚线：各段的分界
#         position_axes.axvline(begin, color="gray", linestyle="--", linewidth=0.8)
#         error_axes.axvline(begin, color="gray", linestyle="--", linewidth=0.8)
#         position_axes.text((begin + finish) / 2, 1.02, str(index + 1), ha="center",   # 顶上的数字 = 段序号
#                            transform=position_axes.get_xaxis_transform())
#     position_axes.set(xlabel="时间 (s)", ylabel="末端位置 (m)")
#     error_axes.set(xlabel="时间 (s)", ylabel="到目标的位置误差 (mm)")
#     position_axes.grid(True)
#     error_axes.grid(True)
#     figure.legend(loc="lower center", ncol=10)            # 图例排成一行：x、y、z + 7 个运动段
#     figure.tight_layout(rect=(0, 0.08, 1, 1))
#     figure.savefig(OUTPUT_DIR / "tcp_position.png", dpi=180)
#     print(f"运行数据与统计图已保存：{OUTPUT_DIR}")

# # ============================================================
# # 八、主流程：① 连接硬件并进入 home 状态 → ② ③ ④（机械臂静止时完成）→ ⑤ 逐段执行 → ⑥ 回零收尾
# # ============================================================
# def main() -> None:
#     """抓取放置全流程：回 home 进入预备状态后做离线判断；任何异常都保持当前姿态，待人工确认后回零。"""
#     args = parse_args()
#     samples = []                                          # 运行采样：每行 = 时刻, 段序号, 关节角, 关节速度, 末端位置, 姿态四元数
#     rows = []                                             # 逐段结果：(段序号, 段名, 类型, 起止时刻, 到位, 位置误差, 姿态误差, 目标位置)

#     with joyArm(args.model) as arm:                       # 退出自动安全收尾（停FSM→失能→断连）

#         # ① 连接硬件并进入 home 状态
#         print("=============== ① 连接硬件并进入 home 状态 ===========================")
#         if arm.connect_arm() is not True or arm.connect_end() is not True:
#             print("arm 或 end 总线连接失败：请检查电源与总线后重试")
#             return
#         if arm.enable_arm() != 1:                         # arm 使能
#             print("机械臂使能失败：请检查本体电机后重试")
#             return
#         if arm.enable_end() != 1:                         # end 使能
#             print("末端使能失败：请检查末端电机后重试")
#             return
#         yes = input("【确认】启动状态机后机械臂自动进入 home，输入 yes 执行，其他输入退出：")
#         if yes.strip() != "yes":
#             print("未确认 yes：不启动，安全退出。")
#             return

#         # 状态机启动：Ctrl+C 都要走 ⑥ 的回零收尾
#         try:
#             arm.start_motion_fsm()                        # 启动 FSM
#             ok = arm.wait_for_motion_state(MotionState.MOTION, timeout=10.0)
#             print(f"wait_for_motion_state(MOTION) = {ok}，当前状态 = {arm.get_current_motion_state().name}")
#             if not ok:
#                 hold_and_confirm_zero("状态机未进入 home 状态，不执行任务。")
#             else:
#                 poses = get_waypoint_poses()              # ② 生成四个路点位姿
#                 joints = None if poses is None else solve_waypoint_joints(arm, poses)   # ③ 逐路点逆解
#                 passed = joints is not None and check_waypoints(arm, poses)   # ④ 逆解预检
#                 if not passed:
#                     hold_and_confirm_zero("离线判断不通过，不执行任务。")
#                 else:
#                     execute_segments(arm, poses, joints, samples, rows)   # ⑤ 逐段执行
#         except KeyboardInterrupt:
#             hold_in_place(arm)                            # 中断时先停在当前位形
#             hold_and_confirm_zero("收到 Ctrl+C，任务已中断。")

#         finish_task(arm, samples, rows)                   # ⑥ 回零收尾

#     if rows and not args.headless:
#         plt.show()                                        # 弹出三张统计图（此时机械臂已断开）


# if __name__ == "__main__":
#     try:
#         main()
#     except KeyboardInterrupt:
#         print("\n收到 Ctrl+C：已安全退出。")
