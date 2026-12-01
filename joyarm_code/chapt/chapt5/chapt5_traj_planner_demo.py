"""
==============================================================================
轨迹规划器调用演示（第五章 §6，需真机）
==============================================================================
【功能概要】
    1. 连接 arm 总线，打印 traj / ctrl 两域已加载的规划器与控制器清单；
        规划器注册名与构造参数（如梯形的 v_max/a）配置在 config/<型号>.yaml 的 robotics.trajectory 段。
    2. main 内全部规划器按“直传类 → 单目标帧类 → 多目标帧类”排列，使用某个规划器时取消对应段的注释运行即可（其余保持注释）。

【原理简介】
    set_target_trajframe 为写目标帧的通用方式，set_target_joint / set_target_cart 为写入单帧目标帧的便捷封装；
    规划器的输出须与控制器的输入匹配；其中，直传规划器无视到达时刻，写帧即透传目标关节角。

【安全须知】
    - 运行前清空机械臂工作半径内的人员与障碍物，全程准备好急停或断电手段
    - 脚本将往复运动，Ctrl+C 随时中断，with 退出时自动安全收尾

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh     # Linux
    # irm https://astral.sh/uv/install.ps1 | iex        # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync

    # 2. 运行本脚本（需连接对应的机械臂）
    uv run python chapt/chapt5/chapt5_traj_planner_demo.py <型号>  # 如：rebot_arm_b601_dm

【预期输出】
    求解器清单 → 确认启动状态机后执行已启用的规划器段 → 回零失能收尾；异常时提示原因并安全退出。
==============================================================================
"""

from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from joyarm_core import joyArm, listArm, MotionState, Pose, TrajFrame


# ============================================================
# 一、命令行解析：必填型号参数，缺参打印用法、列出可用型号并以退出码 1 结束
# ============================================================
def parse_model() -> str:
    """解析必填的命令行型号参数；缺失时打印用法并列出可用型号（listArm），以退出码 1 结束。"""
    if len(sys.argv) != 2:                                # 必须恰好携带 1 个型号参数
        print(f"用法：uv run python chapt/chapt5/chapt5_traj_planner_demo.py <型号>")  # 缺参先打印用法
        listArm()                                         # 顺带列出全部可用型号
        sys.exit(1)                                       # 退出码 1，不进入演示
    return sys.argv[1].strip()                            # 型号名


# ============================================================
# 二、演示全流程：连接与求解器 → 启动状态机 → 规划器运行 → 收尾
# ============================================================
def main() -> None:
    """演示全流程：连接与求解器 → 启动状态机 → 规划器段（注释开关）→ 收尾。"""
    model = parse_model()                                 # 必填型号参数

    with joyArm(model) as arm:                            # with 退出自动安全收尾（停 FSM→失能→断连）

        print("=============== ① 连接与求解器确认 ==================================== ")
        if arm.connect_arm() is not True:                 # 连接 arm 电机总线
            print("arm 连接失败：请检查电源与总线后重试")
            return
        q_home = np.array(arm.home_arm, dtype=float)      # home 位形
        print(f"已连接 {model}（{arm.n_arm} 关节），home = {q_home} rad")
        print(f"traj 求解器：{arm.get_traj_solvers()}（默认激活 {arm.get_activated_traj_solver()}）")
        print(f"ctrl 求解器：{arm.get_ctrl_solvers()}（默认激活 {arm.get_activated_ctrl_solver()}）")
        # 规划器的注册名与构造参数（如梯形的 v_max/a）配置在 config/<型号>.yaml 的 robotics.trajectory 段。
        q_goal = q_home.copy()                            # 目标位形：关节 2 小幅偏移
        q_goal[1] -= 0.2
        q_mid = q_home.copy()                             # 中途路点：关节 2 半小幅偏移
        q_mid[1] -= 0.1

        print("=============== ② 启动运动状态机 start_motion_fsm ==================== ")
        yes = input("【确认】启动 FSM 将自动回 home 并执行已启用的规划器代码段落，输入 yes 执行，其他输入退出：").strip() == "yes"
        if not yes:
            print("未确认 yes：不启动 FSM，安全退出。")
            return
        arm.start_motion_fsm()                            # 非阻塞启动
        ok = arm.wait_for_motion_state(MotionState.MOTION, timeout=5.0)  # 等 DISABLE→HOME→MOTION
        print(f"wait_for_motion_state(MOTION) = {ok}（{'已到达' if ok else '超时'}），当前状态 = {arm.get_current_motion_state().name}")
        if not ok:
            print("FSM 未进入 MOTION：执行 stop_motion_fsm 结束并退出")
            arm.stop_motion_fsm()                         # 阻塞回零失能
            return
        print(f"set_ctrl_solver('joint_position_direct_controller') → {arm.set_ctrl_solver('joint_position_direct_controller')}")  # 设置配套的控制器


        # ========================= 直传类（关节 → cart）：写帧即达、无时间律 =========================

        # print("=============== ③ 直传 single_joint_direct（单帧关节） ================ ")
        # arm.set_traj_solver("single_joint_direct_traj_planner")   # 切换规划器
        # arm.set_target_joint(time.time() + 2.0, q_goal)
        # while not arm.is_in_q_arm(q_goal):    # 等待运动到位
        #     time.sleep(0.1)
        # print(f"目标关节角：{np.round(q_goal, 3)} rad，当前关节角：{np.round(arm.joint_state_arm.q, 3)} rad")
        # arm.set_target_joint(time.time() + 2.0, q_home)
        # while not arm.is_in_q_arm(q_home):    # 等待运动到位
        #     time.sleep(0.1)

        # print("=============== ④ 直传 single_cart_direct（单帧位姿） ===============")
        # arm.set_ctrl_solver("cart_pose_direct_controller")        # 切换控制器
        # arm.set_traj_solver("single_cart_direct_traj_planner")    # 切换规划器
        # pose_now = arm.solve_fkine()
        # pose_goal = Pose(position=pose_now.position + np.array([0.05, 0.0, 0.0]),
        #                  orientation=pose_now.orientation)
        # arm.set_target_cart(time.time() + 2.0, pose_goal)
        # while not arm.is_in_pose_arm(pose_goal):    # 等待运动到位
        #     time.sleep(0.1)
        # print(f"目标位置：{np.round(pose_goal.position, 3)} m，当前位置：{np.round(arm.solve_fkine().position, 3)} m")
        # arm.set_target_cart(time.time() + 2.0, pose_now)
        # while not arm.is_in_pose_arm(pose_now):    # 等待运动到位
        #     time.sleep(0.1)

        # ========================= 单目标帧类（关节 → cart）：单帧目标，按时间律执行 =========================

        # print("=============== ⑤ 2.1 三次多项式 single_joint_cubic（单帧关节，最常用） ======")
        # arm.set_traj_solver("single_joint_cubic_traj_planner")    # 切换规划器
        # arm.set_target_joint(time.time() + 1.0, q_goal)
        # while not arm.is_in_q_arm(q_goal):    # 等待运动到位
        #     time.sleep(0.1)
        # print(f"目标关节角：{np.round(q_goal, 3)} rad，当前关节角：{np.round(arm.joint_state_arm.q, 3)} rad")
        # arm.set_target_joint(time.time() + 1.0, q_home)
        # while not arm.is_in_q_arm(q_home):    # 等待运动到位
        #     time.sleep(0.1)

        # print("=============== ⑥ 2.3 梯形速度 single_joint_trapezoid（单帧关节） ==========")
        # arm.set_traj_solver("single_joint_trapezoid_traj_planner") # 切换规划器
        # arm.set_target_joint(time.time() + 1.0, q_goal)
        # while not arm.is_in_q_arm(q_goal):    # 等待运动到位
        #     time.sleep(0.1)
        # print(f"目标关节角：{np.round(q_goal, 3)} rad，当前关节角：{np.round(arm.joint_state_arm.q, 3)} rad")
        # arm.set_target_joint(time.time() + 1.0, q_home)
        # while not arm.is_in_q_arm(q_home):    # 等待运动到位
        #     time.sleep(0.1)

        # print("=============== ⑦ 2.2 五次多项式 single_joint_quintic（单帧关节） ==========")
        # arm.set_traj_solver("single_joint_quintic_traj_planner")   # 切换规划器
        # arm.set_target_joint(time.time() + 1.5, q_goal)
        # while not arm.is_in_q_arm(q_goal):    # 等待运动到位
        #     time.sleep(0.1)
        # print(f"目标关节角：{np.round(q_goal, 3)} rad，当前关节角：{np.round(arm.joint_state_arm.q, 3)} rad")
        # arm.set_target_joint(time.time() + 1.5, q_home)
        # while not arm.is_in_q_arm(q_home):    # 等待运动到位
        #     time.sleep(0.1)

        # print("=============== ⑧ 4.1 位姿 IK 三次 single_cart_ik_cubic（单帧笛卡尔） ========")
        # arm.set_traj_solver("single_cart_ik_cubic_traj_planner")   # 切换规划器
        # pose_now = arm.solve_fkine()
        # pose_goal = Pose(position=pose_now.position + np.array([0.05, 0.0, 0.0]),
        #                  orientation=pose_now.orientation)
        # arm.set_target_cart(time.time() + 1.0, pose_goal)
        # while not arm.is_in_pose_arm(pose_goal):    # 等待运动到位
        #     time.sleep(0.1)
        # print(f"目标位置：{np.round(pose_goal.position, 3)} m，当前位置：{np.round(arm.solve_fkine().position, 3)} m")
        # arm.set_target_cart(time.time() + 1.0, pose_now)
        # while not arm.is_in_pose_arm(pose_now):    # 等待运动到位
        #     time.sleep(0.1)

        # print("=============== ⑨ 4.2/4.3 位置直线 + 姿态球面插值 single_cart_line_slerp ======")
        # arm.set_ctrl_solver("cart_pose_direct_controller")         # 切换控制器
        # arm.set_traj_solver("single_cart_line_slerp_traj_planner") # 切换规划器
        # pose_now = arm.solve_fkine()
        # pose_goal = Pose(position=pose_now.position + np.array([-0.1, 0.0, 0.05]),
        #                  orientation=pose_now.orientation)
        # arm.set_target_cart(time.time() + 2.0, pose_goal)
        # while not arm.is_in_pose_arm(pose_goal):    # 等待运动到位
        #     time.sleep(0.1)
        # print(f"目标位置：{np.round(pose_goal.position, 3)} m，当前位置：{np.round(arm.solve_fkine().position, 3)} m")
        # arm.set_target_cart(time.time() + 2.0, pose_now)
        # while not arm.is_in_pose_arm(pose_now):    # 等待运动到位
        #     time.sleep(0.1)

        # ========================= 多目标帧类（关节 → cart）：帧序列多路点，逐段经过 ========================

        # print("=============== ⑩ 3.1 速度启发式拼接 multi_joint_cubic_heuristic（多路点关节）====")
        # arm.set_traj_solver("multi_joint_cubic_heuristic_traj_planner") # 切换规划器
        # t0 = time.time()
        # frames = [TrajFrame(time=t0 + 1.0, q=q_goal),
        #           TrajFrame(time=t0 + 2.0, q=q_home)]
        # arm.set_target_trajframe(frames)
        # while not arm.is_in_q_arm(frames[0].q):     # 等待到达第一路点
        #     time.sleep(0.1)
        # while not arm.is_in_q_arm(frames[-1].q):    # 等待走完全程到末路点
        #     time.sleep(0.1)
        # print(f"末路点关节角：{np.round(frames[-1].q, 3)} rad，当前关节角：{np.round(arm.joint_state_arm.q, 3)} rad")

        # print("=============== ⑪ 3.2 加速度平滑拼接 multi_joint_smooth_poly（多路点关节）=======")
        # arm.set_traj_solver("multi_joint_smooth_poly_traj_planner") # 切换规划器
        # q_a = q_home.copy()
        # q_a[1] -= 0.2
        # q_b = q_home.copy()
        # q_b[1] -= 0.1
        # t0 = time.time()
        # frames = [TrajFrame(time=t0 + 1.5, q=q_a),
        #           TrajFrame(time=t0 + 2.5, q=q_b),
        #           TrajFrame(time=t0 + 4.0, q=q_home)]
        # arm.set_target_trajframe(frames)
        # while not arm.is_in_q_arm(frames[0].q):     # 等待到达第一路点
        #     time.sleep(0.1)
        # while not arm.is_in_q_arm(frames[-1].q):    # 等待走完全程到末路点
        #     time.sleep(0.1)
        # print(f"末路点关节角：{np.round(frames[-1].q, 3)} rad，当前关节角：{np.round(arm.joint_state_arm.q, 3)} rad")

        # print("=============== ⑫ 3.3 抛物线过渡拼接 multi_joint_trapezoid（多路点关节）========= ")
        # arm.set_traj_solver("multi_joint_trapezoid_traj_planner")   # 切换规划器
        # t0 = time.time()
        # frames = [TrajFrame(time=t0 + 1.0, q=q_mid),
        #           TrajFrame(time=t0 + 2.0, q=q_home)]
        # arm.set_target_trajframe(frames)
        # while not arm.is_in_q_arm(frames[0].q):     # 等待到达第一路点
        #     time.sleep(0.1)
        # while not arm.is_in_q_arm(frames[-1].q):    # 等待走完全程到末路点
        #     time.sleep(0.1)
        # print(f"末路点关节角：{np.round(frames[-1].q, 3)} rad，当前关节角：{np.round(arm.joint_state_arm.q, 3)} rad")

        # print("=============== ⑬ 5.1 位姿 IK 启发式拼接 multi_cart_ik_heuristic（多路点笛卡尔）===== ")
        # arm.set_traj_solver("multi_cart_ik_heuristic_traj_planner") # 切换规划器
        # pose_now = arm.solve_fkine()
        # t0 = time.time()
        # frames = [TrajFrame(time=t0 + 2.0,
        #                     pose=Pose(position=pose_now.position + np.array([0.1, 0.0, 0.0]),
        #                               orientation=pose_now.orientation)),
        #           TrajFrame(time=t0 + 4.0, pose=pose_now)]
        # arm.set_target_trajframe(frames)
        # while not arm.is_in_pose_arm(frames[0].pose):     # 等待到达第一路点
        #     time.sleep(0.1)
        # while not arm.is_in_pose_arm(frames[-1].pose):    # 等待走完全程到末路点
        #     time.sleep(0.1)
        # print(f"末路点位置：{np.round(frames[-1].pose.position, 3)} m，当前位置：{np.round(arm.solve_fkine().position, 3)} m")

        # print("=============== ⑭ 5.2 位置折线 + 姿态球面插值 multi_cart_polyline（末端参考）=======")
        # arm.set_ctrl_solver("cart_pose_direct_controller")         # 切换控制器
        # arm.set_traj_solver("multi_cart_polyline_traj_planner")    # 切换规划器
        # pose_now = arm.solve_fkine()
        # t0 = time.time()
        # frames = [TrajFrame(time=t0 + 1.5,
        #                     pose=Pose(position=pose_now.position + np.array([0.05, 0.0, 0.0]),
        #                               orientation=pose_now.orientation)),
        #           TrajFrame(time=t0 + 3.0,
        #                     pose=Pose(position=pose_now.position + np.array([0.05, 0.0, -0.05]),
        #                               orientation=pose_now.orientation)),
        #           TrajFrame(time=t0 + 4.5, pose=pose_now)]
        # arm.set_target_trajframe(frames)
        # while not arm.is_in_pose_arm(frames[0].pose):     # 等待到达第一路点
        #     time.sleep(0.1)
        # while not arm.is_in_pose_arm(frames[-1].pose):    # 等待走完全程到末路点
        #     time.sleep(0.1)
        # print(f"末路点位置：{np.round(frames[-1].pose.position, 3)} m，当前位置：{np.round(arm.solve_fkine().position, 3)} m")

        # print("=============== ⑮ 5.3 位置圆弧 + 姿态球面插值 multi_cart_arc_slerp（末端参考）========")
        # arm.set_ctrl_solver("cart_pose_direct_controller")         # 切换控制器
        # arm.set_traj_solver("multi_cart_arc_slerp_traj_planner")   # 切换规划器
        # pose_now = arm.solve_fkine()
        # t0 = time.time()
        # frames = [TrajFrame(time=t0 + 2.0,
        #                     pose=Pose(position=pose_now.position + np.array([0.10, 0.0, 0.0]),
        #                               orientation=pose_now.orientation)),
        #           TrajFrame(time=t0 + 4.0,
        #                     pose=Pose(position=pose_now.position + np.array([0.05, 0.05, 0.0]),
        #                               orientation=pose_now.orientation)),
        #           TrajFrame(time=t0 + 6.0, pose=pose_now)]
        # arm.set_target_trajframe(frames)
        # while not arm.is_in_pose_arm(frames[0].pose):     # 等待到达第一路点
        #     time.sleep(0.1)
        # while not arm.is_in_pose_arm(frames[-1].pose):    # 等待走完全程到末路点
        #     time.sleep(0.1)
        # print(f"末路点位置：{np.round(frames[-1].pose.position, 3)} m，当前位置：{np.round(arm.solve_fkine().position, 3)} m")

        # print("=============== ⑯ 状态机收尾 stop_motion_fsm ======================= ")
        # arm.stop_motion_fsm()                             # 回零失能，自动断开连接
        # print("=============== 完成：机械臂已回零失能，自动断开连接。 ======")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:                             # Ctrl+C
        print("\n检测到 Ctrl+C：已安全退出。")
