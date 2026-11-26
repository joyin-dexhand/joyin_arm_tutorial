"""
==============================================================================
轨迹规划器全量调用演示（第五章 §6 ，需真机）
==============================================================================
【功能概要】
    1. 连接 arm 总线，打印 traj / ctrl 两域已加载的求解器；
    2. 直接采样演示 3 个输出末端参考的规划器（4.2/4.3 位置直线 + 姿态球面插值、
       5.2 位置折线、5.3 位置圆弧）：经注册表 REGISTRY 直接构造，plan + sample
       打印轨迹中点与终点的位置与线速度，无需启动状态机；
    3. 启动运动状态机进入 MOTION，逐个调用直传与其余 8 个输出关节参考的规划器
       （2.1 三次、2.2 五次、2.3 梯形、3.1 速度启发式拼接、3.2 加速度平滑拼接、
       3.3 抛物线过渡拼接、4.1 位姿 IK 三次、5.1 位姿 IK + 速度启发式拼接），
       每段切换规划器、写目标帧后等待执行完毕；
    4. stop_motion_fsm 回零失能收尾，with 退出自动断开连接。

【原理简介】
    写目标帧共三种入口：set_target_joint / set_target_cart 为单帧便捷封装，
    set_target_trajframe 为通用通道（TrajFrame 单帧或帧序列，帧序列即多路点目标，
    各帧 time 为绝对到达时刻且严格递增）；
    规划器的输出须与控制器的输入匹配：输出关节参考的规划器配关节位置控制器即可实机执行；
    输出末端参考的三个规划器（4.2/4.3、5.2、5.3）当前无对应控制器消费，
    故离线直接采样展示其规划结果；
    直传规划器无视到达时刻，写帧即透传目标关节角。

【安全须知】
    - 运行前清空机械臂工作半径内的人员与障碍物，全程准备好急停或断电手段
    - 脚本将小幅往复运动（关节 2 约 ±0.3 rad、末端约 ±0.05 m），确认范围内无易碰物品
    - Ctrl+C 随时中断，with 退出自动安全收尾

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh     # Linux
    # irm https://astral.sh/uv/install.ps1 | iex        # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync

    # 2. 运行本脚本（需连接对应的机械臂）
    uv run python chapt/chapt5/chapt5_traj_planner_demo.py <型号>  # 如：rebot_arm_b601_dm

【预期输出】
    求解器清单 → 三段直接采样（各打印中点与终点的位置与线速度）→ 确认启动状态机后
    十段小幅运动逐段打印 → 回零失能收尾；异常时提示原因并安全退出。
==============================================================================
"""

from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from joyarm_core import joyArm, listArm, MotionState, Pose, TrajFrame
from joyarm_core.robotics.trajectory import REGISTRY


# ============================================================
# 一、命令行解析：必填型号参数，缺参打印用法、列出可用型号并以退出码 1 结束
# ============================================================
def parse_model() -> str:
    """解析必填的命令行型号参数；缺失时打印用法并列出可用型号（listArm），以退出码 1 结束。"""
    if len(sys.argv) != 2:                                # 必须恰好携带 1 个型号参数
        print(f"用法：uv run python chapt/chapt5/chapt5_traj_planner_demo.py <型号>")  # 缺参：先打印用法
        listArm()                                         # 顺带列出全部可用型号
        sys.exit(1)                                       # 退出码 1，不进入演示
    return sys.argv[1].strip()                            # 型号名


# ============================================================
# 二、打印格式化助手：数组定宽显示
# ============================================================
def fmt_arr(arr) -> str:
    """一维数值数组转逐元素带符号 3 位小数串；None 显示「—」。"""
    return "—" if arr is None else " ".join(f"{x:+.3f}" for x in np.asarray(arr, dtype=float))


# ============================================================
# 三、规划器切换助手：切换并打印结果（真机段每段调用一次）
# ============================================================
def switch_traj(arm, name: str) -> bool:
    """切换 traj 域激活规划器并打印结果；失败（名称不在已加载成员中，或试规划失败）返回 False。"""
    ret = arm.set_traj_solver(name)
    print(f"set_traj_solver('{name}') → {ret}")
    return ret


# ============================================================
# 四、演示全流程：连接与求解器 → 直接采样三段 → 状态机十段真机运动 → 收尾
# ============================================================
def main() -> None:
    """演示全流程：连接与求解器 → 直接采样三段 → 状态机十段真机运动 → 收尾。"""
    model = parse_model()                                 # 必填型号参数

    with joyArm(model) as arm:                            # with 退出自动安全收尾（停 FSM→失能→断连）

        print("=============== ① 连接与求解器确认 ==================================== ")
        if arm.connect_arm() is not True:                 # 连接 arm 总线
            print("arm 连接失败：请检查电源与总线后重试")
            return
        q_home = np.array(arm.home_arm, dtype=float)      # home 位形
        print(f"已连接 {model}（{arm.n_arm} 关节），home = {fmt_arr(q_home)} rad")
        print(f"traj 求解器：{arm.get_traj_solvers()}（默认激活 {arm.get_activated_traj_solver()}）")
        print(f"ctrl 求解器：{arm.get_ctrl_solvers()}（默认激活 {arm.get_activated_ctrl_solver()}）")

        print("=============== ② 直接采样：4.2/4.3 位置直线 + 姿态球面插值 ========= ")
        pose_cur = arm.solve_fkine()                      # 当前末端位姿（直接采样演示的公共起点）
        t0 = time.time()
        planner = REGISTRY["single_cart_line_slerp_traj_planner"]()    # 无参构造
        target = TrajFrame(time=t0 + 5.0,
                           pose=Pose(position=pose_cur.position + np.array([-0.05, 0.0, 0.0]),
                                     orientation=pose_cur.orientation))
        print(f"plan → {planner.plan(arm, target)}")
        for ts in (2.5, 5.0):                             # 采样中点与终点
            fr = planner.sample(t0 + ts)
            print(f"t+{ts:.1f}s 位置 {fmt_arr(fr.pose.position)} m，"
                  f"线速度模 {np.linalg.norm(fr.twist.linear):.3f} m/s")

        print("=============== ③ 直接采样：5.2 位置折线 + 姿态球面插值 ============= ")
        t0 = time.time()
        planner = REGISTRY["multi_cart_polyline_traj_planner"]()
        frames = [TrajFrame(time=t0 + 4.0,
                            pose=Pose(position=pose_cur.position + np.array([0.04, 0.0, 0.0]),
                                      orientation=pose_cur.orientation)),
                  TrajFrame(time=t0 + 8.0,
                            pose=Pose(position=pose_cur.position + np.array([0.04, 0.04, 0.0]),
                                      orientation=pose_cur.orientation))]
        print(f"plan → {planner.plan(arm, frames)}")
        for ts in (2.0, 8.0):                             # 采样首段中点与折线终点
            fr = planner.sample(t0 + ts)
            print(f"t+{ts:.1f}s 位置 {fmt_arr(fr.pose.position)} m，"
                  f"线速度模 {np.linalg.norm(fr.twist.linear):.3f} m/s")

        print("=============== ④ 直接采样：5.3 位置圆弧 + 姿态球面插值 ============= ")
        t0 = time.time()
        planner = REGISTRY["multi_cart_arc_slerp_traj_planner"]()
        frames = [TrajFrame(time=t0 + 4.0,
                            pose=Pose(position=pose_cur.position + np.array([0.05, 0.0, 0.0]),
                                      orientation=pose_cur.orientation)),
                  TrajFrame(time=t0 + 6.0,
                            pose=Pose(position=pose_cur.position + np.array([0.05, 0.05, 0.0]),
                                      orientation=pose_cur.orientation)),
                  TrajFrame(time=t0 + 8.0,
                            pose=Pose(position=pose_cur.position + np.array([0.0, 0.05, 0.0]),
                                      orientation=pose_cur.orientation))]
        print(f"plan → {planner.plan(arm, frames)}")      # 三点定圆：中间点只定圆不计时
        for ts in (2.0, 8.0):                             # 采样直线过渡段中点与圆弧终点
            fr = planner.sample(t0 + ts)
            print(f"t+{ts:.1f}s 位置 {fmt_arr(fr.pose.position)} m，"
                  f"线速度模 {np.linalg.norm(fr.twist.linear):.3f} m/s")

        print("=============== ⑤ 启动运动状态机 start_motion_fsm ================== ")
        yes = input("【确认】启动 FSM 将自动回 home 并开始十段小幅运动，输入 yes 执行，其他输入退出：").strip() == "yes"
        if not yes:
            print("未确认 yes：不启动 FSM，安全退出。")
            return
        try:
            arm.start_motion_fsm()                        # 非阻塞启动（条件不满足抛 RuntimeError）
        except RuntimeError as err:
            print(f"start_motion_fsm 拒绝启动：{err}")
            return
        ok = arm.wait_for_motion_state(MotionState.MOTION, timeout=10.0)  # 等待自动迁移 DISABLE→HOME→MOTION
        print(f"wait_for_motion_state(MOTION) = {ok}（{'已到达' if ok else '超时'}），"
              f"当前态 = {arm.get_current_motion_state().name}")
        if not ok:
            print("FSM 未进入 MOTION：执行 stop_motion_fsm 收尾退出")
            arm.stop_motion_fsm()                         # 阻塞回零失能
            return
        print(f"set_ctrl_solver('joint_position_direct_controller') → "
              f"{arm.set_ctrl_solver('joint_position_direct_controller')}")  # 消费轨迹帧的 q 参考

        q_goal = q_home.copy()                            # 目标位形：关节 2 小幅偏移
        q_goal[1] -= 0.3
        q_mid = q_home.copy()                              # 中途路点：关节 2 半幅偏移
        q_mid[1] -= 0.15

        print("=============== ⑥ 直传 single_joint_direct ========================== ")
        if switch_traj(arm, "single_joint_direct_traj_planner"):
            arm.set_target_joint(time.time() + 1.0, q_goal)  # 直传无视到达时刻：写帧即透传目标关节角
            time.sleep(3.0)
            arm.set_target_joint(time.time() + 1.0, q_home)
            time.sleep(3.0)

        print("=============== ⑦ 2.1 三次多项式 single_joint_cubic ================= ")
        if switch_traj(arm, "single_joint_cubic_traj_planner"):
            arm.set_target_joint(time.time() + 5.0, q_goal)  # 单帧关节目标（dq/ddq/tau 可选）
            time.sleep(7.0)

        print("=============== ⑧ 2.2 五次多项式 single_joint_quintic ================ ")
        if switch_traj(arm, "single_joint_quintic_traj_planner"):
            arm.set_target_joint(time.time() + 5.0, q_home)
            time.sleep(7.0)

        print("=============== ⑨ 2.3 梯形速度 single_joint_trapezoid ================ ")
        if switch_traj(arm, "single_joint_trapezoid_traj_planner"):
            arm.set_target_joint(time.time() + 5.0, q_goal)  # v_max/a 取 config 逐关节演示值
            time.sleep(7.0)

        print("=============== ⑩ 3.1 速度启发式拼接 multi_joint_cubic_heuristic ====== ")
        if switch_traj(arm, "multi_joint_cubic_heuristic_traj_planner"):
            t0 = time.time()
            frames = [TrajFrame(time=t0 + 4.0, q=q_mid),
                      TrajFrame(time=t0 + 8.0, q=q_home)]     # 帧序列：先到路点、再回 home
            arm.set_target_trajframe(frames)                  # 通用通道（便捷封装不支持多帧）
            print(f"读回目标帧：{arm.get_target_trajframe()}")
            time.sleep(10.0)

        print("=============== ⑪ 3.2 加速度平滑拼接 multi_joint_smooth_poly ========== ")
        if switch_traj(arm, "multi_joint_smooth_poly_traj_planner"):
            q_a = q_home.copy()                               # 三路点（该方法须 N≥3）
            q_a[1] -= 0.3
            q_b = q_home.copy()
            q_b[1] -= 0.1
            t0 = time.time()
            frames = [TrajFrame(time=t0 + 4.0, q=q_a),
                      TrajFrame(time=t0 + 7.0, q=q_b),
                      TrajFrame(time=t0 + 10.0, q=q_home)]
            arm.set_target_trajframe(frames)
            time.sleep(12.0)

        print("=============== ⑫ 3.3 抛物线过渡拼接 multi_joint_trapezoid ============ ")
        if switch_traj(arm, "multi_joint_trapezoid_traj_planner"):
            t0 = time.time()
            frames = [TrajFrame(time=t0 + 4.0, q=q_mid),
                      TrajFrame(time=t0 + 8.0, q=q_home)]
            arm.set_target_trajframe(frames)
            time.sleep(10.0)

        print("=============== ⑬ 4.1 位姿 IK 三次 single_cart_ik_cubic =============== ")
        if switch_traj(arm, "single_cart_ik_cubic_traj_planner"):
            pose_cur = arm.solve_fkine()                   # 正运动学：当前末端位姿
            pose_goal = Pose(position=pose_cur.position + np.array([-0.04, 0.0, -0.04]),
                             orientation=pose_cur.orientation)
            arm.set_target_cart(time.time() + 5.0, pose_goal)  # 单帧笛卡尔目标（内部先 IK 再关节三次）
            time.sleep(7.0)

        print("=============== ⑭ 5.1 位姿 IK 拼接 multi_cart_ik_heuristic ============ ")
        if switch_traj(arm, "multi_cart_ik_heuristic_traj_planner"):
            pose_cur = arm.solve_fkine()
            t0 = time.time()
            frames = [TrajFrame(time=t0 + 4.0,
                                pose=Pose(position=pose_cur.position + np.array([0.04, 0.0, 0.0]),
                                          orientation=pose_cur.orientation)),
                      TrajFrame(time=t0 + 8.0, pose=pose_cur)]
            arm.set_target_trajframe(frames)               # 笛卡尔帧序列：逐路点 IK 后拼接
            time.sleep(10.0)

        print("=============== ⑮ 状态机收尾 stop_motion_fsm ========================= ")
        arm.stop_motion_fsm()                              # 回零失能；with 退出自动断开连接
        print("=============== 完成：机械臂已回零失能，with 退出将自动断开连接。 ====== ")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:                             # Ctrl+C
        print("\n检测到 Ctrl+C：已安全退出。")
