"""
==============================================================================
"心形"轨迹规划真机演示（第五章 §7 本章实践，需真机）
==============================================================================
【功能概要】
    1. 连接机械臂，切换至心形规划器（cart_heart_traj_planner）与笛卡尔末端直传控制器（cart_pose_direct_controller）；
    2. 循环发送心形绘制平面中心点位姿，实现重复图形绘制：首次会走完整的三段轨迹——当前位姿“直线+SLERP”到心形起点、静止停顿（默认 1 s）、绘制心形（默认 10 s）；
       此后末端停在起点，重发同一中心点目标（当前位姿=起点位姿）时跳过直线与停顿、直接重画一次心形，按 Ctrl+C 可随时结束循环。

【原理简介】
    心形边长（size）、单圈周期（period）、起点停顿时长（pause_time）配置在config/<型号>.yaml 的 robotics.trajectory 段；
    平面中心点位姿与到达时刻通过 arm.set_target_cart(t, POSE_CENTER) 传入。规划器逐拍输出末端位姿，cart_pose_direct_controller 逐拍逆解驱动真机。

【安全须知】
    - 运行前清空机械臂工作半径内的人员与障碍物，全程准备好急停或断电手段
    - 确认心形中心点与边长在工作空间内；程序无限循环绘制，按 Ctrl+C 阻塞回零收尾

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh     # Linux
    # irm https://astral.sh/uv/install.ps1 | iex        # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync

    # 2. 运行本脚本（需连接对应的机械臂）
    uv run python chapt/chapt5/chapt5_heart_demo.py <型号>  # 如：rebot_arm_b601_dm

【预期输出】
    连接与求解器确认 → 确认启动状态机 → 首次直线到起点、停顿后绘制一圈心形 → 循环重发目标直接重画 → Ctrl+C 回零失能收尾。
==============================================================================
"""

from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from joyarm_core import joyArm, listArm, MotionState, Pose

# ======================== 可调参数 ========================
MOVE_TO_START_TIME = 3.0                                 # 当前位姿运动到心形起点的耗时（s）
# 心形平面中心点位姿：位置 (m) + 单位四元数 wxyz
POSE_CENTER = Pose(position=np.array([0.35, 0.0, 0.35]), orientation=np.array([1.0, 0.0, 0.0, 0.0]))
HEART_PAUSE_TIME = 1.0                                   # 与 yaml 中 pause_time 一致（仅用于等待总时长估算，s）
HEART_PERIOD = 10.0                                      # 与 yaml 中 period 一致（仅用于等待总时长估算，s）


# ============================================================
# 一、命令行解析：必填型号参数，缺参打印用法、列出可用型号并以退出码 1 结束
# ============================================================
def parse_model() -> str:
    """解析必填的命令行型号参数；缺失时打印用法并列出可用型号（listArm），以退出码 1 结束。"""
    if len(sys.argv) != 2:
        print("用法：uv run python chapt/chapt5/chapt5_heart_demo.py <型号>")
        listArm()
        sys.exit(1)
    return sys.argv[1].strip()


# ============================================================
# 二、演示全流程：连接 → 启动状态机 → 切换规划器与控制器 → 循环绘制心形
# ============================================================
def main() -> None:
    """真机绘制心形轨迹全流程。"""
    model = parse_model()

    with joyArm(model) as arm:                           # with 退出自动安全收尾（停 FSM→失能→断连）
        try:                                             # Ctrl+C
            print("=============== ① 连接与求解器确认 ==================================== ")
            if arm.connect_arm() is not True:
                print("arm 连接失败：请检查电源与总线后重试")
                return
            print(f"已连接 {model}（{arm.n_arm} 关节）")
            print(f"traj 求解器：{arm.get_traj_solvers()}")
            print(f"ctrl 求解器：{arm.get_ctrl_solvers()}")

            print("=============== ② 启动运动状态机 start_motion_fsm ==================== ")
            yes = input("【确认】启动 FSM 将自动回 home 并执行心形轨迹绘制，输入 yes 执行，其他输入退出：").strip() == "yes"
            if not yes:
                print("未确认 yes：不启动 FSM，安全退出。")
                return
            arm.start_motion_fsm()
            ok = arm.wait_for_motion_state(MotionState.MOTION, timeout=5.0)
            print(f"wait_for_motion_state(MOTION) = {ok}，当前状态 = {arm.get_current_motion_state().name}")
            if not ok:
                print("FSM 未进入 MOTION：执行 stop_motion_fsm 结束并退出")
                arm.stop_motion_fsm()
                return

            print("=============== ③ 切换心形规划器与笛卡尔直传控制器 =================== ")
            ok_ctrl = arm.set_ctrl_solver("cart_pose_direct_controller")
            ok_traj = arm.set_traj_solver("cart_heart_traj_planner")
            print(f"set_ctrl_solver('cart_pose_direct_controller') → {ok_ctrl}")
            print(f"set_traj_solver('cart_heart_traj_planner')     → {ok_traj}")
            if not (ok_ctrl and ok_traj):
                print("控制器或规划器切换失败：请检查 config/<型号>.yaml 配置后重试")
                arm.stop_motion_fsm()
                return

            print("=============== ④ 循环下发中心点目标，重复绘制心形 ==================== ")
            print(f"心形平面中心点：pos = {np.round(POSE_CENTER.position, 3)} m，quat = {np.round(POSE_CENTER.orientation, 3)}")

            draw_count = 0
            while True:                                   # 循环下发目标：重复绘制心形，Ctrl+C 退出
                draw_count += 1
                first = draw_count == 1                   # 首次走完整三阶段，此后已在起点直接重画
                total_time = (MOVE_TO_START_TIME + HEART_PAUSE_TIME + HEART_PERIOD) if first else HEART_PERIOD
                t_start = time.time()
                arm.set_target_cart(t_start + MOVE_TO_START_TIME, POSE_CENTER)
                print(f"--- 第 {draw_count} 次绘制开始（{'直线到起点 + 停顿 + 画心' if first else '已在起点，直接画心'}，预计 {total_time:.1f} s）---")
                while time.time() - t_start < total_time + 0.5:
                    elapsed = time.time() - t_start
                    pos_now = arm.solve_fkine().position
                    print(f"  t = {elapsed:5.1f} s | 末端位置 = {np.round(pos_now, 3)} m")
                    time.sleep(1.0)
                print(f"--- 第 {draw_count} 次绘制完成，末端停在心形起点 ---")
        except KeyboardInterrupt:
            print("\n收到 Ctrl+C：回零收尾（等待回零完成）。")

        print("=============== ⑤ 停止状态机并回零收尾 ============================ ")
        if arm.is_connected_arm is True:
            try:
                arm.stop_motion_fsm()                     # 阻塞含回零等待：经 HOME 中转到位后失能
            except KeyboardInterrupt:                     # 回零期间再按 Ctrl+C
                print("\n回零期间再次收到 Ctrl+C：跳过等待直接收尾。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C：已安全退出。")
