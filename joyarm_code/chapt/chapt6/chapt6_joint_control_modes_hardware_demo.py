"""
==============================================================================
关节空间三种控制方式调用演示（第六章 §3.3，需真机）
==============================================================================
【功能概要】
    1. 连接 arm 总线，读取当前位置并构造关节 1 小幅运动参考；
    2. main 内依次给出 POSITION、VELOCITY、MIT 三段完整代码；
    3. 使用某种控制方式时，取消对应整段的注释运行即可，其余保持注释。

【原理简介】
    三段代码使用相同的半余弦参考。POSITION 逐拍发送 q_ref；VELOCITY
    逐拍发送 dq_ref；MIT 同时发送 q_ref 和 dq_ref，并使用 kp、kd 形成
    位置速度闭环。纯速度模式没有绝对位置约束，结束前必须发送零速。

【安全须知】
    - 运行前清空机械臂工作范围，确认急停可用；
    - 默认只让关节 1 在 3 s 内平滑移动 +2°；
    - 一次只取消一个实验段的注释，Ctrl+C 或 with 退出会自动失能并断开。

【环境与运行】
    cd <仓库路径>/joyarm_code && uv sync
    uv run python chapt/chapt6/chapt6_joint_control_modes_hardware_demo.py <型号>
    # 例如：rebot_arm_b601_dm

【预期输出】
    连接与状态确认 → 执行已取消注释的控制段 → 打印目标与实测位置 → 失能退出。
==============================================================================
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from joyarm_core import ControlMode, joyArm, listArm


def parse_args() -> argparse.Namespace:
    """解析型号、运动关节、角度和持续时间。"""
    parser = argparse.ArgumentParser(description="第六章关节空间三种控制方式演示")
    parser.add_argument("model", nargs="?", help="机械臂型号，如 rebot_arm_b601_dm")
    parser.add_argument("--joint", type=int, default=1, help="运动关节序号，默认 1")
    parser.add_argument("--angle-deg", type=float, default=2.0, help="相对运动角度，默认 +2°")
    parser.add_argument("--duration", type=float, default=3.0, help="运动时间，默认 3 s")
    args = parser.parse_args()
    if args.model is None:
        parser.print_usage()
        listArm()
        sys.exit(1)
    if not np.isfinite(args.angle_deg) or args.angle_deg == 0.0:
        parser.error("--angle-deg 必须是非零有限数")
    if not np.isfinite(args.duration) or args.duration <= 0.0:
        parser.error("--duration 必须是正有限数")
    return args


def main() -> None:
    """连接真机，并按取消注释的代码段演示一种关节控制方式。"""
    args = parse_args()
    model = args.model.strip()

    with joyArm(model) as arm:
        if not 1 <= args.joint <= arm.n_arm:
            raise ValueError(f"--joint 应在 1～{arm.n_arm} 之间")
        print("=============== ① 连接与运动参考 ==================================== ")
        if arm.connect_arm() is not True:
            print("arm 连接失败：请检查电源与总线后重试")
            return

        q_start = np.asarray(arm.get_state_arm().q, dtype=float).copy()
        q_goal = q_start.copy()
        joint = args.joint - 1                           # 命令行序号从 1 开始
        q_goal[joint] += np.deg2rad(args.angle_deg)
        duration = args.duration                         # 三种方式使用相同运动时间
        ctrl_hz = 50.0
        limits = arm.joint_limits_hard_arm

        invalid = np.flatnonzero((q_start < limits.q_min) | (q_start > limits.q_max))
        if invalid.size:
            details = "；".join(
                f"关节 {i + 1}: q={q_start[i]:+.4f}, "
                f"范围=[{limits.q_min[i]:+.4f}, {limits.q_max[i]:+.4f}]"
                for i in invalid
            )
            raise RuntimeError(f"初始关节反馈超出硬限位，拒绝下发：{details}")
        if np.any(q_goal < limits.q_min) or np.any(q_goal > limits.q_max):
            raise RuntimeError("目标关节角超出硬限位，请减小运动幅度或改变方向")

        print(f"已连接 {model}，当前 q = {np.round(q_start, 4).tolist()} rad")
        print(
            f"统一目标：关节 {args.joint} 在 {duration:.1f} s 内平滑移动 "
            f"{args.angle_deg:+.2f}°"
        )
        yes = input("【确认】只执行下方已取消注释的一个实验段，输入 MOVE 继续：").strip() == "MOVE"
        if not yes:
            print("未确认 MOVE：不使能机械臂，安全退出。")
            return

        # ========================= 位置模式：逐拍发送 q_ref =========================

        # print("=============== ② POSITION：关节位置控制 ============================ ")
        # if arm.set_mode_arm(ControlMode.POSITION) != 1 or arm.enable_arm() != 1:
        #     raise RuntimeError("POSITION 模式准备失败")
        # started = tick = time.monotonic()
        # while time.monotonic() - started < duration:
        #     elapsed = time.monotonic() - started
        #     phase = np.pi * elapsed / duration
        #     blend = 0.5 * (1.0 - np.cos(phase))
        #     q_ref = q_start + blend * (q_goal - q_start)
        #     arm.send_position_arm(q_ref)                # 位置模式只下发 q_ref
        #     tick += 1.0 / ctrl_hz
        #     time.sleep(max(0.0, tick - time.monotonic()))
        # arm.send_position_arm(q_goal)                   # 补发准确终点
        # time.sleep(0.3)
        # q_actual = np.asarray(arm.get_state_arm().q, dtype=float)
        # print(f"目标 q：{np.round(q_goal, 4).tolist()} rad")
        # print(f"实测 q：{np.round(q_actual, 4).tolist()} rad")
        # arm.disable_arm()

        # ========================= 速度模式：逐拍发送 dq_ref =========================

        # print("=============== ③ VELOCITY：关节速度控制 =========================== ")
        # if arm.set_mode_arm(ControlMode.VELOCITY) != 1 or arm.enable_arm() != 1:
        #     raise RuntimeError("VELOCITY 模式准备失败")
        # started = tick = time.monotonic()
        # while time.monotonic() - started < duration:
        #     elapsed = time.monotonic() - started
        #     phase = np.pi * elapsed / duration
        #     blend_rate = 0.5 * np.pi / duration * np.sin(phase)
        #     dq_ref = blend_rate * (q_goal - q_start)
        #     arm.send_velocity_arm(dq_ref)               # 速度模式只下发 dq_ref
        #     tick += 1.0 / ctrl_hz
        #     time.sleep(max(0.0, tick - time.monotonic()))
        # arm.send_velocity_arm(np.zeros(arm.n_arm))      # 速度模式结束必须先发零速
        # time.sleep(0.3)
        # q_actual = np.asarray(arm.get_state_arm().q, dtype=float)
        # print(f"参考终点 q：{np.round(q_goal, 4).tolist()} rad")
        # print(f"实测位置 q：{np.round(q_actual, 4).tolist()} rad")
        # arm.disable_arm()

        # ========================= MIT 模式：同时发送 q_ref、dq_ref ==================

        # print("=============== ④ MIT：关节位置＋速度控制 ========================== ")
        # if arm.set_mode_arm(ControlMode.MIT) != 1 or arm.enable_arm() != 1:
        #     raise RuntimeError("MIT 模式准备失败")
        # kp = np.full(arm.n_arm, 10.0)                   # 位置增益：从较低值开始
        # kd = np.full(arm.n_arm, 1.0)                    # 速度阻尼
        # started = tick = time.monotonic()
        # while time.monotonic() - started < duration:
        #     elapsed = time.monotonic() - started
        #     phase = np.pi * elapsed / duration
        #     blend = 0.5 * (1.0 - np.cos(phase))
        #     blend_rate = 0.5 * np.pi / duration * np.sin(phase)
        #     q_ref = q_start + blend * (q_goal - q_start)
        #     dq_ref = blend_rate * (q_goal - q_start)
        #     arm.send_mit_arm(q=q_ref, dq=dq_ref, kp=kp, kd=kd)
        #     tick += 1.0 / ctrl_hz
        #     time.sleep(max(0.0, tick - time.monotonic()))
        # arm.send_mit_arm(q=q_goal, dq=np.zeros(arm.n_arm), kp=kp, kd=kd)
        # time.sleep(0.3)
        # q_actual = np.asarray(arm.get_state_arm().q, dtype=float)
        # print(f"目标 q：{np.round(q_goal, 4).tolist()} rad")
        # print(f"实测 q：{np.round(q_actual, 4).tolist()} rad")
        # arm.disable_arm()

        print("=============== ⑤ 完成 ============================================= ")
        print("若未观察到运动，请确认只取消了一个完整实验段的注释。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C：with 退出将自动失能并断开连接。")
