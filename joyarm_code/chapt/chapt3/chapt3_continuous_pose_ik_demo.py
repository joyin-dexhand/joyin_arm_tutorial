"""
第三章实践 —— 固定 TCP 位置，连续改变末端姿态。

功能概要：
    1. 机械臂回到 Home 后，TCP 沿基座 Z 轴负方向移动 5 cm；
    2. 保持 TCP 位置不变，依次完成 Yaw 和 Pitch 的小幅摆动；
    3. 每个目标位姿都以上一点关节角为初值求逆解，再逐点发送到真机。

环境与运行：
    cd <仓库路径>/joyarm_code
    uv sync
    uv run python chapt/chapt3/chapt3_continuous_pose_ik_demo.py \
        rebot_arm_b601_dm --channel /dev/ttyACM1

安全提示：
    清空机械臂工作范围并确认急停可用。首次运行可减小 --swing-angle，
    异常运动时立即按下物理急停或断电。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from joyarm_core import (
    MotionState,
    Pose,
    axis_angle_to_quat,
    joyArm,
    quat_mul,
    slerp,
)


PREPARE_OFFSET = np.array([0.0, 0.0, -0.05])
YAW_AXIS_TCP = np.array([0.0, 0.0, 1.0])
PITCH_AXIS_TCP = np.array([0.0, 1.0, 0.0])
POSITION_POINTS = 26
ORIENTATION_POINTS = 31
COMMAND_PERIOD = 0.20


def main() -> None:
    parser = argparse.ArgumentParser(description="第三章固定 TCP 位置变姿真机实践")
    parser.add_argument("model", help="机械臂型号，如 rebot_arm_b601_dm")
    parser.add_argument("--channel", help="临时指定通信通道，如 /dev/ttyACM1")
    parser.add_argument(
        "--swing-angle",
        type=float,
        default=15.0,
        help="Yaw/Pitch 单侧摆动角度，单位为度（默认 15）",
    )
    args = parser.parse_args()

    with joyArm(args.model) as arm:
        print("① 生成 TCP 目标位姿")
        arm.set_ikine_solver("pin_ikine_solver")
        swing_angle = np.deg2rad(args.swing_angle)

        q_home = np.asarray(arm.home_arm, dtype=float)
        home_pose = arm.solve_fkine(q_home)

        # 第一段：保持姿态不变，TCP 从 Home 平缓下降 5 cm。
        pose_path = [
            Pose(
                position=home_pose.position + s * PREPARE_OFFSET,
                orientation=home_pose.orientation.copy(),
            )
            for s in np.linspace(0.0, 1.0, POSITION_POINTS)
        ]

        # 第二段：固定 TCP 位置，只改变末端姿态。
        center = home_pose.orientation
        yaw_left = quat_mul(center, axis_angle_to_quat(YAW_AXIS_TCP, swing_angle))
        yaw_right = quat_mul(center, axis_angle_to_quat(YAW_AXIS_TCP, -swing_angle))
        pitch_up = quat_mul(center, axis_angle_to_quat(PITCH_AXIS_TCP, swing_angle))
        pitch_down = quat_mul(center, axis_angle_to_quat(PITCH_AXIS_TCP, -swing_angle))
        keyframes = [center, yaw_left, yaw_right, center, pitch_up, pitch_down, center]

        fixed_position = pose_path[-1].position
        for start, end in zip(keyframes[:-1], keyframes[1:]):
            for s in np.linspace(0.0, 1.0, ORIENTATION_POINTS)[1:]:
                pose_path.append(
                    Pose(
                        position=fixed_position.copy(),
                        orientation=slerp(start, end, float(s)),
                    )
                )

        print("② 逐点求解连续 IK")
        q_path = [q_home]
        for index, pose in enumerate(pose_path[1:], start=1):
            result = arm.solve_ikine(pose, q0=q_path[-1])
            if not result.success:
                print(f"第 {index} 个路径点逆解失败：err={result.err:.3e}")
                return
            q_path.append(np.asarray(result.q, dtype=float))
        print(f"已生成 {len(q_path)} 个关节目标点。")

        print("③ 连接机械臂")
        if arm.connect_arm(channel=args.channel) is not True:
            print("连接失败，请检查电源、急停和通信通道。")
            return

        answer = input(
            "机械臂将回到 Home，再下降 5 cm 并改变姿态。确认周围安全后输入 yes："
        ).strip().lower()
        if answer != "yes":
            print("未确认，程序结束。")
            return

        print("④ 启动状态机并执行路径")
        arm.start_motion_fsm()
        try:
            if arm.wait_for_motion_state(MotionState.MOTION, timeout=15.0) != 1:
                print("状态机未进入 MOTION，程序结束。")
                return
            for q_target in q_path[1:]:
                arm.set_target_joint(t=time.time(), q=q_target)
                time.sleep(COMMAND_PERIOD)
            print("定点变姿执行完成。")
        finally:
            print("⑤ 停止状态机，机械臂回零并失能")
            arm.stop_motion_fsm()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，正在停止机械臂。")
