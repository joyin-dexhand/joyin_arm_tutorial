"""第六章实践：JoyArm 阻尼拖动（需真机）。

本脚本在章节内直接写出与 JointDragTeachController 等效的控制过程：
读取关节角 → 更新平衡位置 → 计算重力补偿 → 下发 MIT 刚度/阻尼指令。
本实践只演示拖动控制，不录制、不回放轨迹。

运行：
    cd <仓库路径>/joyarm_code
    uv sync
    uv run python chapt/chapt6/chapt6_drag_teach_hardware_demo.py rebot_arm_b601_dm
    uv run python chapt/chapt6/chapt6_drag_teach_hardware_demo.py rebot_arm_b601_dm --duration 30

真机操作前请清空工作范围并准备急停；拖动期间扶稳机械臂，只做缓慢、小幅动作。
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from joyarm_core import ControlMode, joyArm, listArm


def main() -> None:
    """回 Home 后逐拍执行阻尼拖动控制，结束后回零失能。"""
    parser = argparse.ArgumentParser(description="第六章 JoyArm 阻尼拖动实践")
    parser.add_argument("model", nargs="?", help="机械臂型号，如 rebot_arm_b601_dm")
    parser.add_argument("--duration", type=float, default=20.0, help="拖动时间，默认 20 s")
    args = parser.parse_args()
    if args.model is None:
        parser.print_usage()
        listArm()
        return
    if not np.isfinite(args.duration) or args.duration <= 0.0:
        parser.error("--duration 必须是正有限数")

    with joyArm(args.model.strip()) as arm:
        print("① 连接机械臂")
        if arm.connect_arm() is not True:
            raise RuntimeError("机械臂连接失败")

        answer = input(
            "机械臂将先回到 Home，再切换到 MIT 并开始拖动；"
            "结束后将返回零位。确认工作范围安全后输入 yes："
        ).strip().lower()
        if answer != "yes":
            print("已取消。")
            return

        # 从当前型号配置读取与核心拖动控制器相同的参数。
        control_specs = arm.get_config()["robotics"]["control"]
        drag_cfg = next(
            item for item in control_specs
            if item["name"] == "joint_drag_teach_controller"
        )
        ctrl_hz = float(drag_cfg["ctrl_hz"])
        kd = np.asarray(drag_cfg["kd"], dtype=float)
        kp = np.asarray(drag_cfg["kp"], dtype=float)
        threshold = np.asarray(drag_cfg["threshold"], dtype=float)
        step_rate = np.asarray(drag_cfg["step_rate"], dtype=float)

        normal_finish = False
        try:
            print("② 位置模式回 Home")
            if arm.set_mode_arm(ControlMode.POSITION) != 1 or arm.enable_arm() != 1:
                raise RuntimeError("位置模式准备失败")
            deadline = time.monotonic() + 15.0
            while not arm.is_in_q_arm(arm.home_arm):
                if time.monotonic() >= deadline:
                    raise RuntimeError("回 Home 超时")
                arm.send_position_arm(arm.home_arm)
                time.sleep(0.05)

            print(f"③ 切换到 MIT，以 {ctrl_hz:g} Hz 开始拖动")
            if arm.set_mode_arm(ControlMode.MIT) != 1 \
                    or (arm.is_enabled_arm is not True and arm.enable_arm() != 1):
                raise RuntimeError("MIT 模式切换失败")

            # 首拍把当前位置作为平衡位置，避免切换模式时产生位置跳变。
            q_eq = np.asarray(arm.joint_state_arm.q, dtype=float).copy()
            period = 1.0 / ctrl_hz
            started = next_report = tick = time.monotonic()

            while time.monotonic() - started < args.duration:
                state = arm.joint_state_arm
                q = np.asarray(state.q, dtype=float)

                # 拖动超过阈值后，平衡位置向实际位置移动一小步。
                diff = q - q_eq
                moved = np.abs(diff) > threshold
                q_eq[moved] += step_rate[moved] * diff[moved]

                # 与核心求解器相同：重力补偿 + 位置刚度 + 速度阻尼。
                tau_gravity = arm.get_gravity(q)
                arm.send_mit_arm(
                    q=q_eq,
                    dq=np.zeros(arm.n_arm),
                    kp=kp,
                    kd=kd,
                    tau=tau_gravity,
                )

                now = time.monotonic()
                if now >= next_report:
                    remaining = max(0.0, args.duration - (now - started))
                    print(
                        f"剩余 {remaining:5.1f} s | "
                        f"max|dq|={np.max(np.abs(state.dq)):6.3f} rad/s | "
                        f"q={np.round(q, 2).tolist()}"
                    )
                    next_report += 0.5

                tick += period
                time.sleep(max(0.0, tick - time.monotonic()))

            normal_finish = True
        except KeyboardInterrupt:
            print("\n检测到 Ctrl+C，结束拖动。")
            normal_finish = True
        finally:
            # 正常结束时返回 Home 和零位；其他异常直接进入失能收尾。
            if normal_finish:
                print("④ 返回 Home，再回零")
                position_ready = arm.set_mode_arm(ControlMode.POSITION) == 1
                if position_ready and arm.is_enabled_arm is not True:
                    position_ready = arm.enable_arm() == 1
                if position_ready:
                    for name, target in (("Home", arm.home_arm), ("零位", arm.zero_arm)):
                        deadline = time.monotonic() + 15.0
                        while not arm.is_in_q_arm(target) and time.monotonic() < deadline:
                            arm.send_position_arm(target)
                            time.sleep(0.05)
                        if not arm.is_in_q_arm(target):
                            print(f"警告：返回{name}超时，将停止后续运动。")
                            break

            print("⑤ 失能")
            if arm.disable_arm() != 1:
                print("警告：失能未确认成功，请使用急停或断电。")

    print("实践完成。")


if __name__ == "__main__":
    main()
