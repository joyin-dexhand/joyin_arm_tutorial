"""录制第六章控制器对比 Demo 使用的一次性固定轨迹（需真机）。

本脚本只供教程维护者采集原始数据，不作为读者 Demo。机械臂回到 Home 后进入
阻尼拖动，按控制器配置频率记录实测 q、dq、tau；录制结束后保存 CSV，再返回
Home 和零位。CSV 后续经检查、重采样和平滑后，作为六类控制器共同的固定输入。

环境与运行：
    cd <仓库路径>/joyarm_code
    uv sync
    uv run python test/record_fixed_controller_trajectory.py rebot_arm_b601_dm
    uv run python test/record_fixed_controller_trajectory.py rebot_arm_b601_dm --duration 30
    uv run python test/record_fixed_controller_trajectory.py rebot_arm_b601_dm --channel /dev/ttyACM2

真机操作前须清空工作范围并准备急停。拖动时始终扶稳机械臂，只做缓慢、连续、
远离限位的动作；出现下坠、抖动、异响或突然加速时立即急停或断电。
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joyarm_core import ControlMode, joyArm, listArm


DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parent / "output" / "controller_fixed_trajectory"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="录制第六章控制器对比固定轨迹")
    parser.add_argument("model", nargs="?", help="机械臂型号，如 rebot_arm_b601_dm")
    parser.add_argument("--duration", type=float, default=20.0, help="录制时长，默认 20 s")
    parser.add_argument(
        "--channel",
        help="本次临时使用的 arm 串口，如 /dev/ttyACM2；不修改型号配置",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV 输出路径；缺省按当前时间保存到 test/output/controller_fixed_trajectory/",
    )
    args = parser.parse_args()
    if args.model is None:
        parser.print_usage()
        listArm()
        raise SystemExit(0)
    if not np.isfinite(args.duration) or not 3.0 <= args.duration <= 120.0:
        parser.error("--duration 须为 [3, 120] s 内的有限数")
    return args


def drag_config(arm) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取与正式拖动控制器相同的频率和控制参数。"""
    specs = arm.get_config()["robotics"]["control"]
    config = next(
        (item for item in specs if item["name"] == "joint_drag_teach_controller"),
        None,
    )
    if config is None:
        raise RuntimeError("型号配置中未找到 joint_drag_teach_controller")
    return (
        float(config["ctrl_hz"]),
        np.asarray(config["kp"], dtype=float),
        np.asarray(config["kd"], dtype=float),
        np.asarray(config["threshold"], dtype=float),
        np.asarray(config["step_rate"], dtype=float),
    )


def valid_state(arm, state) -> bool:
    if state is None:
        return False
    arrays = (state.q, state.dq, state.tau)
    return all(
        np.asarray(value).shape == (arm.n_arm,)
        and np.all(np.isfinite(value))
        for value in arrays
    ) and np.isfinite(state.t) and state.t > 0.0


def move_to(arm, name: str, target: np.ndarray, timeout: float = 15.0) -> bool:
    """在 POSITION 模式下逐拍发送目标并等待到位。"""
    deadline = time.monotonic() + timeout
    while not arm.is_in_q_arm(target):
        if time.monotonic() >= deadline:
            print(f"警告：返回{name}超时。")
            return False
        arm.send_position_arm(target)
        time.sleep(0.05)
    return True


def output_path(args: argparse.Namespace) -> Path:
    if args.output is not None:
        path = args.output.expanduser().resolve()
        if path.suffix.lower() != ".csv":
            raise ValueError("--output 必须以 .csv 结尾")
        return path
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_DIR / f"raw_drag_{args.model}_{stamp}.csv"


def save_csv(path: Path, records: list[tuple], n_arm: int) -> None:
    """先写临时文件再原子替换，避免中途留下不完整的目标文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    names = [f"q{i + 1}_rad" for i in range(n_arm)]
    velocity_names = [f"dq{i + 1}_rad_s" for i in range(n_arm)]
    torque_names = [f"tau{i + 1}_nm" for i in range(n_arm)]
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_s", "feedback_time_s", *names, *velocity_names, *torque_names])
        writer.writerows(records)
    temporary.replace(path)


def print_summary(path: Path, records: list[tuple], n_arm: int) -> None:
    data = np.asarray(records, dtype=float)
    elapsed = data[:, 0]
    q = data[:, 2:2 + n_arm]
    dq = data[:, 2 + n_arm:2 + 2 * n_arm]
    print("\n录制完成")
    print(f"  文件：{path}")
    print(f"  有效样本：{len(records)}")
    print(f"  有效时长：{elapsed[-1] - elapsed[0]:.3f} s")
    if len(records) > 1:
        sample_period = np.diff(elapsed)
        print(f"  反馈频率中位数：{1.0 / np.median(sample_period):.1f} Hz")
        print(f"  最大采样间隔：{np.max(sample_period):.3f} s")
    print(f"  各关节位移：{np.round(np.rad2deg(q[-1] - q[0]), 2).tolist()} °")
    print(f"  最大关节速度：{np.max(np.abs(dq), axis=0).round(3).tolist()} rad/s")


def main() -> None:
    args = parse_args()
    path = output_path(args)
    records: list[tuple] = []

    with joyArm(args.model.strip()) as arm:
        if arm.connect_arm(channel=args.channel) is not True:
            raise RuntimeError("机械臂连接失败，请检查电源、总线和串口配置")

        ctrl_hz, kp, kd, threshold, step_rate = drag_config(arm)
        print("\n固定轨迹录制计划")
        print(f"  型号：{args.model}")
        print(f"  串口：{args.channel or '型号配置默认值'}")
        print(f"  流程：Home → 阻尼拖动并记录 {args.duration:g} s → Home → 零位 → 失能")
        print(f"  采样频率：{ctrl_hz:g} Hz")
        print(f"  输出：{path}")
        answer = input("确认急停可用且工作范围安全，输入 RECORD 开始：").strip().upper()
        if answer != "RECORD":
            print("已取消；未使能机械臂。")
            return

        normal_finish = False
        skipped = 0
        repeated = 0
        try:
            print("① 位置模式回 Home")
            if arm.set_mode_arm(ControlMode.POSITION) != 1 or arm.enable_arm() != 1:
                raise RuntimeError("位置模式准备失败")
            if not move_to(arm, "Home", arm.home_arm):
                raise RuntimeError("录制前未到达 Home")

            print("② 切换 MIT；听到提示后开始缓慢拖动")
            if arm.set_mode_arm(ControlMode.MIT) != 1:
                raise RuntimeError("MIT 模式切换失败")
            if arm.is_enabled_arm is not True and arm.enable_arm() != 1:
                raise RuntimeError("MIT 模式使能失败")
            initial = arm.get_state_arm()
            if not valid_state(arm, initial):
                raise RuntimeError("开始录制前未取得有效关节反馈")
            q_eq = np.asarray(initial.q, dtype=float).copy()
            last_feedback_time = -np.inf

            period = 1.0 / ctrl_hz
            started = next_tick = next_report = time.monotonic()
            print("③ 开始录制，现在拖动机械臂；可按 Ctrl+C 提前结束")
            while time.monotonic() - started < args.duration:
                state = arm.get_state_arm()
                now = time.monotonic()
                if valid_state(arm, state):
                    q = np.asarray(state.q, dtype=float)
                    diff = q - q_eq
                    moved = np.abs(diff) > threshold
                    q_eq[moved] += step_rate[moved] * diff[moved]
                    tau_gravity = arm.get_gravity(q)
                    arm.send_mit_arm(
                        q=q_eq,
                        dq=np.zeros(arm.n_arm),
                        kp=kp,
                        kd=kd,
                        tau=tau_gravity,
                    )
                    if state.t > last_feedback_time:
                        records.append((
                            now - started,
                            float(state.t),
                            *np.asarray(state.q, dtype=float),
                            *np.asarray(state.dq, dtype=float),
                            *np.asarray(state.tau, dtype=float),
                        ))
                        last_feedback_time = float(state.t)
                    else:
                        repeated += 1
                else:
                    skipped += 1

                if now >= next_report:
                    print(
                        f"  剩余 {max(0.0, args.duration - (now - started)):5.1f} s | "
                        f"新反馈 {len(records):4d} | 重复 {repeated:4d} | 无效 {skipped}"
                    )
                    next_report += 1.0
                next_tick += period
                time.sleep(max(0.0, next_tick - time.monotonic()))
            normal_finish = True
        except KeyboardInterrupt:
            print("\n检测到 Ctrl+C，停止录制。")
            normal_finish = True
        finally:
            if records:
                save_csv(path, records, arm.n_arm)
            if normal_finish:
                print("④ 返回 Home 和零位；此过程不写入轨迹")
                position_ready = arm.set_mode_arm(ControlMode.POSITION) == 1
                if position_ready and arm.is_enabled_arm is not True:
                    position_ready = arm.enable_arm() == 1
                if position_ready and move_to(arm, "Home", arm.home_arm):
                    move_to(arm, "零位", arm.zero_arm)
            print("⑤ 失能")
            if arm.disable_arm() != 1:
                print("警告：失能未确认成功，请使用急停或断电。")

    if not records:
        raise RuntimeError("没有取得有效样本，未生成轨迹文件")
    print_summary(path, records, 6 if not records else (len(records[0]) - 2) // 3)


if __name__ == "__main__":
    main()
