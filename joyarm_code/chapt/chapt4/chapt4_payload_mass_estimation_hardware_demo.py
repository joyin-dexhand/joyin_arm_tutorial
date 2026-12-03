"""
==============================================================================
第四章实践 —— 用关节力矩反馈估计末端负载（需真机）
==============================================================================
【功能概要】
    1. 连接并使能夹爪，空夹闭合后依次到达五组相邻姿态，采集空载力矩；
    2. 回到 home 后张开夹爪，放入负载并闭合，再重复相同姿态与采样；
    3. 空载与负载力矩作差，消除机械臂自身重力的主要影响；
    4. 根据 Δtau_motor ≈ -J_v(q)^T f_ext，以多姿态最小二乘估计末端
       外力，并在载荷主要受重力时换算质量。
    5. 使用 --zero-check 可让第二轮继续空载，测量实验的等效质量零偏。

【实验条件】
    - 负载应由夹爪可靠夹持，重心尽量靠近 TCP；
    - 两轮测量必须使用同一组姿态，且只在机械臂停稳后采样；
    - 结果会受到电机力矩标定、摩擦、减速器回差和负载重心偏置影响，
      适合教学验证与粗略估计，不代替称重设备或安全载荷标定。

【安全须知】
    - 清空机械臂工作范围，全程准备好急停或断电手段；
    - 脚本回到 home 后仍保持位置控制，只能轻放预先准备好的负载，
      禁止拉扯机械臂、线束或用手强行改变关节位置；
    - Ctrl+C 可中断，with 退出会执行机械臂安全收尾。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # 1. 创建环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync

    # 2. 运行（需连接对应机械臂）
    uv run python chapt/chapt4/chapt4_payload_mass_estimation_hardware_demo.py rebot_arm_b601_dm

    # 可选：给出称量质量，用于打印相对误差
    uv run python chapt/chapt4/chapt4_payload_mass_estimation_hardware_demo.py \
        rebot_arm_b601_dm --known-mass 0.20

    # 两轮都空载，检查零点误差
    uv run python chapt/chapt4/chapt4_payload_mass_estimation_hardware_demo.py \
        rebot_arm_b601_dm --zero-check
==============================================================================
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from joyarm_core import ControlMode, MotionState, joyArm


GRAVITY = 9.80665
MAX_FIT_RMSE = 0.15
MAX_POSE_MASS_DEVIATION = 0.08
GRIPPER_WAIT_SECONDS = 3.0
GRIPPER_TARGETS = {"open": -5.0, "close": 0.0}
GRIPPER_CONTACT_SETTLE_SECONDS = 0.5
GRIPPER_CONTACT_DQ_MAX = 0.05


@dataclass(frozen=True)
class TorqueSample:
    """一组姿态下的稳态采样结果。"""

    q: np.ndarray
    tau: np.ndarray
    count: int


class TorqueTrace:
    """后台记录整场实验的六关节力矩反馈及正式采样边界。"""

    def __init__(self, arm) -> None:
        self._arm = arm
        self._t0 = time.time()
        self._rows: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        self._markers: list[tuple[float, str, str]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._worker,
            name="payload-torque-trace",
            daemon=True,
        )

    def start(self) -> None:
        """启动被动快照记录线程。"""
        self._thread.start()

    def mark(self, label: str, boundary: str) -> None:
        """记录正式采样的 start/end 边界。"""
        self._markers.append((time.time() - self._t0, label, boundary))

    def stop(self) -> None:
        """停止记录并等待线程退出。"""
        self._stop.set()
        self._thread.join(timeout=1.0)

    @property
    def rows(self) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
        """返回时间、位置反馈、力矩反馈和位置目标的防外部修改副本。"""
        return [(t, q.copy(), tau.copy(), target.copy()) for t, q, tau, target in self._rows]

    @property
    def markers(self) -> list[tuple[float, str, str]]:
        """返回采样边界副本。"""
        return list(self._markers)

    def _worker(self) -> None:
        """只读被动状态快照，每个反馈时间戳只记录一次。"""
        last_timestamp = 0.0
        while not self._stop.wait(0.005):
            state = self._arm.joint_state_arm
            q = np.asarray(state.q, dtype=float)
            tau = np.asarray(state.tau, dtype=float)
            target_frame = self._arm.get_target_trajframe()
            target_q = np.full(self._arm.n_arm, np.nan)
            if target_frame is not None and not isinstance(target_frame, list) and target_frame.q is not None:
                candidate = np.asarray(target_frame.q, dtype=float)
                if candidate.shape == (self._arm.n_arm,) and np.all(np.isfinite(candidate)):
                    target_q = candidate
            if (
                state.t > last_timestamp
                and q.shape == (self._arm.n_arm,)
                and tau.shape == (self._arm.n_arm,)
                and np.all(np.isfinite(q))
                and np.all(np.isfinite(tau))
            ):
                self._rows.append(
                    (float(state.t) - self._t0, q.copy(), tau.copy(), target_q.copy())
                )
                last_timestamp = float(state.t)


def parse_args() -> argparse.Namespace:
    """读取机械臂型号和采样参数。"""
    parser = argparse.ArgumentParser(
        description="在相同姿态下比较空载/负载关节力矩并估计 TCP 负载。"
    )
    parser.add_argument("model", help="机械臂型号，如 rebot_arm_b601_dm")
    parser.add_argument(
        "--known-mass",
        type=float,
        default=None,
        help="负载称量质量（kg），仅用于计算估计误差",
    )
    parser.add_argument(
        "--zero-check",
        action="store_true",
        help="第二轮也保持空载，用估计质量衡量实验零点误差",
    )
    parser.add_argument(
        "--move-seconds",
        type=float,
        default=5.0,
        help="点到点运动的最小等待时间（默认 5.0 s，速度由电机内部限速决定）",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=5.0,
        help="FSM 进入运动状态后的稳定等待时间（默认 5.0 s）",
    )
    parser.add_argument(
        "--sample-seconds",
        type=float,
        default=3.0,
        help="每个姿态的稳态采样时长（默认 3.0 s）",
    )
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=6.0,
        help="到位后的额外稳定时间（默认 6.0 s）",
    )
    args = parser.parse_args()
    if args.zero_check and args.known_mass is not None:
        parser.error("--zero-check 与 --known-mass 不能同时使用")
    if args.known_mass is not None and args.known_mass <= 0.0:
        parser.error("--known-mass 必须大于 0")
    if args.move_seconds < 1.0:
        parser.error("--move-seconds 不得小于 1.0 s")
    if args.warmup_seconds < 2.0:
        parser.error("--warmup-seconds 不得小于 2.0 s")
    if args.sample_seconds < 1.0:
        parser.error("--sample-seconds 不得小于 1.0 s")
    if args.settle_seconds < 0.5:
        parser.error("--settle-seconds 不得小于 0.5 s")
    return args


def fmt(values: np.ndarray, digits: int = 4) -> str:
    """将一维数组格式化为便于终端比较的字符串。"""
    return "[" + ", ".join(f"{x:+.{digits}f}" for x in values) + "]"


def move_gripper(arm, action: str, allow_contact: bool = False) -> None:
    """下发夹爪离散动作，等待目标到位或带负载接触后稳定。"""
    target = np.array([GRIPPER_TARGETS[action]], dtype=float)
    q_start = float(np.asarray(arm.joint_state_end.q, dtype=float)[0])
    arm.set_action_end(action)  # 公开 API 为无返回值指令，执行结果通过到位反馈确认。
    deadline = time.monotonic() + GRIPPER_WAIT_SECONDS
    contact_since = None
    contact_grip = False
    while time.monotonic() < deadline:
        if arm.is_in_q_end(target):
            break
        state = arm.joint_state_end
        q_end = np.asarray(state.q, dtype=float)
        dq_end = np.asarray(state.dq, dtype=float)
        age = time.time() - float(state.t)
        contact_candidate = (
            allow_contact
            and action == "close"
            and q_end.shape == (arm.n_end,)
            and dq_end.shape == (arm.n_end,)
            and np.all(np.isfinite(q_end))
            and np.all(np.isfinite(dq_end))
            and 0.0 <= age <= 0.15
            and float(q_end[0]) > q_start + 0.1
            and float(np.max(np.abs(dq_end))) <= GRIPPER_CONTACT_DQ_MAX
        )
        if contact_candidate:
            contact_since = contact_since or time.monotonic()
            if time.monotonic() - contact_since >= GRIPPER_CONTACT_SETTLE_SECONDS:
                contact_grip = True
                break
        else:
            contact_since = None
        time.sleep(0.05)
    if not arm.is_in_q_end(target) and not contact_grip:
        q_end = np.asarray(arm.joint_state_end.q, dtype=float)
        raise RuntimeError(
            f"夹爪 {action} 等待到位超时；目标 {fmt(target)} rad，"
            f"当前 {fmt(q_end)} rad"
        )
    q_end = np.asarray(arm.joint_state_end.q, dtype=float)
    result = "接触负载后已稳定" if contact_grip else "已到达目标"
    print(f"夹爪 {action} 完成（{result}）；末端电机位置 = {fmt(q_end)} rad")


def prepare_arm_for_fsm(arm, timeout: float = 5.0) -> None:
    """统一本体控制模式，并等待满足 FSM 门槛的新鲜状态帧。"""
    mode = arm.get_mode_arm()
    if mode is not ControlMode.POSITION:
        print("本体关节模式尚未统一，正在将六个关节设置为 POSITION。")
        set_result = arm.set_mode_arm(ControlMode.POSITION)
        time.sleep(0.2)
        mode = arm.get_mode_arm()
        if mode is not ControlMode.POSITION:
            raise RuntimeError(
                f"本体 POSITION 模式未确认（set_mode_arm 返回 {set_result}），"
                "请检查总线通信"
            )

    deadline = time.monotonic() + timeout
    newest_age = float("inf")
    while time.monotonic() < deadline:
        state = arm.get_state_arm()
        if state is not None and np.isfinite(state.t) and state.t > 0.0:
            newest_age = time.time() - float(state.t)
            q = np.asarray(state.q, dtype=float)
            error = np.asarray(state.error)
            valid = (
                q.shape == (arm.n_arm,)
                and np.all(np.isfinite(q))
                and error.shape == (arm.n_arm,)
                and np.all(np.isin(error, (0, 1)))
            )
            if valid and 0.0 <= newest_age <= 0.03:
                print(f"本体状态反馈已刷新，帧龄 {newest_age * 1000.0:.1f} ms。")
                return
        time.sleep(0.02)
    raise RuntimeError(
        f"等待本体新鲜反馈超时，最近帧龄 {newest_age * 1000.0:.1f} ms；"
        "请检查串口、总线和关节状态帧"
    )


def wait_until_reached(arm, q_target: np.ndarray, move_seconds: float) -> None:
    """直传关节目标，由电机内部位置环限速运动，并在最小等待窗口后确认到位。"""
    not_before = time.monotonic() + move_seconds
    arm.set_target_joint(t=time.time(), q=q_target)
    deadline = time.monotonic() + move_seconds + 5.0
    while time.monotonic() < deadline:
        if time.monotonic() >= not_before and arm.is_in_q_arm(q_target):
            return
        time.sleep(0.05)
    q_now = np.asarray(arm.joint_state_arm.q, dtype=float)
    raise RuntimeError(
        f"等待目标姿态超时；目标 {fmt(q_target)}，当前 {fmt(q_now)}"
    )

def sample_stationary_torque(
    arm,
    duration: float,
    trace: TorqueTrace,
    sample_label: str,
) -> TorqueSample:
    """从被动状态缓存中采集新鲜、静止且时间戳不同的力矩帧。"""
    q_rows: list[np.ndarray] = []
    tau_rows: list[np.ndarray] = []
    last_timestamp = 0.0
    deadline = time.monotonic() + duration

    trace.mark(sample_label, "start")
    try:
        while time.monotonic() < deadline:
            state = arm.joint_state_arm
            q = np.asarray(state.q, dtype=float)
            dq = np.asarray(state.dq, dtype=float)
            tau = np.asarray(state.tau, dtype=float)
            error = np.asarray(state.error)
            age = time.time() - float(state.t)
            valid = (
                state.t > last_timestamp
                and 0.0 <= age <= 0.15
                and q.shape == (arm.n_arm,)
                and dq.shape == (arm.n_arm,)
                and tau.shape == (arm.n_arm,)
                and np.all(np.isfinite(q))
                and np.all(np.isfinite(dq))
                and np.all(np.isfinite(tau))
                and np.all(np.isin(error, (0, 1)))
                and np.max(np.abs(dq)) <= 0.08
            )
            if valid:
                q_rows.append(q.copy())
                tau_rows.append(tau.copy())
                last_timestamp = float(state.t)
            time.sleep(0.01)
    finally:
        trace.mark(sample_label, "end")

    minimum = max(10, int(duration * 10))
    if len(tau_rows) < minimum:
        raise RuntimeError(
            f"有效稳态反馈仅 {len(tau_rows)} 帧，至少需要 {minimum} 帧；"
            "请检查状态反馈是否连续、机械臂是否停稳"
        )
    return TorqueSample(
        q=np.median(np.vstack(q_rows), axis=0),
        tau=np.median(np.vstack(tau_rows), axis=0),
        count=len(tau_rows),
    )


def measure_round(
    arm,
    poses: list[np.ndarray],
    q_home: np.ndarray,
    label: str,
    trace_label: str,
    move_seconds: float,
    settle_seconds: float,
    sample_seconds: float,
    trace: TorqueTrace,
) -> list[TorqueSample]:
    """依次运动到全部测试姿态并采集一轮稳态数据。"""
    samples: list[TorqueSample] = []
    trace.mark(trace_label, "round_start")
    try:
        for index, q_target in enumerate(poses, start=1):
            print(f"\n{label} {index}/{len(poses)}：运动至 {fmt(q_target)} rad")
            wait_until_reached(arm, q_target, move_seconds)
            time.sleep(settle_seconds)
            sample = sample_stationary_torque(
                arm,
                sample_seconds,
                trace,
                f"{trace_label} pose {index}",
            )
            samples.append(sample)
            print(
                f"采集 {sample.count} 帧；q 中值 = {fmt(sample.q)} rad\n"
                f"tau 中值 = {fmt(sample.tau)} N·m"
            )
            print("返回 home，下一姿态将从相同起点与方向接近。")
            wait_until_reached(arm, q_home, move_seconds)
    finally:
        trace.mark(trace_label, "round_end")
    return samples


def plot_joint_samples(
    first_round: list[TorqueSample],
    second_round: list[TorqueSample],
    second_label: str,
) -> Path:
    """绘制六个关节的两轮关节角/力矩变化，圆点为参与计算的姿态中值。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pose_numbers = np.arange(1, len(first_round) + 1)
    q_first = np.vstack([sample.q for sample in first_round])
    q_second = np.vstack([sample.q for sample in second_round])
    tau_first = np.vstack([sample.tau for sample in first_round])
    tau_second = np.vstack([sample.tau for sample in second_round])
    n_joints = q_first.shape[1]

    fig, axes = plt.subplots(
        n_joints,
        2,
        figsize=(13, 2.7 * n_joints),
        sharex=True,
        constrained_layout=True,
    )
    for joint in range(n_joints):
        ax_q, ax_tau = axes[joint]
        for ax in (ax_q, ax_tau):
            for pose_number in pose_numbers:
                ax.axvline(pose_number, color="0.88", linewidth=0.8, linestyle=":")
            ax.grid(axis="y", alpha=0.25)

        ax_q.plot(pose_numbers, q_first[:, joint], "o-", label="Round 1: empty")
        ax_q.plot(pose_numbers, q_second[:, joint], "s--", label=f"Round 2: {second_label}")
        ax_q.set_ylabel(f"Joint {joint + 1}\nq (rad)")

        ax_tau.plot(pose_numbers, tau_first[:, joint], "o-", label="Round 1: empty")
        ax_tau.plot(pose_numbers, tau_second[:, joint], "s--", label=f"Round 2: {second_label}")
        ax_tau.set_ylabel(f"Joint {joint + 1}\ntau (N m)")

    axes[0, 0].set_title("Joint position at sampled poses")
    axes[0, 1].set_title("Joint torque at sampled poses")
    axes[0, 0].legend(loc="best")
    axes[0, 1].legend(loc="best")
    for ax in axes[-1]:
        ax.set_xlabel("Sampled pose (marker = median used for estimation)")
        ax.set_xticks(pose_numbers)

    output = Path.cwd() / f"payload_estimation_joint_curves_{time.strftime('%Y%m%d_%H%M%S')}.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def plot_torque_trace(trace: TorqueTrace) -> Path:
    """绘制整场实验的六关节力矩时序，标出每次正式采样的进入与退出。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = trace.rows
    if not rows:
        raise RuntimeError("全过程力矩记录为空，无法生成时序图")
    times = np.asarray([row[0] for row in rows], dtype=float)
    torques = np.vstack([row[2] for row in rows])
    markers = trace.markers
    sample_starts = {label: t for t, label, boundary in markers if boundary == "start"}
    sample_windows = [
        (sample_starts[label], t, label)
        for t, label, boundary in markers
        if boundary == "end" and label in sample_starts
    ]
    round_starts = {label: t for t, label, boundary in markers if boundary == "round_start"}
    rounds = [
        (round_starts[label], t, label)
        for t, label, boundary in markers
        if boundary == "round_end" and label in round_starts
    ]
    if not rounds:
        raise RuntimeError("未记录到完整测量轮次，无法生成叠加力矩图")

    fig, axes = plt.subplots(
        torques.shape[1],
        1,
        figsize=(15, 2.5 * torques.shape[1]),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    colors = ("#396CA1", "#F58518")
    for joint, ax in enumerate(axes):
        ax.set_ylabel(f"Joint {joint + 1}\ntau (N m)")
        ax.grid(alpha=0.2)
        for round_index, (round_start, round_end, round_label) in enumerate(rounds):
            color = colors[min(round_index, len(colors) - 1)]
            inside = (times >= round_start) & (times <= round_end)
            ax.plot(
                times[inside] - round_start,
                torques[inside, joint],
                color=color,
                linewidth=0.9,
                label=round_label if joint == 0 else None,
            )
            round_windows = [
                (start - round_start, end - round_start, label)
                for start, end, label in sample_windows
                if round_start <= start <= end <= round_end
            ]
            for start, end, label in round_windows:
                ax.axvspan(start, end, color=color, alpha=0.10)
                ax.axvline(start, color=color, linewidth=0.8, linestyle="--")
                ax.axvline(end, color=color, linewidth=0.8, linestyle=":")
                if joint == 0:
                    pose_number = label.rsplit(" ", 1)[-1]
                    ax.text(
                        (start + end) / 2.0,
                        0.97 - 0.22 * round_index,
                        f"R{round_index + 1} P{pose_number}",
                        transform=ax.get_xaxis_transform(),
                        color=color,
                        ha="center",
                        va="top",
                        fontsize=7,
                        fontweight="bold",
                    )
    axes[0].set_title(
        "Overlaid motor torque feedback by measurement round\n"
        "shaded = sampling window, dashed = enter sampling, dotted = exit sampling"
    )
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time since each measurement round started (s)")

    output = Path.cwd() / f"payload_estimation_torque_trace_{time.strftime('%Y%m%d_%H%M%S')}.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def plot_position_target_feedback(trace: TorqueTrace) -> Path:
    """按测量轮次对齐绘制六关节位置目标与电机实际反馈。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = trace.rows
    if not rows:
        raise RuntimeError("全过程位置记录为空，无法生成目标/反馈图")
    times = np.asarray([row[0] for row in rows], dtype=float)
    feedback = np.vstack([row[1] for row in rows])
    targets = np.vstack([row[3] for row in rows])
    markers = trace.markers
    round_starts = {label: t for t, label, boundary in markers if boundary == "round_start"}
    rounds = [
        (round_starts[label], t, label)
        for t, label, boundary in markers
        if boundary == "round_end" and label in round_starts
    ]
    if not rounds:
        raise RuntimeError("未记录到完整测量轮次，无法生成目标/反馈图")

    fig, axes = plt.subplots(
        feedback.shape[1],
        1,
        figsize=(15, 2.4 * feedback.shape[1]),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    colors = ("#4C78A8", "#F58518")
    for joint, ax in enumerate(axes):
        ax.set_ylabel(f"Joint {joint + 1}\nq (rad)")
        ax.grid(alpha=0.2)
        for round_index, (round_start, round_end, round_label) in enumerate(rounds):
            color = colors[min(round_index, len(colors) - 1)]
            inside = (times >= round_start) & (times <= round_end)
            local_time = times[inside] - round_start
            ax.plot(
                local_time,
                feedback[inside, joint],
                color=color,
                linewidth=1.0,
                label=f"{round_label} feedback" if joint == 0 else None,
            )
            ax.plot(
                local_time,
                targets[inside, joint],
                color=color,
                linewidth=1.0,
                linestyle="--",
                drawstyle="steps-post",
                label=f"{round_label} target/ref" if joint == 0 else None,
            )
    axes[0].set_title(
        "Overlaid motor position target/reference and feedback by measurement round\n"
        "solid = feedback, dashed step = target/reference"
    )
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Time since each measurement round started (s)")

    output = Path.cwd() / f"payload_estimation_position_target_feedback_{time.strftime('%Y%m%d_%H%M%S')}.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return output


def estimate_load(
    arm,
    empty: list[TorqueSample],
    loaded: list[TorqueSample],
    frame: str,
) -> tuple[np.ndarray, float, float, list[float]]:
    """由多姿态力矩差估计 TCP 外力、质量和拟合残差。"""
    force_blocks: list[np.ndarray] = []
    gravity_signatures: list[np.ndarray] = []
    torque_deltas: list[np.ndarray] = []
    masses_by_pose: list[float] = []
    gravity_force_per_kg = np.array([0.0, 0.0, -GRAVITY])

    for empty_sample, load_sample in zip(empty, loaded):
        q_error = float(np.max(np.abs(load_sample.q - empty_sample.q)))
        if q_error > 0.03:
            raise RuntimeError(
                f"两轮实际关节角最大相差 {q_error:.4f} rad，无法可靠作差"
            )
        q = 0.5 * (empty_sample.q + load_sample.q)
        jacobian_linear = np.asarray(arm.get_jac(q, frame), dtype=float)[:3, :]
        # 静力平衡：电机力矩增量 = -J_v^T f_ext。
        force_map = -jacobian_linear.T
        signature = force_map @ gravity_force_per_kg
        delta = load_sample.tau - empty_sample.tau
        force_blocks.append(force_map)
        gravity_signatures.append(signature)
        torque_deltas.append(delta)
        denom = float(signature @ signature)
        masses_by_pose.append(float(signature @ delta / denom) if denom > 1e-12 else float("nan"))

    force_matrix = np.vstack(force_blocks)
    signature_all = np.concatenate(gravity_signatures)
    delta_all = np.concatenate(torque_deltas)

    force_estimate, *_ = np.linalg.lstsq(force_matrix, delta_all, rcond=None)
    denom_all = float(signature_all @ signature_all)
    if denom_all <= 1e-12:
        raise RuntimeError("测试姿态对竖直负载不敏感，无法估计质量")
    mass_estimate = float(signature_all @ delta_all / denom_all)
    predicted = signature_all * mass_estimate
    residual_rmse = float(np.sqrt(np.mean((delta_all - predicted) ** 2)))

    return force_estimate, mass_estimate, residual_rmse, masses_by_pose


def main() -> None:
    """执行空载采样、负载采样和多姿态载荷估计。"""
    args = parse_args()

    with joyArm(args.model) as arm:
        if arm.connect_arm() is not True:
            raise RuntimeError("arm 连接失败，请检查机械臂电源、串口和总线")
        if arm.connect_end() is not True:
            raise RuntimeError("夹爪连接失败，请检查末端电机和共享总线")
        if arm.enable_end() != 1:
            raise RuntimeError("夹爪使能失败")
        if arm.n_arm != 6:
            raise RuntimeError(
                f"本章 JoyArm 实验使用六轴测试姿态，当前型号为 {arm.n_arm} 轴"
            )

        q_home = np.asarray(arm.home_arm, dtype=float)
        # home 作每个姿态的共同起点，不参与测量，用一致接近方向减少回差。
        poses = [
            q_home + np.array([0.0, -0.15, +0.15, 0.0, 0.0, 0.0]),
            q_home + np.array([0.0, +0.15, -0.15, 0.0, 0.0, 0.0]),
            q_home + np.array([0.0, -0.10, -0.10, 0.0, 0.0, 0.0]),
            q_home + np.array([0.0, -0.20, +0.10, 0.0, 0.0, 0.0]),
            q_home + np.array([0.0, +0.10, -0.20, 0.0, 0.0, 0.0]),
        ]
        limits = arm.joint_limits_soft_arm
        for q in poses:
            if np.any(q < limits.q_min) or np.any(q > limits.q_max):
                raise RuntimeError(f"测试姿态超出软限位：{fmt(q)}")

        print(f"型号：{args.model}；末端帧：{arm.get_config()['joyarm']['frame_end']}")
        print("home 作为每个姿态的共同起点；各姿态采样后先回 home，再以相同方向接近下一姿态。")
        print(
            f"运动设置：关节目标直传，最小等待 {args.move_seconds:.1f} s，"
            f"到位后静置 {args.settle_seconds:.1f} s，再采样 {args.sample_seconds:.1f} s。"
        )
        confirm = input(
            "确认 TCP 当前无附加负载、工作范围已清空，输入 yes 开始："
        ).strip()
        if confirm != "yes":
            print("未确认，实验取消。")
            return

        prepare_arm_for_fsm(arm)
        if not arm.set_traj_solver("single_joint_direct_traj_planner"):
            raise RuntimeError("型号配置未提供 single_joint_direct_traj_planner")
        trace = TorqueTrace(arm)
        trace.start()
        try:
            arm.start_motion_fsm()
            if not arm.wait_for_motion_state(MotionState.MOTION, timeout=10.0):
                raise RuntimeError("FSM 未能进入 MOTION")
            print("第一轮空载测量前，夹爪将空夹闭合，使夹爪状态保持一致。")
            move_gripper(arm, "close")
            print(f"FSM 已进入 MOTION，在 home 等待 {args.warmup_seconds:.1f} s，使力矩基线稳定。")
            time.sleep(args.warmup_seconds)

            empty = measure_round(
                arm,
                poses,
                q_home,
                "第一轮空载姿态",
                "Round 1 empty",
                args.move_seconds,
                args.settle_seconds,
                args.sample_seconds,
                trace,
            )
            if args.zero_check:
                print(
                    "\n第一轮采样完成，机械臂已回到 home。"
                    "第二轮继续保持 TCP 空载，用于测量零点误差。"
                )
                confirm = input("确认仍为空载，输入 yes 继续：").strip()
            else:
                print("夹爪即将张开，请保持机械臂周围安全。")
                move_gripper(arm, "open")
                print(
                    "\n空载采样完成，机械臂已回到 home 并保持位置。\n"
                    "请把负载放入夹爪；不要拉扯机械臂或线束。"
                )
                confirm = input("负载已放稳，输入 yes 闭合夹爪：").strip()
            if confirm != "yes":
                print("未确认第二轮实验条件，结束实验。")
                trace.stop()
                trace_path = plot_torque_trace(trace)
                print(f"已保存中止前的全过程力矩曲线：{trace_path}")
                position_path = plot_position_target_feedback(trace)
                print(f"已保存中止前的目标/位置反馈曲线：{position_path}")
                return
            if not args.zero_check:
                move_gripper(arm, "close", allow_contact=True)
            print(f"第二轮开始前继续在 home 静置 {args.settle_seconds:.1f} s。")
            time.sleep(args.settle_seconds)

            second_round = measure_round(
                arm,
                poses,
                q_home,
                "第二轮空载姿态" if args.zero_check else "负载姿态",
                "Round 2 empty" if args.zero_check else "Round 2 loaded",
                args.move_seconds,
                args.settle_seconds,
                args.sample_seconds,
                trace,
            )
            trace.stop()

            trace_path = plot_torque_trace(trace)
            print(f"\n全过程六电机力矩曲线已保存：{trace_path}")
            position_path = plot_position_target_feedback(trace)
            print(f"全过程六电机目标/位置反馈曲线已保存：{position_path}")

            figure_path = plot_joint_samples(
                empty,
                second_round,
                "empty" if args.zero_check else "loaded",
            )
            print(f"\n各关节变化曲线已保存：{figure_path}")

            frame = str(arm.get_config()["joyarm"]["frame_end"])
            force, mass, rmse, masses_by_pose = estimate_load(
                arm, empty, second_round, frame
            )

            print("\n================ 关节力矩差 ================")
            for index, (empty_sample, second_sample, pose_mass) in enumerate(
                zip(empty, second_round, masses_by_pose), start=1
            ):
                delta = second_sample.tau - empty_sample.tau
                print(
                    f"姿态 {index}: Δtau = {fmt(delta)} N·m；"
                    f"单姿态质量估计 = {pose_mass:+.4f} kg"
                )

            print("\n================ 多姿态估计 ================")
            print(f"TCP 外力估计 [Fx, Fy, Fz] = {fmt(force)} N")
            print(f"竖直重力模型拟合质量      = {mass:+.4f} kg")
            print(f"关节力矩拟合 RMSE          = {rmse:.4f} N·m")
            pose_masses = np.asarray(masses_by_pose, dtype=float)
            pose_mass_median = float(np.nanmedian(pose_masses))
            pose_mass_deviation = float(np.nanmax(np.abs(pose_masses - pose_mass_median)))
            result_valid = (
                np.all(np.isfinite(pose_masses))
                and rmse <= MAX_FIT_RMSE
                and pose_mass_deviation <= MAX_POSE_MASS_DEVIATION
            )
            print(f"单姿态质量最大偏离中值    = {pose_mass_deviation:.4f} kg")
            if not result_valid:
                print(
                    "判定：本次结果无效，不应解释为末端质量。\n"
                    f"要求 RMSE ≤ {MAX_FIT_RMSE:.2f} N·m，且单姿态质量最大偏离中值 "
                    f"≤ {MAX_POSE_MASS_DEVIATION:.2f} kg；请重新测量并检查异常姿态的力矩基线。"
                )
            else:
                print("判定：五组姿态的一致性检查通过。")
                if args.zero_check:
                    print(
                        f"两轮均为空载：本次实验等效质量零偏 = {abs(mass):.4f} kg。\n"
                        "它反映这一次往返中的力矩基线变化，不能当作真实负载。"
                    )
            if args.known_mass is not None and result_valid:
                relative_error = abs(mass - args.known_mass) / args.known_mass * 100.0
                print(
                    f"称量质量 = {args.known_mass:.4f} kg；"
                    f"相对误差 = {relative_error:.1f}%"
                )
            if result_valid and mass < 0.0:
                print(
                    "提示：拟合质量为负。若第二轮实际仍为空载，它表示带符号的零点漂移；"
                    "若第二轮确实安装了负载，再检查力矩反馈方向和安装过程。"
                )
            print(
                "解释：质量估计假设载荷主要产生竖直重力，且作用点接近 TCP；"
                "RMSE 越小、五个单姿态结果越接近，结果越可信。"
            )

            if not args.zero_check:
                input("机械臂当前保持在 home；请托住负载，按 Enter 张开夹爪：")
                move_gripper(arm, "open")
                input("请取走负载，完成后按 Enter 回零失能：")
            else:
                move_gripper(arm, "open")
            print("实验完成：机械臂已执行回零失能。")
        finally:
            trace.stop()
            arm.stop_motion_fsm()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C：正在安全退出。")
    except RuntimeError as error:
        print(f"\n实验终止：{error}")
