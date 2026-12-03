"""第六章展示：单关节闭环响应。

对比开环、P、PD 和 PID 的阶跃响应，并通过增益、扰动和阻尼预设观察
响应速度、超调和稳态误差。该脚本只做教学仿真，不连接真机。

运行：
    cd <仓库路径>/joyarm_code
    uv sync
    uv run python chapt/chapt6/chapt6_joint_pid_response_demo.py
    uv run python chapt/chapt6/chapt6_joint_pid_response_demo.py --headless
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Response:
    """单次仿真的时间、位置、速度、控制量和教学指标。"""

    t: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    u: np.ndarray
    overshoot: float
    steady_error: float
    settling_time: float
    damping_ratio: float
    saturation_ratio: float
    max_control: float


def simulate(mode: str = "PD", kp: float = 18.0, ki: float = 0.0, kd: float = 5.2,
             disturbance: float = -0.8, duration: float = 6.0, dt: float = 0.002) -> Response:
    """仿真含反馈噪声、控制延迟和力矩限幅的单关节。"""
    # 教学对象是带阻尼和弹性负载的单关节二阶模型。
    inertia, plant_damping, load_stiffness = 1.0, 0.6, 2.0
    torque_limit = 25.0
    delay_steps = max(1, round(0.012 / dt))
    target = 1.0
    mode = mode.upper()
    gains = {
        "开环": (0.0, 0.0, 0.0),
        "P": (kp, 0.0, 0.0),
        "PD": (kp, 0.0, kd),
        "PID": (kp, ki, kd),
    }
    if mode not in gains:
        raise ValueError(f"未知控制方式：{mode}")
    kp_eff, ki_eff, kd_eff = gains[mode]
    n = int(round(duration / dt)) + 1
    t = np.linspace(0.0, duration, n)
    q = np.zeros(n)
    dq = np.zeros(n)
    u = np.zeros(n)
    integral = 0.0
    saturated = 0

    # 每一拍先按控制律计算力矩，再用关节动力学积分得到下一拍状态。
    # load_stiffness * target 是已知模型前馈；disturbance 模拟未知恒定负载。
    for k in range(n - 1):
        # 确定性的高频测量纹波：便于重复观察高 Kd 对噪声的放大。
        q_measured = q[k] + 0.0015 * np.sin(2.0 * np.pi * 31.0 * t[k])
        dq_measured = dq[k] + 0.06 * np.sin(2.0 * np.pi * 31.0 * t[k])
        error = target - q_measured
        integral = float(np.clip(integral + error * dt, -4.0, 4.0))
        raw_control = load_stiffness * target + kp_eff * error + ki_eff * integral - kd_eff * dq_measured
        u[k] = float(np.clip(raw_control, -torque_limit, torque_limit))
        saturated += int(abs(raw_control) > torque_limit)
        applied_control = u[k - delay_steps] if k >= delay_steps else 0.0
        ddq = (applied_control + disturbance - plant_damping * dq[k] - load_stiffness * q[k]) / inertia
        dq[k + 1] = dq[k] + ddq * dt
        q[k + 1] = q[k] + dq[k + 1] * dt
    u[-1] = u[-2]

    # 指标与界面展示共用，避免图上结论和无界面输出采用两套算法。
    overshoot = max(0.0, 100.0 * (float(np.max(q)) - target) / target)
    steady_error = target - float(np.mean(q[-max(2, int(0.3 / dt)):]))
    in_band = np.abs(q - target) <= 0.02 * abs(target)
    settling_time = float("nan")
    for index in range(n):
        if bool(np.all(in_band[index:])):
            settling_time = float(t[index])
            break
    damping_ratio = (plant_damping + kd_eff) / (
        2.0 * np.sqrt(inertia * (load_stiffness + kp_eff))
    )
    return Response(
        t, q, dq, u, overshoot, steady_error, settling_time, damping_ratio,
        100.0 * saturated / max(1, n - 1), float(np.max(np.abs(u))),
    )


def print_headless() -> None:
    """打印四种控制方式的指标，供无图形环境验证。"""
    print("第六章 Demo｜单关节闭环响应")
    print("控制方式       阻尼比      超调/%      稳态误差/rad     饱和占比/%")
    for mode in ("开环", "P", "PD", "PID"):
        response = simulate(mode, ki=3.0)
        print(f"{mode:<8} {response.damping_ratio:10.3f} {response.overshoot:11.2f} "
              f"{response.steady_error:16.4f} {response.saturation_ratio:13.2f}")


def run_gui() -> None:
    """打开带连杆动画和实时曲线的 Matplotlib 交互窗口。"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.widgets import Button, RadioButtons, Slider

    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.sans-serif"] = [
            font_manager.FontProperties(fname=font_path).get_name(), "DejaVu Sans"
        ]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Droid Sans Fallback"]
    plt.rcParams["axes.unicode_minus"] = False

    figure = plt.figure(figsize=(13.5, 8.0), facecolor="#F4F6F8")
    arm_axes = figure.add_axes((0.05, 0.36, 0.30, 0.57), facecolor="white")
    position_axes = figure.add_axes((0.41, 0.59, 0.54, 0.34), facecolor="white")
    velocity_axes = figure.add_axes((0.41, 0.36, 0.54, 0.17), facecolor="white")
    info_axes = figure.add_axes((0.05, 0.27, 0.30, 0.07), facecolor="white")
    info_axes.axis("off")

    arm_axes.set_title("单关节运动")
    arm_axes.set_xlim(-0.25, 1.15)
    arm_axes.set_ylim(-0.25, 1.15)
    arm_axes.set_aspect("equal")
    arm_axes.set_xticks([])
    arm_axes.set_yticks([])
    arm_axes.grid(True, color="#E4E8EC", linewidth=0.8)
    arm_axes.plot(0.0, 0.0, "o", color="#25313C", markersize=12)
    target_q = 1.0
    arm_axes.plot(
        [0.0, np.cos(target_q)], [0.0, np.sin(target_q)],
        "--", color="#F59E0B", linewidth=5, alpha=0.45, label="目标角度",
    )
    (arm_line,) = arm_axes.plot([], [], color="#1677FF", linewidth=8, solid_capstyle="round", label="实际角度")
    (tip_point,) = arm_axes.plot([], [], "o", color="#E5484D", markersize=9)
    (error_arc,) = arm_axes.plot([], [], color="#E5484D", linewidth=2.0)
    arm_axes.legend(loc="upper left", frameon=False)

    position_axes.set_title("位置响应（随动画实时绘制）")
    position_axes.set_ylabel("关节位置 / rad")
    position_axes.tick_params(axis="x", labelbottom=False)
    velocity_axes.set_title("关节速度")
    velocity_axes.set_xlabel("时间 / s")
    velocity_axes.set_ylabel("rad/s")
    control_axes = velocity_axes.twinx()
    control_axes.set_ylabel("控制力矩 / N·m", color="#7C3AED")
    control_axes.tick_params(axis="y", colors="#7C3AED")
    control_axes.set_ylim(-27.5, 27.5)
    for axes in (position_axes, velocity_axes):
        axes.grid(True, color="#D9DEE3", linewidth=0.8, alpha=0.8)
    (position_line,) = position_axes.plot([], [], color="#1677FF", linewidth=2.2, label="实际位置")
    position_axes.axhline(target_q, color="#F59E0B", linestyle="--", linewidth=1.6, label="目标位置")
    position_axes.legend(frameon=False)
    (velocity_line,) = velocity_axes.plot([], [], color="#12A594", linewidth=2.0)
    (control_line,) = control_axes.plot([], [], color="#7C3AED", linewidth=1.2, alpha=0.72, label="控制力矩")

    mode_axes = figure.add_axes((0.05, 0.055, 0.10, 0.16), facecolor="white")
    mode_radio = RadioButtons(mode_axes, ("开环", "P", "PD", "PID"), active=2)
    speed_axes = figure.add_axes((0.17, 0.055, 0.09, 0.13), facecolor="white")
    speed_radio = RadioButtons(speed_axes, ("0.5×", "1×", "2×"), active=1)

    slider_specs = (
        ("Kp", 0.0, 120.0, 18.0),
        ("Ki", 0.0, 40.0, 3.0),
        ("Kd", 0.0, 30.0, 5.2),
        ("扰动力矩", -2.0, 2.0, -0.8),
    )
    sliders = {}
    for index, (name, low, high, value) in enumerate(slider_specs):
        axes = figure.add_axes((0.35, 0.23 - index * 0.052, 0.31, 0.024), facecolor="#E8EDF2")
        sliders[name] = Slider(axes, name, low, high, valinit=value)

    preset_buttons = {}
    for index, (name, target_zeta) in enumerate((("欠阻尼", 0.35), ("临界阻尼", 1.0), ("过阻尼", 1.5))):
        axes = figure.add_axes((0.70 + index * 0.085, 0.19, 0.075, 0.045))
        preset_buttons[name] = (Button(axes, name), target_zeta)
    start_axes = figure.add_axes((0.70, 0.095, 0.105, 0.055))
    reset_axes = figure.add_axes((0.83, 0.095, 0.105, 0.055))
    start_button = Button(start_axes, "开始")
    reset_button = Button(reset_axes, "重置")
    figure.text(0.35, 0.018, "灰色滑块表示该参数不参与当前控制律", color="#69737D", fontsize=9.5)

    state = {
        "response": None,
        "index": 0,
        "running": False,
        "speed": 1.0,
    }

    def set_slider_enabled(name, enabled):
        """禁用并灰显当前控制方式不使用的参数。"""
        slider = sliders[name]
        slider.set_active(enabled)
        text_color = "#25313C" if enabled else "#AAB1B8"
        slider.label.set_color(text_color)
        slider.valtext.set_color(text_color)
        slider.ax.set_facecolor("#E8EDF2" if enabled else "#F1F2F3")
        slider.poly.set_alpha(1.0 if enabled else 0.22)
        slider.track.set_alpha(1.0 if enabled else 0.35)
        slider._handle.set_alpha(1.0 if enabled else 0.28)

    def update_slider_states():
        used = {
            "开环": set(),
            "P": {"Kp"},
            "PD": {"Kp", "Kd"},
            "PID": {"Kp", "Ki", "Kd"},
        }[mode_radio.value_selected]
        for name in ("Kp", "Ki", "Kd"):
            set_slider_enabled(name, name in used)
        set_slider_enabled("扰动力矩", True)

    def recompute(_=None):
        update_slider_states()
        state["response"] = simulate(
            mode_radio.value_selected,
            kp=sliders["Kp"].val,
            ki=sliders["Ki"].val,
            kd=sliders["Kd"].val,
            disturbance=sliders["扰动力矩"].val,
        )
        state["index"] = 0
        state["running"] = False
        start_button.label.set_text("开始")
        response = state["response"]
        position_axes.set_xlim(response.t[0], response.t[-1])
        position_axes.set_ylim(
            min(-0.1, float(np.min(response.q)) - 0.08),
            max(1.2, float(np.max(response.q)) + 0.08),
        )
        velocity_axes.set_xlim(response.t[0], response.t[-1])
        vmax = max(0.2, float(np.max(np.abs(response.dq))) * 1.1)
        velocity_axes.set_ylim(-vmax, vmax)
        draw_frame()
        figure.canvas.draw_idle()

    def draw_frame():
        response = state["response"]
        index = min(int(state["index"]), len(response.t) - 1)
        q_now = float(response.q[index])
        x_tip, y_tip = np.cos(q_now), np.sin(q_now)
        arm_line.set_data([0.0, x_tip], [0.0, y_tip])
        tip_point.set_data([x_tip], [y_tip])
        arc_angles = np.linspace(min(q_now, target_q), max(q_now, target_q), 40)
        error_arc.set_data(0.28 * np.cos(arc_angles), 0.28 * np.sin(arc_angles))
        position_line.set_data(response.t[:index + 1], response.q[:index + 1])
        velocity_line.set_data(response.t[:index + 1], response.dq[:index + 1])
        control_line.set_data(response.t[:index + 1], response.u[:index + 1])

        damping_name = "欠阻尼" if response.damping_ratio < 0.98 else (
            "临界附近" if response.damping_ratio <= 1.05 else "过阻尼"
        )
        info_axes.clear()
        info_axes.axis("off")
        info_axes.text(
            0.02, 0.67,
            f"t={response.t[index]:.2f} s｜q={q_now:.3f} rad｜误差={target_q - q_now:+.3f} rad",
            fontsize=11,
        )
        info_axes.text(
            0.02, 0.18,
            f"ζ={response.damping_ratio:.3f}（{damping_name}）｜超调={response.overshoot:.1f}%｜"
            f"稳态误差={response.steady_error:.4f} rad｜力矩饱和={response.saturation_ratio:.1f}%",
            fontsize=10.5,
        )

    def toggle(_event):
        if state["index"] >= len(state["response"].t) - 1:
            state["index"] = 0
        state["running"] = not state["running"]
        start_button.label.set_text("暂停" if state["running"] else "继续")
        figure.canvas.draw_idle()

    def reset(_event):
        state["index"] = 0
        state["running"] = False
        start_button.label.set_text("开始")
        draw_frame()
        figure.canvas.draw_idle()

    def change_speed(label):
        state["speed"] = {"0.5×": 0.5, "1×": 1.0, "2×": 2.0}[label]

    def apply_damping_preset(target_zeta):
        """切换到 PD，并按当前 Kp 反算目标阻尼比对应的 Kd。"""
        # 与 simulate 中的教学模型一致：J=1、固有阻尼 b=0.6、负载刚度 k=2。
        kd = 2.0 * target_zeta * np.sqrt(2.0 + sliders["Kp"].val) - 0.6
        mode_radio.set_active(2)  # 阻尼预设属于 PD；开环和 P 不使用 Kd。
        sliders["Kd"].set_val(float(np.clip(kd, sliders["Kd"].valmin, sliders["Kd"].valmax)))

    def animate():
        if not state["running"]:
            return
        response = state["response"]
        # 仿真步长为 2 ms；每 30 ms 刷新一次画面，按播放倍率推进。
        advance = max(1, round(0.03 * state["speed"] / (response.t[1] - response.t[0])))
        state["index"] = min(state["index"] + advance, len(response.t) - 1)
        draw_frame()
        if state["index"] >= len(response.t) - 1:
            state["running"] = False
            start_button.label.set_text("重播")
        figure.canvas.draw_idle()

    mode_radio.on_clicked(recompute)
    speed_radio.on_clicked(change_speed)
    for slider in sliders.values():
        slider.on_changed(recompute)
    for button, target_zeta in preset_buttons.values():
        button.on_clicked(lambda _event, value=target_zeta: apply_damping_preset(value))
    start_button.on_clicked(toggle)
    reset_button.on_clicked(reset)

    recompute()
    timer = figure.canvas.new_timer(interval=30)
    timer.add_callback(animate)
    timer.start()
    plt.show()


def main() -> None:
    """根据命令行参数选择图形展示或终端摘要。"""
    parser = argparse.ArgumentParser(description="第六章单关节闭环响应 Demo")
    parser.add_argument("--headless", action="store_true", help="不打开 GUI，仅打印典型响应指标")
    args = parser.parse_args()
    if args.headless:
        print_headless()
    else:
        run_gui()


if __name__ == "__main__":
    main()
