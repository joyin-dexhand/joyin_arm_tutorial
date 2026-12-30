"""
轮廓位置模式演示（实时规划轨迹发送与历史最新反馈读取）

用法:
  python demo_position.py                    # 默认电机
  python demo_position.py m1                 # 指定单台
  python demo_position.py m1 m2 m3           # 指定多台

说明:
  - 使用 ``open_motors_api()`` 自动适配单台 / 多台
  - 实时发送一段平滑规划位置轨迹（如正弦波运动）
  - 启动 ``start_background_io()`` 持续刷新缓存
  - 控制循环中只下发位置指令并用 ``get_all_states_immediate()`` 非阻塞读取
"""

from __future__ import annotations

import math
import time

from bootstrap import open_motors_api, resolve_cli_motors


def main():
    channel, motor_names = resolve_cli_motors()
    hub = open_motors_api(channel, motor_names=motor_names)
    names = hub.motor_names
    n = hub.motor_count
    single = n == 1
    print(f"[位置模式] motors={names}")

    hub.enable_all(7, period_ms=2)  # RunningMode.PROFILE_POSITION_MODE，2ms 反馈周期
    time.sleep(0.1)
    # 启动后台 IO，让 immediate 接口持续拿到更新后的 latest 缓存
    hub.start_background_io(period_s=0.001, poll_timeout_s=0.001)
    time.sleep(0.02)
    print("[位置模式] 已使能，后台 IO 已启动，开始实时发送规划轨迹并读取最新缓存...\n")

    # 轨迹规划参数：正弦轨迹 Amplitude * sin(2 * pi * frequency * t)
    amplitude = 0.5    # 振幅 rad
    frequency = 0.2    # 频率 Hz (周期 5s)
    control_dt = 0.01  # 10ms 控制周期 (100Hz)
    total_time = 5.0   # 总运动时长 5 秒
    total_steps = int(total_time / control_dt)

    try:
        for step in range(total_steps):
            t = step * control_dt
            # 1. 实时计算规划位置
            target_theta = amplitude * math.sin(2 * math.pi * frequency * t)

            # 2. 发送位置指令
            if single:
                m = hub.get_motor(names[0])
                m.set_position(target_theta, limit_velocity=10.0, limit_torque=5.0)
            else:
                hub.set_position_cmd([(target_theta, 10.0, 5.0)] * n)

            # 3. 非阻塞读取最新缓存并打印
            states = hub.get_all_states_immediate()
            now = time.monotonic()

            if single:
                s = states.get(names[0])
                fb_pos = s.position if s and s.position is not None else float("nan")
                age_ms = (
                    (now - s.recv_mono_s) * 1000.0
                    if s and s.recv_mono_s is not None
                    else float("nan")
                )
                print(
                    f"t={t:5.2f}s | 指令目标={target_theta:+.4f} rad | "
                    f"最新反馈={fb_pos:+.4f} rad | age={age_ms:5.1f}ms"
                )
            else:
                fb_str = ", ".join(
                    [
                        f"{name}: {states[name].position:+.4f}"
                        for name in names
                        if name in states and states[name].position is not None
                    ]
                )
                print(
                    f"t={t:5.2f}s | 指令目标={target_theta:+.4f} rad | 最新反馈: [{fb_str}]"
                )

            time.sleep(control_dt)

    except KeyboardInterrupt:
        print("\n[位置模式] 用户打断运行")

    finally:
        hub.stop_background_io()
        hub.close()
        print("[位置模式] 完成，已关闭连接")


if __name__ == "__main__":
    main()
