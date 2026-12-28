"""
轮廓速度模式演示

用法:
  python demo_velocity.py                    # 默认电机
  python demo_velocity.py m1                 # 指定单台
  python demo_velocity.py m1 m2 m3           # 指定多台

说明:
  - 使用 ``open_motors_api()`` 自动适配单台 / 多台
  - 使能速度模式后循环发送速度指令
  - 通过 ``get_state(timeout_s)`` 阻塞等待硬件反馈
"""

from __future__ import annotations

import time

from bootstrap import open_motors_api, resolve_cli_motors


def main():
    channel, motor_names = resolve_cli_motors()
    hub = open_motors_api(channel, motor_names=motor_names)
    names = hub.motor_names
    n = hub.motor_count
    single = n == 1
    print(f"[速度模式] motors={names}")

    hub.enable_all(6)  # RunningMode.PROFILE_VELOCITY_MODE
    time.sleep(0.1)
    print("[速度模式] 已使能\n")

    targets = [2.0, 5.0, 0.0, -2.0, 0.0]
    for omega in targets:
        print(f"[速度模式] 目标速度 = {omega:.1f} rad/s")
        if single:
            m = hub.get_motor(names[0])
            m.set_velocity(omega, limit_torque=5.0)
        else:
            hub.set_velocity_cmd((omega, 5.0))

        states = hub.get_all_states(timeout_s=2.0)
        if single:
            s = states.get(names[0])
            if s:
                print(f"  -> ω={s.velocity:.3f} rad/s, τ={s.torque:.3f} Nm")
            else:
                print("  -> (无反馈)")
        else:
            for name in names:
                s = states.get(name)
                if s:
                    print(f"  {name}: ω={s.velocity:.3f} rad/s")
        time.sleep(0.8)

    hub.close()
    print("[速度模式] 完成")


if __name__ == "__main__":
    main()
