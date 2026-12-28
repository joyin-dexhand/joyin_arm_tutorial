"""
电流（转矩）模式演示

用法:
  python demo_current.py                     # 默认电机
  python demo_current.py m1                  # 指定单台
  python demo_current.py m1 m2 m3            # 指定多台

说明:
  - 使用 ``open_motors_api()`` 自动适配单台 / 多台
  - 使能电流模式后循环发送转矩指令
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
    print(f"[电流模式] motors={names}")

    hub.enable_all(5)  # RunningMode.CURRENT_MODE
    time.sleep(0.1)
    print("[电流模式] 已使能\n")

    for torque_nm in [0.01, 0.1, 0.2, 0.1, 0.0]:
        print(f"[电流模式] 目标转矩 = {torque_nm} Nm")
        hub.set_current_cmd(torque_nm)

        states = hub.get_all_states(timeout_s=2.0)
        if single:
            s = states.get(names[0])
            if s:
                print(f"  -> τ={s.torque:.3f} Nm, ω={s.velocity:.3f} rad/s")
            else:
                print("  -> (无反馈)")
        else:
            for name in names:
                s = states.get(name)
                if s:
                    print(f"  {name}: τ={s.torque:.3f} Nm, ω={s.velocity:.3f} rad/s")
        time.sleep(0.8)

    hub.close()
    print("[电流模式] 完成")


if __name__ == "__main__":
    main()
