"""
MIT 模式演示（刚度 + 阻尼 + 位置 + 速度 + 前馈力矩）

用法:
  python demo_mit.py                         # 默认电机
  python demo_mit.py m1                      # 指定单台
  python demo_mit.py m1 m2 m3                # 指定多台

说明:
  - 使用 ``open_motors_api()`` 自动适配单台 / 多台
  - 使能 MIT 模式后循环发送阻抗控制指令
  - 重点规范：末尾两字节 ``kp_scale`` / ``kd_scale`` 是以 16 为基数（16 = 1.0x 基准增益）
    的在线 PD 缩放参数，不能传 1（传 1 仅 6.25% 极低刚度），用例中规范设为 16。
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
    print(f"[MIT模式] motors={names}")

    hub.enable_all(9)  # RunningMode.MIT_MODE
    time.sleep(0.1)
    print("[MIT模式] 已使能\n")

    # 重点：末尾两字节 kp_scale/kd_scale 以 16 为基准 (16 = 1.0x 基准增益)，严禁传 1 (传 1 仅 6.25% 极低刚度)
    kp_scale = 16  # 1.0x MIT_P 基准刚度
    kd_scale = 16  # 1.0x MIT_D 基准阻尼

    targets = [0.5, 1.0, 0.0, -0.5, 0.0]
    for theta in targets:
        print(f"[MIT模式] 目标位置 = {theta:.2f} rad (kp_scale={kp_scale}, kd_scale={kd_scale})")
        if single:
            m = hub.get_motor(names[0])
            m.set_mit(theta, 0.0, kp=0.09, kd=1.0, kp_scale=kp_scale, kd_scale=kd_scale)
        else:
            hub.set_mit_all(pos_cmd=[theta] * n, kp_scale=kp_scale, kd_scale=kd_scale)

        states = hub.get_all_states(timeout_s=2.0)
        if single:
            s = states.get(names[0])
            if s:
                print(f"  -> θ={s.position:.3f} rad, τ={s.torque:.3f} Nm")
            else:
                print("  -> (无反馈)")
        else:
            for name in names:
                s = states.get(name)
                if s:
                    print(f"  {name}: θ={s.position:.3f} rad")
        time.sleep(1.0)

    hub.close()
    print("[MIT模式] 完成")


if __name__ == "__main__":
    main()
