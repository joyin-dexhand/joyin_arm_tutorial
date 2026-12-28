"""
多电机批量操作演示（MultiMotorAPI 完整功能展示）

用法:
  python demo_batch.py                      # 默认全部电机
  python demo_batch.py m1                   # 单台
  python demo_batch.py m1 m2 m3             # 指定多台

说明:
  - 展示 ``MultiMotorAPI`` 的完整批量操作接口
  - list / dict / 广播三种调度模式
  - ``start_background_io()`` + ``read_all_states_immediate()``
  - ``set_mit_all()`` / ``set_zero_all()``
  - 单台电机时降级为 per-motor 控制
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
    print(f"[批量操作] motors={names}")

    hub.enable_all(5)  # RunningMode.CURRENT_MODE
    time.sleep(0.1)
    hub.start_background_io(period_s=0.001, poll_timeout_s=0.001)
    time.sleep(0.02)

    # ── list 批量 ──
    currents = [(i + 1) * 0.2 for i in range(n)]
    print(f"\n[批量] set_current_cmd(list): {currents}")
    hub.set_current_cmd(currents)
    time.sleep(0.3)

    # ── dict 批量 ──
    d = {name: 0.3 for name in names[:1]} if n > 1 else {names[0]: 0.3}
    print(f"[批量] set_current_cmd(dict): {d}")
    hub.set_current_cmd(d)
    time.sleep(0.3)

    # ── 广播 ──
    print("[批量] set_current_cmd(广播): 0.0")
    hub.set_current_cmd(0.0)
    time.sleep(0.3)

    # ── 非阻塞批量读 → immediate cache ──
    states = hub.read_all_states_immediate()
    print("\n[批量] read_all_states_immediate:")
    for name in names:
        s = states.get(name)
        print(f"  {name}: {s}")

    # ── 批量读 → numpy（阻塞刷新） ──
    print(f"\n[批量] get_current_pos = {hub.get_current_pos()}")
    print(f"[批量] get_current_vel = {hub.get_current_vel()}")
    print(f"[批量] get_current_torque = {hub.get_current_torque()}")

    # ── set_zero_all ──
    print("\n[批量] 归零 (set_zero_all)")
    hub.set_zero_all()
    time.sleep(0.5)

    # ── 逐个关闭 ──
    for name in names:
        hub.get_motor(name).disable()
        print(f"[批量] {name}: disabled")

    hub.stop_background_io()
    hub.close()
    print("[批量操作] 完成")


if __name__ == "__main__":
    main()
