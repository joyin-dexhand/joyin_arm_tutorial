"""
离线参数读写演示（EEPROM — 掉电保存）

用法:
  python demo_params_offline.py             # 默认电机
  python demo_params_offline.py m1          # 指定单台
  python demo_params_offline.py m1 m2 m3    # 指定多台

说明:
  - 进入 EEPROM 模式后读取固化参数
  - 地址均来自协议 EepromAddr（减速比 / 标定标志 / 零偏 / 位置限位等）
  - 多台时先全部切入 EEPROM 模式，减轻总线拥塞
"""

from __future__ import annotations

import time

from bootstrap import EepromAddr, RunningMode, open_motors_api, resolve_cli_motors


def _enter_eeprom(motor_api) -> None:
    motor_api.motor.enable(
        RunningMode.EEPROM_MODE,
        feedback_dlc=0,
        period_ms=0,
        variant_dlc=4,
        retries=3,
    )


def _read(motor_api, addr: int, timeout_s: float = 1.5, retries: int = 3):
    last = None
    for i in range(retries):
        fb = motor_api.read_eeprom(int(addr), timeout_s=timeout_s)
        if fb is not None and int(getattr(fb, "addr", -1)) == (int(addr) & 0xFF):
            return fb
        last = fb
        time.sleep(0.05 * (i + 1))
    return last


def main() -> int:
    channel, motor_names = resolve_cli_motors()
    hub = open_motors_api(channel, motor_names=motor_names)
    names = list(hub.motor_names)
    print(f"[离线参数] motors={names}")

    test_addrs = [
        (EepromAddr.CONST_REDUCE_RATIO, "减速比"),
        (EepromAddr.CONST_REDUCE_LINER, "减速器标定标志"),
        (EepromAddr.REDUCER_ENCODER_ZERO_BIAS, "编码器零偏"),
        (EepromAddr.VELOCITY_ACCELERATION, "速度加速度"),
        (EepromAddr.NEGATIVE_POSITION_LIMIT, "负向位置限位"),
        (EepromAddr.POSITIVE_POSITION_LIMIT, "正向位置限位"),
    ]

    try:
        print("[离线参数] 切换目标电机到 EEPROM 模式…")
        for name in names:
            _enter_eeprom(hub.get_motor(name))
        time.sleep(0.3)
        try:
            hub.get_motor(names[0]).bus.transport.flush_input()
        except Exception:
            pass

        for name in names:
            m = hub.get_motor(name)
            _enter_eeprom(m)
            time.sleep(0.1)
            print(f"\n[离线参数] {name} (id={m.motor_id}):")
            for addr, label in test_addrs:
                r = _read(m, int(addr))
                if r is not None:
                    print(f"  {label} (addr={int(addr)}) = {r.value}")
                else:
                    print(f"  {label} (addr={int(addr)}): 无响应")
    finally:
        hub.close()

    print("[离线参数] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
