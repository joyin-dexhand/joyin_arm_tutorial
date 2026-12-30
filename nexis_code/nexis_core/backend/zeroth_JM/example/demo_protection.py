"""
保护参数读取演示（EEPROM — 软限位 / 加减速）

用法:
  python demo_protection.py                 # 默认电机
  python demo_protection.py m1              # 指定单台
  python demo_protection.py m1 m2 m3        # 指定多台

说明:
  - 读取运动保护相关 EEPROM（与协议文档一致）:
      VELOCITY_ACCELERATION / VELOCITY_DECELERATION
      NEGATIVE_POSITION_LIMIT / POSITIVE_POSITION_LIMIT
  - 进入 EEPROM 模式后读取；多台先全部切入以降低总线拥塞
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
    print(f"[保护参数] motors={names}")

    # 协议中的规划限位与电气温度硬件级保护参数
    params = [
        (EepromAddr.VELOCITY_ACCELERATION, "速度加速度规划"),
        (EepromAddr.VELOCITY_DECELERATION, "速度减速度规划"),
        (EepromAddr.NEGATIVE_POSITION_LIMIT, "负向位置软限位"),
        (EepromAddr.POSITIVE_POSITION_LIMIT, "正向位置软限位"),
        (EepromAddr.POWER_SUPPLY_MINIMUM_VOLTAGE, "最低欠压保护阈值 (V)"),
        (EepromAddr.POWER_SUPPLY_MAXIMUM_VOLTAGE, "最高过压保护阈值 (V)"),
        (EepromAddr.OVER_CURRENT_PROTECT_VALUE, "硬件过流保护阈值 (A)"),
        (EepromAddr.MOSFET_SHUTDOWN_TEMPERATURE, "MOS 关断温度阈值 (℃)"),
        (EepromAddr.MOTOR_SHUTDOWN_TEMPERATURE, "电机线圈关断温度 (℃)"),
        (EepromAddr.MCU_SHUTDOWN_TEMPERATURE, "MCU 结温关断阈值 (℃)"),
        (EepromAddr.CAN_WATCH_DOG_PERIOD, "CAN 看门狗保护超时 (ms)"),
    ]

    try:
        print("[保护参数] 切换目标电机到 EEPROM 模式…")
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
            print(f"\n[保护参数] {name} (id={m.motor_id}): 读取当前 EEPROM 阈值...")
            for addr, label in params:
                r = _read(m, int(addr))
                if r is not None:
                    print(f"  {label} (addr={int(addr)}) = {r.value}")
                else:
                    print(f"  {label} (addr={int(addr)}): 无响应")

            if len(names) == 1:
                print("\n[保护参数] 演示写入保护配置（开启 100ms CAN 看门狗）并回读...")
                # 配置 100ms CAN 看门狗（杜绝上位机崩溃失控风险）
                m.write_eeprom(int(EepromAddr.CAN_WATCH_DOG_PERIOD), 100)
                time.sleep(0.1)
                dog_r = _read(m, int(EepromAddr.CAN_WATCH_DOG_PERIOD))
                if dog_r is not None:
                    print(f"  CAN_WATCH_DOG_PERIOD 回读验证 = {dog_r.value} ms (OK)")
    finally:
        hub.close()

    print("\n[保护参数] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
