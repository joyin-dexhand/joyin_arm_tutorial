"""一键标零（自动写零）：读取当前位置与旧零偏，计算新零偏并写入 EEPROM[36]。

用法:
  python demo_zero_set.py                       # ZerothCan + 默认电机 ID=4
  python demo_zero_set.py ZerothCan:0 4         # 指定端点与电机 ID
  python demo_zero_set.py COM17 1 serial_bridge # 串口桥

说明:
  - 写 EEPROM[36] REDUCER_ENCODER_ZERO_BIAS
  - 前置: CONST_REDUCE_LINER(addr=202) 须为 1 或 2（减速器已标定）
  - 标零会修改 EEPROM，执行前请确认电机处于已知参考位置
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

_EXAMPLE = Path(__file__).resolve().parent
_ROOT = _EXAMPLE.parent
for _p in (_EXAMPLE, _ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from core.zerth_canfd_protocol import EepromAddr, RunningMode
from core.zerth_sdk import ZerothBus, ZerothMotor


def eeprom_read_int(motor: ZerothMotor, addr: int, timeout_s: float = 0.8) -> int:
    fb = motor.read_eeprom(addr, timeout_s=timeout_s)
    if fb is None or fb.addr != (addr & 0xFF):
        raise TimeoutError(f"EEPROM read timeout: addr={addr}")
    return int(fb.value)


def csharp_mod(a: int, m: int) -> int:
    q = int(a / m)
    return a - q * m


def compute_new_zero_bias(current_position, old_bias, reduce_ratio) -> int:
    value2 = int(current_position) + int(old_bias)
    value_mod = csharp_mod(value2, 65536 * int(reduce_ratio))
    if value_mod > (32767 * reduce_ratio):
        value_mod = value_mod - 65536 * reduce_ratio
    if value_mod > (-32768 * reduce_ratio):
        value_mod = value_mod + 65536 * reduce_ratio
    return int(value_mod)


def main() -> int:
    port = sys.argv[1] if len(sys.argv) > 1 else "ZerothCan:0"
    motor_id = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    adapter = sys.argv[3] if len(sys.argv) > 3 else "serial_bridge"

    print(f"[自动写零] port={port} motor_id={motor_id}")

    with ZerothBus(port, adapter=adapter, motor_id_default=motor_id) as bus:
        motor = bus.register_motor(motor_id)
        try:
            motor.enable(RunningMode.EEPROM_MODE, feedback_dlc=0, period_ms=0)
            time.sleep(0.2)

            reduce_ratio = eeprom_read_int(motor, int(EepromAddr.CONST_REDUCE_RATIO))
            reduce_liner = eeprom_read_int(motor, int(EepromAddr.CONST_REDUCE_LINER))

            if reduce_ratio <= 0:
                raise RuntimeError(f"invalid reduce ratio: {reduce_ratio}")
            if reduce_liner not in (1, 2):
                raise RuntimeError(
                    f"reducer not calibrated: CONST_REDUCE_LINER={reduce_liner}"
                )

            current_position = eeprom_read_int(motor, int(EepromAddr.CONST_POSITION_FB))
            old_bias = eeprom_read_int(motor, int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS))

            new_bias = compute_new_zero_bias(current_position, old_bias, reduce_ratio)
            motor.write_eeprom(int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS), new_bias)
            time.sleep(0.1)

            confirm_bias = eeprom_read_int(motor, int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS))

            print("OK")
            print("reduce_ratio      =", reduce_ratio)
            print("reduce_liner      =", reduce_liner)
            print("current_position  =", current_position)
            print("old_bias          =", old_bias)
            print("new_bias_written  =", new_bias)
            print("new_bias_readback =", confirm_bias)
            if confirm_bias != new_bias:
                print("WARN: readback != written")
                return 2
            return 0
        except Exception as exc:
            print("FAIL:", exc)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
