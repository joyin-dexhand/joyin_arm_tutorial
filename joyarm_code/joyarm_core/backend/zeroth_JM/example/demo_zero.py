"""
零位设置演示 — 将当前机械位置记为减速器编码器零位（自动写零）

用法:
  python demo_zero.py                       # 配置里该通道全部电机
  python demo_zero.py m1                    # 指定单台
  python demo_zero.py m1 m2 m3              # 指定多台

说明:
  - 进入 EEPROM 模式，读当前位置/旧零偏，计算新零偏写入 EEPROM[36]
    （REDUCER_ENCODER_ZERO_BIAS）
  - 前置条件: CONST_REDUCE_LINER(addr=202) 须为 1 或 2（减速器已标定）
  - 未标定电机将跳过并提示，不中断其余电机
  - 写零后建议 MCU 复位或重新上电使零位生效
"""

from __future__ import annotations

import time

from bootstrap import EepromAddr, RunningMode, open_motors_api, resolve_cli_motors


def _eeprom_read_int(motor_api, addr: int, timeout_s: float = 1.5, retries: int = 3) -> int:
    last_err: Exception | None = None
    target = int(addr) & 0xFF
    for attempt in range(max(1, retries)):
        try:
            fb = motor_api.read_eeprom(int(addr), timeout_s=timeout_s)
            if fb is not None and int(getattr(fb, "addr", -1)) == target:
                return int(fb.value)
            last_err = TimeoutError(f"EEPROM read timeout: addr={int(addr)}")
        except Exception as exc:
            last_err = exc
        time.sleep(0.05 * (attempt + 1))
    raise last_err or TimeoutError(f"EEPROM read timeout: addr={int(addr)}")


def _csharp_mod(a: int, m: int) -> int:
    return a - int(a / m) * m


def _compute_new_zero_bias(current_position: int, old_bias: int, reduce_ratio: int) -> int:
    value2 = int(current_position) + int(old_bias)
    value_mod = _csharp_mod(value2, 65536 * int(reduce_ratio))
    if value_mod > (32767 * reduce_ratio):
        value_mod = value_mod - 65536 * reduce_ratio
    if value_mod > (-32768 * reduce_ratio):
        value_mod = value_mod + 65536 * reduce_ratio
    return int(value_mod)


def _enter_eeprom_mode(motor_api) -> None:
    motor_api.motor.enable(
        RunningMode.EEPROM_MODE,
        feedback_dlc=0,
        period_ms=0,
        variant_dlc=4,
        retries=3,
    )


def _set_zero_one(name: str, motor_api) -> bool:
    """对单台电机执行自动写零。成功返回 True，跳过/失败返回 False。"""
    _enter_eeprom_mode(motor_api)
    time.sleep(0.15)

    reduce_ratio = _eeprom_read_int(motor_api, int(EepromAddr.CONST_REDUCE_RATIO))
    reduce_liner = _eeprom_read_int(motor_api, int(EepromAddr.CONST_REDUCE_LINER))

    if reduce_ratio <= 0:
        print(f"[零位设置] {name}: 跳过 — 无效减速比 reduce_ratio={reduce_ratio}")
        return False
    if reduce_liner not in (1, 2):
        print(
            f"[零位设置] {name}: 跳过 — 减速器未标定 "
            f"(CONST_REDUCE_LINER={reduce_liner}，需为 1 或 2)"
        )
        return False

    current_position = _eeprom_read_int(motor_api, int(EepromAddr.CONST_POSITION_FB))
    old_bias = _eeprom_read_int(motor_api, int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS))
    new_bias = _compute_new_zero_bias(current_position, old_bias, reduce_ratio)

    motor_api.write_eeprom(int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS), new_bias)
    time.sleep(0.1)
    confirm = _eeprom_read_int(motor_api, int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS))

    print(
        f"[零位设置] {name}: OK  "
        f"pos={current_position}  old_bias={old_bias}  "
        f"new_bias={new_bias}  readback={confirm}"
    )
    if confirm != new_bias:
        print(f"[零位设置] {name}: WARN 回读与写入不一致")
        return False
    return True


def main() -> int:
    channel, motor_names = resolve_cli_motors()
    hub = open_motors_api(channel, motor_names=motor_names)
    names = list(hub.motor_names)
    print(f"[零位设置] motors={names}")

    ok_n = 0
    skip_n = 0
    try:
        # 先让本批电机全部退出周期反馈，减轻总线拥塞，避免 EEPROM 应答被冲掉
        print("[零位设置] 切换全部目标电机到 EEPROM 模式…")
        for name in names:
            try:
                _enter_eeprom_mode(hub.get_motor(name))
            except Exception as exc:
                print(f"[零位设置] {name}: 进入 EEPROM 模式失败: {exc}")
        time.sleep(0.3)
        try:
            # 同一通道共享 transport，清一次即可
            hub.get_motor(names[0]).bus.transport.flush_input()
        except Exception:
            pass

        for name in names:
            m = hub.get_motor(name)
            try:
                if _set_zero_one(name, m):
                    ok_n += 1
                else:
                    skip_n += 1
            except Exception as exc:
                skip_n += 1
                print(f"[零位设置] {name}: FAIL {exc}")
    finally:
        hub.close()

    print(f"[零位设置] 完成: 成功 {ok_n}, 跳过/失败 {skip_n}（建议复位或重新上电生效）")
    return 0 if skip_n == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
