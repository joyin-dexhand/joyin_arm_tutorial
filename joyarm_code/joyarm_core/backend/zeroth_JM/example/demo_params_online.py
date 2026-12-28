"""
在线参数读写与实时遥测查询演示（RAM — seq=0x0D）

用法:
  python demo_params_online.py              # 默认电机
  python demo_params_online.py m1           # 指定单台
  python demo_params_online.py m1 m2 m3     # 指定多台

说明:
  - 在运控模式下（如速度模式 0x06），支持免切模式实时读写 RAM 动力学参数
  - 支持直接读取综合状态字 (addr=192) 与高精度运行态遥测 (addr=193~213):
      * 192: 综合状态字 (flags, warning, error, mode)
      * 196: 实时母线电压 (单位 0.01V, 如 2400=24.00V)
      * 197: 实时 Iq 滤波电流 (mA)
      * 198: 实时转速均值 (RPM)
      * 203: 当前闭环生效多圈位置反馈 (counts)
      * 207~209: MOSFET / 电机线圈 / MCU 结温 (℃)
      * 210: 位置跟踪动态误差 (counts)
  - 全程保持运控状态，无需切入 EEPROM 模式
"""

from __future__ import annotations

import time

from bootstrap import RamAddr, open_motors_api, resolve_cli_motors


def parse_status_code(code: int) -> str:
    flags = (code >> 24) & 0xFF
    warn = (code >> 16) & 0xFF
    err = (code >> 8) & 0xFF
    mode = code & 0xFF
    enc_sel = "减速器端" if (flags & 0x08) else "电机端"
    return f"模式=0x{mode:02X}, 错误=0x{err:02X}, 告警=0x{warn:02X}, 编码器={enc_sel}"


def main() -> int:
    channel, motor_names = resolve_cli_motors()
    hub = open_motors_api(channel, motor_names=motor_names)
    names = hub.motor_names
    single = hub.motor_count == 1
    print(f"[在线参数与遥测] motors={names}")

    # 使能速度模式（验证运控中免切模式直读）
    hub.enable_all(6)  # RunningMode.PROFILE_VELOCITY_MODE
    hub.refresh_motor_feedback(timeout_s=2.0)

    # 1. 动力学控制环路增益参数 (0..8 float)
    pid_addrs = [
        (RamAddr.CURRENT_P, "CURRENT_P (电流环Kp)"),
        (RamAddr.CURRENT_I, "CURRENT_I (电流环Ki)"),
        (RamAddr.POSITION_P, "POSITION_P (位置环Kp)"),
    ]

    # 2. 运行态状态字与高精度遥测寄存器 (192..213 / 0xC0..0xD5)
    telemetry_addrs = [
        (RamAddr.STATUS_CODE, "综合状态字 [flags, warn, err, mode]"),
        (RamAddr.BUS_VOLTAGE, "实时母线供电电压 (0.01V)"),
        (RamAddr.BUS_CURRENT, "实时滤波电流 Iq (mA)"),
        (RamAddr.VELOCITY_FB, "实时转速均值 (RPM)"),
        (RamAddr.SELECTED_POSITION_FB, "闭环生效位置反馈 (counts)"),
        (RamAddr.MOSFET_TEMP, "功率 MOSFET 逆变桥温度 (℃)"),
        (RamAddr.MOTOR_TEMP, "电机定子绕组温度 (℃)"),
        (RamAddr.MCU_TEMP, "主控单片机结温 (℃)"),
        (RamAddr.POSITION_ERR, "位置跟踪动态误差 (counts)"),
    ]

    try:
        for name in names:
            m = hub.get_motor(name)
            print(f"\n[在线参数] {name}: 1. 读取控制环增益 (RAM)...")
            for addr, label in pid_addrs:
                r = m.read_ram(int(addr), timeout_s=0.5)
                if r is not None:
                    print(f"  {label} (addr={int(addr)}) = {r.value:.4f}")
                else:
                    print(f"  {label}: 无响应")

            print(f"\n[在线遥测] {name}: 2. 运控中免切模式直读实时遥测 (addr 192~213)...")
            for addr, label in telemetry_addrs:
                r = m.read_ram(int(addr), timeout_s=0.5)
                if r is not None:
                    raw = int(r.value)
                    if addr == RamAddr.STATUS_CODE:
                        desc = parse_status_code(raw)
                        print(f"  {label} (addr={int(addr)}) = 0x{raw:08X} ({desc})")
                    elif addr == RamAddr.BUS_VOLTAGE:
                        volts = raw / 100.0
                        print(f"  {label} (addr={int(addr)}) = {raw} -> {volts:.2f} V")
                    else:
                        print(f"  {label} (addr={int(addr)}) = {raw}")
                else:
                    print(f"  {label}: 无响应")

            if single:
                print("\n[在线参数] 3. 动态在线调整 PID 并回读验证...")
                m.write_ram(int(RamAddr.CURRENT_P), 0.5)
                m.write_ram(int(RamAddr.CURRENT_I), 0.01)
                m.write_ram(int(RamAddr.POSITION_P), 20.0)
                time.sleep(0.05)
                for addr, label in pid_addrs:
                    r = m.read_ram(int(addr), timeout_s=0.5)
                    if r is not None:
                        print(f"  {label} 回读 = {r.value:.4f}")
    finally:
        hub.close()

    print("\n[在线参数与遥测] 完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
