"""硬件链路诊断：确认配置解析、USB 打开、CAN 收发。

用法（在 example 目录）:
  python diag_hardware.py
  python diag_hardware.py m4
  python diag_hardware.py --channel 1
  python diag_hardware.py --sniff 5
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_EXAMPLE = Path(__file__).resolve().parent
_ROOT = _EXAMPLE.parent
for p in (_EXAMPLE, _ROOT):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from hardware import (  # noqa: E402
    active_config_path,
    format_zerothcan_summary,
    get_hardware_store,
    load_motor_spec,
    resolve_motor_hardware,
)
from core.transport import CanTransport  # noqa: E402
from core.zeroth_device import list_zerothcan_devices  # noqa: E402
from core.zerth_canfd_protocol import ZerthCanFdProtocol as P, RunningMode  # noqa: E402


def _fmt_frame(raw: bytes) -> str:
    if len(raw) < 6:
        return raw.hex()
    can_id = (raw[1] << 24) | (raw[2] << 16) | (raw[3] << 8) | raw[4]
    dlc = raw[5]
    data = raw[6 : 6 + dlc].hex() if dlc else ""
    brs = "BRS" if raw[0] == 0xC0 else "STD"
    mid = can_id >> 4
    seq = can_id & 0xF
    return f"id=0x{can_id:08X} motor={mid} seq=0x{seq:X} dlc={dlc} {brs} data={data}"


def main() -> int:
    parser = argparse.ArgumentParser(description="硬件 / CAN 链路诊断")
    parser.add_argument("motor", nargs="?", help="电机名，默认 hardware_config.json 的 default_motor")
    parser.add_argument("--channel", type=int, help="覆盖 physical_channel（0 或 1，Dual CAN FD）")
    parser.add_argument("--sniff", type=float, default=3.0, help="发命令后嗅探秒数（默认 3）")
    parser.add_argument("--no-send", action="store_true", help="只嗅探，不发模式选择命令")
    args = parser.parse_args()

    store = get_hardware_store()
    motor_key, ch_key = resolve_motor_hardware(args.motor)
    spec = store.motor_spec(motor_key)
    ch = store.can_channel_spec(ch_key or spec.can_channel)
    overrides = {}
    if args.channel is not None:
        overrides["physical_channel"] = int(args.channel)
    cfg = store.transport_config_for_channel(ch.name, **overrides)

    print("=" * 60)
    print("[1] 配置文件")
    print(f"    路径: {active_config_path()}")
    print(f"    电机: {spec.name}  motor_id={spec.motor_id}  profile={spec.profile}")
    print(f"    CAN通道: {ch.name}  device={ch.device}  physical_channel={cfg.channel}")
    print(f"    传输: backend={cfg.backend}  device_index={cfg.device_index}  serial={cfg.serial_number!r}")
    print(f"    比特率: abit={cfg.abit_baud}  dbit={cfg.dbit_baud}  fd={cfg.fd}  brs={cfg.brs}")

    print("\n[2] ZerothCan USB 设备扫描 (VID 1D50 / PID 606F)")
    print(f"    {format_zerothcan_summary().replace(chr(10), chr(10) + '    ')}")
    usb_devs = list_zerothcan_devices()
    if not usb_devs:
        print("    [ERR] 未发现 ZerothCan / USB2CAN 设备")
        print("      检查：是否插入、WinUSB 驱动、pip install pyusb libusb-package")
        return 1
    for d in usb_devs:
        mark = ""
        if cfg.serial_number and d.get("serial") == cfg.serial_number:
            mark = " ← 当前配置选中"
        elif not cfg.serial_number and d["index"] == cfg.device_index:
            mark = " ← 当前配置选中"
        print(f"    index={d['index']}  serial={d['serial']!r}  product={d['product']!r}{mark}")

    if not cfg.serial_number and cfg.device_index >= len(usb_devs):
        print(f"    [ERR] device_index={cfg.device_index} 超出范围（共 {len(usb_devs)} 块）")
        return 1

    print("\n[3] USB 环回自测（不经过外部 CAN 线，验证驱动收发）")
    lb_cfg = cfg.with_updates(loopback=True)
    lb = CanTransport(lb_cfg)
    try:
        lb.connect()
        lb.flush_input()
        cmd = P.build_mode_select(
            spec.motor_id,
            RunningMode.PROFILE_POSITION_MODE,
            24,
            0,
            10,
            variant_dlc=4,
        )
        lb.send_protocol(cmd)
        raw = lb.read_hardware_frame(timeout_s=1.0)
        if raw:
            print(f"    [OK] 环回收到帧: {_fmt_frame(raw)}")
        else:
            print("    [ERR] 环回未收到帧 -> USB 驱动层异常")
            return 1
    finally:
        lb.close()

    print("\n[4] 打开传输并发送测试（外部 CAN 总线）")
    t = CanTransport(cfg)
    try:
        t.connect()
        print(f"    [OK] 已连接: {cfg.display_name()}")

        if not args.no_send:
            cmd = P.build_mode_select(
                spec.motor_id,
                RunningMode.PROFILE_POSITION_MODE,
                feedback_dlc=24,
                feedback_period_ms=0,
                variant_dlc=4,
            )
            t.send_protocol(cmd)
            print(f"    [OK] 已发送 MODE_SELECT -> motor_id={spec.motor_id} (CAN id 尾字节 0x06)")

        print(f"\n[5] 嗅探 {args.sniff:.1f}s（不过滤 motor_id，看总线上有没有任何帧）")
        deadline = time.monotonic() + args.sniff
        count = 0
        ids_seen: set[int] = set()
        while time.monotonic() < deadline:
            raw = t.read_hardware_frame(timeout_s=0.2)
            if raw is None:
                continue
            count += 1
            can_id = (raw[1] << 24) | (raw[2] << 16) | (raw[3] << 8) | raw[4]
            ids_seen.add(can_id)
            print(f"    RX#{count}: {_fmt_frame(raw)}")
            try:
                fb = P.parse_feedback(raw, motor_id=spec.motor_id)
                print(f"         -> 匹配 motor_id={spec.motor_id} 反馈 mode={fb.running_mode}")
            except ValueError as e:
                print(f"         -> 非目标电机反馈: {e}")

        print("\n[6] 结论")
        if count == 0:
            print("    [ERR] 未收到任何 CAN 帧")
            print("      配置可能正确但物理层无数据，请逐项检查：")
            print(f"      · physical_channel：当前 {cfg.channel}，Dual CAN FD 另一路请试 --channel 1")
            print(f"      · motor_id：当前 {spec.motor_id}，电机实际 ID 是否一致？")
            print("      · CAN 线是否接到当前通道的 H/L，终端电阻、波特率 1M/5M")
            print("      · 电机是否上电、是否已在发周期反馈")
            return 2
        print(f"    [OK] 收到 {count} 帧，CAN ID: {[hex(i) for i in sorted(ids_seen)]}")
        expected_fb = (spec.motor_id << 4) | 0xF
        if expected_fb in ids_seen:
            print(f"    [OK] 看到 motor_id={spec.motor_id} 的周期反馈 (0x{expected_fb:X})")
        else:
            seen_motors = sorted({i >> 4 for i in ids_seen})
            print(f"    [WARN] 有帧但未看到 motor_id={spec.motor_id} 的反馈")
            print(f"      总线上出现的 motor_id: {seen_motors}")
            print("      -> 请把 hardware_config.json 里的 motor_id 改成实际值")
        return 0
    except Exception as exc:
        print(f"    [ERR] 打开/通信失败: {exc}")
        return 1
    finally:
        t.close()


if __name__ == "__main__":
    raise SystemExit(main())
