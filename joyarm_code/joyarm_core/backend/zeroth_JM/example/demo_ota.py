"""
OTA 固件升级演示

用法:
  python demo_ota.py --bin firmware.bin
  python demo_ota.py --com COM9 --motors 0 1 --bin firmware.bin
  python demo_ota.py --com usb2can:0 --motors 0 1 --fw firmware.bin

说明:
  - 先切 EEPROM 模式，再发 'B' 进入 bootloader
  - 按 8 字节包流式下发固件（含前缀重发包）
  - 升级后通过 MCU_RESET 回读固件日期
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
import zlib
from pathlib import Path

from bootstrap import CanTransport, RunningMode, ZerothCanFdProtocol

if sys.platform == "win32":
    import ctypes

    ctypes.windll.winmm.timeBeginPeriod(1)

UPGRADE_CMD = 0x0803C000
APP_ADDR = 0x0801E000
PAD = 350  # 擦除期丢包补偿（前缀重发包数）
PKT_GAP = 0.002  # 包间距 2ms
PRE_STREAM = 0.1  # 升级命令后等待


def _sleep(s: float) -> None:
    if s <= 0:
        return
    end = time.perf_counter() + s
    while time.perf_counter() < end:
        pass


def _boot_frame(can_id: int, data: bytes) -> bytes:
    """bootloader 流使用 0x82 头（非 BRS 周期帧头）。"""
    dlc = len(data)
    return bytes(
        [
            0x82,
            (can_id >> 24) & 0xFF,
            (can_id >> 16) & 0xFF,
            (can_id >> 8) & 0xFF,
            can_id & 0xFF,
            dlc & 0xFF,
        ]
    ) + data


def _packets(fw: bytes) -> list[tuple[int, bytes]]:
    out: list[tuple[int, bytes]] = []
    n = len(fw) // 8
    for i in range(n):
        off = i * 8
        out.append((APP_ADDR + off, fw[off : off + 8]))
    tail = len(fw) % 8
    if tail == 4:
        off = n * 8
        out.append((APP_ADDR + off, fw[off : off + 4] + b"\xFF\xFF\xFF\xFF"))
    return out


def jump(transport: CanTransport, motor: int) -> None:
    print(f"[OTA] jump motor {motor}")
    transport.flush_input()
    transport.send_protocol(
        ZerothCanFdProtocol.build_mode_select(
            motor, RunningMode.EEPROM_MODE, feedback_dlc=0, feedback_period_ms=0
        )
    )
    _sleep(1)
    transport.send_protocol(ZerothCanFdProtocol.build_eeprom_bootloader(motor))
    _sleep(1)


def download(transport: CanTransport, fw: bytes) -> None:
    ser = transport.serial
    pkts = _packets(fw)
    tx = pkts + pkts[:PAD]
    crc = zlib.crc32(fw) & 0xFFFFFFFF
    print(f"[OTA] download {len(fw)}B, {len(pkts)}+pad{PAD}={len(tx)} pkts, crc=0x{crc:08X}")

    ser.write(_boot_frame(UPGRADE_CMD, struct.pack(">II", len(fw), crc)))
    ser.flush()
    _sleep(PRE_STREAM)

    next_at = time.perf_counter()
    for i, (addr, chunk) in enumerate(tx, 1):
        now = time.perf_counter()
        if now < next_at:
            _sleep(next_at - now)
        ser.write(_boot_frame(addr, chunk))
        ser.flush()
        while int(getattr(ser, "out_waiting", 0) or 0) > 0:
            _sleep(0.001)
        next_at = time.perf_counter() + PKT_GAP
        if i % 512 == 0 or i == len(tx):
            print(f"\r  {i}/{len(tx)}", end="", flush=True)
    print("  done")


def read_version(transport: CanTransport, motor: int) -> int | None:
    _sleep(7)
    transport.flush_input()
    transport.send_protocol(ZerothCanFdProtocol.build_mcu_reset(motor))
    end = time.perf_counter() + 5
    while time.perf_counter() < end:
        fr = transport.read_hardware_frame(timeout_s=0.1)
        if fr is None:
            continue
        try:
            fb = ZerothCanFdProtocol.parse_mcu_reset_feedback(fr, motor)
            return fb.firmware_date
        except ValueError:
            continue
    return None


def upgrade(port: str, motors: list[int], bin_path: str) -> None:
    path = Path(bin_path)
    if not path.is_file():
        raise FileNotFoundError(f"firmware not found: {path}")
    fw = path.read_bytes()
    print(f"[OTA] {path.name} ({len(fw)}B)  {port}  motors={motors}\n")

    transport = CanTransport(port)
    transport.connect(settle_s=0)
    try:
        for m in motors:
            jump(transport, m)
            if m != motors[-1]:
                _sleep(0.5)

        download(transport, fw)

        for m in motors:
            ver = read_version(transport, m)
            if ver:
                y, rest = divmod(ver, 10000)
                mon, d = divmod(rest, 100)
                print(f"[OTA] Motor {m}: firmware date {y:04d}-{mon:02d}-{d:02d} (0x{ver:08X})")
            else:
                print(f"[OTA] Motor {m}: no response")
    finally:
        transport.close()


def main() -> None:
    p = argparse.ArgumentParser(description="多电机 OTA 升级")
    p.add_argument("--port", "--com", dest="port", default="ZerothCan:0", help="usb2can:N / ZerothCan:0 或 串口 COM*")
    p.add_argument("--motors", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6], help="电机 ID 列表")
    p.add_argument("--bin", "--fw", dest="bin", required=True, help="固件 .bin 路径")
    a = p.parse_args()
    upgrade(port=a.port, motors=a.motors, bin_path=a.bin)


if __name__ == "__main__":
    main()
