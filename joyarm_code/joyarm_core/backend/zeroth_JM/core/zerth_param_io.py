"""EEPROM / RAM 参数读写（协议层之上的薄封装，供 SDK 使用）。"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, TypeVar

try:
    from core.transport import CanTransport
    from core.zerth_canfd_protocol import EepromCmd, ZerthCanFdProtocol as P
except ImportError:
    from transport import CanTransport
    from zerth_canfd_protocol import EepromCmd, ZerthCanFdProtocol as P

T = TypeVar("T")


def read_protocol_frame(
    transport: CanTransport,
    parser: Callable[[bytes], T],
    *,
    timeout_s: float = 0.5,
    flush: bool = False,
    pre_delay_s: float = 0.0,
) -> Optional[T]:
    if pre_delay_s > 0:
        time.sleep(pre_delay_s)
    return transport.read_until(parser, timeout_s=timeout_s, flush=flush)


def read_ram(
    transport: CanTransport,
    addr: int,
    motor_id: int | None = None,
    *,
    timeout_s: float = 0.8,
):
    mid = transport.motor_id if motor_id is None else motor_id
    target_addr = int(addr) & 0xFF
    transport.flush_input()
    transport.send_protocol(P.build_ram_read(mid, addr))

    def _match(frame: bytes):
        fb = P.parse_ram_feedback(frame, motor_id=mid)
        if fb.cmd != 0x46:  # RamCmd.FEEDBACK
            return None
        if fb.addr != target_addr:
            return None
        return fb

    return read_protocol_frame(
        transport,
        _match,
        timeout_s=timeout_s,
        pre_delay_s=0.02,
    )


def read_eeprom(
    transport: CanTransport,
    addr: int,
    motor_id: int | None = None,
    *,
    timeout_s: float = 0.8,
):
    mid = transport.motor_id if motor_id is None else motor_id
    target_addr = int(addr) & 0xFF
    transport.flush_input()
    transport.send_protocol(P.build_eeprom_read(mid, addr))

    def _match(frame: bytes):
        fb = P.parse_eeprom_feedback(frame, motor_id=mid)
        if fb.cmd != EepromCmd.FEEDBACK:
            return None
        if fb.addr != target_addr:
            return None
        return fb

    return read_protocol_frame(
        transport,
        _match,
        timeout_s=timeout_s,
        pre_delay_s=0.02,
    )


def write_ram(transport: CanTransport, addr: int, value: float, motor_id: int | None = None) -> None:
    mid = transport.motor_id if motor_id is None else motor_id
    if P._is_float_ram_addr(addr):
        transport.send_protocol(P.build_ram_write_float(mid, addr, value))
    else:
        transport.send_protocol(P.build_ram_write_int(mid, addr, int(value)))


def write_eeprom(
    transport: CanTransport,
    addr: int,
    value: int,
    motor_id: int | None = None,
    *,
    settle_s: float = 0.1,
) -> None:
    mid = transport.motor_id if motor_id is None else motor_id
    transport.send_protocol(P.build_eeprom_write_int(mid, addr, value))
    if settle_s > 0:
        time.sleep(settle_s)
