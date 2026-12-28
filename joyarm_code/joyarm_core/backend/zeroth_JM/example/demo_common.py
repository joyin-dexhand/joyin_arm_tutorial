"""Demo 公用：传输层辅助、单位 profile、反馈格式化。"""
from __future__ import annotations

import time
from typing import Any, Callable, Optional, TypeVar

try:
    from core.zerth_can_adapter import get_unit_converter, set_signal_profile
except ImportError:
    from zerth_can_adapter import get_unit_converter, set_signal_profile

try:
    from example.can_transport import CanTransport
    from example.zeroth_canfd_protocol import EepromCmd, ZerothCanFdProtocol as P
except ImportError:
    from can_transport import CanTransport
    from zeroth_canfd_protocol import EepromCmd, ZerothCanFdProtocol as P

DEFAULT_PROFILE = "J1_unit_profile"
T = TypeVar("T")


def setup_unit_profile(profile: str = DEFAULT_PROFILE):
    """加载 JSON 映射配置并返回单位换算器。"""
    set_signal_profile(profile)
    return get_unit_converter()


def format_feedback_line(fb: Any, uc, *, include_voltage: bool = True, extra: str = "") -> str:
    """将 parse_feedback 得到的 raw 反馈格式化为带单位的字符串。"""
    units = uc.units
    parts = [
        f"T={uc.to_physical('current', fb.current)} {units['current']}",
        f"ω={uc.to_physical('velocity', fb.velocity)} {units['velocity']}",
        f"θ={uc.to_physical('position', fb.position)} {units['position']}",
    ]
    if include_voltage and fb.voltage is not None:
        parts.append(
            f"U={uc.to_physical('voltage', fb.voltage)} {units['voltage']}"
        )
    if fb.mosfet_temp is not None:
        parts.append(f"Temp={fb.mosfet_temp}C")
    if extra:
        parts.append(extra.strip(",").strip())
    return "  -> " + ", ".join(parts)


def read_protocol_frame(
    transport: CanTransport,
    parser: Callable[[bytes], T],
    *,
    timeout_s: float = 0.5,
    flush: bool = False,
    pre_delay_s: float = 0.0,
) -> Optional[T]:
    """等待并解析一帧。注意：请求-响应场景应在发送前 flush，此处默认不再 flush。"""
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
    """发送 EEPROM 读请求，等待 cmd='F' 且 addr 匹配的反馈。"""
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
    transport: CanTransport, addr: int, value: int, motor_id: int | None = None,
    *, settle_s: float = 0.1,
) -> None:
    mid = transport.motor_id if motor_id is None else motor_id
    transport.send_protocol(P.build_eeprom_write_int(mid, addr, value))
    if settle_s > 0:
        time.sleep(settle_s)
