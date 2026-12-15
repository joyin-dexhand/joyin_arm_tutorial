"""Example 协议入口：复用 core 编解码，硬件封包由 ``can_transport.CanTransport`` 负责。

- CAN 语义（ID、payload、模式指令）：``core.zerth_canfd_protocol.ZerthCanFdProtocol``
- USB/串口线格式：``core.zerth_can_adapter.BaseHardwareAdapter`` 子类
- 单位换算：``core.zerth_can_adapter.get_unit_converter()``
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:
    from core.zerth_can_adapter import (
        active_signal_profile,
        get_unit_converter,
        list_signal_profiles,
        load_signal_mapping,
        set_signal_profile,
        SerialBridgeAdapter,
    )
    from core.zerth_canfd_protocol import (
        EepromAddr,
        EepromCmd,
        EepromFrame,
        FeedbackFrame,
        RamAddr,
        RamCmd,
        RamParamFrame,
        RunningMode,
        Sequence,
        ZerthCanFdProtocol as ZerothCanFdProtocol,
    )
except ImportError:
    from motor_sdk.zeroth.zerth_can_adapter import (
        active_signal_profile,
        get_unit_converter,
        list_signal_profiles,
        load_signal_mapping,
        set_signal_profile,
        SerialBridgeAdapter,
    )
    from motor_sdk.zeroth.zerth_canfd_protocol import (
        EepromAddr,
        EepromCmd,
        EepromFrame,
        FeedbackFrame,
        RamAddr,
        RamCmd,
        RamParamFrame,
        RunningMode,
        Sequence,
        ZerthCanFdProtocol as ZerothCanFdProtocol,
    )

# 历史 demo 命名兼容（模块级别名）
VELOCITY_ACCEL = EepromAddr.VELOCITY_ACCELERATION
VELOCITY_DECEL = EepromAddr.VELOCITY_DECELERATION
NEG_POSITION_LIMIT = EepromAddr.NEGATIVE_POSITION_LIMIT
POS_POSITION_LIMIT = EepromAddr.POSITIVE_POSITION_LIMIT


@dataclass
class McuResetFeedback:
    """MCU 复位反馈帧 (seq=0x00, DLC=8)。"""
    can_id: int
    motor_id: int
    serial_number: int
    firmware_date: int


def parse_mcu_reset_feedback(
    frame: bytes,
    motor_id: Optional[int] = None,
) -> McuResetFeedback:
    can_id, payload, dlc = ZerothCanFdProtocol.adapter.unpack(frame)
    if dlc != 8:
        raise ValueError(f"MCU reset feedback DLC must be 8, got {dlc}")
    if (can_id & 0x0F) != Sequence.MCU_RESET:
        raise ValueError(f"not an MCU reset frame: seq=0x{(can_id & 0x0F):X}")
    mid = can_id >> 4
    if motor_id is not None and mid != motor_id:
        raise ValueError(f"motor_id mismatch: got {mid}, expected {motor_id}")
    if len(payload) < 8:
        raise ValueError("MCU reset payload too short")
    return McuResetFeedback(
        can_id=can_id,
        motor_id=mid,
        serial_number=(payload[0] << 24) | (payload[1] << 16) | (payload[2] << 8) | payload[3],
        firmware_date=(payload[4] << 24) | (payload[5] << 16) | (payload[6] << 8) | payload[7],
    )


ZerothCanFdProtocol.parse_mcu_reset_feedback = classmethod(
    lambda cls, frame, motor_id=None: parse_mcu_reset_feedback(frame, motor_id=motor_id)
)

ZerothCanFdProtocol.HEADER = SerialBridgeAdapter.HEADER
ZerothCanFdProtocol.HEADER_BRS = SerialBridgeAdapter.HEADER_BRS

__all__ = [
    "ZerothCanFdProtocol",
    "RunningMode",
    "Sequence",
    "FeedbackFrame",
    "RamParamFrame",
    "EepromFrame",
    "McuResetFeedback",
    "RamAddr",
    "EepromAddr",
    "RamCmd",
    "EepromCmd",
    "parse_mcu_reset_feedback",
    "get_unit_converter",
    "set_signal_profile",
    "load_signal_mapping",
    "list_signal_profiles",
    "VELOCITY_ACCEL",
    "VELOCITY_DECEL",
    "NEG_POSITION_LIMIT",
    "POS_POSITION_LIMIT",
    "active_signal_profile",
]
