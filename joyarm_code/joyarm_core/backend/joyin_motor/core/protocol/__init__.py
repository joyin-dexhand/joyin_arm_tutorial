"""协议层 — CAN 帧线格式 + Zeroth CANFD 协议编解码 + 参数读写。

分层位置（自下而上）：
  CAN 帧适配器 (adapter.py)       ←  bytes <-> (can_id, data, dlc)
     ← ZerthCanFdProtocol (canfd.py)   ← 协议字段编解码
       ← zerth_param_io                ← EEPROM/RAM 读写
         ← SDK / API
"""
from __future__ import annotations

from core.protocol.adapter import (
    BaseHardwareAdapter,
    CanFrame,
    RawCanFrameAdapter,
    SerialBridgeAdapter,
)

# 直接从现有模块导入，保持单点定义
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
    Stream60Frame,
    Stream60Sample,
    ZerthCanFdProtocol,
    _crc8_atm,
    _to_i16,
    _to_i32,
    is_chirp_running_mode,
)

from core.zerth_param_io import (
    read_eeprom,
    read_protocol_frame,
    read_ram,
    write_eeprom,
    write_ram,
)

__all__ = [
    "BaseHardwareAdapter",
    "CanFrame",
    "EepromAddr",
    "EepromCmd",
    "EepromFrame",
    "FeedbackFrame",
    "RamAddr",
    "RamCmd",
    "RamParamFrame",
    "RawCanFrameAdapter",
    "RunningMode",
    "Sequence",
    "SerialBridgeAdapter",
    "Stream60Frame",
    "Stream60Sample",
    "ZerthCanFdProtocol",
    "_crc8_atm",
    "_to_i16",
    "_to_i32",
    "is_chirp_running_mode",
    "read_eeprom",
    "read_protocol_frame",
    "read_ram",
    "write_eeprom",
    "write_ram",
]
