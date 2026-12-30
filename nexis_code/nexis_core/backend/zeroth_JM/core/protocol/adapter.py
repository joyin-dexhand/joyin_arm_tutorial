from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class CanFrame:
    can_id: int
    data: bytes
    brs: bool = False


class BaseHardwareAdapter:
    def pack(self, can_id: int, data: bytes, *, brs: bool = False) -> Any:
        raise NotImplementedError

    def unpack(self, frame: Any) -> tuple[int, bytes, int]:
        raise NotImplementedError

    def valid_header(self, first_byte: int) -> bool:
        raise NotImplementedError


class SerialBridgeAdapter(BaseHardwareAdapter):
    HEADER = 0x80
    HEADER_BRS = 0xC0

    def pack(self, can_id: int, data: bytes, *, brs: bool = False) -> bytes:
        dlc = len(data)
        if dlc > 64:
            raise ValueError(f"payload too large: {dlc}")
        header = self.HEADER_BRS if brs else self.HEADER
        return bytes([header,
            (can_id >> 24) & 0xFF, (can_id >> 16) & 0xFF,
            (can_id >> 8) & 0xFF, can_id & 0xFF, dlc & 0xFF]) + data

    def unpack(self, frame: bytes) -> tuple[int, bytes, int]:
        if len(frame) < 6:
            raise ValueError("frame too short")
        if not self.valid_header(frame[0]):
            raise ValueError(f"invalid header: 0x{frame[0]:02X}")
        can_id = (frame[1] << 24) | (frame[2] << 16) | (frame[3] << 8) | frame[4]
        dlc = frame[5]
        if len(frame) < 6 + dlc:
            raise ValueError(f"incomplete frame: dlc={dlc}, actual={len(frame) - 6}")
        payload = frame[6:6 + dlc]
        return can_id, payload, dlc

    def valid_header(self, first_byte: int) -> bool:
        return first_byte in (self.HEADER, self.HEADER_BRS)


class RawCanFrameAdapter(BaseHardwareAdapter):
    def pack(self, can_id: int, data: bytes, *, brs: bool = False) -> CanFrame:
        return CanFrame(can_id=can_id, data=data, brs=brs)

    def unpack(self, frame: CanFrame | bytes) -> tuple[int, bytes, int]:
        if isinstance(frame, CanFrame):
            return frame.can_id, frame.data, len(frame.data)
        if len(frame) < 6:
            raise ValueError("frame too short")
        can_id = (frame[1] << 24) | (frame[2] << 16) | (frame[3] << 8) | frame[4]
        dlc = frame[5]
        payload = frame[6:6 + dlc]
        return can_id, payload, dlc

    def valid_header(self, first_byte: int) -> bool:
        return True
