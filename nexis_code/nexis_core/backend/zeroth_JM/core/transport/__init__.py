"""传输层公共入口。

分层位置（自下而上）：
  HardwareBackend（serial / usb2can / controlcanfd）
    ← CanTransport + BaseHardwareAdapter（线格式）
      ← ZerthCanFdProtocol（协议）
        ← ZerothBus / ZerothMotor（SI API）
"""
from __future__ import annotations

from core.transport.backend import (
    ControlCanFdBackend,
    HardwareBackend,
    SerialBackend,
    Usb2CanBackend,
    create_backend,
    list_backends,
    register_backend,
)
from core.transport.can_transport import (
    ADAPTER_REGISTRY,
    BACKEND_CONTROLCANFD,
    BACKEND_SERIAL,
    BACKEND_USB2CAN,
    CanTransport,
    DEFAULT_ADAPTER,
    DEFAULT_BACKEND,
    DEFAULT_BAUD,
    create_adapter,
    register_adapter,
)
from core.transport.config import TransportConfig, parse_usb2can_port

__all__ = [
    "ADAPTER_REGISTRY",
    "BACKEND_CONTROLCANFD",
    "BACKEND_SERIAL",
    "BACKEND_USB2CAN",
    "CanTransport",
    "ControlCanFdBackend",
    "DEFAULT_ADAPTER",
    "DEFAULT_BACKEND",
    "DEFAULT_BAUD",
    "HardwareBackend",
    "SerialBackend",
    "TransportConfig",
    "Usb2CanBackend",
    "create_adapter",
    "create_backend",
    "list_backends",
    "parse_usb2can_port",
    "register_adapter",
    "register_backend",
]
