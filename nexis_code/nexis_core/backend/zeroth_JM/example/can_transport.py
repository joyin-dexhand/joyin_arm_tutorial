"""兼容入口：转发到 ``core.transport``。

新代码请直接::

    from core.transport import CanTransport, TransportConfig
"""
from __future__ import annotations

from core.transport import (  # noqa: F401
    ADAPTER_REGISTRY,
    BACKEND_CONTROLCANFD,
    BACKEND_SERIAL,
    BACKEND_USB2CAN,
    CanTransport,
    DEFAULT_ADAPTER,
    DEFAULT_BACKEND,
    DEFAULT_BAUD,
    TransportConfig,
    create_adapter,
    create_backend,
    list_backends,
    parse_usb2can_port,
    register_adapter,
    register_backend,
)

__all__ = [
    "ADAPTER_REGISTRY",
    "BACKEND_CONTROLCANFD",
    "BACKEND_SERIAL",
    "BACKEND_USB2CAN",
    "CanTransport",
    "DEFAULT_ADAPTER",
    "DEFAULT_BACKEND",
    "DEFAULT_BAUD",
    "TransportConfig",
    "create_adapter",
    "create_backend",
    "list_backends",
    "parse_usb2can_port",
    "register_adapter",
    "register_backend",
]
