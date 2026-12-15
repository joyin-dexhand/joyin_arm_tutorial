"""传输层配置：描述「用哪种硬件、如何配置」，与协议/应用无关。"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


BACKEND_SERIAL = "serial"
BACKEND_USB2CAN = "usb2can"
BACKEND_CONTROLCANFD = "controlcanfd"

DEFAULT_SERIAL_BAUD = 921600
DEFAULT_WIRE_ADAPTER = "serial_bridge"
DEFAULT_ABIT_BAUD = 1_000_000
DEFAULT_DBIT_BAUD = 5_000_000


@dataclass
class TransportConfig:
    """硬件传输配置。

    推荐用工厂方法创建，避免把各后端参数混在一起：

    - ``TransportConfig.serial("COM17")``
    - ``TransportConfig.usb2can(index=0, dbit_baud=5_000_000)``
    - ``TransportConfig.controlcanfd(channel=0)``
    """

    backend: str = BACKEND_SERIAL
    wire_adapter: str = DEFAULT_WIRE_ADAPTER

    # serial
    port: str | None = None
    baud: int = DEFAULT_SERIAL_BAUD

    # usb2can / controlcanfd
    device_index: int = 0
    serial_number: str | None = None
    channel: int = 0
    abit_baud: int = DEFAULT_ABIT_BAUD
    dbit_baud: int = DEFAULT_DBIT_BAUD
    is_extended: bool = False
    fd: bool = True
    brs: bool = True
    loopback: bool = False

    timeout: float = 0.05
    settle_s: float = 0.1
    # 透传给具体后端的扩展项（如 ControlCANFD 的 dll_path）
    extra: dict[str, Any] = field(default_factory=dict)

    def with_updates(self, **kwargs: Any) -> TransportConfig:
        return replace(self, **kwargs)

    @classmethod
    def serial(
        cls,
        port: str,
        *,
        baud: int = DEFAULT_SERIAL_BAUD,
        wire_adapter: str = DEFAULT_WIRE_ADAPTER,
        timeout: float = 0.05,
        settle_s: float = 0.1,
        **extra: Any,
    ) -> TransportConfig:
        return cls(
            backend=BACKEND_SERIAL,
            wire_adapter=wire_adapter,
            port=str(port),
            baud=int(baud),
            timeout=float(timeout),
            settle_s=float(settle_s),
            extra=dict(extra),
        )

    @classmethod
    def usb2can(
        cls,
        *,
        index: int = 0,
        serial: str | None = None,
        channel: int = 0,
        abit_baud: int = DEFAULT_ABIT_BAUD,
        dbit_baud: int = DEFAULT_DBIT_BAUD,
        fd: bool = True,
        brs: bool = True,
        loopback: bool = False,
        is_extended: bool = False,
        wire_adapter: str = DEFAULT_WIRE_ADAPTER,
        timeout: float = 0.05,
        settle_s: float = 0.1,
        **extra: Any,
    ) -> TransportConfig:
        return cls(
            backend=BACKEND_USB2CAN,
            wire_adapter=wire_adapter,
            port=None,
            device_index=int(index),
            serial_number=serial,
            channel=int(channel),
            abit_baud=int(abit_baud),
            dbit_baud=int(dbit_baud),
            fd=bool(fd),
            brs=bool(brs),
            loopback=bool(loopback),
            is_extended=bool(is_extended),
            timeout=float(timeout),
            settle_s=float(settle_s),
            extra=dict(extra),
        )

    @classmethod
    def controlcanfd(
        cls,
        *,
        device_index: int = 0,
        channel: int = 0,
        abit_baud: int = DEFAULT_ABIT_BAUD,
        dbit_baud: int = DEFAULT_DBIT_BAUD,
        is_extended: bool = False,
        wire_adapter: str = DEFAULT_WIRE_ADAPTER,
        timeout: float = 0.05,
        settle_s: float = 0.1,
        dll_path: str | None = None,
        **extra: Any,
    ) -> TransportConfig:
        extras = dict(extra)
        if dll_path is not None:
            extras["dll_path"] = dll_path
        return cls(
            backend=BACKEND_CONTROLCANFD,
            wire_adapter=wire_adapter,
            device_index=int(device_index),
            channel=int(channel),
            abit_baud=int(abit_baud),
            dbit_baud=int(dbit_baud),
            is_extended=bool(is_extended),
            timeout=float(timeout),
            settle_s=float(settle_s),
            extra=extras,
        )

    @classmethod
    def from_port(
        cls,
        port: str,
        *,
        backend: str | None = None,
        baud: int = DEFAULT_SERIAL_BAUD,
        wire_adapter: str = DEFAULT_WIRE_ADAPTER,
        **kwargs: Any,
    ) -> TransportConfig:
        """兼容旧入口：``COM17`` → serial；``ZerothCan:0`` / ``usb2can:0`` → usb2can。"""
        text = str(port).strip()
        lower = text.lower()
        kind = (backend or "").strip().lower() or None

        is_zeroth = (
            kind in (BACKEND_USB2CAN, "zerothcan")
            or lower.startswith("usb2can")
            or lower.startswith("zerothcan")
            or lower in ("gsusb", "gs_usb", "zerothcan", "usb2can")
        )
        if is_zeroth:
            spec = parse_usb2can_port(text)
            return cls.usb2can(
                index=int(spec["device_index"]),
                serial=spec.get("serial"),
                wire_adapter=wire_adapter,
                **{k: v for k, v in kwargs.items() if k != "port"},
            )
        if kind == BACKEND_CONTROLCANFD:
            return cls.controlcanfd(wire_adapter=wire_adapter, **kwargs)
        return cls.serial(text, baud=baud, wire_adapter=wire_adapter, **kwargs)

    def display_name(self) -> str:
        if self.backend == BACKEND_SERIAL:
            return f"serial:{self.port}@{self.baud}"
        if self.backend == BACKEND_USB2CAN:
            if self.serial_number:
                return f"ZerothCan:SN={self.serial_number}"
            return f"ZerothCan:{self.device_index}"
        if self.backend == BACKEND_CONTROLCANFD:
            return f"controlcanfd:dev{self.device_index}/ch{self.channel}"
        return self.backend


def parse_usb2can_port(port: str) -> dict[str, Any]:
    """解析 ``ZerothCan:0`` / ``usb2can:SN=xxx`` 端口串。"""
    text = str(port).strip()
    lower = text.lower()
    if lower in ("usb2can", "zerothcan", "gsusb", "gs_usb"):
        return {"device_index": 0, "serial": None}
    for prefix in ("usb2can:", "zerothcan:", "gsusb:", "gs_usb:"):
        if lower.startswith(prefix):
            rest = text.split(":", 1)[1].strip()
            if not rest:
                return {"device_index": 0, "serial": None}
            if rest.upper().startswith("SN="):
                return {"device_index": 0, "serial": rest.split("=", 1)[1].strip()}
            if " (" in rest:
                rest = rest.split(" (", 1)[0].strip()
            try:
                return {"device_index": int(rest, 0), "serial": None}
            except ValueError:
                return {"device_index": 0, "serial": rest}
    return {"device_index": 0, "serial": None}
