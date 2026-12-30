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
            kind in (BACKEND_USB2CAN, "zerothcan", "usbcan")
            or lower.startswith("usb2can")
            or lower.startswith("usbcan")
            or lower.startswith("zerothcan")
            or lower in ("gsusb", "gs_usb", "zerothcan", "usb2can", "usbcan")
        )
        if is_zeroth:
            spec = parse_usb2can_port(text)
            ch = spec.get("channel", kwargs.get("channel", 0))
            return cls.usb2can(
                index=int(spec["device_index"]),
                serial=spec.get("serial"),
                channel=int(ch),
                wire_adapter=wire_adapter,
                **{k: v for k, v in kwargs.items() if k not in ("port", "channel")},
            )
        if kind == BACKEND_CONTROLCANFD:
            return cls.controlcanfd(wire_adapter=wire_adapter, **kwargs)
        return cls.serial(text, baud=baud, wire_adapter=wire_adapter, **kwargs)

    def display_name(self) -> str:
        if self.backend == BACKEND_SERIAL:
            return f"serial:{self.port}@{self.baud}"
        if self.backend == BACKEND_USB2CAN:
            ch_suffix = f"/CAN{self.channel + 1}" if self.channel in (0, 1) else f"/ch{self.channel}"
            if self.serial_number:
                return f"ZerothCan:SN={self.serial_number}{ch_suffix}"
            return f"ZerothCan:{self.device_index}{ch_suffix}"
        if self.backend == BACKEND_CONTROLCANFD:
            return f"controlcanfd:dev{self.device_index}/ch{self.channel}"
        return self.backend


def parse_usb2can_port(port: str) -> dict[str, Any]:
    """解析 ``ZerothCan:0`` / ``ZerothCan:0:1`` / ``usb2can:SN=xxx:1`` / ``usbcan:0`` 端口串。

    返回：
    - ``device_index``: int
    - ``serial``: str | None
    - ``channel``: int (0=CAN1, 1=CAN2)
    """
    text = str(port).strip()
    if not text:
        return {"device_index": 0, "serial": None, "channel": 0}
    lower = text.lower()
    if lower in ("usb2can", "usbcan", "zerothcan", "gsusb", "gs_usb"):
        return {"device_index": 0, "serial": None, "channel": 0}

    rest = text
    for prefix in ("usb2can:", "usbcan:", "zerothcan:", "gsusb:", "gs_usb:"):
        if lower.startswith(prefix):
            rest = text[len(prefix):].strip()
            break

    if not rest:
        return {"device_index": 0, "serial": None, "channel": 0}

    extracted_sn = None
    if " (" in rest and rest.endswith(")"):
        parts = rest.rsplit(" (", 1)
        rest = parts[0].strip()
        sn_cand = parts[1][:-1].strip()
        if sn_cand:
            extracted_sn = sn_cand

    channel = 0
    if "," in rest:
        tokens = [t.strip() for t in rest.split(",")]
        main_token = tokens[0]
        for t in tokens[1:]:
            tl = t.lower()
            if tl.startswith("channel=") or tl.startswith("ch="):
                try:
                    channel = int(t.split("=", 1)[1].strip(), 0)
                except ValueError:
                    pass
        rest = main_token

    for sep in (":", "/"):
        if sep in rest:
            main_part, ch_part = rest.rsplit(sep, 1)
            ch_lower = ch_part.strip().lower()
            if ch_lower in ("can1", "ch0", "0"):
                channel = 0
                rest = main_part.strip()
            elif ch_lower in ("can2", "ch1", "1"):
                channel = 1
                rest = main_part.strip()
            elif ch_lower.startswith("ch") and ch_lower[2:].isdigit():
                channel = int(ch_lower[2:])
                rest = main_part.strip()
            elif ch_lower.isdigit():
                channel = int(ch_lower)
                rest = main_part.strip()
            break

    rest_lower = rest.lower()
    if " can1" in rest_lower or rest_lower.endswith("can1"):
        channel = 0
        rest = rest[:rest_lower.rfind("can1")].strip()
    elif " can2" in rest_lower or rest_lower.endswith("can2"):
        channel = 1
        rest = rest[:rest_lower.rfind("can2")].strip()
    elif rest_lower in ("ch0", "can1"):
        return {"device_index": 0, "serial": extracted_sn, "channel": 0}
    elif rest_lower in ("ch1", "can2"):
        return {"device_index": 0, "serial": extracted_sn, "channel": 1}

    if rest.upper().startswith("SN="):
        return {"device_index": 0, "serial": rest.split("=", 1)[1].strip() or extracted_sn, "channel": channel}

    if not rest:
        return {"device_index": 0, "serial": extracted_sn, "channel": channel}

    try:
        dev_idx = int(rest, 0)
        return {"device_index": dev_idx, "serial": extracted_sn, "channel": channel}
    except ValueError:
        return {"device_index": 0, "serial": rest or extracted_sn, "channel": channel}
