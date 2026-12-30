"""硬件后端抽象与注册表。

后端只负责「开/关设备 + 读写桥接字节流」，不关心 Zeroth 协议语义。
线格式（0x80/0xC0 等）由 ``BaseHardwareAdapter`` 在 ``CanTransport`` 侧处理。
"""
from __future__ import annotations

from typing import Callable, Protocol, Type

try:
    from core.transport.config import (
        BACKEND_CONTROLCANFD,
        BACKEND_SERIAL,
        BACKEND_USB2CAN,
        TransportConfig,
    )
except ImportError:
    from transport.config import (
        BACKEND_CONTROLCANFD,
        BACKEND_SERIAL,
        BACKEND_USB2CAN,
        TransportConfig,
    )


class HardwareBackend(Protocol):
    """串口兼容的硬件 I/O 接口（鸭子类型）。"""

    def open(self) -> None: ...

    def close(self) -> None: ...

    def write(self, data: bytes | bytearray) -> int: ...

    def read(self, size: int = 1, *, timeout: float | None = None) -> bytes: ...

    def flush(self) -> None: ...

    def reset_input_buffer(self) -> None: ...


BackendFactory = Callable[[TransportConfig], HardwareBackend]
BACKEND_REGISTRY: dict[str, BackendFactory] = {}


def register_backend(name: str, factory: BackendFactory) -> None:
    BACKEND_REGISTRY[str(name).strip().lower()] = factory


def create_backend(config: TransportConfig) -> HardwareBackend:
    key = str(config.backend).strip().lower()
    factory = BACKEND_REGISTRY.get(key)
    if factory is None:
        known = ", ".join(sorted(BACKEND_REGISTRY)) or "(none registered)"
        raise ValueError(f"unknown transport backend {key!r}, expected one of: {known}")
    return factory(config)


def list_backends() -> list[str]:
    return sorted(BACKEND_REGISTRY)


# ── built-in backends ─────────────────────────────────────────


class SerialBackend:
    """USB-串口桥（pyserial）。"""

    def __init__(self, config: TransportConfig) -> None:
        if not config.port:
            raise ValueError("serial backend requires TransportConfig.port")
        self._port = str(config.port)
        self._baud = int(config.baud)
        self._timeout = float(config.timeout)
        self._ser = None

    def open(self) -> None:
        import serial

        if self._ser is not None:
            return
        self._ser = serial.Serial(
            self._port,
            self._baud,
            timeout=self._timeout,
            write_timeout=10,
        )

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
            self._ser = None

    def write(self, data: bytes | bytearray) -> int:
        return int(self._require().write(data))

    def read(self, size: int = 1, *, timeout: float | None = None) -> bytes:
        ser = self._require()
        if timeout is None:
            return bytes(ser.read(size))
        old = ser.timeout
        ser.timeout = max(0.0, float(timeout))
        try:
            return bytes(ser.read(size))
        finally:
            ser.timeout = old

    def flush(self) -> None:
        self._require().flush()

    def reset_input_buffer(self) -> None:
        self._require().reset_input_buffer()

    @property
    def in_waiting(self) -> int:
        return int(getattr(self._require(), "in_waiting", 0) or 0)

    @property
    def out_waiting(self) -> int:
        return int(getattr(self._require(), "out_waiting", 0) or 0)

    def _require(self):
        if self._ser is None:
            raise RuntimeError("serial backend not opened")
        return self._ser


class Usb2CanBackend:
    """N32 USB2CAN（gs_usb / candleLight）。"""

    def __init__(self, config: TransportConfig) -> None:
        try:
            from core.usb2can_gsusb import Usb2CanGsUsb
        except ImportError:
            from usb2can_gsusb import Usb2CanGsUsb

        self._dev = Usb2CanGsUsb(
            device_index=int(config.device_index),
            serial=config.serial_number,
            channel=int(config.channel),
            abit_baud=int(config.abit_baud),
            dbit_baud=int(config.dbit_baud),
            fd=bool(config.fd),
            brs=bool(config.brs),
            loopback=bool(config.loopback),
            is_extended=bool(config.is_extended),
            timeout=float(config.timeout),
            **{
                k: v
                for k, v in config.extra.items()
                if k in ("write_timeout_ms", "tx_interval_us", "filter_channel")
            },
        )

    def open(self) -> None:
        self._dev.open()

    def close(self) -> None:
        self._dev.close()

    def write(self, data: bytes | bytearray) -> int:
        return int(self._dev.write(data))

    def read(self, size: int = 1, *, timeout: float | None = None) -> bytes:
        return bytes(self._dev.read(size, timeout=timeout))

    def read_bridge_frames(self, timeout_s: float = 0.05, *, max_frames: int = 64) -> list[bytes]:
        return self._dev.read_bridge_frames(timeout_s=timeout_s, max_frames=max_frames)

    def read_bridge_frame(self, timeout_s: float = 0.2) -> bytes | None:
        return self._dev.read_bridge_frame(timeout_s=timeout_s)

    def poll_rx(self, *, timeout_ms: int = 0, max_packets: int = 32) -> int:
        return int(self._dev.poll_to_bridge_buf(timeout_ms=timeout_ms, max_packets=max_packets))

    def poll_to_bridge_buf(self, *, timeout_ms: int = 1, max_packets: int = 32) -> int:
        return int(self._dev.poll_to_bridge_buf(timeout_ms=timeout_ms, max_packets=max_packets))

    @property
    def in_waiting(self) -> int:
        return int(getattr(self._dev, "in_waiting", 0) or 0)

    def flush(self) -> None:
        self._dev.flush()

    def reset_input_buffer(self) -> None:
        self._dev.reset_input_buffer()


class ControlCanFdBackend:
    """周立功 ControlCANFD.dll。"""

    def __init__(self, config: TransportConfig) -> None:
        try:
            from core.zerth_acquisition import canfdAnalyzer
        except ImportError:
            from zerth_acquisition import canfdAnalyzer

        kwargs = {
            "device_index": int(config.device_index),
            "channel": int(config.channel),
            "abit_baud": int(config.abit_baud),
            "dbit_baud": int(config.dbit_baud),
            "is_extended": bool(config.is_extended),
            "timeout": float(config.timeout),
        }
        if "dll_path" in config.extra:
            kwargs["dll_path"] = config.extra["dll_path"]
        for key in ("device_type", "reserved", "canfd_standard", "filter_mode", "rx_poll_sleep_s"):
            if key in config.extra:
                kwargs[key] = config.extra[key]
        self._dev = canfdAnalyzer(**kwargs)

    def open(self) -> None:
        self._dev.open()

    def close(self) -> None:
        self._dev.close()

    def write(self, data: bytes | bytearray) -> int:
        return int(self._dev.write(data))

    def read(self, size: int = 1, *, timeout: float | None = None) -> bytes:
        if timeout is None:
            return bytes(self._dev.read(size))
        old = getattr(self._dev, "timeout", None)
        if old is None:
            return bytes(self._dev.read(size))
        self._dev.timeout = float(timeout)
        try:
            return bytes(self._dev.read(size))
        finally:
            self._dev.timeout = old

    def flush(self) -> None:
        self._dev.flush()

    def reset_input_buffer(self) -> None:
        self._dev.reset_input_buffer()


def _register_builtins() -> None:
    register_backend(BACKEND_SERIAL, SerialBackend)
    register_backend(BACKEND_USB2CAN, Usb2CanBackend)
    register_backend("usbcan", Usb2CanBackend)
    register_backend("zerothcan", Usb2CanBackend)  # 新品牌名: ZerothCan == N32 USB2CAN
    register_backend(BACKEND_CONTROLCANFD, ControlCanFdBackend)


_register_builtins()
