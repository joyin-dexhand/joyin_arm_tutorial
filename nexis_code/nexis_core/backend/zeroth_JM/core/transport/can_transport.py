"""CanTransport：传输层门面 = 硬件后端 + 线格式适配器。

职责：
- 按 ``TransportConfig`` 打开/关闭具体硬件
- 用 ``BaseHardwareAdapter`` 做桥接线格式 pack/unpack
- 提供帧级收发；协议编解码仍由 ``ZerthCanFdProtocol`` 负责

不属于本层：SI 物理量换算（ZerothMotor）、协议字段语义（ZerthCanFdProtocol）。
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Type

try:
    from core.transport.backend import (
        HardwareBackend,
        create_backend,
        list_backends,
        register_backend,
    )
    from core.transport.config import (
        BACKEND_CONTROLCANFD,
        BACKEND_SERIAL,
        BACKEND_USB2CAN,
        DEFAULT_SERIAL_BAUD,
        DEFAULT_WIRE_ADAPTER,
        TransportConfig,
    )
    from core.zerth_can_adapter import (
        BaseHardwareAdapter,
        CanFrame,
        RawCanFrameAdapter,
        SerialBridgeAdapter,
    )
    from core.zerth_canfd_protocol import ZerthCanFdProtocol
except ImportError:
    from transport.backend import (
        HardwareBackend,
        create_backend,
        list_backends,
        register_backend,
    )
    from transport.config import (
        BACKEND_CONTROLCANFD,
        BACKEND_SERIAL,
        BACKEND_USB2CAN,
        DEFAULT_SERIAL_BAUD,
        DEFAULT_WIRE_ADAPTER,
        TransportConfig,
    )
    from zerth_can_adapter import (
        BaseHardwareAdapter,
        CanFrame,
        RawCanFrameAdapter,
        SerialBridgeAdapter,
    )
    from zerth_canfd_protocol import ZerthCanFdProtocol

DEFAULT_BAUD = DEFAULT_SERIAL_BAUD
DEFAULT_ADAPTER = DEFAULT_WIRE_ADAPTER
DEFAULT_BACKEND = BACKEND_SERIAL

ADAPTER_REGISTRY: dict[str, Type[BaseHardwareAdapter]] = {
    "serial_bridge": SerialBridgeAdapter,
    "raw_can": RawCanFrameAdapter,
}


def create_adapter(name: str = DEFAULT_ADAPTER) -> BaseHardwareAdapter:
    key = str(name).strip().lower()
    cls = ADAPTER_REGISTRY.get(key)
    if cls is None:
        known = ", ".join(sorted(ADAPTER_REGISTRY))
        raise ValueError(f"unknown wire adapter {name!r}, expected one of: {known}")
    return cls()


def register_adapter(name: str, adapter_cls: Type[BaseHardwareAdapter]) -> None:
    ADAPTER_REGISTRY[str(name).strip().lower()] = adapter_cls


# 兼容旧名（已由 TransportConfig.from_port 覆盖）


class CanTransport:
    """硬件传输门面。

    构造方式：
    - ``CanTransport(TransportConfig.serial("COM17"))``
    - ``CanTransport(TransportConfig.usb2can(index=0))``
    - ``CanTransport("COM17")`` / ``CanTransport("usb2can:0")``（兼容旧端口字符串）
    """

    def __init__(
        self,
        port_or_config: str | TransportConfig,
        *,
        adapter: str | BaseHardwareAdapter | None = None,
        baud: int = DEFAULT_BAUD,
        motor_id: int = 1,
        backend: str | None = None,
        abit_baud: int = 1_000_000,
        dbit_baud: int = 5_000_000,
        channel: int = 0,
        config: TransportConfig | None = None,
    ) -> None:
        if config is not None:
            self.config = config
        elif isinstance(port_or_config, TransportConfig):
            self.config = port_or_config
        else:
            wire_name = adapter if isinstance(adapter, str) else DEFAULT_ADAPTER
            if wire_name is None:
                wire_name = DEFAULT_ADAPTER
            self.config = TransportConfig.from_port(
                str(port_or_config),
                backend=backend,
                baud=baud,
                wire_adapter=wire_name,
                abit_baud=abit_baud,
                dbit_baud=dbit_baud,
                channel=channel,
            )

        if isinstance(adapter, BaseHardwareAdapter):
            self._adapter = adapter
        else:
            wire = adapter if isinstance(adapter, str) else self.config.wire_adapter
            self._adapter = create_adapter(wire)

        self.motor_id = int(motor_id)
        self._backend: HardwareBackend | None = None
        # 主线程发指令与后台 poll 共用串口/USB，必须串行化，否则偶发帧错乱→电机抽搐
        self._io_lock = threading.RLock()
        ZerthCanFdProtocol.set_adapter(self._adapter)

    # ── 兼容旧属性 ───────────────────────────────────────────

    @property
    def port(self) -> str:
        return self.config.port or self.config.display_name()

    @property
    def baud(self) -> int:
        return int(self.config.baud)

    @property
    def backend(self) -> str:
        return str(self.config.backend)

    @property
    def adapter(self) -> BaseHardwareAdapter:
        return self._adapter

    @property
    def serial(self) -> HardwareBackend:
        """已打开的硬件后端（历史命名保留）。"""
        if self._backend is None:
            raise RuntimeError("transport not connected")
        return self._backend

    def set_adapter(self, adapter: str | BaseHardwareAdapter) -> None:
        self._adapter = adapter if isinstance(adapter, BaseHardwareAdapter) else create_adapter(adapter)
        ZerthCanFdProtocol.set_adapter(self._adapter)

    # ── 链路 ─────────────────────────────────────────────────

    def connect(self, settle_s: float | None = None) -> None:
        if self._backend is not None:
            return
        self._backend = create_backend(self.config)
        self._backend.open()
        delay = self.config.settle_s if settle_s is None else float(settle_s)
        if delay > 0:
            time.sleep(delay)

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def flush_input(self) -> None:
        with self._io_lock:
            self.serial.reset_input_buffer()

    # ── 收发 ─────────────────────────────────────────────────

    def send_hardware(self, frame: bytes | CanFrame) -> None:
        if isinstance(frame, CanFrame):
            frame = ZerthCanFdProtocol.pack_frame(frame.can_id, frame.data, brs=frame.brs)
        with self._io_lock:
            self.serial.write(frame)
            self.serial.flush()

    def send_protocol(self, protocol_frame: Any) -> None:
        """发送 ``ZerthCanFdProtocol.build_*`` 返回的已封包线数据。"""
        if isinstance(protocol_frame, CanFrame):
            self.send_hardware(protocol_frame)
            return
        self.send_hardware(bytes(protocol_frame))

    def read_hardware_frame(self, timeout_s: float = 0.2) -> bytes | None:
        """从硬件读取一帧完整桥接报文。

        ``timeout_s > 0``：阻塞等待至超时。
        ``timeout_s <= 0``：非阻塞，仅从已有缓冲尝试拼出一帧（供 drain 抽干）。
        """
        with self._io_lock:
            return self._read_hardware_frame_unlocked(timeout_s)

    def _read_hardware_frame_unlocked(self, timeout_s: float = 0.2) -> bytes | None:
        ser = self.serial
        timeout = float(timeout_s) if timeout_s is not None else 0.0
        blocking = timeout > 0.0
        deadline = time.monotonic() + max(0.0, timeout)

        while True:
            if blocking and time.monotonic() >= deadline:
                return None
            if not blocking:
                in_w = getattr(ser, "in_waiting", None)
                if in_w is None and hasattr(ser, "inWaiting"):
                    try:
                        in_w = ser.inWaiting()
                    except Exception:
                        in_w = None
                # 无 in_waiting 时仍尝试一次非阻塞 read；缓冲空则下面返回 None
                if in_w is not None and int(in_w) <= 0:
                    return None

            remain = max(0.001, deadline - time.monotonic()) if blocking else 0.0
            b = ser.read(1, timeout=remain)
            if not b:
                return None
            if not self._adapter.valid_header(b[0]):
                continue

            # 已对齐到帧头后，给短窗口把剩余字节补齐（即使外层是非阻塞）
            rest_deadline = time.monotonic() + 0.005
            rest = bytearray()
            while len(rest) < 5 and time.monotonic() < rest_deadline:
                chunk = ser.read(
                    5 - len(rest),
                    timeout=max(0.001, rest_deadline - time.monotonic()),
                )
                if chunk:
                    rest.extend(chunk)
            if len(rest) < 5:
                continue

            dlc = rest[4]
            if dlc < 0 or dlc > 64:
                continue

            payload_deadline = time.monotonic() + 0.005 + dlc * 0.0005
            payload = bytearray()
            while len(payload) < dlc and time.monotonic() < payload_deadline:
                chunk = ser.read(
                    dlc - len(payload),
                    timeout=max(0.001, payload_deadline - time.monotonic()),
                )
                if chunk:
                    payload.extend(chunk)
            if len(payload) < dlc:
                continue

            return bytes(b) + bytes(rest) + bytes(payload)

    def drain_hardware_frames(
        self,
        *,
        first_timeout_ms: int = 0,
        max_frames: int = 64,
        nonblocking_lock: bool = False,
    ) -> list[bytes]:
        """先按需 poll USB，再抽干所有完整桥接帧。

        ``nonblocking_lock=True``：拿不到 IO 锁则立即返回空列表
        （供后台 RX 泵，避免与控制环发令互堵）。
        """
        if nonblocking_lock:
            acquired = self._io_lock.acquire(blocking=False)
            if not acquired:
                return []
        else:
            self._io_lock.acquire()
        try:
            ser = self.serial
            rbf = getattr(ser, "read_bridge_frames", None)
            if callable(rbf):
                first_t = (float(first_timeout_ms) / 1000.0) if first_timeout_ms > 0 else 0.0
                return rbf(timeout_s=first_t, max_frames=max_frames)

            poll = (
                getattr(ser, "poll_to_bridge_buf", None)
                or getattr(ser, "poll_rx", None)
            )
            if callable(poll):
                poll(timeout_ms=int(first_timeout_ms), max_packets=max_frames)

            out: list[bytes] = []
            first_t = (float(first_timeout_ms) / 1000.0) if first_timeout_ms > 0 else 0.0
            fr = self._read_hardware_frame_unlocked(timeout_s=first_t)
            if fr is not None:
                out.append(fr)

            while len(out) < max_frames:
                in_w = getattr(ser, "in_waiting", None)
                if in_w is None and hasattr(ser, "inWaiting"):
                    try:
                        in_w = ser.inWaiting()
                    except Exception:
                        in_w = None

                if in_w is not None and int(in_w) <= 0:
                    break

                fr = self._read_hardware_frame_unlocked(timeout_s=0.0)
                if fr is None:
                    break
                out.append(fr)

            return out
        finally:
            self._io_lock.release()

    def read_can_frame(self, timeout_s: float = 0.2) -> CanFrame | None:
        raw = self.read_hardware_frame(timeout_s)
        if raw is None:
            return None
        can_id, data, _dlc = self._adapter.unpack(raw)
        brs = False
        if isinstance(self._adapter, SerialBridgeAdapter):
            brs = raw[0] == SerialBridgeAdapter.HEADER_BRS
        return CanFrame(can_id=can_id, data=data, brs=brs)

    def read_until(
        self,
        predicate: Callable[[bytes], Any | None],
        *,
        timeout_s: float = 1.0,
        flush: bool = False,
    ) -> Any | None:
        if flush:
            self.flush_input()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            frame = self.read_hardware_frame(timeout_s=min(0.1, deadline - time.monotonic()))
            if frame is None:
                continue
            try:
                result = predicate(frame)
            except ValueError:
                continue
            if result is not None:
                return result
        return None

    def read_feedback(
        self,
        motor_id: int | None = None,
        *,
        timeout_s: float = 1.0,
        flush: bool = True,
    ):
        mid = self.motor_id if motor_id is None else int(motor_id)

        def _parse(frame: bytes):
            return ZerthCanFdProtocol.parse_feedback(frame, motor_id=mid)

        return self.read_until(_parse, timeout_s=timeout_s, flush=flush)

    def select_mode(
        self,
        mode: int,
        *,
        feedback_dlc: int = 24,
        period_ms: int = 10,
        bitrate_switch: int = 0,
        motor_id: int | None = None,
        variant_dlc: int = 4,
    ) -> None:
        mid = self.motor_id if motor_id is None else int(motor_id)
        self.send_protocol(
            ZerthCanFdProtocol.build_mode_select(
                mid,
                mode,
                feedback_dlc,
                int(bitrate_switch),
                period_ms,
                variant_dlc=variant_dlc,
            )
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
    "HardwareBackend",
    "TransportConfig",
    "create_adapter",
    "create_backend",
    "list_backends",
    "register_adapter",
    "register_backend",
]
