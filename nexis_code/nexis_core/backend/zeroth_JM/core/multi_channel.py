"""多 CAN 通道协调：主机高精度时间戳 + 通道偏移校准。

说明
----
多个串口转 CAN 时，操作系统调度与 USB 栈会导致各 COM 口到达时间不一致，
且长期存在时钟漂移。本模块在**主机收到帧的时刻**打 ``perf_counter`` 时间戳，
再配合配置里的 ``time_offset_s`` 做静态延迟补偿；无法替代硬件级同步。

适用场景
- 离线对齐 / 日志回放 / 软实时多轴状态融合
- 不适合硬实时闭环（应使用单总线或带硬件时间戳的 CAN 分析仪）
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable

try:
    from core.hardware_config import HardwareConfigStore, MotorSpec, build_motor_converter, get_config_store
    from core.transport import CanTransport, TransportConfig
    from core.zerth_canfd_protocol import ZerthCanFdProtocol
    from core.zerth_sdk import ZerothBus, ZerothMotor
except ImportError:
    from hardware_config import HardwareConfigStore, MotorSpec, build_motor_converter, get_config_store
    from transport import CanTransport, TransportConfig
    from zerth_canfd_protocol import ZerthCanFdProtocol
    from zerth_sdk import ZerothBus, ZerothMotor


@dataclass(frozen=True)
class TimedFrame:
    """带主机接收时间戳的桥接线格式帧。"""

    channel: str
    raw: bytes
    host_time_s: float
    aligned_time_s: float


class ChannelBus:
    """单逻辑 CAN 通道：Transport + 时间偏移。"""

    def __init__(self, channel: str, transport: CanTransport, *, time_offset_s: float = 0.0) -> None:
        self.channel = channel
        self.transport = transport
        self.time_offset_s = float(time_offset_s)

    def connect(self) -> None:
        self.transport.connect()

    def close(self) -> None:
        self.transport.close()

    def read_timed_frame(self, timeout_s: float = 0.05) -> TimedFrame | None:
        t0 = time.perf_counter()
        raw = self.transport.read_hardware_frame(timeout_s)
        if raw is None:
            return None
        t_rx = time.perf_counter()
        return TimedFrame(
            channel=self.channel,
            raw=raw,
            host_time_s=t_rx,
            aligned_time_s=t_rx + self.time_offset_s,
        )


class MultiChannelHub:
    """管理多个 CAN 通道，按对齐时间戳轮询收帧。"""

    def __init__(self, store: HardwareConfigStore | None = None) -> None:
        self._store = store or get_config_store()
        self._channels: dict[str, ChannelBus] = {}
        self._lock = Lock()

    def list_channels(self) -> list[str]:
        return self._store.list_can_channels()

    def open_channel(self, name: str) -> ChannelBus:
        ch = self._store.can_channel_spec(name)
        cfg = self._store.transport_config_for_channel(name)
        if not self._store.features.host_timestamp and "host_timestamp" not in cfg.extra:
            cfg.extra["host_timestamp"] = False
        t = CanTransport(cfg)
        bus = ChannelBus(ch.name, t, time_offset_s=ch.time_offset_s)
        with self._lock:
            self._channels[ch.name] = bus
        return bus

    def open_all_enabled(self) -> dict[str, ChannelBus]:
        for name in self.list_channels():
            try:
                spec = self._store.can_channel_spec(name)
            except RuntimeError:
                continue
            if spec.enabled:
                self.open_channel(name)
        return dict(self._channels)

    def close_all(self) -> None:
        with self._lock:
            for bus in self._channels.values():
                bus.close()
            self._channels.clear()

    def poll_timed_frames(
        self,
        *,
        timeout_s: float = 0.01,
        predicate: Callable[[TimedFrame], Any | None] | None = None,
    ) -> list[TimedFrame]:
        out: list[TimedFrame] = []
        with self._lock:
            items = list(self._channels.items())
        for _name, bus in items:
            tf = bus.read_timed_frame(timeout_s)
            if tf is None:
                continue
            if predicate is not None:
                if predicate(tf) is None:
                    continue
            out.append(tf)
        out.sort(key=lambda f: f.aligned_time_s)
        return out

    def register_motor(self, motor_name: str) -> tuple[ChannelBus, ZerothMotor]:
        spec = self._store.motor_spec(motor_name)
        ch = spec.can_channel
        with self._lock:
            if ch not in self._channels:
                self.open_channel(ch)
            cb = self._channels[ch]
        uc = build_motor_converter(spec)
        zb = ZerothBus(cb.transport)
        motor = ZerothMotor(spec.motor_id, zb, profile_name=spec.profile or "protocol_raw")
        motor.uc = uc  # type: ignore[assignment]
        motor.profile_name = spec.profile or motor_name
        motor.can_channel = ch  # type: ignore[attr-defined]
        return cb, motor


def estimate_channel_offset(
    hub: MultiChannelHub,
    ref_channel: str,
    other_channel: str,
    *,
    samples: int = 50,
    poll_timeout_s: float = 0.02,
) -> float:
    """简易校准：以参考通道首帧时间为 0，统计另一通道平均到达延迟（秒）。

    需在两条总线上有相近时刻的周期性反馈（如相同 period_ms 的 type24）。
    返回建议写入 ``can_channels.<other>.time_offset_s`` 的偏移量。
    """
    ref_bus = hub._channels.get(ref_channel) or hub.open_channel(ref_channel)
    oth_bus = hub._channels.get(other_channel) or hub.open_channel(other_channel)
    ref_bus.connect()
    oth_bus.connect()

    ref_times: list[float] = []
    oth_times: list[float] = []
    deadline = time.perf_counter() + max(1.0, samples * poll_timeout_s * 2)
    while len(ref_times) < samples and time.perf_counter() < deadline:
        tf = ref_bus.read_timed_frame(poll_timeout_s)
        if tf is not None:
            ref_times.append(tf.host_time_s)
        tf2 = oth_bus.read_timed_frame(poll_timeout_s)
        if tf2 is not None:
            oth_times.append(tf2.host_time_s)

    if not ref_times or not oth_times:
        return 0.0
    # 配对最早样本估计固定延迟差
    delta = (oth_times[0] - ref_times[0])
    return -float(delta)
