"""面向对象的 Zeroth 电机高级 SDK 封装。

分层（自上而下）：
  用户应用  →  ZerothBus / ZerothMotor（本模块，SI 物理量 API）
            →  ZerthCanFdProtocol（协议编解码）
            →  CanTransport + Adapter / HardwareBackend（传输与硬件）

用户应优先只依赖本模块；切换硬件时传入 ``TransportConfig``。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional, Union

try:
    from core.hardware_config import MotorUnitConverter, build_motor_converter
    from core.transport import (
        CanTransport,
        DEFAULT_ADAPTER,
        DEFAULT_BAUD,
        TransportConfig,
    )
    from core.zerth_can_adapter import SignalMappingStore, UnitConverter
    from core.zerth_canfd_protocol import RunningMode, ZerthCanFdProtocol
    from core.zerth_param_io import read_eeprom, read_ram, write_eeprom, write_ram
except ImportError:
    from hardware_config import MotorUnitConverter, build_motor_converter
    from transport import (
        CanTransport,
        DEFAULT_ADAPTER,
        DEFAULT_BAUD,
        TransportConfig,
    )
    from zerth_can_adapter import SignalMappingStore, UnitConverter
    from zerth_canfd_protocol import RunningMode, ZerthCanFdProtocol
    from zerth_param_io import read_eeprom, read_ram, write_eeprom, write_ram

# 历史拼写别名
ZerothCanFdProtocol = ZerthCanFdProtocol

TransportLike = Union[TransportConfig, CanTransport, str]


@dataclass
class MotorState:
    """电机的物理单位状态数据（SI 单位）"""
    motor_id: int
    running_mode: Optional[int] = None
    position: Optional[float] = None
    velocity: Optional[float] = None
    torque: Optional[float] = None
    voltage: Optional[float] = None
    pwm: Optional[float] = None
    mosfet_temp: Optional[int] = None
    motor_temp: Optional[int] = None
    mcu_temp: Optional[int] = None
    warning_code: Optional[int] = None
    error_code: Optional[int] = None
    # 主机收到该帧时的 monotonic 时间戳（秒）
    recv_mono_s: Optional[float] = None

    def __str__(self) -> str:
        parts = []
        if self.torque is not None:
            parts.append(f"T={self.torque:.3f}")
        if self.velocity is not None:
            parts.append(f"ω={self.velocity:.3f}")
        if self.position is not None:
            parts.append(f"θ={self.position:.3f}")
        if self.voltage is not None:
            parts.append(f"U={self.voltage:.1f}")
        if self.mosfet_temp is not None:
            parts.append(f"Temp={self.mosfet_temp}C")
        if self.error_code:
            parts.append(f"Err={self.error_code}")
        return "  -> " + ", ".join(parts)


class ZerothBus:
    """高级总线：管理链路连接与多电机注册。

    推荐用法::

        cfg = TransportConfig.usb2can(index=0, dbit_baud=5_000_000)
        with ZerothBus(cfg) as bus:
            motor = bus.register_motor(1)

        # 或兼容旧端口字符串
        with ZerothBus("COM17") as bus: ...
        with ZerothBus("usb2can:0") as bus: ...
    """

    def __init__(
        self,
        transport: TransportLike = "COM17",
        adapter: str = DEFAULT_ADAPTER,
        baud: int = DEFAULT_BAUD,
        *,
        backend: str | None = None,
        abit_baud: int = 1_000_000,
        dbit_baud: int = 5_000_000,
        channel: int = 0,
        motor_id_default: int = 1,
    ):
        if isinstance(transport, CanTransport):
            self.transport = transport
            self.config = transport.config
        elif isinstance(transport, TransportConfig):
            self.config = transport
            self.transport = CanTransport(transport, motor_id=motor_id_default)
        else:
            self.config = TransportConfig.from_port(
                str(transport),
                backend=backend,
                baud=baud,
                wire_adapter=adapter,
                abit_baud=abit_baud,
                dbit_baud=dbit_baud,
                channel=channel,
            )
            self.transport = CanTransport(self.config, motor_id=motor_id_default)

        self.port = self.config.display_name()
        self.adapter_name = self.config.wire_adapter
        self.baud = self.config.baud
        self.motors: dict[int, ZerothMotor] = {}
        self._last_poll_frame_count: int = 0
        self._last_poll_skipped: list[str] = []

    @classmethod
    def open_serial(cls, port: str, **kwargs: Any) -> ZerothBus:
        return cls(TransportConfig.serial(port, **kwargs))

    @classmethod
    def open_usb2can(cls, index: int = 0, **kwargs: Any) -> ZerothBus:
        return cls(TransportConfig.usb2can(index=index, **kwargs))

    @classmethod
    def open_controlcanfd(cls, **kwargs: Any) -> ZerothBus:
        return cls(TransportConfig.controlcanfd(**kwargs))

    def connect(self) -> None:
        self.transport.connect()

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> ZerothBus:
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def register_motor(self, motor_id: int, profile_name: str = "J1_unit_profile") -> ZerothMotor:
        motor = ZerothMotor(motor_id, self, profile_name)
        self.motors[motor_id] = motor
        return motor

    def scan(self, timeout_s: float = 0.1) -> list[int]:
        online_ids = []
        for mid in range(16):
            try:
                fb = read_eeprom(self.transport, 27, motor_id=mid, timeout_s=timeout_s)
                if fb is not None:
                    online_ids.append(mid)
            except Exception:
                pass
        return online_ids

    def drain_raw_frames(
        self,
        timeout_s: float = 0.0,
        *,
        max_frames: int = 64,
        nonblocking_lock: bool = False,
    ) -> list[bytes]:
        """仅从硬件抽帧（可放在 IO 锁内）；不做协议解析。

        - ``timeout_s > 0``：首次 USB poll 上限（至少 1ms）
        - ``timeout_s <= 0``：短抽干——usb2can 层用 ``GS_USB_DRAIN_TIMEOUT_MS``（约 1ms）
          拉一包（历史兼容；``poll_timeout_s=0`` 的后台泵依赖此行为）
        - ``nonblocking_lock``：拿不到锁则返回空（后台泵用）
        """
        if float(timeout_s) > 0.0:
            poll_ms = max(1, int(round(float(timeout_s) * 1000.0)))
        else:
            # 0 → 交给驱动短抽干（勿写成“绝不读 USB”，否则收不到反馈）
            poll_ms = 0
        drain = getattr(self.transport, "drain_hardware_frames", None)
        if callable(drain):
            return drain(
                first_timeout_ms=poll_ms,
                max_frames=max_frames,
                nonblocking_lock=nonblocking_lock,
            )
        frames: list[bytes] = []
        fr = self.transport.read_hardware_frame(
            timeout_s=(poll_ms / 1000.0) if poll_ms > 0 else 0.0
        )
        if fr is not None:
            frames.append(fr)
        return frames

    def ingest_feedback_frames(self, frames: list[bytes]) -> dict[int, MotorState]:
        """解析已抽到的原始帧并更新电机 latest 缓存（无需占 IO 锁）。"""
        updated: dict[int, MotorState] = {}
        skipped: list[str] = []
        for raw in frames:
            try:
                # 只收周期/一发一收回传（seq=0xF）。勿 fallback 解析 0x000 等噪声帧，
                # 否则 motor_id=0 会被灌入离谱位置。
                fb = ZerthCanFdProtocol.parse_feedback(
                    raw, motor_id=None, require_period_seq=True
                )
            except ValueError:
                try:
                    cid, _d, dlc = ZerthCanFdProtocol.adapter.unpack(raw)
                    skipped.append(f"0x{int(cid):X}/d{dlc}")
                except Exception:
                    skipped.append("unpack?")
                continue
            mid = int(fb.can_id) >> 4
            motor = self.motors.get(mid)
            if motor is None:
                skipped.append(f"0x{int(fb.can_id):X}/unreg")
                continue
            st = motor._store_feedback(fb, recv_mono_s=time.monotonic())
            updated[mid] = st
        self._last_poll_frame_count = len(frames)
        self._last_poll_skipped = skipped
        return updated

    def poll_feedback(
        self,
        timeout_s: float = 0.0,
        *,
        max_frames: int = 64,
        nonblocking_lock: bool = False,
    ) -> dict[int, MotorState]:
        """抽干总线上的周期反馈，更新已注册电机的缓存。

        返回本拍成功更新的 ``{motor_id: MotorState}``。

        - ``timeout_s > 0``：首次 USB poll 上限（至少 1ms，WinUSB 需要）
        - ``timeout_s <= 0``：短抽干（驱动层约 1ms），用于后台泵 ``poll_timeout_s=0``
        - ``nonblocking_lock=True``：IO 锁被占用则跳过本拍（不阻塞发令）
        """
        frames = self.drain_raw_frames(
            timeout_s=timeout_s,
            max_frames=max_frames,
            nonblocking_lock=nonblocking_lock,
        )
        return self.ingest_feedback_frames(frames)


class ZerothMotor:
    """高级电机对象：SI 物理量控制与参数读写。"""

    def __init__(
        self,
        motor_id: int,
        bus: ZerothBus,
        profile_name: str = "J1_unit_profile",
        *,
        unit_converter: MotorUnitConverter | UnitConverter | None = None,
        can_channel: str | None = None,
    ):
        self.motor_id = motor_id
        self.bus = bus
        self.profile_name = profile_name
        self.can_channel = can_channel

        if unit_converter is not None:
            self.uc = unit_converter
        else:
            self.store = SignalMappingStore()
            self.store.load()
            self.store.set_active_profile(profile_name)
            self.uc = UnitConverter(self.store)

        self._latest_state: MotorState | None = None
        self._latest_fb: Any | None = None
        self._latest_mono_s: float | None = None
        # 共享总线轮询依赖 bus.motors；open_motor 等入口也会走本构造
        self.bus.motors[int(motor_id)] = self

    @property
    def units(self) -> dict[str, str]:
        return self.uc.units

    def _store_feedback(self, fb: Any, *, recv_mono_s: float | None = None) -> MotorState:
        """把原始 FeedbackFrame 换成 SI 状态并写入缓存。"""
        ts = time.monotonic() if recv_mono_s is None else float(recv_mono_s)
        self._latest_fb = fb
        state = MotorState(
            motor_id=self.motor_id,
            running_mode=getattr(fb, "running_mode", None),
            position=self.uc.to_physical("position", fb.position)
            if getattr(fb, "position", None) is not None
            else None,
            velocity=self.uc.to_physical("velocity", fb.velocity)
            if getattr(fb, "velocity", None) is not None
            else None,
            torque=self.uc.to_physical("current", fb.current)
            if getattr(fb, "current", None) is not None
            else None,
            voltage=self.uc.to_physical("voltage", fb.voltage)
            if getattr(fb, "voltage", None) is not None
            else None,
            pwm=self.uc.to_physical("pwm", fb.pwm)
            if getattr(fb, "pwm", None) is not None
            else None,
            mosfet_temp=getattr(fb, "mosfet_temp", None),
            motor_temp=getattr(fb, "motor_temp", None),
            mcu_temp=getattr(fb, "mcu_temp", None),
            warning_code=getattr(fb, "warning_code", None),
            error_code=getattr(fb, "error_code", None),
            recv_mono_s=ts,
        )
        self._latest_state = state
        self._latest_mono_s = ts
        return state

    def get_latest_state(self) -> Optional[MotorState]:
        """非阻塞：返回缓存中最近一次解析成功的反馈状态。

        不会读总线。若从未收到过反馈，返回 ``None``。
        周期回传场景下，通常先 ``bus.poll_feedback()`` 再调用本接口。
        """
        return self._latest_state

    def get_latest_feedback(self) -> Any | None:
        """非阻塞：返回缓存中最近一次原始 ``FeedbackFrame``（协议 raw）。"""
        return self._latest_fb

    def wait_state(
        self,
        timeout_s: float = 0.3,
        *,
        flush: bool = False,
        newer_than_mono_s: float | None = None,
    ) -> Optional[MotorState]:
        """阻塞等待本电机最新周期反馈（带超时）。

        - 在 ``timeout_s`` 内等到 ``(motor_id<<4)|0x0F`` 反馈则更新缓存并返回
        - 超时返回 ``None``（``get_latest_state()`` 仍可能保留更早的缓存）
        - ``newer_than_mono_s``：若给出，必须收到时间戳严格更新的新帧

        多电机共享总线时内部走 ``bus.poll_feedback``，避免串行读丢帧。
        """
        if flush:
            self.bus.transport.flush_input()

        t0 = time.monotonic()
        deadline = t0 + max(0.0, float(timeout_s))
        baseline = (
            float(newer_than_mono_s)
            if newer_than_mono_s is not None
            else (self._latest_mono_s if self._latest_mono_s is not None else t0 - 1e9)
        )

        # 已有“足够新”的缓存则直接返回
        if (
            self._latest_state is not None
            and self._latest_mono_s is not None
            and self._latest_mono_s > baseline
            and newer_than_mono_s is not None
        ):
            return self._latest_state

        while time.monotonic() < deadline:
            remain = deadline - time.monotonic()
            if remain <= 0:
                break

            if self.bus.motors:
                updated = self.bus.poll_feedback(
                    timeout_s=min(0.005, remain), max_frames=64
                )
                st = updated.get(self.motor_id)
                # 本拍新帧用 >=：Windows 默认 monotonic 分辨率约 16ms，
                # 同一时刻的第二帧若用 > 会被当成旧数据丢掉。
                if st is not None and (st.recv_mono_s or 0) >= baseline:
                    return st
                if (
                    self._latest_state is not None
                    and self._latest_mono_s is not None
                    and self._latest_mono_s > baseline
                ):
                    return self._latest_state
            else:
                fb = self.bus.transport.read_feedback(
                    motor_id=self.motor_id,
                    timeout_s=min(0.05, remain),
                    flush=False,
                )
                if fb is not None:
                    return self._store_feedback(fb)

        return None

    def get_state(self, timeout_s: float = 0.3, flush: bool = False) -> Optional[MotorState]:
        """兼容旧接口：等价于 ``wait_state``（阻塞等待反馈）。"""
        return self.wait_state(timeout_s=timeout_s, flush=flush)

    def enable(
        self,
        mode: RunningMode,
        feedback_dlc: int = 24,
        period_ms: int = 10,
        variant_dlc: int = 4,
        bitrate_switch: int = 0,
        retries: int = 2,
    ) -> None:
        count = max(1, int(retries))
        for i in range(count):
            self.bus.transport.select_mode(
                mode,
                feedback_dlc=feedback_dlc,
                period_ms=period_ms,
                bitrate_switch=bitrate_switch,
                motor_id=self.motor_id,
                variant_dlc=variant_dlc,
            )
            if i < count - 1:
                time.sleep(0.05)
        time.sleep(0.05)

    def disable(self) -> None:
        """失能电机：先归零力矩，再发 MCU 复位帧。"""
        self.set_current(0.0)
        time.sleep(0.05)
        cmd = ZerthCanFdProtocol.build_mcu_reset(self.motor_id)
        self.bus.transport.send_protocol(cmd)
        time.sleep(0.05)

    def set_current(self, target_torque: float) -> None:
        raw_val = self.uc.to_raw("current", target_torque)
        cmd = ZerthCanFdProtocol.build_current_cmd(self.motor_id, target_current=raw_val)
        self.bus.transport.send_protocol(cmd)

    def set_profile_velocity(self, target_velocity: float, limit_torque: float) -> None:
        raw_vel = self.uc.to_raw("velocity", target_velocity)
        raw_curr = self.uc.to_raw("current", limit_torque)
        cmd = ZerthCanFdProtocol.build_profile_velocity_cmd(
            self.motor_id,
            limit_current=raw_curr,
            target_velocity=raw_vel,
        )
        self.bus.transport.send_protocol(cmd)

    def set_profile_position(
        self,
        target_position: float,
        limit_velocity: float,
        limit_torque: float,
        profile: bool = True,
        *,
        brs: bool = True,
    ) -> None:
        raw_pos = self.uc.to_raw("position", target_position)
        raw_vel = self.uc.to_raw("velocity", limit_velocity)
        raw_curr = self.uc.to_raw("current", limit_torque)
        cmd = ZerthCanFdProtocol.build_position_cmd(
            self.motor_id,
            limit_current=raw_curr,
            limit_velocity=raw_vel,
            target_position=raw_pos,
            profile=profile,
            brs=brs,
        )
        self.bus.transport.send_protocol(cmd)

    def set_mit(
        self,
        target_position: float,
        target_velocity: float,
        kp: float,
        kd: float,
        feedforward_torque: float = 0.0,
        limit_torque: float = 320.0,
        kp_scale: int | None = None,
        kd_scale: int | None = None,
        p_enable: int | None = None,
        d_enable: int | None = None,
        variant_dlc: int = 12,
        brs: bool = True,
    ) -> None:
        raw_pos = self.uc.to_raw("position", target_position)
        raw_vel = self.uc.to_raw("velocity", target_velocity)
        raw_curr = self.uc.to_raw("current", feedforward_torque)
        raw_limit = self.uc.to_raw("current", limit_torque)
        cmd = ZerthCanFdProtocol.build_mit_cmd(
            self.motor_id,
            limit_current=raw_limit,
            target_current=raw_curr,
            target_velocity=raw_vel,
            target_position=raw_pos,
            kp_scale=kp_scale,
            kd_scale=kd_scale,
            p_enable=p_enable,
            d_enable=d_enable,
            variant_dlc=variant_dlc,
            brs=brs,
        )
        self.bus.transport.send_protocol(cmd)

    def read_ram(self, addr: int, timeout_s: float = 0.8) -> Optional[Any]:
        return read_ram(self.bus.transport, addr, motor_id=self.motor_id, timeout_s=timeout_s)

    def write_ram(self, addr: int, value: float) -> None:
        write_ram(self.bus.transport, addr, value, motor_id=self.motor_id)

    def read_eeprom(self, addr: int, timeout_s: float = 0.8) -> Optional[Any]:
        return read_eeprom(self.bus.transport, addr, motor_id=self.motor_id, timeout_s=timeout_s)

    def write_eeprom(self, addr: int, value: int, settle_s: float = 0.1) -> None:
        write_eeprom(self.bus.transport, addr, value, motor_id=self.motor_id, settle_s=settle_s)
