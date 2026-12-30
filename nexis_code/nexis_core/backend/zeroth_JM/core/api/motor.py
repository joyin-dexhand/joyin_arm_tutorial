from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from core.api.interface import MotorState, ReadWriteInterface
from core.config import (
    HardwareConfigStore,
    MotorSpec,
    build_motor_converter,
    get_config_store,
)
from core.protocol import (
    RunningMode,
    ZerthCanFdProtocol,
    read_eeprom,
    read_ram,
    write_eeprom,
    write_ram,
)
from core.transport import CanTransport
from core.zerth_sdk import ZerothBus, ZerothMotor


@dataclass
class MotorConfig:
    """从硬件预设解析出的完整电机配置。"""
    name: str
    motor_id: int
    can_channel: str
    device_backend: str
    device_config: dict[str, Any] = field(default_factory=dict)
    channel_config: dict[str, Any] = field(default_factory=dict)
    signal_profile: str = "protocol_raw"
    transport_config_path: str | Path | None = None


def _resolve_preset_path(
    preset_name_or_path: str,
    preset_dir: str | Path | None = None,
) -> Path:
    """解析预设路径：支持预设名（自动查找）或完整路径。"""
    p = Path(preset_name_or_path)
    if p.is_file():
        return p.resolve()
    if preset_dir:
        candidate = Path(preset_dir) / f"{preset_name_or_path}.json"
        if candidate.is_file():
            return candidate.resolve()
        candidate = Path(preset_dir) / preset_name_or_path
        if candidate.is_file():
            return candidate.resolve()
    search_dirs = [
        Path.cwd(),
        Path(__file__).resolve().parent.parent.parent / "example" / "hardware_presets",
        Path(__file__).resolve().parent.parent.parent / "example",
    ]
    for d in search_dirs:
        for name in (f"{preset_name_or_path}.json", preset_name_or_path):
            candidate = d / name
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(
        f"preset {preset_name_or_path!r} not found "
        f"(searched: {[str(d) for d in search_dirs]})"
    )


class SingleMotorAPI(ReadWriteInterface):
    """单电机高级操作接口。

    用法::

        # 从硬件预设创建
        with SingleMotorAPI.from_preset("single_zeroth_usb2can", "J1") as motor:
            motor.enable_current_mode()
            motor.set_current(1.0)

            # 阻塞读：确保拿到最新反馈
            state = motor.read_state(timeout_s=0.3)

            # 立即读：拿缓存，不等待
            state = motor.read_state_immediate()

        # 从配置路径创建
        with SingleMotorAPI.from_config("path/to/config.json", "J1") as motor:
            ...
    """

    def __init__(
        self,
        motor_config: MotorConfig,
        *,
        store: HardwareConfigStore | None = None,
    ) -> None:
        self.config = motor_config
        self._store = store
        self._bus: ZerothBus | None = None
        self._motor: ZerothMotor | None = None
        self._unit_converter = None
        self._is_open = False
        self._bg_running = False
        self._bg_thread: threading.Thread | None = None
        self._bg_period_s = 0.001
        self._bg_poll_timeout_s = 0.001

    # ── 工厂方法 ────────────────────────────────────────

    @classmethod
    def from_preset(
        cls,
        preset_name_or_path: str,
        motor_name: str,
        *,
        preset_dir: str | Path | None = None,
    ) -> SingleMotorAPI:
        config_path = _resolve_preset_path(preset_name_or_path, preset_dir)
        return cls.from_config(config_path, motor_name)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        motor_name: str,
    ) -> SingleMotorAPI:
        config_path = Path(config_path).resolve()
        store = HardwareConfigStore(config_path)
        spec = store.motor_spec(motor_name)
        ch = store.can_channel_spec(spec.can_channel)
        dev = store.device_spec(ch.device)

        mc = MotorConfig(
            name=spec.name,
            motor_id=spec.motor_id,
            can_channel=spec.can_channel,
            device_backend=dev.backend,
            device_config=dict(dev.raw),
            channel_config=dict(ch.raw),
            signal_profile=spec.profile or "protocol_raw",
            transport_config_path=config_path,
        )
        return cls(mc, store=store)

    @classmethod
    def from_motor(cls, motor: Any) -> SingleMotorAPI:
        """从已有 ZerothMotor 实例创建 API 句柄（已连接状态）。"""
        mc = MotorConfig(
            name=getattr(motor, "name", f"m{getattr(motor, 'motor_id', 1)}"),
            motor_id=getattr(motor, "motor_id", 1),
            can_channel=getattr(motor, "can_channel", ""),
            device_backend="",
            device_config={},
            channel_config={},
            signal_profile=getattr(motor, "profile_name", "protocol_raw"),
        )
        api = cls(mc)
        api._motor = motor
        api._bus = getattr(motor, "bus", None)
        api._unit_converter = getattr(motor, "uc", None)
        api._is_open = True
        return api

    # ── 链路管理 ────────────────────────────────────────

    def connect(self) -> None:
        if self._is_open:
            return
        if self._store is None:
            self._store = HardwareConfigStore(self.config.transport_config_path)
        tc = self._store.transport_config_for_channel(self.config.can_channel)
        self._bus = ZerothBus(tc)
        self._bus.connect()

        spec = self._store.motor_spec(self.config.name)
        uc = build_motor_converter(spec)
        self._motor = ZerothMotor(
            self.config.motor_id,
            self._bus,
            profile_name=self.config.signal_profile,
            unit_converter=uc,
        )
        self._unit_converter = uc
        self._is_open = True

    def close(self) -> None:
        self.stop_background_io()
        try:
            self.disable()
        except Exception:
            pass
        if self._bus is not None:
            self._bus.close()
            self._bus = None
        self._motor = None
        self._is_open = False

    @property
    def is_open(self) -> bool:
        return self._is_open

    def start_background_io(
        self,
        *,
        period_s: float = 0.001,
        poll_timeout_s: float = 0.001,
        max_frames: int = 64,
    ) -> None:
        """启动后台 IO 线程，持续刷新 latest 缓存。

        适用于 UI / 日志 / 控制环等需要 ``read_state_immediate()`` 真正保持更新
        的场景。用户不应直接操作线程对象，只需通过本接口启停后台刷新。
        """
        if self._bg_running:
            return
        if not self.is_open:
            self.connect()
        self._bg_period_s = max(0.0, float(period_s))
        self._bg_poll_timeout_s = max(0.0, float(poll_timeout_s))
        self._bg_max_frames = max(1, int(max_frames))
        self._bg_running = True
        self._bg_thread = threading.Thread(
            target=self._background_io_loop,
            name=f"single-motor-io-{self.motor_id}",
            daemon=True,
        )
        self._bg_thread.start()

    def stop_background_io(self, join_timeout_s: float = 1.0) -> None:
        """停止后台 IO 线程。"""
        self._bg_running = False
        th = self._bg_thread
        self._bg_thread = None
        if th is not None and th.is_alive():
            th.join(timeout=float(join_timeout_s))

    def is_background_io_running(self) -> bool:
        """返回后台 IO 是否正在运行。"""
        return bool(self._bg_running and self._bg_thread and self._bg_thread.is_alive())

    def get_last_update_mono_s(self) -> float | None:
        """返回最新缓存的单调时钟时间戳。"""
        st = self.motor.get_latest_state()
        return None if st is None else st.recv_mono_s

    def _background_io_loop(self) -> None:
        while self._bg_running:
            try:
                self.bus.poll_feedback(
                    timeout_s=self._bg_poll_timeout_s,
                    max_frames=self._bg_max_frames,
                )
            except Exception:
                pass
            if self._bg_period_s > 0:
                time.sleep(self._bg_period_s)

    def __enter__(self) -> SingleMotorAPI:
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # ── 内部属性 ────────────────────────────────────────

    @property
    def motor(self) -> ZerothMotor:
        if self._motor is None:
            raise RuntimeError("not connected; call connect() or use 'with'")
        return self._motor

    @property
    def bus(self) -> ZerothBus:
        if self._bus is None:
            raise RuntimeError("not connected; call connect() or use 'with'")
        return self._bus

    @property
    def motor_id(self) -> int:
        return self.config.motor_id

    @property
    def units(self) -> dict[str, str]:
        return self.motor.units

    # ── 阻塞读写（ReadWriteInterface）────────────────────

    def get_state(
        self,
        motor_id: int | None = None,
        timeout_s: float = 0.3,
        flush: bool = False,
    ) -> Optional[MotorState]:
        """阻塞读电机状态（竞品对齐名: Panthera ``get_current_motor_state``）。
        
        ``read_state`` 为旧名。"""
        return self.read_state(motor_id=motor_id, timeout_s=timeout_s, flush=flush)

    def read_state(
        self,
        motor_id: int | None = None,
        timeout_s: float = 0.3,
        flush: bool = False,
    ) -> Optional[MotorState]:
        """阻塞读：等待本电机新反馈 → 返回 MotorState。

        内部调用 ``ZerothMotor.wait_state()``，确保数据从硬件刷新。
        超时返回 ``None``。
        """
        mid = self.motor_id if motor_id is None else int(motor_id)
        st = self.motor.wait_state(
            timeout_s=float(timeout_s),
            flush=flush,
        )
        if st is None:
            return None
        return MotorState(
            motor_id=st.motor_id,
            running_mode=st.running_mode,
            position=st.position,
            velocity=st.velocity,
            torque=st.torque,
            voltage=st.voltage,
            pwm=st.pwm,
            mosfet_temp=st.mosfet_temp,
            motor_temp=st.motor_temp,
            mcu_temp=st.mcu_temp,
            warning_code=st.warning_code,
            error_code=st.error_code,
            recv_mono_s=st.recv_mono_s,
        )

    def write_and_wait(
        self,
        motor_id: int | None = None,
        cmd: Any = None,
        timeout_s: float = 0.5,
    ) -> Optional[Any]:
        """写命令并等待响应（request-response 模式）。

        适用于 RAM/EEPROM 读写等需要等待响应的场景。
        纯命令帧（current/velocity/position）应使用 ``write_immediate``。
        """
        mid = self.motor_id if motor_id is None else int(motor_id)
        if cmd is not None:
            self.bus.transport.send_protocol(cmd)
        self.bus.transport.flush_input()
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            fr = self.bus.transport.read_hardware_frame(
                timeout_s=max(0.01, deadline - time.monotonic())
            )
            if fr is None:
                continue
            try:
                parsed = ZerthCanFdProtocol.parse_feedback(fr, motor_id=mid)
                return parsed
            except ValueError:
                pass
        return None

    # ── 立即读写（ReadWriteInterface）───────────────────

    def get_state_immediate(self, motor_id: int | None = None) -> Optional[MotorState]:
        """立即读缓存（竞品对齐名）。

        ``read_state_immediate`` 为旧名。"""
        return self.read_state_immediate(motor_id=motor_id)

    def read_state_immediate(self, motor_id: int | None = None) -> Optional[MotorState]:
        """立即读：不发起硬件通信，返回缓存最新状态。

        若从未收到过反馈，返回 ``None``。
        """
        _mid = self.motor_id if motor_id is None else int(motor_id)
        st = self.motor.get_latest_state()
        if st is None:
            return None
        return MotorState(
            motor_id=st.motor_id,
            running_mode=st.running_mode,
            position=st.position,
            velocity=st.velocity,
            torque=st.torque,
            voltage=st.voltage,
            pwm=st.pwm,
            mosfet_temp=st.mosfet_temp,
            motor_temp=st.motor_temp,
            mcu_temp=st.mcu_temp,
            warning_code=st.warning_code,
            error_code=st.error_code,
            recv_mono_s=st.recv_mono_s,
        )

    def write_immediate(self, motor_id: int | None = None, cmd: Any = None) -> None:
        """立即写：写入硬件发送缓冲，不等任何确认。"""
        mid = self.motor_id if motor_id is None else int(motor_id)
        if cmd is not None:
            self.bus.transport.send_protocol(cmd)

    # ── 批量接口（单电机委托）───────────────────────────

    def read_all_states(self, timeout_s: float = 0.3) -> dict[int, MotorState]:
        st = self.read_state(motor_id=self.motor_id, timeout_s=timeout_s)
        if st is None:
            return {}
        return {self.motor_id: st}

    def read_all_states_immediate(self) -> dict[int, MotorState]:
        st = self.read_state_immediate(motor_id=self.motor_id)
        if st is None:
            return {}
        return {self.motor_id: st}

    # ── 模式切换 ────────────────────────────────────────

    def enable_current_mode(
        self,
        feedback_dlc: int = 24,
        period_ms: int = 10,
        bitrate_switch: int = 0,
    ) -> None:
        self.motor.enable(
            RunningMode.CURRENT_MODE,
            feedback_dlc=feedback_dlc,
            period_ms=period_ms,
            bitrate_switch=bitrate_switch,
        )

    def enable_velocity_mode(
        self,
        feedback_dlc: int = 24,
        period_ms: int = 10,
        bitrate_switch: int = 0,
    ) -> None:
        self.motor.enable(
            RunningMode.PROFILE_VELOCITY_MODE,
            feedback_dlc=feedback_dlc,
            period_ms=period_ms,
            bitrate_switch=bitrate_switch,
        )

    def enable_position_mode(
        self,
        feedback_dlc: int = 24,
        period_ms: int = 10,
        bitrate_switch: int = 0,
    ) -> None:
        self.motor.enable(
            RunningMode.PROFILE_POSITION_MODE,
            feedback_dlc=feedback_dlc,
            period_ms=period_ms,
            bitrate_switch=bitrate_switch,
        )

    def enable_mit_mode(
        self,
        feedback_dlc: int = 24,
        period_ms: int = 10,
        bitrate_switch: int = 0,
    ) -> None:
        self.motor.enable(
            RunningMode.MIT_MODE,
            feedback_dlc=feedback_dlc,
            period_ms=period_ms,
            bitrate_switch=bitrate_switch,
        )

    def disable(self) -> None:
        self.motor.disable()

    # ── 控制命令 ────────────────────────────────────────

    def set_current(self, torque: float) -> None:
        """设置电流模式目标力矩（SI 单位：Nm）。"""
        self.motor.set_current(torque)

    def set_velocity(self, target_velocity: float, limit_torque: float) -> None:
        """设置轮廓速度模式目标速度（SI 单位：rad/s, Nm）。"""
        self.motor.set_profile_velocity(target_velocity, limit_torque)

    def set_position(
        self,
        target_position: float,
        limit_velocity: float,
        limit_torque: float,
        *,
        brs: bool = True,
    ) -> None:
        """设置轮廓位置模式目标位置（SI 单位：rad, rad/s, Nm）。"""
        self.motor.set_profile_position(
            target_position,
            limit_velocity,
            limit_torque,
            brs=brs,
        )

    def set_mit(
        self,
        target_position: float,
        target_velocity: float,
        kp: float = 0.09,
        kd: float = 1.0,
        feedforward_torque: float = 0.0,
        limit_torque: float = 320.0,
        *,
        brs: bool = True,
        kp_scale: int | None = None,
        kd_scale: int | None = None,
        p_enable: int | None = None,
        d_enable: int | None = None,
    ) -> None:
        """设置 MIT 模式参数（SI 单位）。

        报文 DLC=12 中末尾两字节 ``kp_scale / kd_scale`` 为以 16 为基数（16 = 1.0x 基准增益）
        的在线 PD 缩放参数，范围 0~255，默认均为 16（即 100% 基准增益）。
        注意不能传 1（传 1 仅 6.25% 极低增益）。
        ``brs`` 默认 True：指令帧 0xC0 / GS_CAN_FLAG_BRS（对齐 N32 USB2CAN 主机）。
        """
        ks = 16 if kp_scale is None else int(kp_scale)
        if kp_scale is None and p_enable is not None:
            ks = int(p_enable)
        ds = 16 if kd_scale is None else int(kd_scale)
        if kd_scale is None and d_enable is not None:
            ds = int(d_enable)

        self.motor.set_mit(
            target_position,
            target_velocity,
            kp,
            kd,
            feedforward_torque=feedforward_torque,
            limit_torque=limit_torque,
            brs=brs,
            kp_scale=ks,
            kd_scale=ds,
            p_enable=ks,
            d_enable=ds,
        )

    def set_zero_position(
        self,
        limit_velocity: float = 5.0,
        limit_torque: float = 3.0,
    ) -> None:
        """移动到零位（归零 / home）。

        竞品参考: Robot Motion Controller ``move_to_home`` / ``set_zero_pos``
        (后者为 EEPROM 级校准，此处实现为安全位置归零)
        """
        self.set_position(0.0, limit_velocity=limit_velocity, limit_torque=limit_torque)

    # ── 参数读写（RAM/EEPROM）───────────────────────────

    def read_ram(self, addr: int, timeout_s: float = 0.8) -> Optional[Any]:
        """阻塞读 RAM 参数。"""
        return read_ram(
            self.bus.transport, addr, motor_id=self.motor_id, timeout_s=timeout_s
        )

    def write_ram(self, addr: int, value: float) -> None:
        """写 RAM 参数（立即写，fire-and-forget）。"""
        write_ram(self.bus.transport, addr, value, motor_id=self.motor_id)

    def read_eeprom(self, addr: int, timeout_s: float = 0.8) -> Optional[Any]:
        """阻塞读 EEPROM 参数。"""
        return read_eeprom(
            self.bus.transport, addr, motor_id=self.motor_id, timeout_s=timeout_s
        )

    def write_eeprom(self, addr: int, value: int, settle_s: float = 0.1) -> None:
        """写 EEPROM 参数（等待 settle_s 确保写入完成）。"""
        write_eeprom(
            self.bus.transport, addr, value, motor_id=self.motor_id, settle_s=settle_s
        )
