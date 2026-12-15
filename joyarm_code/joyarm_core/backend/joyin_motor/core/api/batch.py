from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from core.api.interface import MotorState, ReadWriteInterface
from core.api.motor import SingleMotorAPI
from core.hardware_config import HardwareConfigStore, build_motor_converter, get_config_store
from core.protocol import ZerthCanFdProtocol
from core.transport import CanTransport
from core.zerth_sdk import ZerothBus, ZerothMotor


class MultiMotorAPI(ReadWriteInterface):
    """多电机批量操作接口。

    支持以下场景：

    **单通道多电机**（multi-drop CAN 总线）:
    - 多个电机共享同一物理 CAN 通道
    - 通过 ``motor_id`` 区分

    **多通道多电机**（多块 USB2CAN 设备）:
    - 每个通道独立硬件
    - 批量操作时轮询各通道

    用法::

        # 从预设创建（多通道多电机场景）
        hub = MultiMotorAPI.from_preset("multi_2x_zeroth_2ch")
        hub.connect_all()

        # 阻塞批量读取
        states = hub.read_all_states(timeout_s=0.3)
        for motor_name, state in states.items():
            print(f"{motor_name}: {state}")

        # 立即批量读取（仅缓存）
        states = hub.read_all_states_immediate()

        # 访问单电机
        j1 = hub.get_motor("J1")
        j1.set_current(1.0)
        j1.disable()

        hub.close_all()
    """

    def __init__(self, store: HardwareConfigStore | None = None) -> None:
        self._store = store or get_config_store()
        self._motors: dict[str, SingleMotorAPI] = {}
        self._is_open = False
        self._bg_running = False
        self._bg_thread: threading.Thread | None = None
        self._bg_period_s = 0.001
        self._bg_poll_timeout_s = 0.001
        self._bg_max_frames = 128

    # ── 工厂方法 ────────────────────────────────────────

    @classmethod
    def from_preset(
        cls,
        preset_name_or_path: str,
        *,
        preset_dir: str | Path | None = None,
        motor_names: list[str] | None = None,
    ) -> MultiMotorAPI:
        from core.api.motor import _resolve_preset_path

        config_path = _resolve_preset_path(preset_name_or_path, preset_dir)
        return cls.from_config(config_path, motor_names=motor_names)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        *,
        motor_names: list[str] | None = None,
    ) -> MultiMotorAPI:
        config_path = Path(config_path).resolve()
        store = HardwareConfigStore(config_path)

        names = motor_names or store.list_motors()
        hub = cls(store)
        for name in names:
            try:
                motor = SingleMotorAPI.from_config(config_path, name)
                hub._motors[name] = motor
            except (KeyError, RuntimeError):
                continue
        return hub

    # ── 链路管理 ────────────────────────────────────────

    def connect_all(self) -> None:
        by_channel: dict[str, list[SingleMotorAPI]] = {}
        for motor in self._motors.values():
            by_channel.setdefault(motor.config.can_channel, []).append(motor)

        self._buses: dict[str, ZerothBus] = {}
        for ch, motors in by_channel.items():
            if not motors:
                continue
            first = motors[0]
            if first._store is None:
                first._store = self._store or HardwareConfigStore(first.config.transport_config_path)
            store = first._store
            tc = store.transport_config_for_channel(ch)
            bus = ZerothBus(tc)
            bus.connect()
            self._buses[ch] = bus

            for motor in motors:
                if motor._store is None:
                    motor._store = store
                spec = store.motor_spec(motor.config.name)
                uc = build_motor_converter(spec)
                zeroth_motor = ZerothMotor(
                    motor.config.motor_id,
                    bus,
                    profile_name=motor.config.signal_profile,
                    unit_converter=uc,
                    can_channel=ch,
                )
                motor._bus = bus
                motor._motor = zeroth_motor
                motor._unit_converter = uc
                motor._is_open = True

        self._is_open = any(m.is_open for m in self._motors.values())

    def close_all(self) -> None:
        self.stop_background_io()
        try:
            self.disable_all()
        except Exception:
            pass
        for motor in self._motors.values():
            motor._motor = None
            motor._is_open = False
        if hasattr(self, "_buses"):
            for bus in self._buses.values():
                try:
                    bus.close()
                except Exception:
                    pass
            self._buses.clear()
        self._is_open = False

    def close(self) -> None:
        self.close_all()

    def __enter__(self) -> MultiMotorAPI:
        self.connect_all()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close_all()

    @property
    def motor_count(self) -> int:
        return len(self._motors)

    @property
    def motor_names(self) -> list[str]:
        return list(self._motors.keys())

    def start_background_io(
        self,
        *,
        period_s: float = 0.001,
        poll_timeout_s: float = 0.001,
        max_frames: int = 128,
    ) -> None:
        """启动后台 IO 线程，持续刷新所有总线上的 latest 缓存。

        适用于:
        - 控制环内只做 ``read_all_states_immediate()``
        - GUI 实时刷新
        - 高频日志采样
        """
        if self._bg_running:
            return
        if not self._is_open:
            self.connect_all()
        self._bg_period_s = max(0.0, float(period_s))
        self._bg_poll_timeout_s = max(0.0, float(poll_timeout_s))
        self._bg_max_frames = max(1, int(max_frames))
        self._bg_running = True
        self._bg_thread = threading.Thread(
            target=self._background_io_loop,
            name="multi-motor-io",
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
        """返回所有电机缓存中的最新时间戳。"""
        ts = [
            st.recv_mono_s
            for st in self.read_all_states_immediate().values()
            if st.recv_mono_s is not None
        ]
        return max(ts) if ts else None

    def _background_io_loop(self) -> None:
        while self._bg_running:
            try:
                by_channel: dict[str, list[SingleMotorAPI]] = {}
                for m in self._motors.values():
                    by_channel.setdefault(m.config.can_channel, []).append(m)
                for motors in by_channel.values():
                    if not motors:
                        continue
                    motors[0].bus.poll_feedback(
                        timeout_s=self._bg_poll_timeout_s,
                        max_frames=self._bg_max_frames,
                    )
            except Exception:
                pass
            if self._bg_period_s > 0:
                time.sleep(self._bg_period_s)

    def get_motor(self, name: str) -> SingleMotorAPI:
        m = self._motors.get(name)
        if m is None:
            raise KeyError(f"motor {name!r} not found, have: {list(self._motors)}")
        return m

    def get_motor_by_id(self, motor_id: int) -> SingleMotorAPI | None:
        for m in self._motors.values():
            if m.motor_id == motor_id:
                return m
        return None

    # ── 阻塞读写（ReadWriteInterface）────────────────────

    def read_state(
        self, motor_id: int, timeout_s: float = 0.3
    ) -> Optional[MotorState]:
        for m in self._motors.values():
            if m.motor_id == motor_id:
                return m.read_state(motor_id=motor_id, timeout_s=timeout_s)
        return None

    def write_and_wait(
        self, motor_id: int, cmd: Any, timeout_s: float
    ) -> Optional[Any]:
        for m in self._motors.values():
            if m.motor_id == motor_id:
                return m.write_and_wait(
                    motor_id=motor_id, cmd=cmd, timeout_s=timeout_s
                )
        return None

    def read_state_immediate(self, motor_id: int) -> Optional[MotorState]:
        for m in self._motors.values():
            if m.motor_id == motor_id:
                return m.read_state_immediate(motor_id=motor_id)
        return None

    def write_immediate(self, motor_id: int, cmd: Any) -> None:
        for m in self._motors.values():
            if m.motor_id == motor_id:
                m.write_immediate(motor_id=motor_id, cmd=cmd)
                return

    # ── 批量读取：所有电机 ──────────────────────────────

    def refresh_motor_feedback(self, timeout_s: float = 0.3) -> None:
        """主动 poll 各总线刷新内部缓存（竞品对齐名）。

        ``refresh_all`` 为旧名。"""
        self.refresh_all(timeout_s=timeout_s)

    def refresh_all(self, timeout_s: float = 0.3) -> None:
        """主动 poll 各总线刷新内部缓存（不返回数据）。

        多通道场景下依次 poll 各通道，结果可通过
        ``read_all_states_immediate()`` 读取。

        竞品参考: Robot Motion Controller ``refresh_motor_feedback()``
        """
        by_channel: dict[str, list[SingleMotorAPI]] = {}
        for m in self._motors.values():
            by_channel.setdefault(m.config.can_channel, []).append(m)

        for _ch, motors in by_channel.items():
            if not motors:
                continue
            bus = motors[0].bus
            bus.poll_feedback(timeout_s=timeout_s, max_frames=128)

    def get_all_states(self, timeout_s: float = 0.3) -> dict[str, MotorState]:
        """阻塞读所有电机状态（竞品对齐名）。

        ``read_all_states`` 为旧名。"""
        return self.read_all_states(timeout_s=timeout_s)

    def read_all_states(
        self, timeout_s: float = 0.3
    ) -> dict[str, MotorState]:
        """阻塞读所有电机状态（等价于 refresh_all + read_all_states_immediate）。

        >>> states = hub.read_all_states(timeout_s=0.3)
        >>> states["m1"].position
        """
        self.refresh_all(timeout_s=timeout_s)
        return self.read_all_states_immediate()

    def get_all_states_immediate(self) -> dict[str, MotorState]:
        """立即读所有电机缓存（竞品对齐名）。

        ``read_all_states_immediate`` 为旧名。"""
        return self.read_all_states_immediate()

    def read_all_states_immediate(self) -> dict[str, MotorState]:
        """立即读所有电机缓存状态（不发起硬件通信）。

        需要先调用 ``refresh_all()`` 刷新缓存。
        """
        result: dict[str, MotorState] = {}
        for name, m in self._motors.items():
            st = m.read_state_immediate()
            if st is not None:
                result[name] = st
        return result

    # ── 批量控制 ────────────────────────────────────────

    def enable_all(self, running_mode: int, **kwargs: Any) -> None:
        for m in self._motors.values():
            try:
                m.motor.enable(running_mode, **kwargs)
            except Exception:
                pass

    def disable_all(self) -> None:
        for m in self._motors.values():
            try:
                m.motor.disable()
            except Exception:
                pass

    def set_current_cmd(self, values: dict[str, float] | float | Sequence[float]) -> None:
        """批量电流（竞品对齐名: Robot Motion ``set_current_cmd``）。

        ``set_current_all`` 为旧名。"""
        self.set_current_all(values)

    def _to_list(self, values: Any) -> Any:
        """将 numpy array 转 list，确保 isinstance(list/tuple) 正确识别。"""
        return values.tolist() if isinstance(values, np.ndarray) else values

    def set_current_all(self, values: dict[str, float] | float | Sequence[float]) -> None:
        if isinstance(values, (int, float)):
            target_map = {name: float(values) for name in self._motors}
        else:
            values = self._to_list(values)
            if isinstance(values, (list, tuple)):
                names = list(self._motors)
                if len(values) != len(names):
                    raise ValueError(f"expected {len(names)} values, got {len(values)}")
                target_map = dict(zip(names, values))
            else:
                target_map = values
        for name, torque in target_map.items():
            m = self._motors.get(name)
            if m is not None:
                m.set_current(torque)

    def set_velocity_cmd(self, values: dict[str, tuple[float, float]] | tuple[float, float] | Sequence[tuple[float, float]]) -> None:
        """批量速度（竞品对齐名: Robot Motion ``set_velocity_cmd``）。

        ``set_velocity_all`` 为旧名。"""
        self.set_velocity_all(values)

    def set_velocity_all(self, values: dict[str, tuple[float, float]] | tuple[float, float] | Sequence[tuple[float, float]]) -> None:
        if isinstance(values, (tuple, list)) and len(values) > 0 and isinstance(values[0], (int, float)):
            target_map = {name: (float(values[0]), float(values[1])) for name in self._motors}
        else:
            values = self._to_list(values)
            if isinstance(values, (list, tuple)):
                names = list(self._motors)
                if len(values) != len(names):
                    raise ValueError(f"expected {len(names)} values, got {len(values)}")
                target_map = dict(zip(names, values))
            else:
                target_map = values
        for name, (vel, lim_tq) in target_map.items():
            m = self._motors.get(name)
            if m is not None:
                m.set_velocity(vel, lim_tq)

    def set_position_cmd(self, values: dict[str, tuple[float, float, float]] | Sequence[tuple[float, float, float]]) -> None:
        """批量位置（竞品对齐名: Robot Motion ``set_position_cmd``）。

        ``set_position_all`` 为旧名。"""
        self.set_position_all(values)

    def set_position_all(self, values: dict[str, tuple[float, float, float]] | Sequence[tuple[float, float, float]]) -> None:
        values = self._to_list(values)
        if isinstance(values, (list, tuple)):
            names = list(self._motors)
            if len(values) != len(names):
                raise ValueError(f"expected {len(names)} values, got {len(values)}")
            target_map = dict(zip(names, values))
        else:
            target_map = values
        for name, (pos, lim_vel, lim_tq) in target_map.items():
            m = self._motors.get(name)
            if m is not None:
                m.set_position(pos, lim_vel, lim_tq)

    def set_mit_all(
        self,
        pos_cmd: Sequence[float] | float = 0.0,
        vel_cmd: Sequence[float] | float = 0.0,
        kp: Sequence[float] | float = 0.3,
        kd: Sequence[float] | float = 0.5,
        ff_torque: Sequence[float] | float = 0.0,
        limit_torque: Sequence[float] | float = 320.0,
    ) -> None:
        """批量 MIT 控制（竞品对齐名: Robot Motion ``set_mit_cmd``）。

        每个参数可为标量（广播给所有电机）或序列（按 motor_names 顺序分发）。

        >>> hub.set_mit_all(pos_cmd=[0.5, 1.0], kp=0.3, kd=0.5)
        """
        names = list(self._motors)
        params = {
            "pos_cmd": pos_cmd,
            "vel_cmd": vel_cmd,
            "kp": kp,
            "kd": kd,
            "ff_torque": ff_torque,
            "limit_torque": limit_torque,
        }
        expanded: dict[str, list[float]] = {}
        for key, val in params.items():
            val = self._to_list(val)
            if isinstance(val, (int, float)):
                expanded[key] = [float(val)] * len(names)
            elif isinstance(val, (list, tuple)):
                if len(val) != len(names):
                    raise ValueError(f"{key}: expected {len(names)} values, got {len(val)}")
                expanded[key] = [float(v) for v in val]
            else:
                raise TypeError(f"{key}: unsupported type {type(val).__name__}")
        for i, name in enumerate(names):
            m = self._motors.get(name)
            if m is not None:
                m.set_mit(
                    expanded["pos_cmd"][i],
                    expanded["vel_cmd"][i],
                    expanded["kp"][i],
                    expanded["kd"][i],
                    feedforward_torque=expanded["ff_torque"][i],
                    limit_torque=expanded["limit_torque"][i],
                )

    def set_zero_all(
        self,
        limit_velocity: float = 5.0,
        limit_torque: float = 3.0,
    ) -> None:
        """所有电机归零（移动到零位）。

        竞品参考: Robot Motion ``move_to_home`` / ``set_zero_pos``
        (后者为 EEPROM 级校准，此处实现为安全位置归零)
        """
        for m in self._motors.values():
            m.set_zero_position(
                limit_velocity=limit_velocity, limit_torque=limit_torque
            )

    # ── 批量读取：numpy 数组 ──────────────────────────

    def get_current_pos(self, timeout_s: float = 0.3) -> np.ndarray:
        """读取所有电机当前位置，返回 numpy 数组。

        竞品参考: Robot Motion ``get_current_pos() → np.array``
        """
        self.refresh_all(timeout_s=timeout_s)
        out = np.full(len(self._motors), np.nan)
        for i, n in enumerate(self._motors):
            s = self._motors[n].read_state_immediate()
            if s is not None and s.position is not None:
                out[i] = s.position
        return out

    def get_current_vel(self, timeout_s: float = 0.3) -> np.ndarray:
        """读取所有电机当前速度，返回 numpy 数组。"""
        self.refresh_all(timeout_s=timeout_s)
        out = np.full(len(self._motors), np.nan)
        for i, n in enumerate(self._motors):
            s = self._motors[n].read_state_immediate()
            if s is not None and s.velocity is not None:
                out[i] = s.velocity
        return out

    def get_current_torque(self, timeout_s: float = 0.3) -> np.ndarray:
        """读取所有电机当前力矩，返回 numpy 数组。"""
        self.refresh_all(timeout_s=timeout_s)
        out = np.full(len(self._motors), np.nan)
        for i, n in enumerate(self._motors):
            s = self._motors[n].read_state_immediate()
            if s is not None and s.torque is not None:
                out[i] = s.torque
        return out

    # ── list 读取 ────────────────────────────────────

    def get_states_list(self, timeout_s: float = 0.3) -> list[Optional[MotorState]]:
        """批量读 → list（竞品对齐名）。

        ``read_states_list`` 为旧名。"""
        return self.read_states_list(timeout_s=timeout_s)

    def read_states_list(self, timeout_s: float = 0.3) -> list[Optional[MotorState]]:
        states = self.read_all_states(timeout_s=timeout_s)
        return [states.get(n) for n in self._motors]

    def get_states_immediate_list(self) -> list[Optional[MotorState]]:
        """批量读缓存 → list（竞品对齐名）。

        ``read_states_immediate_list`` 为旧名。"""
        return self.read_states_immediate_list()

    def read_states_immediate_list(self) -> list[Optional[MotorState]]:
        states = self.read_all_states_immediate()
        return [states.get(n) for n in self._motors]
