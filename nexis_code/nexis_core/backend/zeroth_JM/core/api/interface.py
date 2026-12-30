from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class MotorState:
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


class ReadWriteInterface(ABC):
    """数据读写接口抽象。

    所有实现类必须提供两组语义的方法：

    **阻塞模式（blocking）**:
    - 清空硬件输入缓冲
    - 等待硬件返回最新数据
    - 带超时机制
    - 适用于需要确保数据刷新率的场景（状态监控、闭环控制）

    **立即模式（immediate）**:
    - 不发起任何硬件通信
    - 返回缓存中最新数据（可能是历史数据）
    - 从不阻塞
    - 适用于高速率非关键场景（日志记录、UI 刷新）
    """

    # ── 阻塞读：确保从硬件刷新 ──────────────────────────

    @abstractmethod
    def read_state(self, motor_id: int, timeout_s: float = 0.3) -> Optional[MotorState]:
        ...

    @abstractmethod
    def write_and_wait(
        self, motor_id: int, cmd: Any, timeout_s: float
    ) -> Optional[Any]:
        ...

    # ── 立即读：仅返回缓存 ──────────────────────────────

    @abstractmethod
    def read_state_immediate(self, motor_id: int) -> Optional[MotorState]:
        ...

    @abstractmethod
    def write_immediate(self, motor_id: int, cmd: Any) -> None:
        ...

    # ── 批量 ────────────────────────────────────────────

    @abstractmethod
    def read_all_states(
        self, timeout_s: float = 0.3
    ) -> dict[int, MotorState]:
        ...

    @abstractmethod
    def read_all_states_immediate(self) -> dict[int, MotorState]:
        ...
