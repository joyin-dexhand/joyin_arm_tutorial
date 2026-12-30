"""对外统一 API 层。

本层是 ``core/`` 面向外部应用的唯一推荐入口。
下层（protocol / transport / sdk）的变更不应影响使用本 API 的代码。

分层位置:
  API (本层)           ← 单电机 / 多电机批量操作，阻塞/立即读写/后台 IO
    ← SDK              ← ZerothBus / ZerothMotor（SI 量）
      ← Protocol       ← 协议编解码
        ← Transport    ← 硬件后端 + 线格式适配器
          ← Drivers    ← USB 设备驱动

使用示例::

    # 单电机
    from core.api.motor import SingleMotorAPI

    with SingleMotorAPI.from_preset("single_zeroth_usb2can", "J1") as motor:
        motor.enable_current_mode()
        motor.set_current(1.0)

        # 阻塞读（等待硬件刷新）
        state = motor.read_state(timeout_s=0.3)

        # 立即读（缓存最新数据）
        state = motor.read_state_immediate()

        # 后台 IO：让立即读持续更新，而不是只返回“陈旧历史值”
        motor.start_background_io(period_s=0.001, poll_timeout_s=0.001)
        state = motor.read_state_immediate()
        motor.stop_background_io()


    # 多电机批量
    from core.api.batch import MultiMotorAPI

    with MultiMotorAPI.from_preset("multi_2x_zeroth_2ch") as hub:
        hub.enable_all(RunningMode.CURRENT_MODE)
        hub.set_current_all({"J1": 0.5, "J2": 0.3})

        # 批量阻塞读
        states = hub.read_all_states(timeout_s=0.3)

        # 单电机操作
        j1 = hub.get_motor("J1")
        j1.set_velocity(10.0, 5.0)
"""
from __future__ import annotations

from core.api.interface import MotorState, ReadWriteInterface
from core.api.motor import MotorConfig, SingleMotorAPI
from core.api.batch import MultiMotorAPI

__all__ = [
    "MotorConfig",
    "MotorState",
    "MultiMotorAPI",
    "ReadWriteInterface",
    "SingleMotorAPI",
]
