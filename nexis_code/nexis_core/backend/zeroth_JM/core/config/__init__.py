"""配置层 — 硬件 / CAN 通道 / 电机规格加载。

从 ``example/hardware_presets/*.json`` 或自定义路径加载硬件描述，
解析为 ``DeviceSpec`` / ``CanChannelSpec`` / ``MotorSpec`` 等结构化数据。

使用示例::

    from core.config import HardwareConfigStore

    store = HardwareConfigStore("path/to/preset.json")
    ch = store.can_channel_spec("ch0")
    dev = store.device_spec(ch.device)
    motor_spec = store.motor_spec("J1")
"""
from __future__ import annotations

from core.hardware_config import (
    CanChannelSpec,
    DeviceSpec,
    FeatureFlags,
    HardwareConfigStore,
    MotorSpec,
    MotorUnitConverter,
    build_motor_converter,
    entry_to_transport_config,
    get_config_store,
    parse_scaling_dict,
)

from core.zerth_can_adapter import (
    LinearMappingConfig,
    SignalMappingStore,
    SignalScaler,
    UnitConverter,
)

__all__ = [
    "CanChannelSpec",
    "DeviceSpec",
    "FeatureFlags",
    "HardwareConfigStore",
    "LinearMappingConfig",
    "MotorSpec",
    "MotorUnitConverter",
    "SignalMappingStore",
    "SignalScaler",
    "UnitConverter",
    "build_motor_converter",
    "entry_to_transport_config",
    "get_config_store",
    "parse_scaling_dict",
]
