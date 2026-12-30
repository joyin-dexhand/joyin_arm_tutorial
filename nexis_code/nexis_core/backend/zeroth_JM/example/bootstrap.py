"""路径引导：同时支持仓库 ``plotGUI/example/`` 与独立 ``zeroth_JM`` 压缩包布局。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

_EXAMPLE = Path(__file__).resolve().parent
_ROOT = _EXAMPLE.parent


def setup_paths() -> None:
    for p in (_EXAMPLE, _ROOT):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def _import_module(qualified: str, flat: str) -> ModuleType:
    try:
        return __import__(qualified, fromlist=["_"])
    except ImportError:
        return __import__(flat)


setup_paths()

_ct = _import_module("example.can_transport", "can_transport")
_dc = _import_module("example.demo_common", "demo_common")
_zp = _import_module("example.zeroth_canfd_protocol", "zeroth_canfd_protocol")
_hw = _import_module("example.hardware", "hardware")

CanTransport = _ct.CanTransport
DEFAULT_ADAPTER = _ct.DEFAULT_ADAPTER
DEFAULT_BAUD = _ct.DEFAULT_BAUD
TransportConfig = getattr(_ct, "TransportConfig", None)

setup_unit_profile = _dc.setup_unit_profile
format_feedback_line = _dc.format_feedback_line
read_eeprom = _dc.read_eeprom
write_eeprom = _dc.write_eeprom
read_ram = _dc.read_ram
write_ram = _dc.write_ram

ZerothCanFdProtocol = _zp.ZerothCanFdProtocol
RunningMode = _zp.RunningMode
EepromAddr = _zp.EepromAddr
RamAddr = _zp.RamAddr
EepromCmd = _zp.EepromCmd
RamCmd = getattr(_zp, "RamCmd", None)

load_transport = _hw.load_transport
load_motor_spec = _hw.load_motor_spec
open_bus = _hw.open_bus
open_motor = _hw.open_motor
open_motors_on_channel = getattr(_hw, "open_motors_on_channel", None)
list_motors_on_channel = getattr(_hw, "list_motors_on_channel", None)
use_preset = getattr(_hw, "use_preset", None)
active_config_path = getattr(_hw, "active_config_path", None)
resolve_cli_motors = getattr(_hw, "resolve_cli_motors", None)
list_presets = getattr(_hw, "list_presets", None)
list_devices = _hw.list_devices
list_can_channels = _hw.list_can_channels
list_hardware = _hw.list_hardware
list_motors = _hw.list_motors
MultiChannelHub = getattr(_hw, "MultiChannelHub", None)

# API layer  — 直接导入避免私有名 re-export
try:
    from core.api import SingleMotorAPI, MultiMotorAPI
except ImportError:
    from api import SingleMotorAPI, MultiMotorAPI  # type: ignore[no-redef]

open_motor_api = getattr(_hw, "open_motor_api", None)
open_motors_api = getattr(_hw, "open_motors_api", None)

__all__ = [
    "setup_paths",
    "CanTransport",
    "TransportConfig",
    "DEFAULT_ADAPTER",
    "DEFAULT_BAUD",
    "setup_unit_profile",
    "format_feedback_line",
    "read_eeprom",
    "write_eeprom",
    "read_ram",
    "write_ram",
    "ZerothCanFdProtocol",
    "RunningMode",
    "EepromAddr",
    "RamAddr",
    "EepromCmd",
    "RamCmd",
    "load_transport",
    "load_motor_spec",
    "open_bus",
    "open_motor",
    "open_motors_on_channel",
    "list_motors_on_channel",
    "use_preset",
    "resolve_cli_motors",
    "active_config_path",
    "list_presets",
    "list_devices",
    "list_can_channels",
    "list_hardware",
    "list_motors",
    "MultiChannelHub",
    "open_motor_api",
    "open_motors_api",
    "SingleMotorAPI",
    "MultiMotorAPI",
]
