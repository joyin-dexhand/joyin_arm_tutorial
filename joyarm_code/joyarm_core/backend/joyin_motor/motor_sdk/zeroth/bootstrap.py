"""路径引导：优先使用本工程内嵌的 ``core/``，可脱离 plotGUI 独立运行。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

# motor_sdk/zeroth → motor_sdk → Robot Motion Controller Code（本工程根）
_PKG_ROOT = Path(__file__).resolve().parents[2]
_CORE_DIR = _PKG_ROOT / "core"
# 兼容：若仍放在 plotGUI 仓库内，也可回退到外层 plotGUI/core
_PLOTGUI_ROOT = Path(__file__).resolve().parents[4]
_PLOTGUI_CORE = _PLOTGUI_ROOT / "core"


def setup_paths() -> None:
    # 本工程根必须在最前，保证 import core.* 命中内嵌副本
    roots = [_PKG_ROOT]
    if _CORE_DIR.is_dir():
        roots.append(_CORE_DIR)
    elif _PLOTGUI_CORE.is_dir():
        roots.append(_PLOTGUI_ROOT)
    for p in roots:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def _import_module(qualified: str, flat: str) -> ModuleType:
    try:
        return __import__(qualified, fromlist=["_"])
    except ImportError:
        return __import__(flat)


setup_paths()

_ct = _import_module("core.transport.can_transport", "transport.can_transport")
_tc = _import_module("core.transport.config", "transport.config")
_sdk = _import_module("core.zerth_sdk", "zerth_sdk")
_zp = _import_module("motor_sdk.zeroth.zeroth_canfd_protocol", "zeroth_canfd_protocol")

CanTransport = _ct.CanTransport
DEFAULT_ADAPTER = _ct.DEFAULT_ADAPTER
DEFAULT_BAUD = _ct.DEFAULT_BAUD
TransportConfig = _tc.TransportConfig
BACKEND_SERIAL = _tc.BACKEND_SERIAL
BACKEND_USB2CAN = _tc.BACKEND_USB2CAN
BACKEND_CONTROLCANFD = _tc.BACKEND_CONTROLCANFD

ZerothCanFdProtocol = _zp.ZerothCanFdProtocol
RunningMode = _zp.RunningMode
EepromAddr = _zp.EepromAddr
RamAddr = _zp.RamAddr
EepromCmd = _zp.EepromCmd

ZerothBus = _sdk.ZerothBus
ZerothMotor = _sdk.ZerothMotor
MotorState = _sdk.MotorState

__all__ = [
    "setup_paths",
    "CanTransport",
    "DEFAULT_ADAPTER",
    "DEFAULT_BAUD",
    "TransportConfig",
    "BACKEND_SERIAL",
    "BACKEND_USB2CAN",
    "BACKEND_CONTROLCANFD",
    "ZerothCanFdProtocol",
    "RunningMode",
    "EepromAddr",
    "RamAddr",
    "EepromCmd",
    "ZerothBus",
    "ZerothMotor",
    "MotorState",
    "PKG_ROOT",
    "CORE_DIR",
]

PKG_ROOT = _PKG_ROOT
CORE_DIR = _CORE_DIR
# 旧名兼容
PLOTGUI_ROOT = _PKG_ROOT
EXAMPLE_DIR = _PKG_ROOT
