"""将机器人 YAML 配置或本工程 ``hardware_config*.json`` 转为 ``TransportConfig``。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from motor_sdk.zeroth.bootstrap import (
    BACKEND_CONTROLCANFD,
    BACKEND_SERIAL,
    BACKEND_USB2CAN,
    TransportConfig,
    setup_paths,
)

setup_paths()

try:
    from core.hardware_config import HardwareConfigStore
except ImportError:
    from hardware_config import HardwareConfigStore


def _resolve_path(path: str, base_dir: str) -> Path:
    p = Path(path)
    if p.is_file():
        return p.resolve()
    joined = Path(base_dir) / path
    if joined.is_file():
        return joined.resolve()
    raise FileNotFoundError(f"hardware config not found: {path!r} (base={base_dir!r})")


def transport_from_hardware_json(
    path: str | Path,
    *,
    can_channel: str | None = None,
    **overrides: Any,
) -> TransportConfig:
    store = HardwareConfigStore(Path(path))
    ch = can_channel or store.default_can_channel
    return store.transport_config(ch, **overrides)


def transport_from_yaml_block(
    block: dict[str, Any],
    *,
    fallback_port: str = "",
    fallback_baud: int = 921600,
    fallback_timeout: float = 0.5,
) -> TransportConfig:
    """从 ``motor_config.transport`` 字典构建传输配置。"""
    backend = str(block.get("backend", BACKEND_SERIAL)).strip().lower()
    timeout = float(block.get("timeout", fallback_timeout))
    settle_s = float(block.get("settle_s", 0.1))

    if backend == BACKEND_USB2CAN:
        return TransportConfig.usb2can(
            index=int(block.get("device_index", 0)),
            serial=block.get("serial_number"),
            channel=int(block.get("channel", 0)),
            abit_baud=int(block.get("abit_baud", 1_000_000)),
            dbit_baud=int(block.get("dbit_baud", 5_000_000)),
            fd=bool(block.get("fd", True)),
            brs=bool(block.get("brs", True)),
            loopback=bool(block.get("loopback", False)),
            wire_adapter=str(block.get("wire_adapter", "serial_bridge")),
            timeout=timeout,
            settle_s=settle_s,
        )

    if backend == BACKEND_CONTROLCANFD:
        return TransportConfig.controlcanfd(
            index=int(block.get("device_index", 0)),
            channel=int(block.get("channel", 0)),
            abit_baud=int(block.get("abit_baud", 1_000_000)),
            dbit_baud=int(block.get("dbit_baud", 5_000_000)),
            fd=bool(block.get("fd", True)),
            brs=bool(block.get("brs", True)),
            timeout=timeout,
            settle_s=settle_s,
            **{k: v for k, v in block.items() if k not in {
                "backend", "device_index", "channel", "abit_baud", "dbit_baud",
                "fd", "brs", "timeout", "settle_s",
            }},
        )

    port = str(block.get("port") or fallback_port)
    baud = int(block.get("baudrate", block.get("baud", fallback_baud)))
    wire = str(block.get("wire_adapter", "serial_bridge"))
    return TransportConfig.serial(
        port,
        baud=baud,
        wire_adapter=wire,
        timeout=timeout,
        settle_s=settle_s,
    )


def build_transport_config(
    motor_cfg: Any,
    *,
    config_dir: str = "",
    transport_block: dict[str, Any] | None = None,
) -> TransportConfig:
    """综合 ``MotorConfig`` 与可选 YAML ``transport`` 块。"""
    hw_path = getattr(motor_cfg, "hardware_config_path", None)
    if hw_path:
        resolved = _resolve_path(hw_path, config_dir)
        return transport_from_hardware_json(
            resolved,
            can_channel=getattr(motor_cfg, "can_channel_name", None),
        )

    block = transport_block or {}
    if not block:
        backend = getattr(motor_cfg, "transport_backend", None) or BACKEND_SERIAL
        block = {
            "backend": backend,
            "port": motor_cfg.port,
            "baudrate": motor_cfg.baudrate,
            "device_index": getattr(motor_cfg, "device_index", 0),
            "channel": getattr(motor_cfg, "can_channel", 0),
            "timeout": motor_cfg.timeout,
        }

    return transport_from_yaml_block(
        block,
        fallback_port=motor_cfg.port,
        fallback_baud=motor_cfg.baudrate,
        fallback_timeout=motor_cfg.timeout,
    )
