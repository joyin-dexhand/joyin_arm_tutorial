"""从硬件配置 JSON 加载设备 / CAN 通道 / 电机。

推荐：从 ``hardware_presets/`` 选用最简预设，见该目录 README。
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_EXAMPLE_DIR = Path(__file__).resolve().parent
_ROOT = _EXAMPLE_DIR.parent
PRESETS_DIR = _EXAMPLE_DIR / "hardware_presets"
DEFAULT_CONFIG_NAME = "hardware_config.json"

for _p in (_EXAMPLE_DIR, _ROOT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

try:
    from core.api import SingleMotorAPI as _SingleMotorAPI
    from core.api import MultiMotorAPI as _MultiMotorAPI
    from core.hardware_config import (
        HardwareConfigStore,
        MotorSpec,
        MotorUnitConverter,
        build_motor_converter,
        entry_to_transport_config,
        get_config_store,
    )
    from core.multi_channel import (
        MultiChannelHub as _MultiChannelHub,
        TimedFrame,
        estimate_channel_offset,
    )
    from core.transport import TransportConfig
    from core.zeroth_device import (
        detect_zerothcan,
        format_zerothcan_summary,
        list_zerothcan_devices,
        open_zerothcan,
        resolve_zerothcan_transport,
    )
    from core.zerth_sdk import ZerothBus, ZerothMotor
except ImportError:
    from api import SingleMotorAPI as _SingleMotorAPI
    from api import MultiMotorAPI as _MultiMotorAPI
    from hardware_config import (
        HardwareConfigStore,
        MotorSpec,
        MotorUnitConverter,
        build_motor_converter,
        entry_to_transport_config,
        get_config_store,
    )
    from multi_channel import (
        MultiChannelHub as _MultiChannelHub,
        TimedFrame,
        estimate_channel_offset,
    )
    from transport import TransportConfig
    from zeroth_device import (
        detect_zerothcan,
        format_zerothcan_summary,
        list_zerothcan_devices,
        open_zerothcan,
        resolve_zerothcan_transport,
    )
    from zerth_sdk import ZerothBus, ZerothMotor


class MultiChannelHub(_MultiChannelHub):
    """默认绑定当前 ``use_preset`` / ``hardware_config.json``。"""

    def __init__(self, store: HardwareConfigStore | None = None) -> None:
        super().__init__(store if store is not None else get_hardware_store())

_ACTIVE_PATH: Path | None = None


def resolve_config_path(name_or_path: str | Path | None = None) -> Path:
    """解析配置路径：绝对/相对路径，或 ``hardware_presets`` 中的预设名。"""
    if name_or_path is None:
        return _ACTIVE_PATH or (_EXAMPLE_DIR / DEFAULT_CONFIG_NAME)

    text = str(name_or_path).strip()
    p = Path(text)
    if p.is_file():
        return p.resolve()

    stem = text[:-5] if text.lower().endswith(".json") else text
    candidates = [
        PRESETS_DIR / f"{stem}.json",
        PRESETS_DIR / text,
        _EXAMPLE_DIR / text,
        _EXAMPLE_DIR / f"{stem}.json",
        Path.cwd() / text,
        Path.cwd() / f"{stem}.json",
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    known = ", ".join(list_presets()) or "(none)"
    raise FileNotFoundError(f"hardware config not found: {name_or_path!r}; presets: {known}")


def list_presets() -> list[str]:
    if not PRESETS_DIR.is_dir():
        return []
    return sorted(p.stem for p in PRESETS_DIR.glob("*.json"))


def use_preset(name: str) -> HardwareConfigStore:
    """切换全局默认配置为指定预设（如 ``single_zeroth_usb2can``）。"""
    global _ACTIVE_PATH
    _ACTIVE_PATH = resolve_config_path(name)
    return get_hardware_store(_ACTIVE_PATH, reload=True)


def get_hardware_store(path: str | Path | None = None, *, reload: bool = False) -> HardwareConfigStore:
    resolved = resolve_config_path(path) if path is not None else resolve_config_path(None)
    if path is not None:
        return HardwareConfigStore(resolved)
    if reload or _ACTIVE_PATH is not None:
        return HardwareConfigStore(resolved)
    default = _EXAMPLE_DIR / DEFAULT_CONFIG_NAME
    return get_config_store(default if default.is_file() else resolved, reload=reload)


def load_transport(channel_or_device: str | None = None, *, config_path: str | Path | None = None, **overrides: Any) -> TransportConfig:
    return get_hardware_store(config_path).transport_config(channel_or_device, **overrides)


def load_motor_spec(name: str | None = None, *, config_path: str | Path | None = None) -> MotorSpec:
    return get_hardware_store(config_path).motor_spec(name)


def list_devices(*, config_path: str | Path | None = None) -> list[str]:
    return get_hardware_store(config_path).list_devices()


def list_can_channels(*, config_path: str | Path | None = None) -> list[str]:
    return get_hardware_store(config_path).list_can_channels()


def list_hardware(*, config_path: str | Path | None = None) -> list[str]:
    return list_can_channels(config_path=config_path)


def list_motors(*, config_path: str | Path | None = None) -> list[str]:
    return get_hardware_store(config_path).list_motors()


def list_motors_on_channel(can_channel: str | None = None, *, config_path: str | Path | None = None) -> list[str]:
    """列出挂在同一 CAN 通道上的电机名。"""
    store = get_hardware_store(config_path) if config_path else get_hardware_store()
    ch = store.can_channel_spec(can_channel).name
    return [
        name
        for name in store.list_motors()
        if store.motor_spec(name).can_channel == ch
    ]


def open_bus(
    can_channel: str | None = None,
    *,
    config_path: str | Path | None = None,
    **overrides: Any,
) -> ZerothBus:
    store = get_hardware_store(config_path) if config_path else get_hardware_store()
    cfg = store.transport_config(can_channel, **overrides)
    return ZerothBus(cfg)


@contextmanager
def open_motor(
    motor: str | None = None,
    *,
    can_channel: str | None = None,
    hardware: str | None = None,
    config_path: str | Path | None = None,
    **overrides: Any,
) -> Iterator[tuple[ZerothBus, ZerothMotor]]:
    store = get_hardware_store(config_path) if config_path else get_hardware_store()
    spec = store.motor_spec(motor)
    ch = can_channel or hardware or spec.can_channel
    cfg = store.transport_config_for_channel(ch, **overrides)
    bus = ZerothBus(cfg)
    bus.connect()
    try:
        uc = build_motor_converter(spec)
        m = ZerothMotor(
            spec.motor_id,
            bus,
            profile_name=spec.profile or "protocol_raw",
            unit_converter=uc,
            can_channel=ch,
        )
        yield bus, m
    finally:
        try:
            m.disable()
        except Exception:
            pass
        bus.close()


@contextmanager
def open_motors_on_channel(
    can_channel: str | None = None,
    *,
    motor_names: list[str] | None = None,
    config_path: str | Path | None = None,
    **overrides: Any,
) -> Iterator[tuple[ZerothBus, dict[str, ZerothMotor]]]:
    """打开一路 CAN，挂载该通道上多个电机（共享总线，各自 profile）。

    典型场景：同一 ``ch0`` 上 J1/J2/J3 分别使用
    ``J1_unit_profile`` / ``J2_unit_profile`` / ``J3_unit_profile``。
    """
    store = get_hardware_store(config_path) if config_path else get_hardware_store()
    ch = store.can_channel_spec(can_channel).name
    cfg = store.transport_config_for_channel(ch, **overrides)
    bus = ZerothBus(cfg)
    bus.connect()
    motors: dict[str, ZerothMotor] = {}
    try:
        names = motor_names or list_motors_on_channel(ch, config_path=config_path)
        for name in names:
            spec = store.motor_spec(name)
            if spec.can_channel != ch:
                continue
            uc = build_motor_converter(spec)
            motors[name] = ZerothMotor(
                spec.motor_id,
                bus,
                profile_name=spec.profile or "protocol_raw",
                unit_converter=uc,
                can_channel=ch,
            )
        yield bus, motors
    finally:
        for name in list(motors):
            try:
                motors[name].disable()
            except Exception:
                pass
        bus.close()


def resolve_cli_hardware(argv: list[str] | None = None) -> tuple[str | None, list[str]]:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return None, []
    store = get_hardware_store()
    known = (
        set(store.list_motors(include_aliases=True))
        | set(store.list_can_channels(include_aliases=True))
        | set(store.list_devices(include_aliases=True))
    )
    if args[0] in known:
        return args[0], args[1:]
    return None, args


def resolve_motor_hardware(
    name: str | None = None,
    *,
    default_motor: str | None = None,
    default_can_channel: str | None = None,
) -> tuple[str | None, str | None]:
    store = get_hardware_store()
    if default_motor is None:
        default_motor = store.default_motor or None
    if default_can_channel is None:
        default_can_channel = store.default_can_channel or None
    motors = set(store.list_motors(include_aliases=True))
    channels = set(store.list_can_channels(include_aliases=True)) | set(
        store.list_devices(include_aliases=True)
    )
    if name is None:
        return default_motor, None
    if name in motors:
        return name, None
    if name in channels:
        return default_motor, name
    return default_motor, default_can_channel


def resolve_cli_motors(argv: list[str] | None = None) -> tuple[str, list[str]]:
    """解析多电机命令行，返回 ``(can_channel, [motor_name, ...])``。

    示例:
      无参数 → 默认通道上配置的全部电机
      ``m4 m5 m6`` → 指定电机（须在同一 can_channel）
      ``ch0 m4 m5`` → 指定通道 + 电机子集
    """
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    store = get_hardware_store()
    channels = set(store.list_can_channels(include_aliases=True))
    motors_known = set(store.list_motors(include_aliases=True))

    channel: str | None = None
    if args and args[0] in channels:
        channel = args[0]
        args = args[1:]

    if args:
        names = [a for a in args if a in motors_known]
        unknown = [a for a in args if a not in motors_known]
        if unknown:
            raise ValueError(f"unknown motor(s): {', '.join(unknown)}")
        ch = channel or store.motor_spec(names[0]).can_channel
        for n in names:
            if store.motor_spec(n).can_channel != ch:
                raise ValueError(f"motor {n!r} not on channel {ch!r}")
        return ch, names

    ch = channel or store.default_can_channel
    return ch, list_motors_on_channel(ch)


def active_config_path() -> Path:
    """当前生效的硬件配置文件路径。"""
    return get_hardware_store().path


# ---------------------------------------------------------------------------
# API factory helpers
# ---------------------------------------------------------------------------


def open_motor_api(
    motor_name: str,
    *,
    config_path: str | Path | None = None,
) -> _SingleMotorAPI:
    """Open a single motor via the high-level API.

    Accepts just the motor name (e.g. ``"m1"``, ``"J5"``, ``"ch0"``).
    The canonical config file path is resolved from ``active_config_path()``.

    Returns
    -------
    SingleMotorAPI
        Ready-to-use API handle.  Call ``close()`` when done.
    """
    path = resolve_config_path(config_path)
    api = _SingleMotorAPI.from_config(path, motor_name)
    api.connect()
    return api


def open_motors_api(
    channel: str | None = None,
    *,
    motor_names: list[str] | None = None,
    config_path: str | Path | None = None,
) -> _MultiMotorAPI:
    """Open all (or selected) motors via the high-level multi-motor API.

    Parameters
    ----------
    channel:
        Channel name in the config file (e.g. ``"m1"``, ``"m2"``).
        If *None*, uses the CLI/resolved default.
    motor_names:
        Subset of motors on this channel.  If *None*, all motors are
        opened.
    config_path:
        Optional override for the config file path.

    Returns
    -------
    MultiMotorAPI
        Ready-to-use API handle.  Call ``close()`` when done.
    """
    path = resolve_config_path(config_path)
    store = get_hardware_store(path)
    if channel is not None:
        ch_spec = store.can_channel_spec(channel)
        names = motor_names or list_motors_on_channel(ch_spec.name, config_path=path)
    else:
        names = motor_names or store.list_motors()

    hub = _MultiMotorAPI.from_config(path, motor_names=names)
    hub.connect_all()
    return hub


# ZerothCan 自动发现（插上即识别）
__all_zerothcan__ = [
    "detect_zerothcan",
    "format_zerothcan_summary",
    "list_zerothcan_devices",
    "open_zerothcan",
    "resolve_zerothcan_transport",
]
