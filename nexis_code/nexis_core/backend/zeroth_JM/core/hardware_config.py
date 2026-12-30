"""硬件 / CAN 通道 / 电机配置加载（v2）。

配置分层：
  devices      — 物理设备（``backend`` 决定如何连接：serial / usb2can / controlcanfd）
  can_channels — 逻辑 CAN 通道 → 设备 + 比特率 / BRS / FD
  motors       — motor_id + can_channel + 信号线性映射（未指定则 1:1）
  features     — 预留功能开关（时间戳、多通道同步等）
  aliases      — 旧名 / 简称 → 正式名（避免重复写整段配置）

``wire_adapter``（默认 ``serial_bridge``）描述 CAN 帧的线格式（0x80/0xC0 头），
与 ``backend`` 正交：三种 backend 在传输层统一走桥接字节，可省略该项。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

try:
    from core.transport.config import TransportConfig
    from core.zerth_can_adapter import (
        LinearMappingConfig,
        SignalMappingStore,
        SignalScaler,
        UnitConverter,
    )
except ImportError:
    from transport.config import TransportConfig
    from zerth_can_adapter import (
        LinearMappingConfig,
        SignalMappingStore,
        SignalScaler,
        UnitConverter,
    )

DEFAULT_CONFIG_NAME = "hardware_config.json"
SIGNAL_KEYS = ("voltage", "pwm", "current", "current_cmd", "current_fb", "velocity", "position")


@dataclass
class FeatureFlags:
    """预留功能开关；未列出的键在 JSON 中可自由扩展。"""

    host_timestamp: bool = True
    hardware_timestamp: bool = False
    multi_channel_sync: bool = True
    brs_default: bool = True
    continuity_fix: bool = False

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> FeatureFlags:
        if not isinstance(raw, Mapping):
            return cls()
        return cls(
            host_timestamp=bool(raw.get("host_timestamp", True)),
            hardware_timestamp=bool(raw.get("hardware_timestamp", False)),
            multi_channel_sync=bool(raw.get("multi_channel_sync", True)),
            brs_default=bool(raw.get("brs_default", True)),
            continuity_fix=bool(raw.get("continuity_fix", False)),
        )


@dataclass(frozen=True)
class DeviceSpec:
    name: str
    backend: str
    wire_adapter: str
    enabled: bool = True
    description: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CanChannelSpec:
    name: str
    device: str
    physical_channel: int = 0
    abit_baud: int = 1_000_000
    dbit_baud: int = 5_000_000
    fd: bool = True
    brs: bool = True
    loopback: bool = False
    is_extended: bool = False
    enabled: bool = True
    description: str = ""
    # 多通道软件对齐：相对全局时间轴的固定偏移（秒），用于补偿测得的 COM 口延迟差
    time_offset_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MotorSpec:
    name: str
    motor_id: int
    can_channel: str
    enabled: bool = True
    description: str = ""
    profile: str | None = None  # 兼容旧版：引用 signal_mapping_config profile
    scaling: dict[str, SignalScaler] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class MotorUnitConverter:
    """电机级单位换算：支持 current_cmd / current_fb 分离，其余未配置信号 1:1。"""

    def __init__(
        self,
        mapping: LinearMappingConfig,
        *,
        current_tx: SignalScaler | None = None,
        current_rx: SignalScaler | None = None,
    ) -> None:
        self._mapping = mapping
        self._current_tx = current_tx or mapping.current
        self._current_rx = current_rx or mapping.current

    @property
    def units(self) -> dict[str, str]:
        u = self._mapping.units()
        u["current_cmd"] = self._current_tx.unit or u.get("current", "")
        u["current_fb"] = self._current_rx.unit or u.get("current", "")
        return u

    def to_physical(self, signal: str, raw: float | int | None) -> float | int | None:
        if raw is None:
            return None
        if signal in ("current", "current_fb"):
            return self._current_rx.to_physical(raw)
        return self._mapping.scaler(signal).to_physical(raw)

    def to_raw(self, signal: str, physical: float | int | None) -> int | None:
        if physical is None:
            return None
        if signal in ("current", "current_cmd"):
            return self._current_tx.to_raw(physical)
        return self._mapping.scaler(signal).to_raw(physical)


def _default_scaler() -> SignalScaler:
    return SignalScaler(factor=1.0, offset=0.0, unit="")


def parse_scaling_dict(raw: Mapping[str, Any] | None) -> tuple[LinearMappingConfig, SignalScaler, SignalScaler]:
    """解析电机 scaling；未指定字段使用 factor=1, offset=0。"""
    if not isinstance(raw, Mapping):
        base = LinearMappingConfig()
        return base, base.current, base.current

    def _get(key: str) -> SignalScaler:
        val = raw.get(key)
        if isinstance(val, Mapping):
            return SignalScaler.from_dict(val)
        return _default_scaler()

    mapping = LinearMappingConfig(
        voltage=_get("voltage"),
        pwm=_get("pwm"),
        current=_get("current") if "current" in raw else _get("current_cmd"),
        velocity=_get("velocity"),
        position=_get("position"),
    )
    current_tx = _get("current_cmd") if "current_cmd" in raw else mapping.current
    current_rx = _get("current_fb") if "current_fb" in raw else mapping.current
    if "current" in raw and "current_cmd" not in raw:
        current_tx = mapping.current
    if "current" in raw and "current_fb" not in raw:
        current_rx = mapping.current
    return mapping, current_tx, current_rx


def build_motor_converter(
    spec: MotorSpec,
    *,
    profile_store: SignalMappingStore | None = None,
) -> MotorUnitConverter:
    scaling_raw = spec.raw.get("scaling")
    if isinstance(scaling_raw, dict) and scaling_raw:
        mapping, tx, rx = parse_scaling_dict(scaling_raw)
        return MotorUnitConverter(mapping, current_tx=tx, current_rx=rx)
    if spec.profile:
        store = profile_store or SignalMappingStore()
        store.load()
        store.set_active_profile(spec.profile)
        base = store.get_mapping()
        return MotorUnitConverter(base)
    return MotorUnitConverter(LinearMappingConfig())


def entry_to_transport_config(entry: Mapping[str, Any], **overrides: Any) -> TransportConfig:
    """设备条目 → TransportConfig（与 example/hardware.py 逻辑一致）。"""
    data = {**dict(entry), **overrides}
    data.pop("description", None)
    data.pop("enabled", None)
    backend = str(data.pop("backend", "serial")).strip().lower()
    # usb2can/zerothcan 默认插上即识别；可在 JSON 里写 "auto_detect": false 固定 index/SN
    auto_detect = bool(data.pop("auto_detect", True))

    if backend in ("usb2can", "zerothcan"):
        if "index" not in data and "device_index" in data:
            data["index"] = data.pop("device_index")
        else:
            data.pop("device_index", None)
        if "serial" not in data and "serial_number" in data:
            data["serial"] = data.pop("serial_number")
        else:
            data.pop("serial_number", None)
    elif backend == "controlcanfd":
        if "device_index" not in data and "index" in data:
            data["device_index"] = data.pop("index")
        else:
            data.pop("index", None)
        data.pop("serial_number", None)
        data.pop("serial", None)
    else:
        for k in ("index", "device_index", "serial_number", "serial"):
            data.pop(k, None)

    known = {
        "port", "baud", "wire_adapter", "timeout", "settle_s", "index", "serial",
        "channel", "abit_baud", "dbit_baud", "fd", "brs", "loopback", "is_extended",
        "device_index", "dll_path",
    }
    extra = dict(data.pop("extra", {}) or {})
    extra.update({k: data.pop(k) for k in list(data.keys()) if k not in known})

    if backend == "serial":
        port = data.pop("port", None)
        if not port:
            raise ValueError("serial device requires 'port'")
        return TransportConfig.serial(str(port), **data, **extra)
    if backend in ("usb2can", "zerothcan"):
        try:
            from core.zeroth_device import resolve_zerothcan_transport
        except ImportError:
            from zeroth_device import resolve_zerothcan_transport

        index = data.pop("index", 0)
        serial = data.pop("serial", None)
        return resolve_zerothcan_transport(
            auto_detect=auto_detect,
            device_index=int(index) if index is not None else 0,
            serial=serial,
            **data,
            **extra,
        )
    if backend == "controlcanfd":
        return TransportConfig.controlcanfd(**data, **extra)
    raise ValueError(f"unsupported backend {backend!r}")


class HardwareConfigStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else _default_config_path()
        self._raw: dict[str, Any] = {}
        self.features = FeatureFlags()
        self.reload()

    def reload(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"hardware config not found: {self.path}")
        with self.path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("hardware config root must be a JSON object")
        self._raw = _migrate_v1_to_v2(raw)
        self.features = FeatureFlags.from_dict(self._raw.get("features"))
        self._aliases = _parse_aliases(self._raw.get("aliases"))

    @property
    def version(self) -> int:
        return int(self._raw.get("version", 1))

    @property
    def default_can_channel(self) -> str:
        return str(
            self._raw.get("default_can_channel")
            or self._raw.get("default_hardware")
            or next(iter(self.list_can_channels()), "")
        )

    @property
    def default_motor(self) -> str:
        return str(self._raw.get("default_motor") or next(iter(self.list_motors()), ""))

    def list_devices(self, *, include_aliases: bool = False) -> list[str]:
        devs = self._raw.get("devices") or {}
        names = sorted(str(k) for k in devs.keys()) if isinstance(devs, dict) else []
        if include_aliases:
            names = sorted(set(names) | set(self._aliases.get("devices", {})))
        return names

    def list_can_channels(self, *, include_aliases: bool = False) -> list[str]:
        chs = self._raw.get("can_channels") or {}
        names = sorted(str(k) for k in chs.keys()) if isinstance(chs, dict) else []
        if include_aliases:
            names = sorted(set(names) | set(self._aliases.get("can_channels", {})))
        return names

    def list_motors(self, *, include_aliases: bool = False) -> list[str]:
        motors = self._raw.get("motors") or {}
        names = sorted(str(k) for k in motors.keys()) if isinstance(motors, dict) else []
        if include_aliases:
            names = sorted(set(names) | set(self._aliases.get("motors", {})))
        return names

    def list_aliases(self, section: str | None = None) -> dict[str, str]:
        if section is None:
            return {k: dict(v) for k, v in self._aliases.items()}
        return dict(self._aliases.get(str(section), {}))

    def resolve_name(self, section: str, name: str) -> str:
        return _resolve_alias(self._aliases, section, str(name).strip())

    # 兼容旧 API
    def list_hardware(self) -> list[str]:
        return self.list_can_channels() or self.list_devices()

    def device_spec(self, name: str) -> DeviceSpec:
        key = _resolve_alias(self._aliases, "devices", str(name).strip())
        devs = self._raw.get("devices") or {}
        if not isinstance(devs, dict) or key not in devs:
            raise KeyError(f"unknown device {key!r}")
        e = devs[key]
        if not isinstance(e, dict):
            raise ValueError(f"device {key!r} must be object")
        if not e.get("enabled", True):
            raise RuntimeError(f"device {key!r} is disabled in config")
        return DeviceSpec(
            name=key,
            backend=str(e.get("backend", "serial")),
            wire_adapter=str(e.get("wire_adapter", "serial_bridge")),
            enabled=bool(e.get("enabled", True)),
            description=str(e.get("description") or ""),
            raw=dict(e),
        )

    def can_channel_spec(self, name: str | None = None) -> CanChannelSpec:
        key = _resolve_alias(self._aliases, "can_channels", str(name or self.default_can_channel).strip())
        chs = self._raw.get("can_channels") or {}
        if not isinstance(chs, dict) or key not in chs:
            known = ", ".join(self.list_can_channels()) or "(empty)"
            raise KeyError(f"unknown can_channel {key!r}, expected: {known}")
        e = chs[key]
        if not isinstance(e, dict):
            raise ValueError(f"can_channel {key!r} must be object")
        if not e.get("enabled", True):
            raise RuntimeError(f"can_channel {key!r} is disabled in config")
        return CanChannelSpec(
            name=key,
            device=str(e.get("device") or e.get("hardware") or ""),
            physical_channel=int(e.get("physical_channel", e.get("channel", 0))),
            abit_baud=int(e.get("abit_baud", 1_000_000)),
            dbit_baud=int(e.get("dbit_baud", 5_000_000)),
            fd=bool(e.get("fd", True)),
            brs=bool(e.get("brs", self.features.brs_default)),
            loopback=bool(e.get("loopback", False)),
            is_extended=bool(e.get("is_extended", False)),
            enabled=bool(e.get("enabled", True)),
            description=str(e.get("description") or ""),
            time_offset_s=float(e.get("time_offset_s", 0.0)),
            raw=dict(e),
        )

    def motor_spec(self, name: str | None = None) -> MotorSpec:
        key = _resolve_alias(self._aliases, "motors", str(name or self.default_motor).strip())
        motors = self._raw.get("motors") or {}
        if not isinstance(motors, dict) or key not in motors:
            known = ", ".join(self.list_motors()) or "(empty)"
            raise KeyError(f"unknown motor {key!r}, expected: {known}")
        e = motors[key]
        if not isinstance(e, dict):
            raise ValueError(f"motor {key!r} must be object")
        if not e.get("enabled", True):
            raise RuntimeError(f"motor {key!r} is disabled in config")

        can_ch = e.get("can_channel") or e.get("hardware") or self.default_can_channel
        scaling_raw = e.get("scaling")
        scaling: dict[str, SignalScaler] = {}
        if isinstance(scaling_raw, dict):
            for sk, sv in scaling_raw.items():
                if isinstance(sv, dict):
                    scaling[str(sk)] = SignalScaler.from_dict(sv)

        profile = e.get("profile")
        return MotorSpec(
            name=key,
            motor_id=int(e.get("motor_id", 1)),
            can_channel=str(can_ch),
            enabled=bool(e.get("enabled", True)),
            description=str(e.get("description") or ""),
            profile=str(profile) if profile else None,
            scaling=scaling,
            raw=dict(e),
        )

    def transport_config_for_channel(self, channel: str | None = None, **overrides: Any) -> TransportConfig:
        ch = self.can_channel_spec(channel)
        dev = self.device_spec(ch.device)
        merged = {**dev.raw, **ch.raw, **overrides}
        physical = merged.get("physical_channel", merged.get("channel", ch.physical_channel))
        merged["channel"] = int(physical)
        merged["abit_baud"] = int(merged.get("abit_baud", ch.abit_baud))
        merged["dbit_baud"] = int(merged.get("dbit_baud", ch.dbit_baud))
        merged["fd"] = bool(merged.get("fd", ch.fd))
        merged["brs"] = bool(merged.get("brs", ch.brs))
        merged["loopback"] = bool(merged.get("loopback", ch.loopback))
        merged["is_extended"] = bool(merged.get("is_extended", ch.is_extended))
        merged["wire_adapter"] = dev.wire_adapter
        merged["backend"] = dev.backend
        cfg = entry_to_transport_config(merged)
        cfg.extra.setdefault("can_channel", ch.name)
        cfg.extra.setdefault("time_offset_s", ch.time_offset_s)
        return cfg

    def transport_config(self, name: str | None = None, **overrides: Any) -> TransportConfig:
        """兼容：name 可以是 can_channel、device 名或 aliases 中的旧名。"""
        key = str(name or self.default_can_channel).strip()
        ch_key = _resolve_alias(self._aliases, "can_channels", key)
        if ch_key in self.list_can_channels():
            return self.transport_config_for_channel(ch_key, **overrides)
        dev_key = _resolve_alias(self._aliases, "devices", key)
        if dev_key in self.list_devices():
            dev = self.device_spec(dev_key)
            return entry_to_transport_config(dev.raw, **overrides)
        return self.transport_config_for_channel(ch_key, **overrides)


def _default_config_path() -> Path:
    candidates = [
        Path.cwd() / DEFAULT_CONFIG_NAME,
        Path(__file__).resolve().parent.parent / "example" / DEFAULT_CONFIG_NAME,
    ]
    for p in candidates:
        if p.is_file():
            return p
    return candidates[-1]


def _parse_aliases(raw: Any) -> dict[str, dict[str, str]]:
    sections = ("devices", "can_channels", "motors")
    out: dict[str, dict[str, str]] = {s: {} for s in sections}
    if not isinstance(raw, dict):
        return out
    for section in sections:
        mapping = raw.get(section)
        if not isinstance(mapping, dict):
            continue
        for alias, target in mapping.items():
            if alias and target:
                out[section][str(alias).strip()] = str(target).strip()
    return out


def _resolve_alias(aliases: Mapping[str, Mapping[str, str]], section: str, name: str) -> str:
    """解析别名链，防止循环引用。"""
    mapping = aliases.get(section, {})
    seen: set[str] = set()
    current = name
    while current in mapping and current not in seen:
        seen.add(current)
        current = mapping[current]
    return current


def _migrate_v1_to_v2(raw: dict[str, Any]) -> dict[str, Any]:
    if int(raw.get("version", 1)) >= 2 and "devices" in raw:
        return raw
    out = dict(raw)
    out["version"] = 2
    if "features" not in out:
        out["features"] = {}
    devices: dict[str, Any] = dict(out.get("devices") or {})
    channels: dict[str, Any] = dict(out.get("can_channels") or {})
    legacy_hw = out.get("hardware") or {}
    if isinstance(legacy_hw, dict):
        for name, entry in legacy_hw.items():
            if not isinstance(entry, dict):
                continue
            devices.setdefault(name, dict(entry))
            channels.setdefault(
                name,
                {
                    "enabled": entry.get("enabled", True),
                    "description": entry.get("description", ""),
                    "device": name,
                    "physical_channel": int(entry.get("channel", 0)),
                    "abit_baud": int(entry.get("abit_baud", 1_000_000)),
                    "dbit_baud": int(entry.get("dbit_baud", 5_000_000)),
                    "fd": entry.get("fd", True),
                    "brs": entry.get("brs", True),
                },
            )
    out["devices"] = devices
    out["can_channels"] = channels
    if "default_can_channel" not in out and out.get("default_hardware"):
        out["default_can_channel"] = out["default_hardware"]
    # 电机：hardware → can_channel
    motors = out.get("motors") or {}
    if isinstance(motors, dict):
        for _n, m in motors.items():
            if isinstance(m, dict) and "can_channel" not in m and "hardware" in m:
                m["can_channel"] = m["hardware"]
    return out


_STORE: HardwareConfigStore | None = None


def get_config_store(path: str | Path | None = None, *, reload: bool = False) -> HardwareConfigStore:
    global _STORE
    if path is not None:
        return HardwareConfigStore(path)
    if _STORE is None or reload:
        _STORE = HardwareConfigStore()
    return _STORE
