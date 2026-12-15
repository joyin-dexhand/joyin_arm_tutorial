from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional


SIGNAL_NAMES: tuple[str, ...] = ("voltage", "pwm", "current", "velocity", "position")
DEFAULT_SIGNAL_MAPPING_PATH = Path(__file__).resolve().parent / "signal_mapping_config.json"


def resolve_signal_mapping_path(path: str | Path | None = None) -> Path:
    """定位 JSON 配置：core 目录、example 目录或当前工作目录。"""
    if path is not None:
        return Path(path)
    candidates = [
        Path(__file__).resolve().parent / "signal_mapping_config.json",
        Path(__file__).resolve().parent.parent / "example" / "signal_mapping_config.json",
        Path.cwd() / "signal_mapping_config.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


@dataclass
class CanFrame:
    """纯粹的 CAN 帧结构（与具体硬件无关）。"""
    can_id: int
    data: bytes
    brs: bool = False


class BaseHardwareAdapter:
    """硬件层接口封装适配器抽象基类。"""
    def pack(self, can_id: int, data: bytes, *, brs: bool = False) -> Any:
        raise NotImplementedError

    def unpack(self, frame: Any) -> tuple[int, bytes, int]:
        """从硬件帧解包出 (can_id, data, dlc)。"""
        raise NotImplementedError

    def valid_header(self, first_byte: int) -> bool:
        """检查首字节是否为有效帧头。"""
        raise NotImplementedError


class SerialBridgeAdapter(BaseHardwareAdapter):
    """默认的串口-CAN-FD桥接器封装硬件适配器（原6字节头部协议）。"""
    HEADER = 0x80          # BRS OFF
    HEADER_BRS = 0xC0      # BRS ON

    def pack(self, can_id: int, data: bytes, *, brs: bool = False) -> bytes:
        dlc = len(data)
        if dlc > 64:
            raise ValueError(f"payload too large: {dlc}")
        header = self.HEADER_BRS if brs else self.HEADER
        return bytes(
            [
                header,
                (can_id >> 24) & 0xFF,
                (can_id >> 16) & 0xFF,
                (can_id >> 8) & 0xFF,
                can_id & 0xFF,
                dlc & 0xFF,
            ]
        ) + data

    def unpack(self, frame: bytes) -> tuple[int, bytes, int]:
        if len(frame) < 6:
            raise ValueError("frame too short")
        if not self.valid_header(frame[0]):
            raise ValueError(f"invalid header: 0x{frame[0]:02X}")
        can_id = (frame[1] << 24) | (frame[2] << 16) | (frame[3] << 8) | frame[4]
        dlc = frame[5]
        if len(frame) < 6 + dlc:
            raise ValueError(f"incomplete frame: dlc={dlc}, actual={len(frame) - 6}")
        payload = frame[6 : 6 + dlc]
        return can_id, payload, dlc

    def valid_header(self, first_byte: int) -> bool:
        return first_byte in (self.HEADER, self.HEADER_BRS)


class RawCanFrameAdapter(BaseHardwareAdapter):
    """直接返回和解包 CanFrame 对象的硬件适配器（适用于纯 CAN 环境）。"""
    def pack(self, can_id: int, data: bytes, *, brs: bool = False) -> CanFrame:
        return CanFrame(can_id=can_id, data=data, brs=brs)

    def unpack(self, frame: CanFrame | bytes) -> tuple[int, bytes, int]:
        if isinstance(frame, CanFrame):
            return frame.can_id, frame.data, len(frame.data)
        # 兼容退化为 bytes 解析的情况
        if len(frame) < 6:
            raise ValueError("frame too short")
        can_id = (frame[1] << 24) | (frame[2] << 16) | (frame[3] << 8) | frame[4]
        dlc = frame[5]
        payload = frame[6 : 6 + dlc]
        return can_id, payload, dlc

    def valid_header(self, first_byte: int) -> bool:
        # 在纯 CAN 模式下，不需要通过首字节进行帧同步
        return True


@dataclass
class SignalScaler:
    """信号线性缩放器，支持 value = raw * factor + offset"""
    factor: float = 1.0
    offset: float = 0.0
    unit: str = ""

    def to_physical(self, raw: float | int | None) -> float | int | None:
        if raw is None:
            return None
        return raw * self.factor + self.offset

    def to_raw(self, physical: float | int | None) -> int | None:
        if physical is None:
            return None
        if self.factor == 0.0:
            raise ValueError("SignalScaler.factor must not be zero")
        return int(round((physical - self.offset) / self.factor))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> SignalScaler:
        if not isinstance(raw, Mapping):
            return cls()
        factor = float(raw.get("factor", 1.0))
        offset = float(raw.get("offset", 0.0))
        unit = str(raw.get("unit", "") or "")
        return cls(factor=factor, offset=offset, unit=unit)


@dataclass
class LinearMappingConfig:
    """各个物理信号缩放系数配置类。"""
    voltage: SignalScaler = field(default_factory=SignalScaler)
    pwm: SignalScaler = field(default_factory=SignalScaler)
    current: SignalScaler = field(default_factory=SignalScaler)
    velocity: SignalScaler = field(default_factory=SignalScaler)
    position: SignalScaler = field(default_factory=SignalScaler)

    @classmethod
    def from_profile_dict(cls, raw: Mapping[str, Any] | None) -> LinearMappingConfig:
        if not isinstance(raw, Mapping):
            return cls()
        return cls(
            voltage=SignalScaler.from_dict(raw.get("voltage")),
            pwm=SignalScaler.from_dict(raw.get("pwm")),
            current=SignalScaler.from_dict(raw.get("current")),
            velocity=SignalScaler.from_dict(raw.get("velocity")),
            position=SignalScaler.from_dict(raw.get("position")),
        )

    def scaler(self, signal: str) -> SignalScaler:
        if signal not in SIGNAL_NAMES:
            raise KeyError(f"unknown signal {signal!r}, expected one of {SIGNAL_NAMES}")
        return getattr(self, signal)

    def units(self) -> dict[str, str]:
        return {name: self.scaler(name).unit for name in SIGNAL_NAMES}


@dataclass
class SignalProfileInfo:
    name: str
    description: str
    units: dict[str, str]


class SignalMappingStore:
    """从 JSON 加载信号映射配置，支持多版本 profile 切换。"""

    def __init__(self, default_path: Path | str | None = None) -> None:
        self._default_path = Path(default_path or DEFAULT_SIGNAL_MAPPING_PATH)
        self._config_path: Path | None = None
        self._profiles: dict[str, LinearMappingConfig] = {}
        self._descriptions: dict[str, str] = {}
        self._active_profile = "protocol_raw"

    @property
    def config_path(self) -> Path | None:
        return self._config_path

    @property
    def active_profile(self) -> str:
        return self._active_profile

    def list_profiles(self) -> list[str]:
        return sorted(self._profiles.keys())

    def profile_info(self, name: str | None = None) -> SignalProfileInfo:
        profile = name or self._active_profile
        mapping = self.get_mapping(profile)
        return SignalProfileInfo(
            name=profile,
            description=self._descriptions.get(profile, ""),
            units=mapping.units(),
        )

    def get_mapping(self, profile: str | None = None) -> LinearMappingConfig:
        key = profile or self._active_profile
        mapping = self._profiles.get(key)
        if mapping is None:
            raise KeyError(f"unknown signal mapping profile: {key!r}")
        return mapping

    def load(
        self,
        path: str | Path | None = None,
        *,
        profile: str | None = None,
    ) -> LinearMappingConfig:
        cfg_path = resolve_signal_mapping_path(path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"signal mapping config not found: {cfg_path}")

        with cfg_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("signal mapping config root must be a JSON object")

        profiles_raw = raw.get("profiles", {})
        if not isinstance(profiles_raw, dict) or not profiles_raw:
            raise ValueError("signal mapping config must contain non-empty 'profiles'")

        self._profiles.clear()
        self._descriptions.clear()
        for name, entry in profiles_raw.items():
            if not isinstance(entry, dict):
                continue
            self._profiles[str(name)] = LinearMappingConfig.from_profile_dict(entry)
            self._descriptions[str(name)] = str(entry.get("description", "") or "")

        default_profile = str(raw.get("default_profile") or "")
        if default_profile and default_profile in self._profiles:
            self._active_profile = default_profile
        elif self._profiles:
            self._active_profile = next(iter(self._profiles))

        self._config_path = cfg_path

        if profile is not None:
            self.set_active_profile(profile)
        return self.get_mapping()

    def set_active_profile(self, name: str) -> LinearMappingConfig:
        key = str(name)
        if key not in self._profiles:
            raise KeyError(f"unknown signal mapping profile: {key!r}")
        self._active_profile = key
        return self.get_mapping()

    def reload(self, *, profile: str | None = None) -> LinearMappingConfig:
        if self._config_path is None:
            return self.load(profile=profile)
        return self.load(self._config_path, profile=profile)


class UnitConverter:
    """基于当前 profile 的信号单位换算（raw ↔ 物理量）。"""

    def __init__(self, store: SignalMappingStore) -> None:
        self._store = store

    @property
    def mapping(self) -> LinearMappingConfig:
        return self._store.get_mapping()

    @property
    def active_profile(self) -> str:
        return self._store.active_profile

    @property
    def units(self) -> dict[str, str]:
        return self.mapping.units()

    def to_physical(self, signal: str, raw: float | int | None) -> float | int | None:
        """接收方向：协议 raw → 物理量。"""
        return self.mapping.scaler(signal).to_physical(raw)

    def to_raw(self, signal: str, physical: float | int | None) -> int | None:
        """发送方向：物理量 → 协议 raw。"""
        return self.mapping.scaler(signal).to_raw(physical)

    def convert_receive(self, **raw_values: float | int | None) -> dict[str, float | int | None]:
        """批量接收换算，仅处理 voltage/pwm/current/velocity/position。"""
        out: dict[str, float | int | None] = {}
        for name in SIGNAL_NAMES:
            if name in raw_values:
                out[name] = self.to_physical(name, raw_values[name])
        return out

    def convert_send(self, **physical_values: float | int | None) -> dict[str, int | None]:
        """批量发送换算，仅处理 voltage/pwm/current/velocity/position。"""
        out: dict[str, int | None] = {}
        for name in SIGNAL_NAMES:
            if name in physical_values:
                out[name] = self.to_raw(name, physical_values[name])
        return out


_mapping_store = SignalMappingStore()
unit_converter = UnitConverter(_mapping_store)


def get_signal_mapping_store() -> SignalMappingStore:
    return _mapping_store


def get_unit_converter() -> UnitConverter:
    return unit_converter


def list_signal_profiles() -> list[str]:
    return _mapping_store.list_profiles()


def active_signal_profile() -> str:
    return _mapping_store.active_profile


def load_signal_mapping(
    path: str | Path | None = None,
    profile: str | None = None,
) -> LinearMappingConfig:
    """加载 JSON 映射配置。"""
    return _mapping_store.load(path, profile=profile)


def set_signal_profile(name: str) -> LinearMappingConfig:
    """切换已加载配置中的 profile 版本。"""
    return _mapping_store.set_active_profile(name)


def reload_signal_mapping(*, profile: str | None = None) -> LinearMappingConfig:
    """重新读取上次使用的 JSON 配置文件。"""
    return _mapping_store.reload(profile=profile)


def _load_default_signal_mapping() -> None:
    """模块导入时从 JSON 加载默认信号映射 profile。"""
    try:
        _mapping_store.load()
    except Exception:
        pass


_load_default_signal_mapping()
