"""ZerothCan（N32 USB2CAN / gs_usb）设备发现与自动绑定。

所有上位机小工具应优先通过本模块识别已插入的 ZerothCan，
再构造 ``TransportConfig`` / ``ZerothCanGsUsb``，避免写死 COM 口。
"""
from __future__ import annotations

from typing import Any

try:
    from core.transport.config import TransportConfig
    from core.usb2can_gsusb import (
        GS_USB_PID,
        GS_USB_VID,
        Usb2CanGsUsb,
        ZerothCanDevice,
        ZerothCanGsUsb,
        list_usb2can_devices,
    )
except ImportError:
    from transport.config import TransportConfig
    from usb2can_gsusb import (
        GS_USB_PID,
        GS_USB_VID,
        Usb2CanGsUsb,
        ZerothCanDevice,
        ZerothCanGsUsb,
        list_usb2can_devices,
    )

_ZEROTHCAN_PREFIXES = ("zerothcan:", "usb2can:", "gsusb:", "gs_usb:")


def is_zerothcan_spec(text: str | None) -> bool:
    """判断端口字符串是否指向 ZerothCan / USB2CAN。"""
    if text is None:
        return False
    lower = str(text).strip().lower()
    if not lower:
        return False
    if lower in ("zerothcan", "usb2can", "gsusb", "gs_usb"):
        return True
    return any(lower.startswith(p) for p in _ZEROTHCAN_PREFIXES)


def parse_zerothcan_spec(text: str | None) -> dict[str, Any]:
    """解析 ``ZerothCan:0`` / ``usb2can:SN=xxx`` / 纯数字索引。"""
    raw = str(text or "").strip()
    lower = raw.lower()
    if not raw or lower in ("zerothcan", "usb2can", "gsusb", "gs_usb"):
        return {"device_index": 0, "serial": None}

    rest = raw
    for p in _ZEROTHCAN_PREFIXES:
        if lower.startswith(p):
            rest = raw.split(":", 1)[1].strip()
            break

    if not rest:
        return {"device_index": 0, "serial": None}
    if rest.upper().startswith("SN="):
        return {"device_index": 0, "serial": rest.split("=", 1)[1].strip()}
    # ``ZerothCan:0 (SN)`` 下拉框展示形式
    if " (" in rest:
        rest = rest.split(" (", 1)[0].strip()
    try:
        return {"device_index": int(rest, 0), "serial": None}
    except ValueError:
        return {"device_index": 0, "serial": rest}


def list_zerothcan_devices() -> list[dict[str, Any]]:
    """扫描本机 ZerothCan / USB2CAN 设备，返回带品牌标签的列表。"""
    out: list[dict[str, Any]] = []
    for d in list_usb2can_devices():
        item = dict(d)
        sn = str(item.get("serial") or "")
        idx = int(item.get("index", 0))
        product = str(item.get("product") or "ZerothCan")
        item["brand"] = "ZerothCan"
        item["driver"] = "ZerothCanGsUsb"
        item["vid"] = GS_USB_VID
        item["pid"] = GS_USB_PID
        item["product"] = product if product and product != "USB2CAN" else "ZerothCan"
        item["device_key"] = f"ZerothCan:SN={sn}" if sn else f"ZerothCan:{idx}"
        item["label"] = f"ZerothCan:{idx}" + (f" ({sn})" if sn else "")
        out.append(item)
    return out


def detect_zerothcan(
    *,
    prefer_serial: str | None = None,
    prefer_index: int | None = None,
) -> dict[str, Any] | None:
    """按优先级挑选一台已插入的 ZerothCan。

    优先级：
    1. ``prefer_serial`` 精确匹配
    2. ``prefer_index`` 存在则用之
    3. 否则取第一台（index=0）
    """
    devices = list_zerothcan_devices()
    if not devices:
        return None

    if prefer_serial:
        want = str(prefer_serial).strip()
        for d in devices:
            if str(d.get("serial") or "") == want:
                return d

    if prefer_index is not None:
        idx = int(prefer_index)
        for d in devices:
            if int(d.get("index", -1)) == idx:
                return d

    return devices[0]


def open_zerothcan(
    *,
    prefer_serial: str | None = None,
    prefer_index: int | None = None,
    channel: int = 0,
    abit_baud: int = 1_000_000,
    dbit_baud: int = 5_000_000,
    fd: bool = True,
    brs: bool = True,
    timeout: float = 0.05,
    **kwargs: Any,
) -> ZerothCanGsUsb:
    """打开自动识别到的 ZerothCan 设备（``ZerothCanGsUsb``）。"""
    hit = detect_zerothcan(prefer_serial=prefer_serial, prefer_index=prefer_index)
    if hit is None:
        raise RuntimeError(
            "未检测到 ZerothCan（VID=0x1D50 PID=0x606F）。"
            "请插入设备并确认已安装 WinUSB / libusb-package。"
        )
    serial = str(hit.get("serial") or "") or None
    index = int(hit.get("index", 0))
    dev = ZerothCanGsUsb(
        device_index=index,
        serial=serial,
        channel=int(channel),
        abit_baud=int(abit_baud),
        dbit_baud=int(dbit_baud),
        fd=bool(fd),
        brs=bool(brs),
        timeout=float(timeout),
        **kwargs,
    )
    dev.open()
    return dev


def resolve_zerothcan_transport(
    *,
    auto_detect: bool = True,
    device_index: int | None = None,
    serial: str | None = None,
    channel: int = 0,
    abit_baud: int = 1_000_000,
    dbit_baud: int = 5_000_000,
    fd: bool = True,
    brs: bool = True,
    **extra: Any,
) -> TransportConfig:
    """生成指向已插入 ZerothCan 的 ``TransportConfig``。

    ``auto_detect=True``（默认）时：优先按 serial/index 绑定在线设备，
    匹配失败则改绑第一台；无设备则报错。
    """
    prefer_index = None if device_index is None else int(device_index)
    prefer_serial = str(serial).strip() if serial else None

    if auto_detect:
        hit = detect_zerothcan(
            prefer_serial=prefer_serial,
            prefer_index=prefer_index,
        )
        if hit is None:
            raise RuntimeError(
                "未检测到 ZerothCan。请插入 USB 设备后重试"
                "（或 pip install libusb-package）。"
            )
        prefer_serial = str(hit.get("serial") or "") or None
        prefer_index = int(hit.get("index", 0))

    return TransportConfig.usb2can(
        index=int(prefer_index or 0),
        serial=prefer_serial,
        channel=int(channel),
        abit_baud=int(abit_baud),
        dbit_baud=int(dbit_baud),
        fd=bool(fd),
        brs=bool(brs),
        **extra,
    )


def list_bridge_endpoints(*, include_serial: bool = True) -> list[tuple[str, str]]:
    """供 GUI 下拉框：``[(显示标签, 打开用 key), ...]``。

    ZerothCan 排在前面；串口为 ``COMx``。
    """
    out: list[tuple[str, str]] = []
    for d in list_zerothcan_devices():
        label = str(d.get("label") or f"ZerothCan:{d.get('index', 0)}")
        key = str(d.get("device_key") or f"ZerothCan:{int(d.get('index', 0))}")
        out.append((label, key))

    if include_serial:
        try:
            from serial.tools import list_ports

            serial_ports: list[tuple[str, str]] = []
            for p in list_ports.comports():
                dev = (p.device or "").strip()
                if not dev:
                    continue
                desc = (getattr(p, "description", "") or "").strip()
                label = dev if not desc else f"{dev} - {desc}"
                serial_ports.append((label, dev))
            serial_ports.sort(key=lambda x: x[1])
            out.extend(serial_ports)
        except Exception:
            pass
    return out


def open_bridge_endpoint(
    port_or_spec: str,
    *,
    baud: int = 921600,
    timeout: float = 0.05,
    write_timeout: float | None = 0.2,
    auto_detect: bool = True,
    **kwargs: Any,
) -> Any:
    """打开桥接端点：ZerothCan → ``ZerothCanGsUsb``，否则 → ``serial.Serial``。

    供仍按「类串口」读写 0x80/0xC0 帧的小工具（autocheck / multiMotorRun）使用。
    """
    text = str(port_or_spec or "").strip()
    if auto_detect and (not text or is_zerothcan_spec(text)):
        spec = parse_zerothcan_spec(text) if text else {"device_index": 0, "serial": None}
        prefer_serial = spec.get("serial")
        prefer_index = None if prefer_serial else int(spec.get("device_index", 0))
        # 空串口且已插 ZerothCan → 直接用第一台
        if not text:
            prefer_index = None
            prefer_serial = None
        return open_zerothcan(
            prefer_serial=prefer_serial,
            prefer_index=prefer_index,
            timeout=float(timeout),
            **{k: v for k, v in kwargs.items() if k in (
                "channel", "abit_baud", "dbit_baud", "fd", "brs", "loopback", "is_extended",
                "write_timeout_ms",
            )},
        )

    if is_zerothcan_spec(text):
        spec = parse_zerothcan_spec(text)
        return open_zerothcan(
            prefer_serial=spec.get("serial"),
            prefer_index=None if spec.get("serial") else int(spec.get("device_index", 0)),
            timeout=float(timeout),
            **{k: v for k, v in kwargs.items() if k in (
                "channel", "abit_baud", "dbit_baud", "fd", "brs", "loopback", "is_extended",
                "write_timeout_ms",
            )},
        )

    import serial

    return serial.Serial(
        text,
        int(baud),
        timeout=float(timeout),
        write_timeout=write_timeout,
    )


def format_zerothcan_summary() -> str:
    """给人看的设备摘要，便于 demo/诊断打印。"""
    devices = list_zerothcan_devices()
    if not devices:
        return "ZerothCan: (未检测到设备)"
    lines = [f"ZerothCan: 检测到 {len(devices)} 台"]
    for d in devices:
        lines.append(f"  - {d.get('label')}")
    return "\n".join(lines)


__all__ = [
    "Usb2CanGsUsb",
    "ZerothCanDevice",
    "ZerothCanGsUsb",
    "detect_zerothcan",
    "format_zerothcan_summary",
    "is_zerothcan_spec",
    "list_bridge_endpoints",
    "list_zerothcan_devices",
    "open_bridge_endpoint",
    "open_zerothcan",
    "parse_zerothcan_spec",
    "resolve_zerothcan_transport",
]
