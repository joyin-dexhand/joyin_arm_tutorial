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

_ZEROTHCAN_PREFIXES = ("zerothcan:", "usb2can:", "usbcan:", "gsusb:", "gs_usb:")


def is_zerothcan_spec(text: str | None) -> bool:
    """判断端口字符串是否指向 ZerothCan / USB2CAN。"""
    if text is None:
        return False
    lower = str(text).strip().lower()
    if not lower:
        return False
    if lower in ("zerothcan", "usb2can", "usbcan", "gsusb", "gs_usb"):
        return True
    return any(lower.startswith(p) for p in _ZEROTHCAN_PREFIXES)


def parse_zerothcan_spec(text: str | None) -> dict[str, Any]:
    """解析 ``ZerothCan:0`` / ``ZerothCan:0:1`` / ``usb2can:SN=xxx:1`` / 纯数字索引。

    返回字典包含：
    - ``device_index``: int
    - ``serial``: str | None
    - ``channel``: int (0=CAN1, 1=CAN2)
    """
    raw = str(text or "").strip()
    if not raw:
        return {"device_index": 0, "serial": None, "channel": 0}

    lower = raw.lower()
    if lower in ("zerothcan", "usb2can", "gsusb", "gs_usb"):
        return {"device_index": 0, "serial": None, "channel": 0}

    rest = raw
    for p in _ZEROTHCAN_PREFIXES:
        if lower.startswith(p):
            rest = raw[len(p):].strip()
            break

    if not rest:
        return {"device_index": 0, "serial": None, "channel": 0}

    # 提取括号里的 SN（若为 UI 标签格式，如 ZerothCan:0 CAN1 (SN12345)）
    extracted_sn = None
    if " (" in rest and rest.endswith(")"):
        parts = rest.rsplit(" (", 1)
        rest = parts[0].strip()
        sn_cand = parts[1][:-1].strip()
        if sn_cand:
            extracted_sn = sn_cand

    channel = 0
    # 检查显式 channel 参数（如 ,ch=1 或 ,channel=1）
    if "," in rest:
        tokens = [t.strip() for t in rest.split(",")]
        main_token = tokens[0]
        for t in tokens[1:]:
            tl = t.lower()
            if tl.startswith("channel=") or tl.startswith("ch="):
                try:
                    channel = int(t.split("=", 1)[1].strip(), 0)
                except ValueError:
                    pass
        rest = main_token

    # 检查 : 或 / 分隔的通道部分（如 0:1, SN=xxx:1, 0/CAN2, 0:ch1, 0:CAN1）
    for sep in (":", "/"):
        if sep in rest:
            main_part, ch_part = rest.rsplit(sep, 1)
            ch_lower = ch_part.strip().lower()
            if ch_lower in ("can1", "ch0", "0"):
                channel = 0
                rest = main_part.strip()
            elif ch_lower in ("can2", "ch1", "1"):
                channel = 1
                rest = main_part.strip()
            elif ch_lower.startswith("ch") and ch_lower[2:].isdigit():
                channel = int(ch_lower[2:])
                rest = main_part.strip()
            elif ch_lower.isdigit():
                channel = int(ch_lower)
                rest = main_part.strip()
            break

    # 检查 rest 中直接包含 CAN1 / CAN2 / ch0 / ch1
    rest_lower = rest.lower()
    if " can1" in rest_lower or rest_lower.endswith("can1"):
        channel = 0
        rest = rest[:rest_lower.rfind("can1")].strip()
    elif " can2" in rest_lower or rest_lower.endswith("can2"):
        channel = 1
        rest = rest[:rest_lower.rfind("can2")].strip()
    elif rest_lower in ("ch0", "can1"):
        return {"device_index": 0, "serial": extracted_sn, "channel": 0}
    elif rest_lower in ("ch1", "can2"):
        return {"device_index": 0, "serial": extracted_sn, "channel": 1}

    if rest.upper().startswith("SN="):
        serial_val = rest.split("=", 1)[1].strip() or extracted_sn
        return {"device_index": 0, "serial": serial_val, "channel": channel}

    if not rest:
        return {"device_index": 0, "serial": extracted_sn, "channel": channel}

    try:
        dev_idx = int(rest, 0)
        return {"device_index": dev_idx, "serial": extracted_sn, "channel": channel}
    except ValueError:
        return {"device_index": 0, "serial": rest or extracted_sn, "channel": channel}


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
        item["channels"] = [0, 1]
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

    ZerothCan 双通道排在前面（CAN1 / CAN2）；串口为 ``COMx``。
    """
    out: list[tuple[str, str]] = []
    for d in list_zerothcan_devices():
        sn = str(d.get("serial") or "")
        idx = int(d.get("index", 0))
        sn_suffix = f" ({sn})" if sn else ""
        dev_id = f"SN={sn}" if sn else f"{idx}"

        # 通道 0: CAN1 (PB7-RX, PB9-TX)
        label_ch0 = f"ZerothCan:{idx} CAN1 (PB7/PB9){sn_suffix}"
        key_ch0 = f"ZerothCan:{dev_id}:0"
        out.append((label_ch0, key_ch0))

        # 通道 1: CAN2 (PB5-RX, PB6-TX)
        label_ch1 = f"ZerothCan:{idx} CAN2 (PB5/PB6){sn_suffix}"
        key_ch1 = f"ZerothCan:{dev_id}:1"
        out.append((label_ch1, key_ch1))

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
        spec = parse_zerothcan_spec(text) if text else {"device_index": 0, "serial": None, "channel": 0}
        prefer_serial = spec.get("serial")
        prefer_index = None if prefer_serial else int(spec.get("device_index", 0))
        channel = int(kwargs.get("channel", spec.get("channel", 0)))
        # 空串口且已插 ZerothCan → 直接用第一台
        if not text:
            prefer_index = None
            prefer_serial = None
        merged_kwargs = dict(kwargs)
        merged_kwargs["channel"] = channel
        return open_zerothcan(
            prefer_serial=prefer_serial,
            prefer_index=prefer_index,
            channel=channel,
            timeout=float(timeout),
            **{k: v for k, v in merged_kwargs.items() if k in (
                "abit_baud", "dbit_baud", "fd", "brs", "loopback", "is_extended",
                "write_timeout_ms", "tx_interval_us", "filter_channel",
            )},
        )

    if is_zerothcan_spec(text):
        spec = parse_zerothcan_spec(text)
        channel = int(kwargs.get("channel", spec.get("channel", 0)))
        merged_kwargs = dict(kwargs)
        merged_kwargs["channel"] = channel
        return open_zerothcan(
            prefer_serial=spec.get("serial"),
            prefer_index=None if spec.get("serial") else int(spec.get("device_index", 0)),
            channel=channel,
            timeout=float(timeout),
            **{k: v for k, v in merged_kwargs.items() if k in (
                "abit_baud", "dbit_baud", "fd", "brs", "loopback", "is_extended",
                "write_timeout_ms", "tx_interval_us", "filter_channel",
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
