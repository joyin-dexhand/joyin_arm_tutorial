"""N32 USB2CAN（candleLight / gs_usb）传输层。

设备：VID 0x1D50 / PID 0x606F，WinUSB + Bulk EP（非 CDC 串口）。
对外接口与 ``pyserial.Serial`` / ``canfdAnalyzer`` 对齐（open/close/write/read/flush/
reset_input_buffer），线格式仍使用现有 0x80/0xC0 桥接字节，便于复用
``ZerthCanFdProtocol`` 与 ``acquire_stream60``。

USB FS Bulk 单包 64B：帧头 12B + 首段最多 52B 数据；DLC>52（含 Stream60=64）
时与固件约定一致，用第二包续传剩余纯 data。

适配 N32_MC_USB2CAN 流式 Bulk OUT：CAN FD 按精确 ``12+can_dlc`` 封包（短帧
不再填充到 20B）；默认 ``tx_interval_us=0`` 与固件全速发送一致。
"""
from __future__ import annotations

import os
import struct
import time
from typing import Any

# 与 SerialBridgeAdapter / ZerthCanFdProtocol 保持一致的桥接线格式
_BRIDGE_HEADER = 0x80
_BRIDGE_HEADER_BRS = 0xC0

# N32 双通道硬件定义（N32_MC_USB2CAN FDCAN1 / FDCAN2）
CAN_CHANNEL_0 = 0  # CAN1: PB7 (RX, AF26), PB9 (TX, AF25) - FDCAN1
CAN_CHANNEL_1 = 1  # CAN2: PB5 (RX, AF28), PB6 (TX, AF27) - FDCAN2
CAN_CHANNEL_CAN1 = CAN_CHANNEL_0
CAN_CHANNEL_CAN2 = CAN_CHANNEL_1
CAN_CHANNELS = (CAN_CHANNEL_0, CAN_CHANNEL_1)

CAN_CHANNEL_NAMES = {
    CAN_CHANNEL_0: "CAN1 (PB7-RX, PB9-TX)",
    CAN_CHANNEL_1: "CAN2 (PB5-RX, PB6-TX)",
}

# candleLight / openmoko 常用 VID/PID（本固件一致）
GS_USB_VID = 0x1D50
GS_USB_PID = 0x606F

CTRL_OUT = 0x40  # Device recipient（勿用 Interface 0x41，Windows WinUSB 会踩坑）
CTRL_IN = 0xC0

BREQ_HOST_FORMAT = 0
BREQ_BITTIMING = 1
BREQ_MODE = 2
BREQ_DATA_BITTIMING = 10
BREQ_GET_CAN_STATS = 0x24
BREQ_SET_TX_INTERVAL = 0x25  # 与 N32_MC_USB2CAN host SweepControl 一致

GS_CAN_MODE_RESET = 0
GS_CAN_MODE_START = 1
GS_CAN_MODE_LOOP_BACK = 1 << 1
GS_CAN_MODE_HW_TIMESTAMP = 1 << 4
GS_CAN_MODE_FD = 1 << 8

GS_CAN_FLAG_FD = 1 << 1
GS_CAN_FLAG_BRS = 1 << 2

CAN_EFF_FLAG = 0x80000000
CAN_RTR_FLAG = 0x40000000
CAN_EFF_MASK = 0x1FFFFFFF
CAN_SFF_MASK = 0x000007FF

GS_USB_FRAME_HDR_SIZE = 12
GS_USB_FRAME_SIZE_CLASSIC = 20  # hdr + 8 data（经典填充）
# USB FS 单包 64B：帧头 12B + 首段最多 52B；DLC>52 时第二包续传纯 data
GS_USB_FS_PACKET_SIZE = 64
GS_USB_FIRST_DATA_MAX = GS_USB_FS_PACKET_SIZE - GS_USB_FRAME_HDR_SIZE  # 52
# 主机 Bulk IN 一次可读更大缓冲，便于一包抽干多帧，避免 Stream60 积压丢数
GS_USB_BULK_PACKET_SIZE = 4096
GS_USB_MAX_DATA_LEN = 64
# DLC>52 续包等待（与 sweep_gui read_can_frame 一致用短超时，不能用 0）
GS_USB_CONT_TIMEOUT_MS = 5
# 抽干后续帧的短轮询；勿用 0，否则 WinUSB 下长帧第二包未到就放弃整轮抽干
GS_USB_DRAIN_TIMEOUT_MS = 1


def _get_usb_backend():
    import usb.backend.libusb1
    import usb.core

    find_library = None
    try:
        import libusb_package

        find_library = libusb_package.find_library
    except ImportError:
        find_library = None

    if find_library is not None:
        backend = usb.backend.libusb1.get_backend(find_library=find_library)
        if backend is not None:
            return backend

    backend = usb.backend.libusb1.get_backend()
    if backend is not None:
        return backend

    raise usb.core.NoBackendError(
        "No USB backend available. On Windows install: pip install libusb-package"
    )


def _pack_bit_timing(prop_seg: int, phase_seg1: int, phase_seg2: int, sjw: int, brp: int) -> bytes:
    return struct.pack("<5I", prop_seg, phase_seg1, phase_seg2, sjw, brp)


def _pack_mode(mode: int, flags: int) -> bytes:
    return struct.pack("<II", mode, flags)


# 时序必须与 host/sweep_gui 的 SweepControl.configure_and_start_channel 逐字节一致：
# 那套值来自 CubeMX 实测可用的 FDCAN 配置（80 MHz CAN 时钟），与固件自身的采样点匹配。
# 采样点偏 1 tq 时，5 Mbit 数据段会大量 CRC/位错误，表现为「只收到零星几百帧」。
_NOMINAL_TIMING = {
    # 500k: (1+6+2)*16 = 160 tq @80MHz，SP=80%
    500_000: (1, 6, 2, 2, 16),
    # 1M: (1+6+2)*8 = 80 tq @80MHz，SP=80%
    1_000_000: (1, 6, 2, 2, 8),
}

_DATA_TIMING = {
    1_000_000: (1, 6, 2, 2, 8),
    # 2M: (1+14+4)*2 = 40 tq
    2_000_000: (1, 14, 4, 4, 2),
    4_000_000: (1, 12, 5, 4, 1),
    # 5M: DataTimeSeg1=13, DataTimeSeg2=2 → 16 tq，SP=87.5%
    5_000_000: (1, 12, 2, 2, 1),
}


def _timing_for_nominal(bitrate: int) -> bytes:
    """按 80 MHz CAN 时钟给出常用标称波特率时序。"""
    try:
        return _pack_bit_timing(*_NOMINAL_TIMING[int(bitrate)])
    except KeyError:
        raise ValueError(f"Unsupported nominal bitrate: {bitrate}") from None


def _timing_for_data(bitrate: int) -> bytes:
    try:
        return _pack_bit_timing(*_DATA_TIMING[int(bitrate)])
    except KeyError:
        raise ValueError(f"Unsupported data bitrate: {bitrate}") from None


def gsusb_first_packet_size(data_len: int, *, fd: bool = False) -> int:
    """首包线长。

    - Classic（无 FD）：与固件 ``gsusb_first_packet_size`` 一致，DLC≤8 固定 20B。
    - CAN FD：与新固件 ``GSUSB_HandleBulkOut`` 一致，线载荷为精确 ``can_dlc``
      （12+dlc；DLC>52 时首包仍封顶 12+52）。不可再对 FD 短帧填到 20B，
      否则流式多帧解析会把填充字节当成下一帧头。
    """
    data_len = int(data_len)
    if data_len > GS_USB_MAX_DATA_LEN:
        data_len = GS_USB_MAX_DATA_LEN
    if fd or data_len > 8:
        first = min(data_len, GS_USB_FIRST_DATA_MAX)
        return GS_USB_FRAME_HDR_SIZE + first
    return GS_USB_FRAME_SIZE_CLASSIC


def gsusb_cont_data_len(data_len: int) -> int:
    """与固件 ``gsusb_cont_data_len`` 一致：第二包纯 data 字节数。"""
    data_len = int(data_len)
    if data_len <= GS_USB_FIRST_DATA_MAX:
        return 0
    if data_len > GS_USB_MAX_DATA_LEN:
        data_len = GS_USB_MAX_DATA_LEN
    return data_len - GS_USB_FIRST_DATA_MAX


def pack_gsusb_packets(
    can_id: int,
    data: bytes,
    *,
    channel: int = 0,
    echo_id: int = 0,
    fd: bool = True,
    brs: bool = True,
    extended: bool = False,
    rtr: bool = False,
) -> list[bytes]:
    """打包 Bulk OUT 包序列（DLC>52 时为 2 包：首包含头，续包纯 data）。

    适配 N32 固件流式 ``GSUSB_HandleBulkOut``：FD 帧按 ``12+can_dlc`` 精确
    封包，便于 ``stream_tx`` 多帧粘包一次写出。
    """
    payload = bytes(data)
    if len(payload) > GS_USB_MAX_DATA_LEN:
        raise ValueError(f"payload too large: {len(payload)}")

    can_id_raw = int(can_id) & CAN_EFF_MASK
    if extended or can_id_raw > 0x7FF:
        can_id_raw |= CAN_EFF_FLAG
    if rtr:
        can_id_raw |= CAN_RTR_FLAG

    dlc = len(payload)
    is_fd = bool(fd or dlc > 8)
    flags = 0
    if is_fd:
        flags |= GS_CAN_FLAG_FD
        if brs:
            flags |= GS_CAN_FLAG_BRS

    hdr = struct.pack(
        "<IIBBBB",
        int(echo_id) & 0xFFFFFFFF,
        can_id_raw,
        dlc & 0xFF,
        int(channel) & 0xFF,
        flags & 0xFF,
        0,
    )
    first_sz = gsusb_first_packet_size(dlc, fd=is_fd)
    first_data = min(dlc, GS_USB_FIRST_DATA_MAX if dlc > 8 else dlc)
    first = bytearray(first_sz)
    first[:GS_USB_FRAME_HDR_SIZE] = hdr
    first[GS_USB_FRAME_HDR_SIZE : GS_USB_FRAME_HDR_SIZE + first_data] = payload[:first_data]

    packets = [bytes(first)]
    cont = gsusb_cont_data_len(dlc)
    if cont > 0:
        packets.append(payload[GS_USB_FIRST_DATA_MAX : GS_USB_FIRST_DATA_MAX + cont])
    return packets


def pack_gsusb_frame(
    can_id: int,
    data: bytes,
    *,
    channel: int = 0,
    echo_id: int = 0,
    fd: bool = True,
    brs: bool = True,
    extended: bool = False,
    rtr: bool = False,
) -> bytes:
    """拼接完整逻辑帧（测试用）；实际发送请用 ``pack_gsusb_packets``。"""
    return b"".join(
        pack_gsusb_packets(
            can_id,
            data,
            channel=channel,
            echo_id=echo_id,
            fd=fd,
            brs=brs,
            extended=extended,
            rtr=rtr,
        )
    )


def unpack_gsusb_frame(raw: bytes, *, expect_dlc: int | None = None) -> dict[str, Any] | None:
    """解析已拼完整的 gs_usb 帧缓冲（首包头 + 全部 data）。"""
    if len(raw) < GS_USB_FRAME_HDR_SIZE:
        return None
    echo_id, can_id_raw, dlc, channel, flags, _reserved = struct.unpack_from("<IIBBBB", raw, 0)
    data_len = int(expect_dlc if expect_dlc is not None else dlc)
    if data_len > GS_USB_MAX_DATA_LEN:
        data_len = GS_USB_MAX_DATA_LEN
    need = GS_USB_FRAME_HDR_SIZE + data_len
    if data_len <= 8:
        if len(raw) < GS_USB_FRAME_SIZE_CLASSIC and len(raw) < need:
            return None
    elif len(raw) < need:
        return None
    payload = raw[GS_USB_FRAME_HDR_SIZE : GS_USB_FRAME_HDR_SIZE + data_len]
    if len(payload) < data_len:
        return None
    mask = CAN_EFF_MASK if (can_id_raw & CAN_EFF_FLAG) else CAN_SFF_MASK
    return {
        "echo_id": int(echo_id),
        "can_id": int(can_id_raw) & mask,
        "extended": bool(can_id_raw & CAN_EFF_FLAG),
        "rtr": bool(can_id_raw & CAN_RTR_FLAG),
        "dlc": data_len,
        "channel": int(channel),
        "fd": bool(flags & GS_CAN_FLAG_FD),
        "brs": bool(flags & GS_CAN_FLAG_BRS),
        "data": bytes(payload),
    }


def list_usb2can_devices() -> list[dict[str, Any]]:
    """扫描本机 USB2CAN 设备。"""
    import usb.core
    import usb.util

    devices: list[dict[str, Any]] = []
    try:
        backend = _get_usb_backend()
        devs = list(
            usb.core.find(
                find_all=True,
                backend=backend,
                idVendor=GS_USB_VID,
                idProduct=GS_USB_PID,
            )
        )
    except Exception:
        return devices

    for i, dev in enumerate(devs):
        serial = ""
        product = ""
        try:
            if getattr(dev, "iSerialNumber", None):
                serial = usb.util.get_string(dev, dev.iSerialNumber) or ""
            if getattr(dev, "iProduct", None):
                product = usb.util.get_string(dev, dev.iProduct) or ""
        except Exception:
            pass
        finally:
            # 注意：采集过程中若再 enumerate 并 dispose，会弄死已打开的 WinUSB 句柄。
            # 仅释放本函数临时拿到的 device 引用；已 open 的句柄由 Usb2CanGsUsb 持有。
            try:
                usb.util.dispose_resources(dev)
            except Exception:
                pass
        brand = "ZerothCan"
        devices.append(
            {
                "index": i,
                "bus": getattr(dev, "bus", None),
                "address": getattr(dev, "address", None),
                "serial": serial,
                "product": product or brand,
                "label": f"{brand}:{i}" + (f" ({serial})" if serial else ""),
                "channels": [CAN_CHANNEL_0, CAN_CHANNEL_1],
            }
        )
    return devices


class Usb2CanGsUsb:
    """gs_usb / candleLight 设备封装，鸭子类型兼容串口读写。

    支持双通道 N32 USB2CAN（FDCAN1 / FDCAN2）：
    - ``channel=0``: CAN1 (PB7-RX, PB9-TX)
    - ``channel=1``: CAN2 (PB5-RX, PB6-TX)
    - ``filter_channel=True``: 仅接收本实例指定通道的报文，防止多通道相互干扰
    """

    def __init__(
        self,
        *,
        device_index: int = 0,
        serial: str | None = None,
        channel: int = 0,
        abit_baud: int = 1_000_000,
        dbit_baud: int = 5_000_000,
        fd: bool = True,
        brs: bool = True,
        loopback: bool = False,
        is_extended: bool = False,
        timeout: float = 0.05,
        write_timeout_ms: int = 1000,
        tx_interval_us: int = 0,
        filter_channel: bool = True,
    ) -> None:
        self.device_index = int(device_index)
        self.serial_number = serial
        self.channel = int(channel)
        self.abit_baud = int(abit_baud)
        self.dbit_baud = int(dbit_baud)
        self.fd = bool(fd)
        self.brs = bool(brs)
        self.loopback = bool(loopback)
        self.is_extended = bool(is_extended)
        self.timeout = float(timeout)
        self.write_timeout_ms = int(write_timeout_ms)
        # 与 N32 固件 GSUSB_DEFAULT_TX_INTERVAL_US=0 / sweep_gui 默认一致（全速）
        self.tx_interval_us = max(0, int(tx_interval_us))
        self.filter_channel = bool(filter_channel)
        self.stream_tx = True

        self._dev = None
        self._backend = None
        self._ep_out = 0x02
        self._ep_in = 0x81
        self._intf_num = 0
        self._open_serial: str | None = None
        self._is_open = False
        self._rx_buf = bytearray()
        self._rx_raw_stream = bytearray()
        # Bulk IN 多包重组：首包后若 dlc>52，等待续包纯 data
        self._rx_asm: bytearray | None = None
        self._rx_asm_need: int = 0
        self.last_error: str | None = None

    @property
    def is_open(self) -> bool:
        return bool(self._is_open)

    @property
    def port(self) -> str:
        """鸭子类型兼容 pyserial：日志/UI 显示用。"""
        ch_suffix = f":ch{self.channel}" if self.channel != 0 else ""
        if self.serial_number:
            return f"ZerothCan:SN={self.serial_number}{ch_suffix}"
        return f"ZerothCan:{self.device_index}{ch_suffix}"

    @property
    def baudrate(self) -> int:
        """鸭子类型兼容 pyserial（实际为仲裁段比特率）。"""
        return int(self.abit_baud)

    @property
    def in_waiting(self) -> int:
        return len(self._rx_buf) + len(self._rx_raw_stream)

    def poll_rx(self, *, timeout_ms: int = 1, max_packets: int = 32) -> int:
        return self.poll_to_bridge_buf(timeout_ms=timeout_ms, max_packets=max_packets)

    def open(self) -> None:
        if self._is_open:
            return
        self._apply_env_overrides()
        import usb.core
        import usb.util

        self.last_error = None
        try:
            self._backend = _get_usb_backend()
            dev_list = list(
                usb.core.find(
                    find_all=True,
                    backend=self._backend,
                    idVendor=GS_USB_VID,
                    idProduct=GS_USB_PID,
                )
            )
        except Exception as exc:
            self.last_error = str(exc)
            raise RuntimeError(f"USB2CAN 枚举失败: {exc}") from exc

        target = None
        if self.serial_number:
            for dev in dev_list:
                sn = self._read_serial(dev)
                if sn == self.serial_number:
                    target = dev
                else:
                    try:
                        usb.util.dispose_resources(dev)
                    except Exception:
                        pass
            if target is None:
                raise RuntimeError(f"未找到序列号为 {self.serial_number!r} 的 USB2CAN")
        else:
            if self.device_index >= len(dev_list):
                raise RuntimeError(
                    f"USB2CAN 设备索引 {self.device_index} 不存在（共 {len(dev_list)} 个）"
                )
            target = dev_list[self.device_index]
            for i, dev in enumerate(dev_list):
                if i != self.device_index:
                    try:
                        usb.util.dispose_resources(dev)
                    except Exception:
                        pass

        self._dev = target
        self._open_serial = self.serial_number or self._read_serial(target)
        try:
            self._claim_interface()
            self._send_host_format()
            self._configure_and_start_channel()
        except Exception:
            self.close()
            raise
        self._is_open = True

    def close(self) -> None:
        if self._dev is not None:
            try:
                self._stop_channel()
            except Exception:
                pass
            try:
                import usb.util

                usb.util.dispose_resources(self._dev)
            except Exception:
                pass
        self._dev = None
        self._is_open = False
        self._open_serial = None
        self._rx_buf.clear()
        self._rx_asm = None
        self._rx_asm_need = 0

    def reset_input_buffer(self) -> None:
        self._rx_buf.clear()
        self._rx_raw_stream.clear()
        self._rx_asm = None
        self._rx_asm_need = 0
        if not self._is_open or self._dev is None:
            return
        deadline = time.monotonic() + 0.15
        while time.monotonic() < deadline:
            if self._recv_raw(timeout_ms=1) is None:
                break

    def flush(self) -> None:
        return

    def write(self, data: bytes | bytearray) -> int:
        if not data:
            return 0
        if not self._is_open:
            self.open()
        payload = bytes(data)
        offset = 0
        n = len(payload)
        out_packets: list[bytes] = []
        while offset < n:
            if n - offset < 6:
                raise ValueError(f"invalid frame bytes: remaining={n - offset}")
            header = payload[offset]
            can_id = (
                (payload[offset + 1] << 24)
                | (payload[offset + 2] << 16)
                | (payload[offset + 3] << 8)
                | payload[offset + 4]
            )
            dlc = payload[offset + 5]
            end = offset + 6 + dlc
            if end > n:
                raise ValueError(f"incomplete frame bytes: need={end}, have={n}")
            frame_payload = payload[offset + 6 : end]
            brs = (header == _BRIDGE_HEADER_BRS) and self.fd
            pkts = pack_gsusb_packets(
                can_id,
                frame_payload,
                channel=self.channel,
                fd=self.fd,
                brs=brs,
                extended=self.is_extended or (can_id > 0x7FF),
            )
            out_packets.extend(pkts)
            offset = end

        if out_packets:
            if self._dev is None:
                raise RuntimeError("Device not opened")
            import usb.core

            try:
                if getattr(self, "stream_tx", True):
                    combined = b"".join(out_packets)
                    self._dev.write(self._ep_out, combined, self.write_timeout_ms)
                else:
                    for pkt in out_packets:
                        self._dev.write(self._ep_out, pkt, self.write_timeout_ms)
            except usb.core.USBError as exc:
                raise RuntimeError(self._usb_hint(str(exc))) from exc
        return len(payload)

    def read(self, size: int = 1, *, timeout: float | None = None) -> bytes:
        if size <= 0:
            return b""
        if not self._is_open:
            self.open()
        wait = float(self.timeout if timeout is None else timeout)
        if wait <= 0:
            if not self._rx_buf:
                return b""
            take = min(size, len(self._rx_buf))
            out = bytes(self._rx_buf[:take])
            del self._rx_buf[:take]
            return out
        deadline = time.monotonic() + wait
        while len(self._rx_buf) < size and time.monotonic() < deadline:
            remain_ms = int((deadline - time.monotonic()) * 1000)
            if remain_ms <= 0:
                break
            parsed = self._recv_one_frame(timeout_ms=max(1, remain_ms))
            if parsed is None:
                # 继续等到 deadline，勿因单次 USB 超时立刻放弃（EEPROM/周期回读依赖此行为）
                continue
            self._rx_buf.extend(
                self._frame_to_bridge_bytes(
                    parsed["can_id"],
                    parsed["data"],
                    brs=bool(parsed["brs"]),
                )
            )
        if not self._rx_buf:
            return b""
        take = min(size, len(self._rx_buf))
        out = bytes(self._rx_buf[:take])
        del self._rx_buf[:take]
        return out

    def read_bridge_frame(self, timeout_s: float = 0.2) -> bytes | None:
        """原子读取一完整桥接帧（避免 ``read(1)/read(n)`` 半包失步）。"""
        frames = self.read_bridge_frames(timeout_s=timeout_s, max_frames=1)
        return frames[0] if frames else None

    def read_bridge_frames(
        self,
        timeout_s: float = 0.05,
        *,
        max_frames: int = 64,
    ) -> list[bytes]:
        """批量读取桥接帧：先阻塞等首帧，再尽快抽干 USB/本地缓冲。

        Stream60（1ms/帧、DLC=64）必须批量抽干，否则主机跟不上会导致
        设备侧 USB 积压，表现为“只采到开头几百点，随后收帧为 0”。
        """
        if not self._is_open:
            self.open()
        out: list[bytes] = []
        max_frames = max(1, int(max_frames))
        wait = max(0.0, float(timeout_s))

        # 先把已有桥接缓冲切完
        while len(out) < max_frames:
            frame = self._pop_complete_bridge_frame()
            if frame is None:
                break
            out.append(frame)

        if out:
            # 已有缓存命中时，先非阻塞吞内存残留；若仍不足且可能有 USB 积压，
            # 再用短超时软抽干（WinUSB 禁止 timeout=0，空读最多一次 DRAIN）。
            self._soft_drain_to_bridge(max_packets=max_frames, hit_limit=False)
            while len(out) < max_frames:
                frame = self._pop_complete_bridge_frame()
                if frame is None:
                    break
                out.append(frame)
            return out

        # 零等待非阻塞：只消化内存缓冲，绝不调用 WinUSB 阻塞
        if wait <= 0:
            self._poll_memory_only(max_packets=max_frames)
            while len(out) < max_frames:
                frame = self._pop_complete_bridge_frame()
                if frame is None:
                    break
                out.append(frame)
            return out

        # 阻塞等首帧
        first_ms = max(1, int(wait * 1000))
        n = self.poll_to_bridge_buf(timeout_ms=first_ms, max_packets=max_frames)
        if n <= 0 and wait > 0:
            # poll 可能因非桥接噪声失败；再试一次整帧路径
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline and not out:
                parsed = self._recv_one_frame(
                    timeout_ms=max(1, int((deadline - time.monotonic()) * 1000))
                )
                if parsed is None:
                    break
                self._rx_buf.extend(
                    self._frame_to_bridge_bytes(
                        parsed["can_id"],
                        parsed["data"],
                        brs=bool(parsed["brs"]),
                    )
                )
                frame = self._pop_complete_bridge_frame()
                if frame is not None:
                    out.append(frame)

        # 抽干剩余：首轮打满 max_packets 时 USB 侧可能还有积压
        if out or n > 0:
            self._soft_drain_to_bridge(max_packets=max_frames, hit_limit=(n >= max_frames))
        while len(out) < max_frames:
            frame = self._pop_complete_bridge_frame()
            if frame is None:
                break
            out.append(frame)
        return out

    def _pop_complete_bridge_frame(self) -> bytes | None:
        buf = self._rx_buf
        while True:
            if not buf:
                return None
            # 跳过非帧头噪声
            while buf and buf[0] not in (_BRIDGE_HEADER, _BRIDGE_HEADER_BRS):
                del buf[0]
            if len(buf) < 6:
                return None
            dlc = int(buf[5])
            if dlc < 1 or dlc > 64:
                del buf[0]
                continue
            need = 6 + dlc
            if len(buf) < need:
                return None
            frame = bytes(buf[:need])
            del buf[:need]
            return frame

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # ── internal ──────────────────────────────────────────────

    def _apply_env_overrides(self) -> None:
        def _get_int(name: str) -> int | None:
            v = os.environ.get(name, "").strip()
            if not v:
                return None
            try:
                return int(v, 0)
            except Exception:
                return None

        di = _get_int("ZEROTH_USB2CAN_DEVICE_INDEX")
        if di is not None:
            self.device_index = int(di)
        ch = _get_int("ZEROTH_USB2CAN_CHANNEL")
        if ch is not None:
            self.channel = int(ch)
        ab = _get_int("ZEROTH_USB2CAN_ABIT_BAUD")
        if ab is not None:
            self.abit_baud = int(ab)
        db = _get_int("ZEROTH_USB2CAN_DBIT_BAUD")
        if db is not None:
            self.dbit_baud = int(db)
        sn = os.environ.get("ZEROTH_USB2CAN_SERIAL", "").strip()
        if sn:
            self.serial_number = sn
        ti = _get_int("ZEROTH_USB2CAN_TX_INTERVAL_US")
        if ti is not None:
            self.tx_interval_us = max(0, int(ti))

    @staticmethod
    def _read_serial(dev) -> str:
        try:
            import usb.util

            if getattr(dev, "iSerialNumber", None):
                return usb.util.get_string(dev, dev.iSerialNumber) or ""
        except Exception:
            pass
        return ""

    @staticmethod
    def _usb_hint(msg: str) -> str:
        lower = msg.lower()
        if any(
            s in lower
            for s in (
                "entity not found",
                "access denied",
                "insufficient permissions",
                "not found",
            )
        ):
            return (
                msg
                + "\n\nWindows 常见原因:\n"
                "1) 关闭占用该设备的其它上位机 / Zadig / USBTreeView\n"
                "2) 结束多余的 python.exe / pythonw.exe\n"
                "3) 拔插 USB 后重试\n"
                "4) 确认已安装 WinUSB（可用 Zadig 绑定）且 pip install libusb-package"
            )
        return msg

    def _claim_interface(self) -> None:
        if self._dev is None:
            raise RuntimeError("Device not opened")
        import usb.core
        import usb.util

        try:
            cfg = self._dev.get_active_configuration()
        except usb.core.USBError:
            self._dev.set_configuration()
            cfg = self._dev.get_active_configuration()

        intf = None
        intf_num = 0
        try:
            intf = cfg[(0, 0)]
            intf_num = int(intf.bInterfaceNumber)
        except Exception:
            intf_num = 0
        self._intf_num = intf_num

        try:
            if self._dev.is_kernel_driver_active(intf_num):
                self._dev.detach_kernel_driver(intf_num)
        except (NotImplementedError, usb.core.USBError):
            pass

        try:
            usb.util.claim_interface(self._dev, intf_num)
        except usb.core.USBError as exc:
            serial = self._open_serial
            try:
                usb.util.dispose_resources(self._dev)
            except Exception:
                pass
            try:
                self._dev.reset()
            except Exception:
                pass
            self._dev = self._refind_device(serial)
            try:
                cfg = self._dev.get_active_configuration()
            except usb.core.USBError:
                self._dev.set_configuration()
                cfg = self._dev.get_active_configuration()
            try:
                intf = cfg[(0, 0)]
                intf_num = int(intf.bInterfaceNumber)
            except Exception:
                intf_num = 0
                intf = None
            self._intf_num = intf_num
            try:
                usb.util.claim_interface(self._dev, intf_num)
            except usb.core.USBError as exc2:
                raise RuntimeError(self._usb_hint(str(exc2))) from exc2
            _ = exc

        if intf is not None:
            self._cache_endpoints(intf)

    def _refind_device(self, serial: str | None):
        import usb.core
        import usb.util

        for _ in range(20):
            for dev in list(
                usb.core.find(
                    find_all=True,
                    backend=self._backend or _get_usb_backend(),
                    idVendor=GS_USB_VID,
                    idProduct=GS_USB_PID,
                )
            ):
                sn = self._read_serial(dev)
                if serial and sn and sn != serial:
                    try:
                        usb.util.dispose_resources(dev)
                    except Exception:
                        pass
                    continue
                return dev
            time.sleep(0.05)
        if serial:
            raise RuntimeError(f"Device serial '{serial}' not found after re-enumerate")
        raise RuntimeError("Device not found after re-enumerate")

    def _cache_endpoints(self, intf) -> None:
        import usb.util

        ep_out = usb.util.find_descriptor(
            intf,
            custom_match=lambda e: usb.util.endpoint_direction(e.bEndpointAddress)
            == usb.util.ENDPOINT_OUT,
        )
        ep_in = usb.util.find_descriptor(
            intf,
            custom_match=lambda e: usb.util.endpoint_direction(e.bEndpointAddress)
            == usb.util.ENDPOINT_IN,
        )
        if ep_out is not None:
            self._ep_out = int(ep_out.bEndpointAddress)
        if ep_in is not None:
            self._ep_in = int(ep_in.bEndpointAddress)

    def _send_host_format(self) -> None:
        if self._dev is None:
            raise RuntimeError("Device not opened")
        self._dev.ctrl_transfer(
            CTRL_OUT, BREQ_HOST_FORMAT, 0, 0, struct.pack("<I", 0x0000BEEF)
        )

    def _configure_and_start_channel(self) -> None:
        if self._dev is None:
            raise RuntimeError("Device not opened")
        import usb.core

        channel = self.channel
        try:
            # 先 RESET 再写时序：固件在 started 状态下会忽略 BITTIMING，
            # 导致沿用上一次（可能是别的上位机设的）采样点。
            self._dev.ctrl_transfer(
                CTRL_OUT, BREQ_MODE, 0, channel, _pack_mode(GS_CAN_MODE_RESET, 0)
            )
            self._dev.ctrl_transfer(
                CTRL_OUT, BREQ_BITTIMING, 0, channel, _timing_for_nominal(self.abit_baud)
            )
            flags = GS_CAN_MODE_HW_TIMESTAMP
            if self.loopback:
                flags |= GS_CAN_MODE_LOOP_BACK
            if self.fd:
                flags |= GS_CAN_MODE_FD
                # FD 开启时始终下发 data timing，供每帧可选 BRS（对齐 N32 host）
                db = self.dbit_baud if self.brs else self.abit_baud
                self._dev.ctrl_transfer(
                    CTRL_OUT, BREQ_DATA_BITTIMING, 0, channel, _timing_for_data(db)
                )
            self._dev.ctrl_transfer(
                CTRL_OUT,
                BREQ_MODE,
                0,
                channel,
                _pack_mode(GS_CAN_MODE_START, flags),
            )
            # START 后再设 TX 间隔：与 sweep_gui 一致，避免旧固件在未启动时
            # 处理 0x25 失败阻塞通道拉起。
            try:
                self.set_tx_interval_us(self.tx_interval_us, channel=channel)
            except RuntimeError:
                pass
        except usb.core.USBError as exc:
            raise RuntimeError(self._usb_hint(str(exc))) from exc

    def set_tx_interval_us(self, interval_us: int, channel: int | None = None) -> None:
        """固件帧间最小间隔（µs），对齐 N32 ``BREQ_SET_TX_INTERVAL=0x25``。"""
        if self._dev is None:
            raise RuntimeError("Device not opened")
        ch = self.channel if channel is None else int(channel)
        us = max(0, int(interval_us))
        self.tx_interval_us = us
        payload = struct.pack("<I", us)
        try:
            self._dev.ctrl_transfer(
                CTRL_OUT, BREQ_SET_TX_INTERVAL, 0, ch, payload
            )
            print(f"[usb2can] TX interval = {us} us (ch={ch})")
        except Exception:
            # 旧固件可能无此请求；忽略，沿用固件默认 10µs
            print(f"[usb2can] WARN: SET_TX_INTERVAL({us}) 失败，沿用固件默认")

    def get_can_stats(self, channel: int | None = None) -> dict[str, Any]:
        """读取固件侧丢帧 / 错误计数（与 sweep_gui 的 breq 0x24 一致）。

        诊断 Stream60 少帧必看：``dlec``/``rec`` 非零说明数据段位定时不匹配，
        ``rx_fifo_lost``/``host_q_drops`` 非零说明主机读得不够快。
        """
        if self._dev is None:
            raise RuntimeError("Device not opened")
        ch = self.channel if channel is None else int(channel)
        raw = bytes(self._dev.ctrl_transfer(CTRL_IN, BREQ_GET_CAN_STATS, 0, ch, 28))
        if len(raw) < 25:
            raise RuntimeError(f"CAN stats response too short: {len(raw)}")
        host_drops, tx_drops, rx_lost, bus_off, recover = struct.unpack_from("<IIIII", raw, 0)
        flags = raw[24]
        return {
            "host_q_drops": int(host_drops),
            "tx_q_drops": int(tx_drops),
            "rx_fifo_lost": int(rx_lost),
            "bus_off_count": int(bus_off),
            "recover_count": int(recover),
            "tec": int(raw[20]),
            "rec": int(raw[21] & 0x7F),
            "lec": int(raw[22] & 0x07),
            "dlec": int(raw[23] & 0x07),
            "bus_off": bool(flags & 1),
            "error_passive": bool(flags & 2),
            "error_warning": bool(flags & 4),
        }

    def _stop_channel(self) -> None:
        if self._dev is None:
            return
        try:
            self._dev.ctrl_transfer(
                CTRL_OUT,
                BREQ_MODE,
                0,
                self.channel,
                _pack_mode(GS_CAN_MODE_RESET, 0),
            )
        except Exception:
            pass

    def _send_one(self, can_id: int, payload: bytes, *, brs: bool) -> None:
        if self._dev is None:
            raise RuntimeError("Device not opened")
        import usb.core

        packets = pack_gsusb_packets(
            can_id,
            payload,
            channel=self.channel,
            fd=self.fd,
            brs=brs and self.fd,
            extended=self.is_extended or (can_id > 0x7FF),
        )
        try:
            for pkt in packets:
                self._dev.write(self._ep_out, pkt, self.write_timeout_ms)
        except usb.core.USBError as exc:
            raise RuntimeError(self._usb_hint(str(exc))) from exc

    def _try_parse_one_from_stream(self) -> dict[str, Any] | None:
        """仅从 ``_rx_raw_stream`` 解析完整 gs_usb 帧，不访问 USB。

        仅用于短帧或已被拼成连续缓冲的数据；DLC>52 主路径走续包组装。
        """
        while len(self._rx_raw_stream) >= GS_USB_FRAME_HDR_SIZE:
            _echo, _cid, dlc, frame_ch, flags, _rsv = struct.unpack_from(
                "<IIBBBB", self._rx_raw_stream, 0
            )
            data_len = int(dlc)
            if data_len > GS_USB_MAX_DATA_LEN:
                data_len = GS_USB_MAX_DATA_LEN
            # 长帧若只有首包残段，留给 _recv_one_frame 续包逻辑
            if data_len > GS_USB_FIRST_DATA_MAX:
                first_need = GS_USB_FRAME_HDR_SIZE + GS_USB_FIRST_DATA_MAX
                if len(self._rx_raw_stream) < first_need:
                    return None
                frame_sz = GS_USB_FRAME_HDR_SIZE + data_len
                if len(self._rx_raw_stream) < frame_sz:
                    return None
                consume_sz = frame_sz
            else:
                exact_sz = GS_USB_FRAME_HDR_SIZE + data_len
                if data_len <= 8 and not (int(flags) & GS_CAN_FLAG_FD):
                    # Classic：标准 gs_usb 填到 20B
                    if len(self._rx_raw_stream) < GS_USB_FRAME_SIZE_CLASSIC:
                        return None
                    consume_sz = GS_USB_FRAME_SIZE_CLASSIC
                else:
                    # FD（含短帧）：与新固件 OUT / stream_tx 一致，精确 12+dlc。
                    # Device→host 短帧通常走 _recv_one_frame 单包截断，不依赖此处吃 pad。
                    if len(self._rx_raw_stream) < exact_sz:
                        return None
                    consume_sz = exact_sz
            frame_bytes = bytes(self._rx_raw_stream[: GS_USB_FRAME_HDR_SIZE + data_len])
            del self._rx_raw_stream[:consume_sz]
            parsed = unpack_gsusb_frame(frame_bytes, expect_dlc=data_len)
            if parsed is not None:
                if self.filter_channel and self.channel is not None and self.channel >= 0:
                    if int(parsed.get("channel", 0)) != self.channel:
                        continue
                return parsed
        return None

    def _recv_raw(self, *, timeout_ms: int) -> bytes | None:
        if self._dev is None:
            return None
        import usb.core

        # Windows/WinUSB：timeout=0 可能变为无限阻塞，禁止传入 0
        # 与 sweep_gui 一致：按 USB FS 包长 64B 读取（DLC>52 时靠续包拼）
        to = max(1, int(timeout_ms))
        try:
            return bytes(self._dev.read(self._ep_in, GS_USB_FS_PACKET_SIZE, to))
        except usb.core.USBError as exc:
            msg = str(exc).lower()
            errno = getattr(exc, "errno", None)
            if errno in (110, 10060) or "timed out" in msg or "timeout" in msg:
                return None
            if exc.args and exc.args[0] in (110, 10060):
                return None
            raise RuntimeError(self._usb_hint(str(exc))) from exc

    def _finish_rx_asm(self, *, timeout_ms: int) -> dict[str, Any] | None:
        """完成 DLC>52 续包组装；续包至少等待 ``GS_USB_CONT_TIMEOUT_MS``。"""
        if self._rx_asm is None:
            return None
        if int(timeout_ms) <= 0:
            # 非阻塞：缓冲不够则保留状态，下次再拼
            if self._rx_asm_need > 0:
                return None
            data_len = len(self._rx_asm) - GS_USB_FRAME_HDR_SIZE
            frame = unpack_gsusb_frame(bytes(self._rx_asm), expect_dlc=data_len)
            self._rx_asm = None
            self._rx_asm_need = 0
            if frame is not None and self.filter_channel and self.channel is not None and self.channel >= 0:
                if int(frame.get("channel", 0)) != self.channel:
                    return None
            return frame
        wait_ms = max(GS_USB_CONT_TIMEOUT_MS, int(timeout_ms))
        deadline = time.monotonic() + wait_ms / 1000.0
        while self._rx_asm_need > 0 and time.monotonic() <= deadline:
            remain_ms = max(1, int((deadline - time.monotonic()) * 1000))
            raw = self._recv_raw(timeout_ms=remain_ms)
            if raw is None:
                break
            take = min(self._rx_asm_need, len(raw))
            self._rx_asm.extend(raw[:take])
            self._rx_asm_need -= take
            if len(raw) > take:
                # 与 sweep_gui 一致：续包内多余字节视为 padding，丢弃。
                # 写回 _rx_raw_stream 会把 padding 当成下一帧头，导致失步丢帧。
                pass
        if self._rx_asm_need > 0:
            return None
        data_len = len(self._rx_asm) - GS_USB_FRAME_HDR_SIZE
        frame = unpack_gsusb_frame(bytes(self._rx_asm), expect_dlc=data_len)
        self._rx_asm = None
        self._rx_asm_need = 0
        if frame is not None and self.filter_channel and self.channel is not None and self.channel >= 0:
            if int(frame.get("channel", 0)) != self.channel:
                return None
        return frame

    def read_can_frame(
        self, timeout_ms: int = 5, *, filter_channel: bool | None = None
    ) -> dict[str, Any] | None:
        """与 ``host/sweep_gui`` 的 ``SweepControl.read_can_frame`` 对齐。

        Stream60（1ms/DLC=64）必须走这条紧路径：每次 Bulk IN 64B，长帧靠续包拼，
        续包多余字节直接丢弃。不要经 ``_rx_raw_stream`` 组装。
        """
        if self._dev is None:
            raise RuntimeError("Device not opened")

        do_filter = self.filter_channel if filter_channel is None else bool(filter_channel)
        deadline = time.monotonic() + max(1, int(timeout_ms)) / 1000.0

        while True:
            # 若上次半包残留，优先补完，避免与本路径交错
            if self._rx_asm is not None:
                parsed = self._finish_rx_asm(timeout_ms=timeout_ms)
                if parsed is not None:
                    if do_filter and self.channel is not None and self.channel >= 0:
                        if int(parsed.get("channel", 0)) != self.channel:
                            if time.monotonic() < deadline:
                                continue
                            return None
                    return parsed

            remain_ms = max(1, int((deadline - time.monotonic()) * 1000))
            raw = self._recv_raw(timeout_ms=remain_ms)
            if raw is None or len(raw) < GS_USB_FRAME_HDR_SIZE:
                return None

            echo_id, can_id_raw, dlc, channel, flags, _rsv = struct.unpack_from(
                "<IIBBBB", raw, 0
            )
            data_len = min(int(dlc), GS_USB_MAX_DATA_LEN)
            payload = bytearray(raw[GS_USB_FRAME_HDR_SIZE:])

            if data_len <= 8:
                payload = payload[:data_len]
            else:
                cont_to = max(1, int(timeout_ms) if int(timeout_ms) > 0 else 50)
                while len(payload) < data_len:
                    more = self._recv_raw(timeout_ms=cont_to)
                    if more is None:
                        break
                    payload.extend(more)
                payload = payload[:data_len]

            arb = can_id_raw & (
                CAN_EFF_MASK if (can_id_raw & CAN_EFF_FLAG) else CAN_SFF_MASK
            )
            frame = {
                "echo_id": int(echo_id),
                "can_id": int(arb),
                "extended": bool(can_id_raw & CAN_EFF_FLAG),
                "rtr": bool(can_id_raw & CAN_RTR_FLAG),
                "dlc": len(payload),
                "channel": int(channel),
                "fd": bool(flags & GS_CAN_FLAG_FD) or len(payload) > 8,
                "brs": bool(flags & GS_CAN_FLAG_BRS),
                "data": bytes(payload),
            }
            if do_filter and self.channel is not None and self.channel >= 0:
                if int(channel) != self.channel:
                    if time.monotonic() < deadline:
                        continue
                    return None
            return frame

    def _recv_one_frame(self, *, timeout_ms: int) -> dict[str, Any] | None:
        """读完整一帧；DLC>52 时按固件约定读续包纯 data（与 sweep_gui 一致）。"""
        # 先消化已缓冲的完整帧
        parsed = self._try_parse_one_from_stream()
        if parsed is not None:
            return parsed

        # 续包组装状态：首包头 + 已收 data，还缺 cont 字节
        if self._rx_asm is not None:
            if int(timeout_ms) <= 0:
                # 非阻塞：有多少拼多少，拼不齐就下次再来，绝不 USB 傻等
                return self._finish_rx_asm(timeout_ms=0)
            parsed = self._finish_rx_asm(timeout_ms=timeout_ms)
            if parsed is not None:
                return parsed

        # timeout<=0：真正非阻塞——只返回缓冲，禁止 WinUSB 读（1ms 在 Windows 常变 ~15ms）
        if int(timeout_ms) <= 0:
            return None

        wait_ms = max(1, int(timeout_ms))
        deadline = time.monotonic() + wait_ms / 1000.0

        while time.monotonic() <= deadline:
            raw = self._recv_raw(timeout_ms=max(1, int((deadline - time.monotonic()) * 1000)))
            if raw is None:
                return None
            if len(raw) < GS_USB_FRAME_HDR_SIZE:
                continue

            echo_id, can_id_raw, dlc, channel, flags, _rsv = struct.unpack_from("<IIBBBB", raw, 0)
            data_len = min(int(dlc), GS_USB_MAX_DATA_LEN)
            payload = bytearray(raw[GS_USB_FRAME_HDR_SIZE:])

            if data_len <= GS_USB_FIRST_DATA_MAX:
                # 经典/短 FD：一包内应含全部 data（经典常 pad 到 8）
                if len(payload) < data_len and data_len <= 8:
                    self._rx_raw_stream.extend(raw)
                    parsed = self._try_parse_one_from_stream()
                    if parsed is not None:
                        return parsed
                    continue
                payload = payload[:data_len]
                if self.filter_channel and self.channel is not None and self.channel >= 0:
                    if int(channel) != self.channel:
                        continue
                frame_bytes = (
                    struct.pack(
                        "<IIBBBB",
                        echo_id,
                        can_id_raw,
                        data_len & 0xFF,
                        channel & 0xFF,
                        flags & 0xFF,
                        0,
                    )
                    + bytes(payload)
                )
                return unpack_gsusb_frame(frame_bytes, expect_dlc=data_len)

            # DLC>52：首包最多 52B data，其余靠续包纯 data（与 sweep_gui 一致）
            first_data = min(len(payload), GS_USB_FIRST_DATA_MAX)
            assembled = bytearray(
                struct.pack(
                    "<IIBBBB",
                    echo_id,
                    can_id_raw,
                    data_len & 0xFF,
                    channel & 0xFF,
                    flags & 0xFF,
                    0,
                )
            )
            assembled.extend(payload[:first_data])
            need = data_len - first_data
            if len(payload) > first_data and need > 0:
                extra = payload[first_data : first_data + need]
                assembled.extend(extra)
                need -= len(extra)

            if need <= 0:
                if self.filter_channel and self.channel is not None and self.channel >= 0:
                    if int(channel) != self.channel:
                        continue
                return unpack_gsusb_frame(bytes(assembled), expect_dlc=data_len)

            self._rx_asm = assembled
            self._rx_asm_need = need
            # 续包必须给足时间；不可沿用 drain 的 0/1ms，否则每轮只能拼出约 1 帧
            parsed = self._finish_rx_asm(timeout_ms=GS_USB_CONT_TIMEOUT_MS)
            if parsed is not None:
                return parsed
        return None

    def poll_to_bridge_buf(self, *, timeout_ms: int = 1, max_packets: int = 32) -> int:
        """把 USB 包灌进桥接缓冲；返回灌入的 CAN 帧数。

        ``timeout_ms <= 0``：兼容历史语义——先吞内存，再以
        ``GS_USB_DRAIN_TIMEOUT_MS``（1ms）短抽 USB。WinUSB 禁止真正的
        timeout=0；piperTest / 控制环常用 ``poll_timeout_s=0`` 依赖此短抽干。
        仅消化内存请用 ``_poll_memory_only``。
        """
        n = 0
        first_ms = max(0, int(timeout_ms))
        limit = max(1, int(max_packets))

        for i in range(limit):
            # 每轮先尝试内存（stream / 半包），避免有缓冲时还去 USB 傻等
            parsed = self._recv_one_frame(timeout_ms=0)
            if parsed is None:
                if i == 0:
                    to = first_ms if first_ms > 0 else GS_USB_DRAIN_TIMEOUT_MS
                elif self._rx_asm is not None:
                    to = GS_USB_CONT_TIMEOUT_MS
                else:
                    to = GS_USB_DRAIN_TIMEOUT_MS
                parsed = self._recv_one_frame(timeout_ms=to)
                if parsed is None:
                    # 半帧再给一次续包机会
                    if self._rx_asm is not None:
                        parsed = self._recv_one_frame(timeout_ms=GS_USB_CONT_TIMEOUT_MS)
                    if parsed is None:
                        break
            self._rx_buf.extend(
                self._frame_to_bridge_bytes(
                    parsed["can_id"],
                    parsed["data"],
                    brs=bool(parsed["brs"]),
                )
            )
            n += 1
        return n

    def _poll_memory_only(self, *, max_packets: int = 32) -> int:
        """只消化 ``_rx_raw_stream`` / 半包状态，绝不发起 WinUSB 读。"""
        n = 0
        limit = max(1, int(max_packets))
        for _ in range(limit):
            parsed = self._recv_one_frame(timeout_ms=0)
            if parsed is None:
                break
            self._rx_buf.extend(
                self._frame_to_bridge_bytes(
                    parsed["can_id"],
                    parsed["data"],
                    brs=bool(parsed["brs"]),
                )
            )
            n += 1
        return n

    def _soft_drain_to_bridge(
        self, *, max_packets: int = 32, hit_limit: bool = True
    ) -> int:
        """缓存命中时只吞内存；首轮打满 max_packets 时短超时继续抽 USB。"""
        if not hit_limit:
            return self._poll_memory_only(max_packets=max_packets)
        return self.poll_to_bridge_buf(
            timeout_ms=GS_USB_DRAIN_TIMEOUT_MS, max_packets=max_packets
        )

    @staticmethod
    def _frame_to_bridge_bytes(can_id: int, data: bytes, *, brs: bool) -> bytes:
        dlc = len(data)
        header = _BRIDGE_HEADER_BRS if brs else _BRIDGE_HEADER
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


# 别名，便于与 canfdAnalyzer 风格一致
Usb2CanAnalyzer = Usb2CanGsUsb

# 新品牌名：ZerothCan == N32 USB2CAN
ZerothCanGsUsb = Usb2CanGsUsb
ZerothCanDevice = Usb2CanGsUsb

__all__ = [
    "CAN_CHANNELS",
    "CAN_CHANNEL_0",
    "CAN_CHANNEL_1",
    "CAN_CHANNEL_CAN1",
    "CAN_CHANNEL_CAN2",
    "CAN_CHANNEL_NAMES",
    "GS_USB_PID",
    "GS_USB_VID",
    "Usb2CanAnalyzer",
    "Usb2CanGsUsb",
    "ZerothCanDevice",
    "ZerothCanGsUsb",
    "list_usb2can_devices",
    "pack_gsusb_packets",
    "unpack_gsusb_frame",
]

