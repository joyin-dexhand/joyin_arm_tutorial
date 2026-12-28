"""Stream60 串口采集：经 CAN-FD 桥接器接收周期回传帧并解析为 CSV 列。"""
from __future__ import annotations

import os
import queue
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .zerth_canfd_protocol import ZerthCanFdProtocol, is_chirp_running_mode

try:
    import serial
    from serial.tools import list_ports as _list_ports
except ImportError:
    serial = None  # type: ignore[assignment]
    _list_ports = None  # type: ignore[assignment]

from ctypes import (
    Structure,
    Union,
    WinDLL,
    byref,
    get_last_error,
    c_long,
    c_ubyte,
    c_uint,
    c_ulong,
    c_ulonglong,
    c_ushort,
    c_void_p,
    sizeof,
)
from pathlib import Path


@dataclass
class Stream60AcquireConfig:
    motor_id: int
    running_mode: int
    feedback_period_ms: int
    upload_data_select: int
    sample_rate_hz: float
    duration_s: float
    chirp_enabled: bool = True
    chirp_amplitude: int = 10
    chirp_time_s: int = 8
    chirp_start_exp: int = 3
    chirp_end_exp: int = 10
    chirp_host_generate: bool = True
    chirp_kind: int = 1
    chirp_peak_current_mA: int = 0
    chirp_pwm_cnt_max: int = 32767
    # False：只靠 mode_select(0x?1) 带 amp/time/freq 启动扫频，不再发 0x?2
    send_chirp_start_cmd: bool = False
    brs_enabled: bool = True
    feedback_dlc: int = 64
    setup_delay_s: float = 0.12
    chirp_delay_s: float = 0.05


def list_serial_ports() -> list[str]:
    if _list_ports is None:
        return []
    return [p.device for p in _list_ports.comports()]


def _read_canfd_frame_bytewise(ser, timeout_s: float = 0.2) -> Optional[bytes]:
    """串口 / ControlCANFD 等无整帧 API 时的字节流拼帧。"""
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        remain = max(0.001, deadline - time.monotonic())
        b = _read_exact(ser, 1, remain)
        if not b:
            continue
        if not ZerthCanFdProtocol._valid_header(b[0]):
            continue
        remain = max(0.001, deadline - time.monotonic())
        rest = _read_exact(ser, 5, remain)
        if len(rest) < 5:
            continue
        dlc = rest[4]
        if dlc < 1 or dlc > 64:
            continue
        remain = max(0.001, deadline - time.monotonic())
        payload = _read_exact(ser, int(dlc), remain)
        if len(payload) < dlc:
            continue
        return b + rest + payload
    return None


def _read_canfd_frames(ser, timeout_s: float = 0.05, *, max_frames: int = 64) -> list[bytes]:
    """读取一批桥接帧；优先设备批量接口。"""
    read_frames = getattr(ser, "read_bridge_frames", None)
    if callable(read_frames):
        try:
            return list(read_frames(timeout_s=float(timeout_s), max_frames=int(max_frames)) or [])
        except TypeError:
            return list(read_frames(float(timeout_s)) or [])

    # 无批量接口时：字节流逐帧读取（禁止再回调 _read_canfd_frame，否则会递归）
    out: list[bytes] = []
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while len(out) < max(1, int(max_frames)):
        remain = deadline - time.monotonic()
        if remain <= 0 and out:
            break
        fr = _read_canfd_frame_bytewise(ser, timeout_s=max(0.001, remain if remain > 0 else float(timeout_s)))
        if fr is None:
            break
        out.append(fr)
        # 首帧之后改为尽量抽干，不再长时间阻塞
        deadline = time.monotonic()
    return out


def _read_canfd_frame(ser, timeout_s: float = 0.2) -> Optional[bytes]:
    """从串口/ZerothCan 同步读取一帧 CAN-FD 桥接帧（0x80 / 0xC0）。

    优先走设备的 ``read_bridge_frame``（原子整帧），避免 ``read(1)+read(n)``
    在 USB 拥塞时半包返回导致失步，进而 Stream60 全部解析失败。
    """
    read_frame = getattr(ser, "read_bridge_frame", None)
    if callable(read_frame):
        try:
            return read_frame(timeout_s=float(timeout_s))
        except TypeError:
            return read_frame(float(timeout_s))
    return _read_canfd_frame_bytewise(ser, timeout_s=timeout_s)


def _read_exact(ser, size: int, timeout_s: float) -> bytes:
    """在超时内尽量读满 size 字节；不足则返回已读部分。"""
    if size <= 0:
        return b""
    out = bytearray()
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while len(out) < size and time.monotonic() < deadline:
        remain = max(0.0, deadline - time.monotonic())
        chunk = ser.read(size - len(out), timeout=remain) if _supports_read_timeout(ser) else ser.read(size - len(out))
        if not chunk:
            if remain <= 0:
                break
            continue
        out.extend(chunk)
    return bytes(out)


def _supports_read_timeout(ser) -> bool:
    try:
        import inspect

        return "timeout" in inspect.signature(ser.read).parameters
    except Exception:
        return False


def _send_stream60_setup(
    ser,
    cfg: Stream60AcquireConfig,
    *,
    on_tx: Callable[[str, bytes], None] | None = None,
    soft_flush: bool = True,
) -> None:
    if not is_chirp_running_mode(cfg.running_mode):
        raise ValueError(
            f"running_mode 0x{cfg.running_mode:X} 不是 Chirp 模式 "
            "(需 0x10/0x11/0x12)"
        )
    # 仅清软件缓冲；禁止在此 USB drain（Stream60 开始后无人读会溢包，
    # 且与 RX 泵并发 drain 会抢包）。完整 USB flush 仅在复位后、开泵前做一次。
    if soft_flush:
        for attr in ("_rx_buf", "_rx_raw_stream"):
            buf = getattr(ser, attr, None)
            if isinstance(buf, (bytearray, list)):
                buf.clear()
        if hasattr(ser, "_rx_asm"):
            ser._rx_asm = None
            ser._rx_asm_need = 0

    # 扫频参数编入 mode_select byte 5/6/7（固件 Chirp_ConfigureFromModeSelect）。
    # 进入 Chirp 模式并带上 amp/time/freq 后即可启动扫频，默认不再另发 0x?2。
    if cfg.chirp_enabled:
        _f_start = int(cfg.chirp_start_exp) & 0x0F
        _f_end = int(cfg.chirp_end_exp) & 0x0F
        chirp_reserved = (
            int(cfg.chirp_amplitude) & 0xFF,        # byte 5: amp_u8
            int(cfg.chirp_time_s) & 0xFF,            # byte 6: sweep_time_s
            (_f_end << 4) | (_f_start & 0x0F),       # byte 7: freq_pack
        )
    else:
        chirp_reserved = (0, 0, 0)

    mode_select = ZerthCanFdProtocol.build_mode_select(
        cfg.motor_id,
        selected_mode=int(cfg.running_mode),
        feedback_dlc=int(cfg.feedback_dlc),
        bitrate_switch=int(cfg.brs_enabled),
        feedback_period_ms=int(cfg.feedback_period_ms),
        upload_data_select=int(cfg.upload_data_select),
        reserved=chirp_reserved,
        variant_dlc=8,
    )
    if on_tx is not None:
        on_tx("mode_select", mode_select)
    ser.write(mode_select)
    ser.flush()
    # 短等待即可；RX 泵必须已在运行，不能再出现「无人读 USB」窗口
    time.sleep(min(0.05, max(0.0, float(cfg.setup_delay_s))))

    # 仅当显式要求时才发 0x?2 Chirp 启动帧（与 mode_select 参数重复，多数固件不需要）
    if cfg.chirp_enabled and bool(getattr(cfg, "send_chirp_start_cmd", False)):
        chirp_cmd = ZerthCanFdProtocol.build_chirp_cmd(
            cfg.motor_id,
            int(cfg.running_mode),
            amplitude=int(cfg.chirp_amplitude),
            sweep_time_s=int(cfg.chirp_time_s),
            f_start_exp=int(cfg.chirp_start_exp),
            f_end_exp=int(cfg.chirp_end_exp),
            peak_current_mA=int(cfg.chirp_peak_current_mA),
            pwm_cnt_max=int(cfg.chirp_pwm_cnt_max),
        )
        if on_tx is not None:
            on_tx("chirp_cmd", chirp_cmd)
        ser.write(chirp_cmd)
        ser.flush()
        time.sleep(min(0.05, max(0.0, float(cfg.chirp_delay_s))))


def acquire_stream60(
    ser,
    cfg: Stream60AcquireConfig,
    *,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int], None] | None = None,
    on_tx: Callable[[str, bytes], None] | None = None,
    batch_size: int = 0,
    on_batch: Callable[[dict], None] | None = None,
) -> dict[str, np.ndarray]:
    """
    配置下位机 Stream60 回传并采集 Ch_A/B/C，按 sample_rate_hz 生成 Time_s。

    当 *batch_size* > 0 且提供了 *on_batch* 回调时，每积攒 batch_size 个样本
    就调用一次 ``on_batch({"Time_s": ..., "SampleIndex": ..., "Ch_A": ..., ...})``,
    实现流式分批处理，避免大数据量时内存暴涨。返回的 dict 仍包含全部数据。
    """
    # 目标点数 = 扫频时长 × 采样率。Stream60 每帧 DLC=64 携带多组样本(cnt=0..10)，
    # 解析后按「样本」累加；fs 是样本率，不是帧率。例：6s×5000Hz → 30000 点。
    duration_s = max(0.1, float(cfg.duration_s))
    fs = float(cfg.sample_rate_hz)
    period_s = max(0.001, float(cfg.feedback_period_ms) / 1000.0)
    max_pts = max(1, int(duration_s * max(fs, 1.0)))
    ch_a: list[int] = []
    ch_b: list[int] = []
    ch_c: list[int] = []
    idle_loops = 0
    # 与修改前一致：允许较长空闲；批量读 timeout≈50ms 时约 400×50ms 才因空闲收尾
    max_idle = 400
    rx_frames = 0
    parse_fail = 0
    last_parse_err = ""
    samples_from_ok_frames = 0
    ok_frames = 0

    use_batch = batch_size > 0 and on_batch is not None
    _batch_a: list[int] = []
    _batch_b: list[int] = []
    _batch_c: list[int] = []
    _global_offset = 0

    # 壁钟超时在 mode_select 之后再起算（见下方）
    _last_progress_report = time.monotonic()
    dropped_frames = 0
    _deadline = 0.0

    def _flush_batch() -> None:
        nonlocal _batch_a, _batch_b, _batch_c, _global_offset
        if not _batch_a:
            return
        bn = len(_batch_a)
        t = (np.arange(bn, dtype=float) + _global_offset) / fs if fs > 0 else np.zeros(bn)
        on_batch({
            "Time_s": t,
            "SampleIndex": np.arange(bn, dtype=float) + _global_offset,
            "Ch_A": np.asarray(_batch_a, dtype=float),
            "Ch_B": np.asarray(_batch_b, dtype=float),
            "Ch_C": np.asarray(_batch_c, dtype=float),
        })
        _global_offset += bn
        _batch_a, _batch_b, _batch_c = [], [], []

    def _report_progress() -> None:
        nonlocal _last_progress_report
        if on_progress is None:
            return
        now = time.monotonic()
        if now - _last_progress_report < 0.1:
            return
        on_progress(len(ch_a))
        _last_progress_report = now

    # 关键：先开 RX（对齐 sweep_gui），再发 mode_select，避免无人读导致 USB 溢包
    use_rx_pump = callable(getattr(ser, "read_can_frame", None)) or callable(
        getattr(ser, "read_bridge_frames", None)
    )
    use_sweep_rx = callable(getattr(ser, "read_can_frame", None))
    rx_q: queue.Queue[bytes] = queue.Queue(maxsize=16384)
    stop_rx = threading.Event()
    rx_thread: threading.Thread | None = None
    to_bridge = getattr(ser, "_frame_to_bridge_bytes", None)

    def _rx_pump() -> None:
        nonlocal dropped_frames
        while not stop_rx.is_set():
            try:
                if use_sweep_rx:
                    fr = ser.read_can_frame(5)
                    if fr is None:
                        continue
                    if not callable(to_bridge):
                        continue
                    bridge = to_bridge(
                        int(fr["can_id"]),
                        bytes(fr["data"]),
                        brs=bool(fr.get("brs", False)),
                    )
                    frames = [bridge]
                else:
                    frames = _read_canfd_frames(ser, timeout_s=0.005, max_frames=512)
            except Exception:
                if stop_rx.is_set():
                    break
                time.sleep(0.001)
                continue
            if not frames:
                continue
            for bridge in frames:
                if stop_rx.is_set():
                    return
                try:
                    rx_q.put_nowait(bridge)
                except queue.Full:
                    try:
                        rx_q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        rx_q.put_nowait(bridge)
                    except queue.Full:
                        dropped_frames += 1

    # 开泵前允许一次 USB drain（此时尚未 mode_select，总线应较空）
    hard_reset = getattr(ser, "reset_input_buffer", None)
    if callable(hard_reset):
        try:
            hard_reset()
        except Exception:
            pass

    if use_rx_pump:
        rx_thread = threading.Thread(target=_rx_pump, name="stream60-rx", daemon=True)
        rx_thread.start()
        # 等泵进入读循环再发指令
        time.sleep(0.02)

    def _read_can_stats() -> dict | None:
        getter = getattr(ser, "get_can_stats", None)
        if not callable(getter):
            return None
        try:
            return dict(getter())
        except Exception:
            return None

    can_stats_before = _read_can_stats()
    can_stats_after: dict | None = None
    t_first_frame = 0.0
    t_last_frame = 0.0
    _t0 = time.monotonic()

    try:
        _send_stream60_setup(ser, cfg, on_tx=on_tx, soft_flush=True)
        # 从发出扫频后起算，避免开泵/setup 吃掉采集窗口
        _t0 = time.monotonic()
        _deadline = _t0 + duration_s + 5.0

        while len(ch_a) < max_pts:
            if should_stop is not None and should_stop():
                break
            if time.monotonic() > _deadline:
                break

            frames: list[bytes] = []
            if use_rx_pump:
                try:
                    frames.append(rx_q.get(timeout=0.05))
                except queue.Empty:
                    pass
                while len(frames) < 512:
                    try:
                        frames.append(rx_q.get_nowait())
                    except queue.Empty:
                        break
            else:
                frames = _read_canfd_frames(ser, timeout_s=0.05, max_frames=256)

            if not frames:
                idle_loops += 1
                if idle_loops >= max_idle and len(ch_a) > 0:
                    break
                _report_progress()
                continue
            idle_loops = 0
            t_last_frame = time.monotonic() - _t0
            if t_first_frame == 0.0:
                t_first_frame = t_last_frame
            for frame in frames:
                rx_frames += 1
                try:
                    parsed = ZerthCanFdProtocol.parse_stream60(frame, motor_id=cfg.motor_id)
                except ValueError as exc:
                    parse_fail += 1
                    last_parse_err = str(exc)
                    continue
                ok_frames += 1
                samples_from_ok_frames += int(parsed.count)
                for smp in parsed.samples:
                    ch_a.append(int(smp.a))
                    ch_b.append(int(smp.b))
                    ch_c.append(int(smp.c))
                    if use_batch:
                        _batch_a.append(int(smp.a))
                        _batch_b.append(int(smp.b))
                        _batch_c.append(int(smp.c))
                    if len(ch_a) >= max_pts:
                        break
                    if use_batch and len(_batch_a) >= batch_size:
                        _flush_batch()
                _report_progress()
                if len(ch_a) >= max_pts:
                    break
    finally:
        stop_rx.set()
        if rx_thread is not None:
            rx_thread.join(timeout=1.0)
        # RX 泵停下后再取，避免控制传输与 Bulk IN 并发
        can_stats_after = _read_can_stats()

    if use_batch:
        _flush_batch()

    if not ch_a:
        hint = (
            f"未收到可用的 Stream60 数据"
            f"（收到帧={rx_frames}, 解析失败={parse_fail}, motor_id={cfg.motor_id}, BRS={int(cfg.brs_enabled)}）"
        )
        if last_parse_err:
            hint += f"。最后解析错误: {last_parse_err}"
        hint += "。请确认：电机 ID、回传周期，且分析仪上能看到 can_id=0x?F / DLC=64 的周期反馈。"
        raise TimeoutError(hint)

    n = len(ch_a)
    # 时间轴按样本率：t = i / fs（与修改前一致；满采时末点 ≈ duration_s）
    time_s = (np.arange(n, dtype=float) / fs) if fs > 0 else np.zeros(n)
    avg_cnt = (samples_from_ok_frames / ok_frames) if ok_frames else 0.0
    rx_window = max(0.0, t_last_frame - t_first_frame)
    rx_fps = (rx_frames / rx_window) if rx_window > 0.01 else 0.0
    can_stats_delta: dict[str, int] = {}
    if isinstance(can_stats_before, dict) and isinstance(can_stats_after, dict):
        for key in ("host_q_drops", "tx_q_drops", "rx_fifo_lost", "bus_off_count", "recover_count"):
            can_stats_delta[key] = int(can_stats_after.get(key, 0)) - int(
                can_stats_before.get(key, 0)
            )
        for key in ("tec", "rec", "lec", "dlec"):
            can_stats_delta[key] = int(can_stats_after.get(key, 0))
    return {
        "Time_s": time_s,
        "SampleIndex": np.arange(n, dtype=float),
        "Ch_A": np.asarray(ch_a, dtype=float),
        "Ch_B": np.asarray(ch_b, dtype=float),
        "Ch_C": np.asarray(ch_c, dtype=float),
        "_stats": {
            "rx_frames": int(rx_frames),
            "ok_frames": int(ok_frames),
            "parse_fail": int(parse_fail),
            "samples_written": int(n),
            "samples_from_ok_frames": int(samples_from_ok_frames),
            "max_pts": int(max_pts),
            "avg_cnt_per_frame": float(avg_cnt),
            "hit_max_pts": bool(n >= max_pts),
            "duration_s": float(duration_s),
            "sample_rate_hz": float(fs),
            "target_frames_est": int(duration_s / period_s),
            "dropped_frames": int(dropped_frames),
            "first_frame_s": float(t_first_frame),
            "last_frame_s": float(t_last_frame),
            "rx_window_s": float(rx_window),
            "rx_fps": float(rx_fps),
            "can_stats": can_stats_delta,
            "last_parse_err": last_parse_err,
        },
    }


VCI_USBCAN2 = 41
STATUS_OK = 1
INVALID_DEVICE_HANDLE = 0
INVALID_CHANNEL_HANDLE = 0
TYPE_CAN = 0
TYPE_CANFD = 1


class _ZCAN_CHANNEL_CAN_INIT_CONFIG(Structure):
    _fields_ = [
        ("acc_code", c_uint),
        ("acc_mask", c_uint),
        ("reserved", c_uint),
        ("filter", c_ubyte),
        ("timing0", c_ubyte),
        ("timing1", c_ubyte),
        ("mode", c_ubyte),
    ]


class _ZCAN_CHANNEL_CANFD_INIT_CONFIG(Structure):
    _fields_ = [
        ("acc_code", c_uint),
        ("acc_mask", c_uint),
        ("abit_timing", c_uint),
        ("dbit_timing", c_uint),
        ("brp", c_uint),
        ("filter", c_ubyte),
        ("mode", c_ubyte),
        ("pad", c_ushort),
        ("reserved", c_uint),
    ]


class _ZCAN_CHANNEL_INIT_CONFIG(Union):
    _fields_ = [
        ("can", _ZCAN_CHANNEL_CAN_INIT_CONFIG),
        ("canfd", _ZCAN_CHANNEL_CANFD_INIT_CONFIG),
    ]


class ZCAN_CHANNEL_INIT_CONFIG(Structure):
    _fields_ = [("can_type", c_uint), ("config", _ZCAN_CHANNEL_INIT_CONFIG)]

				
class ZCAN_CAN_FRAME(Structure):
    _fields_ = [
        ("can_id", c_uint, 29),
        ("err", c_uint, 1),
        ("rtr", c_uint, 1),
        ("eff", c_uint, 1),
        ("can_dlc", c_ubyte),
        ("__pad", c_ubyte),
        ("__res0", c_ubyte),
        ("__res1", c_ubyte),
        ("data", c_ubyte * 8),
    ]



class ZCAN_CANFD_FRAME(Structure):
    _fields_ = [
        ("can_id", c_uint, 29),
        ("rtr", c_uint, 1),
        ("eff", c_uint, 1),
        ("len", c_ubyte),
        ("brs", c_ubyte, 1),
        ("esi", c_ubyte, 1),
        ("__res", c_ubyte, 6),
        ("__res0", c_ubyte),
        ("__res1", c_ubyte),
        ("data", c_ubyte * 64),
    ]


class ZCAN_TransmitFD_Data(Structure):
    _fields_ = [("frame", ZCAN_CANFD_FRAME), ("transmit_type", c_uint)]


class ZCAN_ReceiveFD_Data(Structure):
    _fields_ = [("frame", ZCAN_CANFD_FRAME), ("timestamp", c_ulonglong)]


class ZCAN_Transmit_Data(Structure):
    _fields_ = [("frame", ZCAN_CAN_FRAME), ("transmit_type", c_uint)]


class ZCAN_Receive_Data(Structure):
    _fields_ = [("frame", ZCAN_CAN_FRAME), ("timestamp", c_ulonglong)]


class canfdAnalyzer:
    def __init__(
        self,
        *,
        dll_path: str | None = None,
        device_type: int = VCI_USBCAN2,
        device_index: int = 0,
        reserved: int = 0,
        channel: int = 0,
        abit_baud: int = 1_000_000,
        dbit_baud: int = 5_000_000,
        canfd_standard: int = 0,
        is_extended: bool = False,
        filter_mode: int | None = None,
        timeout: float = 0.05,
        rx_poll_sleep_s: float = 0.001,
    ) -> None:
        self.dll_path = dll_path
        self.device_type = int(device_type)
        self.device_index = int(device_index)
        self.reserved = int(reserved)
        self.channel = int(channel)
        self.abit_baud = int(abit_baud)
        self.dbit_baud = int(dbit_baud)
        self.canfd_standard = int(canfd_standard)
        self.is_extended = bool(is_extended)
        self.filter_mode = None if filter_mode is None else int(filter_mode)
        self.timeout = float(timeout)
        self.rx_poll_sleep_s = float(rx_poll_sleep_s)

        self._dll = None
        self._dev = c_void_p(INVALID_DEVICE_HANDLE)
        self._ch = c_void_p(INVALID_CHANNEL_HANDLE)
        self._is_open = False
        self._rx_buf = bytearray()

    @property
    def is_open(self) -> bool:
        return bool(self._is_open)

    def open(self) -> None:
        if self._is_open:
            return
        self._apply_env_overrides()
        dll_path = self._resolve_dll_path(self.dll_path)
        if dll_path is None:
            raise FileNotFoundError(
                "未找到 ControlCANFD.dll。请确认文件存在于 core/ 目录或当前工作目录。"
            )
        self._check_dll_bitness(dll_path)
        dll_dir = str(Path(dll_path).resolve().parent)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(dll_dir)
            except Exception:
                pass
        try:
            self._dll = WinDLL(dll_path, use_last_error=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 193:
                raise OSError(
                    "加载 ControlCANFD.dll 失败（WinError 193：%1 不是有效的 Win32 应用程序）。"
                    "通常是 Python 位数与 DLL 位数不匹配：64 位 Python 只能加载 64 位 DLL，"
                    "32 位 Python 只能加载 32 位 DLL。"
                ) from exc
            raise
        self._bind_api(self._dll)

        dev = self._dll.ZCAN_OpenDevice(self.device_type, self.device_index, self.reserved)
        if not dev:
            le = int(get_last_error() or 0)
            raise OSError(
                "ZCAN_OpenDevice 失败（返回 0）。"
                f"device_type={self.device_type}, device_index={self.device_index}。"
                + (f" GetLastError={le}。" if le else "")
                + "请检查驱动是否安装、设备是否被占用、以及设备类型(device_type)是否匹配。"
            )
        self._dev = c_void_p(dev)

        ret = self._dll.ZCAN_SetAbitBaud(self._dev, self.channel, self.abit_baud)
        if int(ret) != STATUS_OK:
            self.close()
            raise OSError(f"ZCAN_SetAbitBaud 失败：ret={int(ret)}")
        ret = self._dll.ZCAN_SetDbitBaud(self._dev, self.channel, self.dbit_baud)
        if int(ret) != STATUS_OK:
            self.close()
            raise OSError(f"ZCAN_SetDbitBaud 失败：ret={int(ret)}")
        ret = self._dll.ZCAN_SetCANFDStandard(self._dev, self.channel, self.canfd_standard)
        if int(ret) != STATUS_OK:
            self.close()
            raise OSError(f"ZCAN_SetCANFDStandard 失败：ret={int(ret)}")

        init_config = ZCAN_CHANNEL_INIT_CONFIG()
        init_config.can_type = TYPE_CANFD
        init_config.config.canfd.mode = 0
        ch = self._dll.ZCAN_InitCAN(self._dev, self.channel, byref(init_config))
        if not ch:
            self.close()
            raise OSError("ZCAN_InitCAN 失败（返回 0）。")
        self._ch = c_void_p(ch)

        self._configure_filter_best_effort()

        ret = self._dll.ZCAN_StartCAN(self._ch)
        if int(ret) != STATUS_OK:
            self.close()
            raise OSError(f"ZCAN_StartCAN 失败：ret={int(ret)}")
        self._is_open = True

    def close(self) -> None:
        if self._dll is None:
            self._is_open = False
            return
        try:
            if self._ch and int(self._ch.value or 0) != INVALID_CHANNEL_HANDLE:
                try:
                    self._dll.ZCAN_ResetCAN(self._ch)
                except Exception:
                    pass
        finally:
            self._ch = c_void_p(INVALID_CHANNEL_HANDLE)
        try:
            if self._dev and int(self._dev.value or 0) != INVALID_DEVICE_HANDLE:
                try:
                    self._dll.ZCAN_CloseDevice(self._dev)
                except Exception:
                    pass
        finally:
            self._dev = c_void_p(INVALID_DEVICE_HANDLE)
        self._dll = None
        self._is_open = False
        self._rx_buf.clear()

    def reset_input_buffer(self) -> None:
        self._rx_buf.clear()
        if not self._is_open or self._dll is None:
            return
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            drained = False
            num = int(self._dll.ZCAN_GetReceiveNum(self._ch, TYPE_CANFD))
            if num > 0:
                buf = (ZCAN_ReceiveFD_Data * num)()
                got = int(self._dll.ZCAN_ReceiveFD(self._ch, byref(buf), num, 0))
                drained = drained or (got > 0)

            if not drained:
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
            brs = header == ZerthCanFdProtocol.HEADER_BRS
            self._send_one_fd(can_id, frame_payload, brs=brs)
            offset = end
        return len(payload)

    def read(self, size: int = 1) -> bytes:
        if size <= 0:
            return b""
        if not self._is_open:
            self.open()
        deadline = time.monotonic() + float(self.timeout)
        while len(self._rx_buf) < size and time.monotonic() < deadline:
            if self._recv_into_buf(timeout_s=max(0.0, deadline - time.monotonic())):
                break
            time.sleep(self.rx_poll_sleep_s)
        if not self._rx_buf:
            return b""
        take = min(size, len(self._rx_buf))
        out = bytes(self._rx_buf[:take])
        del self._rx_buf[:take]
        return out

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _resolve_dll_path(user_path: str | None) -> str | None:
        if user_path:
            p = Path(user_path)
            if p.is_file():
                return str(p)
        candidates = [
            Path(__file__).resolve().parent / "ControlCANFD.dll",
            Path.cwd() / "ControlCANFD.dll",
        ]
        for p in candidates:
            if p.is_file():
                return str(p)
        return None

    def _apply_env_overrides(self) -> None:
        def _get_int(name: str) -> int | None:
            v = os.environ.get(name, "").strip()
            if not v:
                return None
            try:
                return int(v, 0)
            except Exception:
                return None

        dt = _get_int("ZEROTH_CANFD_DEVICE_TYPE")
        if dt is not None:
            self.device_type = int(dt)
        di = _get_int("ZEROTH_CANFD_DEVICE_INDEX")
        if di is not None:
            self.device_index = int(di)
        ch = _get_int("ZEROTH_CANFD_CHANNEL")
        if ch is not None:
            self.channel = int(ch)
        ab = _get_int("ZEROTH_CANFD_ABIT_BAUD")
        if ab is not None:
            self.abit_baud = int(ab)
        db = _get_int("ZEROTH_CANFD_DBIT_BAUD")
        if db is not None:
            self.dbit_baud = int(db)
        std = _get_int("ZEROTH_CANFD_STANDARD")
        if std is not None:
            self.canfd_standard = int(std)
        fm = _get_int("ZEROTH_CANFD_FILTER_MODE")
        if fm is not None:
            self.filter_mode = int(fm)
        eff = os.environ.get("ZEROTH_CANFD_EXTENDED", "").strip().lower()
        if eff in ("0", "false", "no"):
            self.is_extended = False
        elif eff in ("1", "true", "yes"):
            self.is_extended = True

    @staticmethod
    def _check_dll_bitness(dll_path: str) -> None:
        py_bits = 64 if sizeof(c_void_p) == 8 else 32
        dll_bits = canfdAnalyzer._detect_pe_bitness(dll_path)
        if dll_bits is None:
            return
        if int(dll_bits) != int(py_bits):
            raise OSError(
                f"ControlCANFD.dll 位数不匹配：DLL={dll_bits} 位，但当前 Python={py_bits} 位。"
                "请安装对应位数的 Python，或替换为对应位数的 DLL。"
            )

    @staticmethod
    def _detect_pe_bitness(path: str) -> int | None:
        try:
            with open(path, "rb") as f:
                mz = f.read(64)
                if len(mz) < 64 or mz[:2] != b"MZ":
                    return None
                e_lfanew = struct.unpack_from("<I", mz, 0x3C)[0]
                f.seek(e_lfanew)
                pe = f.read(6)
                if len(pe) < 6 or pe[:4] != b"PE\x00\x00":
                    return None
                machine = struct.unpack_from("<H", pe, 4)[0]
        except Exception:
            return None

        if machine == 0x014C:
            return 32
        if machine == 0x8664:
            return 64
        return None

    @staticmethod
    def _bind_api(dll) -> None:
        dll.ZCAN_OpenDevice.argtypes = (c_uint, c_uint, c_uint)
        dll.ZCAN_OpenDevice.restype = c_void_p
        dll.ZCAN_SetAbitBaud.argtypes = (c_void_p, c_ulong, c_ulong)
        dll.ZCAN_SetDbitBaud.argtypes = (c_void_p, c_ulong, c_ulong)
        dll.ZCAN_SetCANFDStandard.argtypes = (c_void_p, c_ulong, c_ulong)
        dll.ZCAN_InitCAN.argtypes = (c_void_p, c_ulong, c_void_p)
        dll.ZCAN_InitCAN.restype = c_void_p
        dll.ZCAN_StartCAN.argtypes = (c_void_p,)
        dll.ZCAN_TransmitFD.argtypes = (c_void_p, c_void_p, c_ulong)
        dll.ZCAN_GetReceiveNum.argtypes = (c_void_p, c_ulong)
        dll.ZCAN_GetReceiveNum.restype = c_ulong
        dll.ZCAN_ReceiveFD.argtypes = (c_void_p, c_void_p, c_ulong, c_long)
        dll.ZCAN_ResetCAN.argtypes = (c_void_p,)
        dll.ZCAN_CloseDevice.argtypes = (c_void_p,)
        if hasattr(dll, "ZCAN_ClearFilter"):
            dll.ZCAN_ClearFilter.argtypes = (c_void_p,)
        if hasattr(dll, "ZCAN_AckFilter"):
            dll.ZCAN_AckFilter.argtypes = (c_void_p,)
        if hasattr(dll, "ZCAN_SetFilterMode"):
            dll.ZCAN_SetFilterMode.argtypes = (c_void_p, c_ulong)
        if hasattr(dll, "ZCAN_SetFilterStartID"):
            dll.ZCAN_SetFilterStartID.argtypes = (c_void_p, c_ulong)
        if hasattr(dll, "ZCAN_SetFilterEndID"):
            dll.ZCAN_SetFilterEndID.argtypes = (c_void_p, c_ulong)

    def _configure_filter_best_effort(self) -> None:
        if self._dll is None or not self._ch:
            return
        if not hasattr(self._dll, "ZCAN_ClearFilter") or not hasattr(self._dll, "ZCAN_AckFilter"):
            return
        try:
            self._dll.ZCAN_ClearFilter(self._ch)
        except Exception:
            return

        if hasattr(self._dll, "ZCAN_SetFilterStartID"):
            try:
                self._dll.ZCAN_SetFilterStartID(self._ch, 0)
            except Exception:
                pass
        if hasattr(self._dll, "ZCAN_SetFilterEndID"):
            try:
                self._dll.ZCAN_SetFilterEndID(self._ch, 0x1FFFFFFF)
            except Exception:
                pass

        if self.filter_mode is not None and hasattr(self._dll, "ZCAN_SetFilterMode"):
            for m in (self.filter_mode, 2, 1, 0):
                try:
                    ret = int(self._dll.ZCAN_SetFilterMode(self._ch, int(m)))
                except Exception:
                    continue
                if ret == STATUS_OK:
                    break

        try:
            self._dll.ZCAN_AckFilter(self._ch)
        except Exception:
            pass


    def _send_one_fd(self, can_id: int, payload: bytes, *, brs: bool) -> None:
        if self._dll is None:
            raise OSError("ControlCANFD.dll 未加载。")
        dlc = int(len(payload))
        if dlc < 0 or dlc > 64:
            raise ValueError(f"invalid dlc: {dlc}")
        msg = ZCAN_TransmitFD_Data()
        msg.transmit_type = 0
        msg.frame.eff = 1 if self.is_extended else 0
        msg.frame.rtr = 0
        msg.frame.brs = 1 if brs else 0
        msg.frame.can_id = int(can_id) & 0x1FFFFFFF
        msg.frame.len = dlc
        for i in range(dlc):
            msg.frame.data[i] = payload[i]
        sent = int(self._dll.ZCAN_TransmitFD(self._ch, byref(msg), 1))
        if sent != 1:
            raise OSError(f"ZCAN_TransmitFD 失败：sent={sent}")

    def _recv_into_buf(self, *, timeout_s: float) -> bool:
        if self._dll is None:
            return False
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            num = int(self._dll.ZCAN_GetReceiveNum(self._ch, TYPE_CANFD))
            if num > 0:
                buf = (ZCAN_ReceiveFD_Data * num)()
                got = int(self._dll.ZCAN_ReceiveFD(self._ch, byref(buf), num, 0))
                if got <= 0:
                    time.sleep(self.rx_poll_sleep_s)
                    continue
                for i in range(got):
                    self._rx_buf.extend(self._frame_to_bridge_bytes(buf[i].frame))
                return True
            time.sleep(self.rx_poll_sleep_s)
        return False

    @staticmethod
    def _frame_to_bridge_bytes(frame: ZCAN_CANFD_FRAME) -> bytes:
        can_id = int(frame.can_id) & 0x1FFFFFFF
        dlc = int(frame.len) & 0xFF
        header = ZerthCanFdProtocol.HEADER_BRS if int(frame.brs) else ZerthCanFdProtocol.HEADER
        payload = bytes(frame.data[:dlc])
        return bytes(
            [
                header,
                (can_id >> 24) & 0xFF,
                (can_id >> 16) & 0xFF,
                (can_id >> 8) & 0xFF,
                can_id & 0xFF,
                dlc,
            ]
        ) + payload

CanfdAnalyzer = canfdAnalyzer
