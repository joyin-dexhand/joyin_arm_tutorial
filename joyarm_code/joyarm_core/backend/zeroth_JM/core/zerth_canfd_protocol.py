from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Any, Union
import struct


from .zerth_can_adapter import (
    CanFrame,
    BaseHardwareAdapter,
    SerialBridgeAdapter,
    RawCanFrameAdapter,
)

class Sequence(IntEnum):
    MCU_RESET = 0x00
    MODE_SELECT = 0x01
    CHIRP_CMD = 0x02
    ASYNC_MODE = 0x03
    OPENLOOP_MODE = 0x04
    CURRENT_MODE = 0x05
    PROFILE_VELOCITY_MODE = 0x06
    PROFILE_POSITION_MODE = 0x07
    POSITION_MODE = 0x08
    MIT_MODE = 0x09
    EEPROM_SET = 0x0C
    ONLINE_PARAM_SET = 0x0D
    PERIOD_FEEDBACK = 0x0F
    CUR_CHIRP_MODE = 0x10
    VOL_CHIRP_MODE = 0x11
    POS_CHIRP_MODE = 0x12


class RunningMode(IntEnum):
    """模式选择帧 payload[0]（与下位机 Running_Mode_* 宏一致）。"""

    ASYNC_MODE = 0x03
    OPENLOOP_MODE = 0x04
    CURRENT_MODE = 0x05
    PROFILE_VELOCITY_MODE = 0x06
    PROFILE_POSITION_MODE = 0x07
    POSITION_MODE = 0x08
    MIT_MODE = 0x09
    EEPROM_MODE = 0x0C
    CUR_CHIRP_MODE = 0x10
    VOL_CHIRP_MODE = 0x11
    POS_CHIRP_MODE = 0x12


def is_chirp_running_mode(mode: int) -> bool:
    return int(mode) in (
        RunningMode.CUR_CHIRP_MODE,
        RunningMode.VOL_CHIRP_MODE,
        RunningMode.POS_CHIRP_MODE,
    )


class RamCmd(IntEnum):
    READ = 0x52  # 'R'
    WRITE = 0x57  # 'W'
    FEEDBACK = 0x46  # 'F'


class EepromCmd(IntEnum):
    """EEPROM 模式（0x?C）支持的命令字节。"""

    READ = 0x52  # 'R'
    WRITE = 0x57  # 'W'
    FEEDBACK = 0x46  # 'F'
    AUTO_SET = 0x41  # 'A'  电机参数自动识别
    ERASE_ALL = 0x45  # 'E'
    BOOTLOADER = 0x42  # 'B'
    ZERO_POINT = 0x5A  # 'Z'
    CALIBRATION = 0x43  # 'C'


class EepromAddr(IntEnum):
    """已知的 EEPROM 地址（与 ZA Debugger 一致）。"""

    ADC_CURRENT_CENTER_A = 20
    ADC_CURRENT_CENTER_B = 21
    ADC_CURRENT_CENTER_C = 22
    MOTOR_ENCODER_DIRECTION = 23
    REDUCER_ENCODER_DIRECTION = 24
    MOTOR_ENCODER_ZERO_POINT = 25
    REDUCER_ENCODER_ZERO_POINT = 26
    MOTOR_POLE_PAIR_NUMBER = 27
    REDUCER_SIN_MAX = 30
    REDUCER_SIN_MIN = 31
    REDUCER_COS_MAX = 32
    REDUCER_COS_MIN = 33
    REDUCER_ENCODER_PHASE_SHIFT = 34
    REDUCER_ENCODER_ZERO_BIAS = 36
    POSITION_MODE_SELECTED_ENCODER = 37
    # 下位机 ``Sequence_Of_Reducer_Map_Flag``：减速器贴图/霍尔标定完成标志，1=完成
    SEQUENCE_OF_REDUCER_MAP_FLAG = 103
    OPENLOOP_ACCELERATION = 40
    OPENLOOP_DECELERATION = 41
    VELOCITY_ACCELERATION = 42
    VELOCITY_DECELERATION = 43
    NEGATIVE_POSITION_LIMIT = 44
    POSITIVE_POSITION_LIMIT = 45
    POWER_SUPPLY_MINIMUM_VOLTAGE = 50
    POWER_SUPPLY_MAXIMUM_VOLTAGE = 51
    OVER_CURRENT_PROTECT_VALUE = 52
    MOSFET_SHUTDOWN_TEMPERATURE = 53
    MOTOR_SHUTDOWN_TEMPERATURE = 54
    MCU_SHUTDOWN_TEMPERATURE = 55
    CAN_WATCH_DOG_PERIOD = 56
    CONST_COMPLETE_FLAG = 63
    CONST_POSITION_FB = 200
    CONST_REDUCE_RATIO = 201
    CONST_REDUCE_LINER = 202
    SEQUENCE_OF_REDUCER_LINE_READ = 202  # 霍尔标定完成标志


# 电机参数自动识别完成的常量标志值（写到 addr=63 由下位机回传）
EEPROM_COMPLETE_FLAG_VALUE = 317544238


class RamAddr(IntEnum):
    CURRENT_P = 0x00
    CURRENT_I = 0x01
    VELOCITY_P = 0x02
    VELOCITY_I = 0x03
    POSITION_P = 0x04
    POSITION_D = 0x05
    MIT_P = 0x06
    MIT_D = 0x07
    CURRENT_BAND = 0x08
    # 文档/口头别名（与 CURRENT_P/I、POSITION_P 同址）
    CURRENT_KP = 0x00
    CURRENT_KI = 0x01
    POSITION_KP = 0x04

    # 运行态综合状态字与遥测只读寄存器 (192..213 / 0xC0..0xD5)
    STATUS_CODE = 192               # 0xC0 综合运行状态码 (32-bit: [flags, warning, error, mode])
    ERROR_CODE = 193                # 0xC1 故障状态码 (Error_Type)
    WARNING_CODE = 194              # 0xC2 告警状态码 (Warning_Type)
    RUNNING_MODE = 195              # 0xC3 运行模式 (Running_Mode)
    BUS_VOLTAGE = 196               # 0xC4 实时母线电压 (0.01V, 如 2400=24.00V)
    BUS_CURRENT = 197               # 0xC5 实时母线/Iq滤波电流 (mA)
    VELOCITY_FB = 198               # 0xC6 实时速度反馈 (RPM)
    MOTOR_POSITION_FB = 199         # 0xC7 电机端实时多圈位置反馈 (counts)
    POSITION_FB = 200               # 0xC8 减速器端当前实时多圈绝对位置 (counts)
    RATIO_READ = 201                # 0xC9 当前生效的机械减速比
    REDUCER_LINE_READ = 202         # 0xCA 减速机非线性插值校准有效状态
    SELECTED_POSITION_FB = 203      # 0xCB 当前闭环控制生效的多圈位置反馈 (counts)
    TARGET_POSITION = 204           # 0xCC 当前目标位置 (counts)
    TARGET_VELOCITY = 205           # 0xCD 当前目标速度 (RPM)
    TARGET_CURRENT = 206            # 0xCE 当前目标电流 (mA)
    MOSFET_TEMP = 207               # 0xCF 功率 MOSFET 实时温度 (℃)
    MOTOR_TEMP = 208                # 0xD0 电机绕组实时温度 (℃)
    MCU_TEMP = 209                  # 0xD1 主控芯片结温 (℃)
    POSITION_ERR = 210              # 0xD2 位置跟踪动态误差 (counts)
    CAN_STATUS = 211                # 0xD3 CAN 总线状态与看门狗计数
    FIRMWARE_VERSION = 212          # 0xD4 固件构建版本日期 (0x2026xxxx)
    MCU_TYPE = 213                  # 0xD5 主控单片机型号 ("H473"=0x48343733)

    OPENLOOP_ACCELERATION = 40
    OPENLOOP_DECELERATION = 41
    VELOCITY_ACCELERATION = 42
    VELOCITY_DECELERATION = 43
    NEGATIVE_POSITION_LIMIT = 44
    POSITIVE_POSITION_LIMIT = 45


@dataclass
class RamParamFrame:
    can_id: int
    cmd: int
    addr: int
    raw_u32: int
    value: float | int
    is_float: bool


@dataclass
class EepromFrame:
    """EEPROM 反馈帧（0x?C, DLC=6）。"""

    can_id: int
    cmd: int
    addr: int
    raw_u32: int
    value: int


@dataclass
class FeedbackFrame:
    dlc: int
    can_id: int
    voltage: Optional[float | int] = None
    pwm: Optional[float | int] = None
    current: Optional[float | int] = None
    velocity: Optional[float | int] = None
    position: Optional[float | int] = None
    reserve1: Optional[int] = None
    reserve2: Optional[int] = None
    reserve3: Optional[int] = None
    mosfet_temp: Optional[int] = None
    motor_temp: Optional[int] = None
    mcu_temp: Optional[int] = None
    warning_code: Optional[int] = None
    error_code: Optional[int] = None
    running_mode: Optional[int] = None


@dataclass
class Stream60Sample:
    a: int
    b: int
    c: int


@dataclass
class Stream60Frame:
    dlc: int
    can_id: int
    samples: list[Stream60Sample]
    count: int
    seq: int = 0


def _to_i16(hi: int, lo: int) -> int:
    value = ((hi & 0xFF) << 8) | (lo & 0xFF)
    return value - 0x10000 if value & 0x8000 else value


def _to_i32(b0: int, b1: int, b2: int, b3: int) -> int:
    value = ((b0 & 0xFF) << 24) | ((b1 & 0xFF) << 16) | ((b2 & 0xFF) << 8) | (b3 & 0xFF)
    return value - 0x100000000 if value & 0x80000000 else value


def _crc8_atm(data: bytes | bytearray, init: int = 0x00) -> int:
    """CRC-8-ATM（poly=0x07），与下位机 can_crc8_atm_update 一致。
    支持增量计算：传入 init=上一次返回值即可续算。
    """
    crc = init & 0xFF
    for b in data:
        crc ^= b & 0xFF
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) if (crc & 0x80) else (crc << 1)
            crc &= 0xFF
    return crc


class ZerthCanFdProtocol:
    """Zeroth CANFD 协议编解码（按 CANFD规划.xlsx 定义）。"""

    HEADER = 0x80          # BRS OFF（标准帧头）
    HEADER_BRS = 0xC0      # BRS ON（加速帧头）

    # 默认硬件协议适配器
    adapter: BaseHardwareAdapter = SerialBridgeAdapter()

    @classmethod
    def set_adapter(cls, adapter: BaseHardwareAdapter) -> None:
        """设置硬件层适配器。"""
        cls.adapter = adapter

    @staticmethod
    def make_can_id(motor_id: int, seq: int) -> int:
        return ((motor_id & 0x0FFFFFFF) << 4) | (seq & 0x0F)

    @staticmethod
    def feedback_can_id(motor_id: int) -> int:
        """周期反馈 CAN ID：``(motor_id << 4) | 0x0F``。

        例：id=0 → 0x0F，id=1 → 0x1F，id=4 → 0x4F。
        """
        return ZerthCanFdProtocol.make_can_id(int(motor_id), Sequence.PERIOD_FEEDBACK)

    @classmethod
    def pack_frame(cls, can_id: int, payload: bytes, *, brs: bool = False) -> Any:
        return cls.adapter.pack(can_id, payload, brs=brs)

    @staticmethod
    def _valid_header(b: int) -> bool:
        """兼容 BRS OFF (0x80) 和 BRS ON (0xC0) 两种帧头。"""
        if hasattr(ZerthCanFdProtocol.adapter, 'valid_header'):
            return ZerthCanFdProtocol.adapter.valid_header(b)
        return b in (0x80, 0xC0)

    @classmethod
    def build_async_cmd(cls, motor_id: int, pwm_value: float | int) -> Any:
        """异步模式指令（0x?3, DLC=2）。

        payload:
          [0..1] 16bit BE signed PWM 值，范围 [-32768, 32767]
        """
        raw_pwm = int(pwm_value)
        if not (-32768 <= raw_pwm <= 32767):
            raise ValueError(f"pwm_value out of int16 range: {pwm_value}")
        can_id = cls.make_can_id(motor_id, Sequence.ASYNC_MODE)
        val = raw_pwm & 0xFFFF
        payload = bytes([(val >> 8) & 0xFF, val & 0xFF])
        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_openloop_cmd(cls, motor_id: int, pwm_value: float | int) -> Any:
        """开环模式指令（0x?4, DLC=2）。

        payload:
          [0..1] 16bit BE signed PWM 值，范围 [-32768, 32767]
        """
        raw_pwm = int(pwm_value)
        if not (-32768 <= raw_pwm <= 32767):
            raise ValueError(f"pwm_value out of int16 range: {pwm_value}")
        can_id = cls.make_can_id(motor_id, Sequence.OPENLOOP_MODE)
        val = raw_pwm & 0xFFFF
        payload = bytes([(val >> 8) & 0xFF, val & 0xFF])
        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_mcu_reset(cls, motor_id: int) -> bytes:
        """MCU 复位帧（0x?0，DLC=0，无 payload）。"""
        can_id = cls.make_can_id(motor_id, Sequence.MCU_RESET)
        return cls.pack_frame(can_id, b"")

    @classmethod
    def build_mode_select(
        cls,
        motor_id: int,
        selected_mode: int,
        feedback_dlc: int = 24,
        bitrate_switch: int = 0,
        feedback_period_ms: int = 10,
        upload_data_select: int = 0,
        reserved: tuple[int, int, int] = (0, 0, 0),
        variant_dlc: int = 8,
    ) -> bytes:
        """
        模式选择帧（0x?1）。

        - DLC=8（默认，新版扩展）:
          [0]=选择模式
          [1]=回传格式(0/8/16/24/64)
              - 64 表示 Stream60：回传帧 DLC=64（CAN-FD 最大长度）
                且在 offset=(cnt*6) 处放置 cnt（0~10）
          [2]=回传倍速 BRS(0/1)
          [3]=回传周期 ms(0/1..255)
          [4]=上传数据选择
          [5]=Chirp 幅值系数 amp_u8（Chirp 模式有效，固件: amp_i32 = 2^amp_u8）
          [6]=扫频时间 sweep_time_s
          [7]=频率打包 freq_pack（高4bit=终止频率指数, 低4bit=起始频率指数, Hz=2^exp）

        - DLC=4（旧版兼容）:
          [0..3] 同上前 4 字节
        """
        if variant_dlc not in (4, 8):
            raise ValueError("variant_dlc must be one of: 4, 8")
        # 允许 0：EEPROM 模式等场景不需要周期反馈，填 0 表示不回传
        # 允许 64：Stream60（回传帧 DLC=64，CAN-FD 最大长度）
        if feedback_dlc not in (0, 8, 16, 24, 64):
            raise ValueError("feedback_dlc must be one of: 0, 8, 16, 24, 64")
        if bitrate_switch not in (0, 1):
            raise ValueError("bitrate_switch must be 0 or 1")
        if not (0 <= feedback_period_ms <= 255):
            raise ValueError("feedback_period_ms must be in [0, 255]")
        if not (0 <= upload_data_select <= 0xFF):
            raise ValueError("upload_data_select must be in [0, 255]")
        if len(reserved) != 3 or any(not (0 <= b <= 0xFF) for b in reserved):
            raise ValueError("reserved must be a 3-tuple of bytes in [0, 255]")

        can_id = cls.make_can_id(motor_id, Sequence.MODE_SELECT)
        head4 = [
            selected_mode & 0xFF,
            feedback_dlc & 0xFF,
            bitrate_switch & 0xFF,
            feedback_period_ms & 0xFF,
        ]
        if variant_dlc == 4:
            payload = bytes(head4)
        else:
            payload = bytes(
                head4
                + [upload_data_select & 0xFF, reserved[0] & 0xFF, reserved[1] & 0xFF, reserved[2] & 0xFF]
            )
        # bitrate_switch 只写入 payload[2]（回传是否 BRS），模式选择命令帧本身用标准头 0x80。
        # 若误用 brs=True(0xC0) 发模式选择，失能后再使常导致一发一收无回包。
        return cls.pack_frame(can_id, payload, brs=False)

    @classmethod
    def build_chirp_cmd(
        cls,
        motor_id: int,
        running_mode: int,
        *,
        amplitude: int,
        sweep_time_s: int,
        f_start_exp: int,
        f_end_exp: int,
        peak_current_mA: int = 0,
        pwm_cnt_max: int = 32767,
        variant_dlc: int = 8,
    ) -> bytes:
        """
        Chirp 启动帧（电流 0x10 / 电压 0x11 / 位置 0x12，DLC=8）。

        payload（与固件 Chirp_ConfigureFromModeSelect 参数序一致）:
          [0] amp_u8       幅值系数（固件: amp_i32 = 2^amp_u8）
          [1] sweep_time_s 扫频时长 s
          [2] freq_pack    频率打包（高4bit=终止频率指数, 低4bit=起始频率指数, Hz=2^exp）
          [3..7] 预留
        """
        mode = int(running_mode) & 0xFF
        if mode not in (
            Sequence.CUR_CHIRP_MODE,
            Sequence.VOL_CHIRP_MODE,
            Sequence.POS_CHIRP_MODE,
        ):
            raise ValueError(
                "running_mode must be CUR/VOL/POS chirp (0x10/0x11/0x12)"
            )
        if variant_dlc != 8:
            raise ValueError("variant_dlc must be 8")
        if not (0 <= amplitude <= 255):
            raise ValueError("amplitude must be in [0, 255]")
        if not (1 <= sweep_time_s <= 255):
            raise ValueError("sweep_time_s must be in [1, 255]")
        if not (0 <= f_start_exp <= 15 and 0 <= f_end_exp <= 15):
            raise ValueError("frequency exponents must be in [0, 15]")

        freq_pack = ((int(f_end_exp) & 0x0F) << 4) | (int(f_start_exp) & 0x0F)
        can_id = cls.make_can_id(motor_id, Sequence.CHIRP_CMD)
        payload = bytes(
            [
                amplitude & 0xFF,
                sweep_time_s & 0xFF,
                freq_pack & 0xFF,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
            ]
        )
        return cls.pack_frame(can_id, payload)

    @classmethod
    def parse_stream60(cls, frame: bytes | CanFrame, motor_id: Optional[int] = None) -> Stream60Frame:
        """
        解析 Stream60 回传帧。

        DLC=64 布局（与下位机 CAN_Send_Periodic_Feedback_Type_60 一致）:
          [0 .. cnt*6-1]  样本数据（每样本 6B: a_hi a_lo b_hi b_lo c_hi c_lo）
          [60]            cnt   样本数（0~10）
          [61]            seq   帧序号（递增）
          [62]            crc   CRC-8-ATM（覆盖 [0..data_len) + [61] + [63]）
          [63]            cnt   副本
        """
        if isinstance(frame, CanFrame):
            can_id = frame.can_id
            p = frame.data
            dlc = len(p)
        else:
            can_id, p, dlc = cls.adapter.unpack(frame)

        if dlc < 1 or dlc > 64:
            raise ValueError(f"stream60 dlc must be in [1, 64], got {dlc}")
        if (can_id & 0x0F) != Sequence.PERIOD_FEEDBACK:
            raise ValueError(f"not a period feedback frame: seq=0x{(can_id & 0x0F):X}")
        if motor_id is not None and (can_id >> 4) != motor_id:
            raise ValueError(f"motor id mismatch: got={can_id >> 4}, expected={motor_id}")


        # ── DLC=64：直接读取元数据字段 ──
        if dlc == 64:
            cnt = p[60]
            seq = p[61]
            crc_recv = p[62]
            cnt_dup = p[63]
            if cnt != cnt_dup:
                raise ValueError(f"stream60 cnt mismatch: [60]={cnt}, [63]={cnt_dup}")
            if cnt > 10:
                raise ValueError(f"stream60 cnt out of range: {cnt}")
            # CRC 校验：crc8(samples_data ‖ seq ‖ cnt_dup)
            data_len = cnt * 6
            crc = _crc8_atm(p[:data_len])
            crc = _crc8_atm(p[61:62], init=crc)   # seq
            crc = _crc8_atm(p[63:64], init=crc)   # cnt_dup
            if crc != crc_recv:
                raise ValueError(
                    f"stream60 crc mismatch: calc=0x{crc:02X}, recv=0x{crc_recv:02X}"
                )
            count = cnt
        else:
            # ── 旧帧兼容：启发式查找 cnt ──
            seq = 0
            count = None
            for cand in range(10, -1, -1):
                off = cand * 6
                if off >= dlc:
                    continue
                if p[off] != (cand & 0xFF):
                    continue
                if any(b != 0 for b in p[off + 1 :]):
                    continue
                count = cand
                break
            if count is None:
                raise ValueError("stream60 frame has no valid cnt marker")

        samples: list[Stream60Sample] = []
        for i in range(count):
            off = i * 6
            if off + 5 >= dlc:
                break
            a = _to_i16(p[off + 0], p[off + 1])
            b = _to_i16(p[off + 2], p[off + 3])
            c = _to_i16(p[off + 4], p[off + 5])
            samples.append(Stream60Sample(a=a, b=b, c=c))
        return Stream60Frame(dlc=dlc, can_id=can_id, samples=samples, count=count, seq=seq)

    @classmethod
    def build_mit_cmd(
        cls,
        motor_id: int,
        *,
        limit_current: float | int = 32000,
        target_current: float | int = 0,
        target_velocity: float | int = 0,
        target_position: float | int = 0,
        kp_scale: int | None = None,
        kd_scale: int | None = None,
        p_enable: int | None = None,
        d_enable: int | None = None,
        variant_dlc: int = 12,
        brs: bool = True,
    ) -> Any:
        """
        MIT 指令（0x?9）:
        - DLC=12: limit_i + target_i + target_vel + target_pos + kp_scale + kd_scale
                  注：末尾两字节为以 16 为基准（16 = 1.0x 基准增益）的在线 PD 缩放参数，
                  范围 0~255，默认为 16。
        - DLC=6 : limit_i + target_pos (固件固化 1/16 软弹簧)
        - DLC=4 : limit_i + target_vel (固件固化纯阻尼)
        - DLC=2 : target_i (常用于前馈电流)

        ``brs=True``（默认）：0xC0 帧头 → gs_usb ``GS_CAN_FLAG_BRS``，与
        N32_MC_USB2CAN 主机 ``send_can_frame(..., fd=True, brs=True)`` 一致。
        """
        if variant_dlc not in (2, 4, 6, 12):
            raise ValueError("variant_dlc must be one of: 2, 4, 6, 12")

        can_id = cls.make_can_id(motor_id, Sequence.MIT_MODE)

        lim_i = int(limit_current) & 0xFFFF
        tgt_i = int(target_current) & 0xFFFF
        tgt_v = int(target_velocity) & 0xFFFF
        tgt_p = int(target_position) & 0xFFFFFFFF

        kp = 16 if kp_scale is None else int(kp_scale)
        if kp_scale is None and p_enable is not None:
            kp = int(p_enable)
        kd = 16 if kd_scale is None else int(kd_scale)
        if kd_scale is None and d_enable is not None:
            kd = int(d_enable)

        if variant_dlc == 12:
            if not (0 <= kp <= 255 and 0 <= kd <= 255):
                raise ValueError("kp_scale/kd_scale must be in [0, 255]")
            payload = bytes(
                [
                    (lim_i >> 8) & 0xFF,
                    lim_i & 0xFF,
                    (tgt_i >> 8) & 0xFF,
                    tgt_i & 0xFF,
                    (tgt_v >> 8) & 0xFF,
                    tgt_v & 0xFF,
                    (tgt_p >> 24) & 0xFF,
                    (tgt_p >> 16) & 0xFF,
                    (tgt_p >> 8) & 0xFF,
                    tgt_p & 0xFF,
                    kp & 0xFF,
                    kd & 0xFF,
                ]
            )
        elif variant_dlc == 6:
            payload = bytes(
                [
                    (lim_i >> 8) & 0xFF,
                    lim_i & 0xFF,
                    (tgt_p >> 24) & 0xFF,
                    (tgt_p >> 16) & 0xFF,
                    (tgt_p >> 8) & 0xFF,
                    tgt_p & 0xFF,
                ]
            )
        elif variant_dlc == 4:
            payload = bytes(
                [
                    (lim_i >> 8) & 0xFF,
                    lim_i & 0xFF,
                    (tgt_v >> 8) & 0xFF,
                    tgt_v & 0xFF,
                ]
            )
        else:
            payload = bytes(
                [
                    (tgt_i >> 8) & 0xFF,
                    tgt_i & 0xFF,
                ]
            )

        return cls.pack_frame(can_id, payload, brs=bool(brs))

    @classmethod
    def build_current_cmd(cls, motor_id: int, *, target_current: float | int) -> Any:
        """
        电流模式指令（0x?5，RunningMode.CURRENT_MODE，DLC=2）:
          [0..1] 设置电流 16bit BE signed（协议单位 10mA）
        限流等参数不在本帧内，由模式选择或其它配置承担。
        """
        raw_current = int(target_current)
        if not (-32768 <= raw_current <= 32767):
            raise ValueError(f"target_current out of int16 range: {target_current}")
        can_id = cls.make_can_id(motor_id, Sequence.CURRENT_MODE)
        val = raw_current & 0xFFFF
        payload = bytes([(val >> 8) & 0xFF, val & 0xFF])
        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_profile_velocity_cmd(
        cls,
        motor_id: int,
        *,
        limit_current: float | int,
        target_velocity: float | int,
        feedforward_current: float | int = 0,
        p_enable: int = 1,
        i_enable: int = 1,
        variant_dlc: int = 8,
    ) -> Any:
        """
        轮廓速度模式指令（0x?6）：
        - DLC=8: 限制电流 + 前馈电流 + 设置速度 + P使能 + I使能
        - DLC=4: 限制电流 + 设置速度
                （下位机默认: 前馈电流=0、P使能=1、I使能=1）
        """
        if variant_dlc not in (4, 8):
            raise ValueError("variant_dlc must be one of: 4, 8")

        can_id = cls.make_can_id(motor_id, Sequence.PROFILE_VELOCITY_MODE)

        lim_i = int(limit_current) & 0xFFFF
        tgt_v = int(target_velocity) & 0xFFFF
        ff_i = int(feedforward_current) & 0xFFFF

        if variant_dlc == 8:
            if p_enable not in (0, 1) or i_enable not in (0, 1):
                raise ValueError("p_enable/i_enable must be 0 or 1")
            payload = bytes(
                [
                    (lim_i >> 8) & 0xFF,
                    lim_i & 0xFF,
                    (ff_i >> 8) & 0xFF,
                    ff_i & 0xFF,
                    (tgt_v >> 8) & 0xFF,
                    tgt_v & 0xFF,
                    p_enable & 0xFF,
                    i_enable & 0xFF,
                ]
            )
        else:
            payload = bytes(
                [
                    (lim_i >> 8) & 0xFF,
                    lim_i & 0xFF,
                    (tgt_v >> 8) & 0xFF,
                    tgt_v & 0xFF,
                ]
            )

        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_position_cmd(
        cls,
        motor_id: int,
        *,
        limit_current: float | int,
        limit_velocity: float | int,
        target_position: float | int,
        profile: bool = False,
        brs: bool = True,
    ) -> Any:
        """
        位置模式指令（DLC=8）。
        - profile=False: 位置模式（0x?8）
        - profile=True : 轮廓位置模式（0x?7），底层 payload 与位置模式相同
        payload:
          [0..1] 限制电流 16bit
          [2..3] 限制速度 16bit
          [4..7] 设置位置 32bit

        ``brs=True``（默认）：指令帧走 CAN-FD 数据相位加速（对齐 N32 USB2CAN 主机）。
        """
        seq = Sequence.PROFILE_POSITION_MODE if profile else Sequence.POSITION_MODE
        can_id = cls.make_can_id(motor_id, seq)

        lim_i = int(limit_current) & 0xFFFF
        lim_v = int(limit_velocity) & 0xFFFF
        tgt_p = int(target_position) & 0xFFFFFFFF

        payload = bytes(
            [
                (lim_i >> 8) & 0xFF,
                lim_i & 0xFF,
                (lim_v >> 8) & 0xFF,
                lim_v & 0xFF,
                (tgt_p >> 24) & 0xFF,
                (tgt_p >> 16) & 0xFF,
                (tgt_p >> 8) & 0xFF,
                tgt_p & 0xFF,
            ]
        )
        return cls.pack_frame(can_id, payload, brs=bool(brs))


    @staticmethod
    def _is_float_ram_addr(addr: int) -> bool:
        return (0 <= addr <= 8) or (104 <= addr <= 107)

    @classmethod
    def build_ram_read(cls, motor_id: int, addr: int) -> bytes:
        """
        在线参数读取（0x?D, DLC=6）:
        payload: [cmd='R', addr, data0, data1, data2, data3]
        """
        can_id = cls.make_can_id(motor_id, Sequence.ONLINE_PARAM_SET)
        payload = bytes([RamCmd.READ, addr & 0xFF, 0x00, 0x00, 0x00, 0x00])
        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_ram_write_float(cls, motor_id: int, addr: int, value: float) -> bytes:
        """
        在线参数写入 float（地址 0..8, 104..107）。
        按下位机实现，数据按大端字节序写入 [2..5]。
        """
        if not cls._is_float_ram_addr(addr):
            raise ValueError(f"addr {addr} is not a float register")
        can_id = cls.make_can_id(motor_id, Sequence.ONLINE_PARAM_SET)
        raw_u32 = struct.unpack(">I", struct.pack(">f", float(value)))[0]
        payload = bytes(
            [
                RamCmd.WRITE,
                addr & 0xFF,
                (raw_u32 >> 24) & 0xFF,
                (raw_u32 >> 16) & 0xFF,
                (raw_u32 >> 8) & 0xFF,
                raw_u32 & 0xFF,
            ]
        )
        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_ram_write_int(cls, motor_id: int, addr: int, value: int) -> bytes:
        """
        在线参数写入 int32（地址非 float 寄存器）。
        按下位机实现，数据按大端字节序写入 [2..5]。
        """
        if cls._is_float_ram_addr(addr):
            raise ValueError(f"addr {addr} is a float register, cannot write as int")
        can_id = cls.make_can_id(motor_id, Sequence.ONLINE_PARAM_SET)
        raw_u32 = int(value) & 0xFFFFFFFF
        payload = bytes(
            [
                RamCmd.WRITE,
                addr & 0xFF,
                (raw_u32 >> 24) & 0xFF,
                (raw_u32 >> 16) & 0xFF,
                (raw_u32 >> 8) & 0xFF,
                raw_u32 & 0xFF,
            ]
        )
        return cls.pack_frame(can_id, payload)

    # ------------------------- EEPROM 模式（0x?C, DLC=6） -------------------------

    @classmethod
    def build_eeprom_read(cls, motor_id: int, addr: int) -> bytes:
        """EEPROM 读取（cmd='R'，地址 8bit）。"""
        can_id = cls.make_can_id(motor_id, Sequence.EEPROM_SET)
        payload = bytes(
            [EepromCmd.READ, addr & 0xFF, 0x00, 0x00, 0x00, 0x00]
        )
        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_eeprom_write_int(cls, motor_id: int, addr: int, value: int) -> bytes:
        """EEPROM 写入 int32（按大端字节序写入 payload[2..5]）。"""
        can_id = cls.make_can_id(motor_id, Sequence.EEPROM_SET)
        raw_u32 = int(value) & 0xFFFFFFFF
        payload = bytes(
            [
                EepromCmd.WRITE,
                addr & 0xFF,
                (raw_u32 >> 24) & 0xFF,
                (raw_u32 >> 16) & 0xFF,
                (raw_u32 >> 8) & 0xFF,
                raw_u32 & 0xFF,
            ]
        )
        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_eeprom_auto_set(cls, motor_id: int) -> bytes:
        """EEPROM 模式下触发「电机参数自动识别」（cmd='A'）。"""
        can_id = cls.make_can_id(motor_id, Sequence.EEPROM_SET)
        payload = bytes([EepromCmd.AUTO_SET, 0x00, 0x00, 0x00, 0x00, 0x00])
        return cls.pack_frame(can_id, payload)

    @classmethod
    def build_eeprom_bootloader(cls, motor_id: int) -> bytes:
        """发送 EEPROM 'B' 命令，让电机复位进入 bootloader 模式。"""
        can_id = cls.make_can_id(motor_id, Sequence.EEPROM_SET)
        return cls.pack_frame(
            can_id, bytes([EepromCmd.BOOTLOADER, 0x00, 0x00, 0x00, 0x00, 0x00])
        )

    @classmethod
    def parse_eeprom_feedback(
        cls, frame: bytes | CanFrame, motor_id: Optional[int] = None
    ) -> EepromFrame:
        """解析 EEPROM 反馈帧（0x?C, DLC=6）。"""
        if isinstance(frame, CanFrame):
            can_id = frame.can_id
            p = frame.data
            dlc = len(p)
        else:
            can_id, p, dlc = cls.adapter.unpack(frame)

        if dlc != 6:
            raise ValueError(f"EEPROM feedback dlc must be 6, got {dlc}")
        if (can_id & 0x0F) != Sequence.EEPROM_SET:
            raise ValueError(f"not an EEPROM frame: seq=0x{(can_id & 0x0F):X}")
        if motor_id is not None and (can_id >> 4) != motor_id:
            raise ValueError(
                f"motor id mismatch: got={can_id >> 4}, expected={motor_id}"
            )

        cmd = p[0]
        addr = p[1]
        raw_u32 = (p[2] << 24) | (p[3] << 16) | (p[4] << 8) | p[5]
        value = raw_u32 - 0x100000000 if (raw_u32 & 0x80000000) else raw_u32
        return EepromFrame(
            can_id=can_id, cmd=cmd, addr=addr, raw_u32=raw_u32, value=value
        )

    # ------------------------- 在线参数（0x?D, DLC=6） -------------------------

    @classmethod
    def parse_ram_feedback(cls, frame: bytes | CanFrame, motor_id: Optional[int] = None) -> RamParamFrame:
        """
        解析在线参数反馈帧（0x?D, DLC=6）。
        """
        if isinstance(frame, CanFrame):
            can_id = frame.can_id
            p = frame.data
            dlc = len(p)
        else:
            can_id, p, dlc = cls.adapter.unpack(frame)

        if dlc != 6:
            raise ValueError(f"RAM feedback dlc must be 6, got {dlc}")
        if (can_id & 0x0F) != Sequence.ONLINE_PARAM_SET:
            raise ValueError(f"not an online-param frame: seq=0x{(can_id & 0x0F):X}")
        if motor_id is not None and (can_id >> 4) != motor_id:
            raise ValueError(f"motor id mismatch: got={can_id >> 4}, expected={motor_id}")

        cmd = p[0]
        addr = p[1]
        raw_u32 = (p[2] << 24) | (p[3] << 16) | (p[4] << 8) | p[5]
        is_float = cls._is_float_ram_addr(addr)

        if is_float:
            value: float | int = struct.unpack(">f", struct.pack(">I", raw_u32))[0]
        else:
            value = raw_u32 - 0x100000000 if (raw_u32 & 0x80000000) else raw_u32

        return RamParamFrame(
            can_id=can_id,
            cmd=cmd,
            addr=addr,
            raw_u32=raw_u32,
            value=value,
            is_float=is_float,
        )


    @classmethod
    def parse_feedback(
        cls,
        frame: bytes | CanFrame,
        motor_id: Optional[int] = None,
        *,
        require_period_seq: bool = True,
    ) -> FeedbackFrame:
        """
        解析状态反馈帧。

        默认要求序列码低 4 位为 ``0xF``（周期回传）。
        ``require_period_seq=False`` 时：只要 DLC 为 8/16/24/64 且布局可解析，
        即按反馈布局解码（兼容异常 seq / 抓包所见“有数据但非 0xF”的情况）。
        """
        if isinstance(frame, CanFrame):
            can_id = frame.can_id
            p = frame.data
            dlc = len(p)
        else:
            can_id, p, dlc = cls.adapter.unpack(frame)

        if require_period_seq and (can_id & 0x0F) != Sequence.PERIOD_FEEDBACK:
            raise ValueError(f"not a period feedback frame: seq=0x{(can_id & 0x0F):X}")
        if motor_id is not None and (can_id >> 4) != motor_id:
            raise ValueError(f"motor id mismatch: got={can_id >> 4}, expected={motor_id}")

        out = FeedbackFrame(dlc=dlc, can_id=can_id)

        if dlc == 24:
            out.voltage = _to_i16(p[0], p[1])
            out.pwm = _to_i16(p[2], p[3])
            out.current = _to_i16(p[4], p[5])
            out.velocity = _to_i16(p[6], p[7])
            out.position = _to_i32(p[8], p[9], p[10], p[11])
            out.reserve1 = _to_i16(p[12], p[13])
            out.reserve2 = _to_i16(p[14], p[15])
            out.reserve3 = _to_i16(p[16], p[17])
            out.mosfet_temp = p[18]
            out.motor_temp = p[19]
            out.mcu_temp = p[20]
            out.warning_code = p[21]
            out.error_code = p[22]
            out.running_mode = p[23]
            return out

        if dlc == 16:
            out.voltage = _to_i16(p[0], p[1])
            out.current = _to_i16(p[2], p[3])
            out.velocity = _to_i16(p[4], p[5])
            out.position = _to_i32(p[6], p[7], p[8], p[9])
            out.mosfet_temp = p[10]
            out.motor_temp = p[11]
            out.mcu_temp = p[12]
            out.warning_code = p[13]
            out.error_code = p[14]
            out.running_mode = p[15]
            return out

        if dlc == 8:
            out.current = _to_i16(p[0], p[1])
            out.velocity = _to_i16(p[2], p[3])
            out.position = _to_i32(p[4], p[5], p[6], p[7])
            return out

        if dlc == 64:
            # Stream60 元数据布局仍走原逻辑入口（见 parse_stream60 / 上层）
            raise ValueError("dlc=64 use stream60 parser")

        raise ValueError(f"unsupported feedback dlc: {dlc}")

