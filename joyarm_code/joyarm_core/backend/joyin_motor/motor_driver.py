import time
import serial
import threading
from typing import (Any, 
                    Sequence, 
                    TypeVar)

import numpy as np

import sys
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from motor_sdk.damiao.DM_CAN import *

T = TypeVar("T")
from motor_sdk.zeroth.bootstrap import (
    CanTransport,
    DEFAULT_ADAPTER,
    RunningMode,
    ZerothBus,
    ZerothMotor,
    ZerothCanFdProtocol as P,
    RamAddr,
    EepromAddr,
    EepromCmd,
)
from motor_sdk.zeroth.hardware_bridge import build_transport_config
from motor_sdk.zeroth.zerth_can_adapter import get_unit_converter, set_signal_profile
DRIVER_PARAMS = [
    (RamAddr.CURRENT_P, "CURRENT_P"),
    (RamAddr.CURRENT_I, "CURRENT_I"),
    (RamAddr.VELOCITY_P, "VELOCITY_P"),
    (RamAddr.VELOCITY_I, "VELOCITY_I"),
    (RamAddr.POSITION_P, "POSITION_P"),
    (RamAddr.POSITION_D, "POSITION_D"),
    (RamAddr.MIT_P, "MIT_P"),
    (RamAddr.MIT_D, "MIT_D"),
    (RamAddr.VELOCITY_ACCELERATION, "VELOCITY_ACCEL"),
    (RamAddr.VELOCITY_DECELERATION, "VELOCITY_DECEL"),
    (RamAddr.NEGATIVE_POSITION_LIMIT, "NEG_POSITION_LIMIT"),
    (RamAddr.POSITIVE_POSITION_LIMIT, "POS_POSITION_LIMIT")
]

from src.infrastructure.config.robot_config import HALConfigGroup


class _MotorChannel:
    """同一路 CAN 上单台电机的逻辑通道（共享底层 ``CanTransport``）。"""

    __slots__ = ("_t", "motor_id")

    def __init__(self, transport: CanTransport, motor_id: int) -> None:
        self._t = transport
        self.motor_id = int(motor_id)

    def flush_input(self) -> None:
        self._t.flush_input()

    def send_protocol(self, frame: Any) -> None:
        self._t.send_protocol(frame)

    def read_feedback(self, **kwargs: Any):
        kwargs.setdefault("motor_id", self.motor_id)
        return self._t.read_feedback(**kwargs)

    def select_mode(self, mode: int, **kwargs: Any) -> None:
        kwargs.setdefault("motor_id", self.motor_id)
        self._t.select_mode(mode, **kwargs)


# ===================================Zeroth===================================
class ZerothMotorDriver:
    def __init__(
        self,
        hal_cfg: HALConfigGroup,
        *,
        config_dir: str = "",
    ):
        """
        初始化乐享电机驱动器
        
        :param hal_cfg:     HAL层聚合配置类
        :param config_dir:  硬件配置json文件路径
        """
        # 加载配置
        self.com_cfg = hal_cfg.communication
        self.mhw_cfg = hal_cfg.motor_hardware
        self.rgn_cfg = hal_cfg.general
        self.bpm_cfg = hal_cfg.hard_limit

        # 初始化总线
        self._transport_cfg = build_transport_config(
            self.com_cfg,
            config_dir=config_dir,
            transport_block=self.com_cfg.transport_block,
        )
        self._bus: CanTransport | None = None
        self._sdk_bus: ZerothBus | None = None
        self._sdk_motors: list[ZerothMotor] = []
        self._connect_transport()

        # 初始化适配器（线格式，usb2can 同样走 serial_bridge 封包）
        self.adapter = DEFAULT_ADAPTER

        # 初始化电机对象列表
        self.motor_id = self.mhw_cfg.motor_id
        self.motor_type = self.mhw_cfg.motor_type

        # 初始化单位换算器列表
        self.unit_profile = []
        self._get_unit_profile()

        # 初始化电机控制对象（共享单路总线）
        self.motor_control: list[_MotorChannel] = []
        self._create_motor_control_object()

        # 初始化机器人控制参数
        self.control_period = self.rgn_cfg.control_period
        self.velocity_limit = self.bpm_cfg.velocity_limits
        self.torque_limit = self.bpm_cfg.torque_limits
        self.loop_vel_limit = [0.0] * len(self.motor_id)
        self.loop_current_limit = [0.0] * len(self.motor_id)
        self._get_control_limit()

        # 初始化机器人当前状态
        self.cur_control_mode = "MIT" # Direct_Pos
        self.cur_fb = [None] * len(self.motor_id)
        self._fb_miss_cnt = [0] * len(self.motor_id)
        self._fb_warn_every = 200
        self._id_to_i = {int(mid): i for i, mid in enumerate(self.motor_id)}
        # 反馈帧 CAN ID 映射：id=0→0x0F, id=1→0x1F, …
        self._fb_can_id_to_i = {
            int(P.feedback_can_id(mid)): i for i, mid in enumerate(self.motor_id)
        }
        n = len(self.motor_id)
        self._pos_buf = np.zeros(n, dtype=float)
        self._vel_buf = np.zeros(n, dtype=float)
        self._torq_buf = np.zeros(n, dtype=float)
        self._last_rx_seq = [None] * n
        self._last_rx_can_id = [None] * n

        # 总线收发锁 + 后台 IO 泵：控制环只投递邮箱/读缓存，USB 收发在独立线程
        self._io_lock = threading.Lock()
        self._rx_pump_running = False
        self._rx_pump_thread: threading.Thread | None = None
        self._rx_pump_period_s = 0.001
        self._rx_pump_timeout_s = 0.001
        self._cmd_mailbox_lock = threading.Lock()
        # 存储格式: (mode_type, cmd_payload_dict)
        self._cmd_mailbox: tuple[str, dict] | None = None

    # ==========================================================
    # 驱动器内部常用函数
    # ==========================================================
    def _eeprom_read_int(
        self,
        motor: ZerothMotor, 
        addr: int, 
        timeout_s: float = 0.8
    ) -> int:
        fb = motor.read_eeprom(addr, timeout_s=timeout_s)
        if fb is None or fb.addr != (addr & 0xFF):
            raise TimeoutError(f"EEPROM read timeout: addr={addr}")
        return int(fb.value)

    def _csharp_mod(self, a, m):
        q = int(a / m)
        return a - q * m

    def _compute_new_zero_bias(self, current_position, old_bias, reduce_ratio):
        value2 = int(current_position) + int(old_bias)
        value_mod = self._csharp_mod(value2, 65536 * int(reduce_ratio))
        if value_mod > (32767 * reduce_ratio):
            value_mod = value_mod - 65536 * reduce_ratio
        if value_mod > (-32768 * reduce_ratio):
            value_mod = value_mod + 65536 * reduce_ratio
        return int(value_mod)
    
    def _set_zero_bias(self, motor: ZerothMotor, motor_id: int):
        motor.enable(RunningMode.EEPROM_MODE, feedback_dlc=0, period_ms=0)
        time.sleep(0.20)

        reduce_ratio = self._eeprom_read_int(motor, int(EepromAddr.CONST_REDUCE_RATIO))
        reduce_liner = self._eeprom_read_int(motor, int(EepromAddr.CONST_REDUCE_LINER))

        if reduce_ratio <= 0:
            raise RuntimeError(f"invalid reduce ratio: {reduce_ratio}")
        if reduce_liner not in (1, 2):
            raise RuntimeError(
                f"reducer not calibrated: CONST_REDUCE_LINER={reduce_liner}"
            )
        
        current_position = self._eeprom_read_int(motor, int(EepromAddr.CONST_POSITION_FB))
        old_bias = self._eeprom_read_int(motor, int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS))

        new_bias = self._compute_new_zero_bias(current_position, old_bias, reduce_ratio)
        motor.write_eeprom(int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS), new_bias)
        time.sleep(0.10)
        confirm_bias = self._eeprom_read_int(motor, int(EepromAddr.REDUCER_ENCODER_ZERO_BIAS))

        return confirm_bias

    # ==========================================================
    # 按关节模组类型匹配单位换算器，并返回
    # ==========================================================
    def _setup_unit_profile(self, profile: str):
        """加载 JSON 映射配置并返回单位换算器"""
        set_signal_profile(profile)
        return get_unit_converter()

    def _get_unit_profile(self):
        """按关节模组类型匹配单位换算器"""
        for i in range(len(self.motor_type)):
            if self.motor_type[i] == 'ZerothJ1':
                profile = 'J1_unit_profile'

            elif self.motor_type[i] == 'ZerothJ2':
                profile = 'J2_unit_profile'

            elif self.motor_type[i] == 'ZerothJ3':
                profile = 'J3_unit_profile'
            
            uc = self._setup_unit_profile(profile)
            self.unit_profile.append(uc)

    # ==========================================================
    # 初始化对象，并使/失能/指令传输线程
    # ==========================================================
    def _connect_transport(self):
        """打开传输层（serial / usb2can / controlcanfd）。"""
        try:
            self._bus = CanTransport(self._transport_cfg)
            self._bus.connect()
            print(
                f"传输层连接成功 [{self._transport_cfg.backend}] "
                f"{self._bus.port}"
            )
        except Exception as e:
            print("传输层连接失败: ", e)
            sys.exit(1)

    def _create_motor_control_object(self):
        """创建电机控制对象（共享单路总线）+ SDK 电机缓存。"""
        try:
            assert self._bus is not None
            self._sdk_bus = ZerothBus(self._bus)
            self._sdk_motors = []
            for i, m in enumerate(self.motor_id):
                self.motor_control.append(_MotorChannel(self._bus, m))
                self._sdk_motors.append(
                    ZerothMotor(
                        int(m),
                        self._sdk_bus,
                        unit_converter=self.unit_profile[i],
                    )
                )
        except Exception as e:
            print("电机控制对象创建失败: ", e)
            sys.exit(1)

    def _get_control_limit(self):
        """计算在位置/速度/MIT等模式下的物理量限制"""
        for i in range(len(self.motor_id)):
            # 速度限幅->yaml最大速度
            self.loop_vel_limit[i] = int(self.unit_profile[i].to_raw('velocity', self.velocity_limit[i]))

            # 电流限幅->yaml最大力矩
            self.loop_current_limit[i] = int(self.unit_profile[i].to_raw('current', self.torque_limit[i]))

    def enable_motor(self):
        """
        使能电机: 默认MIT模式\n
        JOYIN无法实现控制模式在线切换, 暂通过MIT, 若可行则 Direct_Pos
        """
        feedback_dlc = 24
        period_ms = int(self.control_period*1000)
        self.set_control_mode('MIT',
                              feedback_dlc,
                              period_ms)

    def disable_motor(self):
        """失能电机：先归零力矩，再关闭反馈，最后复位。"""
        try:
            # 归零力矩
            self.set_current_cmd([0.0] * len(self.motor_id))
            time.sleep(0.05)

            # 关闭周期回传
            self.set_control_mode(self.cur_control_mode, feedback_dlc=0, period_ms=0)

            # MCU 复位
            for i, m in enumerate(self.motor_id):
                assert self._bus is not None
                cmd = P.build_mcu_reset(m)
                self._bus.send_protocol(cmd)
                print(f"Motor {i+1} 失能成功！")
        except Exception as e:
            print("电机失能失败: ", e)
            sys.exit(1)

    def close_serial(self):
        """关闭传输层连接（先停 RX 泵、失能，再关传输层）。"""
        try:
            self.stop_rx_pump()
        except Exception:
            pass
        try:
            self.disable_motor()
        except Exception:
            pass
        self._sdk_motors = []
        self._sdk_bus = None
        if self._bus is not None:
            self._bus.close()
            self._bus = None
        print("传输层已关闭！")

    def start_rx_pump(
        self,
        *,
        period_s: float = 0.001,
        poll_timeout_s: float = 0.001,
    ) -> None:
        """启动后台 IO 泵：发送邮箱中的位置指令 + USB 灌包更新 latest。

        控制环应只 ``set_position_cmd``（写邮箱，不碰 USB）+ ``get_current_*``。
        """
        if self._rx_pump_running:
            return
        self._rx_pump_period_s = max(0.0, float(period_s))
        self._rx_pump_timeout_s = max(0.001, float(poll_timeout_s))
        self._rx_pump_running = True
        self._rx_pump_thread = threading.Thread(
            target=self._rx_pump_loop, name="zeroth-io-pump", daemon=True
        )
        self._rx_pump_thread.start()

    def stop_rx_pump(self, join_timeout_s: float = 1.0) -> None:
        """停止后台 IO 泵。"""
        self._rx_pump_running = False
        th = self._rx_pump_thread
        self._rx_pump_thread = None
        if th is not None and th.is_alive():
            th.join(timeout=float(join_timeout_s))

    def _rx_pump_loop(self) -> None:
        """唯一允许做 USB 收发的热路径线程：先发位置邮箱，再抽反馈。"""
        while self._rx_pump_running:
            try:
                self._flush_cmd_mailbox()
            except Exception:
                pass
            try:
                # 本线程独占 USB，可阻塞拿锁；控制环不再参与 USB
                self.refresh_motor_feedback(
                    timeout_s=self._rx_pump_timeout_s,
                    block_io=True,
                )
            except Exception:
                pass
            if self._rx_pump_period_s > 0:
                time.sleep(self._rx_pump_period_s)

    def _flush_cmd_mailbox(self) -> None:
        with self._cmd_mailbox_lock:
            pending = self._cmd_mailbox
            self._cmd_mailbox = None
        if pending is None:
            return

        mode, payload = pending
        if mode == "Position":
            self._send_position_now(
                payload["pos_cmd"],
                current_limit_ratio=payload["current_limit_ratio"],
                velocity_limit_ratio=payload["velocity_limit_ratio"]
            )
        elif mode == "Velocity":
            self._send_velocity_now(
                payload["vel_cmd"],
                current_limit_ratio=payload["current_limit_ratio"]
            )
        elif mode == "Current":
            self._send_current_now(payload["torq_cmd"])
        elif mode == "Mit":
            self._send_mit_now(
                payload["variant_dlc"],
                payload["pos_cmd"],
                payload["vel_cmd"],
                payload["torq_cmd"],
                current_limit_ratio=payload["current_limit_ratio"]
            )
        else:
            raise ValueError(f"Unknown command mode: {mode}")

    def _send_position_now(
        self,
        pos_cmd: Sequence[float],
        *,
        current_limit_ratio: float = 1.0,
        velocity_limit_ratio: float = 1.0,
    ) -> None:
        """立即组帧并经 USB 发出（供 IO 泵或未启泵时的同步路径调用）。"""
        if self.cur_control_mode == "Direct_Pos":
            profile = False
        else:
            profile = True

        frames: list[bytes] = []
        for i in range(len(self.motor_control)):
            cmd = int(self.unit_profile[i].to_raw("position", pos_cmd[i]))
            limit_current = self.loop_current_limit[i] * current_limit_ratio
            limit_velocity = self.loop_vel_limit[i] * velocity_limit_ratio
            frames.append(
                bytes(
                    P.build_position_cmd(
                        self.motor_id[i],
                        limit_current=limit_current,
                        limit_velocity=limit_velocity,
                        target_position=cmd,
                        profile=profile,
                    )
                )
            )
        if frames:
            self._send_bus(b"".join(frames))

    def _send_velocity_now(
        self,
        vel_cmd: Sequence[float],
        *,
        current_limit_ratio: float = 1.0,
    ) -> None:
        """立即组帧并经 USB 发出（供 IO 泵或未启泵时的同步路径调用）。"""
        frames: list[bytes] = []
        for i in range(len(self.motor_control)):
            cmd = int(self.unit_profile[i].to_raw("velocity", vel_cmd[i]))
            limit_current = self.loop_current_limit[i] * current_limit_ratio
            frames.append(
                bytes(
                    P.build_profile_velocity_cmd(
                        self.motor_id[i],
                        limit_current=limit_current,
                        target_velocity=cmd,
                        feedforward_current=0.0,
                        p_enable=1,
                        i_enable=1,
                        variant_dlc=8
                    )
                )
            )
        if frames:
            self._send_bus(b"".join(frames))

    def _send_current_now(
        self,
        torq_cmd: Sequence[float],
    ) -> None:
        """立即组帧并经 USB 发出（供 IO 泵或未启泵时的同步路径调用）。"""
        frames: list[bytes] = []
        for i in range(len(self.motor_control)):
            cmd = int(self.unit_profile[i].to_raw('current', torq_cmd[i]))
            frames.append(
                bytes(
                    P.build_current_cmd(
                        self.motor_id[i], 
                        target_current=cmd
                    )
                )
            )
        if frames:
            self._send_bus(b"".join(frames))

    def _send_mit_now(
        self,
        variant_dlc: int,
        pos_cmd: Sequence[float],
        vel_cmd: Sequence[float],
        torq_cmd: Sequence[float],
        *,
        current_limit_ratio: float = 1.0
    ) -> None:
        """立即组帧并经 USB 发出（供 IO 泵或未启泵时的同步路径调用）。"""
        frames: list[bytes] = []
        variant_dlc = 12 if variant_dlc is None else variant_dlc
        for i in range(len(self.motor_control)):
            p_cmd = int(self.unit_profile[i].to_raw('position', pos_cmd[i]))
            v_cmd = int(self.unit_profile[i].to_raw('velocity', vel_cmd[i]))
            t_cmd = int(self.unit_profile[i].to_raw('current', torq_cmd[i]))
            limit_current = self.loop_current_limit[i] * current_limit_ratio
            frames.append(
                bytes(
                    P.build_mit_cmd(
                        self.motor_id[i],
                        limit_current=limit_current, 
                        target_current=t_cmd, 
                        target_velocity=v_cmd, 
                        target_position=p_cmd,
                        p_enable=1, 
                        d_enable=1, 
                        variant_dlc=variant_dlc
                    )
                )
            )
        if frames:
            self._send_bus(b"".join(frames))

    # =========================================================
    # 传感器状态反馈函数
    # =========================================================
    def _warn_no_feedback(self, motor_index: int, *, context: str = "feedback") -> None:
        """无反馈时仅告警，不抛错；按 miss 次数节流。"""
        n = self._fb_miss_cnt[motor_index]
        if n == 1 or n % self._fb_warn_every == 0:
            mid = int(self.motor_id[motor_index])
            expect = int(P.feedback_can_id(mid))
            got = self._last_rx_can_id[motor_index]
            got_s = f"0x{got:X}" if got is not None else "none"
            print(
                f"[WARN] Motor {motor_index + 1} (id={mid}): "
                f"no {context} (miss={n}, expect_can_id=0x{expect:X}, last_rx={got_s}), 继续运行"
            )

    def refresh_motor_feedback(
        self,
        timeout_s: float = 0.002,
        *,
        block_io: bool = True,
    ):
        """刷新反馈：短时 USB 抽帧 + 解析写入 latest 缓存。

        - ``timeout_s > 0``：USB 灌包上限（给后台 IO 泵用）
        - ``timeout_s <= 0``：0 等待只抽已有缓冲
        - ``block_io=False``：IO 锁被占用时直接跳过

        IO 锁只包住 USB 抽帧；协议解析在锁外。
        """
        if self._sdk_bus is None:
            return self.cur_fb

        poll_s = float(timeout_s) if timeout_s is not None else 0.0
        # 每拍限制抽帧数，缩短占锁时间；积压由后续 IO 拍继续消化
        max_frames = max(16, len(self.motor_id) * 2)

        acquired = self._io_lock.acquire(blocking=block_io)
        if not acquired:
            return self.cur_fb
        try:
            frames = self._sdk_bus.drain_raw_frames(
                timeout_s=poll_s, max_frames=max_frames
            )
        finally:
            self._io_lock.release()

        updated = self._sdk_bus.ingest_feedback_frames(frames)
        n_rx = int(getattr(self._sdk_bus, "_last_poll_frame_count", 0) or 0)
        skipped = list(getattr(self._sdk_bus, "_last_poll_skipped", []) or [])

        if n_rx > 0 and not updated and skipped and not getattr(self, "_logged_skip", False):
            self._logged_skip = True
            expect = [f"0x{P.feedback_can_id(m):X}" for m in self.motor_id]
            print(
                f"[WARN] USB 收到 {n_rx} 帧但未写入电机缓存；"
                f"期望={expect}，跳过样例={skipped[:12]}"
            )
        elif n_rx == 0 and not getattr(self, "_logged_empty_rx", False):
            # 首拍空读只提示一次；持续空读仍走 miss 告警
            self._logged_empty_rx = True
            print(
                f"[WARN] refresh: USB poll {poll_s*1000:.1f}ms 未读到任何帧 "
                f"（若分析仪有报文，检查是否占用同一 USB2CAN / 通道波特率）"
            )

        for i, mid in enumerate(self.motor_id):
            motor = self._sdk_motors[i]
            fb = motor.get_latest_feedback()
            if fb is not None:
                self.cur_fb[i] = fb
                self._last_rx_can_id[i] = int(getattr(fb, "can_id", P.feedback_can_id(mid)))
                self._last_rx_seq[i] = int(self._last_rx_can_id[i]) & 0x0F
                if int(mid) in updated:
                    self._fb_miss_cnt[i] = 0
                continue

            if self.cur_fb[i] is not None:
                continue
            self._fb_miss_cnt[i] += 1
            self._warn_no_feedback(i, context="feedback")
        return self.cur_fb

    def get_current_pos(self):
        """
        获取当前各关节【连杆侧】位置反馈

        :return cur_pos: 当前各关节【连杆侧】位置反馈 rad
        """
        for i in range(len(self.motor_control)):
            fb = self.cur_fb[i]
            if fb:
                self._pos_buf[i] = self.unit_profile[i].to_physical(
                    'position', fb.position
                )
        return self._pos_buf

    def get_current_vel(self):
        """
        获取当前各关节【连杆侧】速度反馈

        :return cur_vel: 当前各关节【连杆侧】速度反馈 rad/s
        """
        for i in range(len(self.motor_control)):
            fb = self.cur_fb[i]
            if fb:
                self._vel_buf[i] = self.unit_profile[i].to_physical(
                    'velocity', fb.velocity
                )
        return self._vel_buf

    def get_current_torq(self):
        """
        获取当前各关节【连杆侧】扭矩反馈

        :return cur_torq: 当前各关节【连杆侧】扭矩反馈 Nm
        """
        for i in range(len(self.motor_control)):
            fb = self.cur_fb[i]
            if fb:
                self._torq_buf[i] = self.unit_profile[i].to_physical(
                    'current', fb.current
                )
        return self._torq_buf

    # ==========================================================
    # 电机驱动功能类函数
    # ==========================================================
    def get_cur_ram_param(self):
        """获取所有关节当前RAM参数"""
        for i, m in enumerate(self._sdk_motors):
            print("="*36)
            print(f"The motor {i+1} arm parameters are:")
            for addr, name in DRIVER_PARAMS:
                r = m.read_ram(addr, timeout_s=0.3)
                if r:
                    print(f"  {name} (0x{addr:02X}) = {r.value:.6f}")
                else:
                    print(f"  {name}: no response")

    def set_position_loop_gain(self, motor_id: int, P: float, D: float = 0.0):
        """
        设置【单关节】位置环增益---谨慎使用!!!
        
        :param motor_id: 电机编号
        :param P: 位置环P增益
        :param D: 位置环D增益, 默认为0.0
        """
        val = [P, D]
        name = ["POSITION_LOOP_P", "POSITION_LOOP_D"]
        addr = [RamAddr.POSITION_P, RamAddr.POSITION_D]

        m = self._sdk_motors[motor_id]
        for _, (v, n, a) in enumerate(zip(val, name, addr)):
            print(f"  Set {n} (0x{a:02X}) = {v}")
            m.write_ram(a, v)

            r = m.read_ram(a, timeout_s=0.3)
            if r:
                print(f"  Now {n} (0x{a:02X}) = {r.value:.6f}")
            else:
                print(f"  {n}: no response")
    
    def set_velocity_loop_gain(self, motor_id: int, P: float, I: float):
        """
        设置【单关节】速度环增益---谨慎使用!!!
        
        :param motor_id: 电机编号
        :param P: 速度环P增益
        :param I: 速度环I增益
        """
        val = [P, I]
        name = ["VELOCITY_LOOP_P", "VELOCITY_LOOP_I"]
        addr = [RamAddr.VELOCITY_P, RamAddr.VELOCITY_I]

        m = self._sdk_motors[motor_id]
        for _, (v, n, a) in enumerate(zip(val, name, addr)):
            print(f"  Set {n} (0x{a:02X}) = {v}")
            m.write_ram(a, v)

            r = m.read_ram(a, timeout_s=0.3)
            if r:
                print(f"  Now {n} (0x{a:02X}) = {r.value:.6f}")
            else:
                print(f"  {n}: no response")

    def set_current_loop_gain(self, motor_id: int, P: float, I: float):
        """
        设置【单关节】电流环增益---谨慎使用!!!
        
        :param motor_id: 电机编号
        :param P: 电流环P增益
        :param I: 电流环I增益
        """
        val = [P, I]
        name = ["CURRENT_LOOP_P", "CURRENT_LOOP_I"]
        addr = [RamAddr.CURRENT_P, RamAddr.CURRENT_I]

        m = self._sdk_motors[motor_id]
        for _, (v, n, a) in enumerate(zip(val, name, addr)):
            print(f"  Set {n} (0x{a:02X}) = {v}")
            m.write_ram(a, v)

            r = m.read_ram(a, timeout_s=0.3)
            if r:
                print(f"  Now {n} (0x{a:02X}) = {r.value:.6f}")
            else:
                print(f"  {n}: no response")

    def set_mit_control_gain(self, motor_id: int, P: float, D: float):
        """
        设置【单关节】MIT控制增益---谨慎使用!!!
        
        :param motor_id: 电机编号
        :param P: MIT控制P增益
        :param D: MIT控制D增益
        """
        val = [P, D]
        name = ["MIT_CONTROL_P", "MIT_CONTROL_I"]
        addr = [RamAddr.MIT_P, RamAddr.MIT_D]

        m = self._sdk_motors[motor_id]
        for _, (v, n, a) in enumerate(zip(val, name, addr)):
            print(f"  Set {n} (0x{a:02X}) = {v}")
            m.write_ram(a, v)

            r = m.read_ram(a, timeout_s=0.3)
            if r:
                print(f"  Now {n} (0x{a:02X}) = {r.value:.6f}")
            else:
                print(f"  {n}: no response")

    def get_control_mode(self):
        """
        获取当前控制模式

        :return cur_control_mode: 返回当前机器人控制模式
        """
        return self.cur_control_mode

    def set_control_mode(
        self,
        mode: str,
        feedback_dlc: int = 16,
        period_ms: int = 0,
        bitrate_switch: int = 0,
    ):
        """
        设置机器人控制模式

        :param mode: 控制模式
        :param feedback_dlc: 反馈数据包长度
        :param period_ms: 回传周期（0 = 一发一收）
        :param bitrate_switch: 反馈帧加速 BRS（0/1，协议 byte[2] 回传倍速）
        """
        try:
            # 定义控制模式映射
            mode_map = {
                "Direct_Pos": RunningMode.POSITION_MODE,
                "Profile_Pos": RunningMode.PROFILE_POSITION_MODE,
                "Profile_Vel": RunningMode.PROFILE_VELOCITY_MODE,
                "Current": RunningMode.CURRENT_MODE,
                "MIT": RunningMode.MIT_MODE,
                "EEPROM": RunningMode.EEPROM_MODE,
            }
            
            if mode not in mode_map:
                raise ValueError(f"无效的控制模式: {mode}")
                
            IntEnum = mode_map[mode]

            for _, m in enumerate(self.motor_control):
                m.select_mode(
                    IntEnum,
                    feedback_dlc=feedback_dlc,
                    period_ms=period_ms,
                    bitrate_switch=bitrate_switch,
                )
                time.sleep(0.01)
            self.cur_control_mode = mode
            print(
                f"电机控制模式已成功设置为{mode} "
                f"(feedback_dlc={feedback_dlc}, period_ms={period_ms}, BRS={bitrate_switch})"
            )
        except Exception as e:
            print("设置电机控制模式失败: ", e)
    
    def _send_bus(self, buf: bytes) -> None:
        """带 IO 锁发送，避免与后台 RX 泵并发访问同一 USB。"""
        with self._io_lock:
            if self._bus is not None:
                self._bus.send_protocol(buf)
            elif self.motor_control:
                self.motor_control[0].send_protocol(buf)

    def set_position_cmd(
        self,        
        pos_cmd: Sequence[float], 
        current_limit_ratio: float = 1.0,
        velocity_limit_ratio: float = 1.0,
    ):
        """
        设置机器人各关节位置指令
        
        :param pos_cmd: 位置指令序列
        :param current_limit_ratio: 电流限制比例, 0~1.0
        :param velocity_limit_ratio: 速度限制比例, 0~1.0

        IO 泵运行时：只写入邮箱（不碰 USB），由后台线程发出，保证控制环 phaseA 稳定。
        未启泵时：同步组帧发送。
        """
        if self._rx_pump_running:
            with self._cmd_mailbox_lock:
                self._cmd_mailbox = (
                    "Position",
                    {
                        "pos_cmd": [float(x) for x in pos_cmd],
                        "current_limit_ratio": float(current_limit_ratio),
                        "velocity_limit_ratio": float(velocity_limit_ratio),
                    }
                )
            return

        self._send_position_now(
            pos_cmd,
            current_limit_ratio=current_limit_ratio,
            velocity_limit_ratio=velocity_limit_ratio,
        )

    def set_velocity_cmd(
        self,
        vel_cmd: Sequence[float],
        current_limit_ratio: float = 1.0,
        velocity_limit_ratio: float = 1.0,
    ):
        """
        设置机器人各关节速度指令
        
        :param vel_cmd: 速度指令序列
        :param current_limit_ratio: 电流限制比例, 0~1.0
        :param velocity_limit_ratio: 速度限制比例【用不到】
        """
        del velocity_limit_ratio

        if self._rx_pump_running:
            with self._cmd_mailbox_lock:
                self._cmd_mailbox = (
                    "Velocity",
                    {
                        "vel_cmd": [float(x) for x in vel_cmd],
                        "current_limit_ratio": float(current_limit_ratio)
                    }
                )
            return 

        self._send_velocity_now(
            vel_cmd,
            current_limit_ratio=current_limit_ratio
        )

    def set_current_cmd(
        self,
        torq_cmd: Sequence[float],
    ):
        """
        设置机器人各关节电流指令

        :param torq_cmd: 电流指令序列
        """
        if self._rx_pump_running:
            with self._cmd_mailbox_lock:
                self._cmd_mailbox = (
                    "Current",
                    {
                        "torq_cmd": [float(x) for x in torq_cmd]
                    }
                )
            return 

        self._send_current_now(torq_cmd)

    def set_mit_cmd(
        self,
        Kp: Sequence[float] | None,
        Kd: Sequence[float] | None,
        variant_dlc: int,
        pos_cmd: Sequence[float],
        vel_cmd: Sequence[float],
        torq_cmd: Sequence[float],
        current_limit_ratio: float = 1.0,
    ):
        """
        设置机器人各关节MIT指令

        :param Kp: 比例增益序列【用不到】
        :param Kd: 微分阻尼序列【用不到】
        :param variant_dlc: 控制帧长度
        :param pos_cmd: 位置指令序列
        :param vel_cmd: 速度指令序列
        :param torq_cmd: 电流指令序列
        :param current_limit_ratio: 电流限制比例
        """
        del Kp, Kd
 
        if self._rx_pump_running:
            with self._cmd_mailbox_lock:
                self._cmd_mailbox = (
                    "Mit",
                    {
                        "variant_dlc": int(variant_dlc),
                        "pos_cmd": [float(x) for x in pos_cmd],
                        "vel_cmd": [float(x) for x in vel_cmd],
                        "torq_cmd": [float(x) for x in torq_cmd],
                        "current_limit_ratio": float(current_limit_ratio)
                    }
                )
            return

        self._send_mit_now(
            variant_dlc,
            pos_cmd,
            vel_cmd,
            torq_cmd,
            current_limit_ratio=current_limit_ratio
        )

    def set_zero_pos(self, idx: int = -1):
        """
        设置机器人各关节零位【失能状态】
        
        :param idx: 电机索引，-1表示全部
        """
        try:
            if idx == -1:
                for i, m in enumerate(self._sdk_motors):
                    confirm_bias = self._set_zero_bias(m, self.motor_id[i])
                    print(f"motor {i+1} set zero pos success! The confirm_bias is {confirm_bias}!")
            else:
                confirm_bias = self._set_zero_bias(self._sdk_motors[idx], self.motor_id[idx])
                print(f"motor {idx+1} set zero pos success! The confirm_bias is {confirm_bias}!")
                
        except Exception as e:
            print("设置电机零位失败: ", e)


# ===================================DAMIAO===================================
class DaMiaoMotorDriver:
    def __init__(
        self, 
        hal_cfg: HALConfigGroup,
    ) -> None:
        """
        初始化达妙电机驱动器
        
        :param hal_cfg: HAL层聚合配置类
        """
        # 加载配置文件
        self.com_cfg = hal_cfg.communication
        self.mhw_cfg = hal_cfg.motor_hardware
        self.bpm_cfg = hal_cfg.hard_limit
        
        # 初始化串口通信
        self.serial_device = None
        self.port = self.com_cfg.port
        self.baudrate = self.com_cfg.baudrate
        self.timeout = self.com_cfg.timeout
        self._config_serial()

        # 初始化电机对象列表
        self.motors = []
        self.motor_type = self.mhw_cfg.motor_type
        self.slave_id = self.mhw_cfg.slave_id
        self.master_id = self.mhw_cfg.master_id
        self._create_motor_object()

        # 初始化电机控制对象
        self.motor_control = MotorControl(self.serial_device)
        self._create_motor_control_object()

        # 初始化机器人控制参数
        self.velocity_limit = self.bpm_cfg.velocity_limits
        self.torque_limit = self.bpm_cfg.torque_limits

        # 初始化机器人当前状态 
        self.cur_control_mode = "POS_VEL" # POS_VEL

    # ==========================================================
    # 初始化对象，并使/失能
    # ==========================================================
    def _config_serial(self):
        """
        配置串口通信 {串口号-波特率-设置超时时间}
        需与USB2CAN中设置一致，对应“串口助手-通讯设定”模块
        """
        try:
            self.serial_device = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
            print("串口配置成功！")
        except Exception as e:
            print("串口配置失败: ", e)
            sys.exit(1)

    def _create_motor_object(self):
        """创建电机对象"""
        try:
            for i in range(len(self.motor_type)):
                if self.motor_type[i] == 'DM4310':
                    IntEnum = 0
                elif self.motor_type[i] == 'DM4310_48V':
                    IntEnum = 1
                elif self.motor_type[i] == 'DM4340':
                    IntEnum = 2
                elif self.motor_type[i] == 'DM4340_48V':
                    IntEnum = 3
                elif self.motor_type[i] == 'DM6006':
                    IntEnum = 4
                elif self.motor_type[i] == 'DM8006':
                    IntEnum = 5
                elif self.motor_type[i] == 'DM8009':
                    IntEnum = 6
                elif self.motor_type[i] == 'DM10010L':
                    IntEnum = 7
                elif self.motor_type[i] == 'DM10010':
                    IntEnum = 8
                elif self.motor_type[i] == 'DMH3510':
                    IntEnum = 9
                elif self.motor_type[i] == 'DMH6215':
                    IntEnum = 10
                elif self.motor_type[i] == 'DMH6220':
                    IntEnum = 11

                self.motors.append(Motor(IntEnum, self.slave_id[i], self.master_id[i]))
        except Exception as e:
            print("电机对象创建失败: ", e)
            sys.exit(1)

    def _create_motor_control_object(self):
        """创建电机控制对象"""
        try:
            for i in range(len(self.motors)):
                self.motor_control.addMotor(self.motors[i])
        except Exception as e:
            print("电机控制对象创建失败: ", e)
            sys.exit(1)

    def enable_motor(self):
        """使能电机"""
        try:
            for _, m in enumerate(self.motors):
                self.motor_control.enable(m)
                time.sleep(0.01)
                self.motor_control.refresh_motor_status(m)
            print("电机使能成功！")
        except Exception as e:
            print("电机使能失败: ", e)
            sys.exit(1)

    def disable_motor(self):
        """失能电机"""
        try:
            for _, m in enumerate(self.motors):
                self.motor_control.disable(m)
                time.sleep(0.01)
            print("电机失能完成！")
        except Exception as e:
            print("电机失能失败: ", e)
            sys.exit(1)

    def close_serial(self):
        """关闭串口通信"""
        self.serial_device.close()
        print("串口已关闭！")
    
    # ==========================================================
    # 传感器状态反馈函数
    # ==========================================================
    def refresh_motor_feedback(self):
        """刷新电机反馈状态"""
        try:
            for _, m in enumerate(self.motors):
                self.motor_control.refresh_motor_status(m)
        except Exception as e:
            print("刷新电机反馈失败: ", e)

    def get_current_pos(self):
        """
        获取当前各关节【连杆侧】位置反馈

        :return cur_pos: 当前各关节【连杆侧】位置反馈 rad
        """
        try:
            cur_pos = np.array([0.] * len(self.motors))
            for i, m in enumerate(self.motors):
                cur_pos[i] = m.getPosition()
            return cur_pos
        except Exception as e:
            print("获取电机当前位置失败: ", e)
    
    def get_current_vel(self):
        """
        获取当前各关节【连杆侧】速度反馈

        :return cur_vel: 当前各关节【连杆侧】速度反馈 rad/s
        """
        try:
            cur_vel = np.array([0.] * len(self.motors))
            for i, m in enumerate(self.motors):
                cur_vel[i] = m.getVelocity()
            return cur_vel
        except Exception as e:
            print("获取电机当前速度失败: ", e)

    def get_current_torq(self):
        """
        获取当前各关节【连杆侧】扭矩反馈

        :return cur_torq: 当前各关节【连杆侧】扭矩反馈 Nm
        """
        try:
            cur_torq = np.array([0.] * len(self.motors))
            for i, m in enumerate(self.motors):
                cur_torq[i] = m.getTorque()
            return cur_torq
        except Exception as e:
            print("获取电机当前扭矩失败: ", e)

    # ==========================================================
    # 电机驱动功能类函数
    # ==========================================================
    def get_control_mode(self):
        """
        获取当前控制模式

        :return cur_control_mode: 返回当前机器人控制模式
        """
        return self.cur_control_mode
    
    def set_control_mode(
        self, 
        mode: str, 
        feedback_dlc: int = 24, 
        period_ms: int = 10
    ):
        """
        设置机器人控制模式

        :param mode: 控制模式
        :param feedback_dlc: 反馈数据包长度
        :param period_ms: 回传周期
        """
        try:
            # 对齐参数
            del feedback_dlc, period_ms

            # 定义控制模式映射
            mode_map = {
                "MIT": Control_Type.MIT,
                "POS_VEL": Control_Type.POS_VEL,
                "VEL": Control_Type.VEL,
                "Torque_Pos": Control_Type.Torque_Pos
            }
            
            if mode not in mode_map:
                raise ValueError(f"无效的控制模式: {mode}")
                
            IntEnum = mode_map[mode]

            for i, m in enumerate(self.motors):
                if self.motor_control.switchControlMode(m, IntEnum):
                    time.sleep(0.01)
                else:
                    print(f"电机 {i+1} 切换到 {mode} 模式失败!")
            self.cur_control_mode = mode
            print(f"电机控制模式已成功设置为{mode}")
        except Exception as e:
            print("设置电机控制模式失败: ", e)

    def set_position_cmd(
        self, 
        pos_cmd: Sequence[float], 
        current_limit_ratio: float = 1.0,
        velocity_limit_ratio: float = 1.0, 
    ):
        """
        设置机器人各关节位置指令
        
        :param pos_cmd: 位置指令序列
        :param current_limit_ratio: 电流限制比例【用不到】
        :param velocity_limit_ratio: 速度限制比例, 0~1.0
        """
        del current_limit_ratio
        
        for i, m in enumerate(self.motors):
            # 指令处理
            max_vel = self.velocity_limit[i] * velocity_limit_ratio

            # 下发指令
            self.motor_control.control_Pos_Vel(m, pos_cmd[i], max_vel)

    def set_velocity_cmd(
        self,
        vel_cmd: Sequence[float],
        current_limit_ratio: float = 1.0,
        velocity_limit_ratio: float = 1.0,
    ):
        """
        设置机器人各关节速度指令
        
        :param vel_cmd: 速度指令序列
        :param current_limit_ratio: 电流限制比例【用不到】
        :param velocity_limit_ratio: 速度限制比例, 0~1.0
        """
        del current_limit_ratio
        
        for i, m in enumerate(self.motors):
            # 指令处理
            max_vel = self.velocity_limit[i] * velocity_limit_ratio

            # 下发指令
            self.motor_control.control_Vel(m, vel_cmd[i], max_vel)

    def set_current_cmd(
        self,
        torq_cmd: Sequence[float],
    ):
        """
        设置机器人各关节电流指令

        :param torq_cmd: 电流指令序列
        """
        for i, m in enumerate(self.motors):
            self.motor_control.controlMIT(
                m, 
                0, 
                0, 
                0, 
                0, 
                torq_cmd[i]
            )

    def set_mit_cmd(
        self,
        Kp: Sequence[float] | None,
        Kd: Sequence[float] | None,
        variant_dlc: int,
        pos_cmd: Sequence[float],
        vel_cmd: Sequence[float],
        torq_cmd: Sequence[float],
        current_limit_ratio: float = 1.0,
    ):
        """
        设置机器人各关节MIT指令

        :param Kp: 比例增益序列
        :param Kd: 微分阻尼序列
        :param variant_dlc: 控制帧长度【用不到】
        :param pos_cmd: 位置指令序列
        :param vel_cmd: 速度指令序列
        :param torq_cmd: 电流指令序列
        :param current_limit_ratio: 电流限制比例【用不到】
        """
        del variant_dlc, current_limit_ratio
        
        for i, m in enumerate(self.motors):
            self.motor_control.controlMIT(
                m, 
                Kp[i], 
                Kd[i], 
                pos_cmd[i], 
                vel_cmd[i], 
                torq_cmd[i]
            )

    def set_zero_pos(self, idx: int = -1):
        """
        设置机器人各关节零位
        
        :param idx: 电机索引，-1表示全部
        """
        try:
            if idx == -1:
                for i, m in enumerate(self.motors):
                    self.motor_control.set_zero_position(m)
                    print(f"motor {i+1} set zero pos success!")
                    time.sleep(0.01)
            else:
                self.motor_control.set_zero_position(self.motors[idx])
                print(f"motor {idx+1} set zero pos success!")
            return True
        except Exception as e:
            print("设置电机零位失败: ", e)
            return False
