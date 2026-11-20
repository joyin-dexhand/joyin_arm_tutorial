"""SingleCartLineSlerpTrajPlanner —— 位置直线 + 姿态球面插值的单点位姿规划

1. 目标帧有效性判断：target 须为单帧且 `pose` 完整有限（position 3 维、orientation 4 维）。
2. 规划器的工作原理：起点位姿与速度取实时状态（位姿经 `solve_fkine(q0)`、线/角速度经 `get_jac(q0)·dq0`）；
   位置走直线、姿态走 SLERP（q0·q1<0 时取负保最短弧、两姿态相同则恒定），各配三次时间律（4.2/4.3 节投影式）：
   位置起点速率取实时线速度在直线方向上的投影、终点取 0；姿态两端速率取实时/目标角速度在转轴上的投影
   （缺省 0）；采样输出位姿与速度（twist 线/角速度），不含关节三要素。
3. 无效与故障时保底：帧无效（帧数≠1 / pose 缺失或非有限 / time 为 None）则直发恒定 home 末端位姿；
   目标已过期直接恒定发布目标位姿；其他非规划类意外情况（如取不到机械臂状态）
   则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.transforms import quat_conj, quat_mul, slerp
from ...utils.types import Pose, TrajFrame, Twist

__all__ = ["SingleCartLineSlerpTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_cart_line_slerp")

_EPS_OMEGA = 1e-9                                        # 两姿态视为相同的球心角下限（此时姿态恒定、角速度为 0）
_EPS_LEN2 = 1e-18                                        # 直线长度平方下限（此时位置恒定、线速度为 0）


def _attitude(quat0: np.ndarray, quat1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """一对端点姿态 → (用作终点的四元数, 转轴 ê, 球心角 Ω)：取负保最短弧；相同则 (quat1, 0, 0.0)。"""
    d = float(quat0 @ quat1)
    if d < 0.0:
        quat1, d = -quat1, -d                            # 双覆盖取负：保 Ω ≤ π/2 走最短弧
    omega = float(np.arccos(np.clip(d, -1.0, 1.0)))
    if omega < _EPS_OMEGA:
        return quat1, np.zeros(3), 0.0                   # 两姿态相同：恒定、角速度 0
    q_delta = quat_mul(quat1, quat_conj(quat0))          # 相对旋转 (cosΩ, sinΩ·ê)
    return quat1, q_delta[1:] / np.sin(omega), omega


def _target_pose(targets: List[TrajFrame]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """提取单帧目标的位姿分量：pose 非空且 position/orientation 均有限 → (position, orientation)。"""
    if len(targets) != 1 or targets[0].pose is None:
        return None
    pos = np.asarray(targets[0].pose.position, dtype=float).reshape(-1)
    ori = np.asarray(targets[0].pose.orientation, dtype=float).reshape(-1)
    if pos.size != 3 or ori.size != 4:
        return None
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(ori))):
        return None
    return pos, ori


def _cubic_s(T: float, s0dot: float, s1dot: float) -> Tuple[float, float, float]:
    """s(τ) 的三次系数（s(0)=0、s(1)=1、端点速率 s0dot/s1dot，2.1 系数式取 θ0=0、θ1=1）。"""
    return (T * s0dot, 3.0 - T * (2.0 * s0dot + s1dot), T * (s0dot + s1dot) - 2.0)


# 发布的复合段（不可变约定：发布后禁止原地修改）
# (t0, T, x0, x1, 位置 s 系数 (b1, b2, b3)（b0=0）, q0, q1, omega, e_hat, 姿态 s 系数或 None)
# s(τ)=b1·τ+b2·τ²+b3·τ³，ṡ=(b1+2b2τ+3b3τ²)/T；姿态系数 None 表示两姿态相同（恒定 q0）
_Segment = Tuple[float, float, np.ndarray, np.ndarray, Tuple[float, float, float],
                 np.ndarray, np.ndarray, float, np.ndarray, Optional[Tuple[float, float, float]]]


class SingleCartLineSlerpTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：复合段缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前复合段（原子发布）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单帧位姿目标 → 位置直线 + 姿态 SLERP（各配三次时间律）。

        先进行目标帧有效性判断；有效时起点取实时状态（位姿 `solve_fkine(q0)`、速度
        `get_jac(q0)·dq0`），位置与姿态各配一条三次时间律（末速均 0）：位置起点速率取实时
        线速度在直线方向上的投影，姿态两端速率取实时/目标角速度在转轴 ê 上的投影
        （`_attitude` 给出最短弧终点、ê 与球心角 Ω，两姿态相同则恒定）；无效目标直发零速度
        退化段（恒定 home 末端位姿），目标已过期直接恒定发布目标位姿（零速度）；
        取不到机械臂状态则告警、保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点位姿经 `solve_fkine(q0)`、速度经 `get_jac(q0)·dq0`，
            q0/dq0 读 `get_state_arm`）。
        :param target: 目标帧，单点或序列——仅取单帧的 `pose`（位姿目标）与 `twist.angular`（终点角速度）。
        :return: 是否完成规划（无效目标直发恒定 home 末端位姿亦返回 True；取不到机械臂状态返回 False）。
        """
        # ============ 1. 目标有效性判断（无效直发 home 末端位姿） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        now = _time.time()
        pose = _target_pose(targets)
        fault = ""                                       # 目标无效原因（空 = 目标有效）
        if not targets:
            fault = "目标为空"
        elif len(targets) > 1:
            fault = f"目标帧数为 {len(targets)}（仅支持单帧且 pose 有效）"
        elif pose is None and targets:
            fault = "pose 为 None 或分量缺失/非有限"
        elif targets and targets[0].time is None:
            fault = "目标帧 time=None"
        if fault:
            logger.warning(
                "traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner.plan："
                f"目标无效（{fault}），已回退恒定 home 末端位姿；"
                "请每次只写一帧 pose 有效且 time 非 None 的目标")
        if fault:
            # 无效目标：零速度退化段 = 恒定保持 home 的末端位姿（同域内无效口径；
            # 不依赖实时状态——set_traj_solver 的空目标试规划离线亦可通过）
            p_home = arm.solve_fkine(np.asarray(arm.home_arm, dtype=float).reshape(-1))
            quat_home = np.asarray(p_home.orientation, dtype=float).reshape(-1)
            zeros = np.zeros(3)
            self._seg = (now, 0.0, np.asarray(p_home.position, dtype=float).copy(),
                         np.asarray(p_home.position, dtype=float).copy(),
                         (0.0, 0.0, 0.0), quat_home.copy(), quat_home.copy(), 0.0, zeros, None)
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            # 分支 3：取不到当前状态——不发布（保留上次轨迹），返回 False
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)

        # ============ 3. 起点位姿与速度投影 ============
        x1, ori1 = pose
        p0 = arm.solve_fkine(q0)
        x0 = np.asarray(p0.position, dtype=float).reshape(-1)
        quat0 = np.asarray(p0.orientation, dtype=float).reshape(-1)
        quat0 = quat0 / np.linalg.norm(quat0)            # 数值保险：起点四元数归一
        quat1 = ori1 / np.linalg.norm(ori1)              # 数值保险：目标四元数归一
        # 位置直线：起点速率取实时线速度在直线方向上的投影（终点取 0）
        # (6,)：前 3 线 / 后 3 角（基座系）
        v_all = np.asarray(arm.get_jac(q0), dtype=float) @ dq0
        dx = x1 - x0
        len2 = float(dx @ dx)
        s0dot = 0.0 if len2 < _EPS_LEN2 else float(v_all[:3] @ dx) / len2

        # ============ 4. 姿态对与端点速率 ============
        # 姿态 SLERP：_attitude 给出最短弧终点、转轴 ê 与球心角 Ω
        quat1, e_hat, omega = _attitude(quat0, quat1)
        rot = None                                       # 两姿态相同：恒定 quat0、角速度 0
        r0dot = r1dot = 0.0
        if omega >= _EPS_OMEGA:
            w1 = np.asarray(targets[0].twist.angular, dtype=float).reshape(-1) \
                if targets[0].twist is not None and targets[0].twist.angular is not None else None
            r0dot = float(v_all[3:] @ e_hat) / (2.0 * omega)
            r1dot = 0.0 if w1 is None else float(w1 @ e_hat) / (2.0 * omega)
            rot = True                                   # 有转动：系数待 T 确定后计算

        # ============ 5. 过期判断与时间律系数 ============
        if float(targets[0].time) <= now:
            # 目标已过期：不规划插值，直接恒定发布目标位姿（零速度）
            zeros = np.zeros(3)
            self._seg = (now, 0.0, x1.copy(), x1.copy(), (0.0, 0.0, 0.0),
                         quat1.copy(), quat1.copy(), 0.0, zeros, None)
            return True
        T = float(targets[0].time) - now                 # 已过期分支已拦截，此处 T > 0
        pos_coef = _cubic_s(T, s0dot, 0.0)
        if rot is not None:
            rot = _cubic_s(T, r0dot, r1dot)

        # ============ 6. 打包发布 ============
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, T, x0.copy(), x1.copy(), pos_coef,
                     quat0.copy(), quat1.copy(), omega, e_hat.copy(), rot)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求值，归一化 `u` 钳位 `[0, 1]`（超末端保持末端状态）。

        对已发布段取归一化时间 `u` 后按两条三次时间律求值：位置 `x0 + s·Δx`、姿态
        `slerp`（`rot` 为 None 或转角过小时恒定零角速）；`T<=0.01`（恒定段或时长过短）
        直发终点位姿（x1）与零速度（避免小分母）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose 为位置直线 + SLERP 姿态、twist 为线/角速度；不含关节参考）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, T, x0, x1, (b1, b2, b3), quat0, quat1, omega, e_hat, rot = self._seg
        if T <= 0.01:
            # 恒定段（T=0：无效/过期直发）或时长过短段：直发终点位姿（x1）与零速度
            return TrajFrame(time=float(t), pose=Pose(position=x1.copy(), orientation=quat1.copy()),
                             twist=Twist(linear=np.zeros(3), angular=np.zeros(3)))
        u = min(max(float(t) - t0, 0.0), T) / T          # 归一化 u = (t−t0)/T ∈ [0, 1]
        # 位置：直线 + 三次时间律
        s_p = b1 * u + b2 * u ** 2 + b3 * u ** 3
        sd_p = (b1 + 2.0 * b2 * u + 3.0 * b3 * u ** 2) / T
        dx = x1 - x0
        # 姿态：SLERP + 三次时间律（rot=None 时恒定）
        if rot is None or omega < _EPS_OMEGA:
            quat = quat0.copy()
            angular = np.zeros(3)
        else:
            r1, r2, r3 = rot
            s_r = r1 * u + r2 * u ** 2 + r3 * u ** 3
            s_r = min(max(s_r, -0.5), 1.5)               # 数值保险：插值参数外扩限幅
            sd_r = (r1 + 2.0 * r2 * u + 3.0 * r3 * u ** 2) / T
            quat = slerp(quat0, quat1, s_r)              # slerp 返回已归一化单位四元数
            angular = 2.0 * omega * sd_r * e_hat
        return TrajFrame(
            time=float(t),
            pose=Pose(position=x0 + s_p * dx, orientation=quat),
            twist=Twist(linear=dx * sd_p, angular=angular),
        )
