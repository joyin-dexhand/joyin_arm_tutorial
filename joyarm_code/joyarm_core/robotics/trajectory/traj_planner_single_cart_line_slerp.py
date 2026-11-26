"""SingleCartLineSlerpTrajPlanner —— 到单点笛卡尔目标的直线加球面插值规划

1. 目标帧有效性判断：target 须为单帧且 `pose` 完整有限（position 3 维、orientation 4 维、姿态范数非 0）。
2. `_plan`工作原理：位置走直线、姿态走 SLERP（取负保最短弧、两姿态相同则恒定），各配三次时间律，端点速率取线/角速度在直线方向或转轴上的投影。
3. 无效与故障时保底：目标无效则维持当前状态；目标帧已过期时直接发布终点状态。
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.transforms import quat_conj, quat_mul, slerp
from ...utils.types import Pose, TrajFrame, Twist

__all__ = ["SingleCartLineSlerpTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_cart_line_slerp")

_EPS_OMEGA = 1e-9                                        # 两姿态视为相同的球心角下限（姿态恒定）
_EPS_LEN2 = 1e-18                                        # 直线长度平方下限（位置恒定）
_EPS_QUAT = 1e-12                                        # 姿态四元数范数下限（低于判目标无效）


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


def _cubic_s(T: float, s0dot: float, s1dot: float) -> Tuple[float, float, float]:
    """s(τ) 的三次系数（s(0)=0、s(1)=1、端点速率 s0dot/s1dot，取 θ0=0、θ1=1）。"""
    return (T * s0dot, 3.0 - T * (2.0 * s0dot + s1dot), T * (s0dot + s1dot) - 2.0)


# 规划的复合段（发布后禁止原地修改）：(t0, T, x0, x1, (b1, b2, b3), quat0, quat1, omega, e_hat, rot_coef)
# (b1, b2, b3) 为位置时间律系数，rot_coef 为姿态时间律系数（None = 两姿态相同，恒定 quat0）
# s(τ)=b1·τ+b2·τ²+b3·τ³，ṡ=(b1+2b2τ+3b3τ²)/T
_Segment = Tuple[float, float, np.ndarray, np.ndarray, Tuple[float, float, float],
                 np.ndarray, np.ndarray, float, np.ndarray, Optional[Tuple[float, float, float]]]

# 帧无效时维持当前状态的保持帧（发布后禁止原地修改）：(pose, twist)（当前位姿与速度）
_Hold = Tuple[Pose, Twist]


class SingleCartLineSlerpTrajPlanner(TrajPlanner):

    def __init__(self):
        """初始化本类缓存。"""
        super().__init__()
        self._seg: Optional[_Segment] = None             # 当前复合段
        self._hold: Optional[_Hold] = None               # 帧无效时的保持帧

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：解位置直线与姿态 SLERP 的时间律系数，由基类 `plan` 调用。

        目标帧有效时位置走直线、姿态走 SLERP，各配三次时间律，端点速率取线/角速度在直线方向或转轴上的投影；
        帧无效则维持当前状态（经基类 `_hold_pose` 取）、已过期则直接发布终点状态。

        :param arm: 机械臂对象。
        :param target: 目标帧，须单帧且 `pose` 完整有限（`twist.angular` 为终点角速度，缺省 0）。
        :param now: 本拍统一时刻（绝对 Unix 秒）。
        :return: 正常规划、帧无效维持当前状态与已过期直发终点时均返回 `True`；
                取不到起点/保持帧则本次规划失败，保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（目标无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        x1: Optional[np.ndarray] = None
        ori1: Optional[np.ndarray] = None
        fault = ""                                       # 无效的原因
        if len(targets) == 1 and targets[0].pose is not None:
            pos = np.asarray(targets[0].pose.position, dtype=float).reshape(-1)
            ori = np.asarray(targets[0].pose.orientation, dtype=float).reshape(-1)
            if pos.size != 3 or ori.size != 4:
                fault = f"position/orientation 维度 {pos.size}/{ori.size} 应为 3/4"
            elif not (bool(np.all(np.isfinite(pos))) and bool(np.all(np.isfinite(ori)))):
                fault = "pose 含非有限值（NaN/inf）"
            elif float(np.linalg.norm(ori)) < _EPS_QUAT:
                fault = "姿态四元数范数为 0"
            else:
                x1, ori1 = pos, ori
        elif len(targets) == 1:
            fault = "pose 为 None"
        elif len(targets) > 1:
            fault = f"目标帧数 {len(targets)} > 1，不支持多帧"
        elif not targets:
            fault = "目标为空"
        t_goal = targets[0].time if targets else None    # 多帧情形亦只用首帧 time
        if t_goal is not None and not bool(np.isfinite(float(t_goal))):
            t_goal = None
        # time 无效
        if not fault and targets and t_goal is None:
            fault = "目标 time 无效（None/非有限）"
        if fault:
            # 帧无效：维持当前状态（hold 当前位姿与速度）——取实时状态
            hold = self._hold_pose(arm, now)             # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner.plan："
                f"目标帧无效（{fault}），已维持当前状态（hold 当前位姿与速度）；请写入 pose 有效的单帧目标")
            self._hold = hold                            # 保持帧：位姿与速度取实时状态
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True
        if float(t_goal) <= now + self._expired_tol:
            # 已过期：直接发布终点状态
            quat1 = ori1 / np.linalg.norm(ori1)          # 数值保险：四元数归一
            zeros = np.zeros(3)
            self._seg = (now, 0.0, x1.copy(), x1.copy(), (0.0, 0.0, 0.0),
                         quat1.copy(), quat1.copy(), 0.0, zeros, None)
            return True

        # ============ 2. 取规划起点 ============
        start = self._start_pose(arm, now)
        if start is None:
            return False

        # ============ 3. 起点位姿与速度投影 ============
        x0 = np.asarray(start.pose.position, dtype=float).reshape(-1)
        quat0 = np.asarray(start.pose.orientation, dtype=float).reshape(-1)
        quat0 = quat0 / np.linalg.norm(quat0)            # 数值保险：四元数归一
        quat1 = ori1 / np.linalg.norm(ori1)              # 数值保险：四元数归一
        # 起点线速度 / 角速度（基座系）
        v_lin = np.asarray(start.twist.linear, dtype=float).reshape(-1)
        w_ang = np.asarray(start.twist.angular, dtype=float).reshape(-1)
        # 位置直线：起点速率取起点线速度在直线方向上的投影（终点取 0）
        dx = x1 - x0
        len2 = float(dx @ dx)
        s0dot = 0.0 if len2 < _EPS_LEN2 else float(v_lin @ dx) / len2

        # ============ 4. 姿态对与端点速率 ============
        # 姿态 SLERP：_attitude 给出最短弧终点、转轴 ê 与球心角 Ω
        quat1, e_hat, omega = _attitude(quat0, quat1)
        r0dot = r1dot = 0.0
        rotating = omega >= _EPS_OMEGA                   # False = 两姿态相同（恒定 quat0）
        if rotating:
            r0dot = float(w_ang @ e_hat) / (2.0 * omega)
            w1 = None
            if targets[0].twist is not None and targets[0].twist.angular is not None:
                w1 = np.asarray(targets[0].twist.angular, dtype=float).reshape(-1)
            r1dot = 0.0 if w1 is None else float(w1 @ e_hat) / (2.0 * omega)

        # ============ 5. 时间律系数 ============
        T = float(t_goal) - now                          # 过期分支已拦截，此处 T > 0
        pos_coef = _cubic_s(T, s0dot, 0.0)
        rot_coef = _cubic_s(T, r0dot, r1dot) if rotating else None

        # ============ 6. 打包发布 ============
        self._seg = (now, T, x0.copy(), x1.copy(), pos_coef,
                     quat0.copy(), quat1.copy(), omega, e_hat.copy(), rot_coef)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求位置直线与姿态 SLERP 的值。

        两条三次时间律按归一化 `τ=(t−t0)/T` 求值，超出末端时刻保持末端状态；
        两姿态相同时恒定零角速；`T≤_expired_tol` 视为已到达，直发终点位姿与零速度。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose 为位置直线 + SLERP 姿态，twist 为线/角速度，不含关节参考）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 帧无效后返回保持帧
                p_h, v_h = self._hold
                return TrajFrame(time=float(t),
                                 pose=Pose(position=p_h.position.copy(),
                                           orientation=p_h.orientation.copy()),
                                 twist=Twist(linear=v_h.linear.copy(), angular=v_h.angular.copy()))
            raise RuntimeError("traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, T, x0, x1, (b1, b2, b3), quat0, quat1, omega, e_hat, rot_coef = self._seg
        if T <= self._expired_tol:
            # T=0 恒定段或时长过短段：直发终点，避免小分母
            return TrajFrame(time=float(t), pose=Pose(position=x1.copy(), orientation=quat1.copy()),
                             twist=Twist(linear=np.zeros(3), angular=np.zeros(3)))
        tau = min(max(float(t) - t0, 0.0), T) / T        # 归一化时间 τ=(t−t0)/T ∈ [0, 1]
        # 位置：直线 + 三次时间律
        s_p = b1 * tau + b2 * tau ** 2 + b3 * tau ** 3
        sd_p = (b1 + 2.0 * b2 * tau + 3.0 * b3 * tau ** 2) / T
        dx = x1 - x0
        # 姿态：SLERP + 三次时间律（rot_coef 为 None 时恒定）
        if rot_coef is None or omega < _EPS_OMEGA:
            quat = quat0.copy()
            angular = np.zeros(3)
        else:
            r1, r2, r3 = rot_coef
            s_r = r1 * tau + r2 * tau ** 2 + r3 * tau ** 3
            s_r = min(max(s_r, -0.5), 1.5)               # 数值保险：插值参数外扩限幅
            sd_r = (r1 + 2.0 * r2 * tau + 3.0 * r3 * tau ** 2) / T
            quat = slerp(quat0, quat1, s_r)              # slerp 返回已归一化单位四元数
            angular = 2.0 * omega * sd_r * e_hat
        return TrajFrame(
            time=float(t),
            pose=Pose(position=x0 + s_p * dx, orientation=quat),
            twist=Twist(linear=dx * sd_p, angular=angular),
        )
