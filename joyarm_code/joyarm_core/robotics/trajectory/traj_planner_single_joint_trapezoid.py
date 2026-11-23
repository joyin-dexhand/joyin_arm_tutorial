"""SingleJointTrapezoidTrajPlanner —— 到单点关节目标的梯形速度规划

1. 目标帧有效性判断：target 须为单帧且 `q` 非 None、维度与 `home_arm` 一致。
2. 规划器的工作原理：由当前 `(q0, dq0)` 到目标 `(q1, dq1)`，在限加速度 `a` 与限巡航速度 `v_max` 下解「匀变速 - 匀速巡航 - 匀变速」三段梯形段。
3. 无效与故障时保底：目标无效则维持当前状态，状态获取失败时发布为 home_arm；目标已过期则直接发布终点状态；
   v_max/a 维度不符与时长拓展后仍无可行解时维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["SingleJointTrapezoidTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_joint_trapezoid")

_TOL = 1e-9                                              # 可行性容差（情形区间端点）
_EPS = 1e-12                                             # 二次判别式负值容忍（三角形边界双根的浮点舍入）


def _brake_term(v, v_end, a):
    """位移方程的匀变速修正项 `(v−v_end)|v−v_end|/(2a)`。"""
    d = v - v_end
    return d * np.abs(d) / (2.0 * a)


def _feasible(v, dq0, dq1, v_lo, v_hi, v_max, aT):
    """候选巡航速度 `V` 三重可行性：落区间 `[v_lo, v_hi]`、`|V|<=v_max`、`tau1+tau3<=1`。"""
    tau_sum = (np.abs(v - dq0) + np.abs(v - dq1)) / aT
    return (np.isfinite(v)
            & (v >= v_lo - _TOL) & (v <= v_hi + _TOL)
            & (np.abs(v) <= v_max + _TOL)
            & (tau_sum <= 1.0 + _TOL))


def _solve_cruise(dq0, dq1, dth, T, v_max, a):
    """四类情形解各关节巡航速度 `V`，固定顺序求解并取首个可行情形。

    dq0/dq1/dth/T/v_max/a 为起终点速度、位移、时长、巡航上限、加速度幅值；
    返回 (V, tau1, tau3, a1, a3)，无可行解时关节 V 为 NaN。
    """
    aT = a * T
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    V = np.full_like(dq0, np.nan)
    # 情形一（匀速最大 V>=dq0 且 V>=dq1）：二次方程取小根（大根必违背 tau1+tau3<=1）
    b, c = aT + S, a * dth + Q
    disc = b * b - 4.0 * c
    real = disc >= -_EPS * (b * b + np.abs(c) + 1.0)     # 双根边界的浮点舍入容忍
    v1 = 0.5 * (b - np.sqrt(np.maximum(disc, 0.0)))
    ok = np.isnan(V) & real & _feasible(v1, dq0, dq1, hi, np.inf, v_max, aT)
    V = np.where(ok, v1, V)
    # 情形二（匀速最小 V<=dq0 且 V<=dq1）：二次方程取大根（小根必违 tau1+tau3<=1）
    b, c = aT - S, Q - a * dth
    disc = b * b - 4.0 * c
    real = disc >= -_EPS * (b * b + np.abs(c) + 1.0)
    v2 = 0.5 * (-b + np.sqrt(np.maximum(disc, 0.0)))
    ok = np.isnan(V) & real & _feasible(v2, dq0, dq1, -np.inf, lo, v_max, aT)
    V = np.where(ok, v2, V)
    # 情形三（居中单调升 dq0<=V<=dq1）：一次方程，分母为零（aT==dq1−dq0）无解
    d = dq1 - dq0
    den = 2.0 * (aT - d)
    v3 = np.where(den != 0.0, (2.0 * a * dth - d * S) / np.where(den != 0.0, den, 1.0), np.nan)
    ok = np.isnan(V) & _feasible(v3, dq0, dq1, dq0, dq1, v_max, aT)
    V = np.where(ok, v3, V)
    # 情形四（居中单调降 dq1<=V<=dq0）：一次方程，分母为零（aT==dq0−dq1）无解
    d = dq0 - dq1
    den = 2.0 * (aT - d)
    v4 = np.where(den != 0.0, (2.0 * a * dth - d * S) / np.where(den != 0.0, den, 1.0), np.nan)
    ok = np.isnan(V) & _feasible(v4, dq0, dq1, dq1, dq0, v_max, aT)
    V = np.where(ok, v4, V)
    tau1 = np.abs(V - dq0) / aT
    tau3 = np.abs(V - dq1) / aT
    a1 = np.where(V >= dq0, a, -a)
    a3 = np.where(dq1 >= V, a, -a)
    return V, tau1, tau3, a1, a3


def _min_duration(dq0, dq1, dth, v_max, a):
    """逐关节最短时限 `T_min`：三角形解，巡航速度超限时卡位反解。

    dq0/dq1/dth/T/v_max/a 为起终点速度、位移、时长、巡航上限、加速度幅值；返回 (n,) 最短时限（s）；
    顺行/逆行三角形至多一者有效，均无效关节返回 `-inf`（理论上不出现）。
    """
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    # 顺行三角形（峰值居大 V*>=max(dq0,dq1)，须 aΔθ+Q>=0）；|V*| 超限则卡位反解
    vf2 = a * dth + Q
    vf = np.sqrt(np.maximum(vf2, 0.0))
    ok_f = (vf2 >= 0.0) & (vf >= hi - _TOL)
    t_f = np.where(vf <= v_max + _TOL, (2.0 * vf - S) / a,
                   (dth + _brake_term(v_max, dq0, a) + _brake_term(v_max, dq1, a)) / v_max)
    # 逆行三角形（峰值居小 V*<=min(dq0,dq1)，须 Q−aΔθ>=0）；|V*| 超限则卡位反解
    vr2 = Q - a * dth
    vr = -np.sqrt(np.maximum(vr2, 0.0))
    ok_r = (vr2 >= 0.0) & (vr <= lo + _TOL)
    t_r = np.where(-vr <= v_max + _TOL, (S - 2.0 * vr) / a,
                   (dth + _brake_term(-v_max, dq0, a) + _brake_term(-v_max, dq1, a)) / -v_max)
    return np.maximum(np.where(ok_f, t_f, -np.inf), np.where(ok_r, t_r, -np.inf))


def _as_joint_list(name, val):
    """构造参数转逐关节列表（由 cfg.robotics 配置）。"""
    scalar = np.ndim(val) == 0
    arr = np.atleast_1d(np.asarray(val, dtype=float)).reshape(-1)
    if scalar or not (arr.size and bool(np.all(np.isfinite(arr) & (arr > 0.0)))):
        raise ValueError(
            "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
            f"__init__：{name} 须为正有限的关节维度列表（收到 {val if scalar else arr.tolist()}）；请检查 config")
    return arr


# 规划的梯形速度段（发布后禁止原地修改）：(t0, T, q0, q1, dq0, dq1, V, tau1, tau3, a1, a3)
# V 为巡航速度，tau1/tau3 为首末匀变速段归一化时长，a1/a3 = a 或 -a
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                 np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# 无效目标/规划失败时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class SingleJointTrapezoidTrajPlanner(TrajPlanner):

    def __init__(self, v_max, a):
        """构造：注入巡航速度上限 `v_max` 与加速度幅值 `a`（由 cfg 逐关节配置）。"""
        self._v_max = _as_joint_list("v_max", v_max)
        self._a = _as_joint_list("a", a)
        self._seg: Optional[_Segment] = None             # 当前梯形段
        self._hold: Optional[_Hold] = None               # 维持当前状态的保持帧

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：求解限加速度与限巡航速度的梯形速度段。

        先进行目标帧有效性判断；有效时四情形解各关节巡航速度 V、固定顺序求解并取首个可行解，无可行解时逐关节解最短时限后重解。
        目标无效则维持当前状态；目标已过期则直接发布终点状态；v_max/a 维度不符与拓展后仍无可行解均维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象。
        :param target: 目标帧，须单帧且 `q` 非 None、有限、维度与 `home_arm` 一致、time 有效。
        :return: 正常规划、目标无效或 v_max/a 维度不符维持当前状态、已过期直接发布终点状态与拓展后仍无解 hold 时均返回 `True`；非规划类意外情况则 warn 保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（目标无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        q1: Optional[np.ndarray] = None
        fault = ""                                       # 目标帧的无效原因
        if len(targets) == 1 and targets[0].q is not None:
            tq = np.asarray(targets[0].q, dtype=float).reshape(-1)
            if tq.size != home_arm.size:
                fault = f"q 维度 {tq.size} 与 home_arm 维度 {home_arm.size} 不符"
            elif not bool(np.all(np.isfinite(tq))):
                fault = "q 含非有限值（NaN/inf）"
            else:
                q1 = tq
        elif len(targets) == 1:
            fault = "q 为 None"
        elif len(targets) > 1:
            fault = f"目标帧数 {len(targets)} > 1，不支持多帧"
        elif not targets:
            fault = "目标为空"
        t_goal = targets[0].time if targets else None    # 多帧情形只用首帧
        now = _time.time()
        if t_goal is not None and not bool(np.isfinite(float(t_goal))):
            t_goal = None
        zeros = np.zeros_like(home_arm)
        # time 无效
        if not fault and targets and t_goal is None:
            fault = "目标 time 无效（None/非有限）"
        if fault:
            # 帧无效：维持当前状态（hold 当前 q/dq）
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner.plan："
                f"目标帧无效（{fault}），已维持当前状态（hold 当前 q/dq）；请写入 q 与 time 有效的单帧目标")
            st = arm.get_state_arm()
            if st is not None:
                qh = np.asarray(st.q, dtype=float).reshape(-1)
                tau_raw = getattr(st, "tau", None)       # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
                tau_h = None if tau_raw is None or np.size(tau_raw) != qh.size \
                    else np.asarray(tau_raw, dtype=float).reshape(-1)
                self._seg = None
                self._hold = (qh.copy(), np.asarray(st.dq, dtype=float).reshape(-1).copy(),
                              np.zeros_like(qh), tau_h)
                return True
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或离线试规划），取不到当前状态，已回退直接发布终点状态 home_arm 并返回 True")
            # 取不到状态：直接发布终点状态 home_arm
            self._seg = (now, 0.0, home_arm.copy(), home_arm.copy(), zeros.copy(), zeros.copy(),
                         zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())
            return True
        if float(t_goal) <= now:
            # 已过期：直接发布终点状态（维持终点状态）
            self._seg = (now, 0.0, q1.copy(), q1.copy(), zeros.copy(), zeros.copy(),
                         zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或读取失败），无法获取规划起点，本次不发布（保留上次轨迹）")
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        dq1 = zeros if targets[0].dq is None \
            else np.asarray(targets[0].dq, dtype=float).reshape(-1)

        # ============ 3. 解巡航速度 ============
        if self._v_max.size != home_arm.size or self._a.size != home_arm.size:
            # v_max/a 维度与关节不符（须逐关节配置）：降级维持当前状态
            tau_raw = getattr(st, "tau", None)           # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
            tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                else np.asarray(tau_raw, dtype=float).reshape(-1)
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner.plan："
                f"v_max/a 长度（{self._v_max.size}/{self._a.size}）与关节维数 {home_arm.size} 不符，回退为维持当前状态（hold 当前 q/dq）；请检查 config")
            self._seg = None
            self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
            return True
        v_max = self._v_max
        a = self._a
        dth = q1 - q0
        T = float(t_goal) - now                          # 此处 T > 0
        V, tau1, tau3, a1, a3 = _solve_cruise(dq0, dq1, dth, T, v_max, a)

        # ============ 4. 最短时限拓展重解 ============
        if not np.all(np.isfinite(V)):
            # T 过短（部分关节无可行解）：逐关节解最短时限拓展 T 后重解
            t_min = float(np.max(_min_duration(dq0, dq1, dth, v_max, a)))
            t_new = max(T, t_min)
            if t_new <= T:                               # 浮点边界：微增保证重解可行
                t_new = T + max(1e-12, 1e-12 * T)
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                f"plan：期望时长 T={T:.6f}s 过短（梯形无可行解），已拓展为 T={t_new:.6f}s；请增大目标帧 time ")
            T = t_new
            V, tau1, tau3, a1, a3 = _solve_cruise(dq0, dq1, dth, T, v_max, a)
        if not np.all(np.isfinite(V)):
            # 拓展后仍无解（异常输入组合）：规划失败，回退维持当前状态（hold 当前 q/dq）
            tau_raw = getattr(st, "tau", None)     
            tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                else np.asarray(tau_raw, dtype=float).reshape(-1)
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                "plan：时长拓展后仍无可行梯形解（异常输入组合），已回退维持当前状态（hold 当前 q/dq）")
            self._seg = None
            self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
            return True

        # ============ 5. 打包发布 ============
        self._seg = (now, T, q0.copy(), q1.copy(), dq0.copy(), dq1.copy(),
                     V.copy(), tau1.copy(), tau3.copy(), a1.copy(), a3.copy())
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间在梯形三区段上求值。

        按首匀变速 / 巡航 / 末匀变速分段求 q/dq/ddq、超出终点保持末状态；
        `T<=0.01`视为已到达，直发终点位置、dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 无效目标/规划失败后维持当前状态，返回保持帧
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError("traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, T, q0, q1, dq0, dq1, V, tau1, tau3, a1, a3 = self._seg
        if T <= 0.01:
            # T=0 恒定段（直接发布终点状态）或时长过短段：直发终点，避免 T 作为小分母
            return TrajFrame(time=float(t), q=q1.copy(), dq=np.zeros_like(q1), ddq=np.zeros_like(q1))
        tau = min(max((float(t) - t0) / T, 0.0), 1.0)    # 归一化时间 τ=(t−t0)/T ∈ [0, 1]
        rem = 1.0 - tau                                  # 末段自终点回溯的归一化时长
        cond = [tau <= tau1, rem <= tau3]                # 首段 / 末段命中条件
        # 三区段求 q：首匀变速段 / 末匀变速段（cond 命中项），否则为中间巡航段（default）
        q = np.select(cond, [
            q0 + T * dq0 * tau + 0.5 * a1 * T ** 2 * tau ** 2,
            q1 - T * dq1 * rem + 0.5 * a3 * T ** 2 * rem ** 2,
        ], default=q0 + T * ((dq0 + V) / 2.0 * tau1 + V * (tau - tau1)))
        dq = np.select(cond, [
            dq0 + a1 * T * tau,
            dq1 - a3 * T * rem,
        ], default=V)
        ddq = np.select(cond, [a1, a3], default=np.zeros_like(q0))
        return TrajFrame(time=float(t), q=q, dq=dq, ddq=ddq)
