"""SingleJointQuinticTrajPlanner —— 到单点关节目标的五次多项式规划

1. 目标帧有效性判断：target 须为单帧且 `q` 非 None、维度与 `home_arm` 一致。
2. 规划器的工作原理：由当前 `(q0, dq0, ddq0)` 到目标 `(q1, dq1, ddq1)` 按起点、终点的位置、速度、加速度六个边界条件解五次多项式。
3. 无效与故障时保底：目标无效则维持当前状态，状态获取失败时发布为 home_arm；目标已过期则直接发布终点状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["SingleJointQuinticTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_joint_quintic")

# 规划的五次多项式段（发布后禁止原地修改）：(t0, T, a0, a1, a2, a3, a4, a5)
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray,
                 np.ndarray, np.ndarray, np.ndarray]

# 帧无效时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class SingleJointQuinticTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：五次段缓存置空（未 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前五次段
        self._hold: Optional[_Hold] = None               # 帧无效时维持当前状态的保持帧

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：解五次多项式系数。

        先做目标帧有效性判断；有效时按起点终点处的位置速度加速度六个约束解归一化五次多项式系数。
        目标无效则维持当前状态；目标已过期则直接发布终点状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象。
        :param target: 目标帧，须单帧且 `q` 非 None、有限、维度与 `home_arm` 一致、time 有效。
        :return: 正常规划、目标无效维持当前状态与已过期直接发布终点状态时均返回 `True`；非规划类意外情况则 warn 保留上次轨迹并返回 `False`。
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
        # time 无效
        if not fault and targets and t_goal is None:
            fault = "目标 time 无效（None/非有限）"
        if fault:
            # 帧无效：维持当前状态（hold 当前 q/dq）
            logger.warning(
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.plan："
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
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或离线试规划），取不到当前状态，已退回直接发布终点状态 home_arm 并返回 True")
            # 取不到状态：退回直接发布终点状态 home_arm
            zeros = np.zeros_like(home_arm)
            self._seg = (now, 0.0, home_arm.copy(), zeros, zeros, zeros, zeros, zeros)
            return True
        if float(t_goal) <= now:
            # 已过期：直接发布终点状态（维持终点状态）
            zeros = np.zeros_like(q1)
            self._seg = (now, 0.0, q1.copy(), zeros, zeros, zeros, zeros, zeros)
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或读取失败），无法获取规划起点，本次不发布（保留上次轨迹）并返回 False")
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        ddq0_raw = getattr(st, "ddq", None) 
        ddq0 = np.zeros_like(q0)
        if ddq0_raw is not None:
            ddq0 = np.asarray(ddq0_raw, dtype=float).reshape(-1)
        dq1 = np.zeros_like(q1)
        if targets[0].dq is not None:
            dq1 = np.asarray(targets[0].dq, dtype=float).reshape(-1)
        ddq1 = np.zeros_like(q1)
        if targets[0].ddq is not None:
            ddq1 = np.asarray(targets[0].ddq, dtype=float).reshape(-1)

        # ============ 3. 解五次系数 ============
        T = float(t_goal) - now                          # 过期分支已拦截，此处 T > 0
        delta = q1 - q0
        a0 = q0
        a1 = dq0 * T
        a2 = 0.5 * ddq0 * T ** 2
        a3 = 10.0 * delta - (6.0 * dq0 + 4.0 * dq1) * T + 0.5 * (ddq1 - 3.0 * ddq0) * T ** 2
        a4 = -15.0 * delta + (8.0 * dq0 + 7.0 * dq1) * T + 0.5 * (3.0 * ddq0 - 2.0 * ddq1) * T ** 2
        a5 = 6.0 * delta - 3.0 * (dq0 + dq1) * T + 0.5 * (ddq1 - ddq0) * T ** 2

        # ============ 4. 打包发布 ============
        self._seg = (now, T, a0.copy(), a1, a2, a3, a4, a5)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求归一化五次多项式的值。

        归一化 `τ=(t−t0)/T` 代入多项式求 q/dq/ddq；
        `T<=0.01`视为已到达，直发终点位置、dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 帧无效后维持当前状态，返回保持帧
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError("traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, T, a0, a1, a2, a3, a4, a5 = self._seg
        if T <= 0.01:
            # T=0 恒定段（直接发布终点状态）或时长过短段：直发终点，避免小分母
            return TrajFrame(time=float(t), q=a0 + a1 + a2 + a3 + a4 + a5,
                             dq=np.zeros_like(a0), ddq=np.zeros_like(a0))
        tau = min(max(float(t) - t0, 0.0), T) / T        # 归一化时间 τ=(t−t0)/T ∈ [0, 1]
        return TrajFrame(
            time=float(t),
            q=a0 + a1 * tau + a2 * tau ** 2 + a3 * tau ** 3 + a4 * tau ** 4 + a5 * tau ** 5,
            dq=(a1 + 2.0 * a2 * tau + 3.0 * a3 * tau ** 2 + 4.0 * a4 * tau ** 3 + 5.0 * a5 * tau ** 4) / T,
            ddq=(2.0 * a2 + 6.0 * a3 * tau + 12.0 * a4 * tau ** 2 + 20.0 * a5 * tau ** 3) / T ** 2,
        )
