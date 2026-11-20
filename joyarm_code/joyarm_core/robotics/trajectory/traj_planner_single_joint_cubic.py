"""SingleJointCubicTrajPlanner —— 到单点关节目标的三次多项式规划

1. 目标帧有效性判断：target 须为单帧且 `q` 非 None、维度与 `home_arm` 一致。
2. 规划器的工作原理：由当前 `(q0, dq0)` 到目标 `(q1, dq1)` 按起点、终点的位置、速度四个边界条件解三次多项式。
3. 无效与故障时保底：帧无效（帧数非 1、q None/维度不符/非有限）则取 home_arm 为目标 q 值进行三次多项式计算；
   目标已过期（或 time 无效）则直接发布终点状态；
   其他非规划类意外情况（如取不到机械臂状态）则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["SingleJointCubicTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_joint_cubic")

# 规划的三次多项式段（发布后禁止原地修改）：(t0, T, a0, a1, a2, a3)
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class SingleJointCubicTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：三次段缓存置空（未 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：解三次多项式系数。

        先进行目标帧有效性判断；有效时按起点终点处的位置速度四个约束解归一化三次多项式系数。
        帧无效则取 home_arm 为目标 q 值进行三次多项式计算；目标已过期（或 time 无效）直接发布终点状态；
        取不到机械臂状态等非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象。
        :param target: 目标帧，须单帧且 `q` 非 None、有限、维度与 `home_arm` 一致、time 有效。
        :return: 正常规划与直接发布终点状态（帧无效取 home_arm 为目标、已过期）均返回 `True`；取不到机械臂状态等非规划类意外情况则 warn 保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（帧无效取 home_arm 为目标、过期直接发布终点状态） ============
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
        t_goal = targets[0].time if targets else None    # 多帧情形亦只用首帧 time
        now = _time.time()
        if t_goal is not None and not bool(np.isfinite(float(t_goal))):
            t_goal = None
        if fault:
            # 帧无效：取 home_arm 为目标 q 值继续规划（目标速度取 0）
            logger.warning(
                "traj_planner_single_joint_cubic.py - SingleJointCubicTrajPlanner.plan："
                f"目标帧无效（{fault}），取 home_arm 进行规划；请写入 q 非 None、有限且维度与 home_arm 一致的单帧目标")
            q1 = home_arm
        if t_goal is None and targets:
            # time 无效：无法定时长，直接发布终点状态
            logger.warning(
                "traj_planner_single_joint_cubic.py - SingleJointCubicTrajPlanner.plan："
                "目标 time 无效（None/非有限），直接发布终点状态；请经 set_target_joint 封装设置或补全 TrajFrame.time")
        if t_goal is None or float(t_goal) <= now:
            # time 无效/已过期/空目标：直接发布终点状态（维持终点状态）
            zeros = np.zeros_like(q1)
            self._seg = (now, 0.0, q1.copy(), zeros, zeros, zeros)
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_single_joint_cubic.py - SingleJointCubicTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或读取失败），无法获取规划起点，本次不发布（保留上次轨迹）并返回 False")
            # 分支 3：取不到当前状态——不发布（保留上次轨迹），返回 False
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        dq1 = np.zeros_like(q1)
        if not fault and targets[0].dq is not None:
            dq1 = np.asarray(targets[0].dq, dtype=float).reshape(-1)

        # ============ 3. 解三次系数 ============
        T = float(t_goal) - now                          # 过期分支已拦截，此处 T > 0
        delta = q1 - q0
        a0 = q0
        a1 = dq0 * T
        a2 = 3.0 * delta - (2.0 * dq0 + dq1) * T
        a3 = -2.0 * delta + (dq0 + dq1) * T

        # ============ 4. 打包发布 ============
        self._seg = (now, T, a0.copy(), a1, a2, a3)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求归一化三次多项式的值。

        归一化 `τ=(t−t0)/T` 代入多项式求 q/dq/ddq；
        `T<=0.01`直发终点状态、dq/ddq 为 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_single_joint_cubic.py - SingleJointCubicTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, T, a0, a1, a2, a3 = self._seg
        if T <= 0.01:
            # T=0 恒定段（直接发布终点状态）或时长过短段：直发终点，避免小分母
            return TrajFrame(time=float(t), q=a0 + a1 + a2 + a3, dq=np.zeros_like(a0), ddq=np.zeros_like(a0))
        tau = min(max(float(t) - t0, 0.0), T) / T        # 归一化时间 τ=(t−t0)/T ∈ [0, 1]
        return TrajFrame(
            time=float(t),
            q=a0 + a1 * tau + a2 * tau ** 2 + a3 * tau ** 3,
            dq=(a1 + 2.0 * a2 * tau + 3.0 * a3 * tau ** 2) / T,
            ddq=(2.0 * a2 + 6.0 * a3 * tau) / T ** 2,
        )
