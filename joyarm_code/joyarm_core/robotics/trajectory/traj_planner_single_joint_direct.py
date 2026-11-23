"""SingleJointDirectTrajPlanner —— 到单点关节目标的关节指令直发

1. 目标帧有效性判断：target 须为单帧；`q` 非 None、维度与 `home_arm` 一致且数值有限。
2. 规划器的工作原理：目标帧有效时，该帧的 q/dq/ddq/tau 原样透传。
3. 无效与故障时保底：帧无效（帧数非 1、q None/维度不符/非有限）则维持当前状态，状态获取失败时发布为 home_arm。
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["SingleJointDirectTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_joint_direct")


class SingleJointDirectTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造。"""
        self._target_q: Optional[np.ndarray] = None 
        self._target_dq: Optional[np.ndarray] = None
        self._target_ddq: Optional[np.ndarray] = None 
        self._target_tau: Optional[np.ndarray] = None 

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单目标帧关节空间的关节指令直传。

        先做目标帧有效性判断：有效时 q/dq/ddq/tau 原样透传；帧无效则维持当前状态，状态获取失败时发布为 home_arm。

        :param arm: 机械臂对象。
        :param target: 目标帧，须为单帧、非空、q 维度与 `home_arm` 一致。
        :return: 有效透传、帧无效维持当前状态并返回 `True`。其他非规划异常保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（帧无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        q: Optional[np.ndarray] = None
        dq: Optional[np.ndarray] = None
        ddq: Optional[np.ndarray] = None
        tau: Optional[np.ndarray] = None
        fault = ""                                       # 无效的原因
        if len(targets) == 1 and targets[0].q is not None:
            tq = np.asarray(targets[0].q, dtype=float).reshape(-1)
            if tq.size != home_arm.size:
                fault = f"q 维度 {tq.size} 与 home_arm 维度 {home_arm.size} 不符"
            elif not bool(np.all(np.isfinite(tq))):
                fault = "q 含非有限值（NaN/inf）"
            else:
                q = tq
                dq = np.asarray(targets[0].dq, dtype=float).reshape(-1) if targets[0].dq is not None else None
                ddq = np.asarray(targets[0].ddq, dtype=float).reshape(-1) if targets[0].ddq is not None else None
                tau = np.asarray(targets[0].tau, dtype=float).reshape(-1) if targets[0].tau is not None else None
        elif len(targets) == 1:
            fault = "q 为 None"
        elif len(targets) > 1:
            fault = f"目标帧数 {len(targets)} > 1，不支持多帧"
        elif not targets:
            fault = "目标为空"
        if fault:
            # 帧无效：维持当前状态（hold 当前 q/dq）
            logger.warning(
                "traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.plan："
                f"目标帧无效（{fault}），已维持当前状态（hold 当前 q/dq）；"
                "请写入 q 非 None、有限且维度与 home_arm 一致的单帧关节目标")
            st = arm.get_state_arm()
            if st is not None:
                qh = np.asarray(st.q, dtype=float).reshape(-1)
                tau_raw = getattr(st, "tau", None)       # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
                tau_h = None if tau_raw is None or np.size(tau_raw) != qh.size \
                    else np.asarray(tau_raw, dtype=float).reshape(-1)
                self._target_q = qh.copy()
                self._target_dq = np.asarray(st.dq, dtype=float).reshape(-1).copy()
                self._target_ddq = None
                self._target_tau = tau_h
                return True
            logger.warning(
                "traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或离线试规划），获取当前状态失败，已回退发布 home_arm")
            # 获取状态失败：直接发布终点状态为 home_arm（dq/ddq/tau 置 None）
            self._target_q = home_arm.copy()
            self._target_dq = None
            self._target_ddq = None
            self._target_tau = None
            return True

        # ============ 2. 透传发布 ============
        # 拷贝后一次性整体原子发布
        self._target_q = q.copy()
        self._target_dq = dq.copy() if dq is not None else None
        self._target_ddq = ddq.copy() if ddq is not None else None
        self._target_tau = tau.copy() if tau is not None else None
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：恒定输出直传帧

        关节指令使用已发布的 _target_q、_target_dq、_target_ddq、_target_tau。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq/tau）。
        """
        if self._target_q is None:
            raise RuntimeError("traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.sample：尚未规划（先经 plan 规划）")
        return TrajFrame(time=float(t), q=self._target_q, dq=self._target_dq, ddq=self._target_ddq, tau=self._target_tau)
