"""SingleJointDirectTrajPlanner —— 到单点关节目标的关节指令直发

1. 目标帧有效性判断：target 须为单帧；`q` 非 None、维度与 `home_arm` 一致且数值有限。
2. 规划器的工作原理：目标帧有效时，该帧的 q/dq/ddq/tau 原样透传。
3. 无效与故障时保底：帧无效（帧数非 1、q None/维度不符/非有限）则直发 home_arm 恒定段。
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

        先进行目标帧有效性判断：有效时 q/dq/ddq/tau 原样透传；无效时直发 home_arm 返回 True。

        :param arm: 机械臂对象。
        :param target: 目标帧，须为单帧、非空、q 维度与 `home_arm` 一致。
        :return: 有效透传、帧无效直发 home_arm 均返回 `True`。其他非规划异常保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（无效直发 home） ============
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
            # 帧无效：直发 home_arm（dq/ddq/tau 置 None）
            logger.warning(
                "traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.plan："
                f"目标帧无效（{fault}），已直发 home_arm 并返回 True；请写入 q 非 None、有限且维度与 home_arm 一致的单帧关节目标")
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
            raise RuntimeError(
                "traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.sample：尚未规划（先经 plan 规划）")
        return TrajFrame(time=float(t), q=self._target_q, dq=self._target_dq, ddq=self._target_ddq, tau=self._target_tau)
