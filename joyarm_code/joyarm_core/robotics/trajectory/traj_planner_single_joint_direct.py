"""SingleJointDirectTrajPlanner —— 单目标帧关节空间的关节指令直传

1. 目标帧有效性判断：target 须为单帧；`q` 非 None、维度与 `home_arm` 一致且数值有限。
2. 规划器的工作原理：有效时该帧的 q/dq/ddq/tau 原样透传。
3. 无效与故障时保底：帧为空时视为空闲，发布 q_home；帧无效时保留上次轨迹并返回 False。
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
        
        先进行目标帧有效性判断；有效时 q/dq/ddq/tau 原样透传；空目标视为空闲发布 q_home；帧无效则保留上次轨迹并返回 False。

        :param arm: 机械臂对象。
        :param target: 目标帧，须为单帧，且 q 维度与 `home_arm` 一致。
        :return: 目标帧有效且成功透传返回 `True`；空目标视为空闲发布 q_home 并返回 `True`；帧无效则保留上次轨迹并返回 `False`。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        q_home = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        q: Optional[np.ndarray] = None
        dq: Optional[np.ndarray] = None
        ddq: Optional[np.ndarray] = None
        tau: Optional[np.ndarray] = None
        fault = ""                                       # 单帧目标的无效原因
        if len(targets) == 1 and targets[0].q is not None:
            tq = np.asarray(targets[0].q, dtype=float).reshape(-1)
            if tq.size != q_home.size:
                fault = f"q 维度 {tq.size} 与 home_arm 维度 {q_home.size} 不符"
            elif not bool(np.all(np.isfinite(tq))):
                fault = "q 含非有限值（NaN/inf）"
            else:
                q = tq
                dq = np.asarray(targets[0].dq, dtype=float).reshape(-1) if targets[0].dq is not None else None
                ddq = np.asarray(targets[0].ddq, dtype=float).reshape(-1) if targets[0].ddq is not None else None
                tau = np.asarray(targets[0].tau, dtype=float).reshape(-1) if targets[0].tau is not None else None
        elif len(targets) == 1:
            fault = "q 为 None"
        if len(targets) > 1:
            logger.warning(
                "traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.plan："
                f"目标帧数为 {len(targets)}，不支持多帧，本次保留上次轨迹；请每次只写一帧目标（set_target_trajframe 单帧）")
        if q is None and targets:
            # 给了帧但无效：不发布（保留上次轨迹）
            if len(targets) == 1:
                logger.warning(
                    "traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.plan："
                    f"单帧目标无效（{fault}），本次保留上次轨迹并返回 False；请写入 q 非 None、有限且维度与 home_arm 一致的单帧目标")
            return False
        # 拷贝后一次性整体原子发布；空目标视为空闲，发 q_home 保持
        if q is None:
            self._target_q = q_home.copy()
            self._target_dq = None
            self._target_ddq = None
            self._target_tau = None
        else:
            self._target_q = q.copy()
            self._target_dq = dq.copy() if dq is not None else None
            self._target_ddq = ddq.copy() if ddq is not None else None
            self._target_tau = tau.copy() if tau is not None else None
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：恒定输出直传帧
        
        关节指令使用已发布的 _target_q、_target_dq、_target_ddq、_target_tau。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq/tau，缺失为 None）。
        """
        if self._target_q is None:
            raise RuntimeError(
                "traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.sample：尚未规划（先经 plan 规划）")
        return TrajFrame(time=float(t), q=self._target_q, dq=self._target_dq, ddq=self._target_ddq, tau=self._target_tau)
