"""SingleJointDirectTrajPlanner —— 到单点关节目标的关节指令直发

1. 目标帧有效性判断：target 须为单帧；`q` 非 None、维度与 `home_arm` 一致且数值有限。
2. `_plan`工作原理：目标帧有效时，该帧的 q/dq/ddq/tau 原样透传。
3. 无效与故障时保底：帧无效（帧数非 1、q None/维度不符/非有限）则维持当前状态。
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
        """初始化本类缓存。"""
        super().__init__()
        self._target_q: Optional[np.ndarray] = None 
        self._target_dq: Optional[np.ndarray] = None
        self._target_ddq: Optional[np.ndarray] = None 
        self._target_tau: Optional[np.ndarray] = None 

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：单目标帧关节空间的关节指令直传，由基类 `plan` 调用。

        先做目标帧有效性判断：有效时 q/dq/ddq/tau 原样透传；帧无效则维持当前状态（经基类 `_hold_joint` 取）。

        :param arm: 机械臂对象。
        :param target: 目标帧，须为单帧、非空、q 维度与 `home_arm` 一致。
        :param now: 本拍统一时刻（绝对 Unix 秒）；直传输出恒定、与时刻无关，本子类不消费该参数。
        :return: 有效透传、帧无效维持当前状态时均返回 `True`；取不到实时状态则本次规划失败，保留上次轨迹并返回 `False`。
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
            # 帧无效：维持当前状态（hold 当前 q/dq）——取实时状态，取不到则保留上次轨迹（本次规划失败）
            hold = self._hold_joint(arm)                 # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_single_joint_direct.py - SingleJointDirectTrajPlanner.plan："
                f"目标帧无效（{fault}），已维持当前状态（hold 当前 q/dq）；请写入有效的单帧关节目标")
            self._target_q = hold[0]                     # 保持帧：q/dq 取实时状态
            self._target_dq = hold[1]
            self._target_ddq = None
            self._target_tau = hold[3]
            return True

        # ============ 2. 透传发布 ============
        # 拷贝后逐属性赋值发布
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
