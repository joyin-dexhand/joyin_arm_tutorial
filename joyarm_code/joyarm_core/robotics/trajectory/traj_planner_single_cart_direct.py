"""SingleCartDirectTrajPlanner —— 到单点笛卡尔目标的末端位姿无规划直发

1. 目标帧有效性判断：target 须为单帧；`pose` 非 None、维度 3/4、数值有限且姿态四元数范数非 0。
2. `_plan`工作原理：目标帧有效时，该帧的 pose/twist 原样透传。
3. 无效与故障时回退：目标无效时维持当前状态。
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from . import TrajPlanner
from ...utils.types import Pose, TrajFrame, Twist

__all__ = ["SingleCartDirectTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_cart_direct")

_EPS_QUAT = 1e-12                                        # 姿态四元数范数下限


class SingleCartDirectTrajPlanner(TrajPlanner):

    def __init__(self):
        super().__init__()
        self._target_pose: Optional[Pose] = None         # 直传目标位姿
        self._target_twist: Optional[Twist] = None       # 直传目标速度

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：单目标帧笛卡尔空间的末端位姿直传，由基类 `plan` 调用。

        先做目标帧有效性判断：有效时 pose/twist 原样透传；帧无效则维持当前状态。

        :param arm: 机械臂对象。
        :param target: 目标帧序列（单帧）。
        :param now: 本拍统一时刻（绝对 Unix 秒）。
        :return: 有效透传、帧无效维持当前状态时均返回 `True`；取不到实时状态时本次规划失败，保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（目标无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        pose: Optional[Pose] = None
        twist: Optional[Twist] = None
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
                pose = targets[0].pose
                twist = targets[0].twist
        elif len(targets) == 1:
            fault = "pose 为 None"
        elif len(targets) > 1:
            fault = f"目标帧数 {len(targets)} > 1，不支持多帧"
        elif not targets:
            fault = "目标为空"
        if fault:
            # 帧无效：维持当前状态（hold 当前位姿与速度）
            hold = self._hold_pose(arm, now)             # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_single_cart_direct.py - SingleCartDirectTrajPlanner.plan："
                f"目标帧无效（{fault}），已维持当前状态（hold 当前位姿与速度）；请写入 pose 有效的单帧目标")
            self._target_pose = hold[0]                   # 保持帧：位姿与速度取实时状态
            self._target_twist = hold[1]
            return True

        # ============ 2. 透传发布 ============
        self._target_pose = Pose(position=np.asarray(pose.position, dtype=float).copy(),
                                 orientation=np.asarray(pose.orientation, dtype=float).copy())
        if twist is not None:
            self._target_twist = Twist(linear=np.asarray(twist.linear, dtype=float).copy(),
                                       angular=np.asarray(twist.angular, dtype=float).copy())
        else:
            self._target_twist = None
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：恒定输出直传帧。

        任意时刻返回规划时缓存的同一帧：目标帧有效时直传目标位姿与速度，帧无效时维持当前状态（当前位姿与速度）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose/twist）。
        """
        if self._target_pose is None:
            raise RuntimeError("traj_planner_single_cart_direct.py - SingleCartDirectTrajPlanner.sample：尚未规划（先经 plan 规划）")
        twist = None if self._target_twist is None else Twist(
            linear=self._target_twist.linear.copy(), angular=self._target_twist.angular.copy())
        return TrajFrame(time=float(t),
                         pose=Pose(position=self._target_pose.position.copy(),
                                   orientation=self._target_pose.orientation.copy()),
                         twist=twist)
