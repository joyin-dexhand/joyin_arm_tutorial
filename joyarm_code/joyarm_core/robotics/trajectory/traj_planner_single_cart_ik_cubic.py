"""SingleCartIkCubicTrajPlanner —— 到单点笛卡尔目标的位姿逆解关节三次规划

1. 目标帧有效性判断：target 须为单帧且 `pose` 完整有限（position 3 维、orientation 4 维）。
2. `_plan`工作原理：目标位姿经逆运动学换算为目标关节角 q1（IK 种子取起点关节角以取最近解），与起点 (q0, dq0)、终点 dq1 组四个边界条件解关节空间三次多项式。
3. 无效与故障时保底：目标无效或逆解不存在则维持当前状态；目标帧已过期且逆解存在时直接发布终点状态。
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["SingleCartIkCubicTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_cart_ik_cubic")

# 规划的三次段（发布后禁止原地修改）：(t0, T, a0, a1, a2, a3)
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# 帧无效/逆解不存在时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class SingleCartIkCubicTrajPlanner(TrajPlanner):

    def __init__(self):
        """初始化本类缓存。"""
        super().__init__()
        self._seg: Optional[_Segment] = None             # 当前三次段
        self._hold: Optional[_Hold] = None               # 帧无效/逆解不存在时的保持帧

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：位姿 IK 后解关节三次多项式系数，由基类 `plan` 调用。

        目标帧有效且未过期时以起点 q0 为 IK 种子解出目标关节角 q1，再与 `(q0, dq0)`、终点 dq1 组四个约束解三次系数；
        帧无效与逆解不存在均维持当前状态（经基类 `_hold_joint` 取），已过期时以实时状态为种子逆解并直接发布终点状态。

        :param arm: 机械臂对象。
        :param target: 目标帧，须单帧且 `pose` 完整有限（`dq` 为终点速度，缺省 0）。
        :param now: 本拍统一时刻（绝对 Unix 秒）。
        :return: 正常规划、帧无效/逆解不存在维持当前状态与已过期直发终点时均返回 `True`；
                取不到起点/保持帧则本次规划失败，保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（目标无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        fault = ""                                       # 无效的原因
        if len(targets) == 1 and targets[0].pose is not None:
            pos = np.asarray(targets[0].pose.position, dtype=float).reshape(-1)
            ori = np.asarray(targets[0].pose.orientation, dtype=float).reshape(-1)
            if pos.size != 3 or ori.size != 4:
                fault = f"position/orientation 维度 {pos.size}/{ori.size} 应为 3/4"
            elif not (bool(np.all(np.isfinite(pos))) and bool(np.all(np.isfinite(ori)))):
                fault = "pose 含非有限值（NaN/inf）"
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
        # dq 无效
        if not fault and targets[0].dq is not None:
            dqv = np.asarray(targets[0].dq, dtype=float).reshape(-1)
            if dqv.size != home_arm.size:
                fault = f"dq 维度 {dqv.size} 与 home_arm 维度 {home_arm.size} 不符"
            elif not bool(np.all(np.isfinite(dqv))):
                fault = "dq 含非有限值（NaN/inf）"
        if fault:
            # 帧无效：维持当前状态（hold 当前 q/dq）——取实时状态
            hold = self._hold_joint(arm)                 # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan："
                f"目标帧无效（{fault}），已维持当前状态（hold 当前 q/dq）；请写入有效的单帧目标")
            self._hold = hold                            # 保持帧：q/dq 取实时状态
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True

        # ============ 2. 已过期目标直接发布终点状态 ============
        if float(t_goal) <= now + self._expired_tol:
            # 已过期：不取规划起点，逆解种子取实时状态（取不到传 None 交门面自选）
            st_rt = self._read_state(arm)                # 实时状态（仅作 IK 种子用）
            seed = None if st_rt is None else np.asarray(st_rt.q, dtype=float).reshape(-1)
            res = arm.solve_ikine(targets[0].pose, q0=seed)
            if not res.success:
                hold = self._hold_joint(arm)             # 取不到实时状态返回 None
                if hold is None:
                    return False
                logger.warning(
                    "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan："
                    f"目标位姿逆解不存在（残差 {res.err:.3g}），已回退维持当前状态（hold 当前 q/dq）")
                self._hold = hold                        # 保持帧：q/dq 取实时状态
                self._seg = None                         # 先存保持帧、再清旧轨迹
                return True
            q1 = np.asarray(res.q, dtype=float).reshape(-1)
            zeros = np.zeros_like(q1)
            self._seg = (now, 0.0, q1.copy(), zeros, zeros, zeros)
            return True

        # ============ 3. 取规划起点 ============
        st = self._start_joint(arm, now)
        if st is None:
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)

        # ============ 4. 逆解目标关节角 ============
        res = arm.solve_ikine(targets[0].pose, q0=q0)
        if not res.success:
            hold = self._hold_joint(arm)                 # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan："
                f"目标位姿逆解不存在（残差 {res.err:.3g}），已回退维持当前状态（hold 当前 q/dq）")
            self._hold = hold                            # 保持帧：q/dq 取实时状态
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True
        q1 = np.asarray(res.q, dtype=float).reshape(-1)

        # ============ 5. 解三次系数 ============
        dq1 = np.zeros_like(q1)
        if targets[0].dq is not None:
            dq1 = np.asarray(targets[0].dq, dtype=float).reshape(-1)
        T = float(t_goal) - now                          # 过期分支已拦截，此处 T > 0
        delta = q1 - q0
        a0 = q0
        a1 = dq0 * T
        a2 = 3.0 * delta - (2.0 * dq0 + dq1) * T
        a3 = -2.0 * delta + (dq0 + dq1) * T

        # ============ 6. 打包发布 ============
        self._seg = (now, T, a0.copy(), a1, a2, a3)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求归一化三次多项式的值。

        归一化 `τ=(t−t0)/T` 代入多项式求 q/dq/ddq，超出末端时刻保持末端状态；
        `T≤_expired_tol` 视为已到达，直发终点位置、dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 帧无效/逆解不存在后返回保持帧
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError("traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, T, a0, a1, a2, a3 = self._seg
        if T <= self._expired_tol:
            # T=0 恒定段或时长过短段：直发终点，避免小分母
            return TrajFrame(time=float(t), q=a0 + a1 + a2 + a3, dq=np.zeros_like(a0), ddq=np.zeros_like(a0))
        tau = min(max(float(t) - t0, 0.0), T) / T        # 归一化时间 τ=(t−t0)/T ∈ [0, 1]
        return TrajFrame(
            time=float(t),
            q=a0 + a1 * tau + a2 * tau ** 2 + a3 * tau ** 3,
            dq=(a1 + 2.0 * a2 * tau + 3.0 * a3 * tau ** 2) / T,
            ddq=(2.0 * a2 + 6.0 * a3 * tau) / T ** 2,
        )
