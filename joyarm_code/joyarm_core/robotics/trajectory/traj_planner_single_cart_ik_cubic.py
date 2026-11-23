"""SingleCartIkCubicTrajPlanner —— 到单点位姿目标的"位姿 IK + 关节三次"规划

1. 目标帧有效性判断：target 须为单帧且 `pose` 完整有限（position 3 维、orientation 4 维）。
2. 规划器的工作原理：目标位姿经逆运动学换算为目标关节角 q1，IK 种子取实时关节角以取最近解；
   与实时 (q0, dq0)、终点 dq 组四个边界条件解关节空间三次多项式；采样输出关节 q/dq/ddq，不含末端参考。
3. 无效与故障时保底：目标无效则维持当前状态，状态获取失败时发布为 home_arm；目标已过期则直接发布终点状态；
   逆解不存在则维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["SingleCartIkCubicTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_cart_ik_cubic")


def _target_pose(targets: List[TrajFrame]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """提取单帧目标的位姿分量：pose 非空且 position/orientation 均有限 → (position, orientation)。"""
    if len(targets) != 1 or targets[0].pose is None:
        return None
    pos = np.asarray(targets[0].pose.position, dtype=float).reshape(-1)
    ori = np.asarray(targets[0].pose.orientation, dtype=float).reshape(-1)
    if pos.size != 3 or ori.size != 4:
        return None
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(ori))):
        return None
    return pos, ori


# 发布的三次段（不可变约定：发布后禁止原地修改）
# (t0, T, a0, a1, a2, a3)，a* 为 (n,) 归一化时间系数（自变量 τ=(t−t0)/T）
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# 目标无效/逆解不存在时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class SingleCartIkCubicTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：三次段缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前三次段（原子发布）
        self._hold: Optional[_Hold] = None               # 目标无效/逆解不存在时维持当前状态的保持帧

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单帧位姿目标 → IK（q0=实时关节角）→ 关节空间三次多项式。

        先做目标帧有效性判断；有效时以实时 q0 为 IK 种子解出目标关节角 q1，再与 (q0, dq0)、dq1 组四边界条件解三次系数后原子发布。
        目标无效则维持当前状态；目标已过期则直接发布终点状态；逆解不存在则维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点读 `get_state_arm()`，IK 走 `solve_ikine`）。
        :param target: 目标帧，单点或序列——仅取单帧的 `pose` 与 `dq`（终点速度缺省 0）。
        :return: 正常规划、目标无效维持当前状态、已过期直接发布终点状态与逆解不存在 hold 时均返回 `True`；
            非规划类意外情况则 warn 保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（目标无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        now = _time.time()
        pose = _target_pose(targets)
        fault = ""                                       # 目标无效原因（空 = 目标有效）
        if not targets:
            fault = "目标为空"
        elif len(targets) > 1:
            fault = f"目标帧数为 {len(targets)}（仅支持单帧且 pose 有效）"
        elif pose is None:
            fault = "pose 为 None 或分量缺失/非有限"
        t_goal = targets[0].time if targets else None
        if t_goal is not None and not bool(np.isfinite(float(t_goal))):
            t_goal = None
        q1: Optional[np.ndarray] = None
        # time 无效并入无效目标，不得静默选定段时长
        if not fault and targets and t_goal is None:
            fault = "目标 time 无效（None/非有限）"
        if fault:
            # 目标无效：维持当前状态（hold 当前 q/dq）
            logger.warning(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan："
                f"目标帧无效（{fault}），已维持当前状态（hold 当前 q/dq）；"
                "请写入 pose 与 time 有效的单帧目标")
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
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或离线试规划），取不到当前状态，"
                "已退回直接发布终点状态 home_arm 并返回 True")
            # 取不到状态：退回直接发布终点状态 home_arm
            zeros = np.zeros_like(home_arm)
            self._seg = (now, 0.0, home_arm.copy(), zeros, zeros, zeros)
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)

        # ============ 3. 逆解目标关节角 ============
        res = arm.solve_ikine(targets[0].pose, q0=q0)
        if not res.success:
            tau_raw = getattr(st, "tau", None)           # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
            tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                else np.asarray(tau_raw, dtype=float).reshape(-1)
            logger.warning(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan："
                f"目标位姿逆解不存在（残差 {res.err:.3g}），已回退维持当前状态（hold 当前 q/dq）")
            self._seg = None
            self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
            return True
        q1 = np.asarray(res.q, dtype=float).reshape(-1)

        # ============ 4. 过期判断与三次系数 ============
        if float(t_goal) <= now:
            # 已过期：直接发布终点状态 q1
            zeros = np.zeros_like(home_arm)
            self._seg = (now, 0.0, q1.copy(), zeros, zeros, zeros)
            return True
        dq1 = np.zeros_like(q1) if targets[0].dq is None \
            else np.asarray(targets[0].dq, dtype=float).reshape(-1)
        T = float(t_goal) - now                          # 已过期分支已拦截，此处 T > 0
        delta = q1 - q0
        a0 = q0
        a1 = dq0 * T
        a2 = 3.0 * delta - (2.0 * dq0 + dq1) * T
        a3 = -2.0 * delta + (dq0 + dq1) * T

        # ============ 5. 打包发布 ============
        self._seg = (now, T, a0.copy(), a1, a2, a3)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求归一化三次多项式的值。

        归一化 `τ=(t−t0)/T` 代入多项式求 q/dq/ddq，超出末端时刻保持末状态；
        `T<=0.01`直发终点位置、dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq，不含末端参考）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 目标无效/逆解不存在后维持当前状态，返回保持帧
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, T, a0, a1, a2, a3 = self._seg
        if T <= 0.01:
            # T=0 恒定段（直发/过期）或时长过短段：直发终点，避免小分母
            return TrajFrame(time=float(t), q=a0 + a1 + a2 + a3, dq=np.zeros_like(a0), ddq=np.zeros_like(a0))
        tau = min(max(float(t) - t0, 0.0), T) / T        # 归一化时间 τ=(t−t0)/T ∈ [0, 1]
        return TrajFrame(
            time=float(t),
            q=a0 + a1 * tau + a2 * tau ** 2 + a3 * tau ** 3,
            dq=(a1 + 2.0 * a2 * tau + 3.0 * a3 * tau ** 2) / T,
            ddq=(2.0 * a2 + 6.0 * a3 * tau) / T ** 2,
        )
