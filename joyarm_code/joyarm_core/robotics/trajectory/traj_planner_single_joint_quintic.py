"""SingleJointQuinticTrajPlanner —— 到单点关节目标的五次多项式规划

1. 目标帧有效性判断：target 须为单帧且 `q` 非 None、维度与 `home_arm` 一致
   （起点 ddq 与目标 dq/ddq 缺省取 0）。
2. 规划器的工作原理：由当前 `(q0, dq0, ddq0)` 到目标 `(q1, dq1, ddq1)` 按位置+速度+加速度
   六边界条件闭式解五次多项式系数（归一化时间 `τ∈[0,1]` 的系数）；时长 `T` = 目标绝对时刻 − 当前时刻，
   采样按绝对时间求值、`τ=(t−t0)/T` 钳位 `[0, 1]`（超出时刻保持末状态）。
3. 无效与故障时保底：帧无效（帧数非 1、q None/维度不符/非有限、time 无效）则直发 home_arm
   恒定段；目标已过期恒定发布目标 q1（维持终点状态）；其他非规划类意外情况（如取不到机械臂状态）
   则 warn 保留上次轨迹并返回 False。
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

# 发布的五次段（不可变约定：发布后禁止原地修改）
# (t0, T, a0, a1, a2, a3, a4, a5)，a* 均为 (n,) 归一化时间 τ∈[0,1] 的系数
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray,
                 np.ndarray, np.ndarray, np.ndarray]


class SingleJointQuinticTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：五次段缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前五次段（原子发布）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单帧关节目标由当前状态解五次多项式（位置+速度+加速度六约束）。

        先做目标帧有效性判断；有效时由当前状态（起点 ddq 缺省取 0）与目标按六边界条件闭式解
        归一化五次段并原子发布；帧无效直发零系数退化段（恒定 home_arm）并返回 True，
        目标已过期直接恒定发布目标 q1；取不到机械臂状态则告警、保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq，ddq 缺省取 0）。
        :param target: 目标帧，单点或序列——仅取单帧的 `q/dq/ddq`（`dq`/`ddq` 为终点速度/加速度、缺省取 0）。
        :return: 是否完成规划（帧无效直发恒定 home_arm 亦返回 `True`；取不到机械臂状态返回 `False`）。
        """
        # ============ 1. 目标有效性判断（无效直发 home） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        q1: Optional[np.ndarray] = None
        fault = ""                                       # 目标帧的无效原因（空 = 无效）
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
        if t_goal is None and targets:
            fault = fault or "目标 time 无效（None/非有限）"
        if fault:
            # 帧无效直发 home：零系数退化段恒定保持 home_arm
            logger.warning(
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.plan："
                f"目标帧无效（{fault}），已直发 home_arm 恒定段并返回 True；"
                "请写入 q 非 None、有限、维度与 home_arm 一致且 time 有效的单帧目标")
            zeros = np.zeros_like(home_arm)
            self._seg = (now, 0.0, home_arm.copy(), zeros, zeros, zeros, zeros, zeros)
            return True
        if float(t_goal) <= now:
            # 目标已过期：不规划多项式，恒定发布目标 q1
            zeros = np.zeros_like(q1)
            self._seg = (now, 0.0, q1.copy(), zeros, zeros, zeros, zeros, zeros)
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            # 分支 3：取不到当前状态——不发布（保留上次轨迹），返回 False
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        ddq0_raw = getattr(st, "ddq", None)              # 真机 JointState 无 ddq 字段，缺省取 0
        ddq0 = np.zeros_like(q0) if ddq0_raw is None \
            else np.asarray(ddq0_raw, dtype=float).reshape(-1)
        dq1 = np.zeros_like(q1) if targets[0].dq is None \
            else np.asarray(targets[0].dq, dtype=float).reshape(-1)
        ddq1 = np.zeros_like(q1) if targets[0].ddq is None \
            else np.asarray(targets[0].ddq, dtype=float).reshape(-1)

        # ============ 3. 解五次系数 ============
        T = float(t_goal) - now                          # 已过期分支已拦截，此处 T > 0
        delta = q1 - q0
        a0 = q0
        a1 = dq0 * T
        a2 = 0.5 * ddq0 * T ** 2
        a3 = 10.0 * delta - (6.0 * dq0 + 4.0 * dq1) * T + 0.5 * (ddq1 - 3.0 * ddq0) * T ** 2
        a4 = -15.0 * delta + (8.0 * dq0 + 7.0 * dq1) * T + 0.5 * (3.0 * ddq0 - 2.0 * ddq1) * T ** 2
        a5 = 6.0 * delta - 3.0 * (dq0 + dq1) * T + 0.5 * (ddq1 - ddq0) * T ** 2

        # ============ 4. 打包发布 ============
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, T, a0.copy(), a1, a2, a3, a4, a5)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求值归一化五次多项式（超出末端则保持末状态）。

        取归一化时间 `τ=(t−t0)/T` 代入多项式求 q/dq/ddq；`T<=0.01`（恒定段或时长过短）
        直发终点状态、dq/ddq 为 0（避免小分母）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为多项式及其一、二阶导数，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, T, a0, a1, a2, a3, a4, a5 = self._seg        # 先把缓存读入局部变量再求值
        if T <= 0.01:
            # T=0 恒定段（无效直发/已过期）或时长过短段：直发终点（系数和 = q1），避免小分母
            return TrajFrame(time=float(t), q=a0 + a1 + a2 + a3 + a4 + a5,
                             dq=np.zeros_like(a0), ddq=np.zeros_like(a0))
        tau = min(max(float(t) - t0, 0.0), T) / T        # 归一化时间 τ=(t−t0)/T ∈ [0, 1]
        return TrajFrame(
            time=float(t),
            q=a0 + a1 * tau + a2 * tau ** 2 + a3 * tau ** 3 + a4 * tau ** 4 + a5 * tau ** 5,
            dq=(a1 + 2.0 * a2 * tau + 3.0 * a3 * tau ** 2 + 4.0 * a4 * tau ** 3 + 5.0 * a5 * tau ** 4) / T,
            ddq=(2.0 * a2 + 6.0 * a3 * tau + 12.0 * a4 * tau ** 2 + 20.0 * a5 * tau ** 3) / T ** 2,
        )
