"""SingleJointQuinticTrajPlanner —— 到单点关节目标的五次多项式规划

1. 由当前 `(q0, dq0, ddq0)` 到目标 `(q1, dq1, ddq1)`（起点 ddq 与目标 dq/ddq 缺省取 0），
   位置+速度+加速度六边界条件闭式解五次多项式系数（归一化时间 τ∈[0,1]）；
2. 时长 `T` = 目标绝对时刻 − 当前时刻，采样按绝对时间求值、`τ` 钳位 `[0, T]`（超出时刻保持末状态）；目标已过期则直接发布目标为恒定段（维持终点状态）；
3. `q` 为空或维度与 `home_arm` 不符视为无效，回退恒定保持 q_home。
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

# 每次规划后保存和发布的轨迹参数（发布后禁止原地修改）
# (t0, T, a0, a1, a2, a3, a4, a5)，a* 均为 (n,) 归一化时间 τ∈[0,1] 的系数
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray,
                 np.ndarray, np.ndarray, np.ndarray]


class SingleJointQuinticTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：五次段缓存与多帧告警去重标志置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None    # 当前五次段（原子发布）
        self._multi_warned: bool = False        # 多帧告警去重（单帧/空目标规划后复位）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单帧关节目标由当前状态解五次多项式（位置+速度+加速度六约束）。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq，ddq 缺省取 0）。
        :param target: 目标帧，单点或序列——仅取单帧的 `q/dq/ddq`（`dq`/`ddq` 为终点速度/加速度、缺省取 0）。
        :return: 是否完成规划（无效目标回退恒定 q_home 亦返回 `True`）。
        :raises ValueError: q 有效但目标帧 `time` 为 `None`。
        :raises RuntimeError: `arm.get_state_arm()` 返回 `None`，无法取规划起点。

        **实现**：六约束闭式系数（Δq=q1−q0）`a0=q0`、`a1=dq0·T`、`a2=ddq0·T²/2`、
            `a3=10Δq−T(6dq0+4dq1)+(T²/2)(ddq1−3ddq0)`、`a4=−15Δq+T(8dq0+7dq1)+(T²/2)(3ddq0−2ddq1)`、
            `a5=6Δq−3T(dq0+dq1)+(T²/2)(ddq1−ddq0)`（`T=time−now`）；
            无效目标发布零系数退化段（恒定 q_home），目标已过期直接恒定发布目标 q1。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        q_home = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        q1: Optional[np.ndarray] = None
        if len(targets) == 1 and targets[0].q is not None:
            tq = np.asarray(targets[0].q, dtype=float).reshape(-1)
            if tq.size == q_home.size:
                q1 = tq
        if len(targets) > 1:
            if not self._multi_warned:
                logger.warning(
                    "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.plan：目标帧数 "
                    f"{len(targets)} > 1，不支持多帧（仅支持单帧且 q 有效），"
                    "已回退恒定 q_home；请每次只写一帧目标")
                self._multi_warned = True
        else:
            self._multi_warned = False      # 单帧/空目标规划后复位告警去重
        now = _time.time()
        if q1 is None:
            # 无效目标：零系数退化段 = 恒定保持 q_home（限速由电机内部 与 backend 限位承担）
            zeros = np.zeros_like(q_home)
            self._seg = (now, 0.0, q_home.copy(), zeros, zeros, zeros, zeros, zeros)
            return True
        if targets[0].time is None:
            # q 有效但 time 缺失：属使用错误（门面 set_target_joint 的 t 必填校验，
            # 绕过封装手写 TrajFrame 漏填）——显性报错，不得静默选定运动方向
            raise ValueError(
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner."
                "plan：目标帧 time=None（quintic 规划需时间字段定 T；"
                "请经 set_target_joint 封装设置或补全 TrajFrame.time）")
        if float(targets[0].time) <= now:
            # 目标已过期：不规划多项式，直接发布目标为恒定段（维持终点状态）
            zeros = np.zeros_like(q1)
            self._seg = (now, 0.0, q1.copy(), zeros, zeros, zeros, zeros, zeros)
            return True
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        ddq0_raw = getattr(st, "ddq", None)   # 真机 JointState 无 ddq 字段，缺省取 0
        ddq0 = np.zeros_like(q0) if ddq0_raw is None \
            else np.asarray(ddq0_raw, dtype=float).reshape(-1)
        dq1 = np.zeros_like(q1) if targets[0].dq is None \
            else np.asarray(targets[0].dq, dtype=float).reshape(-1)
        ddq1 = np.zeros_like(q1) if targets[0].ddq is None \
            else np.asarray(targets[0].ddq, dtype=float).reshape(-1)
        T = float(targets[0].time) - now                # 过期已拦截，此处 T > 0
        delta = q1 - q0
        a0 = q0
        a1 = dq0 * T
        a2 = 0.5 * ddq0 * T ** 2
        a3 = 10.0 * delta - (6.0 * dq0 + 4.0 * dq1) * T + 0.5 * (ddq1 - 3.0 * ddq0) * T ** 2
        a4 = -15.0 * delta + (8.0 * dq0 + 7.0 * dq1) * T + 0.5 * (3.0 * ddq0 - 2.0 * ddq1) * T ** 2
        a5 = 6.0 * delta - 3.0 * (dq0 + dq1) * T + 0.5 * (ddq1 - ddq0) * T ** 2
        # 对象整体一次性原子发布
        self._seg = (now, T, a0.copy(), a1, a2, a3, a4, a5)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求值归一化五次多项式（超出末端则保持末状态）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_single_joint_quintic.py - SingleJointQuinticTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, T, a0, a1, a2, a3, a4, a5 = self._seg    # 先把缓存读入局部变量再求值
        tau = min(max(float(t) - t0, 0.0), T)
        if T <= 0.0:
            # 退化恒定段（无效回退/已过期）：τ 恒 0，dq/ddq 恒 0，避免归一化除零
            return TrajFrame(time=float(t), q=a0.copy(),dq=np.zeros_like(a0), ddq=np.zeros_like(a0))
        s = tau / T                                   # 归一化时间 s ∈ [0, 1]
        return TrajFrame(
            time=float(t),
            q=a0 + a1 * s + a2 * s ** 2 + a3 * s ** 3 + a4 * s ** 4 + a5 * s ** 5,
            dq=(a1 + 2.0 * a2 * s + 3.0 * a3 * s ** 2 + 4.0 * a4 * s ** 3 + 5.0 * a5 * s ** 4) / T,
            ddq=(2.0 * a2 + 6.0 * a3 * s + 12.0 * a4 * s ** 2 + 20.0 * a5 * s ** 3) / T ** 2,
        )
