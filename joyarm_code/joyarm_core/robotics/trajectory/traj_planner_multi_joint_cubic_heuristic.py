"""MultiJointCubicHeuristicTrajPlanner —— 到多路点关节目标的速度启发式三次多项式拼接规划

1. 目标帧有效性判断：target 须为非空帧序列，逐帧 `q` 非 None、维度与 `home_arm` 一致，`time` 严格递增；已过期路点自动跳过。
2. `_plan`工作原理：由起点 `(q0, dq0)` 、各帧路点和末帧终点，以及启发式给出的中间路点速度，逐段按两端点位置、速度四边界条件解各段三次多项式。
3. 无效与故障时保底：目标序列无效则维持当前状态；全部路点已过期时直接发布终点状态。
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["MultiJointCubicHeuristicTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_joint_cubic_heuristic")

# 规划的拼接轨迹（发布后禁止原地修改）：(t0, times, coeffs)
# times (N,) 为各路点绝对时刻（times[0]=t0），coeffs 为各段三次系数 (n, 4) 组成的元组（列依次 a0/a1/a2/a3，τ=(t−tk)/Tk）
_Segment = Tuple[float, np.ndarray, Tuple[np.ndarray, ...]]

# 序列无效时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class MultiJointCubicHeuristicTrajPlanner(TrajPlanner):

    def __init__(self):
        """初始化本类缓存。"""
        super().__init__()
        self._seg: Optional[_Segment] = None             # 当前拼接轨迹
        self._hold: Optional[_Hold] = None               # 序列无效时的保持帧

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：逐段解三次多项式系数并拼接，由基类 `plan` 调用。

        目标序列有效时取规划起点 `(q0, dq0)` 构建路点链，中间路点的速度由启发式给出，逐段解三次多项式系数；
        目标序列无效则维持当前状态、已过期路点跳过（全部过期则直发终点）。

        :param arm: 机械臂对象。
        :param target: 目标帧序列：各帧 `q` 为路点、`time` 为绝对到达时刻且严格递增；中间帧仅取 `q`，末帧 `dq` 为终点速度（缺省取 0）。
        :param now: 本拍统一时刻（绝对 Unix 秒）。
        :return: 正常规划、序列无效维持当前状态与全部路点过期直发终点时均返回 `True`；
                取不到起点/保持帧则本次规划失败，保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（序列无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        fault = ""                                       # 无效的原因
        if not targets:
            fault = "目标为空"
        tq: List[np.ndarray] = []
        tt: List[Optional[float]] = []
        for fr in targets:
            if fr.q is None:
                fault = "存在 q 为 None 的帧"
                break
            qk = np.asarray(fr.q, dtype=float).reshape(-1)
            if qk.size != home_arm.size:
                fault = "存在 q 维度与 home_arm 不符的帧"
                break
            if not bool(np.all(np.isfinite(qk))):
                fault = "存在 q 含非有限值（NaN/inf）的帧"
                break
            tq.append(qk)
            tt.append(fr.time)
        # time 无效
        if not fault and any(t is None for t in tt):
            fault = "存在 time 为 None 的帧"
        if not fault:
            t_arr = np.asarray(tt, dtype=float)
            if not bool(np.all(np.isfinite(t_arr))):
                fault = "存在 time 非有限的帧"
            elif not bool(np.all(np.diff(t_arr) > 0.0)):
                fault = "帧 time 非严格递增"
        # 末帧 dq 无效（终点速度）
        if not fault and targets[-1].dq is not None:
            dqv = np.asarray(targets[-1].dq, dtype=float).reshape(-1)
            if dqv.size != home_arm.size:
                fault = f"末帧 dq 维度 {dqv.size} 与 home_arm 维度 {home_arm.size} 不符"
            elif not bool(np.all(np.isfinite(dqv))):
                fault = "末帧 dq 含非有限值（NaN/inf）"
        if fault:
            # 序列无效：维持当前状态（hold 当前 q/dq）——取实时状态
            hold = self._hold_joint(arm)                 # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_multi_joint_cubic_heuristic.py - MultiJointCubicHeuristicTrajPlanner.plan："
                f"目标序列无效（{fault}），已维持当前状态（hold 当前 q/dq）；请给定 time 严格递增的有效目标序列")
            self._hold = hold                            # 保持帧：q/dq 取实时状态
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True

        # 已过期路点跳过（居首连续）：全部过期直接发布终点状态
        k0 = int(np.searchsorted(t_arr, now + self._expired_tol, side="right"))
        if k0 == len(tq):
            # 全部路点已过期：直接发布终点状态
            a_end = np.zeros((home_arm.size, 4))
            a_end[:, 0] = tq[-1]
            self._seg = (now, np.array([now, now]), (a_end,))
            return True
        if k0:
            logger.info(
                "traj_planner_multi_joint_cubic_heuristic.py - MultiJointCubicHeuristicTrajPlanner.plan："
                f"跳过 {k0} 个已过期路点（time 不晚于当前时刻 + {self._expired_tol:g} s），按剩余 {len(tq) - k0} 个路点规划")
        tq = tq[k0:]
        t_arr = t_arr[k0:]

        # ============ 2. 取规划起点 ============
        st = self._start_joint(arm, now)
        if st is None:
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        dq_end = np.zeros_like(home_arm)
        if targets[-1].dq is not None:
            dq_end = np.asarray(targets[-1].dq, dtype=float).reshape(-1)

        # ============ 3. 构建路点链并启发式定中间路点速度 ============
        qs = np.vstack((q0, np.stack(tq)))
        times = np.concatenate(([now], t_arr))
        Ts = np.diff(times)
        # 中间路点速度 v = 2·d1·d2 / ((d1 + d2)·(T1 + T2))：d1/d2 为左右段位移、T1/T2 为其时长；
        # d1·d2<=0（折返或零位移）时置 0——双负位移乘积为正，仅以乘积正负作掩码
        d1 = qs[1:-1] - qs[:-2]                          # 左段位移 (N−2, n)
        d2 = qs[2:] - qs[1:-1]                           # 右段位移 (N−2, n)
        prod = d1 * d2
        v_mid = np.divide(2.0 * prod, (d1 + d2) * (Ts[:-1] + Ts[1:])[:, None],
                          out=np.zeros_like(prod), where=prod > 0.0)
        dqw = np.vstack((dq0, v_mid, dq_end))            # (N, n) 各路点速度（起点、中间路点、终点）

        # ============ 4. 解各段三次系数 ============
        T = Ts[:, None]                                  # (N−1, 1) 各段时长（按列广播到各关节）
        delta = qs[1:] - qs[:-1]
        a0 = qs[:-1]
        a1 = dqw[:-1] * T
        a2 = 3.0 * delta - (2.0 * dqw[:-1] + dqw[1:]) * T
        a3 = -2.0 * delta + (dqw[:-1] + dqw[1:]) * T
        coeffs = np.stack((a0, a1, a2, a3), -1)

        # ============ 5. 打包发布 ============
        self._seg = (now, times.copy(), tuple(coeffs))
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段，在段内求归一化三次多项式的值。

        归一化 `τ=(t−tk)/Tk` 钳位 `[0, 1]`（超全程保持末段末端状态）后代入多项式求 q/dq/ddq；
        `Tk≤_expired_tol` 视为已到达，直发该段终点位置、dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 序列无效后返回保持帧
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError("traj_planner_multi_joint_cubic_heuristic.py - MultiJointCubicHeuristicTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, times, coeffs = self._seg
        t = float(t)
        # 定位段 k：早于起点钳到首段、超出全程钳到末段；恰在路点时刻取其左段末端（拼接 C¹，两侧 q/dq 一致）
        k = min(max(int(np.searchsorted(times, t, side="left")), 1), len(times) - 1) - 1
        a = coeffs[k]
        Tk = float(times[k + 1] - times[k])
        if Tk <= self._expired_tol:
            # Tk=0 恒定段或时长过短段：直发该段终点，避免小分母
            return TrajFrame(time=t, q=a[:, 0] + a[:, 1] + a[:, 2] + a[:, 3],
                             dq=np.zeros_like(a[:, 0]), ddq=np.zeros_like(a[:, 0]))
        # 归一化时间 τ=(t−tk)/Tk ∈ [0, 1]
        tau = min(max(t - float(times[k]), 0.0), Tk) / Tk
        return TrajFrame(
            time=t,
            q=a[:, 0] + a[:, 1] * tau + a[:, 2] * tau ** 2 + a[:, 3] * tau ** 3,
            dq=(a[:, 1] + 2.0 * a[:, 2] * tau + 3.0 * a[:, 3] * tau ** 2) / Tk,
            ddq=(2.0 * a[:, 2] + 6.0 * a[:, 3] * tau) / Tk ** 2,
        )
