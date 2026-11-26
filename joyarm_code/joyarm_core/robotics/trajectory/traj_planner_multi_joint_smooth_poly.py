"""MultiJointSmoothPolyTrajPlanner —— 到多路点关节目标的加速度平滑多项式拼接规划

1. 目标帧有效性判断：target 须为非空帧序列，逐帧 `q` 非 None、维度与 `home_arm` 一致，`time` 严格递增；已过期路点自动跳过。
2. `_plan`工作原理：以起点 `(q0, dq0, ddq0)`、各帧为路点、末帧 `dq/ddq` 为终点速度/加速度（缺省取 0），
   首末段四次、中间段三次多项式按路点处位置约束与速度、加速度连续条件整体联立求解，全程加速度连续（单帧时退回五次多项式）。
3. 无效与故障时保底：目标序列无效或方程组奇异则维持当前状态；全部路点已过期时直接发布终点状态。
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["MultiJointSmoothPolyTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_joint_smooth_poly")


def _solve_quintic(q0, dq0, ddq0, q1, dq1, ddq1, T):
    """单段五次多项式系数：起点、终点的位置、速度、加速度六个边界条件的闭式解（归一化 τ）。

    q0/dq0/ddq0 与 q1/dq1/ddq1 为起终点状态，T 为段时长；返回 (6, n) 系数（行依次 a0~a5）。
    """
    delta = q1 - q0
    a0 = q0
    a1 = dq0 * T
    a2 = 0.5 * ddq0 * T ** 2
    a3 = 10.0 * delta - (6.0 * dq0 + 4.0 * dq1) * T + 0.5 * (ddq1 - 3.0 * ddq0) * T ** 2
    a4 = -15.0 * delta + (8.0 * dq0 + 7.0 * dq1) * T + 0.5 * (3.0 * ddq0 - 2.0 * ddq1) * T ** 2
    a5 = 6.0 * delta - 3.0 * (dq0 + dq1) * T + 0.5 * (ddq1 - ddq0) * T ** 2
    return np.stack((a0, a1, a2, a3, a4, a5))


def _solve_coupled(Ts, q0, dq0, ddq0, qs, dq_end, ddq_end):
    """多段拼接系数：首末段四次、中间段三次，按路点处位置约束与速度、加速度连续条件整体联立一次解出。

    Ts (m,) 为各段时长，qs (m, n) 为各帧路点，q0/dq0/ddq0 与 dq_end/ddq_end 为起终点状态；
    返回 (degs, offs, coeffs)——degs 为各段次数、offs 为各段首系数行号、coeffs (4m+2, n)，方程组奇异时返回 None。
    """
    m = Ts.size
    degs = np.full(m, 3, dtype=int)
    degs[0] = 4
    degs[-1] = 4
    offs = np.zeros(m, dtype=int)
    offs[1:] = np.cumsum(degs[:-1] + 1)
    dim = int(offs[-1] + degs[-1] + 1)
    # M 的各行是约束、各列是各段系数；C 逐关节一列，与 M 一次联立解出全部关节的全部系数
    M = np.zeros((dim, dim))
    C = np.zeros((dim, qs.shape[1]))
    # 起点三行：段 1 起点的位置、速度、加速度
    M[0, offs[0]] = 1.0
    M[1, offs[0] + 1] = 1.0 / Ts[0]
    M[2, offs[0] + 2] = 2.0 / Ts[0] ** 2
    C[0], C[1], C[2] = q0, dq0, ddq0
    # 中间路点 k（k = 1..m−1）各四行：左段末端与右段起点的位置、速度、加速度相等
    for k in range(1, m):
        r = 3 + 4 * (k - 1)                              # 该路点四行的首行行号
        # 左段 k−1：首系数列 o_l、次数 d_l、时长 T_l；右段 k：首系数列 o_r、时长 T_r
        o_l, d_l, T_l = offs[k - 1], degs[k - 1], Ts[k - 1]
        o_r, T_r = offs[k], Ts[k]
        M[r, o_l:o_l + d_l + 1] = 1.0                    # 位置：左段末端（τ=1）系数全 1
        M[r + 1, o_r] = 1.0                              # 位置：右段起点（τ=0）仅常数项
        C[r], C[r + 1] = qs[k - 1], qs[k - 1]            # 两行右端均为该路点位置
        for d in range(1, d_l + 1):
            M[r + 2, o_l + d] = d / T_l                  # 速度：左段末端系数 d/T
            if d >= 2:
                # 加速度：左段末端系数 d(d−1)/T²
                M[r + 3, o_l + d] = d * (d - 1) / T_l ** 2
        M[r + 2, o_r + 1] = -1.0 / T_r                   # 速度：右段起点系数 1/T，移项取负
        M[r + 3, o_r + 2] = -2.0 / T_r ** 2              # 加速度：右段起点系数 2/T²，移项取负
    # 终点三行：末段末端（τ=1）的位置、速度、加速度
    r_end = 3 + 4 * (m - 1)
    o_e, d_e, T_e = offs[-1], degs[-1], Ts[-1]
    for d in range(d_e + 1):
        M[r_end, o_e + d] = 1.0
    for d in range(1, d_e + 1):
        M[r_end + 1, o_e + d] = d / T_e
    for d in range(2, d_e + 1):
        M[r_end + 2, o_e + d] = d * (d - 1) / T_e ** 2
    C[r_end], C[r_end + 1], C[r_end + 2] = qs[-1], dq_end, ddq_end
    try:
        coeffs = np.linalg.solve(M, C)
    except np.linalg.LinAlgError:
        return None
    return degs, offs, coeffs


# 规划的拼接轨迹（发布后禁止原地修改）：(t0, times, Ts, degs, offs, coeffs)
# times (m,) 为各帧到达时刻，Ts (m,) 为各段时长，degs (m,) 为各段次数（多帧首末 4、中间 3，单帧 5，恒定段 0），
# offs (m,) 为各段首系数行号，coeffs 为各段系数依次堆叠的矩阵（多帧 4m+2 行、单帧 6 行、恒定段 1 行）
_Segment = Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# 序列无效/方程组奇异时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class MultiJointSmoothPolyTrajPlanner(TrajPlanner):

    def __init__(self):
        """初始化本类缓存。"""
        super().__init__()
        self._seg: Optional[_Segment] = None             # 当前拼接轨迹
        self._hold: Optional[_Hold] = None               # 序列无效/方程组奇异时的保持帧

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：解各段多项式系数并拼接，由基类 `plan` 调用。

        目标序列有效时以规划起点 `(q0, dq0, ddq0)` 与各路点整体联立解出全部段系数，单帧退回五次多项式；
        目标序列无效或方程组奇异则维持当前状态、已过期路点跳过（全部过期则直发终点）。

        :param arm: 机械臂对象。
        :param target: 目标帧序列：各帧 `q` 为路点、`time` 为绝对到达时刻且严格递增；末帧 `dq/ddq` 为终点速度/加速度（缺省取 0）。
        :param now: 本拍统一时刻（绝对 Unix 秒）。
        :return: 正常规划、序列无效或方程组奇异维持当前状态与全部路点过期直发终点时均返回 `True`；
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
        # 末帧 dq 无效
        if not fault and targets[-1].dq is not None:
            dqv = np.asarray(targets[-1].dq, dtype=float).reshape(-1)
            if dqv.size != home_arm.size:
                fault = f"末帧 dq 维度 {dqv.size} 与 home_arm 维度 {home_arm.size} 不符"
            elif not bool(np.all(np.isfinite(dqv))):
                fault = "末帧 dq 含非有限值（NaN/inf）"
        # 末帧 ddq 无效
        if not fault and targets[-1].ddq is not None:
            ddqv = np.asarray(targets[-1].ddq, dtype=float).reshape(-1)
            if ddqv.size != home_arm.size:
                fault = f"末帧 ddq 维度 {ddqv.size} 与 home_arm 维度 {home_arm.size} 不符"
            elif not bool(np.all(np.isfinite(ddqv))):
                fault = "末帧 ddq 含非有限值（NaN/inf）"
        if fault:
            # 序列无效：维持当前状态（hold 当前 q/dq）——取实时状态
            hold = self._hold_joint(arm)                 # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner.plan："
                f"目标序列无效（{fault}），已维持当前状态（hold 当前 q/dq）；请给定 time 严格递增的有效目标序列")
            self._hold = hold                            # 保持帧：q/dq 取实时状态
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True

        # 已过期路点跳过（居首连续）：全部过期直接发布终点状态
        k0 = int(np.searchsorted(t_arr, now + self._expired_tol, side="right"))
        if k0 == len(tq):
            # 全部路点已过期：直接发布终点状态
            self._seg = (now, np.array([now]), np.array([0.0]), np.array([0], dtype=int),
                         np.array([0], dtype=int), tq[-1].reshape(1, -1).copy())
            return True
        if k0:
            logger.info(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner.plan："
                f"跳过 {k0} 个已过期路点（time 不晚于当前时刻 + {self._expired_tol:g} s），按剩余 {len(tq) - k0} 个路点规划")
        tq = tq[k0:]
        t_arr = t_arr[k0:]

        # ============ 2. 取规划起点 ============
        st = self._start_joint(arm, now)
        if st is None:
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        ddq0_raw = getattr(st, "ddq", None)              # 起点加速度：参考续接时带 ddq，实时状态无（取 0）
        ddq0 = np.zeros_like(q0)
        if ddq0_raw is not None:
            ddq0 = np.asarray(ddq0_raw, dtype=float).reshape(-1)
        dq_end = np.zeros_like(home_arm)
        if targets[-1].dq is not None:
            dq_end = np.asarray(targets[-1].dq, dtype=float).reshape(-1)
        ddq_end = np.zeros_like(home_arm)
        if targets[-1].ddq is not None:
            ddq_end = np.asarray(targets[-1].ddq, dtype=float).reshape(-1)

        # ============ 3. 构建路点与各段时长 ============
        qs = np.stack(tq)
        m = qs.shape[0]                                  # 帧数 = 段数
        Ts = np.empty(m, dtype=float)
        Ts[0] = t_arr[0] - now
        Ts[1:] = np.diff(t_arr)

        # ============ 4. 解各段系数 ============
        if m == 1:
            # 单帧：退回五次多项式
            coeffs = _solve_quintic(q0, dq0, ddq0, qs[0], dq_end, ddq_end, float(Ts[0]))
            degs = np.array([5], dtype=int)
            offs = np.array([0], dtype=int)
        else:
            solved = _solve_coupled(Ts, q0, dq0, ddq0, qs, dq_end, ddq_end)
            if solved is None:
                # 方程组奇异（规划失败）：维持当前状态
                tau_raw = getattr(st, "tau", None)       # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
                tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                    else np.asarray(tau_raw, dtype=float).reshape(-1)
                logger.warning(
                    "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner.plan："
                    f"方程组奇异（LinAlgError，{m} 帧联立），已维持当前状态（hold 当前 q/dq）")
                self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
                self._seg = None                         # 先存保持帧、再清旧轨迹
                return True
            degs, offs, coeffs = solved

        # ============ 5. 打包发布 ============
        self._seg = (now, t_arr.copy(), Ts.copy(), degs.copy(), offs.copy(), coeffs.copy())
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段，在段内求归一化多项式的值。

        归一化 `τ=(t−t_start)/T` 钳位 `[0, 1]` 后代入多项式求 q/dq/ddq；
        `T≤_expired_tol` 视为已到达，直发该段终点位置、dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 序列无效/方程组奇异后返回保持帧
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError("traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, times, Ts, degs, offs, coeffs = self._seg
        t = float(t)
        # 定位段：按各帧到达时刻定位，超出全程钳到末段
        k = min(int(np.searchsorted(times, t, side="right")), times.size - 1)
        o, d = int(offs[k]), int(degs[k])
        a = coeffs[o:o + d + 1]                          # 该段系数 (次数+1, n)
        T = float(Ts[k])
        if T <= self._expired_tol:
            # T=0 恒定段或时长过短段：直发终点，避免小分母
            return TrajFrame(time=t, q=a.sum(axis=0), dq=np.zeros_like(a[0]), ddq=np.zeros_like(a[0]))
        t_start = t0 if k == 0 else float(times[k - 1])
        tau = min(max((t - t_start) / T, 0.0), 1.0)
        q = np.zeros(a.shape[1], dtype=float)
        dq = np.zeros_like(q)
        ddq = np.zeros_like(q)
        for j in range(d + 1):                           # 按幂次逐项累加（次数 ≤5），关节向量化
            q += a[j] * tau ** j
            if j >= 1:
                dq += (j * a[j]) * tau ** (j - 1)
                if j >= 2:
                    ddq += (j * (j - 1) * a[j]) * tau ** (j - 2)
        return TrajFrame(time=t, q=q, dq=dq / T, ddq=ddq / (T * T))
