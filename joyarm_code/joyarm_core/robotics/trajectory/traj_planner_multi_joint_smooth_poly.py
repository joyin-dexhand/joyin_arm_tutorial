"""MultiJointSmoothPolyTrajPlanner —— 多路点加速度平滑多项式拼接规划

1. 目标帧有效性判断：目标 ≥1 帧，逐帧 `q` 非 None 且维度与 `home_arm` 一致，`time` 有限、严格递增且首帧晚于当前时刻。
2. 规划器的工作原理：由当前 `(q0, dq0, ddq0)` 出发、起点 `ddq` 缺省取 0，精确途经各帧路点，终点取末帧三要素、`dq/ddq` 缺省取 0；
   多帧时首末段四次、中间段三次，全部段系数整体联立线性方程组一次解出，位置/速度/加速度全程 C² 连续，
   单帧时退回五次单段闭式；采样按绝对时间定位段、归一化 `τ∈[0,1]` 钳位求值。
3. 无效与故障时保底：目标序列无效时则维持当前状态，取不到状态时直接发布终点状态 home_arm；
   方程组奇异（LinAlgError）时维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["MultiJointSmoothPolyTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_joint_smooth_poly")

# 发布的拼接轨迹（不可变约定：发布后禁止原地修改）
# (t0, times, Ts, degs, offs, coeffs)：t0 规划时刻（=θ₀ 时刻、段 1 起点）；times (m,) 各帧到达时刻（m=帧数=段数，严格递增）
# Ts (m,) 各段时长（T₁=首帧时刻−t₀）；degs (m,) 次数（首末 4、中间 3、退化 0）；offs (m,) 首系数行号；coeffs (4N−2, n)（退化段 (1, n)）
_Traj = Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

# 序列无效时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class MultiJointSmoothPolyTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：拼接轨迹缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Traj] = None                # 当前拼接轨迹（原子发布）
        self._hold: Optional[_Hold] = None               # 序列无效时维持当前状态的保持帧

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：多路点整体联立解加速度平滑拼接多项式。

        先做目标序列有效性判断；有效时以当前 (q0, dq0, ddq0) 为起点、末帧三要素为终点，多帧整体联立一次解出全部段系数、单帧退回五次单段闭式。
        目标序列无效则维持当前状态，取不到状态时直接发布终点状态 home_arm；方程组奇异（LinAlgError）则维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点 `ddq` 缺省取 0）。
        :param target: 目标帧序列（≥1 帧）：各帧 `q` 为路点、`time` 为绝对到达时刻且严格递增；
            末帧 `dq/ddq` 为终点速度/加速度（缺省取 0）。
        :return: 正常规划、序列无效维持当前状态、取不到状态直发终点状态与方程组奇异维持当前状态时均返回 `True`；
            非规划类意外情况则 warn 保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标帧有效性判断（序列无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        now = _time.time()
        reason = "目标为空" if not targets else ""
        q_list: List[np.ndarray] = []
        for idx, fr in enumerate(targets):
            if getattr(fr, "q", None) is None:
                reason = f"帧 {idx} 的 q 为 None"
                break
            tq = np.asarray(fr.q, dtype=float).reshape(-1)
            if tq.size != home_arm.size:
                reason = f"帧 {idx} 的 q 维度 {tq.size} ≠ home 维度 {home_arm.size}"
                break
            if not bool(np.all(np.isfinite(tq))):
                reason = f"帧 {idx} 的 q 含非有限值（NaN/inf）"
                break
            q_list.append(tq)
        # time 缺失并入无效目标（hold），不得静默选定运动方向
        if not reason and any(fr.time is None for fr in targets):
            reason = "存在 time 为 None 的帧"
        if not reason:
            times = np.asarray([float(fr.time) for fr in targets], dtype=float)
            if not bool(np.all(np.isfinite(times))):
                reason = "存在 time 非有限的帧"
            elif not (times[0] > now and bool(np.all(np.diff(times) > 0.0))):
                reason = "到达时刻非严格递增或首帧不晚于当前时刻"
        if reason:
            # 序列无效：维持当前状态（hold 当前 q/dq，ddq 取 0）
            logger.warning(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                f"plan：目标序列无效（{reason}），已维持当前状态（hold 当前 q/dq）；"
                "请给定 q 有效、time 严格递增的目标序列")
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
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或离线试规划），取不到当前状态，"
                "已退回直接发布终点状态 home_arm 并返回 True")
            # 取不到状态：退回直接发布终点状态 home_arm（零阶退化段）
            self._publish_constant(now, home_arm)
            return True

        # ============ 2. 取机械臂当前状态与起终点三要素 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            # 取不到当前状态：不发布（保留上次轨迹），返回 False
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        ddq0_raw = getattr(st, "ddq", None)              # 真机 JointState 无 ddq 字段，缺省取 0
        ddq0 = np.zeros_like(q0) if ddq0_raw is None \
            else np.asarray(ddq0_raw, dtype=float).reshape(-1)
        last = targets[-1]                               # 终点三要素取末帧（缺省取 0）
        dq_end = np.zeros_like(home_arm) if last.dq is None \
            else np.asarray(last.dq, dtype=float).reshape(-1)
        ddq_end = np.zeros_like(home_arm) if last.ddq is None \
            else np.asarray(last.ddq, dtype=float).reshape(-1)

        # ============ 3. 构建路点与各段时长 ============
        qs = np.stack(q_list)
        m = qs.shape[0]
        Ts = np.empty(m, dtype=float)
        Ts[0] = times[0] - now
        Ts[1:] = np.diff(times)

        # ============ 4. 解各段系数（单帧五次闭式 / 多帧联立方程组） ============
        if m == 1:
            # 单帧（N=2）：退回五次单段闭式
            T = float(Ts[0])
            delta = qs[0] - q0
            a0 = q0
            a1 = dq0 * T
            a2 = 0.5 * ddq0 * T ** 2
            a3 = 10.0 * delta - (6.0 * dq0 + 4.0 * dq_end) * T + 0.5 * (ddq_end - 3.0 * ddq0) * T ** 2
            a4 = -15.0 * delta + (8.0 * dq0 + 7.0 * dq_end) * T + 0.5 * (3.0 * ddq0 - 2.0 * ddq_end) * T ** 2
            a5 = 6.0 * delta - 3.0 * (dq0 + dq_end) * T + 0.5 * (ddq_end - ddq0) * T ** 2
            coeffs = np.stack((a0, a1, a2, a3, a4, a5))
            degs = np.array([5], dtype=int)
            offs = np.array([0], dtype=int)
        else:
            degs = np.full(m, 3, dtype=int)
            degs[0] = 4
            degs[-1] = 4
            offs = np.zeros(m, dtype=int)
            offs[1:] = np.cumsum(degs[:-1] + 1)
            dim = int(offs[-1] + degs[-1] + 1)
            M = np.zeros((dim, dim))
            # S₁：起点位置/速度/加速度三行（仅段 1 前三列系数出席）
            M[0, offs[0]] = 1.0
            M[1, offs[0] + 1] = 1.0 / Ts[0]
            M[2, offs[0] + 2] = 2.0 / Ts[0] ** 2
            # 中间路点 k = 1..m−1（帧 k−1）：四行 [E_k | −B_{k+1}]，左段 k−1、右段 k
            for k in range(1, m):
                r = 3 + 4 * (k - 1)                      # 该路点四行的首行行号
                o_l, d_l, T_l = offs[k - 1], degs[k - 1], Ts[k - 1]
                o_r, T_r = offs[k], Ts[k]
                M[r, o_l:o_l + d_l + 1] = 1.0            # E 行 1：左段 τ=1 位置 = 路点
                M[r + 1, o_r] = 1.0                      # B 行 2：a_{k+1,0} = 路点
                for d in range(1, d_l + 1):
                    M[r + 2, o_l + d] = d / T_l          # E 行 3：j/T_k 权（速度左值）
                    if d >= 2:
                        # E 行 4：j(j−1)/T_k² 权
                        M[r + 3, o_l + d] = d * (d - 1) / T_l ** 2
                M[r + 2, o_r + 1] = -1.0 / T_r           # −B 行 3：−a_{k+1,1}/T_{k+1}
                M[r + 3, o_r + 2] = -2.0 / T_r ** 2      # −B 行 4：−2·a_{k+1,2}/T²_{k+1}
            # L_{N−1}：终点位置/速度/加速度三行（τ=1，全体系数出席）
            rL = 3 + 4 * (m - 1)
            o_e, d_e, T_e = offs[-1], degs[-1], Ts[-1]
            for d in range(d_e + 1):
                M[rL, o_e + d] = 1.0
            for d in range(1, d_e + 1):
                M[rL + 1, o_e + d] = d / T_e
            for d in range(2, d_e + 1):
                M[rL + 2, o_e + d] = d * (d - 1) / T_e ** 2
            # 右端 C：逐关节一列，与 M 一次联立全解（禁止逐关节循环解）
            C = np.zeros((dim, home_arm.size))
            C[0], C[1], C[2] = q0, dq0, ddq0             # 起点三要素（实时状态）
            for k in range(1, m):
                r = 3 + 4 * (k - 1)
                C[r] = qs[k - 1]                         # θ_k：左段 τ=1 位置的路点值
                C[r + 1] = qs[k - 1]                     # θ_k：右段首端位置 = 路点
            C[rL], C[rL + 1], C[rL + 2] = qs[-1], dq_end, ddq_end
            try:
                coeffs = np.linalg.solve(M, C)           # 一次解出全部关节全部系数
            except np.linalg.LinAlgError:
                # 方程组奇异（规划失败）：回退维持当前状态（hold 当前 q/dq）
                tau_raw = getattr(st, "tau", None)       # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
                tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                    else np.asarray(tau_raw, dtype=float).reshape(-1)
                logger.warning(
                    "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                    f"plan：方程组求解失败（LinAlgError，dim={dim}），已回退维持当前状态（hold 当前 q/dq）")
                self._seg = None
                self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
                return True

        # ============ 5. 打包发布 ============
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, times.copy(), Ts.copy(), degs.copy(), offs.copy(), coeffs.copy())
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段并在段内求归一化多项式。

        searchsorted 定位段、归一化 `τ` 钳位 `[0, 1]` 后求多项式及一、二阶导数；
        `T<=0.01`（恒定段/时长过短）直发终点位置，dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为多项式及其一、二阶导数）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 序列无效后维持当前状态（hold）：返回保持帧（ddq 取 0）
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, Ts, degs, offs, coeffs = self._seg
        t = float(t)
        k = int(np.searchsorted(times, t, side="right"))
        if k >= times.size:
            k = int(times.size) - 1
        o, d = int(offs[k]), int(degs[k])
        a = coeffs[o:o + d + 1]                          # (d+1, n) 该段系数（τ∈[0,1] 归一化）
        T = float(Ts[k])
        if T <= 0.01:
            # T=0 恒定段（无效直发/求解失败兜底）或时长过短段：直发终点，避免小分母
            return TrajFrame(time=t, q=a.sum(axis=0), dq=np.zeros_like(a[0]), ddq=np.zeros_like(a[0]))
        t_start = t0 if k == 0 else float(times[k - 1])
        tau = (t - t_start) / T
        if tau < 0.0:
            tau = 0.0
        elif tau > 1.0:
            tau = 1.0
        q = np.zeros(a.shape[1], dtype=float)
        dq = np.zeros_like(q)
        ddq = np.zeros_like(q)
        for j in range(d + 1):                           # j 循环 ≤5 项，关节向量化
            q += a[j] * tau ** j
            if j >= 1:
                dq += (j * a[j]) * tau ** (j - 1)
                if j >= 2:
                    ddq += (j * (j - 1) * a[j]) * tau ** (j - 2)
        return TrajFrame(time=t, q=q, dq=dq / T, ddq=ddq / (T * T))

    def _publish_constant(self, now: float, q_const: np.ndarray) -> None:
        """发布零阶退化段：任意时刻恒为 q_const、dq/ddq 恒 0（时长 0 走采样恒定分支）。"""
        self._seg = (now, np.array([now]), np.array([0.0]), np.array([0], dtype=int),
                     np.array([0], dtype=int), np.asarray(q_const, dtype=float).reshape(1, -1).copy())
