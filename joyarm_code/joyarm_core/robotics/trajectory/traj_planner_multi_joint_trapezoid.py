"""MultiJointTrapezoidTrajPlanner —— 多路点抛物线过渡线性拼接规划

1. 目标帧有效性判断：target 须为 ≥2 帧的序列，逐帧 `q` 非 None、维度与 `home_arm` 一致，`time` 严格递增；已过期路点自动跳过。
2. `_plan`工作原理：以 `(q0, dq0)` 为起点、各帧为路点、末帧 `dq` 为终点速度，在限加速度 `a` 与限巡航速度 `v_max` 下逐关节逐段解「匀变速 - 匀速巡航 - 匀变速」梯形速度段并拼接：
   中间段巡航速度取相邻路点连线的斜率，首末段由含端速度的位移方程解出；只剩一个未过期路点或任一关节校验不过时整体回退为逐段停-走求解。
3. 无效与故障时保底：目标序列无效、v_max/a 维度不符与时长拓展后仍无可行解时维持当前状态；全部路点已过期时直接发布终点状态。
"""
from __future__ import annotations

import logging
from math import sqrt
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["MultiJointTrapezoidTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_joint_trapezoid")

_TOL = 1e-9                                              # 可行性容差（情形区间端点）
_EPS = 1e-12                                             # 二次判别式负值容忍（三角形边界双根的浮点舍入）


def _brake_term(v, v_end, a):
    """位移方程的匀变速修正项 `(v−v_end)|v−v_end|/(2a)`。"""
    d = v - v_end
    return d * np.abs(d) / (2.0 * a)


def _feasible(v, dq0, dq1, v_lo, v_hi, v_max, aT):
    """候选巡航速度 `V` 三重可行性：落区间 `[v_lo, v_hi]`、`|V|<=v_max`、`tau1+tau3<=1`。"""
    tau_sum = (np.abs(v - dq0) + np.abs(v - dq1)) / aT
    return (np.isfinite(v)
            & (v >= v_lo - _TOL) & (v <= v_hi + _TOL)
            & (np.abs(v) <= v_max + _TOL)
            & (tau_sum <= 1.0 + _TOL))


def _solve_cruise(dq0, dq1, dth, T, v_max, a):
    """四类情形解各关节巡航速度 `V`，固定顺序求解并取首个可行情形。

    dq0/dq1/dth/T/v_max/a 为起终点速度、位移、时长、巡航上限、加速度幅值；
    返回 (V, tau1, tau3, a1, a3)，无可行解时关节 V 为 NaN。
    """
    aT = a * T
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    V = np.full_like(dq0, np.nan)
    # 情形一（匀速最大 V>=dq0 且 V>=dq1）：二次方程取小根（大根必违背 tau1+tau3<=1）
    b, c = aT + S, a * dth + Q
    disc = b * b - 4.0 * c
    real = disc >= -_EPS * (b * b + np.abs(c) + 1.0)     # 双根边界的浮点舍入容忍
    v1 = 0.5 * (b - np.sqrt(np.maximum(disc, 0.0)))
    ok = np.isnan(V) & real & _feasible(v1, dq0, dq1, hi, np.inf, v_max, aT)
    V = np.where(ok, v1, V)
    # 情形二（匀速最小 V<=dq0 且 V<=dq1）：二次方程取大根（小根必违 tau1+tau3<=1）
    b, c = aT - S, Q - a * dth
    disc = b * b - 4.0 * c
    real = disc >= -_EPS * (b * b + np.abs(c) + 1.0)
    v2 = 0.5 * (-b + np.sqrt(np.maximum(disc, 0.0)))
    ok = np.isnan(V) & real & _feasible(v2, dq0, dq1, -np.inf, lo, v_max, aT)
    V = np.where(ok, v2, V)
    # 情形三（居中单调升 dq0<=V<=dq1）：一次方程，分母为零（aT==dq1−dq0）无解
    d = dq1 - dq0
    den = 2.0 * (aT - d)
    v3 = np.where(den != 0.0, (2.0 * a * dth - d * S) / np.where(den != 0.0, den, 1.0), np.nan)
    ok = np.isnan(V) & _feasible(v3, dq0, dq1, dq0, dq1, v_max, aT)
    V = np.where(ok, v3, V)
    # 情形四（居中单调降 dq1<=V<=dq0）：一次方程，分母为零（aT==dq0−dq1）无解
    d = dq0 - dq1
    den = 2.0 * (aT - d)
    v4 = np.where(den != 0.0, (2.0 * a * dth - d * S) / np.where(den != 0.0, den, 1.0), np.nan)
    ok = np.isnan(V) & _feasible(v4, dq0, dq1, dq1, dq0, v_max, aT)
    V = np.where(ok, v4, V)
    tau1 = np.abs(V - dq0) / aT
    tau3 = np.abs(V - dq1) / aT
    a1 = np.where(V >= dq0, a, -a)
    a3 = np.where(dq1 >= V, a, -a)
    return V, tau1, tau3, a1, a3


def _min_duration(dq0, dq1, dth, v_max, a):
    """逐关节最短时限 `T_min`：三角形解，巡航速度超限时卡位反解。

    dq0/dq1/dth/v_max/a 为起终点速度、位移、巡航上限、加速度幅值；返回 (n,) 最短时限（s）；
    顺行/逆行三角形至多一者有效，均无效关节返回 `-inf`（理论上不出现）。
    """
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    # 顺行三角形（峰值居大 V*>=max(dq0,dq1)，须 aΔθ+Q>=0）；|V*| 超限则卡位反解
    vf2 = a * dth + Q
    vf = np.sqrt(np.maximum(vf2, 0.0))
    ok_f = (vf2 >= 0.0) & (vf >= hi - _TOL)
    t_f = np.where(vf <= v_max + _TOL, (2.0 * vf - S) / a,
                   (dth + _brake_term(v_max, dq0, a) + _brake_term(v_max, dq1, a)) / v_max)
    # 逆行三角形（峰值居小 V*<=min(dq0,dq1)，须 Q−aΔθ>=0）；|V*| 超限则卡位反解
    vr2 = Q - a * dth
    vr = -np.sqrt(np.maximum(vr2, 0.0))
    ok_r = (vr2 >= 0.0) & (vr <= lo + _TOL)
    t_r = np.where(-vr <= v_max + _TOL, (S - 2.0 * vr) / a,
                   (dth + _brake_term(-v_max, dq0, a) + _brake_term(-v_max, dq1, a)) / -v_max)
    return np.maximum(np.where(ok_f, t_f, -np.inf), np.where(ok_r, t_r, -np.inf))


def _as_joint_list(name, val):
    """构造参数转逐关节列表（由 cfg.robotics 配置）。"""
    scalar = np.ndim(val) == 0
    arr = np.atleast_1d(np.asarray(val, dtype=float)).reshape(-1)
    if scalar or not (arr.size and bool(np.all(np.isfinite(arr) & (arr > 0.0)))):
        raise ValueError(
            "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
            f"__init__：{name} 须为正有限的关节维度列表（收到 {val if scalar else arr.tolist()}）；请检查 config")
    return arr


def _accel(v_from, v_to, a):
    """过渡段的加速度 `+a` / `-a`（速度相等时取 0）。"""
    if v_to > v_from:
        return a
    if v_to < v_from:
        return -a
    return 0.0


def _solve_cruise_one_side(u, dth, T, a):
    """解首段或末段的巡航速度 `V`：单侧匀变速过渡的位移方程 `dth = V·T − (V−u)|V−u|/(2a)`，按 `V` 与 `u` 的大小分两种情形解二次方程。

    u/dth/T/a 为端速度、段位移、段时长、加速度幅值；取落自身半区间且过渡时长 `|V−u|/a` 不超段长的根，
    多个合格时取 `|V−u|` 最小者；无合格根返回 NaN。
    """
    aT = a * T
    cands = []
    # 情形一（V>=u）：(V−u)|V−u| = (V−u)²，方程 V² − 2(aT+u)V + (u² + 2a·dth) = 0
    B, C = 2.0 * (aT + u), u * u + 2.0 * a * dth
    disc = B * B - 4.0 * C
    if disc >= -_EPS * (B * B + abs(C) + 1.0):
        r = sqrt(max(disc, 0.0))
        # 根须落自身半区间（v>=u），且过渡时长 |V−u|/a 放得进段长 T（代回方程成立但放不进的是伪根）
        for v in (0.5 * (B - r), 0.5 * (B + r)):
            if v >= u - _TOL and abs(v - u) <= aT + _TOL:
                cands.append(v)
    # 情形二（V<=u）：(V−u)|V−u| = −(V−u)²，方程 V² + 2(aT−u)V + (u² − 2a·dth) = 0
    # ⚠️ 线性项系数是 2(aT−u)（aT 与 u 相减），写成 2(aT+u) 必错
    B, C = 2.0 * (aT - u), u * u - 2.0 * a * dth
    disc = B * B - 4.0 * C
    if disc >= -_EPS * (B * B + abs(C) + 1.0):
        r = sqrt(max(disc, 0.0))
        # 过滤同情形一：根须落自身半区间（v<=u）且过渡时长不超段长
        for v in (0.5 * (-B - r), 0.5 * (-B + r)):
            if v <= u + _TOL and abs(v - u) <= aT + _TOL:
                cands.append(v)
    if not cands:
        return float("nan")
    return min(cands, key=lambda v: abs(v - u))          # 取 |V−u| 较小者（过渡最短）


def _solve_joint_pieces(th, times, dq0, dq_end, v_max, a):
    """单关节主路求解：解各段巡航速度与过渡时长，生成分段匀变速区段表。

    th/times 为该关节的路点与绝对时刻（含起点），dq0/dq_end 为首末速度，v_max/a 为本关节限值；
    首末段无解、匀速段时长为负或巡航速度超限时返回 None，由调用方整体回退。
    """
    N = th.shape[0]
    T = np.diff(times)
    dth = np.diff(th)
    V = np.empty(N - 1)                                  # 各段巡航速度
    V[1:N - 2] = dth[1:N - 2] / T[1:N - 2]               # 中间段：取相邻路点连线的斜率
    V[0] = _solve_cruise_one_side(dq0, dth[0], T[0], a)
    V[N - 2] = _solve_cruise_one_side(dq_end, dth[N - 2], T[N - 2], a)
    if not np.all(np.isfinite(V)):
        return None                                      # 首末段无解
    lam = np.empty(N)                                    # 过渡时长：起点、各中间路点、终点各一个
    lam[0] = abs(V[0] - dq0) / a
    lam[1:N - 1] = np.abs(np.diff(V)) / a
    lam[N - 1] = abs(V[N - 2] - dq_end) / a
    cruise = T - 0.5 * (lam[:-1] + lam[1:])              # 各段匀速段时长：段长扣除首尾过渡
    cruise[0] = T[0] - lam[0] - 0.5 * lam[1]
    cruise[-1] = T[-1] - 0.5 * lam[N - 2] - lam[N - 1]
    if np.any(cruise < -_TOL) or np.any(np.abs(V) > v_max + _TOL):
        return None                                      # 匀速段时长为负或巡航速度超限
    pieces: List[_Piece] = []
    q = float(th[0])
    # 起点过渡 dq0 → V[0]：占首段开头的 lam[0]
    acc0 = _accel(dq0, V[0], a)
    pieces.append((float(times[0]), dq0, acc0, q))
    q += dq0 * lam[0] + 0.5 * acc0 * lam[0] ** 2
    for k in range(N - 1):
        head = lam[0] if k == 0 else 0.5 * lam[k]        # 段首过渡时长：首段为整段 lam[0]，其余为半段
        t_cs = float(times[k] + head)                    # 匀速段起始时刻
        t_ce = t_cs + max(float(cruise[k]), 0.0)         # 匀速段结束时刻（舍入负时长钳 0，保时刻不降）
        pieces.append((t_cs, float(V[k]), 0.0, q))       # 匀速段
        q += float(V[k]) * (t_ce - t_cs)
        if k < N - 2:
            # 中间路点过渡 V[k] → V[k+1]：以路点时刻为中心，前后各占半段
            lam_j = float(lam[k + 1])
            acc = _accel(float(V[k]), float(V[k + 1]), a)
            pieces.append((t_ce, float(V[k]), acc, q))
            q += float(V[k]) * lam_j + 0.5 * acc * lam_j ** 2
    # 终点过渡 V[N−2] → dq_end：占末段结尾的 lam[N−1]
    acc = _accel(float(V[N - 2]), dq_end, a)
    pieces.append((float(times[N - 1] - lam[N - 1]), float(V[N - 2]), acc, q))
    return pieces


def _plan_stop_go(W, times, dq0, dq_end, v_max, a):
    """整体回退求解：逐段按单段梯形速度求解，路点处速度取 0（停-走），首段起速与末段末速保留。

    W (N, n)/times (N,) 为路点链与绝对时刻，dq0/dq_end 为首末速度，v_max/a 为逐关节限值；
    段时长过短时逐关节解最短时限拓展后重解（宁迟到不超限，末端时刻顺延）；
    返回 (pieces, t_end)，拓展后仍无解时返回 (None, None)。
    """
    N, n = W.shape
    zeros = np.zeros(n)
    pieces: List[List[_Piece]] = [[] for _ in range(n)]
    t_cur = float(times[0])
    for k in range(N - 1):
        dq0_seg = dq0 if k == 0 else zeros               # 停-走：中间路点处速度取 0
        dq1_seg = dq_end if k == N - 2 else zeros        # 首段起速、末段末速保留
        dth = W[k + 1] - W[k]
        T = float(times[k + 1]) - t_cur                  # 前段拓展则本段起点顺延（T 可为负）
        if T > 0.0:
            V, tau1, tau3, a1, a3 = _solve_cruise(dq0_seg, dq1_seg, dth, T, v_max, a)
        else:
            V = None                                     # 可用时长已耗尽：直接走拓展分支
        if V is None or not np.all(np.isfinite(V)):
            # T 过短（部分关节无可行解）：逐关节解最短时限拓展 T 后重解
            t_min = float(np.max(_min_duration(dq0_seg, dq1_seg, dth, v_max, a)))
            t_new = max(T, t_min)
            if t_new <= T:                               # 浮点边界：微增保证重解可行
                t_new = T + max(1e-12, 1e-12 * T)
            if t_new <= 0.0:
                # 前段拓展已越过本路点且本段零位移零速：零长段直通（保持 t_cur）
                for i in range(n):
                    pieces[i].append((t_cur, 0.0, 0.0, float(W[k + 1, i])))
                continue
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - _plan_stop_go："
                f"回退段 {k + 1} 期望时长 T={T:.6f}s 过短（梯形无可行解），已拓展为 T={t_new:.6f}s（宁迟到不超限）；"
                "请增大路点间隔或放宽 v_max、a")
            T = t_new
            V, tau1, tau3, a1, a3 = _solve_cruise(dq0_seg, dq1_seg, dth, T, v_max, a)
        if not np.all(np.isfinite(V)):
            return None, None                            # 拓展后仍无解：理论不可达
        h1 = tau1 * T                                    # 首匀变速段时长（逐关节）
        h3 = tau3 * T                                    # 末匀变速段时长（逐关节）
        for i in range(n):
            v0 = float(dq0_seg[i])
            v = float(V[i])
            q = float(W[k, i])
            # 段首匀变速 dq0 → V
            pieces[i].append((t_cur, v0, float(a1[i]), q))
            q += v0 * float(h1[i]) + 0.5 * float(a1[i]) * float(h1[i]) ** 2
            tc0 = t_cur + float(h1[i])
            # 匀速段（负时长钳 0）
            tc1 = tc0 + max(float(T - h1[i] - h3[i]), 0.0)
            pieces[i].append((tc0, v, 0.0, q))
            q += v * (tc1 - tc0)
            # 段尾匀变速 V → dq1
            pieces[i].append((tc1, v, float(a3[i]), q))
        t_cur += T
    return pieces, t_cur


# 单关节的一个匀变速区段：(t_start, v0, acc, q_start)
# t_start 为区段起始时刻，v0 为初速度，acc 为恒定加速度（匀速段 0 / 过渡段 ±a），q_start 为起始位置
_Piece = Tuple[float, float, float, float]

# 规划的拼接轨迹（发布后禁止原地修改）：(t_end, q_end, dq_end, pieces, starts)
# 末端时刻与保持状态、逐关节区段表 pieces（每个元素为该关节的 _Piece 列表）、各区段起始时刻数组 starts（采样定位用）
_Segment = Tuple[float, np.ndarray, np.ndarray, List[List[_Piece]], List[np.ndarray]]

# 序列无效/规划失败时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class MultiJointTrapezoidTrajPlanner(TrajPlanner):

    def __init__(self, v_max, a):
        """构造：注入巡航速度上限 `v_max` 与加速度幅值 `a`（由 cfg 逐关节配置），并初始化本类缓存。"""
        super().__init__()
        self._v_max = _as_joint_list("v_max", v_max)
        self._a = _as_joint_list("a", a)
        self._seg: Optional[_Segment] = None             # 当前拼接轨迹
        self._hold: Optional[_Hold] = None               # 序列无效/规划失败时的保持帧

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：逐关节求解限加速度与限巡航速度的梯形速度段并拼接，由基类 `plan` 调用。

        目标序列有效时逐关节解各段巡航速度与过渡时长并拼接，只剩一个未过期路点或任一关节校验不过则整体回退为逐段停-走求解；
        目标序列无效、v_max/a 维度不符与拓展后仍无解均维持当前状态，全部路点已过期则直接发布终点状态。

        :param arm: 机械臂对象。
        :param target: 目标帧序列（≥2 帧）：各帧 `q` 为路点、`time` 为绝对到达时刻且严格递增；中间帧 `dq` 不参与拼接，末帧 `dq` 为末速（缺省取 0）。
        :param now: 本拍统一时刻（绝对 Unix 秒）。
        :return: 正常规划、序列无效/维度不符/拓展无解维持当前状态与全部路点过期直发终点时均返回 `True`；
                取不到起点/保持帧则本次规划失败，保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（序列无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        fault = ""                                       # 无效的原因
        if not targets:
            fault = "目标为空"
        elif len(targets) < 2:
            fault = f"目标帧数 {len(targets)} < 2，不支持单帧"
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
        if fault:
            # 序列无效：维持当前状态（hold 当前 q/dq）——取实时状态
            hold = self._hold_joint(arm)                 # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.plan："
                f"目标序列无效（{fault}），已维持当前状态（hold 当前 q/dq）；请给定 time 严格递增的有效目标序列")
            self._hold = hold                            # 保持帧：q/dq 取实时状态
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True

        # 已过期路点跳过（居首连续）：全部过期直接发布终点状态
        k0 = int(np.searchsorted(t_arr, now + self._expired_tol, side="right"))
        if k0 == len(tq):
            # 全部路点已过期：直接发布终点状态
            q_end = tq[-1]
            self._seg = (now, q_end.copy(), np.zeros_like(q_end),
                         [[(now, 0.0, 0.0, q)] for q in q_end.tolist()], [np.array([now]) for _ in q_end])
            return True
        if k0:
            logger.info(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.plan："
                f"跳过 {k0} 个已过期路点（time 不晚于当前时刻 + {self._expired_tol:g} s），按剩余 {len(tq) - k0} 个路点规划")
        tq = tq[k0:]
        t_arr = t_arr[k0:]

        # ============ 2. 取规划起点 ============
        st = self._start_joint(arm, now)
        if st is None:
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        dq_end = np.zeros_like(home_arm) if targets[-1].dq is None \
            else np.asarray(targets[-1].dq, dtype=float).reshape(-1)

        # ============ 3. 逐关节解梯形速度段 ============
        if self._v_max.size != home_arm.size or self._a.size != home_arm.size:
            # v_max/a 维度与关节不符（须逐关节配置）：降级维持当前状态
            tau_raw = getattr(st, "tau", None)           # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
            tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                else np.asarray(tau_raw, dtype=float).reshape(-1)
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.plan："
                f"v_max/a 长度（{self._v_max.size}/{self._a.size}）与关节维数 {home_arm.size} 不符，回退为维持当前状态（hold 当前 q/dq）；请检查 config")
            self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True
        v_max = self._v_max
        a = self._a
        W = np.vstack((q0, np.stack(tq)))                # (N, n) 路点链（含规划起点）
        times = np.concatenate(([now], t_arr))           # (N,) 路点绝对时刻（times[0]=t0）
        pieces: List[List[_Piece]] = []
        if len(tq) >= 2:                                 # 主路须 ≥2 个路点；仅剩 1 个（其余已过期）时直接走停-走单段求解
            for i in range(home_arm.size):               # 逐关节求解（关节数少，标量循环）
                piece_i = _solve_joint_pieces(W[:, i], times, float(dq0[i]), float(dq_end[i]),
                                              float(v_max[i]), float(a[i]))
                if piece_i is None:
                    break                                # 任一关节校验不过：整体回退
                pieces.append(piece_i)
        t_end = float(times[-1])

        # ============ 4. 停-走回退 ============
        if len(pieces) < home_arm.size:
            if len(tq) >= 2:
                logger.warning(
                    "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.plan："
                    "梯形速度段求解校验不过（首末段无解/匀速段时长为负/巡航速度超限），已整体回退为逐段停-走求解；"
                    "请调整路点时刻间距或放宽 v_max、a")
            pieces, t_end = _plan_stop_go(W, times, dq0, dq_end, v_max, a)
            if pieces is None:
                # 拓展后仍无解（异常输入组合）：回退维持当前状态
                tau_raw = getattr(st, "tau", None)       # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
                tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                    else np.asarray(tau_raw, dtype=float).reshape(-1)
                logger.warning(
                    "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.plan："
                    "回退段时长拓展后仍无可行梯形解（异常输入组合），已回退维持当前状态（hold 当前 q/dq）")
                self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
                self._seg = None                         # 先存保持帧、再清旧轨迹
                return True

        # ============ 5. 打包发布 ============
        starts = [np.array([p[0] for p in pieces_i]) for pieces_i in pieces]
        self._seg = (t_end, W[-1].copy(), dq_end.copy(), pieces, starts)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间逐关节定位区段并求值。

        各关节按绝对时间定位匀变速区段求 q/dq/ddq，超出末端时刻保持末端状态。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 序列无效/规划失败后返回保持帧
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError("traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t_end, q_end, dq_end, pieces, starts = self._seg
        t = float(t)
        if t >= t_end:
            # 超出末端时刻：保持末端状态
            return TrajFrame(time=t, q=q_end.copy(), dq=dq_end.copy(), ddq=np.zeros_like(q_end))
        q = np.empty_like(q_end)
        dq = np.empty_like(q_end)
        ddq = np.empty_like(q_end)
        for i, (pieces_i, starts_i) in enumerate(zip(pieces, starts)):
            idx = int(np.searchsorted(starts_i, t, side="right")) - 1
            idx = min(max(idx, 0), len(pieces_i) - 1)    # 早于起点时刻钳到首个区段
            t_start, v0, acc, q_start = pieces_i[idx]
            s = max(t - t_start, 0.0)                    # 区段内经过的时间
            q[i] = q_start + v0 * s + 0.5 * acc * s * s
            dq[i] = v0 + acc * s
            ddq[i] = acc
        return TrajFrame(time=t, q=q, dq=dq, ddq=ddq)
