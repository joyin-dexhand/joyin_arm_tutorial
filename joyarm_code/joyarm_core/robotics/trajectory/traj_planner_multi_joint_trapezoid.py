"""MultiJointTrapezoidTrajPlanner —— 多路点抛物线过渡线性拼接规划

1. 目标帧有效性判断：目标 ≥2 帧，逐帧 `q` 非 None 且维度与 `home_arm` 一致，`time` 有限、严格递增且首帧晚于当前时刻。
2. 规划器的工作原理：逐关节拼接抛物线过渡线性段——中间段巡航速度取直线斜率，首末段由单侧过渡
   位移方程二次解出（过滤越界伪根、取过渡最短者），过渡时长由速度差与加速度定；整体校验首末段
   有解、匀速段时长非负与 |Vk|≤v_max 后生成分段折线区段表；采样逐关节定位区段求值、两端钳位。
3. 无效与故障时保底：目标序列无效或 v_max/a 维度不符时则维持当前状态，取不到状态时直接发布终点状态 home_arm；
   任一关节校验不过则整体回退为逐段停-走求解（中间衔接速度全 0），段时长过短时拓展后重解、宁迟到
   不超限，拓展后仍无解则维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from math import sqrt
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["MultiJointTrapezoidTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_joint_trapezoid")

_TOL = 1e-9                                              # 可行性容差（情形区间端点 / |V|<=v_max / tau1+tau3<=1）
_EPS = 1e-12                                             # 二次判别式负值容忍（三角形边界双根的浮点舍入）


def _brake_term(v, v_end, a):
    """位移方程的匀变速修正项（首末段同形式，v 为巡航速度）。"""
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
    """四情形解各关节巡航速度 V（固定顺序取首个可行）；dq0/dq1/dth/v_max/a 均 (n,)，T 标量时长。
    :return: (V, tau1, tau3, a1, a3)——无可行解关节 V 为 NaN，a1/a3 为 ±a。"""
    aT = a * T                                           # 匀变速段的归一化速度增量基数
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    V = np.full_like(dq0, np.nan)
    # 情形一（V>=dq0 且 V>=dq1）：二次取小根（大根必违 tau1+tau3<=1）
    b, c = aT + S, a * dth + Q
    disc = b * b - 4.0 * c
    real = disc >= -_EPS * (b * b + np.abs(c) + 1.0)     # 双根边界的浮点舍入容忍
    v1 = 0.5 * (b - np.sqrt(np.maximum(disc, 0.0)))
    ok = np.isnan(V) & real & _feasible(v1, dq0, dq1, hi, np.inf, v_max, aT)
    V = np.where(ok, v1, V)
    # 情形二（V<=dq0 且 V<=dq1）：二次取大根（小根必违 tau1+tau3<=1）
    b, c = aT - S, Q - a * dth
    disc = b * b - 4.0 * c
    real = disc >= -_EPS * (b * b + np.abs(c) + 1.0)
    v2 = 0.5 * (-b + np.sqrt(np.maximum(disc, 0.0)))
    ok = np.isnan(V) & real & _feasible(v2, dq0, dq1, -np.inf, lo, v_max, aT)
    V = np.where(ok, v2, V)
    # 情形三（居中单调升 dq0<=V<=dq1）：一次方程；分母为零（aT==dq1−dq0）无解
    d = dq1 - dq0
    den = 2.0 * (aT - d)
    v3 = np.where(den != 0.0, (2.0 * a * dth - d * S) / np.where(den != 0.0, den, 1.0), np.nan)
    ok = np.isnan(V) & _feasible(v3, dq0, dq1, dq0, dq1, v_max, aT)
    V = np.where(ok, v3, V)
    # 情形四（居中单调降 dq1<=V<=dq0）：一次方程；分母为零（aT==dq0−dq1）无解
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
    """逐关节最短时限 T_min（巡航段恰为零的三角形；|V*|>v_max 时卡位反解），顺行/逆行至多一者有效；
    均无效返回 -inf（理论上不出现）。"""
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    # 顺行三角形（峰值居大）；|V*| 超限则卡位反解
    vf2 = a * dth + Q
    vf = np.sqrt(np.maximum(vf2, 0.0))
    ok_f = (vf2 >= 0.0) & (vf >= hi - _TOL)
    t_f = np.where(vf <= v_max + _TOL, (2.0 * vf - S) / a,
                   (dth + _brake_term(v_max, dq0, a) + _brake_term(v_max, dq1, a)) / v_max)
    # 逆行三角形（峰值居小）；|V*| 超限则卡位反解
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
    """过渡段符号加速度 +a / −a（v_from==v_to 时 0，零长过渡不产生 0/0）。"""
    if v_to > v_from:
        return a
    if v_to < v_from:
        return -a
    return 0.0


def _solve_cruise_one_side(u, dth, T, a):
    """解单侧过渡段巡航速度 V（u 为端速度、dth 为段位移、T 为段时长、a 为加速度幅值）。
    两半区间各取落自身区间的根，过滤过渡时长超段长的伪根，取 |V−u| 较小者；无合格根返回 NaN。"""
    aT = a * T
    cands = []
    # 情形一 V>=u：标准求根（大根常被过滤，小根靠近 u）
    B, C = 2.0 * (aT + u), u * u + 2.0 * a * dth
    disc = B * B - 4.0 * C
    if disc >= -_EPS * (B * B + abs(C) + 1.0):
        r = sqrt(max(disc, 0.0))
        # 双过滤：落自身半区间且 λ=|V−u|<=aT——数学根可能 λ>aT 越界出伪根
        # （伪根代回方程成立，但过渡段放不进 T 内）
        for v in (0.5 * (B - r), 0.5 * (B + r)):
            if v >= u - _TOL and abs(v - u) <= aT + _TOL:
                cands.append(v)
    # 情形二 V<=u：⚠️ 线性项系数是 2(aT−u)（aT 与 u 相减），写成 2(aT+u) 必错
    B, C = 2.0 * (aT - u), u * u - 2.0 * a * dth
    disc = B * B - 4.0 * C
    if disc >= -_EPS * (B * B + abs(C) + 1.0):
        r = sqrt(max(disc, 0.0))
        # 双过滤同情形一：v<=u+_TOL 且 λ=|V−u|<=aT
        for v in (0.5 * (-B - r), 0.5 * (-B + r)):
            if v <= u + _TOL and abs(v - u) <= aT + _TOL:
                cands.append(v)
    if not cands:
        return float("nan")
    return min(cands, key=lambda v: abs(v - u))          # 取 |V−u| 较小者（过渡最短）


def _solve_joint_lpb(th, times, dq0, dq_end, v_max, a):
    """单关节主路求解并直接生成分段折线区段表（th/times 含起点，dq0/dq_end 端速度，v_max/a 本关节限值）。
    区段表 = 起点过渡 + 各段巡航 + 中间点居中过渡 + 终点过渡，q_start 按精确位移累积（闭合性已验证）；
    校验不过（首末段无解/匀速段时长为负/|Vk| 超限）返回 None，由调用方整体回退。"""
    N = th.shape[0]
    T = np.diff(times)
    dth = np.diff(th)
    V = np.empty(N - 1)
    V[1:N - 2] = dth[1:N - 2] / T[1:N - 2]               # 中间段直线斜率即巡航速度
    V[0] = _solve_cruise_one_side(dq0, dth[0], T[0], a)  # 首段单侧过渡方程解巡航速度
    # 末段同式（末速代入）
    V[N - 2] = _solve_cruise_one_side(dq_end, dth[N - 2], T[N - 2], a)
    if not np.all(np.isfinite(V)):
        return None                                      # 首末段无合格根：该关节不可行
    lam = np.empty(N)                                    # 过渡时长：首 λ0、中间 λj、末 λ_{N−1}
    lam[0] = abs(V[0] - dq0) / a
    lam[1:N - 1] = np.abs(np.diff(V)) / a
    lam[N - 1] = abs(V[N - 2] - dq_end) / a
    # 匀速段时长：中间段扣两侧半过渡；首段含整段 λ0、末段含整段 λ_{N−1}
    cruise = T - 0.5 * (lam[:-1] + lam[1:])
    cruise[0] = T[0] - lam[0] - 0.5 * lam[1]
    cruise[-1] = T[-1] - 0.5 * lam[N - 2] - lam[N - 1]
    if np.any(cruise < -_TOL) or np.any(np.abs(V) > v_max + _TOL):
        return None                                      # 校验不过：整体回退
    pieces: List[_Piece] = []
    q = float(th[0])
    acc0 = _accel(dq0, V[0], a)
    pieces.append((float(times[0]), dq0, acc0, q))       # 起点过渡 θ̇0→V1（零长 λ0=0 无害）
    q += dq0 * lam[0] + 0.5 * acc0 * lam[0] ** 2
    for k in range(N - 1):
        head = lam[0] if k == 0 else 0.5 * lam[k]        # 段首过渡：首段整段 λ0，其余 λ_{k-1}/2
        # 段尾过渡：末段整段 λ_{N−1}，其余 λ_k/2
        tail = lam[N - 1] if k == N - 2 else 0.5 * lam[k + 1]
        t_cs = float(times[k] + head)
        t_ce = t_cs + max(float(cruise[k]), 0.0)         # 匀速段（边界舍入负时长钳 0，保时刻不降）
        pieces.append((t_cs, float(V[k]), 0.0, q))       # 本段巡航段（v=Vk、acc=0）
        q += float(V[k]) * (t_ce - t_cs)
        # 中间点居中过渡：路点处偏差相邻段相消，末端精确回到 θ_{N−1}
        if k < N - 2:
            lam_j = float(lam[k + 1])                    # 中间点 k+1 居中过渡全长 λ_{k+1}
            acc = _accel(float(V[k]), float(V[k + 1]), a)
            pieces.append((t_ce, float(V[k]), acc, q))   # 中间点 k+1 居中过渡 Vk→Vk+1
            q += float(V[k]) * lam_j + 0.5 * acc * lam_j ** 2
    acc = _accel(float(V[N - 2]), dq_end, a)
    # 终点过渡
    pieces.append((float(times[N - 1] - lam[N - 1]), float(V[N - 2]), acc, q))
    return pieces


# 单关节单区段（不可变约定：发布后禁止原地修改）
# (t_start, v0, acc, q_start)：起始时刻、初速度、恒定加速度（巡航段 0 / 过渡段 ±a）、起点位置
_Piece = Tuple[float, float, float, float]

# 发布的规划包（不可变约定：发布后禁止原地修改）
# (t_end, q_end, dq_end, pieces, starts)：末端时刻与保持状态 + 逐关节区段表 + 起始时刻数组（采样定位缓存）
_PlanData = Tuple[float, np.ndarray, np.ndarray, List[List[_Piece]], List[np.ndarray]]

# 序列无效时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class MultiJointTrapezoidTrajPlanner(TrajPlanner):

    def __init__(self, v_max, a):
        """构造：注入巡航速度上限 `v_max` 与加速度幅值 `a`（由 cfg 逐关节配置）。"""
        self._v_max = _as_joint_list("v_max", v_max)
        self._a = _as_joint_list("a", a)
        self._plan: Optional[_PlanData] = None           # 当前规划包（原子发布）
        self._hold: Optional[_Hold] = None               # 序列无效时维持当前状态的保持帧

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：多路点目标逐关节解抛物线过渡线性拼接。

        先做目标序列有效性判断；有效时逐关节解巡航速度与过渡时长并整体校验，任一关节不可行则整体回退为逐段停-走求解、段过短时拓展后重解，统一生成分段折线区段表后一次性原子发布。
        目标序列无效或 v_max/a 维度不符则维持当前状态，取不到状态时直接发布终点状态 home_arm；拓展后仍无解则维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象。
        :param target: 目标帧序列（≥2 帧）：各帧 `q` 为路点、`time` 为绝对到达时刻且严格递增；
            中间帧 `dq` 不参与拼接，末帧 `dq` 为末速（缺省取 0）。
        :return: 正常规划、序列无效或 v_max/a 维度不符维持当前状态、取不到状态直发终点状态与拓展后仍无解维持当前状态时均返回 `True`；
            正常路径取不到机械臂状态则 warn 保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标帧有效性判断（序列无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        now = _time.time()
        reason: Optional[str] = None                     # 首个无效原因（空 = 目标有效）
        if not targets:
            reason = "目标为空"                              # 无多段拼接可言
        elif len(targets) < 2:
            reason = f"目标帧数 {len(targets)} < 2（多路点拼接须 N=帧数+1≥3）"
        # 逐帧 q 有效性（q 锚定有效性：任一帧无效即整体无效）
        frames_q: List[np.ndarray] = []
        if reason is None:
            for f in targets:
                if f.q is None:
                    reason = "存在 q 为 None 的帧"
                    break
                tq = np.asarray(f.q, dtype=float).reshape(-1)
                if tq.size != home_arm.size:
                    reason = "帧 q 维度与 home_arm 不符"
                    break
                if not bool(np.all(np.isfinite(tq))):
                    reason = "存在 q 含非有限值（NaN/inf）的帧"
                    break
                frames_q.append(tq)
        # time 缺失并入无效目标（hold 当前状态）
        if reason is None and any(f.time is None for f in targets):
            reason = "存在 time 为 None 的帧"
        if reason is None:
            ts = [float(f.time) for f in targets]
            if any(not np.isfinite(t) for t in ts):
                reason = "存在 time 非有限的帧"
            elif any(ts[k + 1] <= ts[k] for k in range(len(ts) - 1)):
                reason = "到达时刻非严格递增"
            elif ts[0] <= now:
                reason = "首帧到达时刻已过期（须晚于当前时刻）"
        if reason is not None:
            # 序列无效：维持当前状态（hold 当前 q/dq，ddq 取 0）
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                f"plan：目标序列无效（{reason}），已维持当前状态（hold 当前 q/dq）；"
                "请给定 q 有效、time 严格递增的目标序列")
            st = arm.get_state_arm()
            if st is not None:
                qh = np.asarray(st.q, dtype=float).reshape(-1)
                tau_raw = getattr(st, "tau", None)       # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
                tau_h = None if tau_raw is None or np.size(tau_raw) != qh.size \
                    else np.asarray(tau_raw, dtype=float).reshape(-1)
                self._plan = None
                self._hold = (qh.copy(), np.asarray(st.dq, dtype=float).reshape(-1).copy(),
                              np.zeros_like(qh), tau_h)
                return True
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或离线试规划），取不到当前状态，"
                "已退回直接发布终点状态 home_arm 并返回 True")
            # 取不到状态：退回直接发布终点状态 home_arm（恒定保持段）
            self._publish_constant(now, home_arm)
            return True

        # ============ 2. 取机械臂当前状态与末帧末速 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            # 取不到当前状态：不发布（保留上次轨迹），返回 False
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        dq_end = np.zeros_like(home_arm) if targets[-1].dq is None \
            else np.asarray(targets[-1].dq, dtype=float).reshape(-1)

        # ============ 3. 逐关节参数校验与路点链构建 ============
        if self._v_max.size != home_arm.size or self._a.size != home_arm.size:
            # v_max/a 维度与关节不符（须逐关节配置）：降级维持当前状态
            tau_raw = getattr(st, "tau", None)           # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
            tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                else np.asarray(tau_raw, dtype=float).reshape(-1)
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.plan："
                f"v_max/a 长度（{self._v_max.size}/{self._a.size}）与关节维数 {home_arm.size} 不符"
                "（须逐关节配置列表），已降级维持当前状态（hold 当前 q/dq）；请检查 config")
            self._plan = None
            self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
            return True
        v_max = self._v_max
        a = self._a
        W = np.vstack([q0, np.stack(frames_q)])          # (N, n) 路点（含实时起点 θ0）
        times = np.concatenate([[now], np.asarray(ts)])  # (N,) 绝对时刻（含规划时刻 t0）

        # ============ 4. 逐关节主路求解 ============
        pieces: List[List[_Piece]] = []
        for i in range(home_arm.size):                   # 逐关节主路求解（n 小，标量循环清晰）
            piece_i = _solve_joint_lpb(W[:, i], times, float(dq0[i]), float(dq_end[i]),
                                       float(v_max[i]), float(a[i]))
            if piece_i is None:
                break                                    # 任一关节不可行 → 整体回退
            pieces.append(piece_i)

        # ============ 5. 主路可行直接发布 ============
        if len(pieces) == home_arm.size:
            self._publish(pieces, float(times[-1]), W[-1], dq_end)
            return True

        # ============ 6. 整体回退停-走求解 ============
        logger.warning(
            "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.plan："
            "多路点线性拼接校验不过（首末段无解/匀速段时长为负/巡航速度超限），"
            "已整体回退为逐段停-走求解；请调整路点时刻间距或放宽 v_max、a")
        pieces, t_end, extended = self._plan_fallback(W, times, dq0, dq_end, v_max, a)

        # ============ 7. 回退结果发布（仍无解 hold 当前状态） ============
        if pieces is None:
            # 理论不可达（拓展后仍无解，异常输入组合）：规划失败——回退维持当前状态（hold）
            tau_raw = getattr(st, "tau", None)           # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
            tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                else np.asarray(tau_raw, dtype=float).reshape(-1)
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                "plan：回退段时长拓展后仍无可行梯形解（异常输入组合），已回退维持当前状态（hold 当前 q/dq）")
            self._plan = None
            self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
            return True
        self._publish(pieces, t_end, W[-1], dq_end)
        return True

    def _plan_fallback(self, W, times, dq0, dq_end, v_max, a):
        """整体回退求解：逐段停-走梯形（中间衔接速度全 0、首段起速/末段末速保留）。
        段 T 过短时按最短时限拓展后重解（宁迟到不超限，末端时刻顺延、T 可为负）；
        返回 (pieces, t_end, extended)，pieces=None 表示拓展后仍无解，由调用方保安全恒定。"""
        N, n = W.shape
        zeros = np.zeros(n)
        pieces: List[List[_Piece]] = [[] for _ in range(n)]
        t_cur = float(times[0])
        extended = False
        for k in range(N - 1):
            dq0_seg = dq0 if k == 0 else zeros           # 停-走：中间衔接速度全取 0
            dq1_seg = dq_end if k == N - 2 else zeros    # 首段起速/末段末速保留实时目标
            dth = W[k + 1] - W[k]
            T = float(times[k + 1]) - t_cur              # 前段拓展则本段起点顺延（T 可为负）
            if T > 0.0:
                V, tau1, tau3, a1, a3 = _solve_cruise(dq0_seg, dq1_seg, dth, T, v_max, a)
            else:
                V = None                                 # 可用时长已耗尽：直接走拓展分支
            if V is None or not np.all(np.isfinite(V)):
                # 段 T 过短（部分关节无可行解）：逐关节解最短时限并拓展后重解（宁迟到不超限）
                t_min = float(np.max(_min_duration(dq0_seg, dq1_seg, dth, v_max, a)))
                t_new = max(T, t_min)
                if t_new <= T:                           # 浮点边界：微增保证重解可行
                    t_new = T + max(1e-12, 1e-12 * T)
                if t_new <= 0.0:
                    # 前段拓展已越过本路点且本段零位移零速：零长段直通（保持 t_cur）
                    for i in range(n):
                        pieces[i].append((t_cur, 0.0, 0.0, float(W[k + 1, i])))
                    continue
                logger.warning(
                    "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                    f"_plan_fallback：回退段 {k + 1} 期望时长 T={T:.6f}s 过短"
                    f"（梯形无可行解），已拓展为 T={t_new:.6f}s（宁迟到不超限）；"
                    "请增大路点间隔或放宽 v_max、a")
                extended = True
                T = t_new
                V, tau1, tau3, a1, a3 = _solve_cruise(dq0_seg, dq1_seg, dth, T, v_max, a)
            if not np.all(np.isfinite(V)):
                return None, None, extended              # 拓展后仍无解：理论不可达
            h1 = tau1 * T                                # 首匀变速段时长（逐关节）
            h3 = tau3 * T                                # 末匀变速段时长（逐关节）
            for i in range(n):
                v0 = float(dq0_seg[i])
                v = float(V[i])
                q = float(W[k, i])
                # 段首匀变速 dq0→V
                pieces[i].append((t_cur, v0, float(a1[i]), q))
                q += v0 * float(h1[i]) + 0.5 * float(a1[i]) * float(h1[i]) ** 2
                tc0 = t_cur + float(h1[i])
                # 匀速段（负时长钳 0）
                tc1 = tc0 + max(float(T - h1[i] - h3[i]), 0.0)
                pieces[i].append((tc0, v, 0.0, q))       # 巡航段（acc=0）
                q += v * (tc1 - tc0)
                # 段尾匀变速 V→dq1
                pieces[i].append((tc1, v, float(a3[i]), q))
            t_cur += T
        return pieces, t_cur, extended

    def _publish(self, pieces, t_end, q_end, dq_end):
        """打包不可变、一次性原子发布（并发契约）：区段表 + 起始时刻数组 + 末端保持状态。"""
        starts = [np.array([p[0] for p in pieces_i]) for pieces_i in pieces]
        self._plan = (float(t_end),
                      np.asarray(q_end, dtype=float).reshape(-1).copy(),
                      np.asarray(dq_end, dtype=float).reshape(-1).copy(),
                      pieces, starts)

    def _publish_constant(self, now, q):
        """发布恒定保持段：各关节单零速区段（t=now 起 v0=acc=0），t>=now 采样恒为 q。"""
        self._publish([[(now, 0.0, 0.0, float(q[i]))] for i in range(q.size)],
                      now, q, np.zeros_like(q))

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间逐关节定位区段求值。

        t>=t_end 直接保持末端状态（加速度归零）；否则逐关节 searchsorted 定位区段，
        按匀变速运动求 q/dq/ddq，t<t0 钳首段起点。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`——t<t0 钳首段起点、t>=t_end 保持末端（末帧速度，ddq=0）；
            区段内 ddq 巡航段为 0、过渡段为 ±a。
        """
        if self._plan is None:
            if self._hold is not None:
                # 序列无效后维持当前状态（hold）：返回保持帧（ddq 取 0）
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t_end, q_end, dq_end, pieces, starts = self._plan
        tv = float(t)
        if tv >= t_end:
            return TrajFrame(time=tv, q=q_end.copy(), dq=dq_end.copy(),
                             ddq=np.zeros_like(q_end))
        q = np.empty_like(q_end)
        dq = np.empty_like(q_end)
        ddq = np.empty_like(q_end)
        for i, (pieces_i, starts_i) in enumerate(zip(pieces, starts)):
            idx = int(np.searchsorted(starts_i, tv, side="right")) - 1
            idx = min(max(idx, 0), len(pieces_i) - 1)    # t<t0 钳首段（s 亦随钳位归 0）
            t_start, v0, acc, q_start = pieces_i[idx]
            s = max(tv - t_start, 0.0)
            q[i] = q_start + v0 * s + 0.5 * acc * s * s
            dq[i] = v0 + acc * s
            ddq[i] = acc
        return TrajFrame(time=tv, q=q, dq=dq, ddq=ddq)
