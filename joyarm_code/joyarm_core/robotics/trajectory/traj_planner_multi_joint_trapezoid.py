"""MultiJointTrapezoidTrajPlanner —— 多路点抛物线过渡线性拼接规划（注册名 multi_joint_trapezoid_traj_planner）

1. 多路点目标（≥2 帧，路点数 N=帧数+1≥3）逐关节拼接（docs/chapt5_trajectory.md §3.3 四步）：
   中间段巡航速度 Vk=Δθk/Tk 取直线斜率；首末段由单侧过渡位移方程 V·T−(V−u)|V−u|/(2a)=Δθ
   （u 为起点实时速度 / 末帧速度）二次方程解出——两半区间情形各取落自身区间的根、
   过渡时长过滤 λ=|V−u|/a≤T（方程的数学根可能 λ>T 越界出伪根）、最后取 |V−u| 较小者；
2. 逐关节求解后整体校验（①首末段有解、③各段匀速段时长≥0、|Vk|≤v_max）：任一关节不满足
   → 整体回退为逐段 2.3 单段求解（停-走：中间衔接速度全取 0、首段起速/末段末速保留，
   复用 2.3 的 _solve_cruise/_min_duration/_broadcast），段内 T 过短时解最短时限拓展后重解
   （宁迟到不超限，拓展告警去重一次），回退后仍精确途经全部路点；
3. 主路与回退统一为逐关节分段折线区段表 [(t_start, v0, acc, q_start)]（起点过渡 + 各段巡航 +
   中间点居中过渡 + 终点过渡；q_start 在 plan 时按精确位移 v0·h+½·acc·h² 累积定死——闭合性
   已数学验证，零长段 λ=0 保留无害），打包不可变、一次性原子发布；sample 逐关节 searchsorted
   定段求值，t<t0 钳首段起点、t≥t_end 保持末端（末端状态=末路点 θ、末帧速度）；
4. 帧数不足 2 / q 无效 / 到达时刻非严格递增（含首帧已过期）→ warn 去重 + 恒定 q_home + True；
   q 全有效而 time=None → ValueError；v_max/a 标量或 (n,)（__init__ 校验正有限，plan 时广播）。
"""
from __future__ import annotations

import logging
import time as _time
from math import sqrt
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from .traj_planner_single_joint_trapezoid import (
    _broadcast,
    _min_duration,
    _solve_cruise,
)
from ...utils.types import TrajFrame

__all__ = ["MultiJointTrapezoidTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_joint_trapezoid")

# 单关节单区段（不可变约定：发布后禁止原地修改）
# (t_start, v0, acc, q_start)：起始时刻、初速度、恒定加速度（巡航段 0 / 过渡段 ±a）、起点位置
_Piece = Tuple[float, float, float, float]

# 发布的规划包（不可变约定：发布后禁止原地修改）
# (t_end, q_end, dq_end, pieces, starts)：末端时刻与保持状态 + 逐关节区段表 + 起始时刻数组（采样定位缓存）
_PlanData = Tuple[float, np.ndarray, np.ndarray, List[List[_Piece]], List[np.ndarray]]

_TOL = 1e-9     # 可行性容差（半区间归属 / λ<=T / 匀速段时长>=0 / |V|<=v_max）
_EPS = 1e-12    # 二次判别式负值容忍（边界双根的浮点舍入）


def _accel(v_from, v_to, a):
    """过渡段符号加速度 +a / −a（v_from==v_to 时 0，零长过渡不产生 0/0）。"""
    if v_to > v_from:
        return a
    if v_to < v_from:
        return -a
    return 0.0


def _solve_cruise_one_side(u, dth, T, a):
    """解单侧过渡段巡航速度 V：位移方程 V·T−(V−u)|V−u|/(2a)=dth（首段 u=起点速度、末段 u=末速）。

    按 V 与端速 u 的大小关系分两个半区间情形（同一方程在半区间上的两个代数分支）：
      - V>=u：V²−2(aT+u)V+(u²+2a·dth)=0，两根 aT+u±√D；
      - V<=u：V²+2(aT−u)V+(u²−2a·dth)=0，两根 u−aT±√D（线性项系数是 2(aT−u)，符号颠倒必错）。
    两情形各取落在自身半区间的根，再过滤 |V−u|<=aT（方程的数学根可能 λ=|V−u|/a>aT 越界，
    如正位移配负端速且 T 短时会出伪根——该伪根代回方程成立但过渡段根本放不进 T 内），
    最后取 |V−u| 较小者（贴近端速、过渡最短）；无合格根返回 NaN（该关节不可行）。

    :param u: 端速度（首段=起点实时速度、末段=末帧速度），rad/s。
    :param dth: 本段位移，rad。
    :param T: 本段时长，s。
    :param a: 加速度幅值，rad/s²。
    :return: 巡航速度 V，rad/s（无合格根为 NaN）。
    """
    aT = a * T
    cands = []
    # 情形一 V>=u：V²−2(aT+u)V+(u²+2a·dth)=0，标准求根（大根 |V-u|>=aT 常被过滤，小根靠近 u）
    B, C = 2.0 * (aT + u), u * u + 2.0 * a * dth
    disc = B * B - 4.0 * C
    if disc >= -_EPS * (B * B + abs(C) + 1.0):
        r = sqrt(max(disc, 0.0))
        for v in (0.5 * (B - r), 0.5 * (B + r)):
            if v >= u - _TOL and abs(v - u) <= aT + _TOL:  # 半区间 + λ<=T 双过滤
                cands.append(v)
    # 情形二 V<=u：V²+2(aT−u)V+(u²−2a·dth)=0，⚠️ 线性项系数是 2(aT−u)（aT 与 u 相减），
    # 写成 2(aT+u) 必错——两情形一次项符号相反
    B, C = 2.0 * (aT - u), u * u - 2.0 * a * dth
    disc = B * B - 4.0 * C
    if disc >= -_EPS * (B * B + abs(C) + 1.0):
        r = sqrt(max(disc, 0.0))
        for v in (0.5 * (-B - r), 0.5 * (-B + r)):
            if v <= u + _TOL and abs(v - u) <= aT + _TOL:  # 半区间 + λ<=T 双过滤
                cands.append(v)
    if not cands:
        return float("nan")
    return min(cands, key=lambda v: abs(v - u))            # 取 |V−u| 较小者（过渡最短）


def _solve_joint_lpb(th, times, dq0, dq_end, v_max, a):
    """单关节主路求解（§3.3 四步①~④）并直接生成分段折线区段表。

    :param th: `(N,)` 路点位置（含起点 θ0=实时位置），rad。
    :param times: `(N,)` 路点绝对时刻（含起点 t0=规划时刻，严格递增），s。
    :param dq0: 起点速度（实时状态，可非零），rad/s。
    :param dq_end: 末速（末帧 dq，缺省 0），rad/s。
    :param v_max: 本关节巡航速度上限，rad/s。
    :param a: 本关节加速度幅值，rad/s²。
    :return: 区段表 [(t_start, v0, acc, q_start)]——起点过渡 θ̇0→V1、各段巡航（v=Vk, acc=0）、
        各中间点居中过渡 Vk→Vk+1、终点过渡 V_{N-1}→末速；④校验不过（①无解 / 匀速段时长为负 /
        |Vk| 超限）返回 None，由调用方整体回退。

    **闭合性**：首末段巡航速度由含端侧过渡的位移方程解出，中间路点两侧过渡的位移亏差逐段
        相消（路点 j 处位置=θj+λj(V_{j+1}−Vj)/8 的滑过偏差），末端位置精确回到 θ_{N-1}。
    """
    N = th.shape[0]
    T = np.diff(times)
    dth = np.diff(th)
    V = np.empty(N - 1)
    V[1:N - 2] = dth[1:N - 2] / T[1:N - 2]                  # ① 中间段：直线斜率即巡航速度
    V[0] = _solve_cruise_one_side(dq0, dth[0], T[0], a)     # ① 首段：单侧过渡位移方程
    V[N - 2] = _solve_cruise_one_side(dq_end, dth[N - 2], T[N - 2], a)  # ① 末段同式（末速代入）
    if not np.all(np.isfinite(V)):
        return None                                         # ① 无合格根：该关节不可行
    lam = np.empty(N)                                       # ② 过渡时长 λ0、λj（中间）、λ_{N-1}
    lam[0] = abs(V[0] - dq0) / a
    lam[1:N - 1] = np.abs(np.diff(V)) / a
    lam[N - 1] = abs(V[N - 2] - dq_end) / a
    # ③ 各段匀速段时长：中间段 T−(λ_{k-1}+λ_k)/2；首段另计整段 λ0、末段另计整段 λ_{N-1}
    cruise = T - 0.5 * (lam[:-1] + lam[1:])
    cruise[0] = T[0] - lam[0] - 0.5 * lam[1]
    cruise[-1] = T[-1] - 0.5 * lam[N - 2] - lam[N - 1]
    if np.any(cruise < -_TOL) or np.any(np.abs(V) > v_max + _TOL):
        return None                                         # ④ 校验不过：整体回退
    pieces: List[_Piece] = []
    q = float(th[0])
    acc0 = _accel(dq0, V[0], a)
    pieces.append((float(times[0]), dq0, acc0, q))          # 起点过渡 θ̇0→V1（零长 λ0=0 无害）
    q += dq0 * lam[0] + 0.5 * acc0 * lam[0] ** 2
    for k in range(N - 1):
        head = lam[0] if k == 0 else 0.5 * lam[k]           # 段首过渡：首段整段 λ0，其余 λ_{k-1}/2
        tail = lam[N - 1] if k == N - 2 else 0.5 * lam[k + 1]  # 段尾过渡：末段整段 λ_{N-1}，其余 λ_k/2
        t_cs = float(times[k] + head)
        t_ce = t_cs + max(float(cruise[k]), 0.0)            # 匀速段（边界舍入负时长钳 0，保时刻不降）
        pieces.append((t_cs, float(V[k]), 0.0, q))          # 本段巡航段（v=Vk、acc=0）
        q += float(V[k]) * (t_ce - t_cs)
        if k < N - 2:
            lam_j = float(lam[k + 1])                       # 中间点 k+1 居中过渡全长 λ_{k+1}
            acc = _accel(float(V[k]), float(V[k + 1]), a)
            pieces.append((t_ce, float(V[k]), acc, q))      # 中间点 k+1 居中过渡 Vk→Vk+1
            q += float(V[k]) * lam_j + 0.5 * acc * lam_j ** 2
    acc = _accel(float(V[N - 2]), dq_end, a)
    pieces.append((float(times[N - 1] - lam[N - 1]), float(V[N - 2]), acc, q))  # 终点过渡
    return pieces


class MultiJointTrapezoidTrajPlanner(TrajPlanner):

    def __init__(self, v_max=4.5, a=5.0):
        """梯形参数经 config `robotics.trajectory` 条目键注入（缺省即无参可用）。

        :param v_max: 巡航速度上限，rad/s；标量或 (n,) 序列，plan 时广播到各关节。
        :param a: 加速度幅值，rad/s²；标量或 (n,) 序列，plan 时广播到各关节。
        """
        self._v_max = np.atleast_1d(np.asarray(v_max, dtype=float)).reshape(-1)
        self._a = np.atleast_1d(np.asarray(a, dtype=float)).reshape(-1)
        for name, arr in (("v_max", self._v_max), ("a", self._a)):
            if arr.size == 0 or not np.all(np.isfinite(arr) & (arr > 0.0)):
                raise ValueError(
                    "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                    f"__init__：{name} 须为正有限数（收到 {arr.tolist()}）；"
                    "请检查 config robotics.trajectory 条目键或构造参数")
        self._plan: Optional[_PlanData] = None    # 当前规划包（原子发布）
        self._short_warned: bool = False          # 帧数不足告警去重（校验通过的规划后复位）
        self._invalid_warned: bool = False        # 目标无效告警去重（校验通过的规划后复位）
        self._fallback_warned: bool = False       # 整体回退告警去重（主路成功的规划后复位）
        self._extend_warned: bool = False         # 回退段时长拓展告警去重（未拓展的规划后复位）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：多路点目标（≥2 帧）逐关节解抛物线过渡线性拼接，任一关节不可行整体回退停-走。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq）。
        :param target: 目标帧序列（≥2 帧）：各帧 `q` 为路点位置、`time` 为绝对到达时刻（严格递增），
            中间帧 `dq` 不参与拼接、末帧 `dq` 为末速（缺省取 0）。
        :return: 是否完成规划（帧数不足/q 无效/时刻非严格递增回退恒定 q_home 亦返回 `True`）。
        :raises ValueError: q 全部有效但存在帧 `time=None`；或 v_max/a 序列长度与关节维数不符。
        :raises RuntimeError: `arm.get_state_arm()` 返回 `None`。

        **实现**：§3.3 四步逐关节求解（①首末段二次方程+中间段斜率定巡航速度、②λ=|ΔV|/a 定过渡
            时长、③段首过渡+匀速+段尾过渡三子段、④整体校验），任一关节不过 → 整体回退逐段 2.3
            单段求解（停-走，段 T 过短拓展宁迟到不超限）；主路与回退统一生成分段折线后一次性发布。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        q_home = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        now = _time.time()
        if len(targets) < 2:
            # 帧数不足：N=帧数+1<3 无多段拼接可言——warn 去重 + 恒定 q_home
            if not self._short_warned:
                logger.warning(
                    "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                    f"plan：目标帧数 {len(targets)} < 2（多路点拼接须 N=帧数+1≥3），"
                    "已回退恒定 q_home；请一次写入至少 2 帧路点（set_target_trajframe 序列）")
                self._short_warned = True
            self._publish_constant(now, q_home)
            return True
        # 逐帧 q 有效性（q 锚定有效性：任一帧无效即整体无效）
        frames_q: List[np.ndarray] = []
        reason: Optional[str] = None
        for f in targets:
            if f.q is None:
                reason = "存在 q 为 None 的帧"
                break
            tq = np.asarray(f.q, dtype=float).reshape(-1)
            if tq.size != q_home.size:
                reason = "帧 q 维度与 home_arm 不符"
                break
            frames_q.append(tq)
        if reason is None and any(f.time is None for f in targets):
            # q 全有效但 time 缺失：属使用错误（绕过封装手写 TrajFrame 漏填）——显性报错
            raise ValueError(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                "plan：目标帧存在 time=None（多路点拼接需各帧时间字段定各段时长；"
                "请经 set_target_trajframe 封装设置或补全各帧 TrajFrame.time）")
        if reason is None:
            ts = [float(f.time) for f in targets]
            if any(ts[k + 1] <= ts[k] for k in range(len(ts) - 1)):
                reason = "到达时刻非严格递增"
            elif ts[0] <= now:
                reason = "首帧到达时刻已过期（须晚于当前时刻）"
        if reason is not None:
            # 无效目标：warn 去重 + 零速度退化段 = 恒定保持 q_home
            if not self._invalid_warned:
                logger.warning(
                    "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                    f"plan：目标帧无效（{reason}），已回退恒定 q_home；请检查路点序列")
                self._invalid_warned = True
            self._publish_constant(now, q_home)
            return True
        self._short_warned = False       # 校验通过的规划后复位告警去重
        self._invalid_warned = False
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        dq_end = np.zeros_like(q_home) if targets[-1].dq is None \
            else np.asarray(targets[-1].dq, dtype=float).reshape(-1)
        v_max = _broadcast("v_max", self._v_max, q_home.size)   # 逐关节梯形参数广播
        a = _broadcast("a", self._a, q_home.size)
        W = np.vstack([q0, np.stack(frames_q)])             # (N, n) 路点（含实时起点 θ0）
        times = np.concatenate([[now], np.asarray(ts)])     # (N,) 绝对时刻（含规划时刻 t0）
        pieces: List[List[_Piece]] = []
        for i in range(q_home.size):                        # 逐关节主路求解（n 小，标量循环清晰）
            piece_i = _solve_joint_lpb(W[:, i], times, float(dq0[i]), float(dq_end[i]),
                                       float(v_max[i]), float(a[i]))
            if piece_i is None:
                break                                       # 任一关节不可行 → 整体回退
            pieces.append(piece_i)
        if len(pieces) == q_home.size:
            # 主路全部关节可行：直接发布（本类主路不做时长拓展）
            self._fallback_warned = False                   # 主路成功的规划后复位回退告警
            self._extend_warned = False                     # 未拓展的规划后复位拓展告警
            self._publish(pieces, float(times[-1]), W[-1], dq_end)
            return True
        if not self._fallback_warned:
            logger.warning(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner.plan："
                "多路点线性拼接校验不过（首末段无解/匀速段时长为负/巡航速度超限），"
                "已整体回退为逐段 2.3 单段求解（停-走）；请调整路点时刻间距或放宽 v_max、a")
            self._fallback_warned = True
        pieces, t_end, extended = self._plan_fallback(W, times, dq0, dq_end, v_max, a)
        if pieces is None:
            # 理论不可达（拓展后仍无解，异常输入组合）：保安全——恒定保持当前 q0，放弃本次运动
            logger.error(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                "plan：回退段时长拓展后仍无可行梯形解（异常输入组合），已回退恒定保持当前 q0")
            self._publish_constant(now, q0)
            return True
        if not extended:
            self._extend_warned = False                     # 未拓展的规划后复位拓展告警
        self._publish(pieces, t_end, W[-1], dq_end)
        return True

    def _plan_fallback(self, W, times, dq0, dq_end, v_max, a):
        """整体回退求解：逐段 2.3 单段梯形（停-走），复用 2.3 的解 V / 最短时限 / 广播三函数。

        :param W: `(N, n)` 路点位置（含实时起点），rad。
        :param times: `(N,)` 路点绝对时刻（含规划时刻），s。
        :param dq0: `(n,)` 起点速度（首段起速），rad/s。
        :param dq_end: `(n,)` 末速（末段末速），rad/s。
        :param v_max: `(n,)` 巡航速度上限，rad/s。
        :param a: `(n,)` 加速度幅值，rad/s²。
        :return: `(pieces, t_end, extended)`——逐关节区段表、实际末端时刻（段拓展会顺延其后各段
            起点，到达时刻晚于请求）、是否发生时长拓展；pieces=None 表示拓展后仍无解
            （理论不可达，调用方保安全回退恒定）。
        """
        N, n = W.shape
        zeros = np.zeros(n)
        pieces: List[List[_Piece]] = [[] for _ in range(n)]
        t_cur = float(times[0])
        extended = False
        for k in range(N - 1):
            dq0_seg = dq0 if k == 0 else zeros              # 停-走：中间衔接速度全取 0
            dq1_seg = dq_end if k == N - 2 else zeros       # 首段起速/末段末速保留实时目标
            dth = W[k + 1] - W[k]
            T = float(times[k + 1]) - t_cur                 # 前段拓展则本段起点顺延（T 可为负）
            if T > 0.0:
                V, tau1, tau3, a1, a3 = _solve_cruise(dq0_seg, dq1_seg, dth, T, v_max, a)
            else:
                V = None                                    # 可用时长已耗尽：直接走拓展分支
            if V is None or not np.all(np.isfinite(V)):
                # 段 T 过短（部分关节无可行解）：逐关节解最短时限并拓展后重解（宁迟到不超限）
                t_min = float(np.max(_min_duration(dq0_seg, dq1_seg, dth, v_max, a)))
                t_new = max(T, t_min)
                if t_new <= T:                              # 浮点边界：微增保证重解可行
                    t_new = T + max(1e-12, 1e-12 * T)
                if t_new <= 0.0:
                    # 前段拓展已越过本路点且本段零位移零速：零长段直通（保持 t_cur）
                    for i in range(n):
                        pieces[i].append((t_cur, 0.0, 0.0, float(W[k + 1, i])))
                    continue
                if not self._extend_warned:
                    logger.warning(
                        "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                        f"_plan_fallback：回退段 {k + 1} 期望时长 T={T:.6f}s 过短"
                        f"（梯形无可行解），已拓展为 T={t_new:.6f}s（宁迟到不超限，"
                        "同类拓展只告警一次）；请增大路点间隔时间或减小位移/放宽 v_max、a")
                    self._extend_warned = True
                extended = True
                T = t_new
                V, tau1, tau3, a1, a3 = _solve_cruise(dq0_seg, dq1_seg, dth, T, v_max, a)
            if not np.all(np.isfinite(V)):
                return None, None, extended                 # 拓展后仍无解：理论不可达
            h1 = tau1 * T                                   # 首匀变速段时长（逐关节）
            h3 = tau3 * T                                   # 末匀变速段时长（逐关节）
            for i in range(n):
                v0 = float(dq0_seg[i])
                v = float(V[i])
                q = float(W[k, i])
                pieces[i].append((t_cur, v0, float(a1[i]), q))          # 段首匀变速 dq0→V
                q += v0 * float(h1[i]) + 0.5 * float(a1[i]) * float(h1[i]) ** 2
                tc0 = t_cur + float(h1[i])
                tc1 = tc0 + max(float(T - h1[i] - h3[i]), 0.0)          # 匀速段（负时长钳 0）
                pieces[i].append((tc0, v, 0.0, q))                      # 巡航段（acc=0）
                q += v * (tc1 - tc0)
                pieces[i].append((tc1, v, float(a3[i]), q))             # 段尾匀变速 V→dq1
            t_cur += T
        return pieces, t_cur, extended

    def _publish(self, pieces, t_end, q_end, dq_end):
        """打包不可变、一次性原子发布（并发契约）：区段表 + 起始时刻数组 + 末端保持状态。"""
        starts = [np.array([p[0] for p in pieces_i]) for pieces_i in pieces]  # 采样定位缓存
        self._plan = (float(t_end),
                      np.asarray(q_end, dtype=float).reshape(-1).copy(),
                      np.asarray(dq_end, dtype=float).reshape(-1).copy(),
                      pieces, starts)

    def _publish_constant(self, now, q):
        """发布恒定保持段：各关节单零速区段（t=now 起 v0=acc=0），t>=now 采样恒为 q。"""
        self._publish([[(now, 0.0, 0.0, float(q[i]))] for i in range(q.size)],
                      now, q, np.zeros_like(q))

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间逐关节 searchsorted 定段求值（q=q_start+v0·s+½·acc·s²、dq=v0+acc·s、ddq=acc）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`——t<t0 钳首段起点（θ0, θ̇0）、t>=t_end 保持末端
            （θ_{N-1}, 末帧速度，ddq=0）；区段内 ddq 巡航段为 0、过渡段为 ±a。
        """
        if self._plan is None:
            raise RuntimeError(
                "traj_planner_multi_joint_trapezoid.py - MultiJointTrapezoidTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t_end, q_end, dq_end, pieces, starts = self._plan
        tv = float(t)
        if tv >= t_end:
            # 超末端：保持末端状态（位置、速度保持，加速度归零）
            return TrajFrame(time=tv, q=q_end.copy(), dq=dq_end.copy(),
                             ddq=np.zeros_like(q_end))
        q = np.empty_like(q_end)
        dq = np.empty_like(q_end)
        ddq = np.empty_like(q_end)
        for i, (pieces_i, starts_i) in enumerate(zip(pieces, starts)):
            idx = int(np.searchsorted(starts_i, tv, side="right")) - 1
            idx = min(max(idx, 0), len(pieces_i) - 1)       # t<t0 钳首段（s 亦随钳位归 0）
            t_start, v0, acc, q_start = pieces_i[idx]
            s = max(tv - t_start, 0.0)
            q[i] = q_start + v0 * s + 0.5 * acc * s * s
            dq[i] = v0 + acc * s
            ddq[i] = acc
        return TrajFrame(time=tv, q=q, dq=dq, ddq=ddq)
