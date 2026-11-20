"""SingleJointTrapezoidTrajPlanner —— 到单点关节目标的梯形速度规划

1. 目标帧有效性判断：target 须为单帧且 `q` 非 None、维度与 `home_arm` 一致（`dq` 为终点速度、缺省取 0）。
2. 规划器的工作原理：由当前 `(q0, dq0)` 到目标 `(q1, dq1)`，在限加速度 `a`、限巡航速度 `v_max` 下解
   「首匀变速 - 巡航 - 末匀变速」三区段梯形段（加速度分段恒定 ±a / 0）；巡航速度 `V` 按
   「居大 / 居小 / 居中升 / 居中降」四情形掩码向量化解出（固定顺序取首个可行）；
   时长 `T` = 目标绝对时刻 − 当前时刻，采样按绝对时间求值、`τ` 钳位 `[0, 1]`（超出时刻保持末状态）；
   四情形解 V、最短时限与构造参数广播由本文件自持私有助手承担。
3. 无效与故障时保底：帧无效（帧数非 1、q None/维度不符/非有限、time 无效）则直发 home_arm
   恒定段；目标已过期恒定发布目标 q1（维持终点状态）；T 过短无可行解时逐关节
   解最短时限 T_min（三角形 / 限速卡位）拓展 T 后重解（宁迟到不超限），拓展后仍无可行解则
   恒定保持当前 q0 放弃本次运动；其他非规划类意外情况（如取不到机械臂状态）
   则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["SingleJointTrapezoidTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_joint_trapezoid")

_TOL = 1e-9                                              # 可行性容差（情形区间端点 / |V|<=v_max / tau1+tau3<=1）
_EPS = 1e-12                                             # 二次判别式负值容忍（三角形边界双根的浮点舍入）


def _brake_term(v, v_end, a):
    """位移方程的匀变速修正项 `(v−v_end)|v−v_end|/(2a)`（首末段同形式，v 为巡航速度）。"""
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
    """四情形解各关节巡航速度 `V`（同一单调映射的代数分支，固定顺序取首个可行）。
    dq0/dq1/dth/T/v_max/a：起终点速度、位移、时长、巡航上限、加速度幅值（(n,)，rad/s、rad、s、rad/s、rad/s²）。
    返回 (V, tau1, tau3, a1, a3)：无可行解关节 V 为 NaN；tau1/tau3 首末匀变速段归一化时长；a1/a3 为符号加速度 ±a。"""
    aT = a * T                                           # 匀变速段的归一化速度增量基数
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    V = np.full_like(dq0, np.nan)
    # 情形一（匀速最大 V>=dq0 且 V>=dq1）：V²−(aT+S)V+(aΔθ+Q)=0 取小根（大根必违 tau1+tau3<=1）
    b, c = aT + S, a * dth + Q
    disc = b * b - 4.0 * c
    real = disc >= -_EPS * (b * b + np.abs(c) + 1.0)     # 双根边界的浮点舍入容忍
    v1 = 0.5 * (b - np.sqrt(np.maximum(disc, 0.0)))
    ok = np.isnan(V) & real & _feasible(v1, dq0, dq1, hi, np.inf, v_max, aT)
    V = np.where(ok, v1, V)
    # 情形二（匀速最小 V<=dq0 且 V<=dq1）：V²+(aT−S)V+(Q−aΔθ)=0 取大根（小根必违 tau1+tau3<=1）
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
    """逐关节最短时限 `T_min`（巡航段恰为零的三角形；`|V*|>v_max` 时代入 `V=±v_max` 反解）。
    dq0/dq1/dth/v_max/a 语义同 `_solve_cruise`；返回 (n,) 最短时限，s。
    顺行/逆行三角形按峰值与两端速度大小关系至多一者有效（边界重合时同值），均无效关节返回 `-inf`（理论上不出现）。"""
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    # 顺行三角形（峰值居大 V*=√(aΔθ+Q)>=max(dq0,dq1)，须 aΔθ+Q>=0；|V*|超限则卡位反解）
    vf2 = a * dth + Q
    vf = np.sqrt(np.maximum(vf2, 0.0))
    ok_f = (vf2 >= 0.0) & (vf >= hi - _TOL)
    t_f = np.where(vf <= v_max + _TOL, (2.0 * vf - S) / a,
                   (dth + _brake_term(v_max, dq0, a) + _brake_term(v_max, dq1, a)) / v_max)
    # 逆行三角形（峰值居小 V*=−√(Q−aΔθ)<=min(dq0,dq1)，须 Q−aΔθ>=0；|V*|超限则卡位反解）
    vr2 = Q - a * dth
    vr = -np.sqrt(np.maximum(vr2, 0.0))
    ok_r = (vr2 >= 0.0) & (vr <= lo + _TOL)
    t_r = np.where(-vr <= v_max + _TOL, (S - 2.0 * vr) / a,
                   (dth + _brake_term(-v_max, dq0, a) + _brake_term(-v_max, dq1, a)) / -v_max)
    return np.maximum(np.where(ok_f, t_f, -np.inf), np.where(ok_r, t_r, -np.inf))


def _broadcast(name, arr, n):
    """构造参数广播到关节维数 `n`：`(1,)` 复制、`(n,)` 原样，其余长度报错。"""
    if arr.size == 1:
        return np.full(n, arr[0])
    if arr.size != n:
        raise ValueError(
            "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
            f"plan：{name} 序列长度 {arr.size} 与关节维数 {n} 不符（须标量或 ({n},) 序列，"
            "plan 时广播）；请检查 config robotics.trajectory 条目键或构造参数")
    return arr


# 发布的梯形段（不可变约定：发布后禁止原地修改）
# (t0, T, q0, q1, dq0, dq1, V, tau1, tau3, a1, a3)：标量 ×2 + (n,) ×9，
# V 为巡航速度，tau1/tau3 为首末匀变速段归一化时长，a1/a3 为其符号加速度（±a）
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                 np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class SingleJointTrapezoidTrajPlanner(TrajPlanner):

    def __init__(self, v_max=4.5, a=5.0):
        """构造：注入巡航速度上限 `v_max` 与加速度幅值 `a`（经 config `robotics.trajectory` 条目键，缺省即无参可用；均须正有限，标量或 (n,) 序列，plan 时广播到各关节）。"""
        self._v_max = np.atleast_1d(np.asarray(v_max, dtype=float)).reshape(-1)
        self._a = np.atleast_1d(np.asarray(a, dtype=float)).reshape(-1)
        for name, arr in (("v_max", self._v_max), ("a", self._a)):
            if arr.size == 0 or not np.all(np.isfinite(arr) & (arr > 0.0)):
                raise ValueError(
                    "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                    f"__init__：{name} 须为正有限数（收到 {arr.tolist()}）；"
                    "请检查 config robotics.trajectory 条目键或构造参数")
        self._seg: Optional[_Segment] = None             # 当前梯形段（原子发布）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单帧关节目标由当前状态解梯形速度段（限加速度 + 限巡航速度三区段）。

        先做目标帧有效性判断；有效时在给定 T 下四情形解各关节巡航速度 V（固定顺序取首个可行），
        部分关节无可行解时逐关节解最短时限 T_min 并拓展 T 后重解（可到 tau1+tau3=1 的三角退化、
        巡航段为空；宁迟到不超限），拓展后仍无解则保安全恒定保持当前 q0；帧无效直发零速度退化段
        （恒定 home_arm）并返回 True，目标已过期直接恒定发布目标 q1；取不到机械臂状态则告警、
        保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq）。
        :param target: 目标帧，单点或序列——仅取单帧的 `q/dq/time`（`dq` 为终点速度、缺省则取 0）。
        :return: 是否完成规划（帧无效直发恒定 home_arm、拓展后仍无解保 q0 亦返回 `True`；取不到机械臂状态返回 `False`）。
        :raises ValueError: v_max/a 序列长度与关节维数不符（plan 时 `_broadcast` 广播校验）。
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
        zeros = np.zeros_like(home_arm)
        if fault:
            # 帧无效直发 home：零速度退化段恒定保持 home_arm（限速由电机内部与 backend 限位承担）
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner.plan："
                f"目标帧无效（{fault}），已直发 home_arm 恒定段并返回 True；"
                "请写入 q 非 None、有限、维度与 home_arm 一致且 time 有效的单帧目标")
            self._seg = (now, 0.0, home_arm.copy(), home_arm.copy(), zeros.copy(), zeros.copy(),
                         zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())
            return True
        if float(t_goal) <= now:
            # 目标已过期：不规划梯形段，恒定发布目标 q1
            self._seg = (now, 0.0, q1.copy(), q1.copy(), zeros.copy(), zeros.copy(),
                         zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner.plan："
                "get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            # 分支 3：取不到当前状态——不发布（保留上次轨迹），返回 False
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        dq1 = zeros if targets[0].dq is None \
            else np.asarray(targets[0].dq, dtype=float).reshape(-1)

        # ============ 3. 解巡航速度 ============
        v_max = _broadcast("v_max", self._v_max, home_arm.size)
        a = _broadcast("a", self._a, home_arm.size)
        dth = q1 - q0
        T = float(t_goal) - now                          # 已过期分支已拦截，此处 T > 0
        V, tau1, tau3, a1, a3 = _solve_cruise(dq0, dq1, dth, T, v_max, a)

        # ============ 4. 最短时限拓展重解 ============
        if not np.all(np.isfinite(V)):
            # T 过短（部分关节无可行解）：逐关节解最短时限并拓展（宁迟到不超限），随后用新 T 重解
            t_min = float(np.max(_min_duration(dq0, dq1, dth, v_max, a)))
            t_new = max(T, t_min)
            if t_new <= T:                               # 浮点边界：微增保证重解可行
                t_new = T + max(1e-12, 1e-12 * T)
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                f"plan：期望时长 T={T:.6f}s 过短（梯形无可行解），已拓展为 T={t_new:.6f}s"
                "（宁迟到不超限）；请增大目标帧 time 或减小位移/放宽 v_max、a")
            T = t_new
            V, tau1, tau3, a1, a3 = _solve_cruise(dq0, dq1, dth, T, v_max, a)
        if not np.all(np.isfinite(V)):
            # 理论不可达（拓展后仍无解，异常输入组合）：保安全——恒定保持当前 q0，放弃本次运动
            logger.warning(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                "plan：时长拓展后仍无可行梯形解（异常输入组合），已回退恒定保持当前 q0")
            self._seg = (now, 0.0, q0.copy(), q0.copy(), zeros.copy(), zeros.copy(),
                         zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())
            return True

        # ============ 5. 打包发布 ============
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, T, q0.copy(), q1.copy(), dq0.copy(), dq1.copy(),
                     V.copy(), tau1.copy(), tau3.copy(), a1.copy(), a3.copy())
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求值，`τ` 钳位 `[0, 1]`（超终点保持末状态，三区段分段求值）。

        `τ = (t − t0)/T` 钳位 `[0, 1]`，按首匀变速 / 巡航 / 末匀变速三区段分段求 q/dq/ddq；
        `T<=0.01`（恒定段或时长过短）直发终点状态。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为三区段位置 / 速度 / 加速度，单位 rad / rad/s / rad/s²）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, T, q0, q1, dq0, dq1, V, tau1, tau3, a1, a3 = self._seg
        if T <= 0.01:
            # T=0 恒定段（直发/过期）或时长过短段：直发终点 q1，避免小分母
            return TrajFrame(time=float(t), q=q1.copy(), dq=np.zeros_like(q1), ddq=np.zeros_like(q1))
        tau = min(max((float(t) - t0) / T, 0.0), 1.0)
        rem = 1.0 - tau                                  # 末段自终点回溯的归一化时长
        cond = [tau <= tau1, rem <= tau3]                # 首段 / 末段命中条件（零长段自然退化）
        # 三区段求 q：首匀变速段 / 末匀变速段（cond 命中项），否则中间巡航段（default）
        q = np.select(cond, [
            q0 + T * dq0 * tau + 0.5 * a1 * T ** 2 * tau ** 2,
            q1 - T * dq1 * rem + 0.5 * a3 * T ** 2 * rem ** 2,
        ], default=q0 + T * ((dq0 + V) / 2.0 * tau1 + V * (tau - tau1)))
        dq = np.select(cond, [
            dq0 + a1 * T * tau,
            dq1 - a3 * T * rem,
        ], default=V)
        ddq = np.select(cond, [a1, a3], default=np.zeros_like(q0))
        return TrajFrame(time=float(t), q=q, dq=dq, ddq=ddq)
