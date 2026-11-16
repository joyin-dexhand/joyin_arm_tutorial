"""SingleJointTrapezoidTrajPlanner —— 到单点关节目标的梯形速度规划

1. 由当前 `(q0, dq0)` 到目标 `(q1, dq1)`（`target.dq` 缺省则取 0），限加速度 `a`、限巡航速度 `v_max`：
   巡航速度 `V` 按「居大 / 居小 / 居中升 / 居中降」四情形掩码向量化解出（固定顺序取首个可行），
   轨迹为「首匀变速 - 巡航 - 末匀变速」三区段（加速度分段恒定 ±a / 0）；
2. 时长 `T` = 目标绝对时刻 − 当前时刻，采样按绝对时间求值、`τ` 钳位 `[0, 1]`（超出时刻保持末状态）；
   目标已过期则直接发布目标为恒定段；`T` 过短无可行解时逐关节解最短时限 `T_min`（三角形 / 限速卡位），
   拓展 `T` 后重解（宁迟到不超限，同一拓展场景只告警一次）；
3. `q` 为空或维度与 `home_arm` 不符视为无效，回退恒定保持 q_home。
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

# 发布的梯形段（不可变约定：发布后禁止原地修改）
# (t0, T, q0, q1, dq0, dq1, V, tau1, tau3, a1, a3)：标量 ×2 + (n,) ×9，
# V 为巡航速度，tau1/tau3 为首末匀变速段归一化时长，a1/a3 为其符号加速度（±a）
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                 np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]

_TOL = 1e-9     # 可行性容差（情形区间端点 / |V|<=v_max / tau1+tau3<=1）
_EPS = 1e-12    # 二次判别式负值容忍（三角形边界双根的浮点舍入）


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

    :param dq0: `(n,)` 起点速度，rad/s。
    :param dq1: `(n,)` 终点速度，rad/s。
    :param dth: `(n,)` 位移 `q1−q0`，rad。
    :param T: 时长，s。
    :param v_max: `(n,)` 巡航速度上限，rad/s。
    :param a: `(n,)` 加速度幅值，rad/s²。
    :return: `(V, tau1, tau3, a1, a3)`——巡航速度（无可行解关节为 `NaN`）、首末匀变速段
        归一化时长与符号加速度（`a1/a3` 取 `±a`，符号由 `V` 与两端速度大小关系定）。
    """
    aT = a * T                                    # 匀变速段的归一化速度增量基数
    S = dq0 + dq1
    Q = 0.5 * (dq0 ** 2 + dq1 ** 2)
    hi = np.maximum(dq0, dq1)
    lo = np.minimum(dq0, dq1)
    V = np.full_like(dq0, np.nan)
    # 情形一（匀速最大 V>=dq0 且 V>=dq1）：V²−(aT+S)V+(aΔθ+Q)=0 取小根（大根必违 tau1+tau3<=1）
    b, c = aT + S, a * dth + Q
    disc = b * b - 4.0 * c
    real = disc >= -_EPS * (b * b + np.abs(c) + 1.0)   # 双根边界的浮点舍入容忍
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

    :param dq0: `(n,)` 起点速度，rad/s。
    :param dq1: `(n,)` 终点速度，rad/s。
    :param dth: `(n,)` 位移 `q1−q0`，rad。
    :param v_max: `(n,)` 巡航速度上限，rad/s。
    :param a: `(n,)` 加速度幅值，rad/s²。
    :return: `(n,)` 最短时限，s（顺行 / 逆行三角形按峰值与两端速度的大小关系至多一者有效，
        二者边界重合时同值；均无效的关节返回 `-inf`，理论上不出现）。
    """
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


class SingleJointTrapezoidTrajPlanner(TrajPlanner):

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
                    "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                    f"__init__：{name} 须为正有限数（收到 {arr.tolist()}）；"
                    "请检查 config robotics.trajectory 条目键或构造参数")
        self._seg: Optional[_Segment] = None     # 当前梯形段（原子发布）
        self._multi_warned: bool = False         # 多帧告警去重（单帧/空目标规划后复位）
        self._extend_warned: bool = False        # 时长拓展告警去重（未拓展的规划后复位）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单帧关节目标由当前状态解梯形速度段（限加速度 + 限巡航速度三区段）。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq）。
        :param target: 目标帧，单点或序列——仅取单帧的 `q/dq/time`（`dq` 为终点速度、缺省则取 0）。
        :return: 是否完成规划（无效目标回退恒定 q_home 亦返回 `True`）。
        :raises ValueError: q 有效但目标帧 `time` 为 `None`；或 v_max/a 序列长度与关节维数不符。
        :raises RuntimeError: `arm.get_state_arm()` 返回 `None`。

        **实现**：四情形解巡航速度 `V`（固定顺序取首个可行：落情形区间、`|V|<=v_max`、`tau1+tau3<=1`）；
            `T` 过短无可行解时逐关节解最短时限 `T_min`（顺/逆三角形，`|V*|>v_max` 卡位按 `V=±v_max`
            反解），`T` 拓展为 `max(T, max T_min)` 后重解（可到 `tau1+tau3=1` 的三角退化、巡航段为空）；
            无效目标发布零速度退化段（恒定 q_home），目标已过期直接恒定发布目标 q1。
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
                    "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner.plan：目标帧数 "
                    f"{len(targets)} > 1，不支持多帧（仅支持单帧且 q 有效），"
                    "已回退恒定 q_home；请每次只写一帧目标")
                self._multi_warned = True
        else:
            self._multi_warned = False      # 单帧/空目标规划后复位告警去重
        now = _time.time()
        zeros = np.zeros_like(q_home)
        if q1 is None:
            # 无效目标：零速度退化段 = 恒定保持 q_home（限速由电机内部 与 backend 限位承担）
            self._seg = (now, 0.0, q_home.copy(), q_home.copy(), zeros.copy(), zeros.copy(),
                         zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())
            return True
        if targets[0].time is None:
            # q 有效但 time 缺失：属使用错误（门面 set_target_joint 的 t 必填校验，
            # 绕过封装手写 TrajFrame 漏填）——显性报错，不得静默选定运动方向
            raise ValueError(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                "plan：目标帧 time=None（梯形规划需时间字段定 T；"
                "请经 set_target_joint 封装设置或补全 TrajFrame.time）")
        if float(targets[0].time) <= now:
            # 目标已过期：不规划梯形段，直接发布目标为恒定段（维持终点状态）
            self._seg = (now, 0.0, q1.copy(), q1.copy(), zeros.copy(), zeros.copy(),
                         zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())
            return True
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        dq1 = zeros if targets[0].dq is None \
            else np.asarray(targets[0].dq, dtype=float).reshape(-1)
        v_max = _broadcast("v_max", self._v_max, q_home.size)   # 逐关节梯形参数广播
        a = _broadcast("a", self._a, q_home.size)
        dth = q1 - q0
        T = float(targets[0].time) - now              # 已过期分支已拦截，此处 T > 0
        V, tau1, tau3, a1, a3 = _solve_cruise(dq0, dq1, dth, T, v_max, a)
        if not np.all(np.isfinite(V)):
            # T 过短（部分关节无可行解）：逐关节解最短时限并拓展（宁迟到不超限），随后用新 T 重解
            t_min = float(np.max(_min_duration(dq0, dq1, dth, v_max, a)))
            t_new = max(T, t_min)
            if t_new <= T:                            # 浮点边界：微增保证重解可行
                t_new = T + max(1e-12, 1e-12 * T)
            if not self._extend_warned:
                logger.warning(
                    "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                    f"plan：期望时长 T={T:.6f}s 过短（梯形无可行解），已拓展为 T={t_new:.6f}s"
                    "（宁迟到不超限）；请增大目标帧 time 或减小位移/放宽 v_max、a")
                self._extend_warned = True
            T = t_new
            V, tau1, tau3, a1, a3 = _solve_cruise(dq0, dq1, dth, T, v_max, a)
        else:
            self._extend_warned = False               # 未拓展的规划后复位告警去重
        if not np.all(np.isfinite(V)):
            # 理论不可达（拓展后仍无解，异常输入组合）：保安全——恒定保持当前 q0，放弃本次运动
            logger.error(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                "plan：时长拓展后仍无可行梯形解（异常输入组合），已回退恒定保持当前 q0")
            self._seg = (now, 0.0, q0.copy(), q0.copy(), zeros.copy(), zeros.copy(),
                         zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy())
            return True
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, T, q0.copy(), q1.copy(), dq0.copy(), dq1.copy(),
                     V.copy(), tau1.copy(), tau3.copy(), a1.copy(), a3.copy())
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求值，`τ` 钳位 `[0, 1]`（超终点保持末状态，三区段分段求值）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为三区段位置 / 速度 / 加速度）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_single_joint_trapezoid.py - SingleJointTrapezoidTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, T, q0, q1, dq0, dq1, V, tau1, tau3, a1, a3 = self._seg
        tau = 0.0 if T <= 0.0 else min(max((float(t) - t0) / T, 0.0), 1.0)
        rem = 1.0 - tau                              # 末段自终点回溯的归一化时长
        cond = [tau <= tau1, rem <= tau3]            # 首段 / 末段命中条件（零长段自然退化）
        q = np.select(cond, [
            q0 + T * dq0 * tau + 0.5 * a1 * T ** 2 * tau ** 2,            # 首匀变速段
            q1 - T * dq1 * rem + 0.5 * a3 * T ** 2 * rem ** 2,            # 末匀变速段
        ], default=q0 + T * ((dq0 + V) / 2.0 * tau1 + V * (tau - tau1)))  # 中间巡航段
        dq = np.select(cond, [
            dq0 + a1 * T * tau,
            dq1 - a3 * T * rem,
        ], default=V)
        ddq = np.select(cond, [a1, a3], default=np.zeros_like(q0))
        return TrajFrame(time=float(t), q=q, dq=dq, ddq=ddq)
