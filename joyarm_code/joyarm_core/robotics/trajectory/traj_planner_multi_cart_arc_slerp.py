"""MultiCartArcSlerpTrajPlanner —— 三帧位姿目标的位置圆弧 + 姿态球面插值规划

1. 目标帧有效性判断：target 须恰为三帧、各帧 `pose` 完整有限，t₁ 晚于当前时刻且 t₃ > t₁；
   中间帧 t₂ 不参与计时，其 time 允许为 None。
2. 规划器的工作原理：两段式——先直线过渡把末端送到第一路点并停稳，起点速率衔接实时速度投影；
   再沿三点定圆的圆弧零端速走到终点；两段姿态各一次 SLERP；采样按绝对时间定位段、
   超全程保持终点位姿。
3. 无效与故障时保底：目标序列无效则维持当前状态，取不到状态时直接发布 home 末端位姿；
   三点近共线时圆弧退化为直线段；t₁−t₀ ≤ 0.1 s 时跳过直线过渡；
   其他非规划类意外情况则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.transforms import quat_conj, quat_mul, slerp
from ...utils.types import Pose, TrajFrame, Twist

__all__ = ["MultiCartArcSlerpTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_cart_arc_slerp")

_EPS_OMEGA = 1e-9                                        # 两姿态视为相同的球心角下限（此时姿态恒定、角速度为 0）
_EPS_LEN2 = 1e-18                                        # 直线长度平方下限（此时位置恒定、线速度为 0）
_EPS_COLLINEAR = 1e-9                                    # 三点叉积模长下限（低于视为近共线，圆弧退化为直线）
_SKIP_LINE_T = 0.1                                       # 跳过直线过渡的时限（s）：t₁−t₀ 不超过此值即视为已十分邻近第一点


def _cubic_s(T: float, s0dot: float, s1dot: float) -> Tuple[float, float, float]:
    """s(τ) 的三次系数（s(0)=0、s(1)=1、端点速率 s0dot/s1dot，取 θ0=0、θ1=1）。"""
    return (T * s0dot, 3.0 - T * (2.0 * s0dot + s1dot), T * (s0dot + s1dot) - 2.0)


def _attitude(quat0: np.ndarray, quat1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """一对端点姿态 → (用作终点的四元数, 转轴 ê, 球心角 Ω)：取负保最短弧；相同则 (quat1, 0, 0.0)。"""
    d = float(quat0 @ quat1)
    if d < 0.0:
        quat1, d = -quat1, -d                            # 双覆盖取负：保 Ω ≤ π/2 走最短弧
    omega = float(np.arccos(np.clip(d, -1.0, 1.0)))
    if omega < _EPS_OMEGA:
        return quat1, np.zeros(3), 0.0                   # 两姿态相同：恒定、角速度 0
    q_delta = quat_mul(quat1, quat_conj(quat0))          # 相对旋转 (cosΩ, sinΩ·ê)
    return quat1, q_delta[1:] / np.sin(omega), omega


def _frame_pose(fr: TrajFrame) -> Optional[Pose]:
    """提取单帧目标的位姿：pose 非空且 position/orientation 均有限 → 原 Pose 对象。"""
    if fr.pose is None:
        return None
    pos = np.asarray(fr.pose.position, dtype=float).reshape(-1)
    ori = np.asarray(fr.pose.orientation, dtype=float).reshape(-1)
    if pos.size != 3 or ori.size != 4:
        return None
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(ori))):
        return None
    return fr.pose


def _circle(x1: np.ndarray, x2: np.ndarray, x3: np.ndarray
            ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """三点定圆 → (圆心 c, 单位法向 n̂, 矢径 r₁, 圆心角 γ)；近共线/重合返回 None。"""
    u, v = x2 - x1, x3 - x1                              # 自第一点出发的两条连线
    n_raw = np.cross(u, v)
    if float(np.linalg.norm(n_raw)) < _EPS_COLLINEAR:
        return None                                      # 三点近共线或重合：圆不存在
    n_hat = n_raw / np.linalg.norm(n_raw)
    A = np.stack((u, v, n_hat))
    b = np.array([u @ (x1 + x2) / 2.0, v @ (x1 + x3) / 2.0, n_hat @ x1])
    c = np.linalg.solve(A, b)
    r1, r2, r3 = x1 - c, x2 - c, x3 - c                  # 三点矢径
    # 圆心角按两段有向角 atan2 求和（和为负加 2π）：超半圈段若改用 arccos 会错取补角
    gamma = float(np.arctan2(n_hat @ np.cross(r1, r2), r1 @ r2)
                  + np.arctan2(n_hat @ np.cross(r2, r3), r2 @ r3))
    if gamma < 0.0:
        gamma += 2.0 * np.pi                             # 和为负（绕行方向与 n̂ 相反约定）加 2π
    if abs(gamma) < _EPS_OMEGA:
        return None                                      # 圆心角为零（三点重合）：退化为直线
    return c, n_hat, r1, gamma


# 发布的圆弧轨迹（不可变约定：发布后禁止原地修改）：(t0, times, segs)；times 为边界绝对时刻
# [t0, t1, t3]（t₂ 不参与计时）；segs 为两段记录（"line" 直线过渡/退化段、"arc" 圆弧段）：
# line=(T, x0, dx, s 系数, quat0, quat1, omega, e_hat, 姿态系数或 None)；arc=(T, c, n̂, r1, γ, 后 6 项同 line)；
# 段 T≤0.01 采样直发该段终点位姿与零速度
_LineSeg = Tuple[str, float, np.ndarray, np.ndarray, Tuple[float, float, float],
                 np.ndarray, np.ndarray, float, np.ndarray, Optional[Tuple[float, float, float]]]
_ArcSeg = Tuple[str, float, np.ndarray, np.ndarray, np.ndarray, float,
                np.ndarray, np.ndarray, float, np.ndarray, Optional[Tuple[float, float, float]]]
_Segment = Tuple[float, np.ndarray, Tuple[_LineSeg, _ArcSeg]]

# 序列无效时维持当前状态的保持帧（发布后禁止原地修改）：(pose, twist)（经 fkine/get_jac 换算）
_Hold = Tuple[Pose, Twist]


class MultiCartArcSlerpTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：圆弧轨迹缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前圆弧轨迹（原子发布）
        self._hold: Optional[_Hold] = None               # 序列无效时维持当前状态的保持帧

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：直线过渡到第一点 + 三点定圆弧段（各配姿态 SLERP）。

        先做目标序列有效性判断；有效时两段打包原子发布——直线过渡段起点衔接实时速度投影，
        圆弧段零端速。序列无效则维持当前状态，取不到状态时直接发布终点状态；
        非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点位姿/速度换算）。
        :param target: 目标帧——恰三帧：各帧 `pose` 有效，第 1/3 帧 `time` 给出过渡段与圆弧段终点时刻。
        :return: 正常规划、序列无效维持当前状态与取不到状态直发终点均返回 `True`；
            取不到机械臂状态则 warn 保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（序列无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        now = _time.time()
        fault = ""                                       # 首个无效原因（空 = 目标有效）
        poses: List = []
        tt: List[Optional[float]] = []
        if not targets:
            fault = "目标为空"
        elif len(targets) != 3:
            fault = f"目标帧数为 {len(targets)}（位置圆弧须恰为三帧）"
        for fr in targets:
            pose = _frame_pose(fr)
            if pose is None:
                fault = "存在 pose 为 None 或分量缺失/非有限的帧"
                break
            poses.append(pose)
            tt.append(fr.time)
        # 第 1/3 帧 time 缺失并入无效目标（hold 当前状态；中间帧 t₂ 不参与计时，允许为 None）
        if not fault and (tt[0] is None or tt[2] is None):
            fault = "第 1/3 帧 time=None（圆弧规划需第 1/3 帧时间字段定段时长）"
        if not fault:
            t1, t3 = float(tt[0]), float(tt[2])
            if not (np.isfinite(t1) and np.isfinite(t3)):
                fault = "第 1/3 帧 time 非有限（圆弧规划需有限时刻定段时长）"
            elif t1 <= now:
                fault = "第一帧到达时刻已过期（不晚于当前时刻）"
            elif t3 <= t1:
                fault = "第三帧到达时刻不晚于第一帧（t₃ 须大于 t₁，t₂ 不参与计时）"
        if fault:
            # 序列无效：维持当前状态（hold 当前末端位姿与速度）
            logger.warning(
                "traj_planner_multi_cart_arc_slerp.py - MultiCartArcSlerpTrajPlanner."
                f"plan：目标序列无效（{fault}），已维持当前状态（hold 当前末端位姿与速度）；"
                "请给定恰三帧 pose 与第 1/3 帧 time 有效的目标序列")
            st = arm.get_state_arm()
            if st is not None:
                qh = np.asarray(st.q, dtype=float).reshape(-1)
                v_all = np.asarray(arm.get_jac(qh), dtype=float) \
                    @ np.asarray(st.dq, dtype=float).reshape(-1)
                self._seg = None
                self._hold = (arm.solve_fkine(qh),
                              Twist(linear=v_all[:3].copy(), angular=v_all[3:].copy()))
                return True
            logger.warning(
                "traj_planner_multi_cart_arc_slerp.py - MultiCartArcSlerpTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或离线试规划），取不到当前状态，"
                "已退回直接发布终点状态 home 末端位姿并返回 True")
            # 取不到状态：退回直接发布终点状态 home 末端位姿（不依赖实时状态，离线亦可通过）
            p_home = arm.solve_fkine(np.asarray(arm.home_arm, dtype=float).reshape(-1))
            x_home = np.asarray(p_home.position, dtype=float).reshape(-1).copy()
            quat_home = np.asarray(p_home.orientation, dtype=float).reshape(-1).copy()
            zeros3 = np.zeros(3)
            self._seg = (now, np.array([now, now, now]),
                         (("line", 0.0, x_home, zeros3.copy(), (0.0, 0.0, 0.0),
                           quat_home.copy(), quat_home.copy(), 0.0, zeros3, None),
                          ("line", 0.0, x_home, zeros3.copy(), (0.0, 0.0, 0.0),
                           quat_home.copy(), quat_home.copy(), 0.0, zeros3, None)))
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_multi_cart_arc_slerp.py - MultiCartArcSlerpTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)

        # ============ 3. 起点与路点位姿 ============
        p0 = arm.solve_fkine(q0)
        x0 = np.asarray(p0.position, dtype=float).reshape(-1)
        quat0 = np.asarray(p0.orientation, dtype=float).reshape(-1)
        quat0 = quat0 / np.linalg.norm(quat0)            # 数值保险：起点四元数归一
        x1 = np.asarray(poses[0].position, dtype=float).reshape(-1).copy()
        x2 = np.asarray(poses[1].position, dtype=float).reshape(-1).copy()
        x3 = np.asarray(poses[2].position, dtype=float).reshape(-1).copy()
        quat1 = np.asarray(poses[0].orientation, dtype=float).reshape(-1)
        quat3 = np.asarray(poses[2].orientation, dtype=float).reshape(-1)
        quat1 = quat1 / np.linalg.norm(quat1)            # 数值保险：路点四元数归一
        quat3 = quat3 / np.linalg.norm(quat3)
        t1, t3 = float(tt[0]), float(tt[2])

        # ============ 4. 直线过渡段（实时速度投影、末速 0） ============
        quat1_t, e_t, omega_t = _attitude(quat0, quat1)  # 过渡段姿态对（取负保最短弧）
        if t1 - now <= _SKIP_LINE_T:
            # 跳过直线过渡：t ≤ t1 恒定第一点位姿与零速度
            line_seg: _LineSeg = ("line", t1 - now, x1, np.zeros(3), (0.0, 0.0, 0.0),
                                  quat1.copy(), quat1.copy(), 0.0, np.zeros(3), None)
        else:
            # (6,)：前 3 线 / 后 3 角（基座系）
            v_all = np.asarray(arm.get_jac(q0), dtype=float) @ dq0
            dx = x1 - x0
            len2 = float(dx @ dx)
            s0dot = 0.0 if len2 < _EPS_LEN2 else float(v_all[:3] @ dx) / len2
            r0dot = 0.0 if omega_t < _EPS_OMEGA else float(v_all[3:] @ e_t) / (2.0 * omega_t)
            line_seg = ("line", t1 - now, x0.copy(), dx.copy(), _cubic_s(t1 - now, s0dot, 0.0),
                        quat0.copy(), quat1_t.copy(), omega_t, e_t.copy(),
                        None if omega_t < _EPS_OMEGA else _cubic_s(t1 - now, r0dot, 0.0))

        # ============ 5. 圆弧段（三点定圆、零端速） ============
        quat3_a, e_a, omega_a = _attitude(quat1, quat3)  # 圆弧段姿态对（取负保最短弧）
        # 零端速三次时间律
        rot_arc = None if omega_a < _EPS_OMEGA else (0.0, 3.0, -2.0)
        circ = _circle(x1, x2, x3)
        if circ is None:
            # 三点近共线或重合：圆不存在，圆弧退化为直线（零端速）
            arc_seg: _ArcSeg = ("line", t3 - t1, x1, x3 - x1, (0.0, 3.0, -2.0),
                                quat1.copy(), quat3_a.copy(), omega_a, e_a.copy(), rot_arc)
        else:
            c, n_hat, r1, gamma = circ
            arc_seg = ("arc", t3 - t1, c.copy(), n_hat.copy(), r1.copy(), gamma,
                       quat1.copy(), quat3_a.copy(), omega_a, e_a.copy(), rot_arc)

        # ============ 6. 打包发布 ============
        self._seg = (now, np.array([now, t1, t3]), (line_seg, arc_seg))
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段、段内求值，`u` 钳位 `[0, 1]`（超全程保持终点位姿与零速度）。

        searchsorted 定位直线过渡/圆弧两段之一后段内求位置与速度；`T<=0.01` 直发该段终点位姿与零速度。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose 为该段位置 + SLERP 姿态、twist 为线/角速度）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 序列无效后维持当前状态（hold）：返回保持帧（末端位姿与速度）
                pose, twist = self._hold
                return TrajFrame(time=float(t),
                                 pose=Pose(position=pose.position.copy(),
                                           orientation=pose.orientation.copy()),
                                 twist=Twist(linear=twist.linear.copy(),
                                             angular=twist.angular.copy()))
            raise RuntimeError(
                "traj_planner_multi_cart_arc_slerp.py - MultiCartArcSlerpTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, segs = self._seg                      # 先读入局部变量再定位求值
        t = float(t)
        # np.searchsorted(times, t)（side="left"）定位段：早于起点钳到首段 u=0、超出全程钳到
        # 末段 u=1；恰在边界时刻取其左段末端（t1 处停稳，两侧位姿一致、速度均为 0）
        k = min(max(int(np.searchsorted(times, t, side="left")), 1), len(times) - 1) - 1
        seg = segs[k]
        T = float(seg[1])
        if T <= 0.01:
            # 恒定段（无效直发 T=0）或时长过短段：直发该段终点位姿与零速度（避免小分母）
            if seg[0] == "arc":
                _, _, c, n_hat, r1, gamma, q0s, q1s, om, eh, rt = seg
                r_end = (r1 * np.cos(gamma) + np.cross(n_hat, r1) * np.sin(gamma)
                         + n_hat * (n_hat @ r1) * (1.0 - np.cos(gamma)))
                position, quat_end = c + r_end, q1s.copy()
            else:
                _, _, x0, dx, sc, q0s, q1s, om, eh, rt = seg
                position, quat_end = x0 + dx, q1s.copy()
            return TrajFrame(time=t, pose=Pose(position=position, orientation=quat_end),
                             twist=Twist(linear=np.zeros(3), angular=np.zeros(3)))
        # 归一化 τ = (t−tk)/Tk ∈ [0, 1]
        u = min(max((t - float(times[k])) / T, 0.0), 1.0)
        kind = seg[0]
        if kind == "arc":
            _, _, c, n_hat, r1, gamma, quat0, quat1, omega, e_hat, rot = seg
            s = 3.0 * u ** 2 - 2.0 * u ** 3              # 零端速三次时间律
            sd = (6.0 * u - 6.0 * u ** 2) / T
            ang = gamma * s
            r = (r1 * np.cos(ang) + np.cross(n_hat, r1) * np.sin(ang)
                 + n_hat * (n_hat @ r1) * (1.0 - np.cos(ang)))
            position = c + r
            linear = gamma * sd * np.cross(n_hat, r)
        else:
            _, _, x0, dx, (b1, b2, b3), quat0, quat1, omega, e_hat, rot = seg
            s = b1 * u + b2 * u ** 2 + b3 * u ** 3
            sd = (b1 + 2.0 * b2 * u + 3.0 * b3 * u ** 2) / T
            position = x0 + s * dx
            linear = dx * sd
        if rot is None or omega < _EPS_OMEGA:
            quat = quat0.copy()                          # 恒定姿态：角速度 0
            angular = np.zeros(3)
        else:
            r1c, r2c, r3c = rot                          # 姿态自身的时间律系数（与位置的独立）
            s_r = r1c * u + r2c * u ** 2 + r3c * u ** 3
            s_r = min(max(s_r, -0.5), 1.5)               # 数值保险：插值参数外扩限幅（同 line_slerp）
            sd_r = (r1c + 2.0 * r2c * u + 3.0 * r3c * u ** 2) / T
            quat = slerp(quat0, quat1, s_r)              # slerp 返回已归一化单位四元数
            angular = 2.0 * omega * sd_r * e_hat
        return TrajFrame(
            time=t,
            pose=Pose(position=position, orientation=quat),
            twist=Twist(linear=linear, angular=angular),
        )
