"""MultiCartArcSlerpTrajPlanner —— 三帧位姿目标的位置圆弧 + 姿态球面插值规划

1. 目标恰为三帧（x_{e,1..3}）：先沿直线过渡把末端送到第一个点（4.2 方法：起点位姿与
   速度取实时状态——线速度投影到直线方向、角速度投影到转轴，末速 0），停稳后沿三点
   定圆的圆弧段（t₂ 不参与计时）零端速走到终点；姿态两段各一次 SLERP；
2. 圆心角按两段有向角 atan2 求和（和为负加 2π，规避超半圈错取补角），位置
   x_e(s)=c+R(n̂,γs)·r₁、速度 ẋ_e=γ·ṡ·n̂×(x_e−c)；三点近共线时圆弧退化为直线；
   t₁−t₀≤0.1 s 时跳过直线过渡（t≤t₁ 恒定第一点位姿与零速度、t≥t₁ 走圆弧段）；
3. 采样输出位姿与速度，不含关节参考；按绝对时间定位段、超全程保持终点位姿（零速度）。
无效目标（帧数≠3 / pose 缺失 / t₁ 过期或 t₃≤t₁）回退恒定 home 末端位姿。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from .traj_planner_single_cart_line_slerp import _EPS_LEN2, _EPS_OMEGA, _qconj, _qmul, _slerp
from ...utils.types import Pose, TrajFrame, Twist

__all__ = ["MultiCartArcSlerpTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_cart_arc_slerp")

_EPS_COLLINEAR = 1e-9    # 三点叉积模长下限（低于视为近共线，圆弧退化为直线）
_SKIP_LINE_T = 0.1       # 跳过直线过渡的时限（s）：t₁−t₀ 不超过此值即视为已十分邻近第一点

# 发布的圆弧轨迹（不可变约定：发布后禁止原地修改）
# (t0, times, segs)：t0 为起点时刻；times (3,) 边界绝对时刻 [t0, t1, t3]（t₂ 不参与计时）；
# segs 为两段记录的 tuple，段记录为
#   ("line", T, x0, dx, s 系数 (b1,b2,b3), quat0, quat1, omega, e_hat, 姿态 s 系数或 None)
#   ——直线过渡/退化直线段：s(τ)=b1τ+b2τ²+b3τ³；姿态系数 None 表示恒定姿态；
#   ("arc", T, c, n_hat, r1, gamma, quat0, quat1, omega, e_hat, 姿态 s 系数或 None)
#   ——圆弧段：x_e=c+R(n̂,γs)r₁（罗德里格斯旋转），时间为零端速三次（系数恒 (0,3,−2)）
_LineSeg = Tuple[str, float, np.ndarray, np.ndarray, Tuple[float, float, float],
                 np.ndarray, np.ndarray, float, np.ndarray, Optional[Tuple[float, float, float]]]
_ArcSeg = Tuple[str, float, np.ndarray, np.ndarray, np.ndarray, float,
                np.ndarray, np.ndarray, float, np.ndarray, Optional[Tuple[float, float, float]]]
_Segment = Tuple[float, np.ndarray, Tuple[_LineSeg, _ArcSeg]]


def _cubic_s(T: float, s0dot: float, s1dot: float) -> Tuple[float, float, float]:
    """s(τ) 的三次系数（s(0)=0、s(1)=1、端点速率 s0dot/s1dot，2.1 系数式取 θ0=0、θ1=1）。"""
    return (T * s0dot, 3.0 - T * (2.0 * s0dot + s1dot), T * (s0dot + s1dot) - 2.0)


def _attitude(quat0: np.ndarray, quat1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """一对端点姿态 → (用作终点的四元数, 转轴 ê, 球心角 Ω)：取负保最短弧；相同则 (quat1, 0, 0.0)。"""
    d = float(quat0 @ quat1)
    if d < 0.0:
        quat1, d = -quat1, -d                           # 双覆盖取负：保 Ω ≤ π/2 走最短弧
    omega = float(np.arccos(np.clip(d, -1.0, 1.0)))
    if omega < _EPS_OMEGA:
        return quat1, np.zeros(3), 0.0                  # 两姿态相同：恒定、角速度 0
    q_delta = _qmul(quat1, _qconj(quat0))               # 相对旋转 (cosΩ, sinΩ·ê)
    return quat1, q_delta[1:] / np.sin(omega), omega


class MultiCartArcSlerpTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：圆弧轨迹缓存与无效目标告警去重标志置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前圆弧轨迹（原子发布）
        self._invalid_warned: bool = False               # 无效目标告警去重（有效规划后复位）

    @staticmethod
    def _frame_pose(fr: TrajFrame):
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

    @staticmethod
    def _circle(x1: np.ndarray, x2: np.ndarray, x3: np.ndarray
                ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
        """三点定圆 → (圆心 c, 单位法向 n̂, 矢径 r₁, 圆心角 γ)；近共线/重合返回 None。

        圆心 = 到三点等距且落在三点平面内的点（两中垂面 + 平面法向的三线性方程）；
        圆心角按两段有向角 atan2 求和（和为负加 2π）——超半圈段若改用 arccos 会错取补角。
        """
        u, v = x2 - x1, x3 - x1                         # 自第一点出发的两条连线
        n_raw = np.cross(u, v)
        if float(np.linalg.norm(n_raw)) < _EPS_COLLINEAR:
            return None                                 # 三点近共线或重合：圆不存在
        n_hat = n_raw / np.linalg.norm(n_raw)
        A = np.stack((u, v, n_hat))                     # 三元线性方程组的系数矩阵
        b = np.array([u @ (x1 + x2) / 2.0, v @ (x1 + x3) / 2.0, n_hat @ x1])
        c = np.linalg.solve(A, b)                       # 圆心（到三点等距、在三点平面内）
        r1, r2, r3 = x1 - c, x2 - c, x3 - c             # 三点矢径
        gamma = float(np.arctan2(n_hat @ np.cross(r1, r2), r1 @ r2)
                      + np.arctan2(n_hat @ np.cross(r2, r3), r2 @ r3))
        if gamma < 0.0:
            gamma += 2.0 * np.pi                        # 和为负（绕行方向与 n̂ 相反约定）加 2π
        if abs(gamma) < _EPS_OMEGA:
            return None                                 # 圆心角为零（三点重合）：退化为直线
        return c, n_hat, r1, gamma

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：直线过渡到第一点（起点衔接实时速度投影）+ 三点定圆弧段（各配姿态 SLERP）。

        :param arm: 机械臂对象（起点位姿经 `solve_fkine(q0)`、速度经 `get_jac(q0)·dq0`）。
        :param target: 目标帧——恰三帧：各帧 `pose` 有效，第 1/3 帧 `time` 给出过渡段终点与
            圆弧段终点时刻（须 t₁ 晚于当前时刻且 t₃ > t₁）；中间帧只取位姿（t₂ 不参与计时）。
        :return: 是否完成规划（无效目标回退恒定 home 末端位姿，亦返回 True）。
        :raises ValueError: 三帧 `pose` 均有效但第 1/3 帧 `time` 为 `None`。
        :raises RuntimeError: `arm.get_state_arm()` 返回 `None`，无法取规划起点。

        **实现**：两段打包发布——直线过渡段起点速率取实时线速度在直线方向上的投影
            （ṡ(0)=v·Δx/‖Δx‖²）、姿态起点速率取实时角速度在转轴上的投影（ṡ(0)=ω·ê/(2Ω)），
            末速均为 0；圆弧段（及共线退化直线段）零端速，时间律 s(τ)=3τ²−2τ³。
            t₁−t₀ ≤ 0.1 s 时跳过过渡段：t ≤ t₁ 恒定第一点位姿与零速度。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        fault = ""                                       # 首个无效原因（空 = 目标有效）
        poses: List = []
        tt: List[Optional[float]] = []
        if len(targets) != 3:
            fault = f"目标帧数为 {len(targets)}（位置圆弧须恰为三帧）"
        for fr in targets:
            pose = self._frame_pose(fr)
            if pose is None:
                fault = "存在 pose 为 None 或分量缺失/非有限的帧"
                break
            poses.append(pose)
            tt.append(fr.time)
        if not fault and (tt[0] is None or tt[2] is None):
            # pose 全有效但计时帧 time 缺失（中间帧 t₂ 不参与计时，允许为 None）：
            # 属使用错误（门面封装的 t 必填校验被绕过、手写帧漏填）——显性报错
            raise ValueError(
                "traj_planner_multi_cart_arc_slerp.py - MultiCartArcSlerpTrajPlanner."
                "plan：目标帧 time=None（圆弧规划需第 1/3 帧时间字段定段时长；"
                "请经封装接口设置或补全 TrajFrame.time）")
        now = _time.time()
        if not fault:
            t1, t3 = float(tt[0]), float(tt[2])
            if t1 <= now:
                fault = "第一帧到达时刻已过期（不晚于当前时刻）"
            elif t3 <= t1:
                fault = "第三帧到达时刻不晚于第一帧（t₃ 须大于 t₁，t₂ 不参与计时）"
        if fault:
            if not self._invalid_warned:
                logger.warning(
                    "traj_planner_multi_cart_arc_slerp.py - MultiCartArcSlerpTrajPlanner."
                    f"plan：目标无效（{fault}），已回退恒定 home 末端位姿；"
                    "请给定恰三帧 pose 有效、t₁ 晚于当前时刻且 t₃ > t₁ 的目标序列")
                self._invalid_warned = True
            # 无效目标：恒定保持 home 的末端位姿（不依赖实时状态——空目标试规划离线亦可通过）
            p_home = arm.solve_fkine(np.asarray(arm.home_arm, dtype=float).reshape(-1))
            x_home = np.asarray(p_home.position, dtype=float).reshape(-1).copy()
            q_home = np.asarray(p_home.orientation, dtype=float).reshape(-1).copy()
            zeros3 = np.zeros(3)
            self._seg = (now, np.array([now, now, now]),
                         (("line", 0.0, x_home, zeros3.copy(), (0.0, 0.0, 0.0),
                           q_home.copy(), q_home.copy(), 0.0, zeros3, None),
                          ("line", 0.0, x_home, zeros3.copy(), (0.0, 0.0, 0.0),
                           q_home.copy(), q_home.copy(), 0.0, zeros3, None)))
            return True
        self._invalid_warned = False                     # 有效规划后复位告警去重
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_multi_cart_arc_slerp.py - MultiCartArcSlerpTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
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
        # ---- 直线过渡段（t0→t1）：起点衔接实时速度投影、末速 0；t1−t0 ≤ 0.1 s 时跳过 ----
        quat1_t, e_t, omega_t = _attitude(quat0, quat1)  # 过渡段姿态对（取负保最短弧）
        if t1 - now <= _SKIP_LINE_T:
            # 跳过直线过渡：t ≤ t1 恒定第一点位姿与零速度（零长度直线段 + 恒定姿态实现）
            line_seg: _LineSeg = ("line", t1 - now, x1, np.zeros(3), (0.0, 0.0, 0.0),
                                  quat1.copy(), quat1.copy(), 0.0, np.zeros(3), None)
        else:
            v_all = np.asarray(arm.get_jac(q0), dtype=float) @ dq0   # (6,)：前 3 线 / 后 3 角（基座系）
            dx = x1 - x0
            len2 = float(dx @ dx)
            s0dot = 0.0 if len2 < _EPS_LEN2 else float(v_all[:3] @ dx) / len2   # 线速度直线方向投影
            r0dot = 0.0 if omega_t < _EPS_OMEGA else float(v_all[3:] @ e_t) / (2.0 * omega_t)
            line_seg = ("line", t1 - now, x0.copy(), dx.copy(), _cubic_s(t1 - now, s0dot, 0.0),
                        quat0.copy(), quat1_t.copy(), omega_t, e_t.copy(),
                        None if omega_t < _EPS_OMEGA else _cubic_s(t1 - now, r0dot, 0.0))
        # ---- 圆弧段（t1→t3）：三点定圆、零端速；近共线退化为直线直接到终点 ----
        quat3_a, e_a, omega_a = _attitude(quat1, quat3)  # 圆弧段姿态对（取负保最短弧）
        rot_arc = None if omega_a < _EPS_OMEGA else (0.0, 3.0, -2.0)   # 零端速三次时间律
        circ = self._circle(x1, x2, x3)
        if circ is None:
            # 三点近共线或重合：圆不存在，圆弧退化为直线、直接移动到终点（零端速）
            arc_seg: _ArcSeg = ("line", t3 - t1, x1, x3 - x1, (0.0, 3.0, -2.0),
                                quat1.copy(), quat3_a.copy(), omega_a, e_a.copy(), rot_arc)
        else:
            c, n_hat, r1, gamma = circ
            arc_seg = ("arc", t3 - t1, c.copy(), n_hat.copy(), r1.copy(), gamma,
                       quat1.copy(), quat3_a.copy(), omega_a, e_a.copy(), rot_arc)
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, np.array([now, t1, t3]), (line_seg, arc_seg))
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段、段内求值，`u` 钳位 `[0, 1]`（超全程保持终点位姿与零速度）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose 为该段位置 + SLERP 姿态、twist 为线/角速度）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_multi_cart_arc_slerp.py - MultiCartArcSlerpTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, segs = self._seg                      # 先读入局部变量再定位求值
        t = float(t)
        # np.searchsorted(times, t)（side="left"）定位段：早于起点钳到首段 u=0、超出全程钳到
        # 末段 u=1；恰在边界时刻取其左段末端（t1 处停稳，两侧位姿一致、速度均为 0）
        k = min(max(int(np.searchsorted(times, t, side="left")), 1), len(times) - 1) - 1
        seg = segs[k]
        T = seg[1] if seg[1] > 0.0 else 1.0              # 恒定段 T=0：速率按 0 输出
        u = min(max((t - float(times[k])) / T, 0.0), 1.0)   # 归一化 τ = (t−tk)/Tk ∈ [0, 1]
        kind = seg[0]
        if kind == "arc":
            _, _, c, n_hat, r1, gamma, quat0, quat1, omega, e_hat, rot = seg
            s = 3.0 * u ** 2 - 2.0 * u ** 3              # 零端速三次时间律 s(τ)=3τ²−2τ³
            sd = (6.0 * u - 6.0 * u ** 2) / T            # ṡ=(6u−6u²)/T（两端为 0）
            ang = gamma * s                              # 圆心角同步从 0 转到 γ
            r = (r1 * np.cos(ang) + np.cross(n_hat, r1) * np.sin(ang)   # 罗德里格斯旋转
                 + n_hat * (n_hat @ r1) * (1.0 - np.cos(ang)))
            position = c + r
            linear = gamma * sd * np.cross(n_hat, r)     # ẋ_e=γ·ṡ·n̂×(x_e−c)：沿切向、模 γr·ṡ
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
            quat = _slerp(quat0, quat1, omega, s_r)
            quat = quat / np.linalg.norm(quat)           # 数值保险：插值结果归一
            angular = 2.0 * omega * sd_r * e_hat
        return TrajFrame(
            time=t,
            pose=Pose(position=position, orientation=quat),
            twist=Twist(linear=linear, angular=angular),
        )
