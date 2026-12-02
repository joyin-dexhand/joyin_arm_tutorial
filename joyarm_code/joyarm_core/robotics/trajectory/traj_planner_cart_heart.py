"""CartHeartTrajPlanner —— 笛卡尔空间心形轨迹规划

1. 目标帧有效性判断：target 须为单帧且 `pose` 完整有限（作为心形绘制平面中心点位姿）。
2. `_plan`工作原理：在中心点位姿系的 yz 平面内构造三段轨迹——当前位姿“直线+SLERP“到心形起点、起点处停顿、绘制心形后停在终点。
3. 无效与故障时回退：目标无效时维持当前状态；目标帧已过期时直接发布心形终点静止状态，同一心形绘制途中触发的过期重规划则保留旧段继续绘制（防跳变）。
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.transforms import quat_conj, quat_mul, quat_to_R, slerp
from ...utils.types import Pose, TrajFrame, Twist

__all__ = ["CartHeartTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_cart_heart")

_EPS_OMEGA = 1e-8                                        # 姿态视为相同的球心角下限
_EPS_LEN2 = 1e-16                                        # 位置视为相同的距离下限
_EPS_COINCIDE = 1e-6                                     # 当前位姿与心形起点视为重合的距离上限
_EPS_QUAT = 1e-10                                        # 姿态四元数范数下限
_HEART_SPAN = 32.0                                       # 心形 u∈[-16, 16] 的跨度
_HEART_V_MID = -2.55                                     # 心形 v∈[-17, 11.9] 的中点


def _heart_local(phi: float, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    """心形在中心点位姿系 yz 平面内的局部位置 [0, y, z] 与关于相位 φ 的导数 [0, dy/dφ, dz/dφ]。"""
    s, c = np.sin(phi), np.cos(phi)
    u = 16.0 * (s ** 3)
    v = 13.0 * c - 5.0 * np.cos(2.0 * phi) - 2.0 * np.cos(3.0 * phi) - np.cos(4.0 * phi)
    du = 48.0 * (s ** 2) * c
    dv = (-13.0 * s + 10.0 * np.sin(2.0 * phi)
          + 6.0 * np.sin(3.0 * phi) + 4.0 * np.sin(4.0 * phi))
    return (np.array([0.0, scale * u, scale * (v - _HEART_V_MID)]),
            np.array([0.0, scale * du, scale * dv]))


def _attitude(quat0: np.ndarray, quat1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """一对端点姿态 → (终点四元数, 转轴 ê, 球心角 Ω)：取负保最短弧；相同则 (quat1, 0, 0.0)。"""
    d = float(quat0 @ quat1)
    if d < 0.0:
        quat1, d = -quat1, -d                            # 双覆盖取负：保 Ω ≤ π/2 走最短弧
    omega = float(np.arccos(np.clip(d, -1.0, 1.0)))
    if omega < _EPS_OMEGA:
        return quat1, np.zeros(3), 0.0                   # 两姿态相同：恒定、角速度 0
    q_delta = quat_mul(quat1, quat_conj(quat0))          # 相对旋转 (cosΩ, sinΩ·ê)
    return quat1, q_delta[1:] / np.sin(omega), omega


def _cubic_s(T: float, s0dot: float, s1dot: float) -> Tuple[float, float, float]:
    """s(τ) 的三次系数（s(0)=0、s(1)=1、端点速率 s0dot/s1dot）。"""
    return (T * s0dot, 3.0 - T * (2.0 * s0dot + s1dot), T * (s0dot + s1dot) - 2.0)


# 三阶段复合段（发布后禁止原地修改）：
# (t0, T1, T2, T3, x0, x_start, x_c, pos_coef, quat0, quat_c, omega, e_hat, rot_coef, R_c, scale)
# 阶段 1 直线到心形起点 x_start（姿态 SLERP 到 quat_c），阶段 2 起点处静止停顿，阶段 3 绕中心点 x_c 绘制心形
# (b1, b2, b3) 为位置时间律系数，rot_coef 为姿态时间律系数 s(τ)=b1·τ+b2·τ²+b3·τ³，ṡ=(b1+2b2τ+3b3τ²)/T
_Segment = Tuple[float, float, float, float,
                 np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float],
                 np.ndarray, np.ndarray, float, np.ndarray, Optional[Tuple[float, float, float]],
                 np.ndarray, float]

# 帧无效时维持当前状态的保持帧（发布后禁止原地修改）：(pose, twist)
_Hold = Tuple[Pose, Twist]


class CartHeartTrajPlanner(TrajPlanner):

    def __init__(self, size: float = 0.20, period: float = 10.0, pause_time: float = 1.0):
        """构造心形轨迹规划器。

        :param size: 心形所在正方形平面的边长（m，须 > 0）。
        :param period: 单次绘制心形的周期（s，须 > 0）。
        :param pause_time: 到达心形起点后的静止停顿时长（s，须 >= 0）。
        """
        super().__init__()
        if size <= 0.0 or period <= 0.0 or pause_time < 0.0:
            raise ValueError(
                "traj_planner_cart_heart.py - CartHeartTrajPlanner.__init__："
                f"参数非法（size={size}, period={period}, pause_time={pause_time}），要求 size>0、period>0、pause_time>=0")
        self._size = float(size)                         # 心形外接正方形边长（m）
        self._period = float(period)                     # 单次绘制周期（s）
        self._pause_time = float(pause_time)             # 心形起点停顿时长（s）
        self._seg: Optional[_Segment] = None             # 当前三阶段复合段
        self._hold: Optional[_Hold] = None               # 保持帧

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：构造「到心形起点 → 停顿 → 绘制心形」三阶段轨迹，由基类 `plan` 调用。

        目标帧有效时取规划起点，解出到心形起点的直线与 SLERP 时间律；当前位姿与起点重合时跳过前两阶段直接绘制心形；
        目标帧无效时维持当前状态、已过期时直接发布终点状态（同一心形绘制途中触发的过期重规划保留旧段继续绘制，防跳变）。

        :param arm: 机械臂对象。
        :param target: 目标帧序列（单帧，`pose` 为心形平面中心点位姿，`time` 为到达心形起点的时刻）。
        :param now: 本拍统一时刻（绝对 Unix 秒）。
        :return: 正常规划、帧无效维持当前状态与已过期直发终点时均返回 `True`；
                取不到起点/保持帧时本次规划失败，保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（目标无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        x_c: Optional[np.ndarray] = None
        ori_c: Optional[np.ndarray] = None
        fault = ""                                       # 无效的原因
        if len(targets) == 1 and targets[0].pose is not None:
            pos = np.asarray(targets[0].pose.position, dtype=float).reshape(-1)
            ori = np.asarray(targets[0].pose.orientation, dtype=float).reshape(-1)
            if pos.size != 3 or ori.size != 4:
                fault = f"position/orientation 维度 {pos.size}/{ori.size} 应为 3/4"
            elif not (bool(np.all(np.isfinite(pos))) and bool(np.all(np.isfinite(ori)))):
                fault = "pose 含非有限值（NaN/inf）"
            elif float(np.linalg.norm(ori)) < _EPS_QUAT:
                fault = "姿态四元数范数为 0"
            else:
                x_c, ori_c = pos, ori
        elif len(targets) == 1:
            fault = "pose 为 None"
        elif len(targets) > 1:
            fault = f"目标帧数 {len(targets)} > 1，不支持多帧"
        elif not targets:
            fault = "目标为空"
        t_goal = targets[0].time if targets else None    # 多帧情形只用首帧 time
        if t_goal is not None and not bool(np.isfinite(float(t_goal))):
            t_goal = None
        # time 无效
        if not fault and targets and t_goal is None:
            fault = "目标 time 无效（None/非有限）"
        if fault:
            # 帧无效：维持当前状态（hold 当前位姿与速度）
            hold = self._hold_pose(arm, now)             # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_cart_heart.py - CartHeartTrajPlanner.plan："
                f"目标帧无效（{fault}），已维持当前状态（hold 当前位姿与速度）；"
                "请写入 pose 有效的单帧中心点目标")
            self._hold = hold                            # 保持帧：位姿与速度取实时状态
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True

        # ============ 2. 心形平面与心形起点 ============
        # 心形平面姿态矩阵与心形起点（φ=0，与终点 φ=2π 重合）
        quat_c = ori_c / np.linalg.norm(ori_c)
        R_c = quat_to_R(quat_c)
        scale = self._size / _HEART_SPAN
        local_start, _ = _heart_local(0.0, scale)
        x_start = x_c + R_c @ local_start

        if float(t_goal) <= now + self._expired_tol:
            # 同一心形仍在执行窗口内（如跟踪偏差触发的重规划）：保留旧段继续绘制，参考不跳变，末端自行追赶
            seg = self._seg
            if (seg is not None and now < seg[0] + seg[1] + seg[2] + seg[3]
                    and np.allclose(x_c, seg[6], rtol=0.0, atol=1e-9)
                    and np.allclose(R_c, seg[13], rtol=0.0, atol=1e-9)):
                return True
            # 已过期：直接发布心形终点静止状态（终点与起点重合）
            zeros = np.zeros(3)
            self._seg = (now, 0.0, 0.0, 0.0, x_start.copy(), x_start.copy(), x_c.copy(),
                         (0.0, 0.0, 0.0), quat_c.copy(), quat_c.copy(), 0.0, zeros, None,
                         R_c.copy(), scale)
            return True

        # ============ 3. 取规划起点 ============
        start = self._start_pose(arm, now)
        if start is None:
            return False

        # ============ 4. 阶段 1（当前位姿 → 心形起点） ============
        x0 = np.asarray(start.pose.position, dtype=float).reshape(-1)
        quat0 = np.asarray(start.pose.orientation, dtype=float).reshape(-1)
        quat0 = quat0 / np.linalg.norm(quat0)            # 四元数归一化
        # 起点线速度 / 角速度（基座系）
        v_lin = np.asarray(start.twist.linear, dtype=float).reshape(-1)
        w_ang = np.asarray(start.twist.angular, dtype=float).reshape(-1)

        # 姿态 SLERP：_attitude 给出最短弧终点、转轴 ê 与球心角 Ω
        quat_c, e_hat, omega = _attitude(quat0, quat_c)
        rotating = omega >= _EPS_OMEGA                   # False 为两姿态相同（恒定 quat0）

        # 当前位姿与心形起点重合（位置与姿态均相同）：跳过阶段 1 与停顿，直接绘制心形图案
        at_start = (float(np.linalg.norm(x_start - x0)) < _EPS_COINCIDE
                    and omega < _EPS_OMEGA)
        if at_start:
            T1, pos_coef, rot_coef = 0.0, (0.0, 0.0, 0.0), None
        else:
            T1 = float(t_goal) - now                     # 过期分支已拦截，此处 T1 > 0
            # 位置直线：起点速率取起点线速度在直线方向上的投影
            dx = x_start - x0
            len2 = float(dx @ dx)
            s0dot = 0.0 if len2 < _EPS_LEN2 else float(v_lin @ dx) / len2
            pos_coef = _cubic_s(T1, s0dot, 0.0)
            rot_coef = None
            if rotating:
                r0dot = float(w_ang @ e_hat) / (2.0 * omega)
                rot_coef = _cubic_s(T1, r0dot, 0.0)

        # ============ 5. 阶段 2（起点停顿）时长 ============
        T2 = 0.0 if at_start else self._pause_time

        # ============ 6. 打包发布三阶段复合段 ============
        self._seg = (now, T1, T2, self._period, x0.copy(), x_start.copy(), x_c.copy(),
                     pos_coef, quat0.copy(), quat_c.copy(), omega, e_hat.copy(), rot_coef,
                     R_c.copy(), scale)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间分段求值（到心形起点 → 停顿 → 绘制心形 → 停在终点）。

        阶段 1 按归一化 `τ=(t−t0)/T1` 求直线与 SLERP，阶段 2 静止保持在起点，
        阶段 3 按相位 φ 求心形曲线；全部阶段结束后静止保持在心形终点（起点=终点，φ=2π 与 φ=0 重合）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose 为末端位姿，twist 为线/角速度，不含关节空间参考）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 帧无效后返回保持帧
                p_h, v_h = self._hold
                return TrajFrame(time=float(t),
                                 pose=Pose(position=p_h.position.copy(),
                                           orientation=p_h.orientation.copy()),
                                 twist=Twist(linear=v_h.linear.copy(), angular=v_h.angular.copy()))
            raise RuntimeError("traj_planner_cart_heart.py - CartHeartTrajPlanner.sample：尚未规划（先经 plan 规划）")

        (t0, T1, T2, T3, x0, x_start, x_c, (b1, b2, b3),
         quat0, quat_c, omega, e_hat, rot_coef, R_c, scale) = self._seg
        dt = float(t) - t0

        # 过期直发终点或已完成全部阶段：静止保持在心形终点
        if (T1 <= self._expired_tol and T3 <= self._expired_tol) or dt >= T1 + T2 + T3:
            return TrajFrame(time=float(t),
                             pose=Pose(position=x_start.copy(), orientation=quat_c.copy()),
                             twist=Twist(linear=np.zeros(3), angular=np.zeros(3)))

        # 阶段 1：当前位姿 → 心形起点（直线 + SLERP）
        if dt < T1:
            tau = max(dt, 0.0) / T1
            s_p = b1 * tau + b2 * tau ** 2 + b3 * tau ** 3
            sd_p = (b1 + 2.0 * b2 * tau + 3.0 * b3 * tau ** 2) / T1
            dx = x_start - x0
            if rot_coef is None or omega < _EPS_OMEGA:
                quat = quat0.copy()
                angular = np.zeros(3)
            else:
                r1, r2, r3 = rot_coef
                s_r = min(max(r1 * tau + r2 * tau ** 2 + r3 * tau ** 3, -0.5), 1.5)
                sd_r = (r1 + 2.0 * r2 * tau + 3.0 * r3 * tau ** 2) / T1
                quat = slerp(quat0, quat_c, s_r)
                angular = 2.0 * omega * sd_r * e_hat
            return TrajFrame(time=float(t),
                             pose=Pose(position=x0 + s_p * dx, orientation=quat),
                             twist=Twist(linear=dx * sd_p, angular=angular))

        # 阶段 2：心形起点静止停顿（位姿保持在起点）
        if T2 > self._expired_tol and dt < T1 + T2:
            return TrajFrame(time=float(t),
                             pose=Pose(position=x_start.copy(), orientation=quat_c.copy()),
                             twist=Twist(linear=np.zeros(3), angular=np.zeros(3)))

        # 阶段 3：绘制心形轨迹（yz 平面参数曲线，姿态保持中心点姿态）
        phi = 2.0 * np.pi * (dt - T1 - T2) / T3
        dphi_dt = 2.0 * np.pi / T3
        local_pos, local_dpos = _heart_local(phi, scale)
        return TrajFrame(time=float(t),
                         pose=Pose(position=x_c + R_c @ local_pos, orientation=quat_c.copy()),
                         twist=Twist(linear=(R_c @ local_dpos) * dphi_dt, angular=np.zeros(3)))
