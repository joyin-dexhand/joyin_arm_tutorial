"""SingleCartLineSlerpTrajPlanner —— 位置直线 + 姿态球面插值的单点位姿规划

1. 起点取实时状态：q0/dq0 经 `get_state_arm`，末端位姿经 `solve_fkine(q0)`、
   末端速度（线/角，基座系）经 `get_jac(q0)·dq0`；
2. 位置直线 x_e(s)=x0+s·(x1−x0)，三次时间律（起点速率取实时线速度在直线方向上的投影，终点取 0）；
3. 姿态 SLERP q(s)（q0·q1<0 时 q1 取负保最短弧；等效转轴 ê 由相对旋转四元数 q1⊗q0⁻¹ 给出），
   三次时间律（两端速率取实时/目标角速度在转轴上的投影，缺省 0；两姿态相同则恒定）；
4. 采样输出位姿与速度（线速度=(x1−x0)·ṡ、角速度=2Ω·ṡ·ê），不含关节三要素。
无效目标（多帧 / pose 缺失 / None / 空列表）回退恒定当前末端位姿；目标已过期直接恒定发布目标位姿。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import Pose, TrajFrame, Twist

__all__ = ["SingleCartLineSlerpTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_cart_line_slerp")

_EPS_OMEGA = 1e-9        # 两姿态视为相同的球心角下限（此时姿态恒定、角速度为 0）
_EPS_LEN2 = 1e-18        # 直线长度平方下限（此时位置恒定、线速度为 0）


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """四元数乘法（(w, x, y, z) 实部在前）。"""
    w1, v1, w2, v2 = a[0], a[1:], b[0], b[1:]
    return np.concatenate(([w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)))


def _qconj(q: np.ndarray) -> np.ndarray:
    """单位四元数的逆 = 共轭（(w, x, y, z)）。"""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _slerp(q0: np.ndarray, q1: np.ndarray, omega: float, s: float) -> np.ndarray:
    """球面线性插值：sin 权重线性组合（omega 为两单位四元数夹角）。"""
    return (np.sin((1.0 - s) * omega) * q0 + np.sin(s * omega) * q1) / np.sin(omega)


# 发布的复合段（不可变约定：发布后禁止原地修改）
# (t0, T, x0, x1, 位置 s 系数 (b1, b2, b3)（b0=0）, q0, q1, omega, e_hat, 姿态 s 系数或 None)
# s(τ)=b1·τ+b2·τ²+b3·τ³，ṡ=(b1+2b2τ+3b3τ²)/T；姿态系数 None 表示两姿态相同（恒定 q0）
_Segment = Tuple[float, float, np.ndarray, np.ndarray, Tuple[float, float, float],
                 np.ndarray, np.ndarray, float, np.ndarray, Optional[Tuple[float, float, float]]]


class SingleCartLineSlerpTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：复合段缓存与多帧告警去重标志置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None    # 当前复合段（原子发布）
        self._multi_warned: bool = False        # 多帧告警去重（单帧/空目标规划后复位）

    @staticmethod
    def _target_pose(targets: List[TrajFrame]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """提取单帧目标的位姿分量：pose 非空且 position/orientation 均有限 → (position, orientation)。"""
        if len(targets) != 1 or targets[0].pose is None:
            return None
        pos = np.asarray(targets[0].pose.position, dtype=float).reshape(-1)
        ori = np.asarray(targets[0].pose.orientation, dtype=float).reshape(-1)
        if pos.size != 3 or ori.size != 4:
            return None
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(ori))):
            return None
        return pos, ori

    @staticmethod
    def _cubic_s(T: float, s0dot: float, s1dot: float) -> Tuple[float, float, float]:
        """s(τ) 的三次系数（s(0)=0、s(1)=1、端点速率 s0dot/s1dot，2.1 系数式取 θ0=0、θ1=1）。"""
        return (T * s0dot, 3.0 - T * (2.0 * s0dot + s1dot), T * (s0dot + s1dot) - 2.0)

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单帧位姿目标 → 位置直线 + 姿态 SLERP（各配三次时间律）。

        :param arm: 机械臂对象（起点位姿/速度经 `solve_fkine` / `get_jac` 与 `get_state_arm`）。
        :param target: 目标帧，单点或序列——仅取单帧的 `pose`（位姿目标）与 `twist.angular`（终点角速度）。
        :return: 是否完成规划（无效目标回退恒定当前末端位姿，亦返回 True）。
        :raises ValueError: pose 有效但目标帧 `time` 为 None。
        :raises RuntimeError: `get_state_arm()` 返回 None，无法取规划起点。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        if len(targets) > 1:
            if not self._multi_warned:
                logger.warning(
                    "traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner.plan：目标帧数 "
                    f"{len(targets)} > 1，不支持多帧（仅支持单帧且 pose 有效），"
                    "已回退恒定当前位姿；请每次只写一帧目标")
                self._multi_warned = True
        else:
            self._multi_warned = False      # 单帧/空目标规划后复位告警去重
        now = _time.time()
        pose = self._target_pose(targets)
        if pose is None:
            # 无效目标：零速度退化段 = 恒定保持 home 的末端位姿（同域内无效口径；
            # 不依赖实时状态——set_traj_solver 的空目标试规划离线亦可通过）
            p_home = arm.solve_fkine(np.asarray(arm.home_arm, dtype=float).reshape(-1))
            q_home_pose = np.asarray(p_home.orientation, dtype=float).reshape(-1)
            zeros = np.zeros(3)
            self._seg = (now, 0.0, np.asarray(p_home.position, dtype=float).copy(),
                         np.asarray(p_home.position, dtype=float).copy(),
                         (0.0, 0.0, 0.0), q_home_pose.copy(), q_home_pose.copy(), 0.0, zeros, None)
            return True
        if targets[0].time is None:
            # pose 有效但 time 缺失：属使用错误（绕过封装手写 TrajFrame 漏填）——显性报错
            raise ValueError(
                "traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner."
                "plan：目标帧 time=None（需时间字段定 T；"
                "请补全 TrajFrame.time）")
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        x1, ori1 = pose
        p0 = arm.solve_fkine(q0)
        x0 = np.asarray(p0.position, dtype=float).reshape(-1)
        quat0 = np.asarray(p0.orientation, dtype=float).reshape(-1)
        quat0 = quat0 / np.linalg.norm(quat0)            # 数值保险：起点四元数归一
        quat1 = ori1 / np.linalg.norm(ori1)              # 数值保险：目标四元数归一
        # ---- 位置直线：起点速率取实时线速度在直线方向上的投影（终点取 0） ----
        v_all = np.asarray(arm.get_jac(q0), dtype=float) @ dq0    # (6,)：前 3 线 / 后 3 角（基座系）
        dx = x1 - x0
        len2 = float(dx @ dx)
        s0dot = 0.0 if len2 < _EPS_LEN2 else float(v_all[:3] @ dx) / len2
        # ---- 姿态 SLERP：双覆盖取负保最短弧、转轴与两端速率 ----
        d = float(quat0 @ quat1)
        if d < 0.0:
            quat1, d = -quat1, -d
        omega = float(np.arccos(np.clip(d, -1.0, 1.0)))
        rot = None                                        # 两姿态相同：恒定 quat0、角速度 0
        e_hat = np.zeros(3)
        r0dot = r1dot = 0.0
        if omega >= _EPS_OMEGA:
            q_delta = _qmul(quat1, _qconj(quat0))         # 相对旋转 (cosΩ, sinΩ·ê)
            e_hat = q_delta[1:] / np.sin(omega)
            w1 = np.asarray(targets[0].twist.angular, dtype=float).reshape(-1) \
                if targets[0].twist is not None and targets[0].twist.angular is not None else None
            r0dot = float(v_all[3:] @ e_hat) / (2.0 * omega)
            r1dot = 0.0 if w1 is None else float(w1 @ e_hat) / (2.0 * omega)
            rot = True                                    # 有转动：系数待 T 确定后计算
        if float(targets[0].time) <= now:
            # 目标已过期：不规划插值，直接恒定发布目标位姿（零速度）
            zeros = np.zeros(3)
            self._seg = (now, 0.0, x1.copy(), x1.copy(), (0.0, 0.0, 0.0),
                         quat1.copy(), quat1.copy(), 0.0, zeros, None)
            return True
        T = float(targets[0].time) - now                  # 已过期分支已拦截，此处 T > 0
        pos_coef = self._cubic_s(T, s0dot, 0.0)
        if rot is not None:
            rot = self._cubic_s(T, r0dot, r1dot)
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, T, x0.copy(), x1.copy(), pos_coef,
                     quat0.copy(), quat1.copy(), omega, e_hat.copy(), rot)
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求值，`τ` 钳位 `[0, T]`（超末端保持末端状态）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose 为位置直线 + SLERP 姿态、twist 为线/角速度；不含关节参考）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_single_cart_line_slerp.py - SingleCartLineSlerpTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, T, x0, x1, (b1, b2, b3), quat0, quat1, omega, e_hat, rot = self._seg
        tau = min(max(float(t) - t0, 0.0), T)
        T_safe = T if T > 0.0 else 1.0                    # 恒定段 T=0：速率按 0 输出
        u = tau / T_safe                                  # 归一化 τ = (t−t0)/T ∈ [0, 1]
        # ---- 位置：直线 + 三次时间律 ----
        s_p = b1 * u + b2 * u ** 2 + b3 * u ** 3
        sd_p = (b1 + 2.0 * b2 * u + 3.0 * b3 * u ** 2) / T_safe
        dx = x1 - x0
        # ---- 姿态：SLERP + 三次时间律（rot=None 时恒定） ----
        if rot is None or omega < _EPS_OMEGA:
            quat = quat0.copy()
            angular = np.zeros(3)
        else:
            r1, r2, r3 = rot
            s_r = r1 * u + r2 * u ** 2 + r3 * u ** 3
            s_r = min(max(s_r, -0.5), 1.5)                # 数值保险：插值参数外扩限幅
            sd_r = (r1 + 2.0 * r2 * u + 3.0 * r3 * u ** 2) / T_safe
            quat = _slerp(quat0, quat1, omega, s_r)
            quat = quat / np.linalg.norm(quat)            # 数值保险：插值结果归一
            angular = 2.0 * omega * sd_r * e_hat
        return TrajFrame(
            time=float(t),
            pose=Pose(position=x0 + s_p * dx, orientation=quat),
            twist=Twist(linear=dx * sd_p, angular=angular),
        )
