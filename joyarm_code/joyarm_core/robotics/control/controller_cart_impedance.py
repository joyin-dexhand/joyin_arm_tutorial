"""CartImpedanceController —— 笛卡尔阻抗控制器（MIT 力矩域）。

1. 阻抗控制律：tau = Jᵀ·F + G(q)，F = kx·e + dx·(twist 前馈 − J·dq)（e = 位姿误差，J 为基座系雅可比
   `arm.get_jac`），经 `send_mit_arm(q=实测 q, kp=0, kd, tau)` 下发；重力经 `arm.get_gravity` 求解，
   dyn 域未配置 → warn 一次退化（保留 Jᵀ·F、无重力补偿）；
2. 无位姿参考（含关节参考形态）时忽略 target：仅重力补偿 + 电机阻尼 kd 悬浮保持；
3. 状态无效 warn 一次不下发；位姿/twist 含非有限值 → 抛 ValueError 拒绝下发。
"""
from __future__ import annotations

import logging
from typing import Optional, Union

import numpy as np

from . import Controller
from ...utils.types import ControlMode, JointState, Pose, TrajFrame

__all__ = ["CartImpedanceController"]

logger = logging.getLogger("joyarm_core.controller_cart_impedance")

# 数值参数（标量或一维序列）；位姿域参数定长 6 维（前 3 线、后 3 角）
_Num = Union[float, np.ndarray]


def _as_vec6(name: str, val) -> np.ndarray:
    """构造参数定长广播：标量 → (6,) 常值；一维序列须恰 6 元，逐元素正有限。

    :param name: 参数名（异常消息用）。
    :param val: 待校验值（标量或 6 元序列）。
    :return: (6,) float 数组（新分配，与入参不共享内存）。
    :raises ValueError: 非数值、非标量/6 元序列、含非有限值或非正数。
    """
    try:
        arr = np.asarray(val, dtype=float)
    except (TypeError, ValueError):
        arr = None
    ok = (arr is not None and arr.ndim <= 1 and bool(np.all(np.isfinite(arr)))
          and bool(np.all(arr > 0.0)))
    if not ok:
        raise ValueError(
            "controller_cart_impedance.py - CartImpedanceController.__init__："
            f"{name}={val} 非法（正有限数，标量或 6 元列表）")
    return np.full(6, float(arr)) if np.ndim(val) == 0 else arr.copy()


def _broadcast_n(name: str, val: _Num, n: int) -> np.ndarray:
    """首拍参数广播：标量 → (n,) 常值数组；一维序列长度须等于 n。

    :param name: 参数名（异常消息用）。
    :param val: 已通过数值校验的参数（标量或一维序列）。
    :param n: 关节数 n_arm（首拍取 `arm.n_arm`）。
    :return: (n,) float 数组（新分配，与入参不共享内存）。
    :raises ValueError: 序列长度 ≠ n。
    """
    if np.ndim(val) == 0:
        return np.full(n, float(val))
    arr = np.asarray(val, dtype=float).reshape(-1)
    if arr.shape[0] != n:
        raise ValueError(
            "controller_cart_impedance.py - CartImpedanceController.step："
            f"{name} 长度 {arr.shape[0]} ≠ n_arm {n}（须标量或 n_arm 元列表）")
    return arr.copy()


def _quat_conj(q: np.ndarray) -> np.ndarray:
    """单位四元数共轭 (w,x,y,z)。"""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """四元数乘积 (w,x,y,z)（Hamilton 积）。"""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _pose_error(pose_ref: Pose, pose_cur: Pose) -> np.ndarray:
    """位姿误差 (6,)：位置差 (3,) + 姿态误差旋转向量 (3,)（把当前姿态转到参考的旋转，基座系）。

    姿态误差取 2·[x,y,z]——误差四元数 `q_ref ⊗ conj(q_cur)` 的虚部（小角下即旋转矢量）；
    标量分支取旋转角 ≤ π 的代表（q_e[0] < 0 时整体取反）。
    """
    e_p = np.asarray(pose_ref.position, dtype=float) - np.asarray(pose_cur.position, dtype=float)
    q_e = _quat_mul(np.asarray(pose_ref.orientation, dtype=float),
                    _quat_conj(np.asarray(pose_cur.orientation, dtype=float)))
    if q_e[0] < 0.0:                                      # 取旋转角 ≤ π 的代表分支
        q_e = -q_e
    return np.concatenate([e_p, 2.0 * q_e[1:]])


class CartImpedanceController(Controller):
    """阻抗控制律：末端参考力 Jᵀ(Kx·e + Dx·ė) + 重力补偿，MIT 力矩域下发。"""

    MODE = ControlMode.MIT

    def __init__(self, kx: _Num = 100.0, dx: _Num = 20.0, kd: _Num = 1.0):
        """构造：注入笛卡尔刚度/阻尼与电机阻尼（cfg `robotics.control` 条目透传）。

        :param kx: 末端刚度（前 3 线 N/m、后 3 角 N·m/rad）；标量或 6 元列表。
        :param dx: 末端阻尼（前 3 线 N·s/m、后 3 角 N·m·s/rad）；标量或 6 元列表。
        :param kd: 电机速度增益（阻尼）；标量或 n_arm 元列表（首拍广播）。
        :raises ValueError: 参数非法（非正有限或非标量/合法序列）。
        """
        self._kx = _as_vec6("kx", kx)                     # (6,) 末端刚度（前 3 线、后 3 角）
        self._dx = _as_vec6("dx", dx)                     # (6,) 末端阻尼（前 3 线、后 3 角）
        self._kd: _Num = kd                               # 电机阻尼（首拍广播为 (n,)）
        self._init_done: bool = False                     # 首拍广播标志（构造时未知 n_arm）
        self._state_warned: bool = False                  # 状态无效告警去重（有效状态到达后复位）
        self._grav_warned: bool = False                   # 重力退化告警去重（dyn 域未配置仅告警一次）

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """步进指令：末端参考阻抗力 + 重力补偿，MIT 力矩域下发；无位姿参考时重力悬浮保持。

        :param arm: 机械臂对象。
        :param target: 目标轨迹帧（位姿参考取 `pose`/`twist`；无位姿时本控制律忽略 target）。
        :param joint_state: 当前关节状态（取 q/dq；缺失或含非有限值则本拍不下发）。
        :return: 是否已成功计算并下发本拍指令。

        **实现**：`target.pose` 非 None 时由位姿误差与速度误差合成末端力 F = kx·e + dx·(twist 前馈
        − J·dq)，经雅可比转置映射为关节力矩并叠加重力补偿；否则仅重力补偿悬浮保持。
        """
        q = None if joint_state is None else joint_state.q
        if q is not None:
            q = np.asarray(q, dtype=float).reshape(-1)
        if q is None or not bool(np.all(np.isfinite(q))):
            if not self._state_warned:
                logger.warning(
                    "controller_cart_impedance.py - CartImpedanceController."
                    "step：joint_state.q 缺失或含非有限值（NaN/inf），本拍不下发 MIT 指令")
                self._state_warned = True
            return False
        self._state_warned = False                        # 有效状态到达，复位告警去重
        if not self._init_done:                           # 首拍：电机阻尼广播（构造时未知维数）
            self._kd = _broadcast_n("kd", self._kd, arm.n_arm)
            self._init_done = True
        tau = np.zeros_like(q)
        if target.pose is not None:
            if not bool(np.all(np.isfinite(target.pose.position))) \
                    or not bool(np.all(np.isfinite(target.pose.orientation))):
                raise ValueError(                         # 参考非有限：拒绝下发
                    "controller_cart_impedance.py - CartImpedanceController."
                    "step：目标位姿含非有限值（NaN/inf），拒绝下发")
            if target.twist is not None:
                v_ref = np.concatenate([np.asarray(target.twist.linear, dtype=float),
                                        np.asarray(target.twist.angular, dtype=float)])
                if not np.all(np.isfinite(v_ref)):
                    raise ValueError(                     # 前馈非有限：拒绝下发
                        "controller_cart_impedance.py - CartImpedanceController."
                        "step：参考 twist 含非有限值（NaN/inf），拒绝下发")
            else:
                v_ref = np.zeros(6)
            dq = joint_state.dq                           # 实测关节速度（缺省按零速处理）
            dq = np.zeros_like(q) if dq is None \
                else np.asarray(dq, dtype=float).reshape(-1)
            pose_cur = arm.solve_fkine(q)
            e = _pose_error(target.pose, pose_cur)        # (6,) 位姿误差
            j_mat = arm.get_jac(q)                        # (6,n) 基座系雅可比
            force = self._kx * e + self._dx * (v_ref - j_mat @ dq)
            tau = j_mat.T @ force
        try:
            tau = tau + arm.get_gravity(q)                # 公开门面：dyn 域激活求解器算 G(q)
        except RuntimeError:
            if not self._grav_warned:
                logger.warning(
                    "controller_cart_impedance.py - CartImpedanceController."
                    "step：dyn 域未配置（get_gravity 不可用），已退化为无重力补偿")
                self._grav_warned = True
        arm.send_mit_arm(q=q, dq=np.zeros_like(q), kp=np.zeros_like(q), kd=self._kd, tau=tau)
        return True
