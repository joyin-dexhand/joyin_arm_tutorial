"""CartImpedanceController —— 笛卡尔阻抗控制器（MIT 力矩域）。

1. 阻抗控制律：tau = Jᵀ·F + G(q)，F = kx·e + dx·(twist 前馈 − J·dq)（e = 位姿误差，J 为基座系雅可比
   `arm.get_jac`），经 `send_mit_arm(q=实测 q, kp=0, kd, tau)` 下发；重力经 `arm.get_gravity` 求解，
   dyn 域未配置 → warn 一次退化（保留 Jᵀ·F、无重力补偿）；
2. 无位姿参考（含关节参考形态）时忽略 target：仅重力补偿 + 电机阻尼 kd 悬浮保持；
3. 状态无效 warn 一次不下发；位姿/twist 含非有限值 → 抛 ValueError 拒绝下发。
"""
from __future__ import annotations

import logging
from typing import Union

import numpy as np

from . import Controller
from ._cartesian_common import pose_error, positive_parameter, positive_vector
from ...utils.types import ControlMode, JointState, TrajFrame

__all__ = ["CartImpedanceController"]

logger = logging.getLogger("joyarm_core.controller_cart_impedance")

# 数值参数（标量或一维序列）；位姿域参数定长 6 维（前 3 线、后 3 角）
_Num = Union[float, np.ndarray]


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
        self._kx = positive_vector("kx", kx, 6)           # (6,) 末端刚度（前 3 线、后 3 角）
        self._dx = positive_vector("dx", dx, 6)           # (6,) 末端阻尼（前 3 线、后 3 角）
        self._kd: _Num = positive_parameter("kd", kd)     # 电机阻尼（首拍广播为 (n,)）
        self._init_done: bool = False                     # 首拍广播标志（构造时未知 n_arm）
        self._state_warned: bool = False                  # 状态无效告警去重（有效状态到达后复位）
        self._grav_warned: bool = False                   # 重力退化告警去重（dyn 域未配置仅告警一次）

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """步进指令：末端参考阻抗力 + 重力补偿，MIT 力矩域下发；无位姿参考时重力悬浮保持。

        :param arm: 机械臂对象。
        :param target: 目标轨迹帧（位姿参考取 `pose`/`twist`；无位姿时本控制律忽略 target）。
        :param joint_state: 当前关节状态（取 q/dq；缺失或含非有限值则本拍不下发）。
        :return: 是否已成功计算并下发本拍指令。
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
            self._kd = positive_vector("kd", self._kd, arm.n_arm)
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
            e = pose_error(target.pose, pose_cur)         # (6,) 位姿误差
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
