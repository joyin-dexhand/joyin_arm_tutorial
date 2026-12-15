"""CartPosePinvController —— 笛卡尔位姿微分逆解控制器。

1. 速度级逆解伺服：末端期望速度 u = twist 前馈 + kp·e（e = 位置差 + 姿态四元数误差），关节速度
   dq = clip(J*(q_cmd)·u, dq_max)，指令位形积分 q_cmd += dq·dt 后经 `send_position_arm` 下发；
   FK 与雅可比广义逆均按指令位形计算（模型积分，不依赖实测反馈；J* 经 `arm.get_jac_pinv_damped`）；
2. 参考为关节角（无位姿）时直传 `target.q` 并同步指令位形；dt 取 joint_state.t 差分（首拍 0、锚定实测 q）；
3. 位姿/twist 含非有限值或两种参考皆缺失 → 抛 ValueError 拒绝下发；状态无效 warn 一次不下发。
"""
from __future__ import annotations

import logging
from typing import Optional, Union

import numpy as np

from . import Controller
from ._cartesian_common import pose_error, positive_parameter, positive_scalar, positive_vector
from ...utils.types import ControlMode, JointState, TrajFrame

__all__ = ["CartPosePinvController"]

logger = logging.getLogger("joyarm_core.controller_cart_pose_pinv")

# 数值参数（标量或一维序列）；位姿域参数定长 6 维（前 3 线速度、后 3 角速度）
_Num = Union[float, np.ndarray]


class CartPosePinvController(Controller):
    """微分逆解控制律：末端速度前馈 + 位姿误差反馈，经阻尼伪逆雅可比换算关节速度并积分下发。"""

    MODE = ControlMode.POSITION

    def __init__(self, kp: _Num = 2.0, damping: float = 1e-3, dq_max: _Num = 1.0):
        """构造：注入末端速度增益、伪逆阻尼与逐拍关节速度限幅（cfg `robotics.control` 条目透传）。

        :param kp: 末端速度增益 1/s（前 3 线速度、后 3 角速度）；标量或 6 元列表。
        :param damping: 雅可比广义逆阻尼 λ；正有限数。
        :param dq_max: 逐拍关节速度限幅 rad/s；正有限数，标量或 n_arm 元列表（首拍广播）。
        :raises ValueError: 参数非法（非正有限或非标量/合法序列）。
        """
        self._kp = positive_vector("kp", kp, 6)                    # (6,) 末端速度增益（前 3 线、后 3 角）
        self._damping = positive_scalar("damping", damping)        # 伪逆阻尼 λ
        self._dq_max: _Num = positive_parameter("dq_max", dq_max)  # 关节速度限幅 rad/s（首拍广播为 (n,)）
        self._q_cmd: Optional[np.ndarray] = None                   # 指令位形（None = 未初始化，首拍锚定实测 q）
        self._t_prev: Optional[float] = None                       # 上一拍状态时刻（dt 差分；None = 不积分）
        self._state_warned: bool = False                           # 状态无效告警去重（有效状态到达后复位）

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """步进指令：位姿参考速度级伺服（前馈 + 反馈，伪逆雅可比换算并积分）；关节参考直传。

        :param arm: 机械臂对象。
        :param target: 目标轨迹帧（位姿参考取 `pose`/`twist`；关节参考取 `q`）。
        :param joint_state: 当前关节状态（取 q 作首拍锚定、t 作 dt 差分）。
        :return: 是否已成功计算并下发本拍指令。
        """
        q_seed = None if joint_state is None else joint_state.q
        if q_seed is not None:
            q_seed = np.asarray(q_seed, dtype=float).reshape(-1)
        if target.pose is not None:                       # 位姿参考：速度级逆解伺服
            if q_seed is None or not bool(np.all(np.isfinite(q_seed))):
                if not self._state_warned:
                    logger.warning(
                        "controller_cart_pose_pinv.py - CartPosePinvController."
                        "step：joint_state.q 缺失或含非有限值（NaN/inf），本拍不下发")
                    self._state_warned = True
                return False
            self._state_warned = False
            if not bool(np.all(np.isfinite(target.pose.position))) \
                    or not bool(np.all(np.isfinite(target.pose.orientation))):
                raise ValueError(                         # 参考非有限：拒绝下发
                    "controller_cart_pose_pinv.py - CartPosePinvController."
                    "step：目标位姿含非有限值（NaN/inf），拒绝下发")
            if target.twist is None:
                v_ref = np.zeros(6)
            else:
                v_ref = np.concatenate([np.asarray(target.twist.linear, dtype=float),
                                        np.asarray(target.twist.angular, dtype=float)])
                if not np.all(np.isfinite(v_ref)):
                    raise ValueError(                     # 前馈非有限：拒绝下发
                        "controller_cart_pose_pinv.py - CartPosePinvController."
                        "step：参考 twist 含非有限值（NaN/inf），拒绝下发")
            if self._q_cmd is None:                       # 首拍：锚定指令位形 + 限幅广播
                self._q_cmd = q_seed.copy()
                self._dq_max = positive_vector("dq_max", self._dq_max, arm.n_arm)
            t_now = joint_state.t
            if t_now is None or not np.isfinite(t_now):
                dt = 0.0                                  # 时刻缺失：本拍只下发不积分
                self._t_prev = None
            else:
                dt = 0.0 if self._t_prev is None else min(max(float(t_now) - self._t_prev, 0.0), 0.1)
                self._t_prev = float(t_now)
            pose_cur = arm.solve_fkine(self._q_cmd)
            e = pose_error(target.pose, pose_cur)         # (6,) 位姿误差
            u = np.concatenate([v_ref[:3] + self._kp[:3] * e[:3],
                                v_ref[3:] + self._kp[3:] * e[3:]])
            j_star = arm.get_jac_pinv_damped(self._q_cmd, damping=self._damping)
            dq = np.clip(j_star @ u, -self._dq_max, self._dq_max)
            self._q_cmd = self._q_cmd + dq * dt
            arm.send_position_arm(self._q_cmd)
            return True
        if target.q is None:                              # 关节参考分支：两种参考皆缺失
            raise ValueError(
                "controller_cart_pose_pinv.py - CartPosePinvController."
                "step：当前轨迹帧缺 pose 与 q（需位姿或关节位置参考）")
        q_ref = np.asarray(target.q, dtype=float).reshape(-1)
        if not np.all(np.isfinite(q_ref)):
            raise ValueError(                             # NaN 兜底：拒绝下发
                "controller_cart_pose_pinv.py - CartPosePinvController."
                "step：当前轨迹帧 q 含非有限值（NaN/inf），拒绝下发")
        arm.send_position_arm(q_ref)
        self._q_cmd = q_ref.copy()                        # 同步指令位形（位姿分支自此处续接）
        self._t_prev = None                               # 重置 dt 差分
        return True
