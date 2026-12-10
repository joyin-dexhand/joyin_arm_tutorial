"""JointPositionVelocityController —— 关节位置与速度 MIT 跟踪控制器。"""
from __future__ import annotations

import numpy as np

from . import Controller
from ._cartesian_common import joint_vector, positive_parameter, positive_vector
from ...utils.types import ControlMode, JointState, TrajFrame

__all__ = ["JointPositionVelocityController"]


class JointPositionVelocityController(Controller):
    """把轨迹帧的 q/dq/tau 作为 MIT 位置、速度与前馈力矩目标下发。"""

    MODE = ControlMode.MIT

    def __init__(self, kp=10.0, kd=1.0):
        """:param kp: MIT 位置增益，正有限标量或 n_arm 元数组。
        :param kd: MIT 速度增益，正有限标量或 n_arm 元数组。
        """
        self._kp_source = positive_parameter("kp", kp)
        self._kd_source = positive_parameter("kd", kd)
        self._kp = None
        self._kd = None

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """校验目标后恰好下发一拍 MIT 指令。"""
        n = arm.n_arm
        q = joint_vector("target.q", target.q, n)
        dq = joint_vector("target.dq", target.dq, n, default_zero=True)
        tau = joint_vector("target.tau", target.tau, n, default_zero=True)
        if self._kp is None:
            self._kp = positive_vector("kp", self._kp_source, n)
            self._kd = positive_vector("kd", self._kd_source, n)
        arm.send_mit_arm(q=q, dq=dq, kp=self._kp, kd=self._kd, tau=tau)
        return True
