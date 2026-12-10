"""CartPoseFeedbackPositionController —— 实测位姿反馈的关节位置控制器。"""
from __future__ import annotations

import numpy as np

from . import Controller
from ._cartesian_common import (joint_vector, pose_error, positive_parameter,
                                positive_scalar, positive_vector)
from ...utils.types import ControlMode, JointState, TrajFrame

__all__ = ["CartPoseFeedbackPositionController"]


class CartPoseFeedbackPositionController(Controller):
    """以实测 q 做 FK，位姿误差经 J† 映射为有限关节位置修正量。"""

    MODE = ControlMode.POSITION

    def __init__(self, pose_gain=1.0, damping: float = 1e-3, q_step_max=0.05):
        self._pose_gain = positive_vector("pose_gain", pose_gain, 6)
        self._damping = positive_scalar("damping", damping)
        self._step_source = positive_parameter("q_step_max", q_step_max)
        self._step_max = None

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """用实测末端位姿闭环生成下一拍 q；关节帧兼容分支直接下发。"""
        n = arm.n_arm
        if target.pose is None:
            arm.send_position_arm(joint_vector("target.q", target.q, n))
            return True
        q = joint_vector("joint_state.q", None if joint_state is None else joint_state.q, n)
        if self._step_max is None:
            self._step_max = positive_vector("q_step_max", self._step_source, n)
        error = self._pose_gain * pose_error(target.pose, arm.solve_fkine(q))
        delta_q = np.asarray(arm.get_jac_pinv_damped(q, damping=self._damping) @ error,
                             dtype=float).reshape(-1)
        delta_q = np.clip(joint_vector("J† pose_error", delta_q, n),
                          -self._step_max, self._step_max)
        arm.send_position_arm(q + delta_q)
        return True
