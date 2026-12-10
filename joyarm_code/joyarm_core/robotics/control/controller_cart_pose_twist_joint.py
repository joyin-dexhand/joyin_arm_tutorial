"""CartPoseTwistJointController —— 笛卡尔参考转关节 q/dq 的 MIT 控制器。"""
from __future__ import annotations

import numpy as np

from . import Controller
from ._cartesian_common import (joint_vector, limit_vector, positive_parameter, positive_scalar,
                                positive_vector, twist_vector, validate_pose)
from ...utils.types import ControlMode, JointState, TrajFrame

__all__ = ["CartPoseTwistJointController"]


class CartPoseTwistJointController(Controller):
    """位姿经 IK、末端速度经阻尼伪逆映射后，以 MIT q/dq 目标下发。"""

    MODE = ControlMode.MIT

    def __init__(self, kp=10.0, kd=1.0, damping: float = 1e-3,
                 ik_tol: float = 1e-4, ik_iters: int = 50):
        self._kp_source = positive_parameter("kp", kp)
        self._kd_source = positive_parameter("kd", kd)
        self._kp = None
        self._kd = None
        self._damping = positive_scalar("damping", damping)
        self._ik_tol = positive_scalar("ik_tol", ik_tol)
        if not isinstance(ik_iters, int) or isinstance(ik_iters, bool) or ik_iters <= 0:
            raise ValueError("ik_iters 必须是正整数")
        self._ik_iters = ik_iters

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """笛卡尔帧走 IK/J†；关节帧作为兼容分支直接下发。"""
        n = arm.n_arm
        if self._kp is None:
            self._kp = positive_vector("kp", self._kp_source, n)
            self._kd = positive_vector("kd", self._kd_source, n)
        if target.pose is None:
            q_ref = joint_vector("target.q", target.q, n)
            dq_ref = joint_vector("target.dq", target.dq, n, default_zero=True)
        else:
            validate_pose(target.pose)
            q_seed = joint_vector("joint_state.q", None if joint_state is None else joint_state.q, n)
            ik = arm.solve_ikine(target.pose, q0=q_seed, tol=self._ik_tol, iters=self._ik_iters)
            if not ik.success:
                return False
            q_ref = joint_vector("IK q", ik.q, n)
            dq_ref = np.asarray(arm.get_jac_pinv_damped(q_ref, damping=self._damping)
                                @ twist_vector(target.twist), dtype=float).reshape(-1)
            dq_ref = joint_vector("J† twist", dq_ref, n)
            dq_limit = limit_vector("joint_limits_hard_arm.dq_max",
                                    arm.joint_limits_hard_arm.dq_max, n)
            dq_ref = np.clip(dq_ref, -dq_limit, dq_limit)
        tau = joint_vector("target.tau", target.tau, n, default_zero=True)
        arm.send_mit_arm(q=q_ref, dq=dq_ref, kp=self._kp, kd=self._kd, tau=tau)
        return True
