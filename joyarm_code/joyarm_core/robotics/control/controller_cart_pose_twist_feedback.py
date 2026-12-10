"""CartPoseTwistFeedbackController —— 实测笛卡尔位姿与滤波速度反馈的 MIT 控制器。"""
from __future__ import annotations

import numpy as np

from . import Controller
from ._cartesian_common import (joint_vector, limit_vector, pose_error, positive_parameter,
                                positive_scalar, positive_vector, twist_vector)
from ...utils.types import ControlMode, JointState, TrajFrame

__all__ = ["CartPoseTwistFeedbackController"]


class CartPoseTwistFeedbackController(Controller):
    """把实测笛卡尔位置/速度误差映射为 MIT 的关节 q/dq 目标。"""

    MODE = ControlMode.MIT

    def __init__(self, joint_kp=10.0, joint_kd=1.0, pose_gain=1.0,
                 twist_gain=1.0, damping: float = 1e-3, q_step_max=0.05,
                 velocity_filter_alpha: float = 0.2):
        """配置笛卡尔位姿速度闭环。

        :param velocity_filter_alpha: 实测关节速度一阶低通系数，范围 ``(0, 1]``；
            越小滤波越强，``1`` 表示不滤波。滤波只用于速度反馈，不改写原始状态。
        """
        self._joint_kp_source = positive_parameter("joint_kp", joint_kp)
        self._joint_kd_source = positive_parameter("joint_kd", joint_kd)
        self._joint_kp = None
        self._joint_kd = None
        self._pose_gain = positive_vector("pose_gain", pose_gain, 6)
        self._twist_gain = positive_vector("twist_gain", twist_gain, 6)
        self._damping = positive_scalar("damping", damping)
        self._step_source = positive_parameter("q_step_max", q_step_max)
        self._step_max = None
        self._velocity_filter_alpha = positive_scalar(
            "velocity_filter_alpha", velocity_filter_alpha
        )
        if self._velocity_filter_alpha > 1.0:
            raise ValueError("velocity_filter_alpha 须在 (0, 1] 内")
        self._dq_filtered = None

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """笛卡尔帧使用实测 FK/J 反馈；关节帧作为兼容分支直接下发。"""
        n = arm.n_arm
        if self._joint_kp is None:
            self._joint_kp = positive_vector("joint_kp", self._joint_kp_source, n)
            self._joint_kd = positive_vector("joint_kd", self._joint_kd_source, n)
            self._step_max = positive_vector("q_step_max", self._step_source, n)
        if target.pose is None:
            # 关节参考兼容分支不使用笛卡尔速度反馈；清空滤波状态，避免再次进入
            # 笛卡尔分支时沿用一段不连续的旧速度。
            self._dq_filtered = None
            q_ref = joint_vector("target.q", target.q, n)
            dq_ref = joint_vector("target.dq", target.dq, n, default_zero=True)
        else:
            q = joint_vector("joint_state.q", None if joint_state is None else joint_state.q, n)
            dq = joint_vector("joint_state.dq", None if joint_state is None else joint_state.dq,
                              n, default_zero=True)
            jacobian = np.asarray(arm.get_jac(q), dtype=float)
            if jacobian.shape != (6, n) or not bool(np.all(np.isfinite(jacobian))):
                raise ValueError(f"arm.get_jac(q) 须返回有限的 (6,{n}) 矩阵")
            jacobian_inv = np.asarray(arm.get_jac_pinv_damped(q, damping=self._damping), dtype=float)
            if jacobian_inv.shape != (n, 6) or not bool(np.all(np.isfinite(jacobian_inv))):
                raise ValueError(f"arm.get_jac_pinv_damped(q) 须返回有限的 ({n},6) 矩阵")
            pose_delta = jacobian_inv @ (self._pose_gain * pose_error(target.pose, arm.solve_fkine(q)))
            q_ref = q + np.clip(pose_delta, -self._step_max, self._step_max)
            twist_ref = twist_vector(target.twist)
            # 电机 dq 反馈常含逐拍尖峰。先在关节空间做一阶低通，再经 J 映射到
            # TCP 速度，避免速度误差把测量噪声放大为 MIT 速度/力矩抖动。
            if self._dq_filtered is None or self._dq_filtered.shape != (n,):
                self._dq_filtered = dq.copy()
            else:
                alpha = self._velocity_filter_alpha
                self._dq_filtered += alpha * (dq - self._dq_filtered)
            twist_actual = jacobian @ self._dq_filtered
            dq_ref = jacobian_inv @ (twist_ref + self._twist_gain * (twist_ref - twist_actual))
            q_ref = joint_vector("q_ref", q_ref, n)
            dq_ref = joint_vector("dq_ref", dq_ref, n)
            dq_limit = limit_vector("joint_limits_hard_arm.dq_max",
                                    arm.joint_limits_hard_arm.dq_max, n)
            dq_ref = np.clip(dq_ref, -dq_limit, dq_limit)
        tau = joint_vector("target.tau", target.tau, n, default_zero=True)
        arm.send_mit_arm(q=q_ref, dq=dq_ref, kp=self._joint_kp, kd=self._joint_kd, tau=tau)
        return True
