"""SphericalWristAnalyticIkineSolver —— 经典球形腕六轴解析逆运动学。

算法：先由目标第 6 系位置求 ``q1/q2/q3``，再消去前三轴姿态并求
``q4/q5/q6``，最多得到 8 组肩/肘/腕候选解；最后进行等价角处理、
MDH 正运动学回代、去重、限位筛选和最近解选择。

适用的 MDH 结构：第 2/3 轴平行，末 3 轴交于第 6 系原点，腕部两个
扭转角为 ``±π/2``。求解器会显式检查这些条件；不满足时抛出
``ValueError``，避免把结构不匹配的公式用于其他机械臂。
"""

from __future__ import annotations

import numpy as np

from .ikine_solver import IkineSolver
from ...utils.types import IKResult, Pose

__all__ = ["SphericalWristAnalyticIkineSolver"]


_STRUCTURE_TOL = 1e-7


def _mdh_transform(row: np.ndarray, q: float) -> np.ndarray:
    """由一行 MDH 参数和关节角构造相邻连杆位姿矩阵。"""
    alpha, a, d, theta_offset = np.asarray(row, dtype=float)
    theta = theta_offset + q
    sa, ca = np.sin(alpha), np.cos(alpha)
    st, ct = np.sin(theta), np.cos(theta)
    return np.array([
        [ct,      -st,       0.0,  a],
        [st * ca,  ct * ca,  -sa, -sa * d],
        [st * sa,  ct * sa,   ca,  ca * d],
        [0.0,      0.0,       0.0, 1.0],
    ])


def _fkine_mdh(mdh: np.ndarray, q: np.ndarray) -> np.ndarray:
    """按 MDH 参数逐节连乘，返回第 6 系在基座系下的位姿。"""
    T = np.eye(4)
    for row, qi in zip(mdh, q):
        T = T @ _mdh_transform(row, qi)
    return T


def _target_link6(target: Pose, T_e6: np.ndarray) -> np.ndarray:
    """由目标 TCP 位姿计算目标第 6 系位姿 ``T_06``。"""
    return target.T @ T_e6


def _pose_error(T_actual: np.ndarray, T_target: np.ndarray) -> float:
    """返回位置误差范数与姿态误差角之和。"""
    position = np.linalg.norm(T_actual[:3, 3] - T_target[:3, 3])
    R_error = T_target[:3, :3] @ T_actual[:3, :3].T
    angle = np.arccos(
        np.clip((np.trace(R_error) - 1.0) / 2.0, -1.0, 1.0)
    )
    return float(position + angle)


def _shift_2pi(
    q: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
) -> np.ndarray:
    """逐关节加整数圈，使等价角尽量落入给定限位区间。"""
    q = np.asarray(q, dtype=float).reshape(-1)
    q_min = np.asarray(q_min, dtype=float).reshape(-1)
    q_max = np.asarray(q_max, dtype=float).reshape(-1)
    out = q.copy()
    for j in range(q.size):
        center = (q_min[j] + q_max[j]) / 2.0
        k0 = int(round((center - q[j]) / (2.0 * np.pi)))
        candidates = q[j] + 2.0 * np.pi * np.array([k0 - 1, k0, k0 + 1])
        distances = np.maximum.reduce([
            np.zeros(3), q_min[j] - candidates, candidates - q_max[j]
        ])
        out[j] = candidates[int(np.argmin(distances))]
    return out


def _select_nearest(
    solutions: np.ndarray,
    q0: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
) -> IKResult:
    """剔除越限候选，并返回与参考关节角 ``q0`` 最近的一组。"""
    solutions = np.atleast_2d(np.asarray(solutions, dtype=float))
    q0 = np.asarray(q0, dtype=float).reshape(-1)
    feasible = solutions[
        ((solutions >= q_min) & (solutions <= q_max)).all(axis=1)
    ]
    if feasible.size == 0:
        return IKResult(success=False, err=float("inf"))
    index = int(np.argmin(((feasible - q0) ** 2).sum(axis=1)))
    return IKResult(q=feasible[index], success=True, err=0.0, n_iter=0)


def _rot_x(angle: float) -> np.ndarray:
    """返回绕 X 轴旋转 ``angle`` 的旋转矩阵。"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ])


def _rot_z(angle: float) -> np.ndarray:
    """返回绕 Z 轴旋转 ``angle`` 的旋转矩阵。"""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def _check_structure(mdh: np.ndarray, tol: float = _STRUCTURE_TOL) -> None:
    """检查解析公式依赖的经典球形腕 MDH 条件。"""
    if mdh.shape != (6, 4):
        raise ValueError(f"球形腕解析解要求 6×4 MDH 参数，实际为 {mdh.shape}")

    checks = [
        (abs(mdh[0, 0]) <= tol, "alpha0 必须为 0"),
        (abs(mdh[0, 1]) <= tol, "a0 必须为 0"),
        (abs(abs(mdh[1, 0]) - np.pi / 2.0) <= tol,
         "alpha1 必须为 ±pi/2"),
        (abs(mdh[2, 0]) <= tol, "alpha2 必须为 0，使第 2/3 轴平行"),
        (abs(mdh[1, 2]) <= tol, "d2 必须为 0"),
        (abs(mdh[2, 2]) <= tol, "d3 必须为 0"),
        (abs(mdh[4, 1]) <= tol and abs(mdh[4, 2]) <= tol,
         "a4、d5 必须为 0，使第 4/5 轴交于腕心"),
        (abs(mdh[5, 1]) <= tol and abs(mdh[5, 2]) <= tol,
         "a5、d6 必须为 0，使第 5/6 轴交于腕心"),
        (abs(abs(mdh[4, 0]) - np.pi / 2.0) <= tol,
         "alpha4 必须为 ±pi/2"),
        (abs(abs(mdh[5, 0]) - np.pi / 2.0) <= tol,
         "alpha5 必须为 ±pi/2"),
    ]
    failed = [message for passed, message in checks if not passed]
    if failed:
        raise ValueError("MDH 不满足经典球形腕解析条件：" + "；".join(failed))

    arm_length = abs(mdh[2, 1])
    wrist_length = np.hypot(mdh[3, 1], np.sin(mdh[3, 0]) * mdh[3, 2])
    if arm_length <= tol or wrist_length <= tol:
        raise ValueError("MDH 的上臂或前臂等效长度为 0，无法构造位置三角形")


def _solve_q123(
    mdh: np.ndarray,
    p_wrist: np.ndarray,
    reach_tol: float = 1e-10,
) -> list[tuple[float, float, float]]:
    """由腕心位置求肩部左右、肘部上下共最多四组 ``q1/q2/q3``。"""
    x_w, y_w, z_w = np.asarray(p_wrist, dtype=float)
    alpha1 = mdh[1, 0]
    alpha3, a3, d4 = mdh[3, 0], mdh[3, 1], mdh[3, 2]
    a1, a2 = mdh[1, 1], mdh[2, 1]
    d1 = mdh[0, 2]
    theta10, theta20, theta30 = mdh[0, 3], mdh[1, 3], mdh[2, 3]

    side_sign = float(np.sign(np.sin(alpha1)))
    lateral = -side_sign * np.cos(alpha3) * d4
    radial_sq = x_w * x_w + y_w * y_w - lateral * lateral
    if radial_sq < -reach_tol:
        return []

    radial_abs = np.sqrt(max(0.0, radial_sq))
    azimuth = np.arctan2(y_w, x_w)
    forearm = float(np.hypot(a3, np.sin(alpha3) * d4))
    forearm_offset = float(np.arctan2(-np.sin(alpha3) * d4, a3))
    plane_z = (z_w - d1) / side_sign

    solutions = []
    for radial in (radial_abs, -radial_abs):
        theta1 = azimuth - np.arctan2(lateral, radial)
        plane_x = radial - a1
        cosine_elbow = (
            plane_x * plane_x + plane_z * plane_z - a2 * a2 - forearm * forearm
        ) / (2.0 * a2 * forearm)
        if cosine_elbow < -1.0 - reach_tol or cosine_elbow > 1.0 + reach_tol:
            continue
        cosine_elbow = float(np.clip(cosine_elbow, -1.0, 1.0))

        for elbow in (np.arccos(cosine_elbow), -np.arccos(cosine_elbow)):
            theta2 = (
                np.arctan2(plane_z, plane_x)
                - np.arctan2(
                    forearm * np.sin(elbow),
                    a2 + forearm * np.cos(elbow),
                )
            )
            theta3 = elbow - forearm_offset
            solutions.append((
                float(theta1 - theta10),
                float(theta2 - theta20),
                float(theta3 - theta30),
            ))
    return solutions


def _solve_q456(
    mdh: np.ndarray,
    R_36: np.ndarray,
    q6_ref: float,
    singular_tol: float = 1e-9,
) -> list[tuple[float, float, float]]:
    """由剩余姿态求腕部翻转两支；腕部奇异时返回一组代表解。"""
    alpha3, alpha4, alpha5 = mdh[3, 0], mdh[4, 0], mdh[5, 0]
    theta40, theta50, theta60 = mdh[3, 3], mdh[4, 3], mdh[5, 3]
    sign4 = float(np.sign(np.sin(alpha4)))
    sign5 = float(np.sign(np.sin(alpha5)))

    # R_36 = Rx(alpha3) Rz(theta4) Rx(alpha4)
    #        Rz(theta5) Rx(alpha5) Rz(theta6)。
    Q = _rot_x(-alpha3) @ R_36
    cos_theta5 = float(np.clip(-Q[2, 2] / (sign4 * sign5), -1.0, 1.0))
    sin_abs = float(np.sqrt(max(0.0, 1.0 - cos_theta5 * cos_theta5)))

    if sin_abs < singular_tol:
        theta5 = 0.0 if cos_theta5 >= 0.0 else np.pi
        theta6 = q6_ref + theta60
        remainder = (
            _rot_x(alpha4)
            @ _rot_z(theta5)
            @ _rot_x(alpha5)
            @ _rot_z(theta6)
        )
        R_z4 = Q @ remainder.T
        theta4 = np.arctan2(R_z4[1, 0], R_z4[0, 0])
        return [(
            float(theta4 - theta40),
            float(theta5 - theta50),
            float(theta6 - theta60),
        )]

    solutions = []
    for sin_theta5 in (sin_abs, -sin_abs):
        theta5 = np.arctan2(sin_theta5, cos_theta5)
        theta4 = np.arctan2(
            Q[1, 2] / (sign5 * sin_theta5),
            Q[0, 2] / (sign5 * sin_theta5),
        )
        theta6 = np.arctan2(
            -Q[2, 1] / (sign4 * sin_theta5),
            Q[2, 0] / (sign4 * sin_theta5),
        )
        solutions.append((
            float(theta4 - theta40),
            float(theta5 - theta50),
            float(theta6 - theta60),
        ))
    return solutions


class SphericalWristAnalyticIkineSolver(IkineSolver):
    """经典球形腕六轴解析逆运动学求解器。"""

    def __init__(self):
        self._prepared = None

    def _prepare(self, arm) -> tuple[np.ndarray, np.ndarray]:
        """读取并缓存结构固定的 MDH 参数与 TCP 逆变换。"""
        prepared = self._prepared
        if prepared is None or prepared[0] is not arm:
            config = arm.get_config()["joyarm"]
            mdh = np.asarray(config["arm_mdh"], dtype=float)
            _check_structure(mdh)
            T_e6 = np.linalg.inv(
                np.asarray(config["T_linkn_endtcp"], dtype=float)
            )
            mdh.setflags(write=False)
            T_e6.setflags(write=False)
            prepared = (arm, mdh, T_e6)
            self._prepared = prepared
        return prepared[1], prepared[2]

    def solve(
        self,
        arm,
        target: Pose,
        frame,
        q0: np.ndarray,
        *,
        tol: float = 1e-6,
        iters: int = 0,
        **kwargs,
    ) -> IKResult:
        """返回软限位内距离 ``q0`` 最近的一组球形腕解析解。"""
        q0 = np.asarray(q0, dtype=float).reshape(-1)
        result = self.solve_all(
            arm,
            target,
            frame=frame,
            tol=tol,
            q6_ref=float(q0[5]),
            **kwargs,
        )
        if not result.success:
            return result
        limits = arm.joint_limits_soft_arm
        return _select_nearest(
            result.q, q0, limits.q_min, limits.q_max
        )

    def solve_all(
        self,
        arm,
        target: Pose,
        frame=None,
        *,
        tol: float = 1e-6,
        **kwargs,
    ) -> IKResult:
        """枚举肩、肘、腕分支并返回通过 FK 回代的全部解析解。"""
        q6_ref = float(kwargs.pop("q6_ref", 0.0))
        config = arm.get_config()["joyarm"]
        end_frame = str(config["frame_end"])
        if frame is None:
            frame = end_frame
        model = arm.pin_model
        expected_id = model.getFrameId(end_frame)
        frame_id = (
            int(frame)
            if isinstance(frame, (int, np.integer))
            else model.getFrameId(str(frame))
        )
        if frame_id != expected_id:
            raise ValueError(
                "ikine_solver_analytic_spherical_wrist.py - "
                "SphericalWristAnalyticIkineSolver："
                f"仅支持配置的末端帧 {end_frame!r}，实际为 {frame!r}"
            )

        mdh, T_e6 = self._prepare(arm)
        T_06 = _target_link6(target, T_e6)
        raw = []
        for q1, q2, q3 in _solve_q123(mdh, T_06[:3, 3]):
            T_03 = np.eye(4)
            for row, qi in zip(mdh[:3], (q1, q2, q3)):
                T_03 = T_03 @ _mdh_transform(row, qi)
            R_36 = T_03[:3, :3].T @ T_06[:3, :3]
            for q4, q5, q6 in _solve_q456(mdh, R_36, q6_ref):
                raw.append(np.array([q1, q2, q3, q4, q5, q6]))

        limits = arm.joint_limits_hard_arm
        solutions = []
        errors = []
        for q in raw:
            q = _shift_2pi(q, limits.q_min, limits.q_max)
            error = _pose_error(_fkine_mdh(mdh, q), T_06)
            if error > tol:
                continue
            if any(
                np.max(np.abs(np.arctan2(np.sin(q - old), np.cos(q - old))))
                < 1e-8
                for old in solutions
            ):
                continue
            solutions.append(q)
            errors.append(error)

        if not solutions:
            return IKResult(
                q=np.zeros((0, 6)),
                success=False,
                err=float("inf"),
                n_iter=0,
            )
        return IKResult(
            q=np.vstack(solutions),
            success=True,
            err=float(max(errors)),
            n_iter=0,
        )
