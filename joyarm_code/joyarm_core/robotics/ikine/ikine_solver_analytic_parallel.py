"""ParallelAxisAnalyticIkineSolver —— 基于 MDH 参数的六轴解析逆运动学实现。

算法：按“肩部 q1 → 姿态 φ/q5/q6 → 平面位置 q2/q3/q4”的顺序枚举解支，最多得到 8 组候选解；
验证：候选角先平移整圈以靠近硬限位，再用 MDH 正运动学回代、按残差剔除伪解并合并等价解；
适用：仅适用于第 2/3/4 轴平行且第 5/6 轴相交的六转动关节构型；
数据：经 `arm.get_config()` 读取 `arm_mdh` 与 `T_linkn_endtcp`，按 arm 对象缓存复用。

用法：
    arm.set_ikine_solver("parallel_axis_analytic_ikine_solver")  # 设置解析逆运动学求解器
    arm.solve_ikine(pose, q0=q_ref)                # 返回软限位内最接近 q_ref 的单组解
    arm.solve_ikine_all(pose)                      # 返回通过 FK 回代的全部候选解
"""

from __future__ import annotations

import numpy as np

from .ikine_solver import IkineSolver
from ...utils.types import IKResult, Pose

__all__ = ["ParallelAxisAnalyticIkineSolver"]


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


def _solve_q1(mdh: np.ndarray, p_w: np.ndarray) -> list[float]:
    """根据腕部参考点的位置求第 1 关节的两个肩部分支。

    lateral = d4 + d5*cos(alpha4)
    radial = ±sqrt(x_w**2 + y_w**2 - lateral**2)
    theta1 = atan2(y_w, x_w) - atan2(lateral, radial)
    q1 = theta1 - theta10

    :param mdh: `(6, 4)` 六轴 MDH 参数表。
    :param p_w: `(3,)` 腕部参考点在基座系下的位置。
    :return: 0 或 2 个 `q1` 候选角，弧度；侧向偏置不可达时返回空列表。
    """
    x_w, y_w = p_w[0], p_w[1]

    d4 = mdh[3, 2]
    alpha4 = mdh[4, 0]
    d5 = mdh[4, 2]

    lateral = d4 + d5 * np.cos(alpha4)
    theta10 = mdh[0, 3]

    rho_sq = x_w**2 + y_w**2
    radial_sq = rho_sq - lateral**2
    if radial_sq < 0:
        return []

    radial = np.sqrt(radial_sq)
    azimuth = np.arctan2(y_w, x_w)

    solutions = []

    for r in (radial, -radial):
        theta1 = azimuth - np.arctan2(lateral, r)
        q1 = theta1 - theta10
        solutions.append(float(q1))

    return solutions

def _rot_x(angle: float) -> np.ndarray:
    """返回绕 X 轴旋转 `angle` 弧度的 `(3, 3)` 旋转矩阵。"""
    c, s = np.cos(angle), np.sin(angle)

    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ])


def _rot_z(angle: float) -> np.ndarray:
    """返回绕 Z 轴旋转 `angle` 弧度的 `(3, 3)` 旋转矩阵。"""
    c, s = np.cos(angle), np.sin(angle)

    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def _reduced_orientation(mdh: np.ndarray, R_06: np.ndarray, q1: float) -> np.ndarray:
    """消除第 1 关节的旋转，得到只含 `φ、θ5、θ6` 的约化姿态。

    theta1 = q1 + theta10
    B = Rz(theta1) @ Rx(-pi/2)
    Q = B.T @ R_06
    Q = Rz(phi) @ Rx(alpha4) @ Rz(theta5) @ Rx(alpha5) @ Rz(theta6)
    其中 phi = -theta2 + theta3 + theta4。

    :param mdh: `(6, 4)` 六轴 MDH 参数表。
    :param R_06: `(3, 3)` 第 6 连杆系的目标姿态。
    :param q1: 当前肩部分支的第 1 关节角，弧度。
    :return: `(3, 3)` 约化姿态矩阵 `Q`。
    """
    theta1 = q1 + mdh[0, 3]

    B = _rot_z(theta1) @ _rot_x(-np.pi / 2.0)
    Q = B.T @ R_06
    return Q

def _solve_phi_q56(
    mdh: np.ndarray,
    Q: np.ndarray,
    q6_ref: float = 0.0,
    singular_tol: float = 1e-9,
) -> list[tuple[float, float, float]]:
    """从约化姿态中求 `φ、q5、q6` 的腕部分支。

    cos(theta5) = -Q[2,2] / sin(alpha4)
    sin(theta5) = ±sqrt(1 - cos(theta5)**2)
    phi = atan2(Q[1,2], Q[0,2])
          - atan2(-cos(alpha4)*cos(theta5), sin(theta5))

    非奇异时，移除第 6 关节之前的旋转后，由 `R_6 = Rz(theta6)` 提取 `theta6`。
    当 `abs(sin(theta5)) < singular_tol` 时，`φ` 与 `theta6` 只能确定组合角；
    此时固定 `q6 = q6_ref`，再反求一个可复现的 `φ` 代表解。

    :param mdh: `(6, 4)` 六轴 MDH 参数表。
    :param Q: `(3, 3)` 约化目标姿态。
    :param q6_ref: 腕部奇异时采用的第 6 关节参考角，弧度。
    :param singular_tol: 判断 `sin(theta5)` 是否为零的阈值。
    :return: 1 或 2 组 `(φ, q5, q6)`，角度单位均为弧度。
    """
    alpha4, alpha5 = mdh[4, 0], mdh[5, 0]
    theta50, theta60 = mdh[4, 3], mdh[5, 3]
    sa4, ca4 = np.sin(alpha4), np.cos(alpha4)

    cos_theta5 = np.clip(-Q[2, 2] / sa4, -1.0, 1.0)
    sin_abs = np.sqrt(max(0.0, 1.0 - cos_theta5**2))
    # 奇异分支：theta5 = 0 或 pi，phi 与 theta6 耦合，无法单独求解。
    if sin_abs < singular_tol:
        # q6_ref 是关节角 q6；theta6 还要加 MDH 固定偏置 theta60。
        theta6 = q6_ref + theta60

        if cos_theta5 >= 0.0:
            # theta5 = 0：phi + theta6 = gamma
            theta5 = 0.0
            gamma = np.arctan2(Q[1, 0], Q[0, 0])
            phi = gamma - theta6
        else:
            # theta5 = pi：phi - theta6 = gamma
            theta5 = np.pi
            gamma = np.arctan2(-Q[1, 0], -Q[0, 0])
            phi = gamma + theta6

        # 归一化到 [-pi, pi]。
        phi = np.arctan2(np.sin(phi), np.cos(phi))

        return [(
            float(phi),
            float(theta5 - theta50),
            float(theta6 - theta60),
        )]
    solutions = []
    for sin_theta5 in (sin_abs, -sin_abs):
        theta5 = np.arctan2(sin_theta5, cos_theta5)
        phi = (
            np.arctan2(Q[1, 2], Q[0, 2])
            - np.arctan2(-ca4 * cos_theta5, sin_theta5)
        )
        R_before_6 = (
            _rot_z(phi)
            @ _rot_x(alpha4)
            @ _rot_z(theta5)
            @ _rot_x(alpha5)
        )
        R_6 = R_before_6.T @ Q
        theta6 = np.arctan2(R_6[1, 0], R_6[0, 0])
        solutions.append((
            float(phi),
            float(theta5 - theta50),
            float(theta6 - theta60),
        ))
    return solutions


def _solve_q234(
    mdh: np.ndarray,
    p_w: np.ndarray,
    q1: float,
    phi: float,
    reach_tol: float = 1e-10,
) -> list[tuple[float, float, float]]:
    """已知 `q1` 和平面合角 `φ`，求肘上、肘下两组关节角。

    先将腕部参考点变换到第 1 坐标系，再移除肩部偏置和由 `φ` 确定的腕部投影，
    剩余位置问题化为平面二连杆：

    cos(theta3) = (x**2 + z**2 - a2**2 - a3**2) / (2*a2*a3)
    theta3 = ±acos(cos(theta3))
    theta2 = atan2(z, x) + atan2(a3*sin(theta3), a2 + a3*cos(theta3))
    theta4 = phi + theta2 - theta3

    :param mdh: `(6, 4)` 六轴 MDH 参数表。
    :param p_w: `(3,)` 腕部参考点在基座系下的位置。
    :param q1: 当前肩部分支的第 1 关节角，弧度。
    :param phi: 第 2/3/4 关节共同确定的平面合角，弧度。
    :param reach_tol: 余弦值越过 `[-1, 1]` 时允许的浮点误差。
    :return: 0 或 2 组 `(q2, q3, q4)`；目标不可达时返回空列表。
    """
    T_01 = _mdh_transform(mdh[0], q1)
    p_1 = T_01[:3, :3].T @ (p_w - T_01[:3, 3])

    a1, a2, a3, a4 = mdh[1, 1], mdh[2, 1], mdh[3, 1], mdh[4, 1]
    alpha4, d5 = mdh[4, 0], mdh[4, 2]
    theta20, theta30, theta40 = mdh[1, 3], mdh[2, 3], mdh[3, 3]


    # 移除肩部偏置和已知腕部投影，得到标准平面二连杆的目标坐标。
    wrist_x = a4 * np.cos(phi) + np.sin(alpha4) * d5 * np.sin(phi)
    wrist_z = -a4 * np.sin(phi) + np.sin(alpha4) * d5 * np.cos(phi)
    x = p_1[0] - a1 - wrist_x
    z = p_1[2] - wrist_z

    cosine3 = (x * x + z * z - a2 * a2 - a3 * a3) / (2.0 * a2 * a3)
    if cosine3 < -1.0 - reach_tol or cosine3 > 1.0 + reach_tol:
        return []
    cosine3 = float(np.clip(cosine3, -1.0, 1.0))

    solutions = []
    for theta3 in (np.arccos(cosine3), -np.arccos(cosine3)):
        theta2 = (
            np.arctan2(z, x)
            + np.arctan2(a3 * np.sin(theta3), a2 + a3 * np.cos(theta3))
        )
        theta4 = phi + theta2 - theta3
        solutions.append((
            float(theta2 - theta20),
            float(theta3 - theta30),
            float(theta4 - theta40),
        ))
    return solutions


class ParallelAxisAnalyticIkineSolver(IkineSolver):
    """六轴解析逆解：枚举肩、腕、肘分支，并用 MDH 正运动学验证。"""

    def __init__(self):
        """初始化固定参数缓存；目标位姿和关节限位不进入缓存。"""
        self._prepared = None

    def _prepare(self, arm) -> tuple[np.ndarray, np.ndarray]:
        """读取解析逆解所需的 MDH 数据，按 arm 对象缓存复用。

        :param arm: 提供 `get_config()` 的机械臂对象。
        :return: `(arm_mdh, T_e6)`；两数组均已置为只读。
        """
        prepared = self._prepared
        if prepared is None or prepared[0] is not arm:
            config = arm.get_config()["joyarm"]
            mdh = np.asarray(config["arm_mdh"], dtype=float)
            T_e6 = np.linalg.inv(np.asarray(config["T_linkn_endtcp"], dtype=float))
            mdh.setflags(write=False)
            T_e6.setflags(write=False)
            # 完整准备成功后再替换；局部快照保证本次求解使用同一组参数。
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
        """求单组解析逆解：先求全部候选解，再按软限位和参考角选解。

        :param arm: 机械臂对象。
        :param target: 目标 TCP 位姿。
        :param frame: 目标帧名称或序号；仅支持 cfg `joyarm.frame_end`。
        :param q0: `(6,)` 选解参考关节角，弧度；腕部奇异时同时提供 `q6` 代表值。
        :param tol: 正运动学回代残差阈值。
        :param iters: 为统一接口保留，解析法不使用。
        :param kwargs: 传给 :meth:`solve_all` 的其余参数。
        :return: 单组 `IKResult`；没有软限位内候选解时 `success=False`。
        """
        result = self.solve_all(arm, target, frame, tol=tol,
                                q6_ref=float(np.asarray(q0, dtype=float)[5]),
                                **kwargs)
        if not result.success:
            return result
        limits = arm.joint_limits_soft_arm
        return _select_nearest(
            result.q,
            np.asarray(q0, dtype=float),
            limits.q_min,
            limits.q_max,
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
        """枚举并验证全部解析逆解，不按软限位剔除。

        计算顺序：移除 TCP 偏移 → 求 `q1` → 求 `(φ, q5, q6)` → 求 `(q2, q3, q4)` →
        平移整圈 → MDH 正运动学回代 → 合并等价解。

        :param arm: 机械臂对象。
        :param target: 目标 TCP 位姿。
        :param frame: 目标帧名称或序号；缺省取 cfg `joyarm.frame_end`，不支持其他帧。
        :param tol: 位置误差范数与姿态误差角之和的允许上限。
        :param kwargs: 可选 `q6_ref`，用于腕部奇异时选择第 6 关节代表角。
        :return: `IKResult`，其中 `q` 为 `(K, 6)` 全部有效解且 `K <= 8`；无解时为 `(0, 6)`。
        :raises ValueError: 请求的帧不是配置的末端帧。
        """
        q6_ref = float(kwargs.pop("q6_ref", 0.0))
        ee_frame = str(arm.get_config()["joyarm"]["frame_end"])
        if frame is None:
            frame = ee_frame   # 基类契约 solve_all(arm, pose, **kw) 不传 frame
        model = arm.pin_model
        end_id = model.getFrameId(ee_frame)
        frame_id = int(frame) if isinstance(frame, (int, np.integer)) \
            else model.getFrameId(str(frame))
        if frame_id != end_id:
            raise ValueError(
                "ikine_solver_analytic_parallel.py - ParallelAxisAnalyticIkineSolver："
                f"仅支持配置的末端帧 {ee_frame!r}，实际为 {frame!r}"
            )

        # 第一步：移除 TCP 固定偏移，把目标转换为第 6 连杆系位姿。
        mdh, T_e6 = self._prepare(arm)
        T_06 = _target_link6(target, T_e6)

        # 第二步：依次组合肩部、腕部和肘部分支，最多得到 2×2×2 组原始解。
        raw = []
        for q1 in _solve_q1(mdh, T_06[:3, 3]):
            Q = _reduced_orientation(mdh, T_06[:3, :3], q1)
            for phi, q5, q6 in _solve_phi_q56(mdh, Q, q6_ref=q6_ref):
                for q2, q3, q4 in _solve_q234(mdh, T_06[:3, 3], q1, phi):
                    raw.append(np.array([q1, q2, q3, q4, q5, q6]))

        # 第三步：将等价角移近硬限位，用 FK 回代剔除伪解并合并重复构型。
        limits = arm.joint_limits_hard_arm
        solutions = []
        errors = []
        for q in raw:
            q = _shift_2pi(q, limits.q_min, limits.q_max)
            err = _pose_error(_fkine_mdh(mdh, q), T_06)
            if err > tol:
                continue
            # 用模 2π 的角差去重，合并相差整圈的等价构型。
            if any(np.max(np.abs(np.arctan2(np.sin(q - old), np.cos(q - old)))) < 1e-8
                   for old in solutions):
                continue
            solutions.append(q)
            errors.append(err)

        if not solutions:
            return IKResult(q=np.zeros((0, 6)), success=False, err=float("inf"), n_iter=0)
        return IKResult(
            q=np.vstack(solutions),
            success=True,
            err=float(max(errors)),
            n_iter=0,
        )
