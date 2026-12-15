"""_cartesian_common —— 控制域内 8 个控制器共用的小工具：参数校验、向量整理、位姿误差。

1. positive_parameter / positive_scalar / positive_vector：正数参数校验；构造时还不知道关节数的参数先存“源值”，
   首拍再由 positive_vector 广播成 (n,)；
2. joint_vector / twist_vector：把目标帧的关节量、末端速度整理成定长数组（None 补不补零由调用方定）；
3. validate_pose / pose_error：位姿有限性检查；(6,) 位姿误差 = 位置差 (3,) + 姿态误差旋转向量 (3,)。

参数非法一律抛 ValueError（消息附参数名与取值），是否下发由调用方决定。
"""
from __future__ import annotations

from typing import NoReturn

import numpy as np

from ...utils.transforms import quat_conj, quat_mul

__all__ = ["joint_vector", "pose_error", "positive_parameter", "positive_scalar",
           "positive_vector", "twist_vector", "validate_pose"]


def _fail(func: str, name: str, value, rule: str) -> NoReturn:
    """抛出格式统一的 ValueError（『文件名 - 故障的功能：具体原因』）。"""
    raise ValueError(f"_cartesian_common.py - {func}：{name}={value} 非法（{rule}）")


def _flat(value) -> np.ndarray | None:
    """标量或一维序列 → 展平的 float 数组；转不成数值或不是一维时返回 None。"""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return None if arr.ndim > 1 else arr.reshape(-1)


def _all_positive(arr: np.ndarray) -> bool:
    """逐元素有限且 > 0。"""
    return bool(np.all(np.isfinite(arr))) and bool(np.all(arr > 0.0))


def positive_parameter(name: str, value):
    """构造参数校验：正有限数，标量或非空一维序列；校验后原样返回（首拍再按关节数广播）。"""
    arr = _flat(value)
    if arr is None or arr.size == 0 or not _all_positive(arr):
        _fail("positive_parameter", name, value, "正有限数，标量或一维列表")
    return value


def positive_scalar(name: str, value) -> float:
    """正有限标量 → float（一元序列按标量处理；str / bytes 一律拒绝）。"""
    arr = None if isinstance(value, (str, bytes)) else _flat(value)
    if arr is None or arr.size != 1 or not _all_positive(arr):
        _fail("positive_scalar", name, value, "正有限数，不接受字符串")
    return float(arr[0])


def positive_vector(name: str, value, n: int) -> np.ndarray:
    """正数参数按关节数广播：标量或一元序列 → (n,) 常值；其余一维序列须恰 n 元；逐元素正有限。"""
    arr = _flat(value)
    if arr is None or arr.size not in (1, n) or not _all_positive(arr):
        _fail("positive_vector", name, value, f"正有限数，标量或 {n} 元列表")
    return np.full(n, float(arr[0])) if arr.size == 1 else arr.copy()


def joint_vector(name: str, value, n: int, default_zero: bool = False) -> np.ndarray:
    """关节向量整理成有限的 (n,)：value 为 None 时，default_zero 为真补零，否则报缺失。"""
    if value is None:
        if not default_zero:
            _fail("joint_vector", name, value, f"缺失（需 {n} 元关节向量）")
        return np.zeros(n)
    arr = _flat(value)
    if arr is None or arr.size != n or not bool(np.all(np.isfinite(arr))):
        _fail("joint_vector", name, value, f"有限的 {n} 元关节向量")
    return arr.copy()


def twist_vector(twist) -> np.ndarray:
    """末端速度 Twist（linear + angular）→ (6,)；twist 为 None 时补零（无速度前馈）。"""
    if twist is None:
        return np.zeros(6)
    try:
        arr = _flat(np.concatenate([np.asarray(twist.linear, dtype=float),
                                    np.asarray(twist.angular, dtype=float)]))
    except (TypeError, ValueError):                      # 线速度/角速度转不成数值或长度不齐
        arr = None
    if arr is None or arr.size != 6 or not bool(np.all(np.isfinite(arr))):
        _fail("twist_vector", "twist", twist, "有限的 6 元末端速度 [vx,vy,vz,wx,wy,wz]")
    return arr


def validate_pose(pose) -> None:
    """位姿有限性检查：位置 (3,)、姿态四元数 (4,) 均须有限，否则抛 ValueError。"""
    pos, quat = _flat(pose.position), _flat(pose.orientation)
    ok = (pos is not None and quat is not None and pos.size == 3 and quat.size == 4
          and bool(np.all(np.isfinite(pos))) and bool(np.all(np.isfinite(quat))))
    if not ok:
        _fail("validate_pose", "pose", pose, "位置 (3,) 与姿态四元数 (4,) 须有限")


def pose_error(pose_ref, pose_cur) -> np.ndarray:
    """位姿误差 (6,)：位置差 (3,) + 姿态误差旋转向量 (3,)（把当前姿态转到参考姿态的旋转，基座系）。"""
    e_p = np.asarray(pose_ref.position, dtype=float) - np.asarray(pose_cur.position, dtype=float)
    q_e = quat_mul(pose_ref.orientation, quat_conj(pose_cur.orientation))   # 误差四元数 = q_ref ⊗ conj(q_cur)
    if q_e[0] < 0.0:                                       # 取旋转角 ≤ π 的代表分支
        q_e = -q_e
    return np.concatenate([e_p, 2.0 * q_e[1:]])            # 小角下 2×虚部 ≈ 旋转向量
