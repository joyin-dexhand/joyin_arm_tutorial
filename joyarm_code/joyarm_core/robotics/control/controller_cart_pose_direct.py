"""CartPoseDirectController —— 笛卡尔位姿逐拍逆解控制器。（IK后关节位置）

1. 位姿参考逐拍绝对逆解：以当前实测关节角为种子调 `arm.solve_ikine` 解出关节位置，经
   `send_position_arm` 下发；逆解无解 warn 一次本拍不下发；
2. 参考为关节角（无位姿）时直传 `target.q`——与关节位置直传控制器同型，关节输出类规划器同样可用；
3. 两种参考皆缺失或参考含非有限值 → 抛 ValueError 拒绝下发；状态无效 warn 一次不下发。
"""
from __future__ import annotations

import logging

import numpy as np

from . import Controller
from ...utils.types import ControlMode, JointState, TrajFrame

__all__ = ["CartPoseDirectController"]

logger = logging.getLogger("joyarm_core.controller_cart_pose_direct")


class CartPoseDirectController(Controller):
    """逐拍逆解控制律：位姿参考逐拍 IK 解关节位置下发；关节参考直传。"""

    # 控制器最终输出关节位置 q_cmd，具体的位置闭环由电机驱动器完成。
    MODE = ControlMode.POSITION

    def __init__(self, tol: float = 1e-4, iters: int = 50):
        """构造：注入逆解容差与迭代上限（cfg `robotics.control` 条目透传）。

        :param tol: 逆解位姿残差容差（m / rad）；正有限数。
        :param iters: 单次逆解迭代上限（限制最坏拍耗时）；正整数。
        :raises ValueError: 参数非法（非正有限或非正整数）。
        """
        try:
            tol_ok = bool(np.isfinite(tol)) and tol > 0.0
        except (TypeError, ValueError):
            tol_ok = False
        if not tol_ok:
            raise ValueError(
                "controller_cart_pose_direct.py - CartPoseDirectController.__init__："
                f"tol={tol} 非法（正有限数）")
        try:
            iters_ok = int(iters) == iters and iters > 0
        except (TypeError, ValueError):
            iters_ok = False
        if not iters_ok:
            raise ValueError(
                "controller_cart_pose_direct.py - CartPoseDirectController.__init__："
                f"iters={iters} 非法（正整数）")
        self._tol = float(tol)                            # 逆解位姿残差容差（m / rad）
        self._iters = int(iters)                          # 单次逆解迭代上限
        self._state_warned: bool = False                  # 状态无效告警去重（有效状态到达后复位）
        self._ik_warned: bool = False                     # 逆解无解告警去重（成功后复位）

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """步进指令：位姿参考逐拍 IK 解关节位置下发；关节参考直传。

        :param arm: 机械臂对象。
        :param target: 目标轨迹帧（位姿参考取 `pose`；关节参考取 `q`）。
        :param joint_state: 当前关节状态（取实测 q 作逆解种子）。
        :return: 是否已成功计算并下发本拍指令。

        **实现**：`target.pose` 非 None 时以实测 q 为种子调 `arm.solve_ikine` 解绝对逆解，
        逆解成功经 `send_position_arm` 下发解得的关节位置；否则按关节参考直传。
        """
        # ① 读取当前实测关节角。它只作为本拍 IK 的初值，用于优先得到靠近当前构型的解；

        q_seed = None if joint_state is None else joint_state.q
        if q_seed is not None:
            q_seed = np.asarray(q_seed, dtype=float).reshape(-1)

        # ② 笛卡尔目标分支：pose → IK → q_cmd → 驱动器内部位置环。
        if target.pose is not None:
            if q_seed is None or not bool(np.all(np.isfinite(q_seed))):
                if not self._state_warned:
                    logger.warning(
                        "controller_cart_pose_direct.py - CartPoseDirectController."
                        "step：joint_state.q 缺失或含非有限值（NaN/inf），本拍不下发")
                    self._state_warned = True
                return False
            self._state_warned = False
            if not (bool(np.all(np.isfinite(target.pose.position)))
                    and bool(np.all(np.isfinite(target.pose.orientation)))):
                raise ValueError(
                    "controller_cart_pose_direct.py - CartPoseDirectController."
                    "step：目标位姿含非有限值（NaN/inf），拒绝下发")
            # 真正发送给电机的是求解结果 ik.q。
            ik = arm.solve_ikine(target.pose, q0=q_seed, tol=self._tol, iters=self._iters)
            if not ik.success:
                if not self._ik_warned:
                    logger.warning(
                        "controller_cart_pose_direct.py - CartPoseDirectController."
                        f"step：目标位姿逆解无解（最优残差 {ik.err:.3e}），本拍不下发")
                    self._ik_warned = True
                return False
            self._ik_warned = False
            # POSITION 模式只下发位置目标，速度和力矩由驱动器内部位置环处理。
            arm.send_position_arm(ik.q)
            return True

        # ③ 关节目标兼容分支：上游已经给出 q 时无需再次进行 IK，直接下发。
        if target.q is None:
            raise ValueError(
                "controller_cart_pose_direct.py - CartPoseDirectController."
                "step：当前轨迹帧缺 pose 与 q（需位姿或关节位置参考）")
        q_ref = np.asarray(target.q, dtype=float).reshape(-1)
        if not np.all(np.isfinite(q_ref)):
            raise ValueError(
                "controller_cart_pose_direct.py - CartPoseDirectController."
                "step：当前轨迹帧 q 含非有限值（NaN/inf），拒绝下发")
        arm.send_position_arm(q_ref)
        return True
