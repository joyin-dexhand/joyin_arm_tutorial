"""TrajPlanner —— 轨迹规划基类（纯计算）

已知：带到达时间的期望目标帧（单点或序列）；
求解：随时间平滑的轨迹、按绝对时间的采样帧。

规划线程逐拍调 plan：目标帧未变更且机械臂当前运动状态未偏离参考轨迹时则沿用上拍轨迹（不重规划）；否则调子类内核 _plan。

外部调用：
    - :meth:`plan(arm, target)` —— 规划入口（基类模板方法，子类不覆盖）；
    - :meth:`sample(t)` —— 采样：子类内规划得到的轨迹 + 当前时间 → 此时刻的轨迹帧。

子类须实现：
    - :meth:`_plan(arm, target, now)` —— 规划内核；
    - :meth:`sample(t)` —— 按绝对时间采样。
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from ...utils.types import JointState, Pose, TrajFrame, Twist

__all__ = ["TrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner")

_NO_START_WARN = ("traj_planner.py - TrajPlanner.plan：取不到起点或保持帧（无可用轨迹参考且取不到实时状态），本次不发布（保留上次轨迹）")


def _fk_frame(now, arm, q, dq):
    """关节状态 → 末端位姿帧：pose = FK(q)，twist = J(q)·dq 拆成线 / 角。"""
    pose = arm.solve_fkine(q)
    v = np.zeros(6) if dq is None else np.asarray(arm.get_jac(q), dtype=float) @ np.asarray(dq, dtype=float)
    return TrajFrame(time=now, pose=Pose(position=np.asarray(pose.position, dtype=float),
                     orientation=np.asarray(pose.orientation, dtype=float)),
                     twist=Twist(linear=v[:3].copy(), angular=v[3:].copy()))


class TrajPlanner(ABC):
    """轨迹规划基类"""

    _expired_tol = 0.02                                  # 过期容差（s）：目标 time ≤ now+此值时视为已过期；段时长 ≤ 此值时采样直发该段终点（避免小分母）
    _ref_dev_q_tol = 0.1                                 # 沿用/续接容差（rad）：关节偏差不超过它视为仍在参考上
    _ref_dev_x_tol = 0.05                                # 沿用/续接容差（m）：末端位置偏差不超过它视为仍在参考上
    _planned_target = None                               # 上次规划成功的目标帧（判断目标是否变更）
    _ref_live = False                                    # 已发布参考是否有效：发布成功置 True，作废后置 False

    def plan(self, arm, target) -> bool:
        """规划入口（模板方法，子类不覆盖）：目标未变更且仍沿参考轨迹运动时则沿用，否则调子类 _plan。

        :param arm: 机械臂对象。
        :param target: 期望目标帧，单点、序列或 None（每段只规划一次）。
        :return: 沿用或规划成功为 True；起点状态取不到（本次规划失败）为 False 并保留上次轨迹。
        """
        now = time.time()
        if target is self._planned_target and self._usable_reference(arm, now, self._read_state(arm)) is not None:
            return True                                  # 目标未变更且仍在已发布参考上：沿用，不重规划
        if bool(self._plan(arm, target, now)):
            self._planned_target = target                # 记录当前成功规划的轨迹帧：下次判断目标是否变更
            self._ref_live = True                        # 参考轨迹已规划发布
            return True
        return False

    @abstractmethod
    def _plan(self, arm, target, now: float) -> bool:
        """规划内核：由起点与目标计算轨迹并缓存（单个对象、一次性原子赋值）。

        起点经 _start_joint / _start_pose 获取，空/无效目标的保持帧经 _hold_joint / _hold_pose 获取。
        上述方法返回 None 时直接 return False；目标为 None 时空目标分支保持当前状态并返回 True。
        """

    @abstractmethod
    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间采样此刻的轨迹帧（超出轨迹终点则保持末状态）。"""

    def _read_state(self, arm) -> Optional[JointState]:
        """读实时状态：读取抛错、缺失 q/dq、维度不符或含非有限值时，一律返回 None。"""
        try:
            st = arm.get_state_arm()
        except Exception:
            return None
        if st is None or st.q is None or st.dq is None:
            return None
        q = np.asarray(st.q, dtype=float)
        dq = np.asarray(st.dq, dtype=float)
        if q.ndim != 1 or q.size == 0 or dq.shape != q.shape \
                or not (bool(np.all(np.isfinite(q))) and bool(np.all(np.isfinite(dq)))):
            return None
        return st

    def _usable_reference(self, arm, now: float, st) -> Optional[TrajFrame]:
        """可续接/沿用的参考：未作废、采样有效，且实时状态取不到或实测状态仍在参考轨迹的容差内。

        容差判据：关节帧比 max|Δq| ≤ `_ref_dev_q_tol`；位姿帧比末端位置距离 ≤ `_ref_dev_x_tol`。
        """
        if not self._ref_live:
            return None
        try:
            fr = self.sample(now)
        except Exception:
            return None                                  # 尚未规划或采样抛错：没有可用参考
        if fr is None:
            return None
        if fr.q is not None:                             # 关节帧：比 q 偏差
            if not bool(np.all(np.isfinite(fr.q))):
                return None
            if st is not None:
                fq, q = np.asarray(fr.q, dtype=float), np.asarray(st.q, dtype=float)
                if not (fq.shape == q.shape and float(np.max(np.abs(fq - q))) <= self._ref_dev_q_tol):
                    return None
        elif fr.pose is None or not (bool(np.all(np.isfinite(fr.pose.position)))
                                     and bool(np.all(np.isfinite(fr.pose.orientation)))):
            return None
        elif st is not None:                             # 位姿帧：比 FK 末端位置距离
            try:
                d = float(np.linalg.norm(np.asarray(arm.solve_fkine(st.q).position, dtype=float)
                                         - np.asarray(fr.pose.position, dtype=float)))
            except Exception:
                return None                              # FK 抛错
            if d > self._ref_dev_x_tol:
                return None
        return fr

    def _reference_moving(self, now: float, fr) -> bool:
        """参考轨迹此刻是否仍在前进：比较传入的参考采样 `fr`（now 处）与 now+1ms 处的采样"""
        try:
            nxt = self.sample(now + 1e-3)
            a = fr.q if fr.q is not None else fr.pose.position
            b = nxt.q if nxt.q is not None else nxt.pose.position
            return not np.allclose(a, b, atol=1e-9)
        except Exception:
            return True                                  # 比较不了按仍在前进

    def _start_joint(self, arm, now: float) -> Optional[JointState]:
        """规划起点：① 运动未偏离参考轨迹时取参考轨迹的采样，② 否则取实时状态；取不到则告警并返回 None。"""
        st = self._read_state(arm)
        fr = self._usable_reference(arm, now, st)
        if fr is not None and fr.q is not None:          # ① 自参考续接
            q = np.asarray(fr.q, dtype=float)
            dq = np.zeros_like(q) if fr.dq is None else np.asarray(fr.dq, dtype=float)
            ddq = np.zeros_like(q) if fr.ddq is None else np.asarray(fr.ddq, dtype=float)
            if not self._reference_moving(now, fr):      # 参考已停住：速度、加速度按 0 续接
                dq = ddq = np.zeros_like(q)
            start = JointState(t=now, q=q.copy(), dq=dq.copy())
            start.ddq = ddq.copy()                       # 附加 ddq：起点加速度用
            return start
        if st is not None:                               # ② 实时状态（无 ddq，按 0 处理）
            return st
        logger.warning(_NO_START_WARN)                   # 两级都取不到：本次规划失败
        return None

    def _start_pose(self, arm, now: float) -> Optional[TrajFrame]:
        """规划起点：取法同 _start_joint，返回带 pose 与 twist 的 TrajFrame。"""
        st = self._read_state(arm)
        fr = self._usable_reference(arm, now, st)
        if fr is not None and fr.pose is not None:       # ① 自参考续接
            lin = ang = np.zeros(3)
            if self._reference_moving(now, fr) and fr.twist is not None:
                lin = np.asarray(fr.twist.linear, dtype=float)
                ang = np.asarray(fr.twist.angular, dtype=float)
            return TrajFrame(time=now,
                pose=Pose(position=np.asarray(fr.pose.position, dtype=float).copy(),
                          orientation=np.asarray(fr.pose.orientation, dtype=float).copy()),
                twist=Twist(linear=lin.copy(), angular=ang.copy()))
        if st is not None:                               # ② 实时状态：FK 取位姿、雅可比映射关节速度
            try:
                return _fk_frame(now, arm, st.q, st.dq)
            except Exception:
                pass                                     # 换算抛错：按实时状态不可用
        logger.warning(_NO_START_WARN)                   # 两级都取不到：本次规划失败
        return None

    def _hold_joint(self, arm):
        """空/无效目标的保持帧 `(q, dq, ddq=0, tau)`：取实时状态；取不到则告警并返回 None（本次规划失败）。"""
        st = self._read_state(arm)
        if st is not None:
            q = np.asarray(st.q, dtype=float)
            tau = getattr(st, "tau", None)
            tau = np.asarray(tau, dtype=float).copy() if tau is not None and np.size(tau) == q.size else None
            return (q.copy(), np.asarray(st.dq, dtype=float).copy(), np.zeros_like(q), tau)
        logger.warning(_NO_START_WARN)                   # 取不到实时状态：本次规划失败
        return None

    def _hold_pose(self, arm, now: float):
        """空/无效目标的保持帧 `(pose, twist)`：取实时状态的 FK 与 J·dq；取不到则告警并返回 None。"""
        st = self._read_state(arm)
        fr = None
        if st is not None:
            try:
                fr = _fk_frame(now, arm, st.q, st.dq)
            except Exception:
                fr = None                                # 换算抛错：按取不到
        if fr is not None:
            return (fr.pose, fr.twist)
        logger.warning(_NO_START_WARN)                   # 取不到实时状态：本次规划失败
        return None

    def _forget_reference(self) -> None:
        """作废已发布参考轨迹：此后规划成功一次后重新有效。

        运动管线停止、或本规划器被热切换换出后，由 `JoyArm` 调用设置。
        """
        self._ref_live = False
