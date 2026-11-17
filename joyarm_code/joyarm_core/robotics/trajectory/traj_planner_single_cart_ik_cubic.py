"""SingleCartIkCubicTrajPlanner —— 到单点位姿目标的"位姿 IK + 关节三次"规划

1. 目标帧位姿经逆运动学换算为目标关节角（q0 取实时关节角，即"最近解"口径）；
2. 关节空间三次多项式（2.1 系数式）：起点 (q0, dq0) 取实时状态，终点 (q1, dq1)（dq 缺省取 0）；
3. 逆解不存在（success=False）视为规划失败（返回 False，不发布新段）；
4. 采样输出关节三要素 + 末端参考（恒为目标位姿定值，不含速度参考）。
无效目标（多帧 / pose 缺失 / None / 空列表）回退恒定 q_home；目标已过期直接恒定发布 IK 解。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["SingleCartIkCubicTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_single_cart_ik_cubic")

# 发布的三次段（不可变约定：发布后禁止原地修改）
# (t0, T, c0, c1, c2, c3, position, orientation)，c* 为 (n,) 系数、位姿两分量为定值
_Segment = Tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                 np.ndarray, np.ndarray]


class SingleCartIkCubicTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：三次段缓存与多帧告警去重标志置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None    # 当前三次段（原子发布）
        self._multi_warned: bool = False        # 多帧告警去重（单帧/空目标规划后复位）

    @staticmethod
    def _target_pose(targets: List[TrajFrame]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """提取单帧目标的位姿分量：pose 非空且 position/orientation 均有限 → (position, orientation)。"""
        if len(targets) != 1 or targets[0].pose is None:
            return None
        pos = np.asarray(targets[0].pose.position, dtype=float).reshape(-1)
        ori = np.asarray(targets[0].pose.orientation, dtype=float).reshape(-1)
        if pos.size != 3 or ori.size != 4:
            return None
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(ori))):
            return None
        return pos, ori

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：单帧位姿目标 → IK（q0=实时关节角）→ 关节空间三次多项式。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq；IK 走 `arm.solve_ikine`）。
        :param target: 目标帧，单点或序列——仅取单帧的 `pose`（位姿目标）与 `dq`（终点速度，缺省 0）。
        :return: 是否完成规划（逆解不存在返回 False；无效目标回退恒定 q_home 亦返回 True）。
        :raises ValueError: pose 有效但目标帧 `time` 为 None。
        :raises RuntimeError: `get_state_arm()` 返回 None，无法取规划起点。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        q_home = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        pose = self._target_pose(targets)
        if len(targets) > 1:
            if not self._multi_warned:
                logger.warning(
                    "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan：目标帧数 "
                    f"{len(targets)} > 1，不支持多帧（仅支持单帧且 pose 有效），"
                    "已回退恒定 q_home；请每次只写一帧目标")
                self._multi_warned = True
        else:
            self._multi_warned = False      # 单帧/空目标规划后复位告警去重
        now = _time.time()
        if pose is None:
            # 无效目标：零系数退化段 = 恒定保持 q_home（同域内无效口径）
            zeros = np.zeros_like(q_home)
            self._seg = (now, 0.0, q_home.copy(), zeros, zeros, zeros,
                         np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
            return True
        if targets[0].time is None:
            # pose 有效但 time 缺失：属使用错误（绕过封装手写 TrajFrame 漏填）——显性报错
            raise ValueError(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner."
                "plan：目标帧 time=None（需时间字段定 T；"
                "请补全 TrajFrame.time）")
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        res = arm.solve_ikine(targets[0].pose, q0=q0)
        if not res.success:
            # 逆解不存在：视为规划失败，不发布新段（保留上次轨迹）
            logger.warning(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner.plan："
                f"目标位姿逆解不存在（残差 {res.err:.3g}），本次规划失败")
            return False
        q1 = np.asarray(res.q, dtype=float).reshape(-1)
        pos, ori = pose
        if float(targets[0].time) <= now:
            # 目标已过期：不规划多项式，直接发布 IK 解为恒定段（维持终点状态）
            zeros = np.zeros_like(q_home)
            self._seg = (now, 0.0, q1.copy(), zeros, zeros, zeros, pos.copy(), ori.copy())
            return True
        dq1 = np.zeros_like(q1) if targets[0].dq is None \
            else np.asarray(targets[0].dq, dtype=float).reshape(-1)
        T = float(targets[0].time) - now                 # 已过期分支已拦截，此处 T > 0
        delta = q1 - q0
        c2 = (3.0 * delta - (2.0 * dq0 + dq1) * T) / T ** 2
        c3 = (-2.0 * delta + (dq0 + dq1) * T) / T ** 3
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, T, q0.copy(), dq0.copy(), c2, c3, pos.copy(), ori.copy())
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间求值，`τ` 钳位 `[0, T]`（超末端保持末端状态）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为多项式及其导数；pose 恒为目标位姿定值）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_single_cart_ik_cubic.py - SingleCartIkCubicTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, T, c0, c1, c2, c3, pos, ori = self._seg
        tau = min(max(float(t) - t0, 0.0), T)
        from ...utils.types import Pose
        return TrajFrame(
            time=float(t),
            pose=Pose(position=pos.copy(), orientation=ori.copy()),
            q=c0 + c1 * tau + c2 * tau ** 2 + c3 * tau ** 3,
            dq=c1 + 2.0 * c2 * tau + 3.0 * c3 * tau ** 2,
            ddq=2.0 * c2 + 6.0 * c3 * tau,
        )
