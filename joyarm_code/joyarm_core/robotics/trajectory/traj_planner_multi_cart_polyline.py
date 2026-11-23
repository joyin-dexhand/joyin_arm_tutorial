"""MultiCartPolylineTrajPlanner —— 多路点位姿目标的位置折线 + 姿态球面插值规划

1. 目标帧有效性判断：target 各帧 `pose` 完整有限、`time` 有限、严格递增且首帧未过期。
2. 规划器的工作原理：起点位姿与速度取实时状态，与各路点位姿串成首尾相接的序列；每段位置走
   直线、姿态走 SLERP，时间律为三次——首段起点衔接实时速度投影，其余各段零端速、路点处先停
   再走；采样按绝对时间定位段、超全程保持末段末端位姿。
3. 无效与故障时保底：目标序列无效则维持当前状态，取不到状态时直接发布终点状态 home 末端位姿；
   其他非规划类意外情况则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.transforms import quat_conj, quat_mul, slerp
from ...utils.types import Pose, TrajFrame, Twist

__all__ = ["MultiCartPolylineTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_cart_polyline")

_EPS_OMEGA = 1e-9                                        # 两姿态视为相同的球心角下限（此时姿态恒定、角速度为 0）
_EPS_LEN2 = 1e-18                                        # 直线长度平方下限（此时位置恒定、线速度为 0）


def _attitude(quat0: np.ndarray, quat1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """一对端点姿态 → (用作终点的四元数, 转轴 ê, 球心角 Ω)：取负保最短弧；相同则 (quat1, 0, 0.0)。"""
    d = float(quat0 @ quat1)
    if d < 0.0:
        quat1, d = -quat1, -d                            # 双覆盖取负：保 Ω ≤ π/2 走最短弧
    omega = float(np.arccos(np.clip(d, -1.0, 1.0)))
    if omega < _EPS_OMEGA:
        return quat1, np.zeros(3), 0.0                   # 两姿态相同：恒定、角速度 0
    q_delta = quat_mul(quat1, quat_conj(quat0))          # 相对旋转 (cosΩ, sinΩ·ê)
    return quat1, q_delta[1:] / np.sin(omega), omega


def _frame_pose(fr: TrajFrame) -> Optional[Pose]:
    """提取单帧目标的位姿：pose 非空且 position/orientation 均有限 → 原 Pose 对象。"""
    if fr.pose is None:
        return None
    pos = np.asarray(fr.pose.position, dtype=float).reshape(-1)
    ori = np.asarray(fr.pose.orientation, dtype=float).reshape(-1)
    if pos.size != 3 or ori.size != 4:
        return None
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(ori))):
        return None
    return fr.pose


def _cubic_s(T: float, s0dot: float, s1dot: float) -> Tuple[float, float, float]:
    """s(τ) 的三次系数（s(0)=0、s(1)=1、端点速率 s0dot/s1dot，取 θ0=0、θ1=1）。"""
    return (T * s0dot, 3.0 - T * (2.0 * s0dot + s1dot), T * (s0dot + s1dot) - 2.0)


# 发布的折线轨迹（不可变约定：发布后禁止原地修改）：(t0, times, segs)；times (N,) 为路点绝对
# 时刻（times[0]=t0，作各段边界）；segs 为各段记录 (T, x0, dx, pos_c, quat0, quat1, omega, e_hat,
# rot_c)，pos_c/rot_c 为位置/姿态三次时间律系数（首段含起点投影速率，其余段零端速 (0, 3, −2)）
_CubicS = Tuple[float, float, float]                     # 三次时间律系数 (b1, b2, b3)
_Seg = Tuple[float, np.ndarray, np.ndarray, _CubicS, np.ndarray, np.ndarray,
             float, np.ndarray, _CubicS]
_Segment = Tuple[float, np.ndarray, Tuple[_Seg, ...]]

# 序列无效时维持当前状态的保持帧（发布后禁止原地修改）：(pose, twist)（经 fkine/get_jac 换算）
_Hold = Tuple[Pose, Twist]


class MultiCartPolylineTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：折线轨迹缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前折线轨迹（原子发布）
        self._hold: Optional[_Hold] = None               # 序列无效时维持当前状态的保持帧

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：实时末端位姿 + 各路点位姿 → 逐段直线 + SLERP（各配零端速三次时间律）。

        先做目标序列有效性判断；有效时起点位姿与速度取实时状态，与各路点串成首尾相接的序列，
        逐段直线 + SLERP 解析后原子发布。序列无效则维持当前状态，取不到状态时直接发布终点状态；
        非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点位姿/速度经实时状态换算）。
        :param target: 目标帧序列——各帧 `pose` 有效、`time` 为绝对到达时刻、有限且严格递增。
        :return: 正常规划、序列无效维持当前状态与取不到状态直发终点均返回 `True`；
            取不到机械臂状态则 warn 保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（序列无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        now = _time.time()
        fault = ""                                       # 首个无效原因（空 = 目标有效）
        if not targets:
            fault = "目标为空"
        poses: List = []
        tt: List[Optional[float]] = []
        for fr in targets:
            pose = _frame_pose(fr)
            if pose is None:
                fault = "存在 pose 为 None 或分量缺失/非有限的帧"
                break
            poses.append(pose)
            tt.append(fr.time)
        # time 缺失并入无效目标（hold 当前状态），不得静默选定各段时长
        if not fault and any(t is None for t in tt):
            fault = "存在 time 为 None 的帧（拼接规划需时间字段定各段时长）"
        if not fault:
            t_arr = np.asarray(tt, dtype=float)
            if not bool(np.all(np.isfinite(t_arr))):
                fault = "存在 time 非有限的帧"
            elif not bool(np.all(np.diff(t_arr) > 0.0)):
                fault = "帧 time 非严格递增"
            elif float(t_arr[0]) <= now:
                fault = "首帧到达时刻已过期（不晚于当前时刻）"
        if fault:
            # 序列无效：维持当前状态（hold 当前末端位姿与速度）
            logger.warning(
                "traj_planner_multi_cart_polyline.py - MultiCartPolylineTrajPlanner."
                f"plan：目标序列无效（{fault}），已维持当前状态（hold 当前末端位姿与速度）；"
                "请给定各帧 pose 与 time 有效的目标序列")
            st = arm.get_state_arm()
            if st is not None:
                qh = np.asarray(st.q, dtype=float).reshape(-1)
                v_all = np.asarray(arm.get_jac(qh), dtype=float) \
                    @ np.asarray(st.dq, dtype=float).reshape(-1)
                self._seg = None
                self._hold = (arm.solve_fkine(qh),
                              Twist(linear=v_all[:3].copy(), angular=v_all[3:].copy()))
                return True
            logger.warning(
                "traj_planner_multi_cart_polyline.py - MultiCartPolylineTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或离线试规划），取不到当前状态，"
                "已退回直接发布终点状态 home 末端位姿并返回 True")
            # 取不到状态：退回直接发布终点状态 home 末端位姿（不依赖实时状态，离线亦可通过）
            p_home = arm.solve_fkine(np.asarray(arm.home_arm, dtype=float).reshape(-1))
            x_home = np.asarray(p_home.position, dtype=float).reshape(-1).copy()
            quat_home = np.asarray(p_home.orientation, dtype=float).reshape(-1).copy()
            zeros3 = np.zeros(3)
            self._seg = (now, np.array([now, now]),
                         ((0.0, x_home, zeros3.copy(), (0.0, 3.0, -2.0), quat_home.copy(),
                           quat_home.copy(), 0.0, zeros3, (0.0, 3.0, -2.0)),))
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_multi_cart_polyline.py - MultiCartPolylineTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)

        # ============ 3. 实时末端速度与起点位姿 ============
        # 实时末端速度 (6,)：前 3 线 / 后 3 角（基座系）
        v_all = np.asarray(arm.get_jac(q0), dtype=float) @ dq0
        p0 = arm.solve_fkine(q0)
        xs = [np.asarray(p0.position, dtype=float).reshape(-1)]
        qs = [np.asarray(p0.orientation, dtype=float).reshape(-1)]
        qs[0] = qs[0] / np.linalg.norm(qs[0])            # 数值保险：起点四元数归一

        # ============ 4. 路点序列与时刻 ============
        for pose in poses:
            xs.append(np.asarray(pose.position, dtype=float).reshape(-1).copy())
            quat = np.asarray(pose.orientation, dtype=float).reshape(-1)
            qs.append(quat / np.linalg.norm(quat))       # 数值保险：路点四元数归一
        ts = np.concatenate(([now], t_arr))

        # ============ 5. 逐段直线 + SLERP 时间律 ============
        segs = []
        for k in range(len(xs) - 1):
            quat1, e_hat, omega = _attitude(qs[k], qs[k + 1])
            if k == 0:
                # 首段起点衔接实时速度投影：线速度投影直线方向、角速度投影转轴
                T1 = float(ts[1] - ts[0])
                dx1 = xs[1] - xs[0]
                len2 = float(dx1 @ dx1)                  # ‖Δx‖²（零长段取 0 速率）
                s0dot = 0.0 if len2 < _EPS_LEN2 else float(v_all[:3] @ dx1) / len2
                r0dot = 0.0 if omega < _EPS_OMEGA else float(v_all[3:] @ e_hat) / (2.0 * omega)
                pos_c = _cubic_s(T1, s0dot, 0.0)
                rot_c = _cubic_s(T1, r0dot, 0.0)
            else:
                pos_c = rot_c = (0.0, 3.0, -2.0)         # 其余段零端速
            segs.append((float(ts[k + 1] - ts[k]), xs[k].copy(), (xs[k + 1] - xs[k]).copy(),
                         pos_c, qs[k].copy(), quat1.copy(), omega, e_hat.copy(), rot_c))

        # ============ 6. 打包发布 ============
        self._seg = (now, ts.copy(), tuple(segs))
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段、段内求值，`u` 钳位 `[0, 1]`（超全程保持末段末端位姿）。

        searchsorted 定位段后按该段位置/姿态两条三次时间律求值；`T<=0.01` 直发该段终点与零速度。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose 为该段直线位置 + SLERP 姿态、twist 为线/角速度）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 序列无效后维持当前状态（hold）：返回保持帧（末端位姿与速度）
                pose, twist = self._hold
                return TrajFrame(time=float(t),
                                 pose=Pose(position=pose.position.copy(),
                                           orientation=pose.orientation.copy()),
                                 twist=Twist(linear=twist.linear.copy(),
                                             angular=twist.angular.copy()))
            raise RuntimeError(
                "traj_planner_multi_cart_polyline.py - MultiCartPolylineTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, segs = self._seg                      # 先读入局部变量再定位求值（t0 ≡ times[0]）
        t = float(t)
        # np.searchsorted(times, t)（side="left"）定位段：早于起点钳到首段 u=0、超出全程钳到
        # 末段 u=1；恰在路点时刻取其左段末端（路点处停稳，两侧位姿一致、速度均为 0）
        k = min(max(int(np.searchsorted(times, t, side="left")), 1), len(times) - 1) - 1
        T, x0, dx, pos_c, quat0, quat1, omega, e_hat, rot_c = segs[k]
        if T <= 0.01:
            # 退化段（Tk=0 恒定 home）或时长过短段：直发该段终点（x0+dx）与 quat1、零速度（避免小分母）
            return TrajFrame(time=t, pose=Pose(position=x0 + dx, orientation=quat1.copy()),
                             twist=Twist(linear=np.zeros(3), angular=np.zeros(3)))
        # 归一化 τ = (t−tk)/Tk ∈ [0, 1]
        u = min(max((t - float(times[k])) / T, 0.0), 1.0)
        b1, b2, b3 = pos_c
        s = b1 * u + b2 * u ** 2 + b3 * u ** 3
        sd = (b1 + 2.0 * b2 * u + 3.0 * b3 * u ** 2) / T
        if omega < _EPS_OMEGA:
            quat = quat0.copy()                          # 两姿态相同：恒定、角速度 0
            angular = np.zeros(3)
        else:
            r1, r2, r3 = rot_c
            s_r = r1 * u + r2 * u ** 2 + r3 * u ** 3
            s_r = min(max(s_r, -0.5), 1.5)               # 数值保险：插值参数外扩限幅（同 line_slerp）
            sd_r = (r1 + 2.0 * r2 * u + 3.0 * r3 * u ** 2) / T
            quat = slerp(quat0, quat1, s_r)              # slerp 返回已归一化单位四元数
            angular = 2.0 * omega * sd_r * e_hat
        return TrajFrame(
            time=t,
            pose=Pose(position=x0 + s * dx, orientation=quat),
            twist=Twist(linear=dx * sd, angular=angular),
        )
