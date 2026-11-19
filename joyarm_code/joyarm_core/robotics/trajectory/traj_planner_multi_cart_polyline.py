"""MultiCartPolylineTrajPlanner —— 多路点位姿目标的位置折线 + 姿态球面插值规划

1. 起点位姿取实时状态（`solve_fkine(q0)`）、起点速度经 `get_jac(q0)·dq0` 换算，
   与各路点位姿串成首尾相接的序列；
2. 每段位置走直线 x_e(s)=x_k+s·(x_{k+1}−x_k)、姿态走 SLERP（q·q'<0 时取负保最短弧；
   两姿态相同则恒定），时间律为三次 s(τ)：首段起点衔接实时速度（线速度投影直线方向、
   角速度投影首段转轴，4.2/4.3 节投影式，末速 0），其余各段零端速 s(τ)=3τ²−2τ³——
   路点与终点的速度全为 0（"先停再走"）；
3. 采样输出位姿与速度（线速度=(x_{k+1}−x_k)·ṡ、角速度=2Ω·ṡ·ê），不含关节参考；
   按绝对时间定位段、超全程保持末段末端位姿（零速度）；
4. 无效目标（空 / pose 缺失 / time 非严格递增含首帧过期）回退恒定 home 末端位姿。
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

_EPS_OMEGA = 1e-9        # 两姿态视为相同的球心角下限（此时姿态恒定、角速度为 0）
_EPS_LEN2 = 1e-18        # 直线长度平方下限（此时位置恒定、线速度为 0）


def _attitude(quat0: np.ndarray, quat1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """一对端点姿态 → (用作终点的四元数, 转轴 ê, 球心角 Ω)：取负保最短弧；相同则 (quat1, 0, 0.0)。"""
    d = float(quat0 @ quat1)
    if d < 0.0:
        quat1, d = -quat1, -d                         # 双覆盖取负：保 Ω ≤ π/2 走最短弧
    omega = float(np.arccos(np.clip(d, -1.0, 1.0)))
    if omega < _EPS_OMEGA:
        return quat1, np.zeros(3), 0.0                # 两姿态相同：恒定、角速度 0
    q_delta = quat_mul(quat1, quat_conj(quat0))       # 相对旋转 (cosΩ, sinΩ·ê)
    return quat1, q_delta[1:] / np.sin(omega), omega


# 发布的折线轨迹（不可变约定：发布后禁止原地修改）
# (t0, times, segs)：t0 为起点时刻；times (N,) 路点绝对时刻（times[0]=t0，作各段边界）；
# segs 为 tuple 化的各段记录 (T, x0, dx, pos_c, quat0, quat1, omega, e_hat, rot_c)——
# pos_c/rot_c 为位置/姿态路径的三次时间律系数 (b1, b2, b3)（s=b1u+b2u²+b3u³；首段含
# 起点投影速率、其余段零端速 (0, 3, −2)）；omega<eps 表示两姿态相同（恒定 quat0）
_CubicS = Tuple[float, float, float]                    # 三次时间律系数 (b1, b2, b3)
_Seg = Tuple[float, np.ndarray, np.ndarray, _CubicS, np.ndarray, np.ndarray,
             float, np.ndarray, _CubicS]
_Segment = Tuple[float, np.ndarray, Tuple[_Seg, ...]]


class MultiCartPolylineTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：折线轨迹缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前折线轨迹（原子发布）

    @staticmethod
    def _frame_pose(fr: TrajFrame):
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

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：实时末端位姿 + 各路点位姿 → 逐段直线 + SLERP（各配零端速三次时间律）。

        :param arm: 机械臂对象（起点位姿经 `solve_fkine(q0)`、起点速度经 `get_jac(q0)·dq0`，
            q0/dq0 读 `get_state_arm`）。
        :param target: 目标帧序列——各帧 `pose` 有效、`time` 为绝对到达时刻且严格递增。
        :return: 是否完成规划（无效目标回退恒定 home 末端位姿，亦返回 True）。
        :raises ValueError: 各帧 `pose` 均有效但任一帧 `time` 为 `None`。
        :raises RuntimeError: `arm.get_state_arm()` 返回 `None`，无法取规划起点。

        **实现**：路点位姿链 `[fkine(q0)] + 各帧位姿` 共 N 点、N−1 段，各段独立解析（线速度
            =(x_{k+1}−x_k)·ṡ、角速度=2Ω·ṡ·ê）；首段起点速率取实时速度投影（ṡ(0)=v·Δx/‖Δx‖²、
            ṙ(0)=ω·ê/2Ω，末速 0，4.2/4.3 节投影式），其余段零端速使各路点处停稳再走。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        fault = ""                                       # 首个无效原因（空 = 目标有效）
        poses: List = []
        tt: List[Optional[float]] = []
        if len(targets) == 0:
            fault = "目标为空"
        for fr in targets:
            pose = self._frame_pose(fr)
            if pose is None:
                fault = "存在 pose 为 None 或分量缺失/非有限的帧"
                break
            poses.append(pose)
            tt.append(fr.time)
        if not fault and any(t is None for t in tt):
            # pose 全有效但 time 缺失：属使用错误（门面封装的 t 必填校验被绕过、手写帧漏填）
            # ——显性报错，不得静默选定各段时长
            raise ValueError(
                "traj_planner_multi_cart_polyline.py - MultiCartPolylineTrajPlanner."
                "plan：目标帧 time=None（拼接规划需时间字段定各段时长；"
                "请经封装接口设置或补全 TrajFrame.time）")
        now = _time.time()
        if not fault:
            t_arr = np.asarray(tt, dtype=float)
            if not bool(np.all(np.diff(t_arr) > 0.0)):
                fault = "帧 time 非严格递增"
            elif float(t_arr[0]) <= now:
                fault = "首帧到达时刻已过期（不晚于当前时刻）"
        if fault:
            logger.warning(
                "traj_planner_multi_cart_polyline.py - MultiCartPolylineTrajPlanner."
                f"plan：目标无效（{fault}），已回退恒定 home 末端位姿；"
                "请给定各帧 pose 有效、time 严格递增且首帧未过期的目标序列")
            # 无效目标：恒定保持 home 的末端位姿（不依赖实时状态——空目标试规划离线亦可通过）
            p_home = arm.solve_fkine(np.asarray(arm.home_arm, dtype=float).reshape(-1))
            x_home = np.asarray(p_home.position, dtype=float).reshape(-1).copy()
            q_home = np.asarray(p_home.orientation, dtype=float).reshape(-1).copy()
            zeros3 = np.zeros(3)
            self._seg = (now, np.array([now, now]),
                         ((0.0, x_home, zeros3.copy(), (0.0, 3.0, -2.0), q_home.copy(),
                           q_home.copy(), 0.0, zeros3, (0.0, 3.0, -2.0)),))
            return True
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_multi_cart_polyline.py - MultiCartPolylineTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        v_all = np.asarray(arm.get_jac(q0), dtype=float) @ dq0   # 实时末端速度（前 3 线/后 3 角）
        p0 = arm.solve_fkine(q0)
        xs = [np.asarray(p0.position, dtype=float).reshape(-1)]
        qs = [np.asarray(p0.orientation, dtype=float).reshape(-1)]
        qs[0] = qs[0] / np.linalg.norm(qs[0])            # 数值保险：起点四元数归一
        for pose in poses:
            xs.append(np.asarray(pose.position, dtype=float).reshape(-1).copy())
            quat = np.asarray(pose.orientation, dtype=float).reshape(-1)
            qs.append(quat / np.linalg.norm(quat))       # 数值保险：路点四元数归一
        ts = np.concatenate(([now], t_arr))              # 路点绝对时刻 (N,)：ts[0]=t0
        segs = []
        for k in range(len(xs) - 1):
            quat1, e_hat, omega = _attitude(qs[k], qs[k + 1])
            if k == 0:
                # 首段起点衔接实时速度（4.2/4.3 投影式）：线速度投影直线方向、角速度投影转轴
                T1 = float(ts[1] - ts[0])
                dx1 = xs[1] - xs[0]
                len2 = float(dx1 @ dx1)                  # ‖Δx‖²（零长段取 0 速率）
                s0dot = 0.0 if len2 < _EPS_LEN2 else float(v_all[:3] @ dx1) / len2
                r0dot = 0.0 if omega < _EPS_OMEGA else float(v_all[3:] @ e_hat) / (2.0 * omega)
                pos_c = (T1 * s0dot, 3.0 - 2.0 * T1 * s0dot, T1 * s0dot - 2.0)
                rot_c = (T1 * r0dot, 3.0 - 2.0 * T1 * r0dot, T1 * r0dot - 2.0)
            else:
                pos_c = rot_c = (0.0, 3.0, -2.0)         # 其余段零端速 s(τ)=3τ²−2τ³
            segs.append((float(ts[k + 1] - ts[k]), xs[k].copy(), (xs[k + 1] - xs[k]).copy(),
                         pos_c, qs[k].copy(), quat1.copy(), omega, e_hat.copy(), rot_c))
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, ts.copy(), tuple(segs))
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段、段内求值，`u` 钳位 `[0, 1]`（超全程保持末段末端位姿）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（pose 为该段直线位置 + SLERP 姿态、twist 为线/角速度）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_multi_cart_polyline.py - MultiCartPolylineTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, segs = self._seg                      # 先读入局部变量再定位求值（t0 ≡ times[0]）
        t = float(t)
        # np.searchsorted(times, t)（side="left"）定位段：早于起点钳到首段 u=0、超出全程钳到
        # 末段 u=1；恰在路点时刻取其左段末端（路点处停稳，两侧位姿一致、速度均为 0）
        k = min(max(int(np.searchsorted(times, t, side="left")), 1), len(times) - 1) - 1
        T, x0, dx, pos_c, quat0, quat1, omega, e_hat, rot_c = segs[k]
        T_safe = T if T > 0.0 else 1.0                    # 恒定段 T=0：速率按 0 输出
        u = min(max((t - float(times[k])) / T_safe, 0.0), 1.0)   # 归一化 τ = (t−tk)/Tk ∈ [0, 1]
        b1, b2, b3 = pos_c                               # 位置时间律系数（首段含起点投影）
        s = b1 * u + b2 * u ** 2 + b3 * u ** 3
        sd = (b1 + 2.0 * b2 * u + 3.0 * b3 * u ** 2) / T_safe
        if omega < _EPS_OMEGA:
            quat = quat0.copy()                          # 两姿态相同：恒定、角速度 0
            angular = np.zeros(3)
        else:
            r1, r2, r3 = rot_c                           # 姿态时间律系数
            s_r = r1 * u + r2 * u ** 2 + r3 * u ** 3
            s_r = min(max(s_r, -0.5), 1.5)               # 数值保险（同 line_slerp）
            sd_r = (r1 + 2.0 * r2 * u + 3.0 * r3 * u ** 2) / T_safe
            quat = slerp(quat0, quat1, s_r)              # slerp 返回已归一化单位四元数
            angular = 2.0 * omega * sd_r * e_hat
        return TrajFrame(
            time=t,
            pose=Pose(position=x0 + s * dx, orientation=quat),
            twist=Twist(linear=dx * sd, angular=angular),
        )
