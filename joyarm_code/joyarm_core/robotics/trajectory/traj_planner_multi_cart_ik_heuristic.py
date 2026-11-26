"""MultiCartIkHeuristicTrajPlanner —— 到多路点笛卡尔目标的位姿逆解速度启发式三次拼接规划

1. 目标帧有效性判断：target 须为非空帧序列，各帧 `pose` 完整有限、`time` 有限、严格递增；已过期路点自动跳过。
2. `_plan`工作原理：各路点位姿经 IK 换算成关节路点（种子取上一个路点的解），与起点 (q0, dq0) 组成路点链，中间路点速度启发式定值、逐段三次拼接（拼接 C¹、路点精确经过），终点速度取末帧 dq（缺省 0）。
3. 无效与故障时保底：目标序列无效或全部不可达则维持当前状态；全部路点已过期时直接发布终点状态。
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import Pose, TrajFrame

__all__ = ["MultiCartIkHeuristicTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_cart_ik_heuristic")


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


# 规划的拼接轨迹（发布后禁止原地修改）
# (t0, times, coeffs)：t0 为起点时刻；times (N,) 路点绝对时刻（times[0]=t0，作各段边界）；
# coeffs 为 tuple 化的 (N−1, n, 4) 各段三次系数（行 k = 段 k 的 a0/a1/a2/a3，自变量 τ=(t−tk)/Tk）
_Segment = Tuple[float, np.ndarray, Tuple[np.ndarray, ...]]

# 序列无效/全部不可达时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class MultiCartIkHeuristicTrajPlanner(TrajPlanner):

    def __init__(self):
        """初始化本类缓存。"""
        super().__init__()
        self._seg: Optional[_Segment] = None             # 当前拼接轨迹
        self._hold: Optional[_Hold] = None               # 序列无效/全部不可达时的保持帧

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：各路点位姿先 IK 成关节路点（无解剔除并跳过），再速度启发式三次拼接，由基类 `plan` 调用。

        目标序列有效时逐路点 IK（种子取上一个路点的解）与规划起点组成路点链，中间路点速度启发式定值、逐段三次拼接；
        序列无效与全部不可达均维持当前状态（经基类 `_hold_joint` 取），已过期路点跳过（全部过期则直发终点）。

        :param arm: 机械臂对象。
        :param target: 目标帧序列——各帧 `pose` 有效、`time` 为绝对到达时刻且严格递增；末帧 `dq` 为终点速度，缺省 0。
        :param now: 本拍统一时刻（绝对 Unix 秒）。
        :return: 正常规划、序列无效/全部不可达维持当前状态与全部路点过期直发终点时均返回 `True`；
                取不到起点/保持帧则本次规划失败，保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（序列无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        fault = ""                                       # 无效的原因
        if not targets:
            fault = "目标为空"
        poses: List = []
        tt: List[Optional[float]] = []
        for fr in targets:
            pose = _frame_pose(fr)
            if pose is None:
                fault = "存在 pose 为 None 或分量缺失/非有限的帧"
                break
            if fr.dq is not None:
                # dq 可选给出；任一帧都可能成为终点帧（无解路点被剔除），逐帧校验
                dqv = np.asarray(fr.dq, dtype=float).reshape(-1)
                if dqv.size != home_arm.size:
                    fault = f"存在 dq 维度 {dqv.size} 与 home_arm 维度 {home_arm.size} 不符的帧"
                    break
                if not bool(np.all(np.isfinite(dqv))):
                    fault = "存在 dq 含非有限值（NaN/inf）的帧"
                    break
            poses.append(pose)
            tt.append(fr.time)
        # time 无效
        if not fault and any(t is None for t in tt):
            fault = "存在 time 为 None 的帧（拼接规划需时间字段定各段时长）"
        if not fault:
            t_arr = np.asarray(tt, dtype=float)
            if not bool(np.all(np.isfinite(t_arr))):
                fault = "存在 time 非有限的帧"
            elif not bool(np.all(np.diff(t_arr) > 0.0)):
                fault = "帧 time 非严格递增"
        if fault:
            # 序列无效：维持当前状态（hold 当前 q/dq）——取实时状态
            hold = self._hold_joint(arm)                 # 取不到实时状态返回 None
            if hold is None:
                return False
            logger.warning(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner.plan："
                f"目标序列无效（{fault}），已维持当前状态（hold 当前 q/dq）；请给定 time 严格递增的有效目标序列")
            self._hold = hold                            # 保持帧：q/dq 取实时状态
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True

        # 已过期路点跳过（居首连续）：逆解依赖规划起点，切片与全部过期直发终点放到步骤 3
        k0 = int(np.searchsorted(t_arr, now + self._expired_tol, side="right"))
        if 0 < k0 < len(poses):
            logger.info(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner.plan："
                f"跳过 {k0} 个已过期路点（time 不晚于当前时刻 + {self._expired_tol:g} s），按剩余 {len(poses) - k0} 个路点规划")

        # ============ 2. 取规划起点 ============
        st = self._start_joint(arm, now)
        if st is None:
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)

        # ============ 3. 逐路点 IK（无解剔除并跳过） ============
        # 种子取上一个路点的解（距上个路点最近解）；无解路点剔除并跳过，到达时刻一并跳过
        if k0 == len(targets):
            poses, tt = poses[-1:], tt[-1:]              # 全部过期：只对末帧位姿求逆解（直接发布终点状态）
        else:
            poses, tt = poses[k0:], tt[k0:]
        tq: List[np.ndarray] = [q0]
        tt_ok: List[float] = [now]
        last_alive = -1                                  # 存活的末个原始帧序（0 基，-1 = 无）
        for k, (pose, t) in enumerate(zip(poses, tt)):
            res = arm.solve_ikine(pose, q0=tq[-1])
            if not res.success:
                continue                                 # 该路点不可达：剔除并跳过
            tq.append(np.asarray(res.q, dtype=float).reshape(-1))
            tt_ok.append(float(t))
            last_alive = k
        if last_alive < 0:
            tau_raw = getattr(st, "tau", None)           # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
            tau_h = None if tau_raw is None or np.size(tau_raw) != q0.size \
                else np.asarray(tau_raw, dtype=float).reshape(-1)
            logger.warning(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner.plan："
                f"全部 {len(poses)} 个路点逆解不存在，已回退维持当前状态（hold 当前 q/dq）")
            self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
            self._seg = None                             # 先存保持帧、再清旧轨迹
            return True
        if k0 == len(targets):
            # 全部路点已过期：直接发布终点状态（末帧位姿的逆解）
            a_end = np.zeros((home_arm.size, 4))
            a_end[:, 0] = tq[1]
            self._seg = (now, np.array([now, now]), (a_end,))
            return True

        # ============ 4. 路点链与中间速度启发式 ============
        dq_end = np.zeros_like(home_arm) if targets[k0 + last_alive].dq is None \
            else np.asarray(targets[k0 + last_alive].dq, dtype=float).reshape(-1)
        qs = np.stack(tq)
        ts = np.asarray(tt_ok, dtype=float)
        Ts = np.diff(ts)
        # 中间路点速度（k=1..N−2，逐关节向量化）：d1/d2 为左/右段位移、T1/T2 为其时长；
        # d1·d2≤0（反号或任一为零）时置 0——双负位移乘积为正、公式符号自动正确，仅以乘积正负作掩码
        d1 = qs[1:-1] - qs[:-2]                          # 左段位移 (N−2, n)
        d2 = qs[2:] - qs[1:-1]                           # 右段位移 (N−2, n)
        prod = d1 * d2
        v_mid = np.divide(2.0 * prod, (d1 + d2) * (Ts[:-1] + Ts[1:])[:, None],
                          out=np.zeros_like(prod), where=prod > 0.0)
        dqw = np.vstack((dq0, v_mid, dq_end))

        # ============ 5. 逐段三次系数 ============
        T = Ts[:, None]                                  # 各段时长 (N−1, 1)（广播至 n 关节）
        delta = qs[1:] - qs[:-1]                         # 各段位移 (N−1, n)
        c0 = qs[:-1]                                     # 起端位置 (N−1, n)
        c1 = dqw[:-1] * T
        c2 = 3.0 * delta - (2.0 * dqw[:-1] + dqw[1:]) * T
        c3 = -2.0 * delta + (dqw[:-1] + dqw[1:]) * T
        coeffs = np.stack((c0, c1, c2, c3), -1)          # 全段系数 (N−1, n, 4)

        # ============ 6. 打包发布 ============
        self._seg = (now, ts.copy(), tuple(coeffs))
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段、段内求值，归一化 `τ=(t−tk)/Tk` 钳位 `[0, 1]`（超全程保持末段末端状态）。

        searchsorted 定位段后取该段系数向量化求 q/dq/ddq；`Tk≤_expired_tol` 直发该段终点位置、dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为该段三次多项式及其一、二阶导数；不含末端参考）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 序列无效/全部不可达后返回保持帧（ddq 取 0）
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError("traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner.sample：尚未规划（先经 plan 规划）")
        t0, times, coeffs = self._seg                    # 先读入局部变量再定位求值（t0 ≡ times[0]）
        t = float(t)
        # np.searchsorted(times, t)（side="left"）定位段：早于起点钳到首段 0、超出全程钳到
        # 末段 Tk；恰在路点时刻取其左段末端（拼接 C¹，两侧 q/dq 一致）
        k = min(max(int(np.searchsorted(times, t, side="left")), 1), len(times) - 1) - 1
        c = coeffs[k]
        Tk = float(times[k + 1] - times[k])
        if Tk <= self._expired_tol:
            # Tk=0 恒定段或时长过短段：直发该段终点，避免小分母
            return TrajFrame(time=t, q=c[:, 0] + c[:, 1] + c[:, 2] + c[:, 3],
                             dq=np.zeros_like(c[:, 0]), ddq=np.zeros_like(c[:, 0]))
        # 归一化时间 τ=(t−tk)/Tk ∈ [0, 1]
        tau = min(max(t - float(times[k]), 0.0), Tk) / Tk
        return TrajFrame(
            time=t,
            q=c[:, 0] + c[:, 1] * tau + c[:, 2] * tau ** 2 + c[:, 3] * tau ** 3,
            dq=(c[:, 1] + 2.0 * c[:, 2] * tau + 3.0 * c[:, 3] * tau ** 2) / Tk,
            ddq=(2.0 * c[:, 2] + 6.0 * c[:, 3] * tau) / Tk ** 2,
        )
