"""MultiCartIkHeuristicTrajPlanner —— 多路点位姿目标的"位姿 IK + 速度启发式拼接"规划

1. 目标帧有效性判断：target 各帧 `pose` 完整有限、`time` 有限、严格递增且首帧未过期。
2. 规划器的工作原理：各路点位姿经 IK 换算成关节路点（种子取上一个路点的解），与实时
   (q0, dq0) 组成路点链，逐段三次式拼接：中间路点速度启发式定值、拼接 C¹、路点精确经过、
   终点速度取末帧 dq（缺省 0）；采样输出关节三要素，按绝对时间定位段、超全程保持末段末端状态。
3. 无效与故障时保底：目标序列无效则维持当前状态，取不到状态时直接发布终点状态 home_arm；
   逆解不存在的路点剔除并跳过；全部不可达则维持当前状态；其他非规划类意外情况则 warn
   保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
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


# 发布的拼接轨迹（不可变约定：发布后禁止原地修改）
# (t0, times, coeffs)：t0 为起点时刻；times (N,) 路点绝对时刻（times[0]=t0，作各段边界）；
# coeffs 为 tuple 化的 (N−1, n, 4) 各段三次系数（行 k = 段 k 的 a0/a1/a2/a3，自变量 τ=(t−tk)/Tk）
_Segment = Tuple[float, np.ndarray, Tuple[np.ndarray, ...]]

# 序列无效时维持当前状态的保持帧（发布后禁止原地修改）：(q, dq, ddq, tau)（ddq 取 0）
_Hold = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


class MultiCartIkHeuristicTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：拼接轨迹缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前拼接轨迹（原子发布）
        self._hold: Optional[_Hold] = None               # 序列无效时维持当前状态的保持帧

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：各路点位姿先 IK 成关节路点（无解剔除并跳过），再速度启发式三次拼接。

        先做目标序列有效性判断；有效时逐路点 IK 成关节路点，与实时状态组成路点链，
        速度启发式逐段三次拼接后原子发布。序列无效则维持当前状态，取不到状态时直接发布终点状态；
        全部路点不可达则维持当前状态；非规划类意外情况则 warn 保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点读实时状态、IK 走 `solve_ikine`）。
        :param target: 目标帧序列——各帧 `pose` 有效、`time` 为绝对到达时刻、有限且严格递增；
            末帧 `dq` 为终点速度，缺省 0。
        :return: 正常规划、序列无效维持当前状态、取不到状态直发终点与全部路点不可达 hold
            均返回 `True`；取不到机械臂状态则 warn 保留上次轨迹并返回 `False`。
        """
        # ============ 1. 目标有效性判断（序列无效 hold 当前状态） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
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
            # 序列无效：维持当前状态（hold 当前 q/dq，ddq 取 0）
            logger.warning(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
                f"plan：目标序列无效（{fault}），已维持当前状态（hold 当前 q/dq）；"
                "请给定各帧 pose 与 time 有效的目标序列")
            st = arm.get_state_arm()
            if st is not None:
                qh = np.asarray(st.q, dtype=float).reshape(-1)
                tau_raw = getattr(st, "tau", None)       # 真机 JointState 无 tau/缺省 zeros(0) 时取 None
                tau_h = None if tau_raw is None or np.size(tau_raw) != qh.size \
                    else np.asarray(tau_raw, dtype=float).reshape(-1)
                self._seg = None
                self._hold = (qh.copy(), np.asarray(st.dq, dtype=float).reshape(-1).copy(),
                              np.zeros_like(qh), tau_h)
                return True
            logger.warning(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或离线试规划），取不到当前状态，"
                "已退回直接发布终点状态 home_arm 并返回 True")
            # 取不到状态：退回直接发布终点状态 home_arm
            deg = np.zeros((1, home_arm.size, 4))
            deg[0, :, 0] = home_arm
            self._seg = (now, np.array([now, now]), (deg[0],))
            return True

        # ============ 2. 取机械臂当前状态 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)

        # ============ 3. 逐路点 IK（无解剔除并跳过） ============
        # 逐路点 IK：种子取上一个路点的解（距上个路点最近解）；无解路点剔除并跳过，
        # 到达时刻一并跳过，剩余时刻仍严格递增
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
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
                f"plan：全部 {len(poses)} 个路点逆解不存在，已回退维持当前状态（hold 当前 q/dq）")
            self._seg = None
            self._hold = (q0.copy(), dq0.copy(), np.zeros_like(q0), tau_h)
            return True

        # ============ 4. 路点链与中间速度启发式 ============
        dq_end = np.zeros_like(home_arm) if targets[last_alive].dq is None \
            else np.asarray(targets[last_alive].dq, dtype=float).reshape(-1)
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

        searchsorted 定位段后取该段系数向量化求 q/dq/ddq；`Tk<=0.01` 直发该段终点位置、dq/ddq 取 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为该段三次多项式及其一、二阶导数；不含末端参考）。
        """
        if self._seg is None:
            if self._hold is not None:
                # 序列无效后维持当前状态（hold）：返回保持帧（ddq 取 0）
                q, dq, ddq, tau = self._hold
                return TrajFrame(time=float(t), q=q.copy(), dq=dq.copy(), ddq=ddq.copy(),
                                 tau=None if tau is None else np.asarray(tau).copy())
            raise RuntimeError(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, coeffs = self._seg                    # 先读入局部变量再定位求值（t0 ≡ times[0]）
        t = float(t)
        # np.searchsorted(times, t)（side="left"）定位段：早于起点钳到首段 0、超出全程钳到
        # 末段 Tk；恰在路点时刻取其左段末端（拼接 C¹，两侧 q/dq 一致）
        k = min(max(int(np.searchsorted(times, t, side="left")), 1), len(times) - 1) - 1
        c = coeffs[k]
        Tk = float(times[k + 1] - times[k])
        if Tk <= 0.01:
            # 退化段（Tk=0 恒定 home/全不可达保 q0）或时长过短段：直发该段终点（系数和），避免小分母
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
