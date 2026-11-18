"""MultiCartIkHeuristicTrajPlanner —— 多路点位姿目标的"位姿 IK + 速度启发式拼接"规划

1. 各路点位姿经逆运动学换算成关节路点（q0 取上一个路点的解，即"距上个路点最近解"口径；
   逆解不存在的路点剔除并跳过，其余路点继续拼接），与当前 (q0, dq0) 组成关节路点链；
2. 拼接复用 3.1 方法：中间路点速度启发式定值（左右段位移反号或任一为零时置 0）、逐段
   物理时间三次式解析解，拼接 C¹、路点精确经过；采样按 np.searchsorted 定位段、
   超全程保持末段末端状态；
3. 采样输出关节三要素，不含末端参考；终点速度取末帧 dq（缺省 0）。
无效目标（空 / pose 缺失 / time 非严格递增含首帧过期）回退恒定 q_home；
剔除后路点数不足（全部不可达）视为规划失败（返回 False，不发布新段）。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["MultiCartIkHeuristicTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_cart_ik_heuristic")

# 发布的拼接轨迹（不可变约定：发布后禁止原地修改）
# (t0, times, coeffs)：t0 为起点时刻；times (N,) 路点绝对时刻（times[0]=t0，作各段边界）；
# coeffs 为 tuple 化的 (N−1, n, 4) 各段三次系数（行 k = 段 k 的 c0/c1/c2/c3，τ= 段内秒）
_Segment = Tuple[float, np.ndarray, Tuple[np.ndarray, ...]]


class MultiCartIkHeuristicTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：拼接轨迹缓存与无效目标告警去重标志置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Segment] = None             # 当前拼接轨迹（原子发布）
        self._invalid_warned: bool = False               # 无效目标告警去重（有效规划后复位）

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
        """规划：各路点位姿先 IK 成关节路点（无解剔除并跳过），再速度启发式三次拼接。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq，IK 走 `arm.solve_ikine`）。
        :param target: 目标帧序列——各帧 `pose` 有效、`time` 为绝对到达时刻且严格递增；
            末帧 `dq` 为终点速度（缺省取 0）。
        :return: 是否完成规划（无效目标回退恒定 q_home 亦返回 `True`；全部路点不可达返回 `False`）。
        :raises ValueError: 各帧 `pose` 均有效但任一帧 `time` 为 `None`。
        :raises RuntimeError: `arm.get_state_arm()` 返回 `None`，无法取规划起点。

        **实现**：路点链 `[θ0] + IK 后各存活帧` 共 N 点、N−1 段（逆解不存在的帧剔除，其到达
            时刻一并跳过、剩余仍严格递增）；中间路点 k（k=1..N−2）速度取
            `θ̇k=2·d1·d2/((d1+d2)·(T1+T2))`（d1·d2≤0 时置 0），每段物理时间三次式
            `c0=θs`、`c1=θ̇s`、`c2=(3Δθ−(2θ̇s+θ̇e)T)/T²`、`c3=(−2Δθ+(θ̇s+θ̇e)T)/T³`
            （同 3.1 节方法），全段系数一次性原子发布。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        q_home = np.asarray(arm.home_arm, dtype=float).reshape(-1)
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
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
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
            if not self._invalid_warned:
                logger.warning(
                    "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
                    f"plan：目标无效（{fault}），已回退恒定 q_home；"
                    "请给定各帧 pose 有效、time 严格递增且首帧未过期的目标序列")
                self._invalid_warned = True
            # 无效目标：零系数退化段 = 恒定保持 q_home（同域内无效口径）
            deg = np.zeros((1, q_home.size, 4))
            deg[0, :, 0] = q_home
            self._seg = (now, np.array([now, now]), (deg[0],))
            return True
        self._invalid_warned = False                     # 有效规划后复位告警去重
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        # 逐路点 IK：种子取上一个路点的解（"距上个路点最近解"口径）；逆解不存在的路点
        # 剔除并跳过——其到达时刻一并跳过，剩余时刻仍严格递增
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
            # 全部路点不可达：视为规划失败，不发布新段（保留上次轨迹；同 ik_cubic 口径）
            return False
        dq_end = np.zeros_like(q_home) if targets[last_alive].dq is None \
            else np.asarray(targets[last_alive].dq, dtype=float).reshape(-1)
        qs = np.stack(tq)                                # 路点链 (N, n)：θ0 + 各存活帧 IK 解
        ts = np.asarray(tt_ok, dtype=float)              # 路点绝对时刻 (N,)：ts[0]=t0
        Ts = np.diff(ts)                                 # 各段时长 (N−1,)，均 > 0
        # 中间路点速度（k=1..N−2，逐关节向量化）：d1/d2 为左/右段位移、T1/T2 为其时长；
        # d1·d2≤0（反号或任一为零）时置 0——双负位移乘积为正、公式符号自动正确，仅以乘积正负作掩码
        d1 = qs[1:-1] - qs[:-2]                          # 左段位移 (N−2, n)
        d2 = qs[2:] - qs[1:-1]                           # 右段位移 (N−2, n)
        prod = d1 * d2                                   # 掩码判据（>0 才用启发式）
        v_mid = np.divide(2.0 * prod, (d1 + d2) * (Ts[:-1] + Ts[1:])[:, None],
                          out=np.zeros_like(prod), where=prod > 0.0)
        dqw = np.vstack((dq0, v_mid, dq_end))            # 路点速度 (N, n)：起点/中间/终点
        # 每段物理时间三次式（τ= 段内秒，与单点三次同式）：
        # c0=θs、c1=θ̇s、c2=(3Δθ−(2θ̇s+θ̇e)T)/T²、c3=(−2Δθ+(θ̇s+θ̇e)T)/T³
        T = Ts[:, None]                                  # 各段时长 (N−1, 1)（广播至 n 关节）
        delta = qs[1:] - qs[:-1]                         # 各段位移 (N−1, n)
        c0 = qs[:-1]                                     # 起端位置 (N−1, n)
        c1 = dqw[:-1]                                    # 起端速度 (N−1, n)
        c2 = (3.0 * delta - (2.0 * dqw[:-1] + dqw[1:]) * T) / T ** 2
        c3 = (-2.0 * delta + (dqw[:-1] + dqw[1:]) * T) / T ** 3
        coeffs = np.stack((c0, c1, c2, c3), -1)          # 全段系数 (N−1, n, 4)
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, ts.copy(), tuple(coeffs))
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段、段内求值，`τ` 钳位 `[0, Tk]`（超全程保持末段末端状态）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为该段三次多项式及其一、二阶导数；不含末端参考）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_multi_cart_ik_heuristic.py - MultiCartIkHeuristicTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, coeffs = self._seg                    # 先读入局部变量再定位求值（t0 ≡ times[0]）
        t = float(t)
        # np.searchsorted(times, t)（side="left"）定位段：早于起点钳到首段 τ=0、超出全程钳到
        # 末段 τ=Tk；恰在路点时刻取其左段末端（拼接 C¹，两侧 q/dq 一致）
        k = min(max(int(np.searchsorted(times, t, side="left")), 1), len(times) - 1) - 1
        c = coeffs[k]                                    # 该段系数 (n, 4)（全关节向量化求值）
        tau = min(max(t - float(times[k]), 0.0), float(times[k + 1] - times[k]))
        return TrajFrame(
            time=t,
            q=c[:, 0] + c[:, 1] * tau + c[:, 2] * tau ** 2 + c[:, 3] * tau ** 3,
            dq=c[:, 1] + 2.0 * c[:, 2] * tau + 3.0 * c[:, 3] * tau ** 2,
            ddq=2.0 * c[:, 2] + 6.0 * c[:, 3] * tau,
        )
