"""MultiJointSmoothPolyTrajPlanner —— 多路点加速度平滑多项式拼接规划

1. 目标帧有效性判断：目标 ≥1 帧，逐帧 `q` 非 None 且维度与 `home_arm` 一致，`time` 为
   绝对到达时刻且严格递增、首帧晚于当前时刻。
2. 规划器的工作原理：由当前 `(q0, dq0, ddq0)` 出发（起点 `ddq` 缺省取 0）依次精确途经
   各帧路点，终点三要素取末帧（`dq/ddq` 缺省取 0）——≥2 帧时首末段四次（5 系数）、中间段
   三次（4 系数），共 4N−2 个系数（N = 帧数+1 ≥ 3）按文档 §3.2 整体联立线性方程组
   M·a = C 一次求解全部关节（M 带状装配：起点 S₁ 三行、每中间路点四行 [E_k | −B_{k+1}]、
   终点 L_{N−1} 三行、右端 C 多列，M 仅依赖各段时长），位置/速度/加速度全程 C² 连续；
   单帧（N=2）时退回 2.2 节五次多项式单段闭式；采样按绝对时间定位段、段内归一化
   τ∈[0,1] 求值并钳位（超全程保持末端状态）。
3. 无效与故障时保底：帧无效（目标为空、任一帧 `q` 缺失/含非有限值/维度与 `home_arm` 不符、
   `time` 缺失或时刻非严格递增）则直发 home_arm 恒定段；方程组奇异（LinAlgError）告警后恒定
   保持当前 q0（规划失败不拉回 home）；其他非规划类意外情况（如取不到机械臂状态）
   则 warn 保留上次轨迹并返回 False。
"""
from __future__ import annotations

import logging
import time as _time
from typing import List, Optional, Tuple

import numpy as np

from . import TrajPlanner
from ...utils.types import TrajFrame

__all__ = ["MultiJointSmoothPolyTrajPlanner"]

logger = logging.getLogger("joyarm_core.traj_planner_multi_joint_smooth_poly")

# 发布的拼接轨迹（不可变约定：发布后禁止原地修改）
# (t0, times, Ts, degs, offs, coeffs)：t0 规划时刻（=θ₀ 时刻、段 1 起点）；times (m,) 各帧到达时刻（m=帧数=段数，严格递增）
# Ts (m,) 各段时长（T₁=首帧时刻−t₀）；degs (m,) 次数（首末 4、中间 3、退化 0）；offs (m,) 首系数行号；coeffs (4N−2, n)（退化段 (1, n)）
_Traj = Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class MultiJointSmoothPolyTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：拼接轨迹缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Traj] = None                # 当前拼接轨迹（原子发布）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：当前状态为 θ₀ 起点，各帧路点整体联立解首末四次、中间三次的拼接多项式。

        先做目标有效性判断（≥1 帧、逐帧 q 与 home 同维、到达时刻严格递增且首帧晚于当前
        时刻），无效则告警并回退恒定 home_arm；有效时以当前 (q0, dq0, ddq0) 为 θ₀ 起点、末帧
        三要素为终点，按文档 §3.2 整体装配方程组 M·a=C（起点三行、每中间路点四行连续约束、
        终点三行、右端多列）一次解出全部关节全部系数；单帧（N=2）直接取 2.2 节五次闭式；
        方程组奇异（LinAlgError）告警后恒定保持当前 q0；取不到机械臂状态则告警、保留上次轨迹并返回 False。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq，ddq 缺省取 0）。
        :param target: 目标帧序列（≥1 帧）：每帧 `q` 为路点、`time` 为绝对到达时刻
            （严格递增且晚于当前时刻）；末帧 `dq/ddq` 为终点速度/加速度（缺省取 0）。
        :return: 是否完成规划（无效目标回退恒定 home_arm、求解失败保当前 q0 亦返回 `True`；取不到机械臂状态返回 `False`）。
        """
        # ============ 1. 目标帧有效性判断（无效直发 home_arm） ============
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        home_arm = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        now = _time.time()
        # 有效性初判：帧数 ≥1 且逐帧 q 非 None、维度与 home 一致（目标为空并入无效）
        reason = "目标为空" if not targets else ""
        q_list: List[np.ndarray] = []
        for idx, fr in enumerate(targets):
            if getattr(fr, "q", None) is None:
                reason = f"帧 {idx} 的 q 为 None"
                break
            tq = np.asarray(fr.q, dtype=float).reshape(-1)
            if tq.size != home_arm.size:
                reason = f"帧 {idx} 的 q 维度 {tq.size} ≠ home 维度 {home_arm.size}"
                break
            if not bool(np.all(np.isfinite(tq))):
                reason = f"帧 {idx} 的 q 含非有限值（NaN/inf）"
                break
            q_list.append(tq)
        # time 缺失并入无效目标（直发 home_arm），不得静默选定运动方向
        if not reason and any(fr.time is None for fr in targets):
            reason = "存在 time 为 None 的帧"
        if not reason:
            times = np.asarray([float(fr.time) for fr in targets], dtype=float)
            if not (times[0] > now and bool(np.all(np.diff(times) > 0.0))):
                reason = "到达时刻非严格递增或首帧不晚于当前时刻"
        if reason:
            logger.warning(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                f"plan：无效目标（{reason}），已回退恒定 home_arm；"
                "有效目标须 ≥1 帧（q 与 home 同维）且到达时刻严格递增、晚于当前时刻")
            self._publish_constant(now, home_arm)
            return True

        # ============ 2. 取机械臂当前状态与起终点三要素 ============
        st = arm.get_state_arm()
        if st is None:
            logger.warning(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点，"
                "本次不发布（保留上次轨迹）并返回 False")
            # 分支 3：取不到当前状态——不发布（保留上次轨迹），返回 False
            return False
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        ddq0_raw = getattr(st, "ddq", None)              # 真机 JointState 无 ddq 字段，缺省取 0
        ddq0 = np.zeros_like(q0) if ddq0_raw is None \
            else np.asarray(ddq0_raw, dtype=float).reshape(-1)
        last = targets[-1]                               # 终点三要素取末帧（缺省取 0）
        dq_end = np.zeros_like(home_arm) if last.dq is None \
            else np.asarray(last.dq, dtype=float).reshape(-1)
        ddq_end = np.zeros_like(home_arm) if last.ddq is None \
            else np.asarray(last.ddq, dtype=float).reshape(-1)

        # ============ 3. 构建路点与各段时长 ============
        qs = np.stack(q_list)                            # (m, n) 路点 θ₁..θ_m
        m = qs.shape[0]                                  # 段数 = 帧数（θ₀ 为隐含起点）
        Ts = np.empty(m, dtype=float)                    # 各段时长 T_k
        Ts[0] = times[0] - now
        Ts[1:] = np.diff(times)

        # ============ 4. 解各段系数（单帧五次闭式 / 多帧联立方程组） ============
        if m == 1:
            # 单帧（N=2）：退回 2.2 节五次闭式单段
            T = float(Ts[0])
            delta = qs[0] - q0
            a0 = q0
            a1 = dq0 * T
            a2 = 0.5 * ddq0 * T ** 2
            a3 = 10.0 * delta - (6.0 * dq0 + 4.0 * dq_end) * T + 0.5 * (ddq_end - 3.0 * ddq0) * T ** 2
            a4 = -15.0 * delta + (8.0 * dq0 + 7.0 * dq_end) * T + 0.5 * (3.0 * ddq0 - 2.0 * ddq_end) * T ** 2
            a5 = 6.0 * delta - 3.0 * (dq0 + dq_end) * T + 0.5 * (ddq_end - ddq0) * T ** 2
            coeffs = np.stack((a0, a1, a2, a3, a4, a5))  # (6, n) 归一化系数，sample 按 degs=5 求值
            degs = np.array([5], dtype=int)              # 单段五次
            offs = np.array([0], dtype=int)
        else:
            degs = np.full(m, 3, dtype=int)              # 各段次数 n_k：中间段三次
            degs[0] = 4                                  # 首段四次（m ≥ 2，首末必不同段）
            degs[-1] = 4                                 # 末段四次
            offs = np.zeros(m, dtype=int)                # 各段首系数的行号（展平 a 向量）
            offs[1:] = np.cumsum(degs[:-1] + 1)
            dim = int(offs[-1] + degs[-1] + 1)           # 总维 = 4N−2（N = m+1）
            M = np.zeros((dim, dim))
            # S₁：起点位置/速度/加速度三行（落在段 1 块的前三列，只此三项系数出席）
            M[0, offs[0]] = 1.0
            M[1, offs[0] + 1] = 1.0 / Ts[0]
            M[2, offs[0] + 2] = 2.0 / Ts[0] ** 2
            # 中间路点 k = 1..m−1（帧索引 k−1）：四行 [E_k | −B_{k+1}]，左段 k−1、右段 k
            for k in range(1, m):
                r = 3 + 4 * (k - 1)                      # 该路点四行的首行行号
                o_l, d_l, T_l = offs[k - 1], degs[k - 1], Ts[k - 1]
                o_r, T_r = offs[k], Ts[k]
                M[r, o_l:o_l + d_l + 1] = 1.0            # E 行 1：左段 τ=1 位置 = 路点
                M[r + 1, o_r] = 1.0                      # B 行 2：a_{k+1,0} = 路点
                for d in range(1, d_l + 1):
                    M[r + 2, o_l + d] = d / T_l          # E 行 3：j/T_k 权（速度左值）
                    if d >= 2:
                        # E 行 4：j(j−1)/T_k² 权
                        M[r + 3, o_l + d] = d * (d - 1) / T_l ** 2
                M[r + 2, o_r + 1] = -1.0 / T_r           # −B 行 3：−a_{k+1,1}/T_{k+1}
                M[r + 3, o_r + 2] = -2.0 / T_r ** 2      # −B 行 4：−2·a_{k+1,2}/T²_{k+1}
            # L_{N−1}：终点位置/速度/加速度三行（τ=1 全体系数出席，j 与 j(j−1) 权除 T 幂）
            rL = 3 + 4 * (m - 1)
            o_e, d_e, T_e = offs[-1], degs[-1], Ts[-1]
            for d in range(d_e + 1):
                M[rL, o_e + d] = 1.0
            for d in range(1, d_e + 1):
                M[rL + 1, o_e + d] = d / T_e
            for d in range(2, d_e + 1):
                M[rL + 2, o_e + d] = d * (d - 1) / T_e ** 2
            # 右端 C：(4N−2)×n 多列，逐关节一列、与 M 一次联立全解（禁止逐关节循环解）
            C = np.zeros((dim, home_arm.size))
            C[0], C[1], C[2] = q0, dq0, ddq0             # 起点三要素（实时状态）
            for k in range(1, m):
                r = 3 + 4 * (k - 1)
                C[r] = qs[k - 1]                         # θ_k：左段 τ=1 位置的路点值
                C[r + 1] = qs[k - 1]                     # θ_k：右段首端位置 = 路点
            C[rL], C[rL + 1], C[rL + 2] = qs[-1], dq_end, ddq_end
            try:
                coeffs = np.linalg.solve(M, C)           # 一次解出全部关节全部系数
            except np.linalg.LinAlgError:
                # 分支 1'：方程组奇异（规划失败不把臂拉回 home）——恒定保持当前 q0
                logger.warning(
                    "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                    f"plan：方程组求解失败（LinAlgError，dim={dim}），已回退恒定保持当前 q0")
                self._publish_constant(now, q0)
                return True

        # ============ 5. 打包发布 ============
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, times.copy(), Ts.copy(), degs.copy(), offs.copy(), coeffs.copy())
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段并在段内求归一化多项式（超全程保持末端状态）。

        searchsorted（side="right"）定位段（times[k−1] ≤ t < times[k] 落段 k、超全程钳
        末段）后取该段系数按 τ∈[0,1] 求多项式及一、二阶导数，再按段时长 T 换算回物理
        时间；`T<=0.01`（恒定段或时长过短）直发终点状态、dq/ddq 为 0。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为多项式及其一、二阶导数）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, Ts, degs, offs, coeffs = self._seg    # 先把缓存读入局部变量再求值
        t = float(t)
        k = int(np.searchsorted(times, t, side="right"))
        if k >= times.size:
            k = int(times.size) - 1
        o, d = int(offs[k]), int(degs[k])
        a = coeffs[o:o + d + 1]                          # (d+1, n) 该段系数（τ∈[0,1] 归一化）
        T = float(Ts[k])
        if T <= 0.01:
            # T=0 恒定段（无效直发/求解失败兜底）或时长过短段：直发终点（系数行和 = q1），避免小分母
            return TrajFrame(time=t, q=a.sum(axis=0), dq=np.zeros_like(a[0]), ddq=np.zeros_like(a[0]))
        t_start = t0 if k == 0 else float(times[k - 1])
        tau = (t - t_start) / T
        if tau < 0.0:
            tau = 0.0
        elif tau > 1.0:
            tau = 1.0
        q = np.zeros(a.shape[1], dtype=float)
        dq = np.zeros_like(q)
        ddq = np.zeros_like(q)
        for j in range(d + 1):                           # j 循环 ≤5 项，关节向量化
            q += a[j] * tau ** j
            if j >= 1:
                dq += (j * a[j]) * tau ** (j - 1)
                if j >= 2:
                    ddq += (j * (j - 1) * a[j]) * tau ** (j - 2)
        return TrajFrame(time=t, q=q, dq=dq / T, ddq=ddq / (T * T))

    def _publish_constant(self, now: float, q_const: np.ndarray) -> None:
        """发布零阶退化段：任意时刻恒为 q_const、dq/ddq 恒 0（时长 0 走采样恒定分支）。"""
        self._seg = (now, np.array([now]), np.array([0.0]), np.array([0], dtype=int),
                     np.array([0], dtype=int), np.asarray(q_const, dtype=float).reshape(1, -1).copy())
