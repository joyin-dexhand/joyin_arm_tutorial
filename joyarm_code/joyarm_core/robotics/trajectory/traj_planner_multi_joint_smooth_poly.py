"""MultiJointSmoothPolyTrajPlanner —— 多路点加速度平滑多项式拼接规划

1. 由当前 `(q0, dq0, ddq0)` 出发依次精确途经各帧路点（每帧 q + 绝对到达时刻，须严格
   递增且晚于当前时刻）：≥2 帧时首末段四次（5 系数）、中间段三次（4 系数），共
   4N−2 个系数（N = 帧数+1 ≥ 3），按文档 §3.2 整体联立线性方程组 M·a = C（M 仅依赖
   各段时长），多列右端一次求解全部关节，位置/速度/加速度全程 C² 连续；单帧（N=2）
   时按文档 §3.2 退回五次多项式单段（2.2 节闭式）。
2. 起点三要素取实时状态（`ddq` 缺省取 0）、终点三要素取末帧（`dq/ddq` 缺省取 0）；
   采样按绝对时间定位段、段内归一化 τ∈[0,1] 求值并钳位（超全程保持末端状态）。
3. 目标为空 / q 无效 / 时刻非严格递增视为无效目标：告警后回退恒定保持
   q_home；q 有效但 time=None 抛 ValueError；get_state_arm() 返回 None 抛
   RuntimeError；方程组奇异（LinAlgError）记 error 后恒定回退——plan 均返回 True。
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
# (t0, times, Ts, degs, offs, coeffs)：
#   t0      规划时刻（绝对时间，即 θ₀ 时刻 = 段 1 起点）
#   times   (m,) 各帧到达时刻 θ₁..θ_m（m = 帧数 = 段数，严格递增）
#   Ts      (m,) 各段时长 T_k（段 k 连接 θ_{k−1}→θ_k，T₁ = 首帧时刻 − t₀）
#   degs    (m,) 各段多项式次数 n_k（首末段 4、中间段 3；退化恒定段为 0）
#   offs    (m,) 各段首系数在 coeffs 中的行号（段 k 占 offs[k]:offs[k]+degs[k]+1 行）
#   coeffs  (4N−2, n) 系数矩阵（行 = 展平的未知向量 a，列 = 关节；退化段为 (1, n)）
_Traj = Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


class MultiJointSmoothPolyTrajPlanner(TrajPlanner):

    def __init__(self):
        """无参构造：拼接轨迹缓存置空（首次 plan 前采样将抛错）。"""
        self._seg: Optional[_Traj] = None                # 当前拼接轨迹（原子发布）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：当前状态为 θ₀ 起点，各帧路点整体联立解首末四次、中间三次的拼接多项式。

        :param arm: 机械臂对象（起点读 `arm.get_state_arm()` 的 q/dq，ddq 缺省取 0）。
        :param target: 目标帧序列（≥1 帧）：每帧 `q` 为路点、`time` 为绝对到达时刻
            （严格递增且晚于当前时刻）；末帧 `dq/ddq` 为终点速度/加速度（缺省取 0）。
        :return: 是否完成规划（无效目标回退恒定 q_home 亦返回 `True`）。
        :raises ValueError: q 有效但任一帧 `time` 为 `None`。
        :raises RuntimeError: `arm.get_state_arm()` 返回 `None`，无法取规划起点。

        **实现**：段数 m = 帧数（θ₀ 为隐含起点），段时长 T₁ = 首帧时刻 − 当前时刻、
            T_k = 相邻帧时刻差；未知向量 a 为各段系数顺次串接（首末段各 5、中间段各 4，
            总维 4N−2），M 按文档 §3.2 带状装配——S₁ 三行（起点三要素）、每中间路点四行
            [E_k | B_{k+1}]（位置×2 + 速度/加速度连续，连续行右段项移项后自带负号）、
            L_{N−1} 三行（终点三要素），只依赖 T；右端 C 为 (4N−2, n) 多列，
            `np.linalg.solve(M, C)` 一次解出全部关节全部系数；单帧（N=2）时不装配
            方程组、直接取 2.2 节五次闭式为 6 系数单段；LinAlgError 记 error 后恒定回退。
        """
        targets = [target] if isinstance(target, TrajFrame) else list(target or [])
        q_home = np.asarray(arm.home_arm, dtype=float).reshape(-1)
        now = _time.time()
        # —— 有效性初判：帧数 ≥1 且逐帧 q 非 None、维度与 home 一致 ——
        reason = ""
        q_list: List[np.ndarray] = []
        if len(targets) == 0:
            reason = "目标为空（无路点帧）"
        else:
            for idx, fr in enumerate(targets):
                if getattr(fr, "q", None) is None:
                    reason = f"帧 {idx} 的 q 为 None"
                    break
                tq = np.asarray(fr.q, dtype=float).reshape(-1)
                if tq.size != q_home.size:
                    reason = f"帧 {idx} 的 q 维度 {tq.size} ≠ home 维度 {q_home.size}"
                    break
                q_list.append(tq)
        if not reason and any(fr.time is None for fr in targets):
            # q 有效但 time 缺失：属使用错误（门面 set_target_joint 的 t 必填校验，
            # 绕过封装手写 TrajFrame 漏填）——显性报错，不得静默选定运动方向
            raise ValueError(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                "plan：目标帧 time=None（拼接规划需各帧时间字段定各段 T；"
                "请经 set_target_joint 封装设置或补全 TrajFrame.time）")
        if not reason:
            times = np.asarray([float(fr.time) for fr in targets], dtype=float)
            if not (times[0] > now and bool(np.all(np.diff(times) > 0.0))):
                reason = "到达时刻非严格递增或首帧不晚于当前时刻"
        if reason:
            # 无效目标：告警 + 零阶退化段 = 恒定保持 q_home
            logger.warning(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                f"plan：无效目标（{reason}），已回退恒定 q_home；"
                "有效目标须 ≥1 帧（q 与 home 同维）且到达时刻严格递增、晚于当前时刻")
            self._publish_constant(now, q_home)
            return True
        st = arm.get_state_arm()
        if st is None:
            raise RuntimeError(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                "plan：get_state_arm() 返回 None（未连接或读取失败），无法取规划起点")
        q0 = np.asarray(st.q, dtype=float).reshape(-1)
        dq0 = np.asarray(st.dq, dtype=float).reshape(-1)
        ddq0_raw = getattr(st, "ddq", None)              # 真机 JointState 无 ddq 字段，缺省取 0
        ddq0 = np.zeros_like(q0) if ddq0_raw is None \
            else np.asarray(ddq0_raw, dtype=float).reshape(-1)
        last = targets[-1]                               # 终点三要素取末帧（缺省取 0）
        dq_end = np.zeros_like(q_home) if last.dq is None \
            else np.asarray(last.dq, dtype=float).reshape(-1)
        ddq_end = np.zeros_like(q_home) if last.ddq is None \
            else np.asarray(last.ddq, dtype=float).reshape(-1)
        qs = np.stack(q_list)                            # (m, n) 路点 θ₁..θ_m
        m = qs.shape[0]                                  # 段数 = 帧数（θ₀ 为隐含起点）
        Ts = np.empty(m, dtype=float)                    # 各段时长 T_k
        Ts[0] = times[0] - now
        Ts[1:] = np.diff(times)
        if m == 1:
            # 单帧（N=2）：按文档 §3.2 退回五次多项式单段——直接取 2.2 节六约束闭式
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
            # —— S₁：起点位置/速度/加速度三行（落在段 1 块的前三列，只此三项系数出席）——
            M[0, offs[0]] = 1.0
            M[1, offs[0] + 1] = 1.0 / Ts[0]
            M[2, offs[0] + 2] = 2.0 / Ts[0] ** 2
            # —— 中间路点 k = 1..m−1（帧索引 k−1）：四行 [E_k | −B_{k+1}]，左段 k−1、右段 k ——
            for k in range(1, m):
                r = 3 + 4 * (k - 1)                      # 该路点四行的首行行号
                o_l, d_l, T_l = offs[k - 1], degs[k - 1], Ts[k - 1]
                o_r, T_r = offs[k], Ts[k]
                M[r, o_l:o_l + d_l + 1] = 1.0            # E 行 1：左段 τ=1 位置 = 路点
                M[r + 1, o_r] = 1.0                      # B 行 2：a_{k+1,0} = 路点
                for d in range(1, d_l + 1):
                    M[r + 2, o_l + d] = d / T_l          # E 行 3：j/T_k 权（速度左值）
                    if d >= 2:
                        M[r + 3, o_l + d] = d * (d - 1) / T_l ** 2   # E 行 4：j(j−1)/T_k² 权
                M[r + 2, o_r + 1] = -1.0 / T_r           # −B 行 3：−a_{k+1,1}/T_{k+1}
                M[r + 3, o_r + 2] = -2.0 / T_r ** 2      # −B 行 4：−2·a_{k+1,2}/T²_{k+1}
            # —— L_{N−1}：终点位置/速度/加速度三行（τ=1 全体系数出席，j 与 j(j−1) 权除 T 幂）——
            rL = 3 + 4 * (m - 1)
            o_e, d_e, T_e = offs[-1], degs[-1], Ts[-1]
            for d in range(d_e + 1):
                M[rL, o_e + d] = 1.0
            for d in range(1, d_e + 1):
                M[rL + 1, o_e + d] = d / T_e
            for d in range(2, d_e + 1):
                M[rL + 2, o_e + d] = d * (d - 1) / T_e ** 2
            # —— 右端 C：(4N−2)×n 多列，逐关节一列、与 M 一次联立全解（禁止逐关节循环解）——
            C = np.zeros((dim, q_home.size))
            C[0], C[1], C[2] = q0, dq0, ddq0             # 起点三要素（实时状态）
            for k in range(1, m):
                r = 3 + 4 * (k - 1)
                C[r] = qs[k - 1]                         # θ_k：左段 τ=1 位置的路点值
                C[r + 1] = qs[k - 1]                     # θ_k：右段首端位置 = 路点
            C[rL], C[rL + 1], C[rL + 2] = qs[-1], dq_end, ddq_end
            try:
                coeffs = np.linalg.solve(M, C)           # 一次解出全部关节全部系数
            except np.linalg.LinAlgError:
                logger.error(
                    "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                    f"plan：方程组求解失败（LinAlgError，dim={dim}），已回退恒定 q_home")
                self._publish_constant(now, q_home)
                return True
        # 打包不可变、一次性原子发布（并发契约）
        self._seg = (now, times.copy(), Ts.copy(), degs.copy(), offs.copy(), coeffs.copy())
        return True

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间定位段并在段内求归一化多项式（超全程保持末端状态）。

        :param t: 采样时刻（s，绝对时间）。
        :return: 此刻轨迹帧 `TrajFrame`（q/dq/ddq 为多项式及其一、二阶导数）。
        """
        if self._seg is None:
            raise RuntimeError(
                "traj_planner_multi_joint_smooth_poly.py - MultiJointSmoothPolyTrajPlanner."
                "sample：尚未规划（先经 plan 规划）")
        t0, times, Ts, degs, offs, coeffs = self._seg    # 先把缓存读入局部变量再求值
        t = float(t)
        # searchsorted 定位段：times[k−1] ≤ t < times[k] 落段 k；t ≥ 末帧时刻钳到末段
        k = int(np.searchsorted(times, t, side="right"))
        if k >= times.size:
            k = int(times.size) - 1                      # 超全程：钳位末段 τ=1 保持末端状态
        o, d = int(offs[k]), int(degs[k])
        a = coeffs[o:o + d + 1]                          # (d+1, n) 该段系数（τ∈[0,1] 归一化）
        T = float(Ts[k])
        if T <= 0.0:
            # 退化恒定段（无效回退/求解失败）：τ 恒 0，dq/ddq 恒 0，避免归一化除零
            return TrajFrame(time=t, q=a[0].copy(), dq=np.zeros_like(a[0]),
                             ddq=np.zeros_like(a[0]))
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
