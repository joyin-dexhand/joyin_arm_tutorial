"""
==============================================================================
trajectory 规划器算法验证测试（离线出图：每规划器一张图 + 一份数据）
==============================================================================
【功能概要】
    逐个验证 trajectory 域全部 12 个规划器的算法正确性：假时钟冻结规划时刻、
    鸭子替身 StubArm 提供确定起点，plan 一次后在时间轴上密集采样；
    采样值与"独立重算的参考解"比对——单点族对照解析多项式系数与梯形速度段结构、
    多路点族查路点经过与 C1/C2 连续性、笛卡尔族查直线/圆弧几何与 SLERP 时间律；
    轨迹数据图（PNG）与采样数据（CSV）写入本脚本同名文件夹 test/traj_algo_test/。
    控制台逐项打印判定明细与汇总表，退出码 0 = 全部通过 / 1 = 存在未过项。

【测试设定】
    关节族以第 1 关节为例（其余关节保持起点值不动）：
      单点：起点 (q0=0.2, dq0=-0.1, ddq0=0.5) → 终点 (q1=2.0, dq1=0, ddq1=0)，T=3 s；
            直发规划器无时间律，单独验证目标透传。
      多路点：同上起点终点，插入两个路点 q=0.9（t0+3 s）与 q=1.5（t0+5.5 s），T=8 s。
    笛卡尔族起终点位姿取自 fkine(home) 与 fkine(home+Δ)（构造上必可达）：
      单点：T=4 s；多路点：两个中间路点（t0+3 s / t0+5.5 s）+ 终点（t0+8 s）；
      圆弧规划器固定三帧：P1（t0+3 s）、P2（time=None，不参与计时）、P3（t0+8 s）。

【原理简介】
    plan(arm, target) 内部用 time.time() 取规划时刻——测试以假时钟对象替换基类模块的
    time 名，把规划时刻钉在 t0，边界断言因此不受真实时钟抖动影响（目标 time 以同一
    t0 构造，恒为未来时刻）；参考解全部由本脚本独立计算（三次/五次多项式系数、
    零端速时间律 s(τ)=3τ²-2τ³、三点定圆、限幅判据、梯形数值积分等），
    不复用被测代码的中间结果。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
    # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync

    # 2. 运行（离线，无需硬件；图与数据写入 test/traj_algo_test/）
    uv run python test/traj_algo_test.py <型号>                # 如：rebot_arm_b601_dm

【预期输出】
    控制台：逐规划器检查明细（✓/✗/· + 关键数值）+ 汇总表与统计行；
    test/traj_algo_test/<注册名>.png：该规划器的轨迹数据图；
    test/traj_algo_test/<注册名>.csv：采样网格上的轨迹数据（时间为相对 t0 的秒）。
    退出码 0 = 全部通过 / 1 = 存在未过项。
==============================================================================
"""

import sys                                               # 命令行参数与模块搜索路径注入
import time as _time                                     # 真实时钟（冻结时刻的来源与还原基准）
import logging                                           # 收尾静默离线 arm 的退出告警
from contextlib import contextmanager                    # 冻结时钟的上下文管理器
from pathlib import Path                                 # 输出目录与配置路径的跨平台处理

import matplotlib                                        # 出图（Agg 后端：无窗口、无需显示服务）
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # 曲线与三维绘图
import numpy as np                                       # 数值计算与参考解独立重算
import yaml                                              # 解析型号 yaml 的 robotics.trajectory 段

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 未安装 joyarm_core 时也可直接运行
from joyarm_core import JointState, TrajFrame, joyArm, listArm  # 数据类 + 离线创建入口 + 型号清单
import joyarm_core.robotics.trajectory.traj_planner as _base_mod  # 假时钟替换点（plan 内 time.time()）
from joyarm_core.robotics.trajectory import REGISTRY      # 被测成员来源（12 个规划器）

# ============================================================
# 全局常量（测试设定与容差）
# ============================================================
J = 0                                                    # 被测关节下标（第 1 关节，0 基）
Q0S, DQ0S, DDQ0S = 0.2, -0.1, 0.5                        # 起点位置 / 速度 / 加速度（rad 族单位）
Q1S = 2.0                                                # 终点位置（rad）
T_SINGLE = 3.0                                           # 单点总时长（s）
WP_Q = (0.9, 1.5)                                        # 两个路点位置（rad）
WP_T = (3.0, 5.5)                                        # 路点时刻（s，相对 t0）
T_MULTI = 8.0                                            # 多路点总时长（s）
CART_DELTA = np.array([0.45, 0.10, 0.30, 0.0, 0.15, 0.10])  # 笛卡尔终点位形偏移（rad）
T_CART = 4.0                                             # 单点笛卡尔总时长（s）
CART_WP_FRAC = (0.35, 0.70)                              # 两中间路点位形 = home + Δ×此比例
DT = 0.005                                               # 采样步长（s）
EPS = 1e-7                                               # 连续性 / 停稳探针偏移（s）
TOL_EXACT = 1e-9                                         # 解析式 / 边界条件精确比对阈
TOL_HOLD = 1e-6                                          # 到达后保持的最大偏差（同 traj_test 口径）
TOL_INT_S = 1e-4                                         # 数值积分一致性阈（ddq 连续族）
TOL_INT_TRAP = 2e-2                                      # 数值积分一致性阈（ddq 有跳变族：梯形/分段三次拼接）
TOL_IK = 1e-4                                            # 逆解终点位姿容差（m / rad）
HOLD_OFFS = (2.0, 60.0)                                  # 越末保持检查偏移（s）
OUT_DIR = Path(__file__).resolve().parent / "traj_algo_test"  # 输出目录（与本脚本同名）
CONFIG_DIR = Path(__file__).resolve().parents[1] / "joyarm_core" / "config"  # 型号 yaml 目录
PACING_KEYS = ("name", "plan_hz", "ctrl_hz")             # yaml 条目中不传构造器的键
PLAN_ORDER = [                                           # 检查顺序：单点关节 → 多路点关节 → 笛卡尔
    "single_joint_cubic_traj_planner",
    "single_joint_quintic_traj_planner",
    "single_joint_trapezoid_traj_planner",
    "single_joint_direct_traj_planner",
    "multi_joint_cubic_heuristic_traj_planner",
    "multi_joint_smooth_poly_traj_planner",
    "multi_joint_trapezoid_traj_planner",
    "single_cart_ik_cubic_traj_planner",
    "single_cart_line_slerp_traj_planner",
    "multi_cart_ik_heuristic_traj_planner",
    "multi_cart_polyline_traj_planner",
    "multi_cart_arc_slerp_traj_planner",
]


# ============================================================
# 假时钟、鸭子替身与检查记录器
# ============================================================
class _FrozenClock:
    """假时钟：只实现 time()，替换基类模块的 time 名后 plan 取到的规划时刻恒为 t0。"""

    def __init__(self) -> None:
        """构造：t0 置 0，等待冻结赋值。"""
        self.t0 = 0.0

    def time(self) -> float:
        """返回冻结的当前时刻（s，Unix 秒）。"""
        return self.t0


_CLOCK = _FrozenClock()                                  # 全局唯一假时钟实例
_BASE_TIME = _base_mod.time                              # 真实 time 模块（还原用，防泄漏）


@contextmanager
def frozen_clock():
    """冻结规划时钟：块内规划器读到的 time.time() 恒为进入时刻 t0。

    目标帧的到达时刻以同一个 t0 构造（如 t0 + T），保证边界断言不受真实时钟抖动影响。
    """
    t0 = _time.time()
    _CLOCK.t0 = t0
    _base_mod.time = _CLOCK
    try:
        yield t0
    finally:
        _base_mod.time = _BASE_TIME                      # 出块还原真实时钟


class StubArm:
    """鸭子替身机械臂（接口同 traj_test.py）：关节族只读 get_state_arm；
    笛卡尔族的运动学调用经 kin（离线 joyArm）转发，IK 种子缺省取替身当前位形。"""

    def __init__(self, home_arm, kin=None) -> None:
        """以真实 home 位形构造替身：当前状态置于 home、零速度。"""
        self.home_arm = np.asarray(home_arm, dtype=float).copy()  # home 位形（维度基准）
        self._st = JointState(q=self.home_arm.copy(), dq=np.zeros_like(self.home_arm))  # 状态快照
        self._kin = kin                                   # 运动学门面来源（None 时转发不可用）

    def get_state_arm(self) -> JointState:
        """返回内部关节状态快照（规划起点 q/dq[/ddq] 由此读取）。"""
        return self._st

    def solve_fkine(self, q=None, frame=None):
        """正运动学转发（q 缺省取替身当前位形）。"""
        return self._kin.solve_fkine(self._st.q if q is None else q, frame)

    def solve_ikine(self, pose, frame=None, q0=None, **kw):
        """逆运动学转发（q0 缺省取替身当前位形；frame 与 **kw 透传）。"""
        return self._kin.solve_ikine(pose, frame=frame, q0=self._st.q if q0 is None else q0, **kw)

    def get_jac(self, q=None, frame=None):
        """雅可比转发（q 缺省取替身当前位形）。"""
        return self._kin.get_jac(self._st.q if q is None else q, frame)

    def set_state(self, q, dq, ddq=None) -> None:
        """设定替身当前状态；ddq=None 时还原「真机无该字段」形态。"""
        self._st.q = np.asarray(q, dtype=float).copy()
        self._st.dq = np.asarray(dq, dtype=float).copy()
        if ddq is None:
            if hasattr(self._st, "ddq"):
                del self._st.ddq
        else:
            self._st.ddq = np.asarray(ddq, dtype=float).copy()


class Rep:
    """单规划器的检查记录器：add 记一行，ok=None 为观察行（不计通过率）。"""

    def __init__(self, name: str) -> None:
        """构造：记录器以注册名命名。"""
        self.name = name
        self.rows = []                                   # [(标签, ok, 数值摘要), ...]

    def add(self, label: str, ok, detail: str = "") -> None:
        """记一行检查结果（ok 为 True / False / None·观察）。"""
        self.rows.append((label, None if ok is None else bool(ok), detail))

    @property
    def n_pass(self) -> int:
        """通过的断言数（观察行不计）。"""
        return sum(1 for _, ok, _ in self.rows if ok is True)

    @property
    def n_all(self) -> int:
        """计入通过率的断言总数（观察行不计）。"""
        return sum(1 for _, ok, _ in self.rows if ok is not None)


def vdist(a, b) -> float:
    """两数组逐元素最大绝对误差。"""
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def fmt(v: float) -> str:
    """数值摘要统一格式（3 位小数科学计数）。"""
    return f"{float(v):.3e}"


def cumtrapz0(y, x):
    """梯形法累积积分（首值 0）：与 y 同形的 ∫y dx，支持 (N,) 与 (N, n)。"""
    dx = np.diff(x)[..., None] if y.ndim > 1 else np.diff(x)
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * dx, axis=0)
    return out


# ============================================================
# 独立参考解（不复用被测代码）
# ============================================================
def cubic_ref(q0, dq0, q1, dq1, T, tau):
    """三次多项式参考解（τ 归一化系数式，输入均为 (n,) 向量、tau 为 (N,) 网格）。"""
    dq_ = np.asarray(q1, dtype=float) - np.asarray(q0, dtype=float)
    a1 = np.asarray(dq0, dtype=float) * T
    a2 = 3.0 * dq_ - T * (2.0 * np.asarray(dq0, dtype=float) + np.asarray(dq1, dtype=float))
    a3 = -2.0 * dq_ + T * (np.asarray(dq0, dtype=float) + np.asarray(dq1, dtype=float))
    q = q0 + np.outer(tau, a1) + np.outer(tau ** 2, a2) + np.outer(tau ** 3, a3)
    dq = np.outer(np.ones_like(tau), a1) + np.outer(2 * tau, a2) + np.outer(3 * tau ** 2, a3)
    return q, dq / T


def quintic_coefs(q0, dq0, ddq0, q1, dq1, ddq1, T):
    """五次多项式参考系数：六个边界条件解 6x6 方程（τ 归一化，输入均为 (n,) 向量）。"""
    A = np.array([[1, 0, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0, 0],
                  [0, 0, 2, 0, 0, 0],
                  [1, 1, 1, 1, 1, 1],
                  [0, 1, 2, 3, 4, 5],
                  [0, 0, 2, 6, 12, 20]], dtype=float)
    B = np.vstack([np.asarray(v, dtype=float) for v in
                   (q0, np.asarray(dq0) * T, np.asarray(ddq0) * T ** 2,
                    q1, np.asarray(dq1) * T, np.asarray(ddq1) * T ** 2)])  # (6, n)
    return np.linalg.solve(A, B)


def quintic_eval(c, tau, T):
    """按 τ 归一化系数 (6, n) 求 q / dq / ddq（tau 为 (N,) 网格，返回 (N, n)）。"""
    p0 = np.vander(tau, 6, increasing=True)              # τ^0 .. τ^5
    p1 = np.column_stack([np.zeros_like(tau)] + [k * tau ** (k - 1) for k in range(1, 6)])
    p2 = np.column_stack([np.zeros_like(tau), np.zeros_like(tau)]
                         + [k * (k - 1) * tau ** (k - 2) for k in range(2, 6)])
    return p0 @ c, (p1 @ c) / T, (p2 @ c) / T ** 2


def s_zero_rate(tau):
    """零端速三次时间律 s(τ)=3τ²-2τ³（直线 / 圆弧 / SLERP 的进度参考）。"""
    return 3.0 * tau ** 2 - 2.0 * tau ** 3


def quat_angle(qa, qb) -> float:
    """两四元数间的测地角（rad，取最短弧，对 ±q 不敏感）。"""
    d = abs(float(np.dot(np.asarray(qa, dtype=float), np.asarray(qb, dtype=float))))
    return 2.0 * np.arccos(min(1.0, d))


def fit_circle(p1, p2, p3):
    """三点定圆：返回 (圆心, 半径, 单位法向)；近共线时返回 (None, None, None)。"""
    a, b, c = (np.asarray(p, dtype=float) for p in (p1, p2, p3))
    u, v = b - a, c - a
    w = np.cross(u, v)
    ww = float(w @ w)
    if ww < 1e-9 * float(u @ u) * float(v @ v):
        return None, None, None
    center = a + (float(v @ v) * np.cross(w, u) + float(u @ u) * np.cross(v, w)) / (2.0 * ww)
    return center, float(np.linalg.norm(center - a)), w / np.sqrt(ww)


def line_dev(p, pa, pb):
    """点到直线 pa→pb 的距离（叉积法，支持 (N,3) 批量）。"""
    d = np.asarray(pb, dtype=float) - np.asarray(pa, dtype=float)
    d = d / np.linalg.norm(d)
    e = np.asarray(p, dtype=float) - np.asarray(pa, dtype=float)
    return np.linalg.norm(np.cross(e, d), axis=-1)


# ============================================================
# 采样、数据落盘与出图
# ============================================================
def sample_joint(planner, t0, span):
    """关节族采样：[t0, t0+span] 每 DT 一点 → (t, q/dq/ddq 数组, tau 列表)。"""
    ts = t0 + np.arange(0.0, span + DT, DT)
    Q, DQ, DDQ, TAU = [], [], [], []
    for t in ts:
        fr = planner.sample(float(t))
        Q.append(np.asarray(fr.q, dtype=float))
        DQ.append(np.asarray(fr.dq, dtype=float))
        DDQ.append(None if fr.ddq is None else np.asarray(fr.ddq, dtype=float))
        TAU.append(None if fr.tau is None else np.asarray(fr.tau, dtype=float))
    ddq_arr = None if any(d is None for d in DDQ) else np.array(DDQ)
    return ts, np.array(Q), np.array(DQ), ddq_arr, TAU


def sample_pose(planner, t0, span):
    """位姿族采样：[t0, t0+span] 每 DT 一点 → (t, 位置, 四元数, 线速度, 角速度)。"""
    ts = t0 + np.arange(0.0, span + DT, DT)
    P, QUAT, VL, VA = [], [], [], []
    for t in ts:
        fr = planner.sample(float(t))
        P.append(np.asarray(fr.pose.position, dtype=float))
        QUAT.append(np.asarray(fr.pose.orientation, dtype=float))
        VL.append(np.asarray(fr.twist.linear, dtype=float))
        VA.append(np.asarray(fr.twist.angular, dtype=float))
    return ts, np.array(P), np.array(QUAT), np.array(VL), np.array(VA)


def save_joint_csv(name, t0, ts, Q, DQ, DDQ, TAU):
    """关节族数据落盘：时间为相对 t0 的秒，列 = t, q*, dq*, ddq*[, tau*]。"""
    cols, heads = [ts - t0], ["t_s"]
    for tag, arr in (("q", Q), ("dq", DQ), ("ddq", DDQ)):
        for i in range(Q.shape[1]):
            cols.append(arr[:, i])
            heads.append(f"{tag}{i + 1}")
    if any(x is not None for x in TAU):
        for i in range(Q.shape[1]):
            cols.append(np.array([np.nan if x is None else x[i] for x in TAU]))
            heads.append(f"tau{i + 1}")
    np.savetxt(OUT_DIR / f"{name}.csv", np.column_stack(cols), delimiter=",",
               fmt="%.9g", header=",".join(heads), comments="")


def save_pose_csv(name, t0, ts, P, QUAT, VL, VA):
    """位姿族数据落盘：列 = t, p*, q*(wxyz), v*, w*。"""
    heads = ["t_s"] + [f"p{c}" for c in "xyz"] + [f"quat_{c}" for c in "wxyz"] \
        + [f"v{c}" for c in "xyz"] + [f"w{c}" for c in "xyz"]
    np.savetxt(OUT_DIR / f"{name}.csv", np.column_stack([ts - t0, P, QUAT, VL, VA]),
               delimiter=",", fmt="%.9g", header=",".join(heads), comments="")


def plot_joint(name, t0, ts, Q, DQ, DDQ, vlines=(), lims=None, bold=J):
    """关节族出图：q/dq/ddq 三联图，bold 关节加粗、其余浅色（bold=None 全部同风格）。"""
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 9.0), sharex=True)
    tr = ts - t0
    series = [(Q, "q (rad)"), (DQ, "dq (rad/s)"),
              (DDQ if DDQ is not None else np.full_like(DQ, np.nan), "ddq (rad/s^2)")]
    for ax, (arr, unit) in zip(axes, series):
        for i in range(arr.shape[1]):
            emph = bold is None or i == bold
            ax.plot(tr, arr[:, i], lw=2.2 if emph else 0.8,
                    color="#d62728" if emph else "#9a9a9a",
                    alpha=1.0 if emph else 0.5, zorder=3 if emph else 2,
                    label="joint 1 (tested)" if (bold is not None and i == bold) else None)
        ax.set_ylabel(unit)
        ax.grid(True, alpha=0.3)
        for vt, style in vlines:
            ax.axvline(vt, **style)
    if lims is not None:
        v_max, a = lims
        axes[1].axhline(+v_max[J], color="#1f77b4", ls="--", lw=1.0)
        axes[1].axhline(-v_max[J], color="#1f77b4", ls="--", lw=1.0)
        axes[2].axhline(+a[J], color="#2ca02c", ls="--", lw=1.0)
        axes[2].axhline(-a[J], color="#2ca02c", ls="--", lw=1.0)
    axes[0].set_title(name)
    if bold is not None:
        axes[0].legend(loc="best", fontsize=9)
    axes[-1].set_xlabel("t - t0 (s)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


def plot_pose(name, t0, ts, P, VL, VA, wps=(), vlines=()):
    """位姿族出图：左三维路径（起点○、路点★、终点□），右线速度 / 角速度曲线。"""
    fig = plt.figure(figsize=(11.0, 5.6))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot(P[:, 0], P[:, 1], P[:, 2], color="#d62728", lw=1.8)
    ax1.scatter(*P[0], color="#1f77b4", s=45, marker="o", label="start")
    for pw in wps:
        ax1.scatter(*pw, color="#ff7f0e", s=70, marker="*", label="waypoint")
    ax1.scatter(*P[-1], color="#2ca02c", s=45, marker="s", label="end")
    ax1.set_title(f"{name} (end-effector path)")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_zlabel("z (m)")
    ax1.legend(loc="upper left", fontsize=8)
    tr = ts - t0
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(tr, np.linalg.norm(VL, axis=1), color="#1f77b4", lw=1.6)
    ax2.set_ylabel("|v| (m/s)")
    ax2.set_title("linear speed")
    ax2.grid(True, alpha=0.3)
    ax3 = fig.add_subplot(2, 2, 4, sharex=ax2)
    ax3.plot(tr, np.linalg.norm(VA, axis=1), color="#9467bd", lw=1.6)
    ax3.set_ylabel("|w| (rad/s)")
    ax3.set_xlabel("t - t0 (s)")
    ax3.set_title("angular speed")
    ax3.grid(True, alpha=0.3)
    for ax in (ax2, ax3):
        for vt, style in vlines:
            ax.axvline(vt, **style)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


# ============================================================
# 通用检查（有限性 / 积分一致性 / 越末保持 / 静止关节）
# ============================================================
def check_common_joint(rep, planner, t_end_state, ts, Q, DQ, DDQ, q0v, dq0v,
                       tol_int=TOL_INT_S, const_others=True):
    """关节族通用检查：采样有限、运动窗内 q/dq 数值积分自洽、越末保持、其余关节静止。

    积分一致性只覆盖 [t0, t_end_state] 运动窗：越末保持段 dq 冻结为 0 而 ddq 采样
    可能保留多项式末端值（如 cubic 只约束四个边界条件、ddq(T)≠0），两窗混算必失配。
    """
    ok_fin = bool(np.all(np.isfinite(Q)) and np.all(np.isfinite(DQ))
                  and (DDQ is None or np.all(np.isfinite(DDQ))))
    rep.add("采样有限", ok_fin, "" if ok_fin else "存在 NaN/inf")
    m = ts <= t_end_state + 1e-9                         # 运动窗（含到达时刻）
    e_q = vdist(Q[m], q0v[None, :] + cumtrapz0(DQ[m], ts[m]))
    rep.add("积分一致 q=q0+∫dq", e_q <= TOL_INT_S, f"max|Δ|={fmt(e_q)}")
    if DDQ is not None:
        e_dq = vdist(DQ[m], dq0v[None, :] + cumtrapz0(DDQ[m], ts[m]))
        rep.add("积分一致 dq=dq0+∫ddq", e_dq <= tol_int, f"max|Δ|={fmt(e_dq)}")
    hold = max(vdist(planner.sample(t_end_state + off).q, Q[-1]) for off in HOLD_OFFS)
    rep.add("越末保持", hold <= TOL_HOLD, f"max|Δq|={fmt(hold)}")
    fr_h = planner.sample(t_end_state + HOLD_OFFS[1])    # 保持段 ddq：供观察（可能非 0）
    ddq_h = None if fr_h.ddq is None else fr_h.ddq[J]
    rep.add("越末保持 ddq（观察）", None,
            "—" if ddq_h is None else f"ddq(J)={fmt(ddq_h)}")
    if const_others:
        oth = [i for i in range(Q.shape[1]) if i != J]
        dev = float(np.max(np.abs(Q[:, oth] - q0v[oth]))) if oth else 0.0
        rep.add("其余关节静止", dev <= TOL_EXACT, f"max|Δq|={fmt(dev)}")


def check_hold_pose(rep, planner, t_end, p_end, quat_end=None):
    """位姿族越末保持：+2 s / +60 s 采样保持终点位置（与姿态）。"""
    dev_p = dev_a = 0.0
    for off in HOLD_OFFS:
        fr = planner.sample(t_end + off)
        dev_p = max(dev_p, float(np.linalg.norm(fr.pose.position - p_end)))
        if quat_end is not None:
            dev_a = max(dev_a, quat_angle(fr.pose.orientation, quat_end))
    rep.add("越末保持", dev_p <= TOL_HOLD and dev_a <= 1e-6,
            f"|Δp|={fmt(dev_p)}, Δθ={fmt(dev_a)}")


# ============================================================
# 场景 1：单点关节族（cubic / quintic / trapezoid / direct）
# ============================================================
def joint_start_vecs(home):
    """关节族场景的起终点向量：仅第 J 关节取设定值，其余关节保持 home。"""
    n = home.size
    q0v = home.copy()
    q0v[J] = Q0S                                          # 起点位置
    dq0v = np.zeros(n)
    dq0v[J] = DQ0S                                        # 起点速度
    ddq0v = np.zeros(n)
    ddq0v[J] = DDQ0S                                      # 起点加速度
    q1v = home.copy()
    q1v[J] = Q1S                                          # 终点位置
    return q0v, dq0v, ddq0v, q1v


def case_single_joint_poly(name, order, stub, home, make):
    """单点关节多项式场景：cubic（4 边界）或 quintic（6 边界），T=3 s。"""
    q0v, dq0v, ddq0v, q1v = joint_start_vecs(home)
    z = np.zeros(home.size)
    stub.set_state(q0v, dq0v, ddq0v)
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        ok = planner.plan(stub, TrajFrame(time=t0 + T_SINGLE, q=q1v, dq=z, ddq=z))
    rep.add("plan 返回 True", ok is True)
    ts, Q, DQ, DDQ, TAU = sample_joint(planner, t0, T_SINGLE + 0.5)
    fr0, frT = planner.sample(t0), planner.sample(t0 + T_SINGLE)
    rep.add("起点 q(0)=q0", vdist(fr0.q, q0v) <= TOL_EXACT, f"max|Δ|={fmt(vdist(fr0.q, q0v))}")
    rep.add("起点 dq(0)=dq0", vdist(fr0.dq, dq0v) <= TOL_EXACT,
            f"max|Δ|={fmt(vdist(fr0.dq, dq0v))}")
    rep.add("终点 q(T)=q1", vdist(frT.q, q1v) <= TOL_EXACT, f"max|Δ|={fmt(vdist(frT.q, q1v))}")
    rep.add("终点 dq(T)=dq1", vdist(frT.dq, z) <= TOL_EXACT, f"max|Δ|={fmt(vdist(frT.dq, z))}")
    if order == "quintic":
        rep.add("起点 ddq(0)=ddq0", vdist(fr0.ddq, ddq0v) <= TOL_EXACT,
                f"max|Δ|={fmt(vdist(fr0.ddq, ddq0v))}")
        rep.add("终点 ddq(T)=ddq1", vdist(frT.ddq, z) <= TOL_EXACT,
                f"max|Δ|={fmt(vdist(frT.ddq, z))}")
    mask = ts <= t0 + T_SINGLE + 1e-12                    # 解析比对只覆盖 [0, T]
    tau = (ts[mask] - t0) / T_SINGLE
    if order == "cubic":
        qr, dqr = cubic_ref(q0v, dq0v, q1v, z, T_SINGLE, tau)
        rep.add("解析对比 q(τ)", vdist(Q[mask], qr) <= TOL_EXACT, f"max|Δ|={fmt(vdist(Q[mask], qr))}")
        rep.add("解析对比 dq(τ)", vdist(DQ[mask], dqr) <= TOL_EXACT,
                f"max|Δ|={fmt(vdist(DQ[mask], dqr))}")
        rep.add("起点加速度（观察）", None,
                f"cubic 不约束 ddq0：ddq(0)={fmt(fr0.ddq[J])}（设定 0.5）")
    else:
        c = quintic_coefs(q0v, dq0v, ddq0v, q1v, z, z, T_SINGLE)
        qr, dqr, ddqr = quintic_eval(c, tau, T_SINGLE)
        rep.add("解析对比 q(τ)", vdist(Q[mask], qr) <= TOL_EXACT, f"max|Δ|={fmt(vdist(Q[mask], qr))}")
        rep.add("解析对比 dq(τ)", vdist(DQ[mask], dqr) <= TOL_EXACT,
                f"max|Δ|={fmt(vdist(DQ[mask], dqr))}")
        rep.add("解析对比 ddq(τ)", vdist(DDQ[mask], ddqr) <= TOL_EXACT,
                f"max|Δ|={fmt(vdist(DDQ[mask], ddqr))}")
    check_common_joint(rep, planner, t0 + T_SINGLE, ts, Q, DQ, DDQ, q0v, dq0v)
    save_joint_csv(name, t0, ts, Q, DQ, DDQ, TAU)
    plot_joint(name, t0, ts, Q, DQ, DDQ,
               vlines=[(T_SINGLE, dict(ls="--", color="#666666", lw=1.0))])
    return rep


def case_single_joint_trapezoid(name, stub, home, make, v_max, a):
    """单点关节梯形场景：(q0,dq0)→(q1,dq1) 限 v_max/a，T=3 s（不可行时按时长拓展）。"""
    q0v, dq0v, ddq0v, q1v = joint_start_vecs(home)
    z = np.zeros(home.size)
    stub.set_state(q0v, dq0v, ddq0v)
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        ok = planner.plan(stub, TrajFrame(time=t0 + T_SINGLE, q=q1v, dq=z, ddq=z))
    rep.add("plan 返回 True", ok is True)
    ts, Q, DQ, DDQ, TAU = sample_joint(planner, t0, T_SINGLE + 1.5)
    fr0 = planner.sample(t0)
    rep.add("起点 q(0)=q0", vdist(fr0.q, q0v) <= TOL_EXACT, f"max|Δ|={fmt(vdist(fr0.q, q0v))}")
    rep.add("起点 dq(0)=dq0", vdist(fr0.dq, dq0v) <= TOL_EXACT,
            f"max|Δ|={fmt(vdist(fr0.dq, dq0v))}")
    rep.add("起点加速度（观察）", None, f"梯形不约束 ddq0：ddq(0)={fmt(fr0.ddq[J])}（设定 0.5）")
    idx = np.where(np.abs(Q[:, J] - Q1S) <= TOL_EXACT)[0]  # 到达：首次进入终点邻域并保持
    ok_arr = idx.size > 0 and np.array_equal(idx, np.arange(idx[0], len(ts)))
    t_arr = float(ts[idx[0]]) if ok_arr else float("nan")
    rep.add("到达终点（含时长拓展）", ok_arr,
            f"t_arr-t0={t_arr - t0:.3f}s（请求 {T_SINGLE:.1f}s）" if ok_arr else "未连续保持终点")
    if ok_arr:
        frA = planner.sample(t_arr)
        rep.add("到达态 q=dq1", vdist(frA.q, q1v) <= TOL_EXACT and vdist(frA.dq, z) <= TOL_EXACT,
                f"max|Δq|={fmt(vdist(frA.q, q1v))}, max|Δdq|={fmt(vdist(frA.dq, z))}")
        rep.add("拓展量（观察）", None, f"{t_arr - t0 - T_SINGLE:+.3f}s（正=晚于请求时刻）")
    dq_peak = float(np.max(np.abs(DQ[:, J])))
    ddq_peak = float(np.max(np.abs(DDQ[:, J]))) if DDQ is not None else float("nan")
    rep.add("速度限幅 |dq|≤v_max", dq_peak <= v_max[J] + 1e-6,
            f"峰值 {dq_peak:.4f} / 限 {v_max[J]:.2f} rad/s")
    rep.add("加速度限幅 |ddq|≤a", ddq_peak <= a[J] + 1e-6,
            f"峰值 {ddq_peak:.4f} / 限 {a[J]:.2f} rad/s²")
    if DDQ is not None:
        dev = float(np.min(np.abs(DDQ[:, J][:, None] - np.array([-a[J], 0.0, a[J]])[None, :]),
                           axis=1).max())
        rep.add("ddq∈{-a,0,+a} 分段常值", dev <= 1e-6, f"最大偏离 {fmt(dev)}")
    t_hold = t_arr if ok_arr else float(ts[-1])           # 未到达时以网格末点为保持基准
    check_common_joint(rep, planner, t_hold, ts, Q, DQ, DDQ, q0v, dq0v, tol_int=TOL_INT_TRAP)
    save_joint_csv(name, t0, ts, Q, DQ, DDQ, TAU)
    plot_joint(name, t0, ts, Q, DQ, DDQ,
               vlines=[(T_SINGLE, dict(ls="--", color="#666666", lw=1.0)),
                       (t_arr - t0, dict(ls=":", color="#1f77b4", lw=1.2))],
               lims=(v_max, a))
    return rep


def case_single_joint_direct(name, stub, home, make):
    """单点关节直发场景：无时间律，任意时刻采样均透传目标帧的 q/dq/ddq。"""
    q0v, dq0v, ddq0v, q1v = joint_start_vecs(home)
    z = np.zeros(home.size)
    stub.set_state(q0v, dq0v, ddq0v)
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        ok = planner.plan(stub, TrajFrame(time=t0 + T_SINGLE, q=q1v, dq=z, ddq=z))
    rep.add("plan 返回 True", ok is True)
    ts, Q, DQ, DDQ, TAU = sample_joint(planner, t0, T_SINGLE + 0.5)
    devs = []
    for t in (t0, t0 + 1.0, t0 + T_SINGLE, t0 + T_SINGLE + 5.0):
        fr = planner.sample(t)
        devs.append(max(vdist(fr.q, q1v), vdist(fr.dq, z), vdist(fr.ddq, z)))
    rep.add("任意时刻透传目标", max(devs) <= 1e-12, f"max|Δ|={fmt(max(devs))}")
    rep.add("时间律（观察）", None, "直发无时间律：指令阶跃到目标并保持")
    ok_fin = bool(np.all(np.isfinite(Q)) and np.all(np.isfinite(DQ)))
    rep.add("采样有限", ok_fin, "" if ok_fin else "存在 NaN/inf")
    oth = [i for i in range(Q.shape[1]) if i != J]
    dev = float(np.max(np.abs(Q[:, oth] - q0v[oth]))) if oth else 0.0
    rep.add("其余关节静止", dev <= TOL_EXACT, f"max|Δq|={fmt(dev)}")
    save_joint_csv(name, t0, ts, Q, DQ, DDQ, TAU)
    plot_joint(name, t0, ts, Q, DQ, DDQ,
               vlines=[(T_SINGLE, dict(ls="--", color="#666666", lw=1.0))])
    return rep


# ============================================================
# 场景 2：多路点关节族（cubic_heuristic / smooth_poly / trapezoid）
# ============================================================
def case_multi_joint(name, stub, home, make, v_max, a):
    """多路点关节场景：起点同上、路点 0.9/1.5、终点 2.0，总时长 8 s。"""
    q0v, dq0v, ddq0v, q1v = joint_start_vecs(home)
    z = np.zeros(home.size)
    wq = []
    for wq_s in WP_Q:                                     # 路点向量：仅第 J 关节取路点值
        w = home.copy()
        w[J] = wq_s
        wq.append(w)
    is_trap = name.endswith("trapezoid_traj_planner")
    is_smooth = name.endswith("smooth_poly_traj_planner")
    is_cubic_chain = name.endswith("cubic_heuristic_traj_planner")  # 分段三次：路点处 ddq 跳变
    stub.set_state(q0v, dq0v, ddq0v)
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        target = [TrajFrame(time=t0 + WP_T[0], q=wq[0]),
                  TrajFrame(time=t0 + WP_T[1], q=wq[1]),
                  TrajFrame(time=t0 + T_MULTI, q=q1v, dq=z, ddq=z)]
        ok = planner.plan(stub, target)
    rep.add("plan 返回 True", ok is True)
    ts, Q, DQ, DDQ, TAU = sample_joint(planner, t0, T_MULTI + 0.5)
    fr0, frE = planner.sample(t0), planner.sample(t0 + T_MULTI)
    rep.add("起点 q(0)=q0", vdist(fr0.q, q0v) <= TOL_EXACT, f"max|Δ|={fmt(vdist(fr0.q, q0v))}")
    rep.add("起点 dq(0)=dq0", vdist(fr0.dq, dq0v) <= TOL_EXACT,
            f"max|Δ|={fmt(vdist(fr0.dq, dq0v))}")
    rep.add("终点 q(T)=q1", vdist(frE.q, q1v) <= TOL_EXACT, f"max|Δ|={fmt(vdist(frE.q, q1v))}")
    rep.add("终点 dq(T)=dq1", vdist(frE.dq, z) <= TOL_EXACT, f"max|Δ|={fmt(vdist(frE.dq, z))}")
    if is_smooth:
        rep.add("起点 ddq(0)=ddq0", vdist(fr0.ddq, ddq0v) <= TOL_EXACT,
                f"max|Δ|={fmt(vdist(fr0.ddq, ddq0v))}")
        rep.add("终点 ddq(T)=ddq1", vdist(frE.ddq, z) <= TOL_EXACT,
                f"max|Δ|={fmt(vdist(frE.ddq, z))}")
    for k, (wq_s, wt_s) in enumerate(zip(WP_Q, WP_T)):
        frW = planner.sample(t0 + wt_s)
        err = vdist(frW.q, wq[k])
        if is_trap:                                       # 梯形族按设计「滑过路点、不途经」
            rep.add(f"路点{k + 1}滑过偏差（观察）", None,
                    f"q({wt_s:.1f}s) 偏离 {wq_s} 达 {fmt(err)} rad（教程已记载不途经）")
        else:
            rep.add(f"路点{k + 1} q({wt_s:.1f}s)={wq_s}", err <= TOL_EXACT, f"max|Δ|={fmt(err)}")
        rep.add(f"路点{k + 1}速度（观察）", None, f"dq={frW.dq[J]:+.4f} rad/s")
        dq_jump = vdist(planner.sample(t0 + wt_s - EPS).dq, planner.sample(t0 + wt_s + EPS).dq)
        rep.add(f"路点{k + 1} C1 连续", dq_jump <= 1e-6, f"|Δdq|={fmt(dq_jump)}")
        if is_smooth:
            ddq_jump = vdist(planner.sample(t0 + wt_s - EPS).ddq,
                             planner.sample(t0 + wt_s + EPS).ddq)
            rep.add(f"路点{k + 1} C2 连续", ddq_jump <= 1e-6, f"|Δddq|={fmt(ddq_jump)}")
    if is_trap:
        dq_peak = float(np.max(np.abs(DQ[:, J])))
        ddq_peak = float(np.max(np.abs(DDQ[:, J]))) if DDQ is not None else float("nan")
        rep.add("速度限幅 |dq|≤v_max", dq_peak <= v_max[J] + 1e-6,
                f"峰值 {dq_peak:.4f} / 限 {v_max[J]:.2f} rad/s")
        rep.add("加速度限幅 |ddq|≤a", ddq_peak <= a[J] + 1e-6,
                f"峰值 {ddq_peak:.4f} / 限 {a[J]:.2f} rad/s²")
    check_common_joint(rep, planner, t0 + T_MULTI, ts, Q, DQ, DDQ, q0v, dq0v,
                       tol_int=TOL_INT_TRAP if (is_trap or is_cubic_chain) else TOL_INT_S)
    save_joint_csv(name, t0, ts, Q, DQ, DDQ, TAU)
    plot_joint(name, t0, ts, Q, DQ, DDQ,
               vlines=[(WP_T[0], dict(ls=":", color="#ff7f0e", lw=1.0)),
                       (WP_T[1], dict(ls=":", color="#ff7f0e", lw=1.0)),
                       (T_MULTI, dict(ls="--", color="#666666", lw=1.0))],
               lims=(v_max, a) if is_trap else None)
    return rep


# ============================================================
# 场景 3：笛卡尔族（共用起终点位姿构造）
# ============================================================
def cart_poses(arm, home):
    """笛卡尔族位姿组：起点 / 两路点 / 终点位姿均取 fkine（构造上必可达）。"""
    poses = {}
    poses["start"] = arm.solve_fkine(home)
    poses["w1"] = arm.solve_fkine(home + CART_DELTA * CART_WP_FRAC[0])
    poses["w2"] = arm.solve_fkine(home + CART_DELTA * CART_WP_FRAC[1])
    poses["end"] = arm.solve_fkine(home + CART_DELTA)
    return poses


def case_single_cart_ik_cubic(name, stub, home, arm, poses, make):
    """单点笛卡尔·逆解三次场景：目标位姿经 IK 得 q1，关节空间三次多项式，T=4 s。"""
    z = np.zeros(home.size)
    stub.set_state(home, z)                               # 笛卡尔族起点：home、静止
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        ok = planner.plan(stub, TrajFrame(time=t0 + T_CART, pose=poses["end"]))
    rep.add("plan 返回 True", ok is True)
    ts, Q, DQ, DDQ, TAU = sample_joint(planner, t0, T_CART + 0.5)
    fr0, frT = planner.sample(t0), planner.sample(t0 + T_CART)
    rep.add("起点 q(0)=home", vdist(fr0.q, home) <= TOL_EXACT, f"max|Δ|={fmt(vdist(fr0.q, home))}")
    rep.add("起点 dq(0)=0", vdist(fr0.dq, z) <= TOL_EXACT, f"max|Δ|={fmt(vdist(fr0.dq, z))}")
    rep.add("终点 dq(T)=0", vdist(frT.dq, z) <= TOL_EXACT, f"max|Δ|={fmt(vdist(frT.dq, z))}")
    mask = ts <= t0 + T_CART + 1e-12
    res = 0.0
    for i in range(Q.shape[1]):                           # 逐关节三次多项式拟合残差
        c = np.polyfit(ts[mask] - t0, Q[mask, i], 3)
        res = max(res, float(np.max(np.abs(np.polyval(c, ts[mask] - t0) - Q[mask, i]))))
    rep.add("各关节轨迹为三次多项式", res <= 1e-8, f"拟合残差 max={fmt(res)}")
    pe = arm.solve_fkine(frT.q)
    dp = float(np.linalg.norm(pe.position - poses["end"].position))
    dth = quat_angle(pe.orientation, poses["end"].orientation)
    rep.add("终点末端位姿=目标", dp <= TOL_IK and dth <= 1e-3, f"|Δp|={fmt(dp)}, Δθ={fmt(dth)}")
    check_common_joint(rep, planner, t0 + T_CART, ts, Q, DQ, DDQ, home, z, const_others=False)
    save_joint_csv(name, t0, ts, Q, DQ, DDQ, TAU)
    plot_joint(name, t0, ts, Q, DQ, DDQ, bold=None,
               vlines=[(T_CART, dict(ls="--", color="#666666", lw=1.0))])
    return rep


def case_single_cart_line_slerp(name, stub, home, arm, poses, make):
    """单点笛卡尔·直线加球面插值场景：位置走直线、姿态走 SLERP，T=4 s。"""
    z = np.zeros(home.size)
    stub.set_state(home, z)
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        ok = planner.plan(stub, TrajFrame(time=t0 + T_CART, pose=poses["end"]))
    rep.add("plan 返回 True", ok is True)
    ts, P, QUAT, VL, VA = sample_pose(planner, t0, T_CART + 0.5)
    p0 = np.asarray(poses["start"].position, dtype=float)
    p1 = np.asarray(poses["end"].position, dtype=float)
    q0 = np.asarray(poses["start"].orientation, dtype=float)
    q1 = np.asarray(poses["end"].orientation, dtype=float)
    dev = float(np.max(line_dev(P, p0, p1)))
    rep.add("位置全程在直线上", dev <= TOL_EXACT, f"最大偏离 {fmt(dev)} m")
    mask = ts <= t0 + T_CART + 1e-12
    tau = (ts[mask] - t0) / T_CART
    d = p1 - p0
    s_pos = (P[mask] - p0) @ d / float(d @ d)             # 位置进度：直线方向投影分数
    e_s = float(np.max(np.abs(s_pos - s_zero_rate(tau))))
    rep.add("位置时间律 s(τ)=3τ²-2τ³", e_s <= TOL_EXACT, f"max|Δ|={fmt(e_s)}")
    th_tot = quat_angle(q0, q1)
    if th_tot > 1e-9:                                     # 姿态不同才检查 SLERP 进度
        th = np.array([quat_angle(q0, qt) for qt in QUAT[mask]])
        e_a = float(np.max(np.abs(th / th_tot - s_zero_rate(tau))))
        rep.add("姿态时间律 SLERP 按 s(τ)", e_a <= TOL_EXACT, f"max|Δ|={fmt(e_a)}")
    else:
        rep.add("姿态时间律（观察）", None, "起终姿态相同：恒定零角速分支")
    fr0, frT = planner.sample(t0), planner.sample(t0 + T_CART)
    rep.add("起点位姿=fkine(home)", vdist(fr0.pose.position, p0) <= TOL_EXACT,
            f"|Δp|={fmt(vdist(fr0.pose.position, p0))}")
    rep.add("终点位姿=目标", vdist(frT.pose.position, p1) <= TOL_EXACT
            and quat_angle(frT.pose.orientation, q1) <= TOL_EXACT,
            f"|Δp|={fmt(vdist(frT.pose.position, p1))}, Δθ={fmt(quat_angle(frT.pose.orientation, q1))}")
    v_ends = max(float(np.linalg.norm(fr0.twist.linear)), float(np.linalg.norm(frT.twist.linear)))
    rep.add("端点速率为 0（静止起终点）", v_ends <= 1e-6, f"max|v|={fmt(v_ends)}")
    check_hold_pose(rep, planner, t0 + T_CART, p1, q1)
    save_pose_csv(name, t0, ts, P, QUAT, VL, VA)
    plot_pose(name, t0, ts, P, VL, VA,
              vlines=[(T_CART, dict(ls="--", color="#666666", lw=1.0))])
    return rep


def case_multi_cart_ik_heuristic(name, stub, home, arm, poses, make):
    """多路点笛卡尔·逆解速度启发式场景：路点链关节空间三次拼接，T=8 s。"""
    z = np.zeros(home.size)
    stub.set_state(home, z)
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        target = [TrajFrame(time=t0 + WP_T[0], pose=poses["w1"]),
                  TrajFrame(time=t0 + WP_T[1], pose=poses["w2"]),
                  TrajFrame(time=t0 + T_MULTI, pose=poses["end"])]
        ok = planner.plan(stub, target)
    rep.add("plan 返回 True", ok is True)
    ts, Q, DQ, DDQ, TAU = sample_joint(planner, t0, T_MULTI + 0.5)
    fr0, frE = planner.sample(t0), planner.sample(t0 + T_MULTI)
    rep.add("起点 q(0)=home", vdist(fr0.q, home) <= TOL_EXACT, f"max|Δ|={fmt(vdist(fr0.q, home))}")
    rep.add("起点 dq(0)=0", vdist(fr0.dq, z) <= TOL_EXACT, f"max|Δ|={fmt(vdist(fr0.dq, z))}")
    rep.add("终点 dq(T)=0", vdist(frE.dq, z) <= TOL_EXACT, f"max|Δ|={fmt(vdist(frE.dq, z))}")
    for k, key in enumerate(("w1", "w2")):
        frW = planner.sample(t0 + WP_T[k])
        pw = arm.solve_fkine(frW.q)
        dp = float(np.linalg.norm(pw.position - poses[key].position))
        dth = quat_angle(pw.orientation, poses[key].orientation)
        rep.add(f"路点{k + 1}末端经过目标位姿", dp <= TOL_IK and dth <= 1e-3,
                f"|Δp|={fmt(dp)}, Δθ={fmt(dth)}")
        dq_jump = vdist(planner.sample(t0 + WP_T[k] - EPS).dq,
                        planner.sample(t0 + WP_T[k] + EPS).dq)
        rep.add(f"路点{k + 1} C1 连续", dq_jump <= 1e-6, f"|Δdq|={fmt(dq_jump)}")
    pe = arm.solve_fkine(frE.q)
    dp = float(np.linalg.norm(pe.position - poses["end"].position))
    dth = quat_angle(pe.orientation, poses["end"].orientation)
    rep.add("终点末端位姿=目标", dp <= TOL_IK and dth <= 1e-3, f"|Δp|={fmt(dp)}, Δθ={fmt(dth)}")
    check_common_joint(rep, planner, t0 + T_MULTI, ts, Q, DQ, DDQ, home, z,
                       tol_int=TOL_INT_TRAP, const_others=False)  # 分段三次：路点处 ddq 跳变
    save_joint_csv(name, t0, ts, Q, DQ, DDQ, TAU)
    plot_joint(name, t0, ts, Q, DQ, DDQ, bold=None,
               vlines=[(WP_T[0], dict(ls=":", color="#ff7f0e", lw=1.0)),
                       (WP_T[1], dict(ls=":", color="#ff7f0e", lw=1.0)),
                       (T_MULTI, dict(ls="--", color="#666666", lw=1.0))])
    return rep


def case_multi_cart_polyline(name, stub, home, arm, poses, make):
    """多路点笛卡尔·折线加球面插值场景：逐段直线 + SLERP、路点先停再走，T=8 s。"""
    z = np.zeros(home.size)
    stub.set_state(home, z)
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        target = [TrajFrame(time=t0 + WP_T[0], pose=poses["w1"]),
                  TrajFrame(time=t0 + WP_T[1], pose=poses["w2"]),
                  TrajFrame(time=t0 + T_MULTI, pose=poses["end"])]
        ok = planner.plan(stub, target)
    rep.add("plan 返回 True", ok is True)
    ts, P, QUAT, VL, VA = sample_pose(planner, t0, T_MULTI + 0.5)
    p_keys = ("start", "w1", "w2", "end")
    p_pts = [np.asarray(poses[k].position, dtype=float) for k in p_keys]
    tb = (0.0, WP_T[0], WP_T[1], T_MULTI)                 # 分段边界时刻（相对 t0）
    for k in range(3):                                    # 三段折线逐段共线检查
        m = (ts - t0 >= tb[k] - 1e-12) & (ts - t0 <= tb[k + 1] + 1e-12)
        dev = float(np.max(line_dev(P[m], p_pts[k], p_pts[k + 1])))
        rep.add(f"段{k + 1}位置在直线上", dev <= TOL_EXACT, f"最大偏离 {fmt(dev)} m")
    for k, wt_s in enumerate(WP_T):                       # 路点位置精确 + 先停再走
        frW = planner.sample(t0 + wt_s)
        dp = float(np.linalg.norm(frW.pose.position - p_pts[k + 1]))
        rep.add(f"路点{k + 1}位置=目标", dp <= TOL_EXACT, f"|Δp|={fmt(dp)}")
        v_stop = max(float(np.linalg.norm(planner.sample(t0 + wt_s - EPS).twist.linear)),
                     float(np.linalg.norm(planner.sample(t0 + wt_s + EPS).twist.linear)))
        rep.add(f"路点{k + 1}先停再走", v_stop <= 1e-6, f"|v|={fmt(v_stop)}")
        dth = quat_angle(planner.sample(t0 + wt_s - EPS).pose.orientation,
                         planner.sample(t0 + wt_s + EPS).pose.orientation)
        rep.add(f"路点{k + 1}姿态连续", dth <= 1e-6, f"Δθ={fmt(dth)}")
    fr0, frE = planner.sample(t0), planner.sample(t0 + T_MULTI)
    rep.add("起点位姿=fkine(home)", vdist(fr0.pose.position, p_pts[0]) <= TOL_EXACT,
            f"|Δp|={fmt(vdist(fr0.pose.position, p_pts[0]))}")
    rep.add("终点位姿=目标",
            vdist(frE.pose.position, p_pts[3]) <= TOL_EXACT
            and quat_angle(frE.pose.orientation, poses["end"].orientation) <= TOL_EXACT,
            f"|Δp|={fmt(vdist(frE.pose.position, p_pts[3]))}")
    check_hold_pose(rep, planner, t0 + T_MULTI, p_pts[3], poses["end"].orientation)
    save_pose_csv(name, t0, ts, P, QUAT, VL, VA)
    plot_pose(name, t0, ts, P, VL, VA, wps=(p_pts[1], p_pts[2]),
              vlines=[(WP_T[0], dict(ls=":", color="#ff7f0e", lw=1.0)),
                      (WP_T[1], dict(ls=":", color="#ff7f0e", lw=1.0)),
                      (T_MULTI, dict(ls="--", color="#666666", lw=1.0))])
    return rep


def refine_nearest(planner, t_lo, t_hi, p_ref, iters=90):
    """三分法求「采样位置距 p_ref 最近」的时刻：返回 (t*, 最小距离)。"""
    lo, hi = float(t_lo), float(t_hi)

    def dist(t):
        return float(np.linalg.norm(np.asarray(planner.sample(t).pose.position, dtype=float)
                                    - p_ref))

    for _ in range(iters):
        m1, m2 = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if dist(m1) < dist(m2):
            hi = m2
        else:
            lo = m1
    tm = 0.5 * (lo + hi)
    return tm, dist(tm)


def case_multi_cart_arc(name, stub, home, arm, poses, make):
    """三帧笛卡尔·圆弧加球面插值场景：直线过渡到 P1、三点定圆走到 P3。"""
    z = np.zeros(home.size)
    stub.set_state(home, z)
    planner = make(name)
    rep = Rep(name)
    with frozen_clock() as t0:
        target = [TrajFrame(time=t0 + WP_T[0], pose=poses["w1"]),
                  TrajFrame(time=None, pose=poses["w2"]),   # 中间帧不参与计时
                  TrajFrame(time=t0 + T_MULTI, pose=poses["end"])]
        ok = planner.plan(stub, target)
    rep.add("plan 返回 True", ok is True)
    ts, P, QUAT, VL, VA = sample_pose(planner, t0, T_MULTI + 0.5)
    p0 = np.asarray(poses["start"].position, dtype=float)
    p1 = np.asarray(poses["w1"].position, dtype=float)
    p2 = np.asarray(poses["w2"].position, dtype=float)
    p3 = np.asarray(poses["end"].position, dtype=float)
    m_line = ts <= t0 + WP_T[0] + 1e-12                    # 过渡段：[t0, t1] 直线到 P1
    dev = float(np.max(line_dev(P[m_line], p0, p1)))
    rep.add("过渡段位置在直线上", dev <= TOL_EXACT, f"最大偏离 {fmt(dev)} m")
    fr1 = planner.sample(t0 + WP_T[0])
    dp1 = float(np.linalg.norm(fr1.pose.position - p1))
    v_stop = float(np.linalg.norm(planner.sample(t0 + WP_T[0] - EPS).twist.linear))
    rep.add("t1 到达 P1（停稳）", dp1 <= TOL_EXACT and v_stop <= 1e-6,
            f"|Δp|={fmt(dp1)}, |v|={fmt(v_stop)}")
    center, radius, normal = fit_circle(p1, p2, p3)
    if center is None:
        rep.add("三点定圆", None, "近共线——按直线退化分支处理")
        m_arc = (ts > t0 + WP_T[0]) & (ts < t0 + T_MULTI)
        dev_arc = float(np.max(line_dev(P[m_arc], p1, p3)))
        rep.add("弧段退化为直线", dev_arc <= TOL_EXACT, f"最大偏离 {fmt(dev_arc)} m")
    else:
        rep.add("圆参数（观察）", None, f"R={radius:.4f} m，法向={np.round(normal, 3).tolist()}")
        m_arc = (ts > t0 + WP_T[0] + EPS) & (ts < t0 + T_MULTI - EPS)
        dev_arc = float(np.max(np.abs(np.linalg.norm(P[m_arc] - center, axis=1) - radius)))
        rep.add("弧段在圆周上", dev_arc <= 1e-6, f"max| |p-c|-R |={fmt(dev_arc)}")
        i2 = int(np.argmin(np.linalg.norm(P - p2, axis=1)))
        t2s, d2 = refine_nearest(planner, ts[max(i2 - 2, 0)], ts[min(i2 + 2, len(ts) - 1)], p2)
        rep.add("途经 P2", d2 <= 1e-6, f"最近距离 {fmt(d2)} m @ t-t0={t2s - t0:.3f}s")
    fr3 = planner.sample(t0 + T_MULTI)
    dp3 = float(np.linalg.norm(fr3.pose.position - p3))
    dth3 = quat_angle(fr3.pose.orientation, poses["end"].orientation)
    rep.add("t3 终点位姿=目标", dp3 <= TOL_EXACT and dth3 <= TOL_EXACT,
            f"|Δp|={fmt(dp3)}, Δθ={fmt(dth3)}")
    dth1 = quat_angle(fr1.pose.orientation, poses["w1"].orientation)
    rep.add("t1 姿态=路点 1 姿态", dth1 <= TOL_EXACT, f"Δθ={fmt(dth1)}")
    check_hold_pose(rep, planner, t0 + T_MULTI, p3, poses["end"].orientation)
    save_pose_csv(name, t0, ts, P, QUAT, VL, VA)
    plot_pose(name, t0, ts, P, VL, VA, wps=(p1, p2),
              vlines=[(WP_T[0], dict(ls=":", color="#ff7f0e", lw=1.0)),
                      (T_MULTI, dict(ls="--", color="#666666", lw=1.0))])
    return rep


# ============================================================
# 主流程：型号加载 → 逐规划器运行场景 → 汇总
# ============================================================
def yaml_specs(model: str) -> dict:
    """解析型号 yaml 的 robotics.trajectory 段 → {注册名: 构造参数}（剥离起搏键）。"""
    with open(CONFIG_DIR / f"{model}.yaml", encoding="utf-8") as f:
        spec = ((yaml.safe_load(f) or {}).get("robotics") or {}).get("trajectory")
    items = spec if isinstance(spec, (list, tuple)) else ([spec] if spec else [])
    out = {}
    for s in items:
        if isinstance(s, str):
            out[s] = {}
        elif isinstance(s, dict):
            out[s.get("name", "")] = {k: v for k, v in s.items() if k not in PACING_KEYS}
    return out


def print_rep(rep: Rep) -> None:
    """打印单规划器的检查明细（✓ 通过 / ✗ 未过 / · 观察）。"""
    print(f"\n◆ {rep.name}")
    for label, ok, detail in rep.rows:
        mark = "✓" if ok is True else ("✗" if ok is False else "·")
        suffix = f"  {detail}" if detail else ""
        print(f"  {mark} {label}{suffix}")


def main() -> None:
    """主流程：逐规划器运行算法验证场景，输出明细、汇总与退出码。"""
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not args:
        print("用法：uv run python test/traj_algo_test.py <型号> [--help]")
        print(f"可用型号：{', '.join(listArm())}")
        sys.exit(1)
    model = args[0]
    if model not in listArm():
        print(f"未知型号 {model}，可用型号：{', '.join(listArm())}")
        sys.exit(1)
    arm = joyArm(model)                                   # 离线创建（不连接硬件）
    home = np.asarray(arm.home_arm, dtype=float)
    stub = StubArm(home, kin=arm)
    specs = yaml_specs(model)

    def make(name):
        """按型号 yaml 条目构造规划器（未配置则缺省无参）。"""
        return REGISTRY[name](**specs.get(name, {}))

    OUT_DIR.mkdir(exist_ok=True)
    trap_spec = specs.get("single_joint_trapezoid_traj_planner", {})
    v_max = np.asarray(trap_spec.get("v_max", np.ones(home.size)), dtype=float)
    a = np.asarray(trap_spec.get("a", np.ones(home.size)), dtype=float)
    poses = cart_poses(arm, home)
    print(f"型号 {model}：n_arm={home.size}，输出目录 {OUT_DIR}")

    reps = []
    for name in PLAN_ORDER:
        if name not in REGISTRY:
            continue
        if name == "single_joint_cubic_traj_planner":
            rep = case_single_joint_poly(name, "cubic", stub, home, make)
        elif name == "single_joint_quintic_traj_planner":
            rep = case_single_joint_poly(name, "quintic", stub, home, make)
        elif name == "single_joint_trapezoid_traj_planner":
            rep = case_single_joint_trapezoid(name, stub, home, make, v_max, a)
        elif name == "single_joint_direct_traj_planner":
            rep = case_single_joint_direct(name, stub, home, make)
        elif name.startswith("multi_joint_"):
            rep = case_multi_joint(name, stub, home, make, v_max, a)
        elif name == "single_cart_ik_cubic_traj_planner":
            rep = case_single_cart_ik_cubic(name, stub, home, arm, poses, make)
        elif name == "single_cart_line_slerp_traj_planner":
            rep = case_single_cart_line_slerp(name, stub, home, arm, poses, make)
        elif name == "multi_cart_ik_heuristic_traj_planner":
            rep = case_multi_cart_ik_heuristic(name, stub, home, arm, poses, make)
        elif name == "multi_cart_polyline_traj_planner":
            rep = case_multi_cart_polyline(name, stub, home, arm, poses, make)
        else:
            rep = case_multi_cart_arc(name, stub, home, arm, poses, make)
        reps.append(rep)
        print_rep(rep)

    print("\n" + "=" * 72)
    print("汇总（通过断言数 / 总数；· 观察行不计）")
    print("=" * 72)
    for rep in reps:
        flags = "；".join(label for label, ok, _ in rep.rows if ok is False)
        print(f"  {rep.name:<46} {rep.n_pass:>2}/{rep.n_all:<2}" + (f"  ✗ {flags}" if flags else ""))
    failed = [r for r in reps if r.n_pass < r.n_all]
    print(f"\n共 {len(reps)} 个规划器：{len(reps) - len(failed)} 个全部通过"
          + (f"，{len(failed)} 个存在未过项" if failed else ""))
    print(f"图与数据已写入：{OUT_DIR}")
    logging.getLogger("joyarm_core").setLevel(logging.ERROR)  # 收尾静默离线 arm 退出噪声
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
