"""
==============================================================================
dynamics 动力学测试分析（双形态：GUI 给人看 / --headless 给 agent 看）
==============================================================================
【功能概要】
    离线测试 dynamics 域求解器（基类 DynamicsSolver 的 cfg 已加载成员，如 pin_dynamics_solver），不连硬件。
    被测成员取 arm.get_dyn_solvers() 全部遍历：逐个 set_dyn_solver 切激活后经 joyArm 数学门面调用，
    每个成员按序四类（性质自检 → 边界鲁棒 → 异常路径 → 交叉对比）执行六项检查：
      ① 【性质自检】质量矩阵 M(q)：6 组固定种子随机位形上验证对称性（max|M−Mᵀ|）与正定性（λ_min > 0）；
      ② 【边界鲁棒】逐关节软下/上限（其余 0）+ 全上/全下限 + 2000 组硬限位内随机状态下，
         M / C·dq / G / idyn 四项输出须全部为有限值；
      ③ 【异常路径】q/dq/ddq 维度为 n−1 时门面须抛 ValueError，并核对消息片段；
      ④ 【交叉对比】RNEA 分解一致性：solve_idyn(q,dq,ddq) 对比 M·ddq + C·dq + G 分项和；
      ⑤ 【交叉对比】静力特例：dq = ddq = 0 时 idyn(q,0,0) 应等于重力项 G(q)；
      ⑥ 【交叉对比】位形对比（观察项）：home / zero / rand 三位形的重力向量 G(q) 与 max|G|。
    两种形态共用同一批检查函数，结论一致，结果表均按成员分行：
      - GUI（默认）：右栏输入 q（dq/ddq 可选）+「计算」+ 四张表（M 特征表 / 鲁棒性与异常路径表 /
        RNEA 分解表 / G 对比表），M / RNEA / G 三表另附「输入」行；无 3D 视图，表格占满全宽；
      - --headless：纯命令行，打印 ①~⑧ 八节表格、分析结论表与断言统计，按结论给退出码。

【原理简介】
    刚体动力学运动方程：τ = M(q)·ddq + C(q,dq)·dq + G(q)。M(q) 是质量（惯量）矩阵，
    理论上恒对称正定；C·dq 是科氏/向心力矩向量；G(q) 是重力力矩项，口径 G = +∂U/∂q
    （U 为重力势能），即静态悬停时电机须输出的补偿力矩。RNEA（递推牛顿-欧拉法）由
    (q,dq,ddq) 直接递推总力矩 τ——"分项求和"与"RNEA 直算"一致即互相印证实现正确；
    dq = ddq = 0 时方程退化为 τ = G。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
    # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync
    # 若 Linux 缺少 libxcb-cursor.so.0 ，则先安装：
    sudo apt-get install -y libxcb-cursor0

    # 2. 运行（离线，无需硬件）
    uv run python test/dyn_test.py <型号> [--headless]   如：rebot_arm_b601_dm

【预期输出】
    GUI：控制台打印检查小结后弹出窗口，四张表启动即填好，改输入点「计算」全部重算刷新。
    --headless：打印 ①~⑧ 八节表格与「断言统计：k/n 项通过」，全过退出码 0、任一未过 1。
==============================================================================
"""

import logging                                           # 收尾时临时静默离线 close 的既有告警
import sys                                               # 解析命令行参数与注入模块搜索路径
import time                                              # 重算耗时统计（perf_counter 计时）
import unicodedata                                       # 终端显示宽度（中文占 2 列），headless 表格对齐
from pathlib import Path                                 # 定位 joyarm_code/ 目录

import numpy as np                                       # 数值计算：向量/矩阵/特征值

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 未安装 joyarm_core 时也可直接运行
from joyarm_core import joyArm, listArm                  # JoyArm 创建入口 + 型号清单
from joyarm_core.utils.limits import rand_within_limits  # 限位内随机采样（显式 rng，固定种子可复现）

HEADLESS = "--headless" in sys.argv                      # 顶层预解析：True 时不导入任何 Qt 模块

# ============================================================
# 全局常量（检查规模、种子与阈值；改动后须同步注释与表头口径）
# ============================================================
N_RAND = 6                                               # 检查 ①④：软限位内随机位形组数（旧版要求 ≥5）
SEED_RAND_Q = 2080                                       # 检查 ①④ 随机位形种子（dynamics 域号段）
SEED_RAND_DQ = 2081                                      # 检查 ④ 随机 dq/ddq 种子（与位形种子区分）
SEED_RAND_POSE = 2082                                    # 检查 ⑤⑥ rand 位形种子（单组软限位内随机）
N_EDGE_RAND = 2000                                       # 检查 ②：硬限位内随机状态组数（另有 2n+2 组限位边界位形）
SEED_EDGE = 2083                                         # 检查 ② 随机种子（先抽全部 q，再逐组抽 dq/ddq）
N_BAD_SHOW = 3                                           # 检查 ② 未通过时展示的非有限状态标签上限
DQ_RANGE = 2.0                                           # 检查 ②④：dq ~ U(−2, 2) rad/s（常见中速）
DDQ_RANGE = 5.0                                          # 检查 ②④：ddq ~ U(−5, 5) rad/s²
EDGE_OUTPUTS = ("M", "C·dq", "G", "idyn")                # 检查 ② 判有限性的四项门面输出（顺序 = 表头列序）
EXC_FRAGMENTS = ("{caller}：{key} 维度 {got}", "期望 {want}")  # 检查 ③ 门面 ValueError 消息须含的片段模板
SYM_TOL = 1e-12                                          # 检查 ① 对称阈值：max|M−Mᵀ|（实现显式对称化）
PD_TOL = 0.0                                             # 检查 ① 正定阈值：λ_min 须严格大于 0
RNEA_TOL = 1e-8                                          # 检查 ④ 分解一致阈值（N·m，机器精度量级）
STATIC_TOL = 1e-12                                       # 检查 ⑤ 静力特例阈值（N·m，同一路 RNEA 应精确相等）
REL_FLOOR = 1e-12                                        # 相对误差分母下限（防 τ≈0 时零除）
BRIEF_W = 96                                             # 异常消息单行摘要宽度（超宽只留尾段）
ROW_H = 26                                               # GUI 表格固定行高（px）：表高 = 表头 + 行数 × 行高
SEP = "=" * 78                                           # 大节分隔线
SUB = "-" * 78                                           # 小节分隔线


# ============================================================
# 格式化与门面助手（两形态共用）
# ============================================================
def fmt_vec(vec, nd: int = 2) -> str:
    """向量格式化为 [+0.12, -0.45, ...]（定宽正负号）。"""
    return "[" + ", ".join(f"{float(v):+.{nd}f}" for v in vec) + "]"


def verdict(ok: bool) -> str:
    """布尔结论转中文。"""
    return "通过" if ok else "未通过"


def mark(ok: bool) -> str:
    """布尔结论转短标记（表格单元用）。"""
    return "✓" if ok else "✗"


def brief(msg, width: int = BRIEF_W) -> str:
    """异常消息单行摘要：折叠换行与多余空白；超宽只留尾段（pinocchio C++ 消息的原因在末尾）。"""
    text = " ".join(str(msg).split())                    # 多行消息压成单行
    return text if len(text) <= width else "……" + text[-width:]


def catch(call):
    """执行无参调用并返回其抛出的异常对象，未抛返回 None（异常路径用例共用，类型判定留给调用方）。"""
    try:
        call()
    except Exception as e:                               # 接什么呈现什么：不预设异常类型
        return e
    return None


def activate_solver(arm, name: str) -> None:
    """门面助手：切 dynamics 域激活求解器为 name；失败抛 RuntimeError（后续检查均经门面）。"""
    if not arm.set_dyn_solver(name):
        raise RuntimeError(f"dyn_test.py - activate_solver：激活 {name!r} 失败（不在 cfg 已加载成员中）")


# ============================================================
# 位形组构造（固定种子，可复现）
# ============================================================
def random_states(arm) -> list:
    """检查 ①④ 的状态组：N_RAND 组软限位内随机 q（种子 SEED_RAND_Q）+ 逐组随机 dq/ddq（种子 SEED_RAND_DQ）。

    :return: [(标签, q, dq, ddq), ...]。
    """
    rng_q = np.random.default_rng(SEED_RAND_Q)          # 位形采样器
    rng_d = np.random.default_rng(SEED_RAND_DQ)         # 速度/加速度采样器
    qs = rand_within_limits(arm.joint_limits_soft_arm, size=N_RAND, rng=rng_q)
    states = []                                          # 状态组收集器
    for i, q in enumerate(qs, start=1):
        dq = rng_d.uniform(-DQ_RANGE, DQ_RANGE, arm.n_arm)     # 先 dq 后 ddq，逐组交替采样
        ddq = rng_d.uniform(-DDQ_RANGE, DDQ_RANGE, arm.n_arm)
        states.append((f"rand-{i}", np.asarray(q, dtype=float), dq, ddq))
    return states


def edge_states(arm) -> tuple:
    """检查 ② 的状态组：限位边界位形 + N_EDGE_RAND 组硬限位内随机位形，逐组配随机 dq/ddq（种子 SEED_EDGE）。

    边界位形 = 每个关节分别取软下限/软上限（其余关节 0）+ 全上限 + 全下限，共 2n + 2 组。

    :return: (状态组 [(标签, q, dq, ddq), ...], 边界位形组数)——状态组前段为边界、后段为随机。
    """
    soft = arm.joint_limits_soft_arm                     # 软限位（边界位形用）
    hard = arm.joint_limits_hard_arm                     # 硬限位（随机采样域）
    n = arm.n_arm                                        # 关节数
    cases = []                                           # [(标签, q), ...]
    for i in range(n):
        for tag, bound in (("软下限", soft.q_min[i]), ("软上限", soft.q_max[i])):
            q = np.zeros(n)                              # 其余关节取 0
            q[i] = bound
            cases.append((f"J{i + 1} {tag}", q))
    cases.append(("全上限", np.asarray(soft.q_max, dtype=float)))
    cases.append(("全下限", np.asarray(soft.q_min, dtype=float)))
    n_edge = len(cases)                                  # 边界位形组数（2n + 2）
    rng = np.random.default_rng(SEED_EDGE)               # 固定种子：先抽全部随机 q，再逐组抽 dq/ddq
    cases += [(f"rand-{k}", np.asarray(q, dtype=float))
              for k, q in enumerate(rand_within_limits(hard, size=N_EDGE_RAND, rng=rng), start=1)]
    states = []                                          # 状态组收集器
    for label, q in cases:
        dq = rng.uniform(-DQ_RANGE, DQ_RANGE, n)         # 先 dq 后 ddq，逐组交替采样
        ddq = rng.uniform(-DDQ_RANGE, DDQ_RANGE, n)
        states.append((label, q, dq, ddq))
    return states, n_edge


def fixed_poses(arm) -> list:
    """检查 ⑤⑥ 的位形组：home / zero / rand（rand 为软限位内单组随机，种子 SEED_RAND_POSE）。

    :return: [(标签, q, 说明), ...]。
    """
    rng = np.random.default_rng(SEED_RAND_POSE)          # rand 位形采样器
    q_rand = rand_within_limits(arm.joint_limits_soft_arm, rng=rng)
    return [("home", np.asarray(arm.home_arm, dtype=float), "cfg 归位位形"),
            ("zero", np.asarray(arm.zero_arm, dtype=float), "全零位形"),
            ("rand", np.asarray(q_rand, dtype=float), f"软限位内随机（种子 {SEED_RAND_POSE}）")]


# ============================================================
# 检查函数层：纯计算，返回结构化结果（GUI 填表与 headless 打表共用）
# 各函数只经门面调用，被测成员由调用方先行 activate_solver 切换
# ============================================================
def check_mass_matrix(arm, states: list) -> dict:
    """检查 ①：逐组 q 求 M(q)，验证对称（max|M−Mᵀ| ≤ SYM_TOL）与正定（λ_min > PD_TOL）。

    :param states: [(标签, q, dq, ddq), ...]（只用 q）。
    :return: {"rows": [{label, asym, lam_min, lam_max, sym_ok, pd_ok}], "max_asym", "min_eig",
              "n_sym", "n_pd", "n", "pass_sym", "pass_pd"}。
    """
    rows = []                                            # 逐组结果
    for label, q, _dq, _ddq in states:
        M = arm.get_mass_matrix(q)                       # 门面 → mass_matrix（CRBA）
        asym = float(np.max(np.abs(M - M.T)))            # 对称偏差
        eigs = np.linalg.eigvalsh(M)                     # 对称阵特征值（升序）
        rows.append({"label": label, "asym": asym, "lam_min": float(eigs[0]), "lam_max": float(eigs[-1]),
                     "sym_ok": asym <= SYM_TOL, "pd_ok": float(eigs[0]) > PD_TOL})
    n_sym = sum(r["sym_ok"] for r in rows)               # 对称通过组数
    n_pd = sum(r["pd_ok"] for r in rows)                 # 正定通过组数
    return {"rows": rows, "max_asym": max(r["asym"] for r in rows),
            "min_eig": min(r["lam_min"] for r in rows), "n_sym": n_sym, "n_pd": n_pd, "n": len(rows),
            "pass_sym": n_sym == len(rows), "pass_pd": n_pd == len(rows)}


def check_edge(arm, states: list, n_edge: int) -> dict:
    """检查 ②：逐组状态求 M / C·dq / G / idyn，四项门面输出须全部为有限值（无 NaN/inf）。

    :param states: [(标签, q, dq, ddq), ...]（前 n_edge 组为限位边界位形，其余为硬限位内随机）。
    :param n_edge: 限位边界位形组数。
    :return: {"n", "n_edge", "n_rand", "n_ok", "finite": {输出名: 全有限组数}, "bad": [非有限状态标签], "pass"}。
    """
    finite = dict.fromkeys(EDGE_OUTPUTS, 0)              # 各输出全有限的组数
    bad = []                                             # 存在非有限输出的状态标签
    for label, q, dq, ddq in states:
        outs = (arm.get_mass_matrix(q), arm.get_coriolis(q, dq), arm.get_gravity(q),
                arm.solve_idyn(q, dq, ddq))              # 顺序同 EDGE_OUTPUTS
        flags = [bool(np.all(np.isfinite(out))) for out in outs]  # 逐输出有限性
        for tag, ok in zip(EDGE_OUTPUTS, flags):
            finite[tag] += ok
        if not all(flags):
            bad.append(label)
    n = len(states)                                      # 状态组总数
    return {"n": n, "n_edge": n_edge, "n_rand": n - n_edge, "n_ok": n - len(bad), "finite": finite,
            "bad": bad, "pass": not bad}


def check_exceptions(arm) -> dict:
    """检查 ③：维度错误（n−1 维向量）经门面须抛 ValueError，且消息含 EXC_FRAGMENTS 各片段。

    断言用例取门面先校验再分发的两个方法——get_mass_matrix 的 q、solve_idyn 的 q/dq/ddq，
    异常与所切求解器无关；get_coriolis / get_gravity 门面不校验维度，异常类型与消息由求解器
    实现决定，只如实记录为观察用例（ok=None，不计断言）。本域门面无 frame 参数，无「未知 frame」用例。

    :return: {"rows": [{label, ok, mark, detail}], "n_ok", "n", "pass"}（n_ok / n 只计断言用例）。
    """
    n = arm.n_arm                                        # 关节数
    good, bad = np.zeros(n), np.zeros(n - 1)             # 合法向量 / 维度错误向量（len = n−1）
    asserted = [("get_mass_matrix", "q", lambda: arm.get_mass_matrix(bad)),
                ("solve_idyn", "q", lambda: arm.solve_idyn(bad, good, good)),
                ("solve_idyn", "dq", lambda: arm.solve_idyn(good, bad, good)),
                ("solve_idyn", "ddq", lambda: arm.solve_idyn(good, good, bad))]  # (门面方法, 出错向量, 调用)
    observed = [("get_coriolis", "q", lambda: arm.get_coriolis(bad, good)),
                ("get_gravity", "q", lambda: arm.get_gravity(bad))]  # 门面不校验维度的两个方法
    rows = []                                            # 逐用例结果
    for caller, key, call in asserted:
        err = catch(call)                                # 实测异常（None = 未抛）
        frags = [f.format(caller=caller, key=key, got=n - 1, want=n) for f in EXC_FRAGMENTS]
        missing = [f for f in frags if f not in str(err)]  # 消息中缺失的片段
        if err is None:
            ok, detail = False, "未抛异常（非预期）"
        elif not isinstance(err, ValueError):
            ok, detail = False, f"{type(err).__name__}（应为 ValueError）：{brief(err)}"
        else:
            ok = not missing
            detail = f"ValueError：{brief(err)}" + ("" if ok else f"（缺消息片段 {missing}）")
        rows.append({"label": f"{caller}（{key} 维度 n−1）", "ok": ok, "mark": mark(ok), "detail": detail})
    for caller, key, call in observed:
        err = catch(call)                                # 实测异常（None = 未抛）
        detail = ("未抛异常（门面与求解器均未拦截）" if err is None
                  else f"{type(err).__name__}（求解器实现抛出）：{brief(err)}")
        rows.append({"label": f"{caller}（{key} 维度 n−1）", "ok": None, "mark": "观察", "detail": detail})
    flags = [row["ok"] for row in rows if row["ok"] is not None]  # 仅断言用例
    return {"rows": rows, "n_ok": sum(flags), "n": len(flags), "pass": all(flags)}


def check_rnea(arm, states: list) -> dict:
    """检查 ④：idyn(q,dq,ddq) 对比分项和 M·ddq + coriolis(q,dq) + gravity(q)。

    get_coriolis 返回向量 C(q,q̇)q̇（基类契约），故三项直接相加。

    :param states: [(标签, q, dq, ddq), ...]。
    :return: {"rows": [{label, tau_max, sum_max, err, rel, ok}], "max_err", "max_rel", "n_ok", "n", "pass"}。
    """
    rows = []                                            # 逐组结果
    for label, q, dq, ddq in states:
        tau = arm.solve_idyn(q, dq, ddq)                 # RNEA 直算总力矩
        tau_sum = arm.get_mass_matrix(q) @ ddq + arm.get_coriolis(q, dq) + arm.get_gravity(q)  # 分项和
        err = float(np.max(np.abs(tau - tau_sum)))       # 最大绝对误差
        tau_max = float(np.max(np.abs(tau)))             # 力矩幅值（相对误差分母）
        rows.append({"label": label, "tau_max": tau_max, "sum_max": float(np.max(np.abs(tau_sum))),
                     "err": err, "rel": err / max(tau_max, REL_FLOOR), "ok": err <= RNEA_TOL})
    n_ok = sum(r["ok"] for r in rows)                    # 一致组数
    return {"rows": rows, "max_err": max(r["err"] for r in rows), "max_rel": max(r["rel"] for r in rows),
            "n_ok": n_ok, "n": len(rows), "pass": n_ok == len(rows)}


def check_static(arm, poses: list) -> dict:
    """检查 ⑤：dq = ddq = 0 时 idyn(q,0,0) 与 gravity(q) 之差 ≤ STATIC_TOL。

    :param poses: [(标签, q, 说明), ...]。
    :return: {"rows": [{label, err, ok}], "max_err", "n_ok", "n", "pass"}。
    """
    zeros = np.zeros(arm.n_arm)                          # 零速度/零加速度
    rows = []                                            # 逐位形结果
    for label, q, _note in poses:
        err = float(np.max(np.abs(arm.solve_idyn(q, zeros, zeros) - arm.get_gravity(q))))
        rows.append({"label": label, "err": err, "ok": err <= STATIC_TOL})
    n_ok = sum(r["ok"] for r in rows)                    # 通过位形数
    return {"rows": rows, "max_err": max(r["err"] for r in rows), "n_ok": n_ok, "n": len(rows),
            "pass": n_ok == len(rows)}


def gravity_compare(arm, poses: list) -> dict:
    """检查 ⑥（观察项）：逐位形求 G(q) 与 max|G|。

    :param poses: [(标签, q, 说明), ...]。
    :return: {"rows": [{label, note, q, g, peak}]}。
    """
    rows = []                                            # 逐位形结果
    for label, q, note in poses:
        g = np.asarray(arm.get_gravity(q), dtype=float)  # 重力力矩向量
        rows.append({"label": label, "note": note, "q": q, "g": g, "peak": float(np.max(np.abs(g)))})
    return {"rows": rows}


def run_all_checks(arm, names: list, states: list, poses: list) -> dict:
    """逐成员切激活后跑全部六项检查（两形态唯一入口），结束后恢复进入时的激活项。

    :param names: 被测 dynamics 求解器注册名列表（arm.get_dyn_solvers()，cfg 已加载成员）。
    :param states: 检查 ①④ 状态组 [(标签, q, dq, ddq), ...]。
    :param poses: 检查 ⑤⑥ 位形组 [(标签, q, 说明), ...]。
    :return: {注册名: {"mass", "edge", "exc", "rnea", "static", "gravity"}}（键序 = names 顺序）。
    """
    edges, n_edge = edge_states(arm)                     # 检查 ② 状态组（与成员无关，构造一次）
    origin = arm.get_activated_dyn_solver()              # 进入时的激活项（cfg 激活项），检查后恢复
    results = {}                                         # {注册名: 六项结果}
    try:
        for name in names:
            activate_solver(arm, name)                   # 切激活：其后门面调用全部分发到 name
            results[name] = {"mass": check_mass_matrix(arm, states), "edge": check_edge(arm, edges, n_edge),
                             "exc": check_exceptions(arm), "rnea": check_rnea(arm, states),
                             "static": check_static(arm, poses), "gravity": gravity_compare(arm, poses)}
    finally:
        arm.set_dyn_solver(origin)                       # 恢复激活项：测试不改变 arm 的激活状态
    return results


def edge_cells(e: dict) -> list:
    """检查 ② 结果的表格单元（两形态共用）：[状态组数说明, 四项输出各自「全有限组数/总组数」]。"""
    return [f"{e['n']}（边界 {e['n_edge']} + 随机 {e['n_rand']}）",
            *(f"{e['finite'][tag]}/{e['n']}" for tag in EDGE_OUTPUTS)]


def conclusion_rows(results: dict) -> list:
    """汇总分析结论（逐成员七行）：[(求解器, 检查项, 关键数值, 结论文字, 是否通过 | None=观察项), ...]。"""
    rows = []                                            # 结论行收集器
    for name, res in results.items():
        m, e, x = res["mass"], res["edge"], res["exc"]   # 局部别名：检查 ①②③
        r, s, g = res["rnea"], res["static"], res["gravity"]  # 局部别名：检查 ④⑤⑥
        peaks = " / ".join(f"{row['label']}: {row['peak']:.2f}" for row in g["rows"]) + " (N·m)"
        rows += [
            (name, "质量矩阵对称性", f"{m['n_sym']}/{m['n']} 组，最差 max|M−Mᵀ| = {m['max_asym']:.2e}",
             verdict(m["pass_sym"]), m["pass_sym"]),
            (name, "质量矩阵正定性", f"{m['n_pd']}/{m['n']} 组，最小 λ_min = {m['min_eig']:.3e}",
             verdict(m["pass_pd"]), m["pass_pd"]),
            (name, "边界+随机鲁棒性", f"{e['n_ok']}/{e['n']} 组四项输出全有限"
             f"（边界 {e['n_edge']} + 随机 {e['n_rand']}）", verdict(e["pass"]), e["pass"]),
            (name, "异常路径（维度错误）", f"{x['n_ok']}/{x['n']} 例抛 ValueError 且消息片段齐全",
             verdict(x["pass"]), x["pass"]),
            (name, "RNEA 分解一致性", f"{r['n_ok']}/{r['n']} 组，max|Δτ| = {r['max_err']:.2e} N·m"
             f"（相对 {r['max_rel']:.2e}）", verdict(r["pass"]), r["pass"]),
            (name, "静力特例 idyn==G", f"{s['n_ok']}/{s['n']} 位形，max|idyn(q,0,0) − G| = "
             f"{s['max_err']:.2e} N·m", verdict(s["pass"]), s["pass"]),
            (name, "重力位形对比", peaks, "观察项", None),
        ]
    return rows


def assertion_stats(rows: list) -> tuple:
    """断言统计：(通过数 k, 断言总数 n)；观察项（None）不计入。"""
    flags = [ok for *_rest, ok in rows if ok is not None]  # 仅断言项
    return sum(flags), len(flags)


# ============================================================
# headless 形态：纯命令行打表（零 Qt 依赖）
# ============================================================
def disp_width(text: str) -> int:
    """终端显示宽度：全角字符按 2 列、半角按 1 列。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def pad(text: str, width: int) -> str:
    """按显示宽度右补空格（含中文表头的表格对齐）。"""
    return text + " " * max(0, width - disp_width(text))


def print_table(headers: list, rows: list) -> None:
    """打印列对齐表格：列宽 = 表头与单元格显示宽度最大值，列间两空格。"""
    widths = [max(disp_width(h), *(disp_width(r[i]) for r in rows)) for i, h in enumerate(headers)]
    print("  ".join(pad(h, w) for h, w in zip(headers, widths)).rstrip())
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(pad(c, w) for c, w in zip(row, widths)).rstrip())


def member_rows(results: dict, key: str, cells) -> list:
    """按成员展开某项检查的明细行：[[求解器, *cells(明细行)], ...]（多成员时结果表按成员分行）。"""
    return [[name, *cells(x)] for name, res in results.items() for x in res[key]["rows"]]


def run_headless(arm, model: str) -> bool:
    """headless 主流程：①~⑧ 八节打表 + 断言统计；返回是否全部断言通过。"""
    names = arm.get_dyn_solvers()                        # 被测成员 = cfg 已加载的全部求解器（已排序）
    active = arm.get_activated_dyn_solver()              # cfg 激活项（域信息展示用，检查后保持不变）
    n = arm.n_arm                                        # 关节数
    t0 = time.perf_counter()                             # 计时起点
    states = random_states(arm)                          # 检查 ①④ 状态组
    results = run_all_checks(arm, names, states, fixed_poses(arm))
    e0 = results[names[0]]["edge"]                       # 检查 ② 规模信息与成员无关，取首成员

    print(SEP)
    print(f"① 模型与 dynamics 域求解器（型号 {model}，离线创建，不连接硬件）")
    print(f"   关节数 n_arm = {n}；关节名（顺序 = q 向量顺序）：{arm.get_joint_names_arm('all')}")
    print(f"   被测成员（arm.get_dyn_solvers()，cfg 已加载，共 {len(names)} 个）：{names}；cfg 激活项：{active}")
    print("   取法：逐个 set_dyn_solver 切激活后经数学门面调用，每个成员执行全部检查，结果表按成员分行。")
    print("   数学门面 → DynamicsSolver 基类接口：solve_idyn→idyn、get_mass_matrix→mass_matrix、")
    print("   get_coriolis→coriolis、get_gravity→gravity（门面把调用转发给激活的求解器）")
    print(f"   随机种子：位形 {SEED_RAND_Q} / dq·ddq {SEED_RAND_DQ} / rand 位形 {SEED_RAND_POSE} / "
          f"边界鲁棒 {SEED_EDGE}（结果可复现）")

    print(SEP)
    print(f"② 【性质自检】质量矩阵 M(q)：对称性（max|M−Mᵀ| ≤ {SYM_TOL:.0e}）与正定性（λ_min > {PD_TOL:.0f}），"
          f"{len(states)} 组随机位形")
    print(SUB)
    print_table(["求解器", "位形", "max|M−Mᵀ|", "λ_min(M)", "λ_max(M)", "对称", "正定"],
                member_rows(results, "mass", lambda x: [x["label"], f"{x['asym']:.2e}", f"{x['lam_min']:.3e}",
                                                        f"{x['lam_max']:.3e}", mark(x["sym_ok"]), mark(x["pd_ok"])]))
    print(SUB)
    for name in names:
        m = results[name]["mass"]                        # 本成员检查 ① 结果
        print(f"小结 [{name}]：{m['n_sym']}/{m['n']} 组对称（最差 {m['max_asym']:.2e}）；"
              f"{m['n_pd']}/{m['n']} 组正定（最小 λ_min = {m['min_eig']:.3e}）")

    print(SEP)
    print("③ 【边界鲁棒】限位边界 + 随机状态下，M / C·dq / G / idyn 四项门面输出须全部为有限值（无 NaN/inf）")
    print(SUB)
    print(f"   边界位形 {e0['n_edge']} 组：每个关节分别取软下限/软上限（其余关节 0）+ 全上限 + 全下限；")
    print(f"   随机位形 {e0['n_rand']} 组：硬限位内均匀采样（种子 {SEED_EDGE}）；各组另配 "
          f"dq ~ U(−{DQ_RANGE:g}, {DQ_RANGE:g}) rad/s、ddq ~ U(−{DDQ_RANGE:g}, {DDQ_RANGE:g}) rad/s²。")
    print(SUB)
    print_table(["求解器", "状态组数", *(f"{tag} 全有限" for tag in EDGE_OUTPUTS), "判定"],
                [[name, *edge_cells(results[name]["edge"]), mark(results[name]["edge"]["pass"])] for name in names])
    print(SUB)
    for name in names:
        e = results[name]["edge"]                        # 本成员检查 ② 结果
        tail = "" if e["pass"] else f"；首批非有限状态：{e['bad'][:N_BAD_SHOW]}"
        print(f"小结 [{name}]：{e['n_ok']}/{e['n']} 组四项输出全有限{tail}")

    print(SEP)
    print("④ 【异常路径】维度错误（n−1 维向量）经门面须抛 ValueError，并核对消息片段")
    print(SUB)
    print("   断言用例：get_mass_matrix 的 q、solve_idyn 的 q/dq/ddq（门面先校验再分发，与所切求解器无关），")
    print(f"   消息须含「<方法名>：<向量名> 维度 {n - 1}」与「期望 {n}」两个片段；")
    print("   观察用例：get_coriolis / get_gravity 门面不校验维度，异常由求解器实现决定，如实记录、不计断言。")
    print("   本域门面无 frame 参数，「未知 frame」用例不适用。")
    print(SUB)
    print_table(["求解器", "用例", "判定", "实测"],
                member_rows(results, "exc", lambda x: [x["label"], x["mark"], x["detail"]]))
    print(SUB)
    for name in names:
        x = results[name]["exc"]                         # 本成员检查 ③ 结果
        print(f"小结 [{name}]：{x['n_ok']}/{x['n']} 例断言用例抛 ValueError 且消息片段齐全")

    print(SEP)
    print("⑤ 【交叉对比】RNEA 分解一致性：solve_idyn(q,dq,ddq) 对比 M(q)·ddq + C(q,dq)·dq + G(q)")
    print(SUB)
    print(f"   采样：同 ② 位形，dq ~ U(−{DQ_RANGE:g}, {DQ_RANGE:g}) rad/s、ddq ~ U(−{DDQ_RANGE:g}, "
          f"{DDQ_RANGE:g}) rad/s²")
    print("   口径：get_coriolis 返回科氏/向心力矩向量 C(q,dq)·dq（形状 (n,)），而非 C 矩阵本身，")
    print("   故分项和直接三项相加。")
    print(SUB)
    print_table(["求解器", "位形", "max|τ_RNEA| (N·m)", "max|τ_分项和| (N·m)", "max|Δτ| (N·m)", "相对误差", "判定"],
                member_rows(results, "rnea", lambda x: [x["label"], f"{x['tau_max']:.3f}", f"{x['sum_max']:.3f}",
                                                        f"{x['err']:.2e}", f"{x['rel']:.2e}", mark(x["ok"])]))
    print(SUB)
    for name in names:
        r = results[name]["rnea"]                        # 本成员检查 ④ 结果
        print(f"小结 [{name}]：{r['n_ok']}/{r['n']} 组在容差 {RNEA_TOL:.0e} N·m 内一致"
              f"（最大绝对误差 {r['max_err']:.2e} N·m，最大相对误差 {r['max_rel']:.2e}）")

    print(SEP)
    print("⑥ 【交叉对比】静力特例：dq = ddq = 0 时，solve_idyn(q, 0, 0) 应等于 get_gravity(q)")
    print(SUB)
    print("   重力符号口径：G = +∂U/∂q（U 为重力势能）——运动方程 τ = M·ddq + C·dq + G 中，")
    print("   G 是静态悬停时电机为抵消重力必须输出的补偿力矩（dq=ddq=0 ⇒ τ = G）。")
    print(SUB)
    print_table(["求解器", "位形", "max|idyn(q,0,0) − G(q)| (N·m)", "判定"],
                member_rows(results, "static", lambda x: [x["label"], f"{x['err']:.2e}", mark(x["ok"])]))
    print(SUB)
    for name in names:
        s = results[name]["static"]                      # 本成员检查 ⑤ 结果
        print(f"小结 [{name}]：{s['n_ok']}/{s['n']} 个位形在容差 {STATIC_TOL:.0e} N·m 内 idyn == G"
              f"（最大误差 {s['max_err']:.2e} N·m）")

    print(SEP)
    print("⑦ 【交叉对比】重力力矩对比（观察项）：home / zero / rand 位形下的 G(q)")
    print(SUB)
    print_table(["求解器", "位形", "说明", "关节角 q (rad)", "重力矩 G(q) (N·m)", "max|G| (N·m)"],
                member_rows(results, "gravity", lambda x: [x["label"], x["note"], fmt_vec(x["q"]), fmt_vec(x["g"]),
                                                           f"{x['peak']:.3f}"]))
    print(SUB)
    print("观察：不同位形连杆伸展方向不同，重力对各关节的负载差异显著——重力补偿前馈")
    print("      是真机控制中力矩的主要来源之一（对应本表 G(q)）。")

    rows = conclusion_rows(results)                      # 结论表数据（逐成员）
    k, total = assertion_stats(rows)                     # 断言统计
    print(SEP)
    print("⑧ 分析结论")
    print(SUB)
    print_table(["求解器", "检查项", "关键数值", "结论"],
                [[name, item, value, text] for name, item, value, text, _ok in rows])
    print(SUB)
    print(f"断言统计：{k}/{total} 项通过（{len(names)} 个成员 × 每成员 {total // len(names)} 项，"
          f"用时 {time.perf_counter() - t0:.2f} s）")
    print(SEP)
    return k == total


# ============================================================
# GUI 形态（仅非 headless 时导入 Qt 并定义；本域无 3D，右栏全宽）
# ============================================================
if not HEADLESS:
    from PySide6.QtCore import QEvent, Qt                # Qt 事件类型/对齐常量
    from PySide6.QtWidgets import (                      # Qt 部件：窗口/布局/输入框/表格
        QApplication, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
        QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    )

    def fit_table_height(table: QTableWidget) -> None:
        """表高精确贴合内容：固定行高，表高 = 表头 + 全部行 + 边框，关闭竖向滚动条。

        须在行数定死后调用，且此后行数不变（与 fkine_test.py 同法）。
        """
        vh = table.verticalHeader()                      # 行表头（已隐藏，只用其行高设置）
        vh.setSectionResizeMode(QHeaderView.Fixed)
        vh.setDefaultSectionSize(ROW_H)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                             + table.rowCount() * ROW_H + table.frameWidth() * 2 + 2)

    def centered_item(text: str) -> QTableWidgetItem:
        """新建居中对齐的只读单元格。"""
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignCenter)
        return item

    class DynTestWindow(QMainWindow):
        """dynamics 交互测试主窗口：启动即全量检查填四表（按成员分行），「计算」按输入全量重算。"""

        MASS_HEADERS = ("求解器", "位形", "max|M−Mᵀ|", "λ_min(M)", "λ_max(M)", "对称", "正定")
        EDGE_HEADERS = ("求解器", "状态组数", *(f"{tag} 全有限" for tag in EDGE_OUTPUTS), "鲁棒性判定",
                        "异常路径（维度错误）")
        RNEA_HEADERS = ("求解器", "位形", "max|τ_RNEA| (N·m)", "max|τ_分项和| (N·m)", "max|Δτ| (N·m)",
                        "相对误差", "判定")
        GRAV_HEADERS = ("求解器", "位形", "说明", "关节角 q (rad)", "重力矩 G(q) (N·m)", "max|G| (N·m)",
                        "max|idyn(q,0,0) − G| (N·m)", "静力判定")

        def __init__(self, arm, model: str):
            """构建窗口并完成启动检查（百毫秒级同步执行）。

            :param arm: 离线 JoyArm 对象。
            :param model: 型号名。
            """
            super().__init__()
            self._arm = arm                              # 离线 JoyArm 对象（全部求解经其门面）
            self._model = model                          # 型号名（窗口标题）
            self._names = arm.get_dyn_solvers()          # 被测成员 = cfg 已加载的全部求解器（已排序）
            n = arm.n_arm                                # 关节数
            self._q_in, self._dq_in, self._ddq_in = np.zeros(n), np.zeros(n), np.zeros(n)  # 当前生效输入
            self._n_state = N_RAND + 1                   # 表 1/3 每成员数据行：随机组 + 输入行
            self._n_pose = len(fixed_poses(arm)) + 1     # 表 4 每成员数据行：home/zero/rand + 输入行
            self.setWindowTitle(f"dynamics 动力学交互测试（{model}）")
            self.resize(1500, 920)
            print(SEP)
            print(f"dynamics 动力学交互测试：型号 {model}（离线，无需硬件）")
            print(f"   n_arm={n}，被测成员（arm.get_dyn_solvers()，逐个切激活经门面调用）：{self._names}，"
                  f"cfg 激活项：{arm.get_activated_dyn_solver()}")
            self._build_ui()
            self._recompute_all(verbose=True)

        # ---------------- UI 构建 ----------------
        def _build_ui(self) -> None:
            """搭建界面：无 3D，右栏 QScrollArea 占满全宽（输入 + 四表 + 底部留白）。"""
            central = QWidget()                          # 中央部件
            self.setCentralWidget(central)
            h = QHBoxLayout(central)                     # 与蓝本同构的横向布局（本域仅右栏）
            right = QWidget()                            # 右栏容器
            rv = QVBoxLayout(right)                      # 自上而下：输入 / 表 1 / 表 2 / 表 3 / 表 4
            n_mem = len(self._names)                     # 成员数（表 1/3/4 按成员分块，表 2 每成员一行）
            rv.addWidget(self._build_input_group())
            self.mass_table = self._make_table(rv, "M 特征表（检查 ①：对称 + 正定）", self.MASS_HEADERS,
                                               n_mem * (self._n_state + 1), block=self._n_state + 1, n_fit=2)
            self.edge_table = self._make_table(rv, "鲁棒性与异常路径表（检查 ②：边界+随机状态输出全有限；"
                                               "检查 ③：维度错误抛 ValueError，详情见悬浮提示）",
                                               self.EDGE_HEADERS, n_mem)
            self.rnea_table = self._make_table(rv, "RNEA 分解表（检查 ④：idyn vs M·ddq + C·dq + G）",
                                               self.RNEA_HEADERS, n_mem * (self._n_state + 1),
                                               block=self._n_state + 1, n_fit=2)
            self.grav_table = self._make_table(rv, "G 对比表（检查 ⑤ 静力特例 + ⑥ 位形对比）", self.GRAV_HEADERS,
                                               n_mem * (self._n_pose + 1), block=self._n_pose + 1, n_fit=2)
            rv.addStretch(1)                             # 表高贴合内容，余量留底部
            scroll = QScrollArea()                       # 总高超窗时整栏滚动
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidget(right)
            h.addWidget(scroll, 1)

        def _build_input_group(self) -> QGroupBox:
            """输入区：q / dq / ddq 三行（dq、ddq 可留空 = 零向量）+「计算」+ 提示与断言统计。"""
            box = QGroupBox("状态输入（单位 rad、rad/s、rad/s²，逗号分隔）")
            v = QVBoxLayout(box)                         # 分组内纵向布局
            n = self._arm.n_arm                          # 关节数
            self.q_edit = self._add_input_row(v, f"q（{n} 个）:", ", ".join(["0"] * n), "关节角，必填")
            self.dq_edit = self._add_input_row(v, "dq（可选）:", "", "留空 = 零速度")
            self.ddq_edit = self._add_input_row(v, "ddq（可选）:", "", "留空 = 零加速度")
            self.calc_btn = QPushButton("计算")          # 触发全部重算
            self.calc_btn.clicked.connect(self._on_compute)
            v.addWidget(self.calc_btn)
            self.hint = QLabel("启动检查完成，「输入」行为全零状态；修改输入后点击「计算」全部重算。")
            self.hint.setWordWrap(True)
            v.addWidget(self.hint)
            self.stat_label = QLabel("断言统计：—")     # 逐成员断言汇总（与 headless 结论表同源）
            self.stat_label.setWordWrap(True)
            v.addWidget(self.stat_label)
            return box

        @staticmethod
        def _add_input_row(v: QVBoxLayout, label: str, text: str, placeholder: str) -> QLineEdit:
            """新增一行「标签 + 输入框」并返回输入框。"""
            row = QHBoxLayout()                          # 单行横向布局
            tag = QLabel(label)                          # 行标签
            tag.setMinimumWidth(90)
            row.addWidget(tag)
            edit = QLineEdit(text)                       # 输入框
            edit.setPlaceholderText(placeholder)
            row.addWidget(edit, 1)
            v.addLayout(row)
            return edit

        @staticmethod
        def _make_table(parent_layout: QVBoxLayout, title: str, headers: tuple, n_rows: int,
                        block: int = 0, n_fit: int = 1) -> QTableWidget:
            """建一张只读结果表（QGroupBox 包裹）：前 n_fit 列贴合内容其余等宽、「—」占位、定高。

            :param n_rows: 总行数 = 成员数 × 每成员行数。
            :param block: 每成员块的行数（数据行 + 汇总行），块末汇总行加粗；0 = 每成员一行、无汇总行。
            :param n_fit: 贴合内容的前导列数（求解器列 / 位形列）。
            """
            box = QGroupBox(title)                       # 分组框
            v = QVBoxLayout(box)
            table = QTableWidget(n_rows, len(headers))   # 行数终身不变（fit_table_height 前提）
            table.setHorizontalHeaderLabels(headers)
            table.verticalHeader().setVisible(False)
            table.setEditTriggers(QTableWidget.NoEditTriggers)
            header = table.horizontalHeader()            # 逐列伸缩模式
            for c in range(len(headers)):
                header.setSectionResizeMode(c, QHeaderView.ResizeToContents if c < n_fit else QHeaderView.Stretch)
            for r in range(n_rows):
                for c in range(len(headers)):
                    table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            for r in (range(block - 1, n_rows, block) if block > 0 else ()):  # 各成员块末行（汇总）加粗
                for c in range(len(headers)):
                    cell = table.item(r, c)
                    font = cell.font()
                    font.setBold(True)
                    cell.setFont(font)
            fit_table_height(table)
            v.addWidget(table)
            parent_layout.addWidget(box)
            return table

        # ---------------- 全量重算（启动与「计算」同一路径） ----------------
        def _recompute_all(self, verbose: bool = True) -> None:
            """按当前输入逐成员重算全部检查并填四表：与输入无关的检查也一并重算（防过期数据）。"""
            t0 = time.perf_counter()                     # 计时起点
            states = random_states(self._arm) + [("输入", self._q_in, self._dq_in, self._ddq_in)]
            poses = fixed_poses(self._arm) + [("输入", self._q_in, "界面输入 q")]
            results = run_all_checks(self._arm, self._names, states, poses)
            self._fill_mass(results)
            self._fill_edge(results)
            self._fill_rnea(results)
            self._fill_grav(results)
            rows = conclusion_rows(results)              # 与 headless ⑧ 同源
            k, n = assertion_stats(rows)
            briefs = {name: [] for name in self._names}  # {求解器: [「检查项 结论」, ...]}（仅断言项）
            for name, item, _value, text, ok in rows:
                if ok is not None:
                    briefs[name].append(f"{item} {text}")
            self.stat_label.setText(f"断言统计：{k}/{n} 项通过（"
                                    + "；".join(f"{name}：{'、'.join(v)}" for name, v in briefs.items()) + "）")
            self.stat_label.setStyleSheet("" if k == n else "color: #dc2626;")
            if verbose:
                for name, item, value, text, _ok in rows:
                    print(f"   [{name}] {item}：{value} → {text}")
            print(f"   {'启动检查' if verbose else '重算'}完成：断言统计 {k}/{n} 项通过，"
                  f"用时 {time.perf_counter() - t0:.3f} s")

        def _fill_mass(self, results: dict) -> None:
            """填 M 特征表：按成员分块，块内逐组数据行 + 汇总行。"""
            for b, (name, res) in enumerate(results.items()):
                m = res["mass"]                          # 本成员检查 ① 结果
                base = b * (m["n"] + 1)                  # 本成员块首行号
                for r, x in enumerate(m["rows"]):
                    self._set_row(self.mass_table, base + r,
                                  [name, x["label"], f"{x['asym']:.2e}", f"{x['lam_min']:.3e}",
                                   f"{x['lam_max']:.3e}", mark(x["sym_ok"]), mark(x["pd_ok"])])
                self._set_row(self.mass_table, base + m["n"],
                              [name, f"汇总（{m['n']} 组）", f"最差 {m['max_asym']:.2e}",
                               f"最小 {m['min_eig']:.3e}", "—", f"{m['n_sym']}/{m['n']} {verdict(m['pass_sym'])}",
                               f"{m['n_pd']}/{m['n']} {verdict(m['pass_pd'])}"])

        def _fill_edge(self, results: dict) -> None:
            """填鲁棒性与异常路径表：每成员一行；非有限状态标签与异常路径逐用例实测进悬浮提示。"""
            c_exc = len(self.EDGE_HEADERS) - 1           # 异常路径列号（末列；其前一列为鲁棒性判定）
            for r, (name, res) in enumerate(results.items()):
                e, x = res["edge"], res["exc"]           # 本成员检查 ②③ 结果
                self._set_row(self.edge_table, r, [name, *edge_cells(e), f"{e['n_ok']}/{e['n']} {verdict(e['pass'])}",
                                                   f"{x['n_ok']}/{x['n']} {verdict(x['pass'])}"])
                if e["bad"]:                             # 未通过时提示首批非有限状态
                    self.edge_table.item(r, c_exc - 1).setToolTip(
                        "首批非有限状态：" + "、".join(e["bad"][:N_BAD_SHOW]))
                self.edge_table.item(r, c_exc).setToolTip(
                    "\n".join(f"{case['mark']} {case['label']} → {case['detail']}" for case in x["rows"]))

        def _fill_rnea(self, results: dict) -> None:
            """填 RNEA 分解表：按成员分块，块内逐组数据行 + 汇总行。"""
            for b, (name, res) in enumerate(results.items()):
                rr = res["rnea"]                         # 本成员检查 ④ 结果
                base = b * (rr["n"] + 1)                 # 本成员块首行号
                for r, x in enumerate(rr["rows"]):
                    self._set_row(self.rnea_table, base + r,
                                  [name, x["label"], f"{x['tau_max']:.3f}", f"{x['sum_max']:.3f}",
                                   f"{x['err']:.2e}", f"{x['rel']:.2e}", mark(x["ok"])])
                self._set_row(self.rnea_table, base + rr["n"],
                              [name, f"汇总（{rr['n']} 组）", "—", "—", f"最大 {rr['max_err']:.2e}",
                               f"最大 {rr['max_rel']:.2e}", f"{rr['n_ok']}/{rr['n']} {verdict(rr['pass'])}"])

        def _fill_grav(self, results: dict) -> None:
            """填 G 对比表：按成员分块，块内逐位形 G 向量 + 静力差，块末行汇总静力特例结论。"""
            for b, (name, res) in enumerate(results.items()):
                g, s = res["gravity"], res["static"]     # 本成员检查 ⑥⑤ 结果
                base = b * (s["n"] + 1)                  # 本成员块首行号
                for r, (x, st) in enumerate(zip(g["rows"], s["rows"])):
                    self._set_row(self.grav_table, base + r,
                                  [name, x["label"], x["note"], fmt_vec(x["q"]), fmt_vec(x["g"]),
                                   f"{x['peak']:.3f}", f"{st['err']:.2e}", mark(st["ok"])])
                self._set_row(self.grav_table, base + s["n"],
                              [name, f"汇总（{s['n']} 位形）", "—", "—", "—",
                               f"最大 {max(x['peak'] for x in g['rows']):.3f}", f"最大 {s['max_err']:.2e}",
                               f"{s['n_ok']}/{s['n']} {verdict(s['pass'])}"])

        @staticmethod
        def _set_row(table: QTableWidget, row: int, texts: list) -> None:
            """整行写入（单元格已预建居中项，只改文本与悬浮提示）。"""
            for c, text in enumerate(texts):
                item = table.item(row, c)
                item.setText(text)
                item.setToolTip(text)

        # ---------------- 「计算」按钮 ----------------
        def _on_compute(self) -> None:
            """「计算」：解析 q/dq/ddq（非法 → 红字提示、不刷新）→ 全部重算刷新四表。"""
            n = self._arm.n_arm                          # 关节数
            parsed = []                                  # 三项解析结果
            for tag, edit, optional in (("q", self.q_edit, False), ("dq", self.dq_edit, True),
                                        ("ddq", self.ddq_edit, True)):
                vec, err = self._parse_vec(edit.text(), n, optional)
                if vec is None:
                    self.hint.setStyleSheet("color: #dc2626;")
                    self.hint.setText(f"输入非法：{tag} {err}（表格不刷新）")
                    return
                parsed.append(vec)
            self._q_in, self._dq_in, self._ddq_in = parsed
            self._recompute_all(verbose=False)
            self.hint.setStyleSheet("")
            self.hint.setText(f"已按 q = {fmt_vec(self._q_in)}、dq = {fmt_vec(self._dq_in)}、"
                              f"ddq = {fmt_vec(self._ddq_in)} 重算并刷新全部表格")

        @staticmethod
        def _parse_vec(text: str, n: int, optional: bool) -> tuple:
            """解析逗号分隔文本 → (向量, 错误说明)；optional 且为空时返回零向量。"""
            parts = [t for t in text.replace("，", ",").replace(" ", "").split(",") if t]  # 中文逗号/空格容错
            if not parts and optional:
                return np.zeros(n), ""
            try:
                vals = np.asarray([float(t) for t in parts], dtype=float)
            except ValueError:
                return None, "存在无法识别为数字的内容"
            if vals.shape[0] != n:
                return None, f"个数须为 {n}，实际 {vals.shape[0]}"
            if not bool(np.all(np.isfinite(vals))):
                return None, "含非有限数值（NaN/inf）"
            return vals, ""

    def new_qapp() -> QApplication:
        """创建 QApplication（本域无 WebEngine，无需 AA_ShareOpenGLContexts）。"""
        return QApplication(sys.argv)

    def dispose_window(win: DynTestWindow) -> None:
        """销毁主窗口：close + deleteLater + 冲刷数轮延迟删除（部件须先于 QApplication 析构）。"""
        win.close()
        win.deleteLater()
        for _ in range(3):                               # 级联删除可能再投递，冲刷数轮
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            QApplication.processEvents()


# ============================================================
# 收尾与命令行入口
# ============================================================
def close_quiet(arm) -> None:
    """离线收尾并静默 close() 必产生的「未连接」类告警，收尾后恢复日志级别。"""
    logging.disable(logging.WARNING)                     # 屏蔽 WARNING 及以下
    try:
        arm.close()
    finally:
        logging.disable(logging.NOTSET)


def main() -> None:
    """命令行入口：uv run python test/dyn_test.py <型号> [--headless]；缺型号打印用法并退出码 1。"""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]  # 位置参数（型号）
    headless = "--headless" in sys.argv[1:]              # 显式解析（与顶层 HEADLESS 同义）
    if not args:
        print("用法：uv run python test/dyn_test.py <型号> [--headless]")
        print("示例：uv run python test/dyn_test.py rebot_arm_b601_dm --headless")
        print(f"可用型号：{listArm()}")
        sys.exit(1)
    model = args[0]                                      # 型号名（非法由 joyArm 自行抛错）
    arm = joyArm(model)                                  # 离线创建（无需硬件）
    if headless:
        try:
            ok = run_headless(arm, model)
        finally:
            close_quiet(arm)
        sys.exit(0 if ok else 1)                         # 全过 0、任一未过 1
    app = QApplication.instance() or new_qapp()          # 复用或新建 QApplication
    win = DynTestWindow(arm, model)                      # 构造即跑启动检查
    win.show()
    print("窗口已显示：修改 q（dq/ddq 可选）后点击「计算」重算刷新全部表格。")
    app.exec()
    dispose_window(win)
    close_quiet(arm)


if __name__ == "__main__":                               # 直接运行本文件时执行入口
    main()
