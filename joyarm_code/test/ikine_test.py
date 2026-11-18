"""
==============================================================================
ikine 逆运动学双形态测试（GUI 交互 / --headless 纯 CLI）
==============================================================================
【功能概要】
    面向 ikine 域基类契约的离线测试工具（无需硬件）——被测成员遍历 REGISTRY 全部
    注册名（构造口径：型号 yaml robotics.ikine 条目参数优先，未配置走缺省无参；
    新注册成员自动纳入，无需编辑本文件）。构造抛错或适用性探测（限位内种子位形
    FK→IK 最小正任务）失败的成员按「二分」处理：已配置进 yaml 的记断言失败，
    未配置的记观察行（本型号不适用 + 原因，不计断言分母），均不跑其余检查——
    依赖特定构型的解析实现在不适型号上自动显式跳过。全量契约检查直连求解器实例
    （inst.solve / inst.solve_all，基类签名第一参即 arm）；门面路径另设「门面切换
    冒烟」小节单独覆盖。探测通过成员按能力分类（不按注册名硬编码）：覆写
    solve_all 的「全解类」跑全解统计与选解契约节；未覆写的「迭代类」跑 tol/iters
    敏感性与 q0 迭代起点节；往返、异常路径与交叉对比为全员通用节。
      - 默认 GUI 形态（给人看）：左侧 3D 视图显示解位形；右侧目标位姿输入
        （xyz + rpy 六框）、「计算」按钮与三张表：
            自检结论表——求解器 × 四检查（数学契约 / 边界鲁棒 / 异常路径 / 交叉对比），
            行 = 探测通过成员；
            求解结果表——当前目标位姿下各成员的 q 解 / err / n_iter / 耗时；
            多解对比表——迭代类解到全解类解集的最近欧氏距离与整圈折算距离。
      - --headless 形态（给 agent 看）：纯 CLI，零 Qt 依赖，①~⑦ 分节打印检查明细、
        末节分析结论表 + 断言统计行；全部通过退出码 0，任一未过退出码 1。

【原理简介】
    逆运动学（IK）已知末端位姿（位置 + 姿态）反求各关节角 q，与正运动学（FK）互逆。
    数值法（迭代类）：从起点 q0 出发做 LM 阻尼迭代，每步用雅可比的阻尼伪逆修正
    关节角、逐步压小位姿残差；适用任意构型，一次只得一组解，失败时限位内随机重启。
    解析法（全解类）：仅适用特定六轴构型（如第 2/3/4 轴平行 + 第 5/6 轴相交），
    几何枚举肩/肘/腕各 2 个分支、闭式写出最多 8 组解，再经 FK 回代剔除伪解——
    不适构型上探测即失败，按二分自动跳过。
    成员枚举：sorted(REGISTRY.items()) 全量 → 构造（yaml 条目参数优先）→ 最小正
    任务探测（FK(home) 目标 + q0=home 求 IK：须 success 且解回代误差有限）。
    本测试对同一批固定种子随机目标位姿分别求解，对比精度、参数敏感性、全解规模、
    异常行为与解集一致性（迭代类解应落在全解类解集的某一构型附近）。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
    # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync
    # 若 Linux 缺少 libxcb-cursor.so.0 ，则先安装（GUI 形态需要）：
    sudo apt-get install -y libxcb-cursor0

    # 2. 运行（离线，无需硬件）
    uv run python test/ikine_test.py <型号> [--headless]       # 如 rebot_arm_b601_dm

【预期输出】
    GUI 形态：控制台打印 REGISTRY 成员枚举与启动检查结果后弹出窗口，输入目标位姿点「计算」
    刷新三表与 3D 解位形。
    headless 形态：①~⑦ 七节控制台信息（逐成员遍历）+ 末节分析结论表与断言统计行，
    退出码 0/1。
==============================================================================
"""

import logging                                            # 收尾时临时静默离线脚本的既有告警
import sys                                               # 解析命令行参数与注入模块搜索路径
import time                                              # 求解耗时统计（perf_counter 计时）
from pathlib import Path                                 # URDF 路径的跨平台路径处理

import numpy as np                                       # 数值计算：向量/矩阵运算与有限性判定
import yaml                                              # 解析型号 yaml robotics.ikine 段（构造参数）

HEADLESS = "--headless" in sys.argv                       # 预解析 --headless：headless 路径零 Qt 依赖

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 未安装 joyarm_core 时也可直接运行
from joyarm_core import Pose, joyArm, listArm             # JoyArm 创建入口 + 位姿数据类 + 型号清单
from joyarm_core.robotics.ikine import IkineSolver, REGISTRY  # 基类（能力判定）+ 求解器注册表（被测成员来源）
from joyarm_core.utils.limits import rand_within_limits   # 软限位内随机采样（固定种子可复现）
from joyarm_core.utils.transforms import quat_to_rpy, rpy_to_quat  # GUI 目标位姿 rpy ↔ 四元数互转

if not HEADLESS:                                         # GUI 形态专用依赖（headless 全部不导入）
    import joyarm_core.robot_model as robot_model        # 资产包：仅用其包路径定位 URDF
    import meshcat                                       # meshcat 服务器（左栏 3D 场景，失败整体降级）
    import pinocchio as pin                              # pinocchio：构建 COLLISION/VISUAL 几何模型
    from pinocchio.visualize import MeshcatVisualizer    # meshcat 可视化器（与 start_state_viz 同法）
    from PySide6.QtCore import QEvent, Qt, QUrl          # Qt 事件类型/常量/URL（WebEngine 加载 meshcat 页）
    from PySide6.QtWebEngineCore import QWebEnginePage   # 网页页抽象（覆写 JS 控制台回调做静音）
    from PySide6.QtWebEngineWidgets import QWebEngineView  # 内嵌网页视图（显示 meshcat 页）
    from PySide6.QtWidgets import (                      # Qt 部件：窗口/布局/输入框/表格
        QApplication, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
        QMainWindow, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
        QVBoxLayout, QWidget,
    )

# ============================================================
# 全局常量（检查规模与阈值可微调；改动后须同步注释与表头口径）
# ============================================================
N_SAMPLES = 6                                             # ① 往返与交叉验证共用样本组数（旧版同规模）
SEED_ROUNDTRIP = 2040                                     # ① 随机种子（本域号段；往返样本可复现）
SEED_ALLSTAT = 2041                                       # ② 随机种子（全解统计批次，与 ① 区分）
N_ALL_RAND = 60                                           # ② 全解统计随机目标组数（秒级）
N_TIMING = 5                                              # 单成员计时次数：剔除最大最小后取中间 3 次均值
ROUNDTRIP_TOL = 1e-3                                      # ① 往返误差阈（= 数值法默认 tol 口径）
ANALYTIC_TOL = 1e-6                                       # ① 全解类选解 FK 回代残差阈（位置 m + 姿态 rad）
CROSS_TOL_NUM = 1e-6                                      # ④ 交叉验证迭代类解复解容差（紧容差拉近解向量）
CROSS_D_TOL = 1e-2                                        # ④ 收敛组最近距离阈（欧氏与折算同阈）
ROW_H = 26                                                # 表格固定行高（px）：表高 = 表头 + 行数 × 行高
CONFIG_DIR = Path(__file__).resolve().parents[1] / "joyarm_core" / "config"  # 型号 yaml 目录（构造参数来源）


# ============================================================
# 格式化与数值辅助（控制台和表格统一口径）
# ============================================================
def disp_w(text: str) -> int:
    """字符串的终端显示宽度（中文等非 ASCII 字符按 2 列计）。"""
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)   # 逐字符累计显示宽度


def pad(text: str, width: int) -> str:
    """右补空格到指定显示宽度（至少留 1 格间隔），保证含中文的表格列对齐。"""
    return text + " " * max(1, width - disp_w(text))          # 宽度不足则补空格


def print_row(cells: list) -> None:
    """按 (文本, 列宽) 序列拼接打印一行表格（headless 分节表格用）。"""
    print("".join(pad(t, w) for t, w in cells))               # 逐列补齐后拼接输出


def fmt_err(value) -> str:
    """误差标量格式化：None 显「—」，无穷显「inf」，其余保留 2 位科学计数。"""
    if value is None:                                         # 空值（如全解类失败时 q=None）
        return "—"
    if not np.isfinite(value):                                # 不可达等情形残差为 inf
        return "inf"
    return f"{value:.2e}"                                     # 常规小量误差


def fmt_vec(vec, nd: int = 3) -> str:
    """向量格式化为 [+0.123, -0.456, +0.789]（定宽正负号，表格统一格式）。"""
    return "[" + ", ".join(f"{float(v):+.{nd}f}" for v in vec) + "]"  # 逗号+空格分隔便于阅读


def fmt_ms(seconds: float) -> str:
    """求解耗时格式化（毫秒，3 位小数）。"""
    return f"{seconds * 1e3:.3f} ms"                          # 秒转毫秒


def brief(msg, width: int = 96) -> str:
    """异常/消息单行摘要：折叠换行与多余空白，超宽截断加省略号。"""
    text = " ".join(str(msg).split())                         # C++ 异常消息为多行，压成单行
    return text if len(text) <= width else text[:width] + "……"  # 控制台一行放得下


def pose_gap(pose_ref, pose_chk) -> tuple:
    """拆分位姿误差：返回 (位置误差范数 m, 姿态误差角 rad)。

    位置误差取两位置向量之差的 2 范数；姿态误差角由相对旋转矩阵的迹求得：
    angle = arccos((trace(R_ref·R_chkᵀ) − 1) / 2)。
    """
    d_pos = float(np.linalg.norm(np.asarray(pose_ref.position)  # 位置误差：‖p_ref − p_chk‖
                                 - np.asarray(pose_chk.position)))
    R_rel = np.asarray(pose_ref.T[:3, :3]) @ np.asarray(pose_chk.T[:3, :3]).T  # 相对旋转 R_ref·R_chkᵀ
    d_rot = float(np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)))  # 等效旋转角
    return d_pos, d_rot                                        # 返回 (m, rad) 二元组


def wrap_dist(q_a, q_b) -> float:
    """两组关节角的「整圈折算」距离：逐关节角差折算到 (-π, π] 后取欧氏范数。

    全解类解会做 ±2π 平移以贴近限位区间，与迭代类解可能相差整圈但构型等价，
    折算后的距离才能反映二者是否为同一构型。
    """
    dq = np.asarray(q_a, dtype=float) - np.asarray(q_b, dtype=float)  # 逐关节角差
    dq = np.arctan2(np.sin(dq), np.cos(dq))                    # 等价角折算到 (-π, π]
    return float(np.linalg.norm(dq))                           # 折算后欧氏范数


# ============================================================
# 成员枚举：REGISTRY 全量 + yaml 构造 + 适用性探测（二分口径）
# ============================================================
def yaml_solver_specs(model: str) -> dict:
    """解析型号 yaml 的 robotics.ikine 段 → {注册名: 构造参数}（已剥离 "name" 键）。

    规格形态同 JoyArm._parse_domain_specs：注册名字符串、{name:..., **参数} 字典或
    二者的列表；未配置的注册名不在返回表中（构造时走缺省无参）。
    """
    with open(CONFIG_DIR / f"{model}.yaml", encoding="utf-8") as f:
        robotics = (yaml.safe_load(f) or {}).get("robotics") or {}  # robotics 段（缺段按空处理）
    spec = robotics.get("ikine")                               # 本域段（缺省按空处理）
    items = spec if isinstance(spec, (list, tuple)) else ([spec] if spec else [])  # 单规格归一为列表
    out = {}                                                   # {注册名: 构造参数}
    for s in items:
        if isinstance(s, str):                                 # 纯注册名字符串：无构造参数
            out[s] = {}
        elif isinstance(s, dict):                              # {name:..., **参数}：剥离选型名键
            out[s.get("name", "")] = {k: v for k, v in s.items() if k != "name"}
    return out


def build_members(arm, model: str, frame_end: str) -> list:
    """REGISTRY 全量成员枚举：逐名构造 + 最小正任务探测，返回成员记录列表。

    记录 = (注册名, 实例或 None, ok, 说明, 是否配置于 yaml)；ok 三态：
      True  —— 探测通过，进入全量契约检查（直连实例求解）；
      False —— 已配置进 yaml 但构造/探测失败：断言失败行（其余检查不跑）；
      None  —— 未配置且不适用：观察行（本型号不适用 + 原因，不计断言分母）。
    探测口径（最小正任务）：限位内种子位形 home 经门面默认 FK 生成目标位姿
    （保证可达），q0=home 求 IK 须 success 且解回代误差有限——依赖特定构型的
    解析实现在不适构型上探测即失败，经二分自动显式跳过。
    :param frame_end: 末端帧名（探测与全量检查的目标帧口径）。
    """
    specs = yaml_solver_specs(model)                           # yaml 已配置 {注册名: 构造参数}
    q_probe = np.asarray(arm.home_arm, dtype=float)            # 限位内种子位形（确定性，不引入新种子）
    pose_probe = arm.solve_fkine(q_probe)                      # 门面默认 FK 生成目标（保证可达）
    out = []                                                   # 成员记录列表
    for name, cls in sorted(REGISTRY.items()):                 # 全量注册名，字母序稳定
        configured = name in specs                             # 是否配置进型号 yaml
        src = "yaml 条目参数" if configured else "缺省无参"     # 构造来源说明
        try:
            inst = cls(**specs[name]) if configured else cls()  # yaml 条目参数优先，未配置缺省
        except Exception as e:                                 # 构造失败 → 二分（已配置断言失败/未配置观察）
            out.append((name, None, False if configured else None,
                        f"{src}构造抛 {type(e).__name__}：{brief(e)}", configured))
            continue
        try:                                                   # 最小正任务探测：FK(home) 目标 + q0=home
            res = inst.solve(arm, pose_probe, frame_end, q_probe)
            if res.success and res.q is not None:
                d_pos, d_rot = pose_gap(pose_probe, arm.solve_fkine(res.q))  # 解回代独立复算
                ok_probe = bool(np.isfinite(d_pos) and np.isfinite(d_rot))
                why = "" if ok_probe else f"探测未通过：解回代误差非有限（{d_pos}, {d_rot}）"
            else:
                ok_probe, why = False, f"探测未通过：success={res.success}（无可行解）"
        except Exception as e:
            ok_probe, why = False, f"探测抛 {type(e).__name__}：{brief(e)}"
        if ok_probe:
            out.append((name, inst, True,
                        f"{src}构造 + FK(home) 目标探测通过（success 且回代误差有限）", configured))
        else:                                                  # 探测失败 → 二分
            out.append((name, None, False if configured else None, why, configured))
    return out


def ok_members(members: list) -> list:
    """探测通过的成员 [(注册名, 实例)]——全量契约检查（直连实例）的被测对象。"""
    return [(name, inst) for name, inst, ok, _note, _cfg in members if ok is True]


# ============================================================
# 能力分类（判断依据是类型能力，不是注册名）
# ============================================================
def overrides_solve_all(solver) -> bool:
    """成员是否覆写 solve_all：有该方法且非 IkineSolver 基类默认实现（默认抛 NotImplementedError）。"""
    return (hasattr(type(solver), "solve_all")
            and type(solver).solve_all is not IkineSolver.solve_all)  # 类级方法对象比对（不调用）


def classify_members(pairs: list) -> dict:
    """按能力把探测通过成员分为两类（判断依据是类型能力，不是注册名）。

    :param pairs: 探测通过成员 [(注册名, 实例)]（实例来自 build_members 构造口径）。
    :return: {"all": [...], "iter": [...]}——覆写 solve_all 的全解类 / 未覆写的迭代类。
    """
    out = {"all": [], "iter": []}                              # 两类成员名
    for name, inst in pairs:
        (out["all"] if overrides_solve_all(inst) else out["iter"]).append(name)
    return out


# ============================================================
# 直连求解助手：全部契约检查直连实例（基类签名第一参即 arm，离线 arm 直接传）
# ============================================================
def inst_solve(inst, arm, pose, frame_end: str, q0, **kw):
    """直连实例求单解：inst.solve(arm, pose, frame_end, q0, **kw)。"""
    return inst.solve(arm, pose, frame_end, np.asarray(q0, dtype=float), **kw)


def inst_solve_all(inst, arm, pose, **kw):
    """直连实例求全解：inst.solve_all(arm, pose, **kw)（frame 缺省由实现取 cfg 末端帧）。"""
    return inst.solve_all(arm, pose, **kw)


def timed_solve(inst, arm, pose, frame_end: str, q0) -> tuple:
    """当前目标位姿直连计时求解：返回 (IKResult, 去极值均值耗时秒)。

    先解一次取结果（兼作计时预热），再直连计时 N_TIMING 次，剔除最大最小后
    取中间 3 次均值（与 fkine_test 同口径，直连实例不含门面校验开销）。
    """
    res = inst_solve(inst, arm, pose, frame_end, q0)           # 结果取首次求解（含类型路径）
    samples = []                                               # 逐次耗时（秒）
    for _ in range(N_TIMING):                                  # 同一目标直连求解 N_TIMING 次
        t1 = time.perf_counter()                               # 单次计时起点
        inst_solve(inst, arm, pose, frame_end, q0)             # 直连实例计时（与激活项无关）
        samples.append(time.perf_counter() - t1)               # 单次耗时入表
    mid = sorted(samples)[1:-1]                                # 剔除最大与最小，余 N_TIMING - 2 次
    return res, sum(mid) / len(mid)                            # (结果, 中间段均值耗时)


# ============================================================
# ① 数学/契约自检：全员 FK→IK 往返 + 迭代类参数敏感性 + 全解类选解契约
# ============================================================
def check_roundtrip(arm, name: str, inst, frame_end: str, verbose: bool = False) -> dict:
    """通用 FK→IK 往返（全员）：N_SAMPLES 组软限位内随机 q（种子 SEED_ROUNDTRIP）→ FK → 本成员直连 IK。

    逐成员独立重新播种——各成员面对同一批目标位姿（横向可比）；q0 统一 home
    （迭代类即迭代起点语义，全解类即选解参考）。逐组记录 IKResult 字段
    （success / err / n_iter）与解 q 经 FK 回代后独立复算的位置 / 姿态分项误差；
    样本缓存供 ② 样本全解展开与 ④ 交叉验证复用。
    :return: {"rows": [(q_rand, pose, res, d_pos, d_rot)], "n_ok", "max_pos", "max_rot", "mean_iter"}。
    """
    rng = np.random.default_rng(SEED_ROUNDTRIP)                # 固定种子：往返样本可复现（逐成员同批目标）
    q_home = np.asarray(arm.home_arm, dtype=float)             # q0 统一 home（旧版同口径）
    rows = []                                                  # 逐样本记录
    for q_rand in rand_within_limits(arm.joint_limits_soft_arm, size=N_SAMPLES, rng=rng):
        pose = arm.solve_fkine(q_rand)                         # 正运动学：q_rand → 目标位姿
        res = inst_solve(inst, arm, pose, frame_end, q_home)   # 本成员直连求逆（q0 = home）
        if res.q is None:                                      # 无可行解：分项误差记 inf
            d_pos = d_rot = float("inf")
        else:
            d_pos, d_rot = pose_gap(pose, arm.solve_fkine(res.q))  # 解 q 回代后独立复算分项误差
        rows.append((q_rand, pose, res, d_pos, d_rot))         # 缓存供 ②④ 复用
    ok_rows = [r for r in rows if r[2].success]                # 收敛样本（分项误差统计口径）
    data = {
        "rows": rows,
        "n_ok": len(ok_rows),                                  # 收敛组数
        "max_pos": max((r[3] for r in ok_rows), default=float("inf")),  # 收敛组位置误差最大值
        "max_rot": max((r[4] for r in ok_rows), default=float("inf")),  # 收敛组姿态误差最大值
        "mean_iter": float(np.mean([r[2].n_iter for r in ok_rows])) if ok_rows else float("nan"),
    }
    if verbose:                                                # 启动打印一次；「计算」重算静默
        print(f"   [{name}] 采样 {N_SAMPLES} 组软限位内随机关节角（种子 {SEED_ROUNDTRIP}），"
              f"q0 = home_arm")
        print_row([("序号", 6), ("success", 9), ("err", 11), ("位置误差(m)", 13),
                   ("姿态误差(rad)", 14), ("n_iter", 7)])      # 表头（字段名与 IKResult 一致）
        for i, (_, _, res, d_pos, d_rot) in enumerate(rows):   # 逐样本打印一行往返结果
            print_row([(f"{i + 1}", 6), ("是" if res.success else "否", 9),
                       (fmt_err(res.err), 11), (f"{d_pos:.2e}", 13),
                       (f"{d_rot:.2e}", 14), (f"{res.n_iter}", 7)])
        print("   说明：err 为 IKResult 残差（迭代类 = 位置范数 m + 姿态范数 rad 之和，"
              "全解类 = 契约值 0）；位置 / 姿态误差由解 q 经 FK 回代后独立复算。")
    return data


def check_param(arm, name: str, inst, frame_end: str, verbose: bool = False) -> list:
    """迭代类参数敏感性：固定目标（FK(home)）+ 固定起点（neutral），每次只动一个参数。

    tol=1e-1（松）/ 1e-6（紧）、iters=1（过小）/ 200（默认）四组，返回 [(组名, IKResult)]。
    """
    pose_fix = arm.solve_fkine(arm.home_arm)                   # 固定目标位姿：home 位形的 FK 结果
    q0_fix = arm.neutral_arm                                   # 固定迭代起点：软限位中点
    groups = [                                                 # (组名, 求解关键字参数)——tol / iters 各两组
        ("tol=1e-1（松）", dict(tol=1e-1)),                    # 松容差：残差压到 1e-1 即停
        ("tol=1e-6（紧）", dict(tol=1e-6)),                    # 紧容差：残差须压到 1e-6
        ("iters=1（过小）", dict(iters=1)),                    # 迭代上限 1：几乎无法收敛
        ("iters=200（默认）", dict(iters=200)),                # 迭代上限 200：求解器默认值
    ]
    out = []                                                   # [(组名, IKResult)]
    for gname, kw in groups:                                   # 逐组求解（其余参数取默认）
        out.append((gname, inst_solve(inst, arm, pose_fix, frame_end, q0_fix, **kw)))
    if verbose:
        print(f"   [{name}] 参数敏感性：固定目标（FK(home_arm)）+ 固定起点（neutral_arm），"
              f"每次只动一个参数")
        print_row([("参数组", 19), ("success", 9), ("err", 11), ("n_iter", 7)])  # 参数对比表表头
        for gname, r in out:                                   # 逐组打印结果行
            print_row([(gname, 19), ("是" if r.success else "否", 9),
                       (fmt_err(r.err), 11), (f"{r.n_iter}", 7)])
        print("   解读：收紧 tol → 残差更小；iters 过小 → 上限内未收敛（success=False）。")
    return out


def check_analytic_contract(arm, name: str, inst, frame_end: str, poses, verbose: bool = False) -> dict:
    """全解类选解契约：对①的目标位姿逐组 solve(q0=home)，应 success 且解在软限位内。

    全解类成员 solve 返回的 err 按闭式解契约为 0，故另经 FK 回代独立复算混合残差
    （位置误差 m + 姿态误差 rad）作为契约证据，阈值 ANALYTIC_TOL。
    :param poses: 目标位姿列表（① 的往返样本位姿）。
    :return: {"rows": [(success, in_soft, res_err)], "n_ok", "max_err"}。
    """
    soft = arm.joint_limits_soft_arm                           # 软限位：选解落界判定
    q_home = np.asarray(arm.home_arm, dtype=float)             # 选解参考 q0（与①往返起点同口径）
    rows = []                                                  # 逐组 (success, 是否软限位内, 回代残差)
    for pose in poses:
        res = inst_solve(inst, arm, pose, frame_end, q_home)   # 全解类选解（限位剔除后取最近）
        res_err = float("inf")                                 # 回代混合残差（成功才有意义）
        in_soft = False                                        # 解是否逐关节均在软限位内
        if res.success and res.q is not None:
            in_soft = bool(np.all((res.q >= soft.q_min) & (res.q <= soft.q_max)))
            d_pos, d_rot = pose_gap(pose, arm.solve_fkine(res.q))  # FK 回代独立复算
            res_err = d_pos + d_rot                            # 位置 + 姿态混合残差
        rows.append((res.success, in_soft, res_err))
    ok_rows = [r for r in rows if r[0] and r[1]]               # success 且解在软限位内
    data = {"rows": rows, "n_ok": len(ok_rows),
            "max_err": max((r[2] for r in ok_rows), default=float("inf"))}
    if verbose:
        print(f"   [{name}] 选解契约：逐组 solve(q0=home) 应 success、解在软限位内且回代残差小")
        print_row([("序号", 6), ("success", 9), ("软限位内", 10), ("回代残差", 11)])
        for i, (ok, in_soft, res_err) in enumerate(rows):
            print_row([(f"{i + 1}", 6), ("是" if ok else "否", 9),
                       ("是" if in_soft else "否", 10), (fmt_err(res_err), 11)])
    return data


# ============================================================
# ② 边界与鲁棒性：全解类 solve_all 全解统计 + 样本全解展开
# ============================================================
def check_all_stats(arm, name: str, inst, verbose: bool = False) -> dict:
    """全解类全解统计：N_ALL_RAND 组随机 q → FK → solve_all，统计全解数 K 与软限位内有效解数。

    随机批次的每一组均应为可达目标（FK 生成），故断言 success 且 1 ≤ K ≤ 8、
    软限位内有效解 ≥ 1（本型号工作空间内目标至少落界一组解）。
    :return: {"rows": [(K, k_valid, success)], "k_min", "k_max", "v_min", "v_max"}。
    """
    soft = arm.joint_limits_soft_arm                           # 软限位：有效解判定基准
    rng = np.random.default_rng(SEED_ALLSTAT)                  # 固定种子：统计批次可复现
    rows = []                                                  # 逐组 (全解数 K, 软限位内有效解数, success)
    for q_rand in rand_within_limits(soft, size=N_ALL_RAND, rng=rng):
        r = inst_solve_all(inst, arm, arm.solve_fkine(q_rand))  # 全解类全解 (K, n)
        k = int(np.asarray(r.q).shape[0])                      # 全解数 K（≤8）
        k_valid = int((((r.q >= soft.q_min) & (r.q <= soft.q_max)).all(axis=1).sum())
                      ) if k else 0                            # 逐关节均在软限位内的行数
        rows.append((k, k_valid, r.success))
    data = {"rows": rows,
            "k_min": min(r[0] for r in rows), "k_max": max(r[0] for r in rows),
            "v_min": min(r[1] for r in rows), "v_max": max(r[1] for r in rows)}
    if verbose:
        print(f"   [{name}] 全解统计：{N_ALL_RAND} 组软限位内随机目标（种子 {SEED_ALLSTAT}）→ solve_all")
        print_row([("全解数K", 11), ("软限位内有效", 15), ("全部success", 13)])
        print_row([(f"{data['k_min']}~{data['k_max']}", 11),
                   (f"{data['v_min']}~{data['v_max']}", 15),
                   ("是" if all(r[2] for r in rows) else "否", 13)])
        print("   说明：solve_all 不剔限位只做 ±2π 平移；「有效」= 逐关节均在软限位内的解行数。")
    return data


def check_sample_all(arm, name: str, inst, poses, verbose: bool = False) -> list:
    """样本全解统计（旧版③表口径）：①逐目标位姿经 solve_all，逐行报告全解规模。

    :param poses: 目标位姿列表（① 的往返样本位姿）。
    :return: [(全解数 K, 软限位内有效解数, success, err)]——与旧版列口径一致。
    """
    soft = arm.joint_limits_soft_arm                           # 软限位：有效解判定基准
    rows = []                                                  # 逐样本统计记录
    for pose in poses:
        r = inst_solve_all(inst, arm, pose)                    # 全解类全解 (K, n)
        k = int(np.asarray(r.q).shape[0])                      # 全解数 K（≤8）
        k_valid = int((((r.q >= soft.q_min) & (r.q <= soft.q_max)).all(axis=1).sum())
                      ) if k else 0                            # 逐关节均在软限位内的行数
        rows.append((k, k_valid, r.success, r.err))
    if verbose:
        print(f"   [{name}] 样本全解统计（①的 {len(poses)} 组目标逐一经 solve_all）：")
        print_row([("序号", 6), ("全解数K", 9), ("软限位内", 10), ("success", 9), ("err", 11)])
        for i, (k, k_valid, ok, err) in enumerate(rows):       # 逐样本打印一行统计
            print_row([(f"{i + 1}", 6), (f"{k}", 9), (f"{k_valid}", 10),
                       ("是" if ok else "否", 9), (fmt_err(err), 11)])
    return rows


def check_sample_expand(arm, name: str, inst, pose, verbose: bool = False) -> list:
    """样本全解展开：对指定目标位姿逐组打印/返回全部解（q、软限位内、回代残差）。

    :param pose: 目标位姿（取①首个往返样本，种子固定可复现）。
    :return: [(q_k, in_soft, res_err)]——每组解的关节角、落界标志与 FK 回代混合残差。
    """
    soft = arm.joint_limits_soft_arm                           # 软限位：落界判定
    r = inst_solve_all(inst, arm, pose)                        # 全部解 (K, n)
    rows = []                                                  # 逐组解记录
    for k in range(int(np.asarray(r.q).shape[0])):             # K=0 时循环体不执行（空展开表）
        q_k = np.asarray(r.q)[k]                               # 第 k 组解
        in_soft = bool(np.all((q_k >= soft.q_min) & (q_k <= soft.q_max)))  # 逐关节均在软限位内
        d_pos, d_rot = pose_gap(pose, arm.solve_fkine(q_k))    # FK 回代验证该组解
        rows.append((q_k, in_soft, d_pos + d_rot))             # (q, 落界, 位置+姿态混合残差)
    if verbose:
        n = arm.n_arm                                          # 关节数（展开表列数随型号）
        print(f"   [{name}] 样本全解明细（目标 = ①样本 1；每行一组 q，rad；回代残差 = 位置 m + 姿态 rad）")
        print_row([("解号", 6)] + [(f"q{j + 1}", 8) for j in range(n)] + [("软限位内", 10), ("回代残差", 11)])
        for k, (q_k, in_soft, res_err) in enumerate(rows):
            print_row([(f"{k + 1}", 6)] + [(f"{v:+.3f}", 8) for v in q_k]
                      + [("是" if in_soft else "否", 10), (f"{res_err:.2e}", 11)])
    return rows


# ============================================================
# ③ 异常路径：不可达位姿与误用接口（逐成员直连实测呈现类型与消息，不写死实现）
# ============================================================
def check_exceptions(arm, pairs: list, cls: dict, frame_end: str, verbose: bool = False) -> dict:
    """逐成员直连实例触发异常路径并记录实测行为（接什么呈现什么）。

    用例口径（离线、不可达位姿取 Pose(position=[5,5,5])、q0=home）：
    - 全员·不可达位姿 solve：迭代类应正常返回 success=False 且 q 为 None 或 (n,) 有限
      （IKResult 契约允许失败时 q=None，q 实况写入详情列）；全解类应 success=False
      且 q 为 None/空（无可行解）；
    - 迭代类·直连 solve_all：基类默认实现应抛 NotImplementedError（未覆写即不支持）；
    - 全解类·不可达位姿 solve_all：应返回形状 (0, n) 的空解集；
    - 门面 pose 类型错（solve_ikine / solve_ikine_all 传 list）：均应抛 TypeError
      （门面校验先于分发，与激活成员无关）。
    :param pairs: 探测通过成员 [(注册名, 实例)]。
    :param cls: classify_members 的能力分类 {"all"/"iter": [...]}。
    :return: {用例名: (是否符合, 短标记, 详情)}——用例名含注册名前缀。
    """
    out = {}                                                   # {用例名: (ok, mark, detail)}
    pose_far = Pose(position=np.array([5.0, 5.0, 5.0]))        # 远超工作空间的不可达位姿
    q_home = np.asarray(arm.home_arm, dtype=float)             # 迭代起点（异常与起点无关）
    for name, inst in pairs:
        # 用例 1（全员）：不可达位姿 solve——不崩溃、正常返回失败结果（后置条件按能力分口径）
        try:
            r = inst_solve(inst, arm, pose_far, frame_end, q_home)
            if name in cls["iter"]:                            # 迭代类：q 为 None（契约缺省）或最优尝试
                q_txt = "None" if r.q is None else fmt_vec(r.q)
                arr_q = None if r.q is None else np.asarray(r.q, dtype=float)  # 失败时 q 允许 None
                q_ok = arr_q is None or (arr_q.shape == (arm.n_arm,)
                                         and bool(np.all(np.isfinite(arr_q))))
                ok = (not r.success) and q_ok
                out[f"{name}·不可达位姿 solve"] = (ok, "✓" if ok else "✗",
                                               f"success={r.success}（不抛），err={fmt_err(r.err)}，"
                                               f"n_iter={r.n_iter}，q={q_txt}（None 或最优尝试）")
            else:                                              # 全解类：无可行解时 q 为 None/空
                q_txt = "None" if r.q is None else (f"空（size={np.asarray(r.q).size}）" if r.q.size == 0
                                                    else fmt_vec(r.q))
                ok = (not r.success) and (r.q is None or np.asarray(r.q).size == 0)
                out[f"{name}·不可达位姿 solve"] = (ok, "✓" if ok else "✗",
                                               f"success={r.success}，q={q_txt}，err={fmt_err(r.err)}")
        except Exception as e:                                 # 任何成员对不可达目标都不应抛异常
            out[f"{name}·不可达位姿 solve"] = (False, "✗", f"抛 {type(e).__name__}：{brief(e)}")
        if name in cls["all"]:                                 # 全解类：不可达 solve_all 应空解集 (0, n)
            r_all = inst_solve_all(inst, arm, pose_far)
            shape = np.asarray(r_all.q).shape                  # 空解集应为 (0, n)
            ok = (not r_all.success) and shape[0] == 0 and shape[1] == arm.n_arm
            out[f"{name}·不可达位姿 solve_all"] = (ok, "✓" if ok else "✗",
                                              f"success={r_all.success}，q.shape={shape}（0 组解）")
        elif name in cls["iter"]:                              # 迭代类：直连 solve_all 应 NotImplementedError
            try:
                inst_solve_all(inst, arm, pose_far)
                out[f"{name}·solve_all 未实现"] = (False, "✗", "未抛异常（非预期）")
            except NotImplementedError as e:                   # 基类默认实现的预期类型（直连无门面包装）
                out[f"{name}·solve_all 未实现"] = (True, "✓", f"NotImplementedError：{brief(e)}")
            except Exception as e:                             # 其他异常类型 = 行为异常
                out[f"{name}·solve_all 未实现"] = (False, "✗", f"{type(e).__name__}：{brief(e)}")
    # 门面必测：pose 类型校验先于求解器分发、与激活成员无关
    for meth, label in ((arm.solve_ikine, "solve_ikine"), (arm.solve_ikine_all, "solve_ikine_all")):
        try:
            meth([1.0, 2.0, 3.0])                              # 误用：位置列表当位姿传入
            out[f"门面·{label} pose 类型"] = (False, "✗", "未抛异常（非预期）")
        except TypeError as e:                                 # 门面类型校验的预期类型
            out[f"门面·{label} pose 类型"] = (True, "✓", f"TypeError：{brief(e)}")
        except Exception as e:                                 # 其他异常类型 = 行为异常
            out[f"门面·{label} pose 类型"] = (False, "✗", f"{type(e).__name__}：{brief(e)}")
    if verbose:                                                # 启动打印实测详情；「计算」重算静默
        for label, (ok, mark, detail) in out.items():
            print(f"   [{mark}] {label} → {detail}")
    return out


# ============================================================
# ④ 多实现交叉对比：迭代类解 ↔ 全解类解集合（最近欧氏距离 / 整圈折算距离）
# ============================================================
def check_cross(arm, name_iter: str, inst_iter, name_all: str, inst_all,
                frame_end: str, rt_rows, verbose: bool = False) -> dict:
    """迭代类解到全解类解集的最近距离：①每组目标位姿两成员求解后配对比对。

    迭代类解以紧容差 CROSS_TOL_NUM 复解（默认 tol 残差 1e-3 下解向量可偏离真解
    1e-1 量级，紧容差才能反映构型一致性）；仅收敛组计入一致性统计。
    :param rt_rows: ① 返回的 rows（复用其目标位姿，迭代类成员侧）。
    :return: {"rows": [(idx, it_ok, K, d_plain, d_wrap, k_near)], "n_conv",
              "d_max": (plain, wrap), "n_cmp"}。
    """
    rows = []                                                  # 逐样本交叉记录
    d_max = (0.0, 0.0)                                         # 收敛组距离滚动最大值 (欧氏, 折算)
    n_conv = 0                                                 # 收敛且可比的样本数
    q_home = np.asarray(arm.home_arm, dtype=float)             # 两成员同起点/参考口径
    for i, (q_rand, pose, _, _, _) in enumerate(rt_rows):
        res_it = inst_solve(inst_iter, arm, pose, frame_end, q_home, tol=CROSS_TOL_NUM)  # 紧容差复解
        r_all = inst_solve_all(inst_all, arm, pose)            # 全解类全解 (K, n)
        k = int(np.asarray(r_all.q).shape[0])                  # 全解数 K
        if res_it.q is not None and k:                         # 迭代解与全解集均可用才比距离
            dists = np.linalg.norm(np.asarray(r_all.q) - res_it.q, axis=1)  # 到每组解的欧氏距离
            k_near = int(np.argmin(dists))                     # 最近解下标（0 基）
            d_plain = float(dists[k_near])                     # 最近欧氏距离
            d_wrap = wrap_dist(np.asarray(r_all.q)[k_near], res_it.q)  # 同一解的整圈折算距离
            if res_it.success:                                 # 仅收敛组计入一致性统计
                n_conv += 1
                d_max = (max(d_max[0], d_plain), max(d_max[1], d_wrap))
            rows.append((i + 1, res_it.success, k, d_plain, d_wrap, k_near + 1))
        else:                                                  # 缺任一侧结果时距离列记 None
            rows.append((i + 1, res_it.success, k, None, None, None))
    data = {"rows": rows, "n_conv": n_conv, "d_max": d_max, "n_cmp": len(rows)}
    if verbose:
        print(f"   [{name_iter} ↔ {name_all}] 迭代类解以紧容差 tol={CROSS_TOL_NUM:.0e} 复解后比对"
              f"（默认 tol 残差下解向量可偏离 1e-1 量级，紧容差才反映构型一致）")
        print_row([("序号", 6), ("迭代success", 12), ("全解K", 8), ("最近距离(rad)", 14),
                   ("整圈折算(rad)", 14), ("最近解号", 10)])
        for idx, it_ok, k, d_plain, d_wrap, k_near in rows:
            print_row([(f"{idx}", 6), ("是" if it_ok else "否", 12), (f"{k}", 8),
                       (f"{d_plain:.3e}" if d_plain is not None else "—", 14),
                       (f"{d_wrap:.3e}" if d_wrap is not None else "—", 14),
                       (f"{k_near}" if k_near is not None else "—", 10)])
        print("   解读：收敛组的迭代解应与某组全解构型一致（距离小量）；欧氏距离大而折算距离小"
              "说明仅相差整圈（±2π 等价角）。")
    return data


def cross_one(arm, inst_iter, inst_all, frame_end: str, pose) -> tuple:
    """单个目标位姿的两类成员交叉比对（GUI 当前输入行 / headless 复用 ④ 口径）。

    :return: (K, d_plain, d_wrap, k_near)——全解类解数与迭代类紧容差解的最近距离；无可比时距离为 None。
    """
    res_it = inst_solve(inst_iter, arm, pose, frame_end, arm.home_arm, tol=CROSS_TOL_NUM)  # 紧容差迭代解
    r_all = inst_solve_all(inst_all, arm, pose)                # 全解类全解
    k = int(np.asarray(r_all.q).shape[0])
    if res_it.q is None or not k:
        return k, None, None, None
    dists = np.linalg.norm(np.asarray(r_all.q) - res_it.q, axis=1)
    k_near = int(np.argmin(dists))
    return k, float(dists[k_near]), wrap_dist(np.asarray(r_all.q)[k_near], res_it.q), k_near + 1


# ============================================================
# ⑥ 门面切换冒烟（独立小节覆盖门面路径；全量契约检查走直连实例）
# ============================================================
def facade_smoke(arm, frame_end: str) -> list:
    """门面切换冒烟：逐已配置成员 set_ikine_solver 返回 True + 门面求解一次结果有限。

    成员取 arm.get_ikine_solvers() 门面动态返回（无名字面量）；目标位姿由门面默认
    FK 生成（FK(home)，保证可达）。本节独立成组，覆盖门面切换与分发路径——全量
    契约检查直连实例，门面仅在此覆盖。结束后恢复进入时的激活项（与 jac/dyn 测试
    同口径，检查不改变 arm 的激活状态）。
    :return: [(断言名, 是否通过, 详情)]——每成员两断言（切换 / 求解）。
    """
    pose = arm.solve_fkine(arm.home_arm)                       # 可达目标（门面默认 FK 生成）
    origin = arm.get_activated_ikine_solver()                  # 进入时的激活项（结束恢复）
    rows = []                                                  # 断言记录列表
    try:
        for name in arm.get_ikine_solvers():                   # 已配置成员（门面动态返回）
            ok_switch = bool(arm.set_ikine_solver(name))       # 门面切换（不在已加载成员时 False）
            try:
                res = arm.solve_ikine(pose, q0=arm.home_arm)   # 门面求解一次（激活项已切为本成员）
                ok_solve = bool(res.success and res.q is not None
                                and np.all(np.isfinite(np.asarray(res.q, dtype=float))))
                detail = f"success={res.success}，q={fmt_vec(res.q)}（有限）"
            except Exception as e:
                ok_solve, detail = False, f"门面求解抛 {type(e).__name__}：{brief(e)}"
            rows.append((f"门面·{name}·切换返回 True", ok_switch, f"set_ikine_solver({name!r}) → {ok_switch}"))
            rows.append((f"门面·{name}·求解有限", ok_solve, detail))
    finally:
        arm.set_ikine_solver(origin)                           # 恢复激活项：检查不改变 arm 状态
    return rows


# ============================================================
# 全量检查编排：GUI 填表与 headless 打表共用（两形态结论一致）
# ============================================================
def run_all_checks(arm, model: str, verbose: bool = False) -> dict:
    """REGISTRY 全量成员枚举（构造+探测+二分）→ 探测通过者顺序执行四类检查并汇总。

    纯计算（门面冒烟节经门面），两形态共用同一路径；能力分类见 classify_members
    ——全解类 / 迭代类各跑各的专属节，全员跑通用节，不适成员不进任何检查节
    （按二分口径记断言失败或观察行）。
    :param model: 型号名（定位型号 yaml 构造参数）。
    """
    fe = str(arm.get_config()["joyarm"]["frame_end"])          # 直连求解的目标帧口径
    members = build_members(arm, model, fe)                    # REGISTRY 全量成员记录
    pairs = ok_members(members)                                # 探测通过成员 [(注册名, 实例)]
    names = [n for n, _ in pairs]                              # 被测成员（字母序）
    insts = dict(pairs)                                        # {注册名: 直连实例}
    cls = classify_members(pairs)                              # 能力分类 {all / iter}
    data = {"fe": fe, "members": members, "names": names, "insts": insts, "cls": cls}
    data["rt"] = {n: check_roundtrip(arm, n, insts[n], fe, verbose=verbose) for n in names}  # ① 全员往返
    poses = {n: [row[1] for row in data["rt"][n]["rows"]] for n in names}      # ① 各成员目标位姿
    data["param"] = {n: check_param(arm, n, insts[n], fe, verbose=verbose) for n in cls["iter"]}  # ① 迭代类
    data["ana"] = {n: check_analytic_contract(arm, n, insts[n], fe, poses[n], verbose=verbose)  # ① 全解类
                   for n in cls["all"]}
    data["stats"] = {n: check_all_stats(arm, n, insts[n], verbose=verbose) for n in cls["all"]}  # ② 全解类
    data["sample_all"] = {n: check_sample_all(arm, n, insts[n], poses[n], verbose=verbose)  # ② 全解类
                          for n in cls["all"]}
    data["expand"] = {n: check_sample_expand(arm, n, insts[n], poses[n][0], verbose=verbose)  # ② 全解类
                      for n in cls["all"]}
    data["exc"] = check_exceptions(arm, pairs, cls, fe, verbose=verbose)  # ③ 全员异常路径
    data["cross"] = {f"{i}↔{a}": check_cross(arm, i, insts[i], a, insts[a], fe,  # ④
                                             data["rt"][i]["rows"], verbose=verbose)
                     for a in cls["all"] for i in cls["iter"]}
    data["smoke"] = facade_smoke(arm, fe)                      # ⑥ 门面切换冒烟（已配置成员）
    return data


def build_assertions(data: dict) -> list:
    """由结构化检查结果装配断言列表：[(名称, 是否通过或 None, 详情)]（两形态共用，退出码依据）。

    断言口径：已配置成员「构造+适用性」各 1 项（yaml 承诺其可用）；全员（探测
    通过）各 4 项（往返全收敛 / 位置误差 / 姿态误差 / 不可达 solve 失败）；迭代类
    各 4 项（收紧 tol / iters=1 / iters=200 / 直连 solve_all 应 NotImplementedError）；
    全解类各 6 项（选解全成功 / 回代残差 / 全解统计全成功 / 全解数范围 / 有效解
    ≥ 1 / 不可达空解集）；门面类型校验 2 项；每个（迭代 × 全解）配对交叉一致
    1 项；门面冒烟每已配置成员 2 项；未配置且不适用的成员记观察行（ok=None 不
    计断言分母）。
    """
    names, cls, exc, cross = data["names"], data["cls"], data["exc"], data["cross"]
    asserts = []                                               # [(名称, 是否通过或 None, 详情)]
    for name, _inst, ok, note, configured in data["members"]:  # —— 二分：构造/适用性 ——
        if configured:                                         # yaml 已配置：构造+探测本身入断言
            asserts.append((f"{name}·构造+适用性", ok is True, note))
        if ok is not True and not configured:                  # 未配置且不适用：观察行（不计分母）
            asserts.append((f"{name}·本型号不适用", None, note))
    for name in names:                                         # —— 全员通用：往返 + 不可达 solve ——
        rt = data["rt"][name]                                  # 本成员往返结果
        key = f"{name}·不可达位姿 solve"
        asserts += [
            (f"{name}·往返全收敛", rt["n_ok"] == N_SAMPLES,
             f"{rt['n_ok']}/{N_SAMPLES} 组 success=True（种子 {SEED_ROUNDTRIP}）"),
            (f"{name}·往返位置误差", rt["max_pos"] <= ROUNDTRIP_TOL,
             f"收敛组最大 {rt['max_pos']:.2e} m（阈 {ROUNDTRIP_TOL:.0e}）"),
            (f"{name}·往返姿态误差", rt["max_rot"] <= ROUNDTRIP_TOL,
             f"收敛组最大 {rt['max_rot']:.2e} rad（阈 {ROUNDTRIP_TOL:.0e}）"),
            (f"{name}·不可达 solve 失败", exc[key][0], exc[key][2]),
        ]
    for name in cls["iter"]:                                   # —— 迭代类：参数敏感性 + solve_all 契约 ——
        res = {k: r for k, r in data["param"][name]}           # 参数组名 → IKResult
        k_loose, k_tight = res["tol=1e-1（松）"], res["tol=1e-6（紧）"]
        k_few, k_many = res["iters=1（过小）"], res["iters=200（默认）"]
        key = f"{name}·solve_all 未实现"
        asserts += [
            (f"{name}·收紧 tol 残差更小", k_tight.err < k_loose.err,
             f"err {fmt_err(k_loose.err)} → {fmt_err(k_tight.err)}（1e-1 → 1e-6）"),
            (f"{name}·iters=1 未收敛", not k_few.success,
             f"success={k_few.success}，err={fmt_err(k_few.err)}，n_iter={k_few.n_iter}"),
            (f"{name}·iters=200 收敛", k_many.success,
             f"success={k_many.success}，err={fmt_err(k_many.err)}，n_iter={k_many.n_iter}"),
            (f"{name}·solve_all 应 NotImplementedError", exc[key][0], exc[key][2]),
        ]
    for name in cls["all"]:                                    # —— 全解类：选解契约 + 全解统计 ——
        ana, stats = data["ana"][name], data["stats"][name]    # 局部别名（行宽友好）
        sa = data["sample_all"][name]                          # 样本全解统计
        key = f"{name}·不可达位姿 solve_all"
        asserts += [
            (f"{name}·选解全成功", ana["n_ok"] == N_SAMPLES,
             f"{ana['n_ok']}/{N_SAMPLES} 组 success 且解在软限位内"),
            (f"{name}·选解回代残差", ana["max_err"] <= ANALYTIC_TOL,
             f"最大 {ana['max_err']:.2e}（阈 {ANALYTIC_TOL:.0e}，位置 m + 姿态 rad）"),
            (f"{name}·全解统计全成功", all(r[2] for r in stats["rows"]),
             f"{N_ALL_RAND} 组随机目标（种子 {SEED_ALLSTAT}）solve_all 全部 success"),
            (f"{name}·全解数范围合法",
             all(1 <= r[0] <= 8 for r in stats["rows"]) and all(1 <= r[0] <= 8 for r in sa),
             f"统计 {N_ALL_RAND} 组 K {stats['k_min']}~{stats['k_max']}；样本 K "
             f"{min(r[0] for r in sa)}~{max(r[0] for r in sa)}（应 1~8）"),
            (f"{name}·有效解不少于 1", all(r[1] >= 1 for r in stats["rows"]),
             f"软限位内有效解 {stats['v_min']}~{stats['v_max']} 组/目标"),
            (f"{name}·不可达空解集", exc[key][0], exc[key][2]),
        ]
    asserts += [                                               # —— 门面：类型校验（与激活成员无关）——
        ("门面·solve_ikine 类型校验", exc["门面·solve_ikine pose 类型"][0],
         exc["门面·solve_ikine pose 类型"][2]),
        ("门面·solve_ikine_all 类型校验", exc["门面·solve_ikine_all pose 类型"][0],
         exc["门面·solve_ikine_all pose 类型"][2]),
    ]
    for key, cr in cross.items():                              # —— 交叉：每个（迭代 × 全解）配对 ——
        asserts.append((f"{key}·交叉构型一致",
                        cr["n_conv"] == cr["n_cmp"]
                        and cr["d_max"][0] <= CROSS_D_TOL and cr["d_max"][1] <= CROSS_D_TOL,
                        f"收敛组最近欧氏最大 {cr['d_max'][0]:.2e}、折算最大 {cr['d_max'][1]:.2e}"
                        f"（阈 {CROSS_D_TOL:.0e}；紧容差 tol={CROSS_TOL_NUM:.0e}）"))
    asserts += data["smoke"]                                   # —— 门面冒烟：每已配置成员 2 项 ——
    return asserts


def build_conclusion(data: dict) -> list:
    """由结构化检查结果装配分析结论行：[(条目, 结论文本)]（数值均取自本次实测）。"""
    rows = []                                                  # [(条目, 结论文本)]
    for name, _inst, ok, note, _cfg in data["members"]:        # 适用性结论（未进全量检查的成员）
        if ok is False:
            rows.append((f"{name}·适用性", f"已配置但构造/探测失败（记断言失败）：{note}"))
        elif ok is None:
            rows.append((f"{name}·适用性", f"本型号不适用（未配置，观察行不计分母）：{note}"))
    for name in data["names"]:                                 # 往返结论（全员）
        rt = data["rt"][name]
        if rt["n_ok"]:                                         # 至少一组成功才有误差统计
            err_brief = (f"位置误差最大 {rt['max_pos']:.1e} m、姿态误差最大 {rt['max_rot']:.1e} rad、"
                         f"平均迭代 {rt['mean_iter']:.0f} 次")
        else:                                                  # 全失败属异常情形，如实报告
            err_brief = "本次无成功组（异常，请检查模型配置）"
        rows.append((f"{name}·往返", f"{rt['n_ok']}/{N_SAMPLES} 组 success=True；{err_brief}"))
    for name in data["cls"]["iter"]:                           # tol/iters 敏感性结论（迭代类）
        res = {k: r for k, r in data["param"][name]}           # 参数组名 → IKResult
        r_loose = res["tol=1e-1（松）"]                        # 松容差组结果（结论引用）
        r_tight = res["tol=1e-6（紧）"]                        # 紧容差组结果
        r_few = res["iters=1（过小）"]                         # 过小迭代上限组结果
        r_many = res["iters=200（默认）"]                      # 默认迭代上限组结果
        rows.append((f"{name}·tol 影响",
                     f"1e-1→1e-6：err {fmt_err(r_loose.err)}→{fmt_err(r_tight.err)}，"
                     f"n_iter {r_loose.n_iter}→{r_tight.n_iter}（收紧 → 残差更小）"))
        rows.append((f"{name}·iters 影响",
                     f"iters=1：success={r_few.success}；iters=200：success={r_many.success}"
                     f"（上限过小 → 未收敛）"))
    for name in data["cls"]["all"]:                            # 选解契约 + 全解结论（全解类）
        ana, stats = data["ana"][name], data["stats"][name]    # 局部别名（行宽友好）
        sa = data["sample_all"][name]                          # 样本全解统计
        rows.append((f"{name}·选解契约",
                     f"{ana['n_ok']}/{N_SAMPLES} 组 success 且在软限位内，"
                     f"回代残差最大 {ana['max_err']:.1e}"))
        rows.append((f"{name}·全解",
                     f"样本全解数 {min(r[0] for r in sa)}~{max(r[0] for r in sa)} 组/目标，"
                     f"软限位内有效 {min(r[1] for r in sa)}~{max(r[1] for r in sa)} 组；"
                     f"统计 {N_ALL_RAND} 组同口径 K {stats['k_min']}~{stats['k_max']}、"
                     f"有效 {stats['v_min']}~{stats['v_max']}"))
    for key, cross in data["cross"].items():                   # 交叉结论（逐配对）
        if cross["n_conv"]:                                    # 有收敛可比样本才给一致性结论
            cross_brief = (f"收敛组最近欧氏距离最大 {cross['d_max'][0]:.2e} rad"
                           f"（整圈折算 {cross['d_max'][1]:.2e} rad，紧容差 tol={CROSS_TOL_NUM:.0e}）")
            if cross["n_cmp"] > cross["n_conv"]:               # 存在未收敛的可比样本时补充说明
                cross_brief += f"；另 {cross['n_cmp'] - cross['n_conv']} 组迭代解未收敛（距离仅反映最优尝试）"
        else:                                                  # 无收敛可比样本：如实标注
            cross_brief = "—（本次无收敛的可比样本）"
        rows.append((f"{key}·交叉验证", cross_brief))
    rows.append(("异常路径", "不可达位姿各成员均 success=False；迭代类直连 solve_all → "
                             "NotImplementedError；pose 非 Pose → TypeError"))
    return rows


def assert_stats(asserts: list) -> tuple:
    """断言统计：(通过数, 分母数, 观察行数)；ok=None 观察行不计分母。"""
    n_pass = sum(1 for _, ok, _ in asserts if ok is True)      # 通过数
    n_all = sum(1 for _, ok, _ in asserts if ok is not None)   # 分母数（不含观察行）
    return n_pass, n_all, len(asserts) - n_all                 # 观察行数 = 总数 − 分母数


# ============================================================
# headless 形态：纯 CLI（零 Qt 依赖），①~⑦ 分节 + 断言统计
# ============================================================
def headless_main(arm, model: str) -> None:
    """headless 主流程：①概览 → ②~⑥五类检查 → ⑦分析结论 + 断言统计，并按结果设退出码。

    被测成员 = REGISTRY 全量（构造+探测+二分，见 build_members）中探测通过者；
    能力分类（全解类 / 迭代类）决定各成员跑哪些专属节，全员跑通用节，专属节无
    适用成员时跳过并注明（不进断言）；ok=None 观察行不计断言分母。
    """
    fe = str(arm.get_config()["joyarm"]["frame_end"])          # 直连求解的目标帧口径
    members = build_members(arm, model, fe)                    # REGISTRY 全量成员记录
    pairs = ok_members(members)                                # 探测通过成员
    names = [n for n, _ in pairs]                              # 被测成员（字母序）
    cls = classify_members(pairs)                              # 能力分类（实例方法覆写判定）
    print("=" * 78)
    print(f"ikine 逆运动学离线测试（headless）    型号：{model}")  # 标题行
    print("=" * 78)
    print("① 离线创建与 ikine 域概览（无需硬件；REGISTRY 全量成员 + 适用性二分）")  # 大节 ①
    soft = arm.joint_limits_soft_arm                           # 软限位：采样与有效解判定基准
    print(f"   ikine 域 REGISTRY 全量成员（{len(members)} 名）：{[m[0] for m in members]}")
    print(f"   其中探测通过进入全量检查：{names}；已配置于 yaml robotics.ikine："
          f"{sorted(yaml_solver_specs(model))}")
    for name, _i, ok, note, _cfg in members:                   # 二分行：构造/探测失败显式列出
        if ok is False:
            print(f"   [✗] {name} 已配置但构造/适用性探测失败（记断言失败，不跑其余检查）：{note}")
        elif ok is None:
            print(f"   [—] {name} 本型号不适用（未配置，观察行不计断言分母）：{note}")
    print(f"   能力分类：全解类（覆写 solve_all）{cls['all']}；迭代类 {cls['iter']}")
    print(f"   ikine 域当前激活：{arm.get_activated_ikine_solver()}")
    print(f"   软限位 q_min：{np.round(soft.q_min, 3)}")        # 各关节下限（rad）
    print(f"   软限位 q_max：{np.round(soft.q_max, 3)}")        # 各关节上限（rad）
    print("=" * 78)
    print("② 数学/契约自检（全员往返 + 迭代类参数敏感性 + 全解类选解契约）")  # 大节 ②
    print("-" * 78)
    insts = dict(pairs)                                        # {注册名: 直连实例}
    data = {"fe": fe, "members": members, "names": names,      # 结论/断言装配容器（与 GUI 同构）
            "insts": insts, "cls": cls}
    data["rt"] = {n: check_roundtrip(arm, n, insts[n], fe, verbose=True) for n in names}  # 逐成员往返表
    data["param"] = {}                                         # 迭代类参数敏感性表
    for name in cls["iter"]:
        data["param"][name] = check_param(arm, name, insts[name], fe, verbose=True)
    if not cls["iter"]:
        print("   — 无迭代类成员，参数敏感性节跳过（不适用，不进断言）")
    data["ana"] = {}                                           # 全解类选解契约表
    for name in cls["all"]:
        data["ana"][name] = check_analytic_contract(
            arm, name, insts[name], fe, [row[1] for row in data["rt"][name]["rows"]], verbose=True)
    if not cls["all"]:
        print("   — 无全解类成员，选解契约节跳过（不适用，不进断言）")
    print("=" * 78)
    print("③ 边界与鲁棒性（全解类 solve_all 全解统计 + 样本全解展开）")  # 大节 ③
    print("-" * 78)
    data["stats"], data["sample_all"], data["expand"] = {}, {}, {}  # 逐全解类成员容器
    for name in cls["all"]:
        data["stats"][name] = check_all_stats(arm, name, insts[name], verbose=True)  # 全解统计
        data["sample_all"][name] = check_sample_all(           # 逐样本全解统计
            arm, name, insts[name], [row[1] for row in data["rt"][name]["rows"]], verbose=True)
        data["expand"][name] = check_sample_expand(            # 样本全解展开（①样本 1）
            arm, name, insts[name], data["rt"][name]["rows"][0][1], verbose=True)
    if not cls["all"]:
        print("   — 无覆写 solve_all 的成员，全解统计 / 样本展开节跳过（不适用，不进断言）")
    print("=" * 78)
    print("④ 异常路径（不可达位姿与误用接口，逐成员直连实测类型与消息）")  # 大节 ④
    print("-" * 78)
    data["exc"] = check_exceptions(arm, pairs, cls, fe, verbose=True)  # 逐成员逐用例实测
    print("=" * 78)
    print("⑤ 多实现交叉对比（迭代类解 ↔ 全解类解集，紧容差复解）")  # 大节 ⑤
    print("-" * 78)
    data["cross"] = {}                                         # {配对名: 交叉结果}
    for name_all in cls["all"]:
        for name_iter in cls["iter"]:
            data["cross"][f"{name_iter}↔{name_all}"] = check_cross(
                arm, name_iter, insts[name_iter], name_all, insts[name_all], fe,
                data["rt"][name_iter]["rows"], verbose=True)
    if not data["cross"]:
        print("   — 成员不足（无迭代 × 全解配对），交叉对比节跳过（显「—」，不进断言）")
    print("=" * 78)
    print("⑥ 门面切换冒烟（已配置成员 set_ikine_solver + 门面求解一次）")  # 大节 ⑥
    print("-" * 78)
    data["smoke"] = facade_smoke(arm, fe)                      # 每已配置成员 2 断言
    for a_name, ok_v, detail in data["smoke"]:
        print(f"   [{'✓' if ok_v else '✗'}] {pad(a_name, 46)}{detail}")
    print("=" * 78)
    print("⑦ 分析结论（数值均取自本次运行实测）")               # 大节 ⑦：结论
    print("-" * 78)
    concl = build_conclusion(data)                             # 结论行（条目名含成员注册名）
    w_label = max(disp_w(k) for k, _ in concl) + 2             # 条目列宽（按最长条目自适应）
    for name, text in concl:                                   # 两列对齐逐行打印
        print(f"   {pad(name, w_label)}{text}")
    print("-" * 78)
    asserts = build_assertions(data)                           # 断言清单（两形态共用装配）
    for name, ok, detail in asserts:                           # 逐断言打印证据行（✓/✗/—三态）
        mark = "✓" if ok is True else ("✗" if ok is False else "—")
        print(f"   [{mark}] {pad(name, 52)}{detail}")
    n_pass, n_all, n_obs = assert_stats(asserts)               # 统计（观察行不计分母）
    print("-" * 78)
    tail = f"，另有 {n_obs} 项观察行不计分母" if n_obs else ""  # 有观察行时注明口径
    print(f"断言统计：{n_pass}/{n_all} 项通过{tail}")
    sys.exit(0 if n_pass == n_all else 1)                      # 全过 0 / 任一未过 1


# ============================================================
# 以下为 GUI 形态专用（headless 导入本模块时整段不执行）
# ============================================================
if not HEADLESS:

    class _QuietPage(QWebEnginePage):
        """静音网页页：吞掉 meshcat 页面的 JS 控制台消息。

        Qt 默认把网页 console 输出透传到终端（meshcat 加载 STL 会刷数十行
        「_meshfile is deprecated」弃用告警）；meshcat 前端日志对本工具无行动
        价值，页面整体异常已由 MeshcatPanel 的降级路径兜底，故全部静默。
        """

        def javaScriptConsoleMessage(self, level, message, line, source) -> None:
            """覆写为空：不转发任何 JS 控制台消息（QtWebEngine 约定回调）。"""
            pass


    class MeshcatPanel(QWidget):
        """URDF 真实外观的 3D 视图面板（QWebEngineView 内嵌 meshcat 页面）。

        场景构建与 joyarm.py 的 start_state_viz 同法：URDF 按
        robot_model/<型号>/urdf/<型号>.urdf 推导（由 robot_model 包定位）→
        pin.buildGeomFromUrdf（COLLISION/VISUAL 各一次，package_dirs 指向 URDF
        所在目录）→ meshcat.Visualizer → MeshcatVisualizer.initViewer +
        loadViewerModel；姿态刷新经 viz.display(q)。任一步失败（含离屏渲染受限）
        → 面板降级为提示 QLabel，不影响右侧测试功能。
        """

        def __init__(self, arm, model: str, parent=None):
            """构建 meshcat 场景并嵌入网页视图；失败降级。

            :param arm: 离线 JoyArm 对象（提供 pin_model）。
            :param model: 型号名（= robot_model/<型号>/ 目录名）。
            """
            super().__init__(parent)
            self._viz = None                                 # MeshcatVisualizer（构建成功时持有）
            self._server_proc = None                         # meshcat-server 子进程（收尾终止用）
            self.view = None                                 # QWebEngineView（构建成功时持有）
            layout = QVBoxLayout(self)                       # 布局：成功放视图，失败放提示
            layout.setContentsMargins(0, 0, 0, 0)
            try:
                urdf_dir = Path(next(iter(robot_model.__path__))) / model / "urdf"  # URDF 所在目录
                urdf = urdf_dir / f"{model}.urdf"            # robot_model/<型号>/urdf/<型号>.urdf
                geom_kw = dict(package_dirs=[str(urdf_dir)])  # URDF 内 mesh 为相对路径，须给包目录
                collision = pin.buildGeomFromUrdf(arm.pin_model, str(urdf),  # 碰撞几何
                                                  pin.GeometryType.COLLISION, **geom_kw)
                visual = pin.buildGeomFromUrdf(arm.pin_model, str(urdf),  # 外观几何
                                               pin.GeometryType.VISUAL, **geom_kw)
                viewer = meshcat.Visualizer()                # 拉起 meshcat-server 子进程
                self._server_proc = viewer.window.server_proc  # 立即登记：后续步骤失败也能回收
                viz = MeshcatVisualizer(arm.pin_model, collision, visual)  # 缩减模型 + 两类几何
                viz.initViewer(viewer=viewer)
                viz.loadViewerModel()
                viz.display(np.zeros(arm.n_arm))             # 初始零位形
                self.view = QWebEngineView(self)             # 共享 OpenGL 上下文（入口已设）
                self.view.setPage(_QuietPage(self.view))     # 静音页：拦截 meshcat 的 JS 控制台刷屏
                self.view.load(QUrl(viewer.url()))           # 加载 meshcat 页
                layout.addWidget(self.view)
                self._viz = viz                              # 全部成功才登记，供 display 使用
                print(f"   meshcat 3D 视图已就绪（{viewer.url()}）")
            except Exception as e:                           # 构建失败：整体降级，不崩溃
                tip = QLabel("3D 视图不可用（meshcat 场景构建失败），右侧测试功能不受影响。\n"
                             f"原因：{type(e).__name__}: {e}")  # 降级提示标签
                tip.setWordWrap(True)
                tip.setAlignment(Qt.AlignCenter)
                layout.addWidget(tip)
                print(f"   meshcat 3D 视图构建失败，降级为文字提示：{brief(e)}")

        def display(self, q) -> None:
            """刷新机械臂姿态到关节角 q（失败即停用并提示，避免反复报错）。"""
            if self._viz is None:
                return
            try:
                self._viz.display(np.asarray(q, dtype=float))
            except Exception as e:
                self._viz = None                             # 置空：后续调用直接跳过
                print(f"   meshcat 姿态刷新失败，3D 视图停用：{brief(e)}")

        def shutdown(self) -> None:
            """收尾：预约删除网页视图，并终止 meshcat-server 子进程。

            视图删除经 deleteLater 预约，由 dispose_window 统一冲刷执行（须先于
            QApplication 析构，否则 WebEnginePage 晚于 profile 释放会告警甚至段错误）。
            """
            if self.view is not None:
                self.view.deleteLater()                      # 预约删除（dispose_window 冲刷执行）
                self.view = None
            if self._server_proc is not None:
                try:
                    self._server_proc.terminate()
                    self._server_proc.wait(timeout=2.0)
                except Exception:
                    pass                                     # 收尾尽力而为，异常不再上抛
                self._server_proc = None                     # 幂等：重复调用不再终止


# ============================================================
# GUI 主窗口：左 3D 解位形 + 右（目标位姿输入 / 表 1 自检结论 / 表 2 求解结果 / 表 3 多解对比）
# ============================================================
if not HEADLESS:

    def fit_table_height(table: QTableWidget) -> None:
        """表高精确贴合内容：固定行高，表高 = 表头 + 全部行 + 边框，关闭竖向滚动条。

        不用 QSizePolicy.Maximum：它依据 QTableWidget 的默认 sizeHint（与行数无关），
        行少时留白、行多时被布局压缩出滚动条并裁掉末行（与 chapt2_R_demo 同法规避）。
        """
        vh = table.verticalHeader()                          # 行表头（已隐藏，只用其行高设置）
        vh.setSectionResizeMode(QHeaderView.Fixed)           # 行高固定，不随布局伸缩
        vh.setDefaultSectionSize(ROW_H)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # 全部行可见，无需内滚动
        table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                             + table.rowCount() * ROW_H + table.frameWidth() * 2 + 2)


    def centered_item(text: str) -> QTableWidgetItem:
        """新建居中对齐的只读单元格（三张表统一对齐口径）。"""
        item = QTableWidgetItem(text)                        # 单元格文本
        item.setTextAlignment(Qt.AlignCenter)                # 水平垂直居中
        return item


    class IkineTestWindow(QMainWindow):
        """ikine 交互测试主窗口：启动检查填三表，「计算」按输入目标全量刷新。

        表 1 / 表 2 的行 = REGISTRY 全量成员中探测通过者（字母序），新注册成员
        自动纳入（能力分类决定各行的专属检查口径）；不适用成员在控制台按二分
        口径显式列出（已配置记断言失败 / 未配置记观察行）。
        """

        CHECK_HEADERS = ("成员注册名", "数学/契约自检", "边界与鲁棒性", "异常路径测试", "多实现交叉")
        RESULT_HEADERS = ("成员注册名", "success", "q 解 (rad)", "err", "n_iter", "直连耗时")

        def __init__(self, arm, model: str):
            """构建窗口并完成启动检查（秒级同步执行，规模见模块常量注释）。

            :param arm: 离线 JoyArm 对象（门面冒烟节与目标生成使用）。
            :param model: 型号名（yaml 构造参数定位 + URDF）。
            """
            super().__init__()
            self._arm = arm                                  # 离线 JoyArm 对象（目标生成与门面冒烟）
            self._model = model                              # 型号名（yaml 构造参数定位 + URDF）
            self._fe = str(arm.get_config()["joyarm"]["frame_end"])  # cfg 末端帧名（直连求解帧口径）
            self._members = build_members(arm, model, self._fe)  # REGISTRY 全量成员记录
            self._pairs = ok_members(self._members)          # 探测通过成员 [(注册名, 实例)]
            self._names = [n for n, _ in self._pairs]        # 被测成员（字母序；表 1/2 行序）
            self._insts = dict(self._pairs)                  # {注册名: 直连实例}
            self._cls = classify_members(self._pairs)        # 能力分类 {all / iter}
            self._disp = (self._cls["iter"] or self._names)[0]  # 3D 显示解的成员（优先迭代类）
            self._pose_cur = arm.solve_fkine(arm.home_arm)   # 当前生效目标位姿（初始 FK(home)）
            self._data = {}                                  # run_all_checks 结构化结果
            self._asserts = []                               # 断言清单 [(名称, ok 或 None, 详情)]
            self._results = {}                               # 当前目标求解结果 {注册名: IKResult}
            self._timing = {}                                # 直连耗时（去极值均值，秒）{注册名: float}
            self._cross_rows = []                            # 表 3 数据行（样本 + 当前输入）
            self._cross_max = (0.0, 0.0)                     # 表 3 收敛组最大值 (欧氏, 折算)
            self.setWindowTitle(f"ikine 逆运动学交互测试（{model}）")
            self.resize(1500, 920)
            print("=" * 78)
            print(f"ikine 逆运动学交互测试：型号 {model}（离线，无需硬件）")
            print(f"   n_arm={arm.n_arm}，ikine 域 REGISTRY 全量成员（{len(self._members)} 名）："
                  f"{[m[0] for m in self._members]}")
            print(f"   其中探测通过（进入全量检查）：{self._names}；"
                  f"已配置（get_ikine_solvers）：{arm.get_ikine_solvers()}")
            for name, _i, ok, note, _cfg in self._members:   # 二分行：未进全量检查的成员显式列出
                if ok is False:
                    print(f"   [✗] {name} 已配置但构造/适用性探测失败（记断言失败）：{note}")
                elif ok is None:
                    print(f"   [—] {name} 本型号不适用（未配置，观察行不计断言分母）：{note}")
            print(f"   能力分类：全解类 {self._cls['all']}；迭代类 {self._cls['iter']}")
            print(f"   往返样本 {N_SAMPLES} 组（种子 {SEED_ROUNDTRIP}）、全解统计 {N_ALL_RAND} 组"
                  f"（种子 {SEED_ALLSTAT}）——固定种子可复现")
            self._build_ui()
            self._recompute_all(verbose=True)                # 按 FK(home) 目标算好三张表（详情打印一次）

        # ---------------- UI 构建 ----------------
        def _build_ui(self) -> None:
            """搭建界面：左右分栏——左 meshcat 3D 解位形，右输入区 + 表 1 + 表 2 + 表 3。"""
            central = QWidget()                              # 中央部件（承载左右分栏）
            self.setCentralWidget(central)
            h = QHBoxLayout(central)                         # 左右分栏布局
            self.meshcat_panel = MeshcatPanel(self._arm, self._model, self)  # 左栏（失败自降级）
            h.addWidget(self.meshcat_panel, 3)
            right = QWidget()                                # 右栏容器（便于按比例分配宽度）
            rv = QVBoxLayout(right)                          # 右栏自上而下：输入 / 表 1 / 表 2 / 表 3
            rv.addWidget(self._build_input_group())
            rv.addWidget(self._build_check_table())
            rv.addWidget(self._build_result_table())
            rv.addWidget(self._build_cross_table())
            rv.addStretch(1)                                 # 各表高度贴合内容，余量留在底部
            scroll = QScrollArea()                           # 表格增多致总高超窗时整栏滚动（不裁单表）
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidget(right)
            h.addWidget(scroll, 5)

        def _build_input_group(self) -> QGroupBox:
            """输入区：目标位姿 xyz 三框 + rpy 三框（初始 FK(home)）+「计算」+ 提示标签。"""
            box = QGroupBox("目标位姿输入")                  # 输入分组框
            v = QVBoxLayout(box)                             # 分组内纵向布局
            row1 = QHBoxLayout()                             # 第一行：位置 xyz
            row1.addWidget(QLabel("位置 xyz (m)："))
            self.pos_edits = []                              # 位置输入框（x/y/z 三个）
            for val in np.asarray(self._pose_cur.position, dtype=float):
                edit = QLineEdit(f"{float(val):.4f}")        # 初始 = FK(home) 位置分量
                edit.setToolTip("目标位置分量，单位米；非法输入红字提示且不刷新")
                self.pos_edits.append(edit)
                row1.addWidget(edit, 1)
            v.addLayout(row1)
            row2 = QHBoxLayout()                             # 第二行：姿态 rpy + 按钮
            row2.addWidget(QLabel("姿态 rpy (rad)："))
            self.rpy_edits = []                              # 姿态输入框（roll/pitch/yaw 三个）
            for val in quat_to_rpy(np.asarray(self._pose_cur.orientation, dtype=float)):
                edit = QLineEdit(f"{float(val):.4f}")        # 初始 = FK(home) 姿态的 rpy 分量
                edit.setToolTip("目标姿态 RPY 角（外旋 X-Y-Z），单位弧度；内部转四元数构造 Pose")
                self.rpy_edits.append(edit)
                row2.addWidget(edit, 1)
            self.calc_btn = QPushButton("计算")              # 「计算」按钮（点击触发 _on_compute）
            self.calc_btn.clicked.connect(self._on_compute)
            row2.addWidget(self.calc_btn)
            v.addLayout(row2)
            self.hint = QLabel("启动检查完成，当前目标 = FK(home_arm)；修改位姿后点击「计算」刷新。")
            self.hint.setWordWrap(True)
            v.addWidget(self.hint)
            return box

        def _build_check_table(self) -> QGroupBox:
            """表 1「自检结论表」：行 = 探测通过成员（字母序），列 = 四检查结论（细节进悬浮提示）。"""
            box = QGroupBox("自检结论表")                    # 表 1 分组框
            v = QVBoxLayout(box)                             # 分组内纵向布局
            n_col = len(self.CHECK_HEADERS)                  # 列数（5）
            self.check_table = QTableWidget(len(self._names), n_col)  # 行 = 探测通过成员数
            self.check_table.setHorizontalHeaderLabels(self.CHECK_HEADERS)
            self.check_table.verticalHeader().setVisible(False)
            self.check_table.setEditTriggers(QTableWidget.NoEditTriggers)  # 只读结果表
            header = self.check_table.horizontalHeader()     # 表头（逐列设伸缩模式）
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 注册名列贴合内容
            for c in range(1, n_col):
                header.setSectionResizeMode(c, QHeaderView.Stretch)  # 结论列等宽铺满
            for r, name in enumerate(self._names):
                self.check_table.setItem(r, 0, centered_item(name))
                for c in range(1, n_col):
                    self.check_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            fit_table_height(self.check_table)               # 表高贴合行数（无留白、无内滚动）
            v.addWidget(self.check_table)
            return box

        def _build_result_table(self) -> QGroupBox:
            """表 2「求解结果表」：每行一个探测通过成员，列当前目标位姿的单解结果与耗时。"""
            box = QGroupBox("求解结果表")                    # 表 2 分组框
            v = QVBoxLayout(box)                             # 分组内纵向布局
            n_col = len(self.RESULT_HEADERS)                 # 列数（6）
            self.result_table = QTableWidget(len(self._names), n_col)  # 行数 = 探测通过成员数
            self.result_table.setHorizontalHeaderLabels(self.RESULT_HEADERS)
            self.result_table.horizontalHeaderItem(5).setToolTip(  # 耗时口径入悬浮提示
                f"同一目标位姿直连实例调用 {N_TIMING} 次，剔除最大最小后取中间 3 次平均"
                f"（inst.solve(arm, pose, frame, q0) 基类签名口径，不含门面校验开销）；q0 统一 home_arm")
            self.result_table.verticalHeader().setVisible(False)
            self.result_table.setEditTriggers(QTableWidget.NoEditTriggers)  # 只读结果表
            header = self.result_table.horizontalHeader()    # 表头（逐列设伸缩模式）
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 注册名列贴合内容
            for c in range(1, n_col):
                header.setSectionResizeMode(c, QHeaderView.Stretch)  # 其余列等宽铺满
            for r, name in enumerate(self._names):
                self.result_table.setItem(r, 0, centered_item(name))
                for c in range(1, n_col):
                    self.result_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            fit_table_height(self.result_table)              # 表高贴合内容（不再吞占剩余高度）
            v.addWidget(self.result_table)
            return box

        def _cross_pairs(self) -> list:
            """交叉对比配对列表 [(迭代类, 全解类)]；空表 = 无可比（表 3 与交叉列显「—」）。"""
            return [(i, a) for a in self._cls["all"] for i in self._cls["iter"]]

        def _cross_headers(self) -> tuple:
            """表 3 列头：首个配对的两成员名入列头；无配对时用通用名（全表显「—」）。"""
            pairs = self._cross_pairs()
            if pairs:
                it, al = pairs[0]                            # GUI 展示首个配对（多配对明细见控制台）
                return ("样本", f"{it} success", f"{al} K",
                        "最近欧氏距离 (rad)", "整圈折算 (rad)", "最近解号")
            return ("样本", "迭代解 success", "全解 K",
                    "最近欧氏距离 (rad)", "整圈折算 (rad)", "最近解号")

        def _build_cross_table(self) -> QGroupBox:
            """表 3「多解对比表」：首个配对的往返样本 + 当前输入行 + 汇总行（收敛组最大距离）。"""
            n_rows = N_SAMPLES + 2                           # 数据 6 行（样本）+ 当前输入 + 汇总
            headers = self._cross_headers()                  # 列头（首个配对成员名入列头）
            box = QGroupBox("多解对比表（迭代解 ↔ 全解集）")  # 表 3 分组框
            v = QVBoxLayout(box)                             # 分组内纵向布局
            n_col = len(headers)                             # 列数（6）
            self.cross_table = QTableWidget(n_rows, n_col)   # 行数固定（fit 前定死）
            self.cross_table.setHorizontalHeaderLabels(headers)
            self.cross_table.horizontalHeaderItem(3).setToolTip(  # 距离口径入悬浮提示
                f"迭代类解以紧容差 tol={CROSS_TOL_NUM:.0e} 复解后到全解类解集的最近距离；"
                f"折算距离 = 逐关节角差折算到 (-π, π] 后的欧氏范数")
            self.cross_table.verticalHeader().setVisible(False)
            self.cross_table.setEditTriggers(QTableWidget.NoEditTriggers)  # 只读结果表
            header = self.cross_table.horizontalHeader()     # 表头（逐列设伸缩模式）
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 样本列贴合内容
            for c in range(1, n_col):
                header.setSectionResizeMode(c, QHeaderView.Stretch)  # 其余列等宽铺满
            for r in range(n_rows):
                for c in range(n_col):
                    self.cross_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            for c in range(n_col):                           # 表尾汇总行加粗，与数据行区分
                cell = self.cross_table.item(n_rows - 1, c)
                font = cell.font()
                font.setBold(True)
                cell.setFont(font)
            fit_table_height(self.cross_table)               # 8 行全部可见（不再被压出滚动条）
            v.addWidget(self.cross_table)
            return box

        # ---------------- 全量重算（启动与「计算」同一路径） ----------------
        def _recompute_all(self, verbose: bool = True) -> None:
            """按 self._pose_cur 重算全部数据并填三张表（启动与「计算」共用同一路径）。

            四类检查与目标位姿无关，仍一并重算——保证任何时刻三张表与最新状态一致、
            无过期单元格；规模控制在秒级（见模块常量注释）。verbose=True 打印逐表
            详情（启动一次），False 只打汇总行（「计算」）。
            """
            arm, pose = self._arm, self._pose_cur            # 局部别名（行宽友好）
            t0 = time.perf_counter()                         # 计时起点
            if verbose:
                print("-" * 78)
                print(f"   启动检查：② 逐成员往返/参数/契约（种子 {SEED_ROUNDTRIP}） / "
                      f"③ 全解统计 {N_ALL_RAND} 组（种子 {SEED_ALLSTAT}） / ④ 异常路径 /"
                      f" ⑤ 交叉对比 / ⑥ 门面冒烟 ……")
            self._data = run_all_checks(arm, self._model, verbose=verbose)  # 逐成员遍历检查（结构化结果）
            self._asserts = build_assertions(self._data)     # 断言清单（与 headless 同装配）
            self._results, self._timing = {}, {}             # 当前目标结果与耗时
            for name in self._names:                         # 表 2：逐成员直连解当前目标
                res, sec = timed_solve(self._insts[name], arm, pose, self._fe, arm.home_arm)  # 结果 + 耗时
                self._results[name] = res
                self._timing[name] = sec
            self._fill_cross_rows()                          # 表 3（样本行来自 ④ 数据 + 当前输入行）
            self._fill_result_rows()                         # 表 2
            self._fill_check_rows()                          # 表 1
            n_pass, n_all, n_obs = assert_stats(self._asserts)  # 统计（观察行不计分母）
            print(f"   断言统计：{n_pass}/{n_all} 项通过（与 --headless 同口径；"
                  f"观察行 {n_obs} 项不计分母）")
            print(f"   {'启动检查' if verbose else '重算'}完成，用时 {time.perf_counter() - t0:.2f} s")

        def _fill_cross_rows(self) -> None:
            """填表 3：首个配对的④样本数据行 + 当前输入行 + 表尾汇总行；无配对时全表显「—」。"""
            pairs = self._cross_pairs()
            if not pairs:                                    # 无迭代 × 全解配对：全表显「—」（fkine 先例）
                for r in range(self.cross_table.rowCount()):
                    for c in range(self.cross_table.columnCount()):
                        self.cross_table.item(r, c).setText("—")
                return
            it, al = pairs[0]                                # GUI 展示首个配对（多配对明细见控制台）
            self._cross_max = (0.0, 0.0)                     # 每轮重算滚动清零
            cross = self._data["cross"][f"{it}↔{al}"]        # 首个配对的④交叉结果
            for r, (idx, it_ok, k, d_plain, d_wrap, k_near) in enumerate(cross["rows"]):
                self._set_cross_row(r, f"样本 {idx}", it_ok, k, d_plain, d_wrap, k_near)
                if it_ok and d_plain is not None:            # 收敛且可比才计入汇总
                    self._cross_max = (max(self._cross_max[0], d_plain), max(self._cross_max[1], d_wrap))
            k, d_plain, d_wrap, k_near = cross_one(          # 当前输入（④ 口径，直连实例）
                self._arm, self._insts[it], self._insts[al], self._fe, self._pose_cur)
            it_ok = self._results[it].success                # 迭代类成员默认 tol 解是否收敛
            self._set_cross_row(N_SAMPLES, "当前输入", it_ok, k, d_plain, d_wrap, k_near)
            if it_ok and d_plain is not None:
                self._cross_max = (max(self._cross_max[0], d_plain), max(self._cross_max[1], d_wrap))
            r = N_SAMPLES + 1                                # 汇总行号（数据行之后第一行）
            self.cross_table.item(r, 0).setText(f"收敛组最大（阈 {CROSS_D_TOL:.0e}）")
            for c in range(1, 3):                            # success/K 列汇总行显「—」
                self.cross_table.item(r, c).setText("—")
            self.cross_table.item(r, 3).setText(f"{self._cross_max[0]:.2e} rad")  # 欧氏最大
            self.cross_table.item(r, 4).setText(f"{self._cross_max[1]:.2e} rad")  # 折算最大
            self.cross_table.item(r, 5).setText("—")

        def _set_cross_row(self, r: int, label: str, it_ok, k, d_plain, d_wrap, k_near) -> None:
            """写表 3 单个数据行（无可比距离时距离列显「—」）。"""
            self.cross_table.item(r, 0).setText(label)
            self._set_cell(self.cross_table, r, 1, "是" if it_ok else "否")
            self._set_cell(self.cross_table, r, 2, f"{k}")
            self._set_cell(self.cross_table, r, 3, f"{d_plain:.3e}" if d_plain is not None else "—")
            self._set_cell(self.cross_table, r, 4, f"{d_wrap:.3e}" if d_wrap is not None else "—")
            self._set_cell(self.cross_table, r, 5, f"{k_near}" if k_near is not None else "—")

        def _fill_result_rows(self) -> None:
            """填表 2：逐成员当前目标的 q 解 / err / n_iter / 耗时（细节进悬浮提示）。"""
            arm, pose = self._arm, self._pose_cur            # 局部别名
            for r, name in enumerate(self._names):
                res = self._results[name]                    # 本行成员的当前结果
                is_iter = name in self._cls["iter"]          # 能力口径（悬浮提示文案随类切换）
                d_pos, d_rot = (pose_gap(pose, arm.solve_fkine(res.q))
                                if res.success else (float("inf"), float("inf")))  # 回代分项误差
                self._set_cell(self.result_table, r, 1, "是" if res.success else "否")
                self._set_cell(self.result_table, r, 2,
                               fmt_vec(res.q) if res.q is not None else "None",
                               "迭代类为最优尝试解（未收敛时）" if is_iter else "全解类无可行解时为 None")
                self._set_cell(self.result_table, r, 3, fmt_err(res.err),
                               "全解类 err 为契约值 0" if not is_iter
                               else "位置范数 m + 姿态范数 rad 之和；实际回代残差见本行耗时列悬浮")
                self._set_cell(self.result_table, r, 4, f"{res.n_iter}",
                               "迭代类 = 全部起点迭代数之和" if is_iter else "全解类恒 0")
                self._set_cell(self.result_table, r, 5, fmt_ms(self._timing[name]),
                               f"FK 回代分项误差：位置 {d_pos:.2e} m、姿态 {d_rot:.2e} rad")

        def _fill_check_rows(self) -> None:
            """填表 1：行 = 探测通过成员，四列检查结论（数值细节进悬浮提示）。

            列口径按能力分类映射（不适用成员不进行，二分结论见控制台）：
            - 迭代类：① 往返 / ② 不可达 solve / ③ solve_all 应 NotImplementedError
              + 门面类型 / ④ 交叉距离；
            - 全解类：① 往返 + 选解契约 / ② 全解统计 / ③ 不可达 solve + solve_all
              + 门面类型 / ④ 参考解集；
            - 不参与任何配对的成员第 4 列显「—」（与 fkine 单成员「—」同口径）。
            """
            data, exc, cls = self._data, self._data["exc"], self._cls  # 局部别名
            pairs = self._cross_pairs()                      # 交叉配对列表
            for r, name in enumerate(self._names):
                rt = data["rt"][name]                        # 本行成员的往返结果
                rt_ok = (rt["n_ok"] == N_SAMPLES and rt["max_pos"] <= ROUNDTRIP_TOL
                         and rt["max_rot"] <= ROUNDTRIP_TOL)  # 往返 + 误差阈
                rt_tip = (f"往返 {rt['n_ok']}/{N_SAMPLES} 组 success；位置误差最大 {rt['max_pos']:.1e} m、"
                          f"姿态误差最大 {rt['max_rot']:.1e} rad、平均迭代 {rt['mean_iter']:.0f} 次"
                          f"（阈 {ROUNDTRIP_TOL:.0e}）")
                if name in cls["iter"]:                      # —— 行：迭代类 ——
                    self._set_cell(self.check_table, r, 1, "通过" if rt_ok else "未通过",
                                   rt_tip + "；参数敏感性 4 组见控制台")
                    ok2 = exc[f"{name}·不可达位姿 solve"][0]  # 不可达边界：不崩溃正常返回
                    self._set_cell(self.check_table, r, 2, "通过" if ok2 else "未通过",
                                   exc[f"{name}·不可达位姿 solve"][2])
                    ok3 = (exc[f"{name}·solve_all 未实现"][0]
                           and exc["门面·solve_ikine pose 类型"][0])  # 迭代类异常路径两用例
                    self._set_cell(self.check_table, r, 3,
                                   ("通过：" if ok3 else "未通过：")
                                   + exc[f"{name}·solve_all 未实现"][1] + "；"
                                   + exc["门面·solve_ikine pose 类型"][1],
                                   exc[f"{name}·solve_all 未实现"][2] + "\n"
                                   + exc["门面·solve_ikine pose 类型"][2])
                else:                                        # —— 行：全解类 ——
                    ana = data["ana"][name]                  # 选解契约结果
                    stats = data["stats"][name]              # 全解统计结果
                    ok1 = (rt_ok and ana["n_ok"] == N_SAMPLES
                           and ana["max_err"] <= ANALYTIC_TOL)  # 往返 + 选解契约
                    self._set_cell(self.check_table, r, 1, "通过" if ok1 else "未通过",
                                   rt_tip + "\n"
                                   + f"选解 {ana['n_ok']}/{N_SAMPLES} 组 success 且在软限位内；"
                                   + f"FK 回代残差最大 {ana['max_err']:.1e}（阈 {ANALYTIC_TOL:.0e}）")
                    ok2 = (all(x[2] for x in stats["rows"])
                           and all(1 <= x[0] <= 8 for x in stats["rows"])
                           and all(x[1] >= 1 for x in stats["rows"]))  # 全解统计三断言
                    self._set_cell(self.check_table, r, 2, "通过" if ok2 else "未通过",
                                   f"统计 {N_ALL_RAND} 组（种子 {SEED_ALLSTAT}）：全解数 {stats['k_min']}~"
                                   f"{stats['k_max']}、软限位内有效 {stats['v_min']}~{stats['v_max']}；"
                                   f"不可达 solve {exc[f'{name}·不可达位姿 solve'][2]}；"
                                   f"样本全解展开 {len(data['expand'][name])} 组见控制台")
                    ok3 = (exc[f"{name}·不可达位姿 solve_all"][0]
                           and exc["门面·solve_ikine_all pose 类型"][0])  # 全解类异常路径两用例
                    self._set_cell(self.check_table, r, 3,
                                   ("通过：" if ok3 else "未通过：")
                                   + exc[f"{name}·不可达位姿 solve_all"][1] + "；"
                                   + exc["门面·solve_ikine_all pose 类型"][1],
                                   exc[f"{name}·不可达位姿 solve_all"][2] + "\n"
                                   + exc["门面·solve_ikine_all pose 类型"][2])
                # 第 4 列：多实现交叉（迭代侧 = 距离；全解侧 = 参考解集；不参与配对显「—」）
                pair = next(((i, a) for i, a in pairs if i == name or a == name), None)
                if pair is None:                             # 不参与任何配对：无交叉可比
                    self._set_cell(self.check_table, r, 4, "—",
                                   "无（迭代 × 全解）配对可比（与 fkine 单成员列「—」同口径）")
                elif pair[0] == name:                        # 迭代侧：紧容差解到解集的距离
                    cross = data["cross"][f"{pair[0]}↔{pair[1]}"]
                    ok4 = cross["d_max"][0] <= CROSS_D_TOL and cross["d_max"][1] <= CROSS_D_TOL
                    self._set_cell(self.check_table, r, 4, "通过" if ok4 else "未通过",
                                   f"收敛组 {cross['n_conv']}/{cross['n_cmp']}，"
                                   f"最近欧氏最大 {cross['d_max'][0]:.2e}、"
                                   f"折算最大 {cross['d_max'][1]:.2e} rad（阈 {CROSS_D_TOL:.0e}，"
                                   f"紧容差 tol={CROSS_TOL_NUM:.0e}）")
                else:                                        # 全解侧：交叉对比的参考解集
                    stats = data["stats"][name]
                    ok4 = all(x[0] >= 1 for x in stats["rows"])
                    self._set_cell(self.check_table, r, 4, "通过" if ok4 else "未通过",
                                   f"提供参考解集：{N_ALL_RAND} 组随机目标全解数均 ≥ 1（K 范围 "
                                   f"{stats['k_min']}~{stats['k_max']}）")

        def _set_cell(self, table: QTableWidget, row: int, col: int, text: str, tip: str = "") -> None:
            """写指定表格单元格（居中）；tip 非空时作悬浮提示（完整数值/消息原文）。"""
            item = table.item(row, col)                      # 目标单元格
            item.setText(text)
            item.setToolTip(tip if tip else text)

        # ---------------- 「计算」按钮 ----------------
        def _on_compute(self) -> None:
            """「计算」：解析输入位姿（非法 → 红字提示、不刷新）→ 全量重算刷新三表与 3D。"""
            pose, err = self._parse_pose()                   # 解析输入（非法时 pose=None）
            if pose is None:
                self.hint.setStyleSheet("color: #dc2626;")   # 红字说明原因
                self.hint.setText(f"输入非法：{err}（表格与 3D 视图均不刷新）")
                return
            self._pose_cur = pose                            # 更新当前生效目标位姿
            self._recompute_all(verbose=False)               # 三张表按新目标全部重算刷新
            res_disp = self._results[self._disp]             # 3D 显示成员的解（未收敛为最优尝试）
            if res_disp.q is not None:
                self.meshcat_panel.display(res_disp.q)       # 3D 显示解位形
            self.hint.setStyleSheet("")                      # 恢复正常配色
            pos = np.asarray(pose.position, dtype=float)
            self.hint.setText(f"已按目标 位姿 {fmt_vec(pos)} + rpy 重算并刷新全部表格；"
                              f"3D 显示 {self._disp} 解位形（success={res_disp.success}）")

        def _parse_pose(self) -> tuple:
            """解析六个输入框 → (Pose, 错误说明)；合法要求全为有限数。

            姿态由 rpy 经 rpy_to_quat 转单位四元数（Pose 契约 wxyz）。
            """
            try:
                pos = [float(e.text()) for e in self.pos_edits]   # 位置三分量
                rpy = [float(e.text()) for e in self.rpy_edits]   # 姿态三分量
            except ValueError:
                return None, "存在无法识别为数字的内容"
            vals = np.asarray(pos + rpy, dtype=float)        # 六分量合并校验有限性
            if not bool(np.all(np.isfinite(vals))):
                return None, "含非有限数值（NaN/inf）"
            return Pose(position=vals[:3], orientation=rpy_to_quat(vals[3:])), ""


# ============================================================
# QApplication 工厂与窗口回收（GUI 形态）
# ============================================================
if not HEADLESS:

    def new_qapp() -> QApplication:
        """创建 QApplication；AA_ShareOpenGLContexts 须在构造之前设置（WebEngine 要求）。"""
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
        return QApplication(sys.argv)


    def dispose_window(win: IkineTestWindow) -> None:
        """销毁主窗口：回收 3D 视图与 meshcat-server → 删窗口 → 立即冲刷延迟删除。

        WebEnginePage 须先于 QApplication 析构释放，否则退出时报「Release of profile
        requested but WebEnginePage still not deleted」并可能段错误（本脚本实测）；
        不在事件循环内时 deleteLater 不会自动执行，故显式 sendPostedEvents(DeferredDelete)，
        重复数轮以覆盖视图析构级联投递的新删除事件。
        """
        win.meshcat_panel.shutdown()
        win.close()
        win.deleteLater()                                    # 整棵部件树随窗口一并删除
        for _ in range(3):                                   # 级联删除可能再投递，冲刷数轮
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            QApplication.processEvents()


# ============================================================
# 离线收尾与命令行入口（两形态共用）
# ============================================================
def close_quiet(arm) -> None:
    """离线收尾并静默既有的「未连接豁免跳过/操作跳过」类告警。

    本脚本全程离线，close() 必然触发 joyarm/backend 的未连接告警（每次退出
    固定数行、无信息量）；临时压低日志级别到 ERROR 屏蔽之，收尾后恢复，
    真正的 ERROR 及以上仍会输出。
    """
    logging.disable(logging.WARNING)                         # 屏蔽 WARNING 及以下（含 INFO）
    try:
        arm.close()                                          # 离线收尾（幂等）
    finally:
        logging.disable(logging.NOTSET)                      # 恢复日志级别（不影响后续）


def main() -> None:
    """命令行入口：uv run python test/ikine_test.py <型号> [--headless]。

    缺型号参数 → 打印用法 + listArm() 清单并以退出码 1 结束；
    --headless → 纯 CLI 全量检查（零 Qt 依赖），退出码 0/1；缺省 → GUI 形态。
    """
    args = [a for a in sys.argv[1:] if not a.startswith("--")]  # 位置参数（型号）
    if not args:
        print("用法：uv run python test/ikine_test.py <型号> [--headless]")
        print("示例：uv run python test/ikine_test.py rebot_arm_b601_dm --headless")
        print(f"可用型号：{listArm()}")
        sys.exit(1)
    model = args[0]                                          # 型号名（首个位置参数）
    arm = joyArm(model)                                      # 离线创建（无需硬件）
    if HEADLESS:                                             # headless 形态：内部设退出码
        try:
            headless_main(arm, model)
        finally:
            close_quiet(arm)                                 # 离线收尾（静默未连接类既有告警）
        return
    app = QApplication.instance() or new_qapp()              # 复用或新建 QApplication
    win = IkineTestWindow(arm, model)                        # 主窗口（构造即跑启动检查）
    res_disp = win._results[win._disp]                       # 3D 显示成员的启动目标解
    if res_disp.q is not None:
        win.meshcat_panel.display(res_disp.q)                # 3D 显示启动目标解位形
    win.show()
    print("窗口已显示：左侧 3D 解位形；右侧输入目标位姿（xyz + rpy）并点击「计算」重算刷新全部表格。")
    app.exec()                                               # 交互事件循环（关窗返回）
    dispose_window(win)                                      # 视图/窗口先于 QApplication 销毁
    close_quiet(arm)                                         # 离线收尾（幂等；静默未连接类既有告警）


if __name__ == "__main__":                                   # 直接运行本文件时执行入口
    main()                                                   # 解析参数后进对应形态
