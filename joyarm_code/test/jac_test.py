"""
==============================================================================
雅可比交互测试分析（GUI / --headless 双形态）
==============================================================================
【功能概要】
    雅可比域面向基类 JacobianSolver 契约的离线通用测试，不连硬件即可运行；被测成员
    取 REGISTRY 全量注册名（按注册名排序），未来新注册成员自动纳入，无需编辑本文件。
    成员先过「构造 + 适用性」二分：按 yaml robotics.jacobian 条目参数优先 / 缺省无参
    构造，并在 home 位形处探测 jac(arm, q, frame) 返回 (6,n) 有限——已配置进 yaml 的
    成员失败记断言失败；未配置的记观察行（本型号不适用 + 原因，不计断言分母），
    两种失败均不跑其余检查。适用成员逐个直连基类接口（第一参 arm）执行检查：
      ① 形状契约：jac (6,n) / jac_pinv_damped (n,6)，被测实例为基类实例；
      ② 边界+随机鲁棒性：限位边界与硬限位内随机位形上 J / J* 恒为有限值且形状不变；
      ③ 异常路径：未知帧名（直连求解器拦截）与 q 维度错误（门面先校验）均抛 ValueError；
      ④ 解析 vs 数值差分：中心差分参考（pin.log3 作数学库）逐组比对解析雅可比；
      ⑤ 奇异性分析：home / zero / neutral + 2 个种子随机位形的 SVD 指标与分档；
      ⑥ 阻尼伪逆：三档 λ 下 max|J·J*−I| 的还原 / 单调 / 理论上界三性质；
    另设门面切换冒烟小节：cfg 已加载成员逐个 set_jac_solver → True 且门面一次求解有限。
    两种形态共用同一批纯计算检查函数、结论完全一致：
      - GUI 形态（默认，给人看）：窗口内输入关节角 q 点「计算」，四张表联动刷新——
          J 数值表——当前 q 的 6×n 雅可比逐元素值；
          边界与异常表——逐成员边界+随机有限性（②）与异常路径 ValueError（③）；
          奇异值指标表——五个特征位形的 σ_min/σ_max/条件数/可操作度/判读；
          阻尼伪逆表——三档 λ 下 max|J·J*-I| 与理论上界对比，含汇总行。
      - --headless 形态（给 agent 看）：纯 CLI 输出 78 字符分节报告
          （①~⑨ 大节编号 + 末节「分析结论」表 + 断言统计行），按退出码判定：
          全部通过 sys.exit(0)、任一未过 sys.exit(1)。

【原理简介】
    雅可比 J(q) 是基座系下的 6×n 微分映射矩阵：上 3 行把关节速度映射为末端线速度、
    下 3 行映射为角速度，即 v_末端 = J·dq。被测成员各自给出解析式；数值差分则对
    每个关节做 ±h 扰动各算一次正运动学：位置列用中心差分 (p⁺-p⁻)/(2h)，角速度列用
    相对旋转的对数映射 log₃(R⁺R⁻ᵀ)/(2h)（pinocchio 仅作数学库，非被测求解器），
    两者一致即互为印证。J 的奇异值 σ 是各方向的伸缩率：σ_min→0 即奇异（某方向近乎
    失控），条件数 σ_max/σ_min 与可操作度 √det(JJᵀ) 度量离奇异多远。奇异附近伪逆会
    放大指令，阻尼伪逆 J* = Jᵀ(JJᵀ+λ²I)⁻¹ 用 λ 压制小 σ 方向的增益，代价是 J·J*
    偏离 I，逐方向偏差恰为 λ²/(σ²+λ²)。
    代码架构：基类 JacobianSolver 定义抽象方法 jac、并内置通用的 jac_pinv_damped
    （SVD 实现）；本测试对 REGISTRY 全量适用成员直连这两个接口取数（不碰激活态），
    JoyArm 的 get_jac / get_jac_pinv_damped 门面转发链路由门面切换冒烟小节覆盖。
    鲁棒与异常口径：限位边界与硬限位内随机位形上 J/J* 须恒为有限值且形状不变（②）；
    未知帧名由求解器拦截（直连验证）、q 维度错误由门面先校验，两者均须抛 ValueError（③）。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
    # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync
    # 若 Linux 缺少 libxcb-cursor.so.0 ，则先安装：
    sudo apt-get install -y libxcb-cursor0

    # 2. 运行本脚本（在 joyarm_code/ 目录下；离线脚本，无需机械臂硬件）
    uv run python test/jac_test.py <型号> [--headless]
    如：uv run python test/jac_test.py rebot_arm_b601_dm --headless

【预期输出】
    GUI 形态：控制台先打印成员枚举、启动检查摘要与结论表，随后弹出窗口；输入关节角
    点「计算」，四张表随之刷新。--headless 形态：控制台输出 ①~⑨ 九节报告与「分析
    结论」表，末行打印「断言统计：k/n 项通过」（观察项不计分母）；全部通过退出码 0，
    任一未过退出码 1。
==============================================================================
"""

from pathlib import Path                       # 组装「未安装也可运行」的搜索路径
import logging                                 # 收尾时临时静默离线脚本的既有告警
import sys                                     # 解析命令行参数与注入模块搜索路径
import time                                    # 重算耗时统计（perf_counter 计时）

import numpy as np                             # 数值计算（矩阵 / SVD / 行列式）
import pinocchio as pin                        # 数学库：数值差分参考的 log₃ 旋转对数映射
import yaml                                    # 解析型号 yaml 的 robotics.jacobian 段（构造参数）

HEADLESS = "--headless" in sys.argv            # 模块顶层预解析：headless 路径零 Qt 依赖

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 未安装时也可直接运行
from joyarm_core import joyArm, listArm        # JoyArm 创建入口 + 型号清单（上方 sys.path 生效）
from joyarm_core.robotics.jacobian import REGISTRY, JacobianSolver  # 域注册表（被测成员来源）+ 基类
from joyarm_core.utils.limits import rand_within_limits  # 限位内随机采样（固定种子可复现）

CONFIG_DIR = Path(__file__).resolve().parents[1] / "joyarm_core" / "config"  # 型号 yaml 目录

if not HEADLESS:                               # GUI 分支才导入 Qt（headless 零 Qt 依赖）
    from PySide6.QtCore import QEvent, Qt      # Qt 事件类型/常量（对齐/滚动条/延迟删除）
    from PySide6.QtWidgets import (            # Qt 部件：窗口/布局/输入框/表格
        QApplication, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
        QMainWindow, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
        QVBoxLayout, QWidget,
    )

# ============================================================
# 全局常量（检查规模与阈值可微调；改动后须同步注释与表头口径）
# ============================================================
H_DIFF = 1e-6                                  # 中心差分步长（rad）：再小被浮点噪声淹没，再大截断误差增大
N_EDGE_RAND = 2_000                            # 检查 ②：硬限位内随机位形组数（千级规模，秒级完成）
SEED_EDGE_RAND = 2052                          # 检查 ② 随机种子（本域号段 2050~2052 之 2052）
FRAME_BAD = "no_such_frame"                    # 检查 ③：未知帧名用例（异常消息须含此片段）
FRAG_DIM = "维度"                              # 检查 ③：q 维度错误消息片段（门面 _check_math_vector 口径）
N_DIFF_RAND = 5                                # 检查 ④：软限位内随机关节角组数（解析 vs 数值差分）
SEED_DIFF_RAND = 2050                          # 检查 ④ 随机种子（本域号段 2050~2052 之一）
NUM_TOL = 1e-6                                 # 检查 ④ 判据：解析 vs 差分最大允许偏差（宽松合格线）
SING_GOOD = 0.05                               # 检查 ⑤ 分档：σ_min ≥ 0.05 判「良态」
SING_BAD = 0.01                                # 检查 ⑤ 分档：σ_min ≥ 0.01 判「条件较差」，更低「接近奇异」
DAMPING_LAMBDAS = (0.0, 1e-3, 0.1)             # 检查 ⑥ 阻尼档：0（精确参照）/ 1e-3（默认）/ 0.1（强阻尼）
LAMBDA_LABELS = ("0（精确伪逆参照）", "1e-3（默认档）", "0.1（强阻尼档）")  # 三档显示名（与上元组同序）
EXACT_TOL = 1e-8                               # 检查 ⑥ 判据：λ=0 时 max|J·J*-I| 上限（数值精度内还原）
BOUND_EPS = 1e-12                              # 检查 ⑥ 判据：实测 ≤ 理论上界的浮点余量
SEED_J_SHOW = 2051                             # 表 J 随机采样种子（headless ⑦ 节预览位形，与 ②④ 区分）
ROW_H = 26                                     # 表格固定行高（px）：表高 = 表头 + 行数 × 行高


# ============================================================
# 格式化与数值辅助（控制台与表格统一口径）
# ============================================================
def disp_w(text: str) -> int:
    """字符串的终端显示宽度：CJK 全角字符按 2 列、其余按 1 列计。

    f-string 的 :<n 只按字符个数补空格，中文表头会错位，故自算显示宽度。
    """
    return sum(2 if ord(c) > 0x2E80 else 1 for c in text)   # 0x2E80 起为 CJK 区段的粗略分界


def pad(text: str, width: int, align: str = ">") -> str:
    """按显示宽度补空格对齐：align='>' 右对齐（数值列），'<' 左对齐（文本列）。"""
    gap = max(width - disp_w(text), 0)         # 防负数：超宽时不截断、只不补
    return " " * gap + text if align == ">" else text + " " * gap  # 按对齐方向补空格


def row(cells: list, widths: list, aligns: list) -> str:
    """拼一行表格文本：cells 逐列按 widths / aligns 对齐后以两空格连接。"""
    return "  ".join(pad(c, w, a) for c, w, a in zip(cells, widths, aligns))  # 逐列对齐拼接


def fmt(v, nd: int = 4) -> str:
    """指标格式化：None 显「—」、inf 显「∞」、其余保留 nd 位小数。"""
    if v is None:                              # 无值（单求解器互差列等场景）
        return "—"
    if np.isinf(v):                            # σ_min=0 时条件数无穷大
        return "∞"
    return f"{v:.{nd}f}"                       # 常规定点小数


def brief(msg, width: int = 96) -> str:
    """异常/消息单行摘要：折叠换行与多余空白，超宽截断加省略号。"""
    text = " ".join(str(msg).split())          # pinocchio C++ 消息为多行，压成单行
    return text if len(text) <= width else text[:width] + "……"  # 控制台一行放得下


def jac_numeric(arm, q: np.ndarray, frame: str, h: float = H_DIFF) -> np.ndarray:
    """中心差分数值雅可比：逐关节 ±h 扰动正运动学，差分出 J 的每一列。

    :param arm: 离线 JoyArm 对象（提供 solve_fkine 正运动学）。
    :param q: `(n,)` 关节角 rad。
    :param frame: 目标帧名（必须与 get_jac 用同一帧才可比）。
    :param h: 差分半步长 rad，缺省 H_DIFF。
    :return: `(6,n)` 基座系数值雅可比（上 3 行线速度、下 3 行角速度）。
    """
    J = np.zeros((6, arm.n_arm))               # 预分配结果：6 个速度分量 × n 个关节列
    for i in range(arm.n_arm):                 # 逐关节列差分
        qp, qm = q.copy(), q.copy()            # 各拷贝一份，避免污染原 q
        qp[i] += h                             # 第 i 关节 +h 扰动
        qm[i] -= h                             # 第 i 关节 -h 扰动
        Tp = arm.solve_fkine(qp, frame).T      # +h 位形末端齐次矩阵（基座系）
        Tm = arm.solve_fkine(qm, frame).T      # -h 位形末端齐次矩阵（基座系）
        J[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)  # 位置中心差分 → 线速度列
        J[3:, i] = pin.log3(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h)  # 相对旋转 log₃ → 基座系角速度列
    return J                                   # 形状与 get_jac 相同，可逐元素比对


def singularity_metrics(J: np.ndarray) -> tuple:
    """由雅可比计算奇异值分析四指标。

    :param J: `(6,n)` 雅可比矩阵。
    :return: (σ_min, σ_max, 条件数 σ_max/σ_min, 可操作度 √det(JJᵀ))。
    """
    s = np.linalg.svd(J, compute_uv=False)     # 奇异值降序排列：s[0]=σ_max，s[-1]=σ_min
    s_min, s_max = float(s[-1]), float(s[0])   # 转内置 float，便于格式化
    cond = s_max / s_min if s_min > 0.0 else float("inf")  # σ_min=0（奇异）时条件数无穷大
    det = float(np.linalg.det(J @ J.T))        # 可操作度定义式中的 det(JJᵀ)
    mani = float(np.sqrt(det)) if det > 0.0 else 0.0  # det≤0（浮点误差/降秩）时取 0
    return s_min, s_max, cond, mani            # 四元组一并返回


def typical_configs(arm) -> list:
    """五个特征位形 [(名称, 说明, q), ...]：cfg 三构型 + 2 个种子随机位形（全型号派生）。

    home / zero / neutral 均由型号派生（cfg 归位 / 全零 / 软限位中点），不硬编码任何
    特定型号的关节角；另取软限位内 2 组随机位形（种子 SEED_DIFF_RAND，本域号段
    2050~2052 内，与检查 ④ 共用 2050）补足奇异裕度扫描覆盖。

    :param arm: 离线 JoyArm 对象。
    :return: [(名称, 说明, q)]，检查 ⑤⑥ 与 GUI 奇异值/阻尼表共用同一组位形。
    """
    rng = np.random.default_rng(SEED_DIFF_RAND)  # 固定种子：两形态与重算间位形组完全一致
    rands = rand_within_limits(arm.joint_limits_soft_arm, size=2, rng=rng)  # 2 组随机位形
    return [
        ("home", "归位位形（cfg home_arm）", np.asarray(arm.home_arm, dtype=float)),  # cfg 归位构型
        ("zero", "全零位形（伸直边界）", np.asarray(arm.zero_arm, dtype=float)),  # 全零伸直构型
        ("neutral", "软限位中点（数值法初值）", np.asarray(arm.neutral_arm, dtype=float)),  # 数值求解默认初值
        ("rand-1", "软限位内随机（种子 2050）", np.asarray(rands[0], dtype=float)),  # 种子随机位形 1
        ("rand-2", "软限位内随机（种子 2050）", np.asarray(rands[1], dtype=float)),  # 种子随机位形 2
    ]


def singularity_class(s_min: float) -> str:
    """按 σ_min 裕度分档：≥SING_GOOD 良态 / ≥SING_BAD 条件较差 / 更低接近奇异。"""
    return "良态" if s_min >= SING_GOOD else ("条件较差" if s_min >= SING_BAD else "接近奇异")  # 阈值见常量


def yaml_jac_specs(model: str) -> dict:
    """解析型号 yaml 的 robotics.jacobian 段 → {注册名: 构造参数}（已剥离选型名）。

    规格形态同 JoyArm._parse_domain_specs 与 robotics_check.yaml_specs：注册名字符串、
    {name:..., **参数} 字典或二者的列表；构造只消费条目参数，选型名不传构造器。

    :param model: 型号名（定位 config/<型号>.yaml）。
    :return: {注册名: 构造参数 dict}。
    """
    with open(CONFIG_DIR / f"{model}.yaml", encoding="utf-8") as f:
        robotics = (yaml.safe_load(f) or {}).get("robotics") or {}  # robotics 段（缺段按空处理）
    spec = robotics.get("jacobian")
    items = spec if isinstance(spec, (list, tuple)) else ([spec] if spec else [])  # 单规格归一为列表
    out = {}
    for s in items:
        if isinstance(s, str):                   # 纯注册名字符串：无构造参数
            out[s] = {}
        elif isinstance(s, dict):                # {name:..., **参数}：剥离选型名
            out[s.get("name", "")] = {k: v for k, v in s.items() if k != "name"}
    return out


def enumerate_members(arm, model: str, frame: str, verbose: bool = True) -> dict:
    """REGISTRY 全量成员枚举 + 二分：构造（yaml 参数优先）→ home 位形适用性探测。

    二分口径：已配置进 yaml 的成员构造抛错或探测不符记断言失败（配置即承诺适用于
    本型号）；未配置的记观察行（本型号不适用 + 原因，不计断言分母），两种失败均
    不跑其余检查。探测 = home 位形处直连 jac(arm, q, frame) 返回 (6,n) 且全有限。

    :param arm: 离线 JoyArm 对象。
    :param model: 型号名（定位型号 yaml）。
    :param frame: 末端帧名（探测用）。
    :param verbose: True 时逐成员打印构造来源与探测结论。
    :return: {注册名: {"cls": 注册类, "configured": 是否配置进 yaml, "applies": 是否适用,
             "inst": 实例（不适用时为 None）, "src": 构造来源, "reason": 失败原因}}。
    """
    specs = yaml_jac_specs(model)                # yaml 构造参数表
    q0 = np.asarray(arm.home_arm, dtype=float)   # 种子位形（cfg home，确定可复现）
    n = arm.n_arm                                # 关节数（探测形状判据用）
    out = {}
    for name, cls in sorted(REGISTRY.items()):   # 全量成员，注册名排序稳定
        configured = name in specs               # 是否配置进型号 yaml
        how = "yaml robotics.jacobian 条目参数" if configured else "缺省无参（未配置于 yaml）"
        entry = {"cls": cls, "configured": configured, "applies": False,
                 "inst": None, "src": how, "reason": ""}
        try:
            inst = cls(**specs.get(name, {}))    # 已配置传其参数，未配置等价无参构造
            J = inst.jac(arm, q0, frame)         # 适用性探测（直连基类接口）
            if np.asarray(J).shape != (6, n) or not bool(np.all(np.isfinite(np.asarray(J)))):
                raise ValueError(f"探测返回 {np.asarray(J).shape} 非 (6,{n}) 或含非有限值")
            entry.update(applies=True, inst=inst)  # 适用：记录实例供 ①~⑥ 直连取数
        except Exception as e:                   # 构造或探测失败：按二分口径记原因
            entry["reason"] = f"{type(e).__name__}：{brief(e)}"
        out[name] = entry
        if verbose:
            tag = "适用" if entry["applies"] else (
                "断言失败（已配置）" if configured else "本型号不适用（观察项）")
            extra = "" if entry["applies"] else f"：{entry['reason']}"
            print(f"      [{name}] {how} → {tag}{extra}")
    return out


def check_facade_smoke(arm, frame: str, verbose: bool = True) -> dict:
    """门面切换冒烟：cfg 已加载成员逐个 set_jac_solver → True，门面 get_jac 一次求解有限。

    成员名动态来自 arm.get_jac_solvers()（cfg 已加载成员，无注册名字面量）；结束后
    恢复进入时的激活项，测试不改变 arm 的激活状态。

    :param arm: 离线 JoyArm 对象。
    :param frame: 末端帧名。
    :param verbose: True 时逐成员打印（启动一次），False 静默（重算）。
    :return: {名称: {"ok_set": 切换返回 True, "ok_finite": 求解 (6,n) 全有限, "ok": 两者均过}}。
    """
    q0 = np.asarray(arm.home_arm, dtype=float)   # 冒烟位形（home，确定可复现）
    origin = arm.get_activated_jac_solver()      # 进入时的激活项（cfg 激活项，结束恢复）
    out = {}
    try:
        for name in arm.get_jac_solvers():       # cfg 已加载成员（动态枚举）
            ok_set = arm.set_jac_solver(name) is True  # 热切换激活须返回 True
            J = arm.get_jac(q0, frame)           # 门面一次求解（转发到该激活成员）
            ok_finite = J.shape == (6, arm.n_arm) and bool(np.all(np.isfinite(J)))
            out[name] = {"ok_set": ok_set, "ok_finite": ok_finite, "ok": ok_set and ok_finite}
            if verbose:
                print(f"      [{name}] set_jac_solver → True：{ok_set}；门面 get_jac {J.shape} "
                      f"全有限：{ok_finite} → {'通过' if out[name]['ok'] else '未通过'}")
    finally:
        arm.set_jac_solver(origin)               # 恢复激活项：测试不改变 arm 状态
    return out


# ============================================================
# 检查 ① 形状契约与基类链（纯计算，两形态共用；直连基类接口）
# ============================================================
def check_shape(arm, insts: dict, frame: str, verbose: bool = True) -> dict:
    """形状契约：jac (6,n) / jac_pinv_damped (n,6)；被测实例为 JacobianSolver 实例。

    :param arm: 离线 JoyArm 对象。
    :param insts: {注册名: 实例}（适用成员，逐个直连基类接口求解）。
    :param frame: 末端帧名。
    :param verbose: True 时逐成员打印（启动一次），False 静默（重算）。
    :return: {名称: {"ok": 是否通过, "J_shape": J 形状, "Js_shape": J* 形状,
             "is_base": 实例为基类实例布尔}}。
    """
    q0 = np.asarray(arm.home_arm, dtype=float)  # home 位形（形状与位形无关，取稳定参考）
    out = {}
    for name, inst in insts.items():
        J0 = inst.jac(arm, q0, frame)           # 直连基类接口：解析雅可比
        J0s = inst.jac_pinv_damped(arm, q0, frame)  # 直连基类通用 SVD 阻尼伪逆（λ 缺省 1e-3）
        ok = J0.shape == (6, arm.n_arm) and J0s.shape == (arm.n_arm, 6)  # 契约：J (6,n)、J* (n,6)
        is_base = isinstance(inst, JacobianSolver)  # 被测成员实例自身做基类链核验
        out[name] = {"ok": ok, "J_shape": tuple(J0.shape), "Js_shape": tuple(J0s.shape),
                     "is_base": is_base}
        if verbose:
            print(f"      [{name}] J {J0.shape}、J* {J0s.shape}、实例为 JacobianSolver "
                  f"实例：{is_base} → {'满足' if ok else '不满足'}")
    if verbose:
        print("      基类 JacobianSolver：定义抽象方法 jac、内置通用 jac_pinv_damped（SVD 实现）")
    return out


# ============================================================
# 检查 ② 边界+随机鲁棒性（限位边界位形 + 硬限位内大批量随机）
# ============================================================
def edge_configs(arm) -> list:
    """检查 ② 位形组：逐关节软下/上限（其余 0）+ 全上/全下限 + 硬限位内均匀随机。

    :param arm: 离线 JoyArm 对象。
    :return: [q, ...] 共 2n + 2 + N_EDGE_RAND 组（固定种子 SEED_EDGE_RAND，可复现）。
    """
    soft = arm.joint_limits_soft_arm           # 软限位（边界位形用）
    n = arm.n_arm                              # 关节数
    qs = []                                    # 位形组（先边界、后随机）
    for i in range(n):
        for bound in (soft.q_min[i], soft.q_max[i]):  # 第 i 关节分别取软下/上限
            q = np.zeros(n)                    # 其余关节取 0
            q[i] = bound
            qs.append(q)
    qs.append(np.asarray(soft.q_max, dtype=float))  # 全上限位形
    qs.append(np.asarray(soft.q_min, dtype=float))  # 全下限位形
    rng = np.random.default_rng(SEED_EDGE_RAND)  # 固定种子：两形态位形组完全一致
    qs.extend(rand_within_limits(arm.joint_limits_hard_arm, size=N_EDGE_RAND, rng=rng))  # 硬限位内随机
    return qs


def check_edge_robust(arm, insts: dict, frame: str, verbose: bool = True) -> dict:
    """边界+随机鲁棒性：限位边界与硬限位内随机位形上，J 与 J* 恒为有限值且形状不变。

    判据（逐位形直连求解，两项各自计数）：
      - jac(arm, q, frame) 输出形状 (6,n) 且元素全部有限；
      - jac_pinv_damped(arm, q, frame)（λ 缺省 1e-3）输出形状 (n,6) 且元素全部有限。
    位形组含奇异邻域（如全零伸直），J 降秩属正常现象，但数值必须有限——
    任一位形出现 NaN/inf 或形状不符即未通过。

    :param arm: 离线 JoyArm 对象。
    :param insts: {注册名: 实例}（适用成员，逐个直连基类接口求解）。
    :param frame: 末端帧名。
    :param verbose: True 时打印逐成员统计（启动一次），False 静默（重算）。
    :return: {名称: {"n_case": 位形总组数, "n_edge": 限位边界位形组数,
             "jac_bad": J 未过组数, "pinv_bad": J* 未过组数, "ok": 两项未过组数均为 0}}。
    """
    qs = edge_configs(arm)                     # 位形组（各成员共用同一组）
    n = arm.n_arm                              # 关节数（形状判据用）
    out = {}
    for name, inst in insts.items():
        jac_bad = pinv_bad = 0                 # J / J* 未过判据的位形计数
        for q in qs:
            J = inst.jac(arm, q, frame)        # 直连基类接口：解析雅可比
            Js = inst.jac_pinv_damped(arm, q, frame)  # 直连基类阻尼伪逆（λ 缺省 1e-3）
            if not (J.shape == (6, n) and bool(np.all(np.isfinite(J)))):
                jac_bad += 1                    # J 形状不符或含 NaN/inf
            if not (Js.shape == (n, 6) and bool(np.all(np.isfinite(Js)))):
                pinv_bad += 1                   # J* 形状不符或含 NaN/inf
        out[name] = {"n_case": len(qs), "n_edge": len(qs) - N_EDGE_RAND,
                     "jac_bad": jac_bad, "pinv_bad": pinv_bad, "ok": jac_bad == 0 and pinv_bad == 0}
        if verbose:
            print(f"      [{name}] {len(qs)} 组位形 = {len(qs) - N_EDGE_RAND} 组限位边界 + "
                  f"{N_EDGE_RAND} 组硬限位内随机")
            print(f"        jac → (6,n) 且全有限：未过 {jac_bad} 组；jac_pinv_damped → (n,6) "
                  f"且全有限：未过 {pinv_bad} 组 → {'通过' if out[name]['ok'] else '未通过'}")
    return out


# ============================================================
# 检查 ③ 异常路径（未知帧名直连求解器 / q 维度错误经门面 → 须抛 ValueError）
# ============================================================
def expect_value_error(label: str, frag: str, call) -> tuple:
    """执行 call 并核对异常路径：须抛 ValueError，且消息含关键片段 frag。

    与 fkine_test.py 的 exception_paths 同法（try/except 实测呈现，不臆造）：抛对类型
    且消息片段相符记 ✓；未抛、抛其他类型或消息缺片段记 ✗，实测消息如实留存。
    片段只取「能证明走到预期拦截点」的最小关键词，不比对消息全文。

    :param label: 用例名。
    :param frag: 异常消息须包含的关键片段。
    :param call: 无参可调用（内部触发被测调用）。
    :return: (用例名, 是否通过, 短标记, 实测摘要, 消息摘要)。
    """
    try:
        call()                                 # 受检调用（预期抛 ValueError）
    except ValueError as e:                    # 类型正确：再核对消息片段
        hit = frag in str(e)                   # 片段相符才说明是预期的那条拦截路径
        return (label, hit, "✓" if hit else "✗",
                f"ValueError（消息{'含' if hit else '缺'}片段「{frag}」）", brief(e))
    except Exception as e:                     # 其他异常类型 = 行为异常
        return label, False, "✗", f"{type(e).__name__}（期望 ValueError）", brief(e)
    return label, False, "✗", "未抛异常（非预期）", "—"


def check_exceptions(arm, insts: dict, frame: str, verbose: bool = True) -> dict:
    """异常路径：逐成员触发两类非法输入，核对 ValueError 与消息片段。

    用例口径（离线；合法位形取零位形，异常与位形取值无关）：
      - 未知帧名 FRAME_BAD：直连 inst.jac，由求解器的帧名查找拦截，消息须含该帧名；
      - q 维度错误（len = n−1）：经门面 get_jac，门面的 q 校验先于求解器分发、与被测
        成员无关（逐成员重复执行，结果应恒一致），消息须含 FRAG_DIM。

    :param arm: 离线 JoyArm 对象。
    :param insts: {注册名: 实例}（适用成员，未知帧名用例逐个直连触发）。
    :param frame: 末端帧名（维度错误用例取合法帧，隔离出 q 校验这一条路径）。
    :param verbose: True 时逐用例打印实测类型与消息（启动一次），False 静默（重算）。
    :return: {名称: {"cases": [(用例名, 是否通过, 短标记, 实测摘要, 消息摘要), ...],
             "ok": 全部用例通过}}。
    """
    q0 = np.zeros(arm.n_arm)                   # 合法零位形（仅作触发输入）
    q_bad = np.zeros(arm.n_arm - 1)            # 维度错误向量（len = n−1）
    out = {}
    for name, inst in insts.items():
        cases = [
            expect_value_error(f"未知帧名 {FRAME_BAD}", FRAME_BAD,
                               lambda inst=inst: inst.jac(arm, q0, FRAME_BAD)),  # 用例 1：帧名不存在
            expect_value_error("q 维度错误（len = n−1）", FRAG_DIM,
                               lambda: arm.get_jac(q_bad, frame)),   # 用例 2：q 少一维（门面校验）
        ]
        out[name] = {"cases": cases, "ok": all(case[1] for case in cases)}
        if verbose:
            for label, _ok, mark, short, detail in cases:
                print(f"      [{name}] {mark} {label} → {short}")
                print(f"        消息：{detail}")
    return out


# ============================================================
# 检查 ④ 解析 vs 数值差分（N_DIFF_RAND 组固定种子随机位形）
# ============================================================
def check_numeric(arm, insts: dict, frame: str, verbose: bool = True) -> dict:
    """解析雅可比 vs 中心差分：固定种子随机位形逐组求线速度行/角速度行/整体最大误差。

    :param arm: 离线 JoyArm 对象。
    :param insts: {注册名: 实例}（适用成员，逐个直连基类接口求解）。
    :param frame: 末端帧名。
    :param verbose: True 时打印逐组误差（启动一次），False 静默（重算）。
    :return: {名称: {"rows": [(线, 角, 整体), ...], "worst": 整体最大, "ok": ≤NUM_TOL}}。
    """
    rng = np.random.default_rng(SEED_DIFF_RAND)  # 固定种子：两组形态位形组完全一致
    qs = rand_within_limits(arm.joint_limits_soft_arm, size=N_DIFF_RAND, rng=rng)  # 软限位内均匀随机
    out = {}
    for name, inst in insts.items():
        rows, worst = [], 0.0                   # 逐组误差行 / 整体最大误差
        for q in qs:
            J_ana = inst.jac(arm, q, frame)     # 解析雅可比（直连被测成员）
            J_num = jac_numeric(arm, q, frame)  # 数值差分雅可比（独立参照）
            d = np.abs(J_ana - J_num)           # 逐元素误差
            lin = float(d[:3, :].max())         # 上 3 行（线速度行）最大误差
            ang = float(d[3:, :].max())         # 下 3 行（角速度行）最大误差
            tot = float(d.max())                # 整体最大误差
            worst = max(worst, tot)             # 更新最差值
            rows.append((lin, ang, tot))
        out[name] = {"rows": rows, "worst": worst, "ok": worst <= NUM_TOL}
        if verbose:
            print(f"      [{name}] 逐组 max|ΔJ|（线速度行 / 角速度行 / 整体）：")
            for k, (lin, ang, tot) in enumerate(rows):
                print(f"        组 {k + 1}：{lin:.2e} / {ang:.2e} / {tot:.2e}")
            print(f"        最差整体误差 {worst:.2e}（判据 ≤ {NUM_TOL:.0e}）→ "
                  f"{'一致' if out[name]['ok'] else '不一致'}")
    return out


# ============================================================
# 检查 ⑤ 奇异性分析（五个特征位形的 SVD 指标与分档）
# ============================================================
def check_singularity(arm, insts: dict, frame: str, verbose: bool = True) -> dict:
    """五个特征位形上逐成员算 σ_min/σ_max/条件数/可操作度并按阈值分档。

    :param arm: 离线 JoyArm 对象。
    :param insts: {注册名: 实例}（适用成员，逐个直连基类接口求解）。
    :param frame: 末端帧名。
    :param verbose: True 时打印逐位形关节角与指标（启动一次），False 静默（重算）。
    :return: {名称: {"rows": [(位形, σ_min, σ_max, cond, mani, 判读), ...],
             "metrics": {位形: 四指标}, "ok": 全部指标有限,
             "best"/"worst"/"worst_mani": 条件数最小/最大/可操作度最低位形名}}。
    """
    configs = typical_configs(arm)             # 五个特征位形（与 GUI 奇异值表共用）
    if verbose:
        for cname, desc, q in configs:         # 先逐行交代位形含义与关节角取值
            print(f"      {cname:<8s} {desc}：q = {np.round(q, 2).tolist()}")
    out = {}
    for name, inst in insts.items():
        rows, metrics, ok = [], {}, True       # 指标行 / 缓存（检查 ⑥ 复用）/ 有限性结论
        for cname, _, q in configs:
            s_min, s_max, cond, mani = singularity_metrics(inst.jac(arm, q, frame))  # J(q) → 四指标
            metrics[cname] = (s_min, s_max, cond, mani)  # 缓存备用（供检查 ⑥ 上界）
            ok = ok and bool(np.all(np.isfinite([s_min, s_max, mani])))  # NaN/inf 即未过（cond=∞ 允许）
            rows.append((cname, s_min, s_max, cond, mani, singularity_class(s_min)))
        best = min(metrics, key=lambda c: metrics[c][2])   # 条件数最小 = 最远离奇异
        worst = max(metrics, key=lambda c: metrics[c][2])  # 条件数最大 = 最接近奇异
        worst_mani = min(metrics, key=lambda c: metrics[c][3])  # 可操作度最小 = 灵巧度最差
        out[name] = {"rows": rows, "metrics": metrics, "ok": ok,
                     "best": best, "worst": worst, "worst_mani": worst_mani}
        if verbose:
            for cname, s_min, s_max, cond, mani, judge in rows:
                print(f"      [{name}] {cname:<8s} σ_min={fmt(s_min)}  σ_max={fmt(s_max)}  "
                      f"条件数={fmt(cond, 1)}  可操作度={fmt(mani)}  → {judge}")
            print(f"      [{name}] {best} 条件数最小（{metrics[best][2]:.1f}，灵活性最好）；"
                  f"{worst} 最大（{metrics[worst][2]:.1f}，奇异风险最高）")
    return out


# ============================================================
# 检查 ⑥ 阻尼伪逆（三档 λ 的还原偏差与理论上界）
# ============================================================
def check_damped_pinv(arm, insts: dict, frame: str, sing: dict, verbose: bool = True) -> dict:
    """逐成员 × 5 位形 × 三档 λ：实测 max|J·J*-I| 对比理论上界 λ²/(σ_min²+λ²)。

    :param arm: 离线 JoyArm 对象。
    :param insts: {注册名: 实例}（适用成员，逐个直连基类接口求解）。
    :param frame: 末端帧名。
    :param sing: 检查 ⑤ 结果（复用其 σ_min 作上界输入，不重算 SVD）。
    :param verbose: True 时打印逐行偏差（启动一次），False 静默（重算）。
    :return: {名称: {"rows": [(位形, λ 标签, 实测, 上界), ...], "by_cfg": {位形: {λ: 实测}},
             "mono_ok": 单调增大, "exact_ok": λ=0 精确, "bound_ok": ≤ 上界, "ok": 三判据全过}}。
    """
    configs = typical_configs(arm)             # 与检查 ⑤ 相同的 5 个位形
    out = {}
    for name, inst in insts.items():
        rows, by_cfg = [], {}                  # 逐行记录 / 位形 → {λ: 实测偏差}
        for cname, _, q in configs:
            J = inst.jac(arm, q, frame)        # 该位形的解析雅可比（直连被测成员）
            s_min = sing[name]["metrics"][cname][0]  # 检查 ⑤ 缓存的 σ_min（上界要用）
            by_cfg[cname] = {}
            for lam, label in zip(DAMPING_LAMBDAS, LAMBDA_LABELS):  # 三档阻尼逐一求 J* 并核对
                Js = inst.jac_pinv_damped(arm, q, frame, damping=lam)  # 直连基类阻尼伪逆 J*
                dev = float(np.abs(J @ Js - np.eye(6)).max())  # 偏离单位阵的最大元素
                bound = lam ** 2 / (s_min ** 2 + lam ** 2) if lam > 0.0 else 0.0  # 最劣方向理论偏差
                by_cfg[cname][lam] = dev       # 记录实测偏差
                rows.append((cname, label, dev, bound))
        mono_ok = all(d[0.1] > d[1e-3] > d[0.0] for d in by_cfg.values())  # 全部位形：λ↑ ⇒ 偏差↑
        exact_ok = all(d[0.0] < EXACT_TOL for d in by_cfg.values())  # λ=0 满秩处应精确还原
        bound_ok = all(by_cfg[c][lam] <= lam ** 2 / (sing[name]["metrics"][c][0] ** 2 + lam ** 2)
                       + BOUND_EPS for c in by_cfg for lam in (1e-3, 0.1))  # λ>0 实测 ≤ 上界
        out[name] = {"rows": rows, "by_cfg": by_cfg, "mono_ok": mono_ok,
                     "exact_ok": exact_ok, "bound_ok": bound_ok,
                     "ok": mono_ok and exact_ok and bound_ok}
        if verbose:
            for cname, label, dev, bound in rows:
                print(f"      [{name}] {cname:<8s} λ={label:<12s} 实测 {dev:.2e}  "
                      f"上界 {bound:.2e}  → {'✓' if dev <= bound + BOUND_EPS else '✗'}")
            print(f"      [{name}] λ↑ ⇒ 偏差↑ {'✓' if mono_ok else '✗'}；λ=0 精确（<{EXACT_TOL:.0e}）"
                  f"{'✓' if exact_ok else '✗'}；实测 ≤ 理论上界 {'✓' if bound_ok else '✗'}")
    return out


# ============================================================
# 结论汇总（二分行 + 逐成员 ①~⑥ 断言 + 门面冒烟；两形态同一断言集）
# ============================================================
def build_conclusions(info: dict, shape: dict, edge: dict, exc: dict,
                      numeric: dict, sing: dict, damped: dict, smoke: dict) -> list:
    """汇总检查结果为结论行列表（headless 末节表与 GUI 结论共用）。

    行序：不适用的二分行（已配置 = 断言失败 / 未配置 = 观察项）→ 逐适用成员 ①~⑥
    六行 → 门面切换冒烟逐 cfg 成员一行；结论行覆盖全部成员，单成员时自然只有一组。

    :param info: enumerate_members 的成员信息（二分行来源）。
    :param shape/edge/exc/numeric/sing/damped: 检查 ①~⑥ 的返回字典（键 = 适用成员名）。
    :param smoke: 门面切换冒烟结果（键 = cfg 已加载成员名）。
    :return: [(测试项, 是否通过 | None=观察项, 结论文本), ...]。
    """
    rows = []                                  # 结论行收集器
    for name, m in info.items():
        if not m["applies"]:                   # 二分行：不适用成员（其余检查未跑）
            if m["configured"]:                # 已配置即承诺适用：断言失败
                rows.append(("构造与适用性探测", False,
                             f"[{name}] 已配置进 yaml 但失败：{m['reason']}"))
            else:                              # 未配置：本型号不适用，观察不计断言
                rows.append(("构造与适用性探测", None,
                             f"[{name}] 本型号不适用：{m['reason']}（未配置于 yaml，观察项）"))
    for name in shape:                         # 逐适用成员 ①~⑥（行序 = 节号）
        s, eg, ex = shape[name], edge[name], exc[name]  # 检查 ①②③ 结果
        nc, sg, dp = numeric[name], sing[name], damped[name]  # 检查 ④⑤⑥ 结果
        w_cfg = sg["worst"]                    # 条件数最大（最接近奇异）的位形名
        marks = "".join(case[2] for case in ex["cases"])  # 异常路径逐用例短标记（✓/✗）
        rows += [
            ("形状契约", s["ok"],
             f"[{name}] J 为 (6,n)、J* 为 (n,6)：{'满足' if s['ok'] else '不满足'}；"
             f"实例为基类实例：{s['is_base']}"),
            ("边界+随机鲁棒性", eg["ok"],
             f"[{name}] {eg['n_case']} 组位形（{eg['n_edge']} 组限位边界 + {N_EDGE_RAND} 组硬限位内随机，"
             f"种子 {SEED_EDGE_RAND}）J (6,n)、J* (n,6) 全有限：{'满足' if eg['ok'] else '不满足'}"
             f"（未过 J {eg['jac_bad']} 组 / J* {eg['pinv_bad']} 组）"),
            ("异常路径", ex["ok"],
             f"[{name}] 未知帧名 {FRAME_BAD}（直连 jac）、q 维度错误（门面 get_jac）均抛 ValueError "
             f"且消息含片段：{'满足' if ex['ok'] else '不满足'}（逐用例 {marks}）"),
            ("解析 vs 数值差分", nc["ok"],
             f"[{name}] {N_DIFF_RAND} 组随机位形（种子 {SEED_DIFF_RAND}）整体最大误差 {nc['worst']:.2e}"
             f"（≤ {NUM_TOL:.0e}）→ {'一致' if nc['ok'] else '不一致'}"),
            ("奇异性分析", sg["ok"],
             f"[{name}] {sg['best']} 条件数最小（{sg['metrics'][sg['best']][2]:.1f}）、{w_cfg} 最大"
             f"（{sg['metrics'][w_cfg][2]:.1f}）；可操作度最低为 {sg['worst_mani']}"
             f"（{sg['metrics'][sg['worst_mani']][3]:.4f}，奇异裕度最小）"),
            ("阻尼伪逆", dp["ok"],
             f"[{name}] λ↑ ⇒ 偏差↑ {'✓' if dp['mono_ok'] else '✗'}、λ=0 精确 "
             f"{'✓' if dp['exact_ok'] else '✗'}、实测 ≤ 理论上界 {'✓' if dp['bound_ok'] else '✗'}"
             f"（上界 λ²/(σ_min²+λ²)）"),
        ]
    for name, sm in smoke.items():             # 门面切换冒烟（cfg 已加载成员）
        rows.append(("门面切换冒烟", sm["ok"],
                     f"[{name}] set_jac_solver → True：{sm['ok_set']}；门面 get_jac 一次求解 "
                     f"(6,n) 全有限：{sm['ok_finite']}"))
    return rows


def print_conclusion_table(concl: list) -> None:
    """打印「分析结论」表（headless 末节 ⑨ 与 GUI 启动摘要复用同一版式；观察项单列）。"""
    print("-" * 78)                            # 小节分隔线
    widths = [6, 22, 44]                       # 序号 / 测试项 / 判定与结论
    aligns = [">", "<", "<"]                   # 序号右对齐，其余文本左对齐
    print(row(["序号", "测试项", "判定 / 结论"], widths, aligns))
    print("-" * 78)
    for no, (item, ok, text) in enumerate(concl, start=1):  # 各测试项一行结论
        tag = "  [通过]" if ok else ("  [未通过]" if ok is not None else "  [观察项]")
        print(row([str(no), item, text + tag], widths, aligns))


def close_quiet(arm) -> None:
    """离线收尾并静默既有的「未连接豁免跳过/操作跳过」类告警。

    本脚本全程离线，close() 必然触发 joyarm/backend 的未连接告警（每次退出固定
    数行、无信息量）；临时压低日志级别到 ERROR 屏蔽之，收尾后恢复，真正的
    ERROR 及以上仍会输出。
    """
    logging.disable(logging.WARNING)           # 屏蔽 WARNING 及以下（含 INFO）
    try:
        arm.close()                            # 离线收尾（幂等）
    finally:
        logging.disable(logging.NOTSET)        # 恢复日志级别（不影响后续）


# ============================================================
# --headless 形态：纯 CLI 报告（①~⑨ 分节 + 结论表 + 断言统计）
# ============================================================
def run_headless(model: str) -> None:
    """headless 主流程：跑全部检查 → 打 ①~⑨ 报告 → 按断言统计设退出码。

    节序：成员枚举与二分（报告头）→ ① 契约 → ② 边界+随机鲁棒 → ③ 异常路径 →
    ④ 交叉对比（解析 vs 数值差分）→ ⑤⑥ 本域专项（奇异性 / 阻尼伪逆）→
    ⑦ 门面切换冒烟 → ⑧ 预览 → ⑨ 结论。

    :param model: 型号名。
    """
    arm = joyArm(model)                        # 离线创建（型号非法由 joyArm 抛错）
    frame = str(arm.get_config()["joyarm"]["frame_end"])  # cfg 指定的末端帧名，全程统一用它
    print("=" * 78)
    print(f"雅可比测试分析（--headless）：型号 {model}（离线，无需硬件）")
    print(f"   n_arm={arm.n_arm}，末端帧 frame_end={frame!r}，pin 模型 {len(arm.pin_model.frames)} 帧")
    print("   jacobian 域 REGISTRY 全量成员构造二分：yaml robotics.jacobian 条目参数优先 / 缺省无参；"
          "home 位形探测 jac (6,n) 有限")
    info = enumerate_members(arm, model, frame)  # 全量枚举 + 构造/探测二分（逐成员打印）
    insts = {n: m["inst"] for n, m in info.items() if m["applies"]}  # 适用成员实例表
    print(f"   适用成员（①~⑥ 直连基类接口）：{list(insts) or '（无——①~⑥ 无对象，仅二分行进结论）'}")

    print("=" * 78)                            # ---- ① ----
    print("① 形状契约与基类链：jac (6,n) / jac_pinv_damped (n,6)，被测实例为基类实例")
    shape = check_shape(arm, insts, frame)

    print("=" * 78)                            # ---- ② ----
    print(f"② 边界+随机鲁棒性：逐关节软下/上限（其余 0）+ 全上/全下限 + {N_EDGE_RAND} 组硬限位内随机"
          f"（种子 {SEED_EDGE_RAND}）")
    print("   判据：jac(arm, q, frame) 恒为 (6,n)、jac_pinv_damped 恒为 (n,6)，且元素全部有限（无 NaN/inf）")
    edge = check_edge_robust(arm, insts, frame)

    print("=" * 78)                            # ---- ③ ----
    print("③ 异常路径：未知帧名（直连求解器）/ q 维度错误（门面 get_jac）须抛 ValueError（并核对消息片段）")
    exc = check_exceptions(arm, insts, frame)

    print("=" * 78)                            # ---- ④ ----
    print(f"④ 解析雅可比 vs 数值差分：{N_DIFF_RAND} 组随机位形，中心差分步长 h = {H_DIFF:.0e}"
          f"（种子 {SEED_DIFF_RAND}）")
    numeric = check_numeric(arm, insts, frame)

    print("=" * 78)                            # ---- ⑤ ----
    print("⑤ 奇异性分析：σ_min / σ_max / 条件数 / 可操作度（home / zero / neutral + 2 个种子随机位形）")
    sing = check_singularity(arm, insts, frame)

    print("=" * 78)                            # ---- ⑥ ----
    print("⑥ 阻尼伪逆：基类 jac_pinv_damped 三档 λ 下 max|J·J*-I| 与理论上界对比")
    print("   J·J* = I 表示末端速度指令被精确还原；偏差 = 阻尼引入的『执行损失』")
    damped = check_damped_pinv(arm, insts, frame, sing)

    print("=" * 78)                            # ---- ⑦ 门面切换冒烟 ----
    print("⑦ 门面切换冒烟：cfg 已加载成员逐个 set_jac_solver → True，门面 get_jac 一次求解 (6,n) 全有限")
    smoke = check_facade_smoke(arm, frame)

    print("=" * 78)                            # ---- ⑧ J 数值预览 ----
    print(f"⑧ J(q) 数值预览：随机位形（种子 {SEED_J_SHOW}）的 6×{arm.n_arm} 雅可比")
    if insts:
        rng = np.random.default_rng(SEED_J_SHOW)  # 与检查 ②④ 区分的独立种子
        q_show = rand_within_limits(arm.joint_limits_soft_arm, rng=rng)  # 软限位内 1 组随机位形
        name0 = next(iter(insts))              # 首个适用成员（预览展示用）
        print(f"   q = {np.round(q_show, 4).tolist()}（成员 {name0}，直连求解）")
        print("   J 行 = 末端速度分量 [vx,vy,vz,wx,wy,wz]、列 = 关节 1~n（上 3 行 m/rad、下 3 行 rad/rad）：")
        with np.printoptions(precision=3, suppress=True):  # 紧凑打印：3 位小数、去多余零
            for line in np.array2string(insts[name0].jac(arm, q_show, frame)).splitlines():
                print("   " + line)            # 逐行缩进，对齐报告版式
    else:
        print("   （无适用成员，预览跳过）")

    print("=" * 78)                            # ---- ⑨ 结论 ----
    print("⑨ 分析结论")
    concl = build_conclusions(info, shape, edge, exc, numeric, sing, damped, smoke)
    print_conclusion_table(concl)
    n_pass = sum(1 for _, ok, _ in concl if ok is True)  # 通过项计数（观察项 None 不计）
    n_all = sum(1 for _, ok, _ in concl if ok is not None)  # 断言总项数（观察项不计分母）
    n_obs = len(concl) - n_all                 # 观察项数
    print("-" * 78)
    obs_note = f"，另有观察项 {n_obs} 项不计断言" if n_obs else ""
    print(f"断言统计：{n_pass}/{n_all} 项通过{obs_note}")
    close_quiet(arm)                           # 离线收尾（幂等；静默未连接类既有告警）
    sys.exit(0 if n_pass == n_all else 1)      # 全过 0 / 任一未过 1（与 robotics_check.py 同口径）


# ============================================================
# GUI 形态：主窗口（本域无 3D 纯表格；右栏全宽 = 输入 + 四张表）
# ============================================================
if not HEADLESS:

    def fit_table_height(table: QTableWidget) -> None:
        """表高精确贴合内容：固定行高，表高 = 表头 + 全部行 + 边框，关闭竖向滚动条。

        不用 QSizePolicy.Maximum：它依据 QTableWidget 的默认 sizeHint（与行数无关），
        行少时留白、行多时被布局压缩出滚动条并裁掉末行（与 chapt2_R_demo 同法规避）。
        必须在行数定死后调用且表行数终身不变（与 fkine_test.py 同法）。
        """
        vh = table.verticalHeader()              # 行表头（已隐藏，只用其行高设置）
        vh.setSectionResizeMode(QHeaderView.Fixed)  # 行高固定，不随布局伸缩
        vh.setDefaultSectionSize(ROW_H)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # 全部行可见，无需内滚动
        table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                             + table.rowCount() * ROW_H + table.frameWidth() * 2 + 2)

    def centered_item(text: str) -> QTableWidgetItem:
        """新建居中对齐的只读单元格（四张表统一对齐口径）。"""
        item = QTableWidgetItem(text)            # 单元格文本
        item.setTextAlignment(Qt.AlignCenter)    # 水平垂直居中
        return item

    class JacTestWindow(QMainWindow):
        """雅可比交互测试主窗口：启动即跑全部检查并填四表，「计算」按输入 q 全量重算。

        本域无 3D 视图（纯表格布局）：J 数值表 / 边界与异常表 / 奇异值指标表 / 阻尼伪逆表；
        边界鲁棒/异常路径/奇异值/阻尼检查与 q 无关，「计算」仍一并重算（防过期数据，与 fkine 同口径）。
        """

        SING_HEADERS = ("位形", "σ_min", "σ_max", "条件数", "可操作度", "判读")  # 表 3 表头
        DAMP_HEADERS = ("位形", "阻尼 λ", "实测 max|J·J*-I|", "理论上界 λ²/(σ_min²+λ²)", "判定")  # 表 4 表头
        ROBUST_HEADERS = ("检查", "对象 / 用例", "实测", "判定")  # 表 2 表头（② 边界鲁棒 + ③ 异常路径）

        def __init__(self, arm, model: str):
            """构建窗口并完成启动检查（秒级同步执行，规模见模块常量注释）。

            :param arm: 离线 JoyArm 对象。
            :param model: 型号名。
            """
            super().__init__()
            self._arm = arm                     # 离线 JoyArm 对象（模型属性 + 冒烟经其门面）
            self._model = model                 # 型号名（窗口标题）
            self._frame_end = str(arm.get_config()["joyarm"]["frame_end"])  # cfg 末端帧名
            self._n = arm.n_arm                 # 关节数（J 表列数）
            self._q_cur = np.zeros(arm.n_arm)   # 当前生效关节角（初始 zero）
            self._configs = typical_configs(arm)  # 五个特征位形（两表共用，行数恒 5）
            self._concl = []                    # 结论行（二分行 + ①~⑥ + 冒烟汇总）
            self._n_pass = 0                    # 通过项计数（提示文本引用）
            self._n_all = 0                     # 断言总项数（观察项不计分母）
            self.jac_headers = ("行 \\ 关节", *(f"q{i + 1}" for i in range(self._n)))  # 表 1 表头
            self.setWindowTitle(f"雅可比交互测试分析（{model}）")
            self.resize(1500, 920)              # 与 fkine 同尺寸（无 3D，表格区更宽）
            print("=" * 78)
            print(f"雅可比测试分析（GUI）：型号 {model}（离线，无需硬件）")
            print(f"   n_arm={arm.n_arm}，末端帧 frame_end={self._frame_end!r}，"
                  f"pin 模型 {len(arm.pin_model.frames)} 帧")
            self._info = enumerate_members(arm, model, self._frame_end)  # 全量枚举 + 二分
            self._insts = {n: m["inst"] for n, m in self._info.items() if m["applies"]}  # 适用实例
            self._names = list(self._insts)     # 适用成员名（表格与检查遍历用）
            print(f"   jacobian 域 REGISTRY 全量：{list(self._info)}；适用成员（直连基类接口）：{self._names}")
            self._build_ui()
            self._recompute_all(verbose=True)   # 启动即按 zero 位形完成全部检查并填表

        # ---------------- UI 构建 ----------------
        def _build_ui(self) -> None:
            """搭建界面：无 3D 左栏，内容区全宽 = 输入区 + 四张表 + 底部弹性空间。"""
            central = QWidget()                 # 中央部件（承载滚动区）
            self.setCentralWidget(central)
            h = QHBoxLayout(central)            # 外层布局：仅放滚动区（内容全宽）
            content = QWidget()                 # 滚动内容容器（输入 + 四张表的纵向布局）
            v = QVBoxLayout(content)            # 内容自上而下：输入 / 表 1~4
            v.addWidget(self._build_input_group())
            v.addWidget(self._build_jac_table())
            v.addWidget(self._build_robust_table())
            v.addWidget(self._build_sing_table())
            v.addWidget(self._build_damp_table())
            v.addStretch(1)                     # 各表高度贴合内容，余量留在底部
            scroll = QScrollArea()              # 表格总高超窗时整栏滚动（不裁单表）
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidget(content)
            h.addWidget(scroll)

        def _build_input_group(self) -> QGroupBox:
            """输入区：说明标签 + 单行输入框（初始全 0）+「计算」按钮 + 提示标签。"""
            box = QGroupBox("关节角输入")       # 输入分组框
            v = QVBoxLayout(box)                # 分组内纵向布局
            r = QHBoxLayout()                   # 输入行：标签 + 输入框 + 按钮
            r.addWidget(QLabel(f"q（{self._n} 个）:"))
            self.q_edit = QLineEdit(", ".join(["0"] * self._n))  # 初始内容 = 全 0 关节角
            self.q_edit.setToolTip("单位弧度，逗号分隔；非法输入红字提示且不刷新")  # 输入格式说明
            self.calc_btn = QPushButton("计算")  # 「计算」按钮（点击触发 _on_compute）
            self.calc_btn.clicked.connect(self._on_compute)
            r.addWidget(self.q_edit, 1)         # 输入框吃满余宽
            r.addWidget(self.calc_btn)
            v.addLayout(r)
            self.hint = QLabel("启动检查完成，当前为 zero 位形结果；修改 q 后点击「计算」刷新。")  # 提示（非法红字）
            self.hint.setWordWrap(True)
            v.addWidget(self.hint)
            return box

        def _setup_table(self, table: QTableWidget) -> None:
            """四表共用配置：隐藏竖表头 / 只读 / 第 0 列贴合内容其余 Stretch。"""
            table.verticalHeader().setVisible(False)
            table.setEditTriggers(QTableWidget.NoEditTriggers)  # 只读结果表
            header = table.horizontalHeader()   # 表头（逐列设伸缩模式）
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 首列贴合内容
            for c in range(1, table.columnCount()):
                header.setSectionResizeMode(c, QHeaderView.Stretch)  # 其余列等宽铺满

        def _build_jac_table(self) -> QGroupBox:
            """表 1「J 数值表」：当前 q 的 6×n 雅可比逐元素值（行 = 末端速度分量）。"""
            box = QGroupBox("J 数值表")         # 表 1 分组框
            v = QVBoxLayout(box)                # 分组内纵向布局
            self.jac_table = QTableWidget(6, self._n + 1)  # 6 行（vx~wz）×（1 行名列 + n 关节列）
            self.jac_table.setHorizontalHeaderLabels(self.jac_headers)
            for r in range(6):                  # 首列行名预填（不随重算变化），其余显「—」
                self.jac_table.setItem(r, 0, centered_item(("vx", "vy", "vz", "wx", "wy", "wz")[r]))
                for c in range(1, self._n + 1):
                    self.jac_table.setItem(r, c, centered_item("—"))
            self._setup_table(self.jac_table)
            fit_table_height(self.jac_table)    # 行数恒 6，构造后即定高
            v.addWidget(self.jac_table)
            return box

        def _build_robust_table(self) -> QGroupBox:
            """表 2「边界与异常表」：检查 ② 逐求解器鲁棒统计 + 检查 ③ 逐用例实测 + 汇总行。"""
            box = QGroupBox("边界与异常表")      # 表 2 分组框
            v = QVBoxLayout(box)                # 分组内纵向布局
            n_row = len(self._names) * 3 + 1    # 逐求解器 1 行鲁棒 + 2 行异常（未知帧名/q 维度）+ 汇总
            self.robust_table = QTableWidget(n_row, len(self.ROBUST_HEADERS))
            self.robust_table.setHorizontalHeaderLabels(self.ROBUST_HEADERS)
            for r in range(n_row):
                for c in range(len(self.ROBUST_HEADERS)):
                    self.robust_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            for c in range(len(self.ROBUST_HEADERS)):  # 汇总行加粗，与数据行区分
                cell = self.robust_table.item(n_row - 1, c)
                font = cell.font()
                font.setBold(True)
                cell.setFont(font)
            self._setup_table(self.robust_table)
            fit_table_height(self.robust_table)  # 行数恒 3×求解器数+1，构造后即定高
            v.addWidget(self.robust_table)
            return box

        def _build_sing_table(self) -> QGroupBox:
            """表 3「奇异值指标表」：五个特征位形的 SVD 四指标与判读 + 汇总行。"""
            box = QGroupBox("奇异值指标表")     # 表 3 分组框
            v = QVBoxLayout(box)                # 分组内纵向布局
            n_row = len(self._configs) + 1      # 数据 5 行 + 汇总 1 行
            self.sing_table = QTableWidget(n_row, len(self.SING_HEADERS))
            self.sing_table.setHorizontalHeaderLabels(self.SING_HEADERS)
            for r in range(n_row):
                for c in range(len(self.SING_HEADERS)):
                    self.sing_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            for c in range(len(self.SING_HEADERS)):  # 汇总行加粗，与数据行区分
                cell = self.sing_table.item(n_row - 1, c)
                font = cell.font()
                font.setBold(True)
                cell.setFont(font)
            self._setup_table(self.sing_table)
            fit_table_height(self.sing_table)   # 行数恒 6（5+1），构造后即定高
            v.addWidget(self.sing_table)
            return box

        def _build_damp_table(self) -> QGroupBox:
            """表 4「阻尼伪逆表」：5 位形 × 3 档 λ 的偏差与上界 + 判定 + 汇总行。"""
            box = QGroupBox("阻尼伪逆表")       # 表 4 分组框
            v = QVBoxLayout(box)                # 分组内纵向布局
            n_row = len(self._configs) * len(DAMPING_LAMBDAS) + 1  # 数据 15 行 + 汇总 1 行
            self.damp_table = QTableWidget(n_row, len(self.DAMP_HEADERS))
            self.damp_table.setHorizontalHeaderLabels(self.DAMP_HEADERS)
            for r in range(n_row):
                for c in range(len(self.DAMP_HEADERS)):
                    self.damp_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            for c in range(len(self.DAMP_HEADERS)):  # 汇总行加粗
                cell = self.damp_table.item(n_row - 1, c)
                font = cell.font()
                font.setBold(True)
                cell.setFont(font)
            self._setup_table(self.damp_table)
            fit_table_height(self.damp_table)   # 行数恒 16（15+1），构造后即定高
            v.addWidget(self.damp_table)
            return box

        # ---------------- 全量重算（启动与「计算」同一路径） ----------------
        def _recompute_all(self, verbose: bool = True) -> None:
            """按 self._q_cur 重算全部数据并填四张表（启动与「计算」共用同一路径）。

            边界鲁棒/异常路径/奇异值/阻尼/冒烟检查与 q 无关仍一并重算——保证任何时刻
            四张表与最新状态一致、无过期单元格；检查函数与 headless 完全同一批（对
            self._insts 适用成员直连基类接口求解），两形态结论一致。
            verbose=True 打印逐项详情与结论表（启动一次），False 只打汇总行（「计算」）。
            """
            arm, fe = self._arm, self._frame_end  # 局部别名（行宽友好）
            t0 = time.perf_counter()             # 计时起点
            shape = check_shape(arm, self._insts, fe, verbose=verbose)          # 检查 ①
            edge = check_edge_robust(arm, self._insts, fe, verbose=verbose)     # 检查 ②
            exc = check_exceptions(arm, self._insts, fe, verbose=verbose)       # 检查 ③
            numeric = check_numeric(arm, self._insts, fe, verbose=verbose)      # 检查 ④
            sing = check_singularity(arm, self._insts, fe, verbose=verbose)     # 检查 ⑤
            damped = check_damped_pinv(arm, self._insts, fe, sing, verbose=verbose)  # 检查 ⑥
            smoke = check_facade_smoke(arm, fe, verbose=verbose)                # 门面切换冒烟
            self._concl = build_conclusions(self._info, shape, edge, exc,
                                            numeric, sing, damped, smoke)  # 结论行（含观察项）
            self._n_pass = sum(1 for _, ok, _ in self._concl if ok is True)  # 通过项计数
            self._n_all = sum(1 for _, ok, _ in self._concl if ok is not None)  # 断言总数
            self._fill_jac_rows()                # 表 1：当前 q 的 J
            self._fill_robust_rows(edge, exc)    # 表 2：边界鲁棒与异常路径
            self._fill_sing_rows(sing)           # 表 3：奇异值指标
            self._fill_damp_rows(damped)         # 表 4：阻尼伪逆
            print("-" * 78)
            print(f"   {'启动检查' if verbose else '重算'}：断言统计 {self._n_pass}/{self._n_all} "
                  f"项通过，用时 {time.perf_counter() - t0:.2f} s")
            if verbose:
                print("   分析结论：")
                print_conclusion_table(self._concl)  # 启动打印结论表（与 headless ⑨ 同表）

        def _fill_jac_rows(self) -> None:
            """填表 1：当前 q 的 J 逐元素（首个适用成员直连求解；+0.123 定宽格式）。"""
            if not self._names:                 # 无适用成员：保持「—」占位
                return
            J = self._insts[self._names[0]].jac(self._arm, self._q_cur, self._frame_end)  # 直连求解
            for r in range(6):
                for c in range(self._n):
                    self.jac_table.item(r, c + 1).setText(f"{float(J[r, c]):+.3f}")  # 定宽正负号

        def _fill_robust_rows(self, edge: dict, exc: dict) -> None:
            """填表 2：检查 ② 逐求解器鲁棒统计、检查 ③ 逐用例实测；汇总行给 ②③ 整体判定。"""
            r = 0                               # 当前行号（逐求解器 3 行顺排）
            for name in self._names:
                eg = edge[name]                 # 本求解器的边界鲁棒结果
                tip = (f"位形组 = 逐关节软下/上限（其余 0）+ 全上/全下限 + {N_EDGE_RAND} 组硬限位内随机"
                       f"（种子 {SEED_EDGE_RAND}），共 {eg['n_case']} 组；"
                       f"未过 J {eg['jac_bad']} 组 / J* {eg['pinv_bad']} 组")
                short = (f"{eg['n_case']} 组位形 J (6,n)、J* (n,6) 全有限" if eg["ok"]
                         else f"未过 J {eg['jac_bad']} 组 / J* {eg['pinv_bad']} 组")
                self._set_robust_row(r, ("边界鲁棒", f"[{name}] 限位边界 + 硬限位内随机",
                                         short, "✓" if eg["ok"] else "✗"), tip)
                r += 1
                for label, _ok, mark, short, detail in exc[name]["cases"]:  # 逐用例一行
                    self._set_robust_row(r, ("异常路径", label, short, mark), f"消息：{detail}")
                    r += 1
            ok_all = all(edge[name]["ok"] and exc[name]["ok"] for name in self._names)  # ②③ 整体判定
            self._set_robust_row(r, ("汇总", "—", "—", "全部通过" if ok_all else "存在未过"),
                                 "检查 ② 边界+随机鲁棒性与检查 ③ 异常路径的整体判定")

        def _set_robust_row(self, r: int, cells: tuple, tip: str) -> None:
            """写表 2 第 r 行四个单元格，整行共用悬浮提示（完整位形组口径/消息原文）。"""
            for c, text in enumerate(cells):
                item = self.robust_table.item(r, c)  # 目标单元格（构造时已建好）
                item.setText(text)
                item.setToolTip(tip)

        def _fill_sing_rows(self, sing: dict) -> None:
            """填表 3：逐位形四指标与判读；汇总行给条件数最大位形提示。"""
            if not self._names:                 # 无适用成员：保持「—」占位
                return
            name = self._names[0]               # 首个适用成员（多成员时明细以控制台报告为准）
            for r, (cname, s_min, s_max, cond, mani, judge) in enumerate(sing[name]["rows"]):
                self.sing_table.item(r, 0).setText(cname)
                self.sing_table.item(r, 1).setText(fmt(s_min))
                self.sing_table.item(r, 2).setText(fmt(s_max))
                self.sing_table.item(r, 3).setText(fmt(cond, 1))
                self.sing_table.item(r, 4).setText(fmt(mani))
                self.sing_table.item(r, 5).setText(judge)
            r = len(self._configs)              # 汇总行号（数据行之后第一行）
            best, worst = sing[name]["best"], sing[name]["worst"]
            tip = (f"条件数最小 {best}（{sing[name]['metrics'][best][2]:.1f}，灵活性最好）；"
                   f"最大 {worst}（{sing[name]['metrics'][worst][2]:.1f}，奇异风险最高）")
            self.sing_table.item(r, 0).setText("汇总")
            self.sing_table.item(r, 5).setText(f"{worst} 奇异风险最高")
            self.sing_table.item(r, 5).setToolTip(tip)  # 完整对比进悬浮提示
            for c in range(1, 5):               # 汇总行指标列不适用，显「—」
                self.sing_table.item(r, c).setText("—")

        def _fill_damp_rows(self, damped: dict) -> None:
            """填表 4：逐行三档 λ 的实测偏差/上界/判定；汇总行给三判据短结论。"""
            if not self._names:                 # 无适用成员：保持「—」占位
                return
            name = self._names[0]               # 首个适用成员（多成员时明细以控制台报告为准）
            r = 0
            for cname, label, dev, bound in damped[name]["rows"]:  # 5 位形 × 3 档 = 15 行
                self.damp_table.item(r, 0).setText(cname)
                self.damp_table.item(r, 1).setText(label)
                self.damp_table.item(r, 2).setText(f"{dev:.2e}")
                self.damp_table.item(r, 3).setText(f"{bound:.2e}" if bound > 0.0 else "0")
                self.damp_table.item(r, 4).setText("✓" if dev <= bound + BOUND_EPS else "✗")
                r += 1
            d = damped[name]                    # 三判据结论
            summary = (f"λ↑⇒偏差↑ {'✓' if d['mono_ok'] else '✗'}；λ=0 精确 "
                       f"{'✓' if d['exact_ok'] else '✗'}；≤上界 {'✓' if d['bound_ok'] else '✗'}")
            self.damp_table.item(r, 0).setText("汇总")
            self.damp_table.item(r, 4).setText("全判据通过" if d["ok"] else "存在未过判据")
            self.damp_table.item(r, 4).setToolTip(summary)  # 完整三判据进悬浮提示
            for c in range(1, 4):               # 汇总行数值列不适用，显「—」
                self.damp_table.item(r, c).setText("—")

        # ---------------- 「计算」按钮 ----------------
        def _on_compute(self) -> None:
            """「计算」：解析输入 q（非法 → 红字提示、不刷新）→ 按新 q 重算刷新全部表格。"""
            q, err = self._parse_q(self.q_edit.text())  # 解析输入（非法时 q=None）
            if q is None:
                self.hint.setStyleSheet("color: #dc2626;")  # 红字说明原因
                self.hint.setText(f"输入非法：{err}（四张表均不刷新）")
                return
            self._q_cur = q                      # 更新当前生效 q
            self._recompute_all(verbose=False)   # 四张表按新 q 全部重算刷新（含与 q 无关检查）
            self.hint.setStyleSheet("")          # 恢复正常配色
            self.hint.setText(f"已按 q = [{', '.join(f'{v:+.3f}' for v in q)}] 重算并刷新全部表格"
                              f"（断言统计 {self._n_pass}/{self._n_all} 项通过）")

        def _parse_q(self, text: str) -> tuple:
            """解析输入框文本 → (q, 错误说明)；合法要求个数 = n_arm 且全为有限数。"""
            parts = [t for t in text.replace("，", ",").replace(" ", "").split(",") if t]  # 去空格按逗号切分
            try:
                vals = [float(t) for t in parts]  # 逐段转 float（中文逗号/空格容错）
            except ValueError:
                return None, "存在无法识别为数字的内容"
            if len(vals) != self._n:
                return None, f"关节角个数须为 {self._n}，实际 {len(vals)}"
            q = np.asarray(vals, dtype=float)    # 个数合法后转数组
            if not bool(np.all(np.isfinite(q))):
                return None, "含非有限数值（NaN/inf）"
            return q, ""


# ============================================================
# QApplication 工厂与窗口回收（GUI 形态）
# ============================================================
if not HEADLESS:

    def new_qapp() -> QApplication:
        """创建 QApplication（本域无 3D/WebEngine，仍按蓝本先行设置共享 OpenGL 上下文）。"""
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
        return QApplication(sys.argv)

    def dispose_window(win: "JacTestWindow") -> None:
        """销毁主窗口：关窗 → 预约删除 → 立即冲刷延迟删除事件（无 meshcat 子进程可回收）。

        不在事件循环内时 deleteLater 不会自动执行，故显式 sendPostedEvents(DeferredDelete)，
        重复数轮以覆盖部件析构级联投递的新删除事件（与 fkine_test.py 同法）。
        """
        win.close()
        win.deleteLater()                        # 整棵部件树随窗口一并删除
        for _ in range(3):                       # 级联删除可能再投递，冲刷数轮
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            QApplication.processEvents()


# ============================================================
# 命令行入口
# ============================================================
def main() -> None:
    """命令行入口：uv run python test/jac_test.py <型号> [--headless]。

    缺型号参数 → 打印用法 + listArm() 清单并以退出码 1 结束；型号非法由
    joyArm(model) 自行抛错；--headless → 纯 CLI 报告，否则进入 GUI 事件循环。
    """
    args = [a for a in sys.argv[1:] if not a.startswith("--")]  # 位置参数（型号）
    if not args:
        print("用法：uv run python test/jac_test.py <型号> [--headless]")
        print("示例：uv run python test/jac_test.py rebot_arm_b601_dm --headless")
        print(f"可用型号：{listArm()}")
        sys.exit(1)
    model = args[0]                              # 型号名（首个位置参数）
    if HEADLESS:
        run_headless(model)                      # 纯 CLI 报告（内部自设退出码并收尾）
        return
    arm = joyArm(model)                          # 离线创建（无需硬件）
    app = QApplication.instance() or new_qapp()  # 复用或新建 QApplication
    win = JacTestWindow(arm, model)              # 主窗口（构造即跑启动检查）
    win.show()
    print("窗口已显示：输入 q 并点击「计算」重算刷新四张表格。")
    app.exec()                                   # 交互事件循环（关窗返回）
    dispose_window(win)                          # 窗口先于 QApplication 销毁
    close_quiet(arm)                             # 离线收尾（幂等；静默未连接类既有告警）


if __name__ == "__main__":                       # 直接运行本文件时执行入口
    main()                                       # 解析参数后按形态分流
