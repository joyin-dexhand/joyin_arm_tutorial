"""
==============================================================================
traj 轨迹规划测试（GUI / --headless 双形态）
==============================================================================
【功能概要】
    轨迹规划的测试（面向 TrajPlanner 基类，离线可运行）。
    被测成员：traj 域 REGISTRY 全部规划器（机械臂型号 cfg 文件的 robotics.trajectory 条目参数优先，参数未配置时取默认值）。

    - GUI 形态（默认，用于人工检查）：
        左侧 3D 视图：机械臂随时间的轨迹线（半透明）；
        左侧输入区与「计算」按钮：
            规划器选择——下拉选规划器、表中改构造参数；
            当前状态——规划起点的 q/dq/ddq，默认 home 位形、速度加速度全 0；
            目标帧——单帧或多帧；关节目标填 q/dq/ddq，笛卡尔目标填位置与姿态四元数；
        右侧页签：
            规划结果——点「计算」后绘 7 张图：末端位姿轨迹、关节空间角度、角速度、角加速度 和笛卡尔空间位置、线速度、角速度；
            检查结论——规划器成员表（适用形态、规划与采样耗时）及契约检查矩阵；
        启动时完成全部检查并按默认值计算一次；此后选规划器、填状态与目标点并点「计算」，刷新曲线与 3D 视图。
    - headless 形态（--headless，用于 agent 调用）：纯命令行，不创建窗口与 3D 视图，
        分节打印检查（含各规划器的适用形态与规划/采样耗时），末节「分析结论」给出契约矩阵与断言统计，退出码 0 全过 / 1 有未过。

【原理简介】
    规划：plan(arm, target) 由目标帧生成参考轨迹；目标未变更且机械臂运动仍沿着参考轨迹时沿用已有轨迹、不重新规划。
    采样：sample(t) 按绝对时刻取该时刻的轨迹帧 TrajFrame（关节域 q/dq/ddq 、笛卡尔域 pose/twist）。
    规划器全量枚举 → 构造（yaml 条目参数优先）→ 试探复合规划器的目标形态 → 跑其余契约检查。
    检查项：
      ① 构造：已配置成员按 cfg 文件 条目参数进行构造、参数未配置时取默认值，得到构造成功的 TrajPlanner 实例；
      ② 未规划先采样：未 plan 先 sample 须抛 RuntimeError 或 ValueError；
      ③ 取不到状态：读不到实时状态时 plan 须返回 bool 且不抛异常，规划失败与空/无效目标均不发布；
      ④ 适用形态：目标帧形态按序试探，至少一种 plan 返 True 且末帧离开 home；
      ⑤ 采样有限：[t0, t0+T] 内均匀取点、t0+T+10s 再取 1 点，采样结果须 q 或 pose 有效，帧内各量均非 NaN/inf；
      ⑥ 终点保持：到达后 10 s、20 s 各采一次，均须停在目标点不动；
      ⑦ 起点连续：刚规划完时的采样结果应等于规划起点；直传类成员跳过此项；
      ⑧ 无效目标保持：q 为 None、维度不对、空目标等坏目标 plan，须正常返回、不抛错；返 True 时采样等于当前状态（原地保持），返 False 时原轨迹须原样保留；
      ⑨ 重复规划沿用：同一目标连发 3 次 plan 均返 True、原轨迹不变且采样逐帧不变；
      ⑩ 过期直发终点：把目标时刻全改到过去再 plan，须返回 True；采样应立即停在终点。
    离线时读不到机械臂实时状态，由测试替身 StubArm（接口与 JoyArm 同名）提供确定的规划起点。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
    # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync
    # 若 Linux 缺少 libxcb-cursor.so.0 ，则先安装（GUI 形态需要）：
    sudo apt-get install -y libxcb-cursor0

    # 2. 运行（离线，无需硬件；加 --headless 为纯命令行形态）
    uv run python test/traj_test.py <型号> [--headless]      # 如：rebot_arm_b601_dm

【预期输出】
    GUI 形态：控制台按规划器分组打印启动时的检查结果，随后弹出窗口；选规划器、填状态与目标帧后点「计算」刷新结果。
    headless 形态：控制台打印成员表、按规划器分组的检查明细与「分析结论」表，末行「断言统计：k/n 项通过」，全过退出码 0。
==============================================================================
"""

import logging                                           # 捕获规划器告警（多帧重复规划次数观察）+ 收尾静默既有告警
import signal                                            # Ctrl+C：把 SIGINT 接到 Qt 事件循环的退出上
import sys                                               # 命令行参数解析与模块搜索路径注入
import time                                              # 目标到达时刻与采样时刻（Unix 绝对秒）
import unicodedata                                       # 终端显示宽度（全角字符占 2 列）保证表格对齐
from pathlib import Path                                 # URDF 路径与仓库路径的跨平台处理

import numpy as np                                       # 数值计算：向量构造与数值断言
import yaml                                              # 解析型号 yaml 的 robotics.trajectory 段（构造参数）

HEADLESS = "--headless" in sys.argv                      # 顶层预解析：True 时不导入 Qt/meshcat、不定义 GUI 类

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 未安装 joyarm_core 时也可直接运行
from joyarm_core import JointState, TrajFrame, joyArm, listArm  # 数据类 + 离线创建入口 + 型号清单
from joyarm_core.robotics.trajectory import REGISTRY, TrajPlanner  # 轨迹域：注册表（被测成员来源）+ 基类

# ============================================================
# 全局常量（规模/阈值可微调；GUI 专用常量在 GUI 块内就近定义）
# ============================================================
T_DEMO = 2.0                                             # 演示段时长 T（s）
N_SAMPLE = 10                                            # ⑤ 采样网格分段数（11 点，另加 1 个越末点）
DQ1_DEMO = 0.02                                          # 关节形态末帧的终点速度 dq1（rad/s，全关节同值）
DEPART_TOL = 1e-3                                        # ④⑩ 末帧/终点离开 home 的最小幅度
HOLD_TOL = 1e-6                                          # ⑥⑦⑧⑩ 的状态比对阈
REACH_TOL = 1e-4                                         # ⑥ 经逆解到达的终点容差（= 逆解基类缺省残差容差）
REUSE_TOL = 1e-12                                        # ⑨ 重复规划前后采样逐位一致阈
HOLD_OFFSETS = (10.0, 20.0)                              # ⑥ 到达后两个保持检查点的采样偏移（s）
HOLD_PROBE_OFFSETS = (0.0, 0.5, 2.0)                     # ⑧⑨ plan 之后的采样偏移（s）
EXPIRED_SHIFT = 10.0                                     # ⑩ 把目标整体挪到过去的前移量（s）
CORE_LOGGER = "joyarm_core"                              # 包级 logger 名
_UNCONTROLLED = "未受控"                                    # plan 短说明的前缀：plan 抛任何异常或返回非 bool

CONTRACT_ITEMS = (                                       # 通用契约 10 项（列名, 判据）：顺序即每成员断言顺序与矩阵列序
    ("构造", "型号 yaml 已配置则用其条目参数（剥离不传构造器的键），否则缺省无参；构造成功且为 TrajPlanner 实例"),
    ("未规划先采样", "未 plan 先 sample 须抛 RuntimeError 或 ValueError；抛别的异常或静默返回即未通过"),
    ("取不到状态", "替身读不到实时状态时：plan 须返回 bool、不抛异常——返 False 不发布（其后采样仍抛「尚未规划」），"
              "返 True 其后采样合规；仍未发布的实例上逐个 plan 五类无效目标，同样须返回 bool、不抛异常，"
              "且不得返 True、不得发布"),
    ("适用形态", "按序试探 [单帧关节, 两帧关节链, 两帧位姿链, 三帧位姿链, 单帧位姿]，至少一种形态 "
              f"plan 返回 True 且末帧采样显著离开 home（阈 {DEPART_TOL:.0e}）"),
    ("采样有限", f"[t0, t0+T] {N_SAMPLE + 1} 点网格 + 越末 1 点：每帧为 TrajFrame 且 time 有限，q 或 pose "
              "至少一项有效且有限；已给出的 dq/ddq/tau 须 (n,) 有限，twist/accel/wrench 须各两个 (3,) "
              "分量有限（缺失合法 = 该域未提供）"),
    ("终点保持", f"到达后 +{HOLD_OFFSETS[0]:.0f}s/+{HOLD_OFFSETS[1]:.0f}s 各采一次，均须停在目标上不动"
              f"（偏差 ≤ {HOLD_TOL:.0e}）；目标与输出同一种量时直接比（关节比 q、位姿比位置与姿态），"
              f"一种关节一种位姿时先换算成同一种再比（经逆解到达的阈 {REACH_TOL:.0e}）"),
    ("起点连续", f"刚规划完那一刻采样应正从规划起点 (home, 零速) 起步（偏差 ≤ {HOLD_TOL:.0e}）；"
              "一开始就在终点的直发类成员无从比起，记观察行"),
    ("无效目标保持", "五类坏目标逐个 plan，须返回 bool、不抛异常；返 True 时原地保持（plan 后 "
                 f"{'/'.join(f'{off:g}' for off in HOLD_PROBE_OFFSETS)} s 的采样均合规且等于替身当前状态，"
                 f"阈 {HOLD_TOL:.0e}），返 False 时原轨迹原样保留（plan 前后同一时刻采样的偏差 ≤ {HOLD_TOL:.0e}）"),
    ("重复规划沿用", f"同一目标连发 3 次 plan 均返 True、采样逐帧不变（偏差 ≤ {REUSE_TOL:.0e}）；其余四类形态"
                 "各 plan 一次，须返回 bool、不抛异常、其后采样合规，返 False 时原轨迹原样保留"
                 f"（plan 前后同一时刻采样的偏差 ≤ {HOLD_TOL:.0e}）"),
    ("过期直发终点", f"把目标时刻全改到过去（前移 {EXPIRED_SHIFT:.0f}s）再 plan：须返 True、其后采样合规、"
                 f"立即停在终点且不再走动（+0.5s 与 +{HOLD_OFFSETS[1]:.0f}s 偏差 ≤ {HOLD_TOL:.0e}）、已离开"
                 f"替身当前状态（偏离 > {DEPART_TOL:.0e}）；目标与输出同一种量时还须与正常规划的终点一致"
                 f"（偏差 ≤ {HOLD_TOL:.0e}），交叉域经逆解的解不唯一，只记录不判"),
)
MEMBER_HEADERS = ("注册名", "规划器类", "适用形态", "规划耗时", "采样耗时")  # 成员表列（headless 与 GUI 共用）
MATRIX_HEADERS = ("注册名", *(h for h, _ in CONTRACT_ITEMS))             # 契约矩阵列（随 CONTRACT_ITEMS 自适应）
ITEM_MARKS = "①②③④⑤⑥⑦⑧⑨⑩"                                # 断言序号（与头部检查项、矩阵列序一致）
N_TIME_REPEAT = 100                                      # 耗时测量：规划、采样各重复这么多次，取最大与平均


# ============================================================
# 格式化与数值辅助（控制台与表格统一口径；None 一律显「—」）
# ============================================================
def fmt_vec(vec, nd: int = 3) -> str:
    """向量格式化为 [+0.123, -0.456]（定宽正负号）；None 显「—」。"""
    if vec is None:
        return "—"
    return "[" + ", ".join(f"{float(v):+.{nd}f}" for v in np.asarray(vec).reshape(-1)) + "]"


def fmt_ms(seconds) -> str:
    """秒 → 毫秒文本，固定三位小数（精确到微秒位），如「0.027 ms」「1.395 ms」；None 显「—」。"""
    if seconds is None:
        return "—"
    return f"{seconds * 1e3:.3f} ms"


def brief(msg, width: int = 96) -> str:
    """异常/消息单行摘要：折叠换行与多余空白，超宽截断加省略号。"""
    text = " ".join(str(msg).split())                    # 多行消息压成单行
    return text if len(text) <= width else text[:width] + "……"


def max_err(actual, expect) -> float:
    """两向量逐元素最大绝对误差（actual 为 None 时记 inf，判定必不过）。"""
    if actual is None:
        return float("inf")
    return float(np.max(np.abs(np.asarray(actual, dtype=float) - np.asarray(expect, dtype=float))))


def max_nan(vals) -> float:
    """取最大值；遇 NaN 如实返回 NaN（不会像内置 max 那样被吞掉，判定必不过）。"""
    return float(np.max(vals))


def mark_of(ok) -> str:
    """断言结论 → ✅ 通过 / ❌ 未通过 / — 观察行。"""
    return "✅" if ok else ("❌" if ok is False else "—")


def record(name: str, ok, detail: str = "", key: str = "") -> dict:
    """构造一条断言记录（两形态共用）。

    :param ok: True 通过 / False 未通过 / None 观察行（不适用项，不计断言统计分母）。
    :param key: 关键数值短文本（如 "1.2e-16"），供契约矩阵单元格显示。
    """
    return {"name": name, "ok": None if ok is None else bool(ok), "detail": detail, "key": key}


def expect_raise(name: str, exc_type, fn) -> dict:
    """断言 fn() 抛 exc_type（单个异常类或其元组）：抛了记通过并留消息首行，余记未通过。"""
    want = "/".join(t.__name__ for t in exc_type) if isinstance(exc_type, tuple) else exc_type.__name__
    try:
        fn()                                             # 受检调用（预期抛错）
    except exc_type as e:
        head = (str(e).splitlines() or [""])[0]          # 消息首行（空消息的异常不致下标越界）
        return record(name, True, f"{type(e).__name__}：{brief(head, 64)}", type(e).__name__)
    except Exception as e:                               # 类型不符：如实记录实际异常
        return record(name, False, f"抛出 {type(e).__name__}（期望 {want}）：{brief(e, 64)}",
                      f"抛 {type(e).__name__}")
    return record(name, False, f"未抛出 {want}（静默返回即未通过）", "未抛出")


def state_dev(a, b) -> float:
    """两帧「状态」的最大偏差（不含速度）：都有 q → max|Δq|；否则都有 pose → max(|Δ位置|, |Δ姿态|)；
    域不同或任一方缺该域（含帧为 None）→ inf。"""
    qa, qb = getattr(a, "q", None), getattr(b, "q", None)
    if qa is not None and qb is not None:
        return max_err(qa, qb)
    pa, pb = getattr(a, "pose", None), getattr(b, "pose", None)
    if pa is not None and pb is not None:
        return max_nan([max_err(pa.position, pb.position), max_err(pa.orientation, pb.orientation)])
    return float("inf")


def frame_dev(a, b) -> float:
    """两帧带速度的全量最大偏差：q 域比 q，双方都有 dq / ddq 时并入；位姿域比位置与姿态，双方都有 twist
    时并入线速度与角速度；域不同或任一方缺失 → inf。"""
    if getattr(a, "q", None) is not None and getattr(b, "q", None) is not None:
        devs = [max_err(a.q, b.q)]
        if a.dq is not None and b.dq is not None:
            devs.append(max_err(a.dq, b.dq))
        if a.ddq is not None and b.ddq is not None:
            devs.append(max_err(a.ddq, b.ddq))
    elif getattr(a, "pose", None) is not None and getattr(b, "pose", None) is not None:
        devs = [max_err(a.pose.position, b.pose.position), max_err(a.pose.orientation, b.pose.orientation)]
        if a.twist is not None and b.twist is not None:
            devs += [max_err(a.twist.linear, b.twist.linear), max_err(a.twist.angular, b.twist.angular)]
    else:
        return float("inf")
    return max_nan(devs)


def state_gap(fr, q, dq, pos) -> float:
    """采样帧与关节状态 (q, dq) 的最大偏差：帧含 q → 比 q，帧带 dq 时并入 dq；纯位姿帧 → 与末端位置 pos 的
    距离；两域皆缺 → inf。"""
    if getattr(fr, "q", None) is not None:
        return max_nan([max_err(fr.q, q)] + ([max_err(fr.dq, dq)] if fr.dq is not None else []))
    if getattr(fr, "pose", None) is not None:
        return float(np.linalg.norm(np.asarray(fr.pose.position, dtype=float) - np.asarray(pos, dtype=float)))
    return float("inf")


def ori_dev(a, b) -> float:
    """两姿态四元数 (w,x,y,z) 的逐分量最大差。q 与 −q 是同一旋转，两种符号配对取较小者。"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.min([np.max(np.abs(a - b)), np.max(np.abs(a + b))]))  # np.min/np.max：NaN 不被吞掉


def pose_dev(a, b) -> float:
    """两末端位姿的最大偏差：位置逐分量最大差与姿态差（:func:`ori_dev`）取大。"""
    return max_nan([max_err(a.position, b.position), ori_dev(a.orientation, b.orientation)])


# ============================================================
# 测试替身与告警计数器
# ============================================================
class StubArm:
    """测试替身机械臂：实现规划器 plan 会用到的接口，方法名和签名与 JoyArm 一致。

    离线未连硬件时 JoyArm.get_state_arm() 返回 None，规划器取不到起点；本替身保存确定的
    关节状态作为起点，并把 solve_fkine / solve_ikine / get_jac 转给离线 JoyArm 对象 kin。
    """

    def __init__(self, home_arm, kin=None) -> None:
        """以真实 home 位形构造替身：当前状态置于 home、零速度。"""
        self.home_arm = np.asarray(home_arm, dtype=float).copy()
        self._st = JointState(q=self.home_arm.copy(), dq=np.zeros_like(self.home_arm))
        self.state_none = False                          # True 时 get_state_arm() 返回 None（模拟读不到状态）
        self._kin = kin                                  # 运动学门面来源（None 时转发方法不可用）

    def get_state_arm(self):
        """返回内部关节状态快照（规划器的 plan 以其 q/dq[/ddq] 为起点）；state_none 为 True 时返回 None。"""
        return None if self.state_none else self._st

    def solve_fkine(self, q=None, frame=None):
        """正运动学转发（q 缺省取替身当前位形，frame 原样透传、由门面解析缺省帧）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.solve_fkine：未注入运动学门面（kin=None）")
        return self._kin.solve_fkine(self._st.q if q is None else q, frame)

    def solve_ikine(self, pose, frame=None, q0=None, **kw):
        """逆运动学转发（q0 缺省取替身当前位形；frame 与 **kw 透传）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.solve_ikine：未注入运动学门面（kin=None）")
        return self._kin.solve_ikine(pose, frame=frame, q0=self._st.q if q0 is None else q0, **kw)

    def get_jac(self, q=None, frame=None):
        """雅可比转发（q 缺省取替身当前位形，frame 原样透传、由门面解析缺省帧）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.get_jac：未注入运动学门面（kin=None）")
        return self._kin.get_jac(self._st.q if q is None else q, frame)

    def set_state(self, q, dq, ddq=None) -> None:
        """设定替身当前状态 (q, dq, 可选 ddq)；ddq=None 时删掉快照上的 ddq 属性，还原真机无该字段的样子。"""
        self._st.q = np.asarray(q, dtype=float).copy()
        self._st.dq = np.asarray(dq, dtype=float).copy()
        if ddq is None:
            if hasattr(self._st, "ddq"):
                del self._st.ddq
        else:
            self._st.ddq = np.asarray(ddq, dtype=float).copy()


class _WarnCounter(logging.Handler):
    """捕获 joyarm_core 包级 logger 在 with 块内产生的 WARNING 文本（新注册规划器也能覆盖到）。"""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list = []                         # 按到达顺序缓存的告警文本
        self._saved_level = None                         # 进入时被临时放宽的包级 logger 原级别

    def emit(self, record_: logging.LogRecord) -> None:
        self.messages.append(record_.getMessage())

    def __enter__(self) -> "_WarnCounter":
        lg = logging.getLogger(CORE_LOGGER)
        self._saved_level = None
        if lg.getEffectiveLevel() > logging.WARNING:     # 只放宽不收紧：不压掉包内既有 INFO 输出
            self._saved_level = lg.level
            lg.setLevel(logging.WARNING)
        lg.addHandler(self)
        return self

    def __exit__(self, *exc) -> None:
        lg = logging.getLogger(CORE_LOGGER)
        lg.removeHandler(self)
        if self._saved_level is not None:
            lg.setLevel(self._saved_level)


# ============================================================
# 目标构造：无效目标 / 默认目标位形 / 五类适用形态探测序列
# ============================================================
def invalid_targets(n: int) -> list:
    """五类无效目标（全体被测成员同一口径）：[(目标值, 说明), ...]。"""
    t_arr = time.time() + 1.0                            # 合法未来到达时刻（无效性只由 q/结构决定）
    return [(TrajFrame(time=t_arr), "q 为 None"),
            (TrajFrame(time=t_arr, q=np.zeros(0)), "q 为空数组"),
            (TrajFrame(time=t_arr, q=np.zeros(n - 1)), f"q 维度 n−1={n - 1}"),
            (None, "目标为 None"),
            ([], "目标为空列表 []")]


def default_goal(home) -> np.ndarray:
    """默认目标位形：home 上叠单调小偏移 linspace(0.30, 0.05, n)（保留 2 位小数）。"""
    return np.asarray(home, dtype=float) + np.round(np.linspace(0.30, 0.05, len(home)), 2)


def goal_battery(stub: StubArm, q_goal, dq1, T: float) -> list:
    """构造五类适用目标形态的探测序列 → [(形态名, 是否位姿目标, 末帧参考, 目标构造器, form_spec)]。

    位姿类目标均由正解 fkine(位形) 生成，保证机械臂可达；form_spec = (目标域, 帧数) 供 GUI 切换默认目标用。
    """
    home = np.asarray(stub.home_arm, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    pose_mid = stub.solve_fkine(home + 0.5 * (q_goal - home))
    pose_m1 = stub.solve_fkine(home + 0.4 * (q_goal - home))
    pose_m2 = stub.solve_fkine(home + 0.7 * (q_goal - home))
    pose_goal = stub.solve_fkine(q_goal)
    return [
        ("单帧关节", False, q_goal, lambda t: TrajFrame(time=t + T, q=q_goal, dq=dq1), ("joint", 1)),
        ("两帧关节链", False, q_goal, lambda t: [TrajFrame(time=t + 0.5 * T, q=(home + q_goal) / 2.0),
                                                 TrajFrame(time=t + T, q=q_goal, dq=dq1)], ("joint", 2)),
        ("两帧位姿链", True, pose_goal, lambda t: [TrajFrame(time=t + 0.5 * T, pose=pose_mid),
                                                   TrajFrame(time=t + T, pose=pose_goal)], ("pose", 2)),
        ("三帧位姿链", True, pose_goal, lambda t: [TrajFrame(time=t + T / 3, pose=pose_m1),
                                                   TrajFrame(time=t + 2 * T / 3, pose=pose_m2),
                                                   TrajFrame(time=t + T, pose=pose_goal)], ("pose", 3)),
        ("单帧位姿", True, pose_goal, lambda t: TrajFrame(time=t + T, pose=pose_goal), ("pose", 1)),
    ]


# ============================================================
# 契约检查：REGISTRY 全成员逐个构造 + 每成员 10 项契约（面向基类）
# ============================================================
CONFIG_DIR = Path(__file__).resolve().parents[1] / "joyarm_core" / "config"  # 型号 yaml 目录
PACING_KEYS = ("name", "plan_hz", "ctrl_hz")             # yaml 条目中不传给规划器构造器的键


def yaml_traj_specs(model: str) -> dict:
    """读取型号 yaml 的 robotics.trajectory 段 → {注册名: 构造参数}（已剥离 name 与频率键）。"""
    with open(CONFIG_DIR / f"{model}.yaml", encoding="utf-8") as f:
        robotics = (yaml.safe_load(f) or {}).get("robotics") or {}
    spec = robotics.get("trajectory")
    items = spec if isinstance(spec, (list, tuple)) else ([spec] if spec else [])
    out = {}
    for s in items:
        if isinstance(s, str):
            out[s] = {}
        elif isinstance(s, dict):
            out[s.get("name", "")] = {k: v for k, v in s.items() if k not in PACING_KEYS}
    return out


def frame_fault(fr, n: int) -> str:
    """检查采样帧是否合规：合规返回空串，否则返回首个不合规原因。

    要求：TrajFrame 且 time 有限；q 或 pose 至少一项有效且有限；已给出的其他域形状正确且非 NaN/inf。
    """
    if not isinstance(fr, TrajFrame):
        return f"返回 {type(fr).__name__}（非 TrajFrame）"
    if fr.time is None or not np.isfinite(float(fr.time)):
        return "time 缺失或非有限"
    if fr.q is None and fr.pose is None:
        return "q 与 pose 均为 None"
    fields = [("q", fr.q, (n,)), ("dq", fr.dq, (n,)),
              ("ddq", fr.ddq, (n,)), ("tau", fr.tau, (n,))]
    parts = (("pose", fr.pose, ("position", "orientation"), ((3,), (4,))),
             ("twist", fr.twist, ("linear", "angular"), ((3,), (3,))),
             ("accel", fr.accel, ("linear", "angular"), ((3,), (3,))),
             ("wrench", fr.wrench, ("force", "torque"), ((3,), (3,))))
    for base, obj, subs, shapes in parts:
        if obj is not None:                              # 已给出的复合量：各分量必填
            fields += [(f"{base}.{sub}", getattr(obj, sub), shape) for sub, shape in zip(subs, shapes)]
    for name, val, shape in fields:
        if val is None:
            if "." in name:                              # 已给出的复合量缺分量：不合规
                return f"{name} 为 None"
            continue                                     # q 缺失已由上一行把关；dq/ddq/tau 缺失合法
        arr = np.asarray(val, dtype=float)
        if arr.shape != shape:
            return f"{name} 形状 {arr.shape} ≠ {shape}"
        if not bool(np.all(np.isfinite(arr))):
            return f"{name} 含非有限值（NaN/inf）"
    return ""


def sample_fault(inst, t: float, n: int) -> str:
    """在时刻 t 采样并判合规：合规返回空串；采样抛错或帧不合规返回原因。"""
    try:
        return frame_fault(inst.sample(t), n)
    except Exception as e:                               # 采样抛错（含尚未规划的 RuntimeError）
        return f"sample 抛 {type(e).__name__}：{brief(e, 40)}"


def still_unplanned(inst, t: float) -> bool:
    """「尚未规划」判据：时刻 t 采样抛 RuntimeError 或 ValueError → True；返回了帧或抛其他异常 → False。"""
    try:
        inst.sample(t)
    except (RuntimeError, ValueError):
        return True
    except Exception:
        return False
    return False


def follow_reference(inst, stub: StubArm, t: float) -> None:
    """把替身状态放到规划器已发布参考在时刻 t 的采样上（模拟机械臂正沿参考运动）。

    帧含 q 时直接写入 q（缺 dq 按 0）；纯位姿帧经逆解取 q 写入，逆解失败则保持原状态。
    """
    fr = inst.sample(t)
    if getattr(fr, "q", None) is not None:
        q = np.asarray(fr.q, dtype=float)
        stub.set_state(q, np.zeros_like(q) if fr.dq is None else np.asarray(fr.dq, dtype=float))
        return
    res = stub.solve_ikine(fr.pose, q0=stub.get_state_arm().q)
    if res.success:
        stub.set_state(res.q, np.zeros_like(res.q))


def plan_return(inst, stub, target) -> tuple:
    """调 plan → (ret, how)。契约要求返回内置 bool 且不抛异常；否则 ret=None、how 以「未受控」开头。"""
    try:
        ret = inst.plan(stub, target)
    except Exception as e:
        return None, f"{_UNCONTROLLED}：抛 {type(e).__name__}（{brief(e, 48)}）"
    if isinstance(ret, bool):
        return ret, f"返 {ret}"
    tp = type(ret)                                       # 非内置类型写出模块名（numpy.bool_ 不是内置 bool）
    where = "" if tp.__module__ == "builtins" else tp.__module__ + "."
    return None, f"{_UNCONTROLLED}：返回 {where}{tp.__name__}"


def plan_without_state(stub: StubArm, inst, target) -> tuple:
    """临时让替身返回 None（模拟读不到实时状态），调一次 plan 后务必复位。"""
    stub.state_none = True
    try:
        return plan_return(inst, stub, target)
    finally:
        stub.state_none = False


def plan_probe(inst, stub, target, n: int) -> tuple:
    """在已发布轨迹的规划器上 plan 一次并检查前后状态。

    plan 前后同一时刻各采一次以查原轨迹是否被改动；再按 HOLD_PROBE_OFFSETS 采几帧查合规。
    :return: (ret, how, 其后采样帧, 首个不合规原因, 原轨迹变化量, plan 前采样异常)。
    """
    t_fix, fr_before, pre = time.time(), None, ""
    try:
        fr_before = inst.sample(t_fix)
    except Exception as e:
        pre = f"sample 抛 {type(e).__name__}：{brief(e, 40)}"
    ret, how = plan_return(inst, stub, target)
    frs, keep = [], 0.0
    try:
        frs = [inst.sample(time.time() + off) for off in HOLD_PROBE_OFFSETS]
        fault = next((w for w in (frame_fault(fr, n) for fr in frs) if w), "")
        keep = 0.0 if ret is True else frame_dev(inst.sample(t_fix), fr_before)  # 返 True 发布新轨迹，不与 plan 前比
    except Exception as e:
        frs, fault, keep = [], f"sample 抛 {type(e).__name__}：{brief(e, 40)}", 0.0
    return ret, how, frs, fault, keep, pre


def probe_goal_form(inst, stub: StubArm, battery: list, T: float, home_pos) -> tuple:
    """按序试探五类目标形态，返回首个命中项与说明（无命中则首项为 None）。

    命中 = plan 返 True 且末帧采样明显离开 home（偏离 > DEPART_TOL，区分「原地保持」）；
    命中后实例上已保留该条轨迹供后续检查直接采样。
    """
    home, n = stub.home_arm, len(stub.home_arm)
    for k, (form, is_pose, end_ref, build, form_spec) in enumerate(battery):
        stub.set_state(home, np.zeros(n))                # 每次试探前复位替身状态
        t_pre = time.time()
        try:
            if inst.plan(stub, build(t_pre)) is not True:
                continue
            fr = inst.sample(t_pre + T)
            if fr.q is not None:
                depart = float(np.max(np.abs(np.asarray(fr.q, dtype=float) - home)))
            elif fr.pose is not None:
                depart = float(np.linalg.norm(np.asarray(fr.pose.position, dtype=float) - home_pos))
            else:
                depart = -1.0                            # 两域皆缺：视为未离开 home
            if depart > DEPART_TOL:
                return (form, is_pose, end_ref, build, t_pre, k, form_spec), \
                    f"{form} 命中（plan 返 True，末帧离开 home {depart:.3f}）"
        except Exception:
            continue
    return None, "五类形态均未命中（无 plan 返 True 且末帧离开 home 的形态）"


def generic_checks(name: str, inst, stub: StubArm, q_goal, dq1, T: float, counter: _WarnCounter,
                   configured: bool, make_inst=None) -> tuple:
    """单成员通用契约 ②~⑩（① 构造由 check_contract 记录），判据全取基类成文契约。

    形态探测命中时返回 9 条记录（单项抛错不中断其余项）；无命中时止于 ②③④（已配置记未通过、
    未配置记观察行）。返回 (断言记录列表, 适用形态说明, form_spec=(目标域, 帧数) 或 None)。
    """

    def crash_note(e: Exception) -> str:
        return f"执行抛 {type(e).__name__}：{brief(e, 64)}"

    def crashed(item: str, e: Exception) -> dict:
        return record(item, False, crash_note(e), f"抛 {type(e).__name__}")

    def fresh():
        if make_inst is None:
            return None
        try:
            return make_inst()
        except Exception:
            return None

    home, n = stub.home_arm, len(stub.home_arm)
    home_pos = np.asarray(stub.solve_fkine(home).position, dtype=float)
    battery = goal_battery(stub, q_goal, dq1, T)
    # ② 未规划先采样：须在首次 plan 前验，抛 RuntimeError 或 ValueError 均视为受控
    checks = [expect_raise(f"{name}：未 plan 先 sample 抛受控异常（RuntimeError/ValueError）",
                           (RuntimeError, ValueError), lambda: inst.sample(time.time()))]
    # ③ 取不到状态：趁实例尚未规划过，测普通目标与五类无效目标
    item = f"{name}：取不到实时状态时 plan 返回 bool 且不抛异常，规划失败与空/无效目标均不发布"
    ret, how = plan_without_state(stub, inst, TrajFrame(time=time.time() + T, q=q_goal, dq=dq1))
    if how.startswith(_UNCONTROLLED):
        ok3, key, desc = False, _UNCONTROLLED, f"plan {how}"
    elif ret is True:
        fault = sample_fault(inst, time.time(), n)
        ok3, key = not fault, "返 True" if not fault else "采样不合规"
        desc = "plan 返 True（规划此类目标不需实时状态），其后采样" + (fault if fault else "合规")
    else:                                                # 到此 ret 必为 False（抛异常已走上面）
        keep = still_unplanned(inst, time.time())
        ok3 = keep
        key = "返 False" + ("·未发布" if keep else "·已发布")
        desc = f"plan {how}，其后采样" + ("仍抛尚未规划类异常（未发布）" if keep
                             else "不再抛「尚未规划」类异常（已发布）")
    probe = inst if still_unplanned(inst, time.time()) else fresh()  # 无效目标须在仍未发布的实例上验
    if probe is None:
        desc += "；没有仍未发布的实例，空/无效目标一支未验证"
    else:
        notes, key2 = [], ""
        for bad, why in invalid_targets(n):
            ret2, how2 = plan_without_state(stub, probe, bad)
            keep2 = still_unplanned(probe, time.time())
            notes.append(f"{why}→{how2}·{'未发布' if keep2 else '已发布'}")
            if how2.startswith(_UNCONTROLLED):
                key2 = _UNCONTROLLED
            elif not key2 and (ret2 is True or not keep2):
                key2 = "空/无效目标已发布" if not keep2 else "空/无效目标返 True"
        ok3 = ok3 and not key2
        desc += "；取不到状态时空/无效目标 " + "、".join(notes)
        key = key2 or key
    checks.append(record(item, ok3, desc, key))
    new = fresh()                                        # ③ 可能已发布过轨迹，④ 起换新实例
    if new is not None:
        inst = new
    # ④ 适用形态探测
    hit, note = probe_goal_form(inst, stub, battery, T, home_pos)
    if hit is None:
        why = "已配置于 yaml，记断言失败" if configured else "未配置于本型号 yaml，记观察行（不适用）"
        checks.append(record(f"{name}：适用目标形态探测（至少一种形态 plan 返 True 且末帧离开 home）",
                             False if configured else None, f"{note}；{why}",
                             "无命中" if configured else "不适用"))
        form_out = "本型号不适用（形态探测无命中）" if not configured else "形态探测无命中"
        return checks, form_out, None
    form, is_pose, end_ref, build, t_pre, k_hit, form_spec = hit
    checks.append(record(f"{name}：适用目标形态探测（{form} 命中，plan 返 True 且末帧离开 home）",
                         True, note, form))
    # ⑤ 采样有限：[t_pre, t_pre+T] 均匀取点 + 越末 1 点
    grid = (*np.linspace(0.0, T, N_SAMPLE + 1), T + HOLD_OFFSETS[0])
    faults = []
    for off in grid:
        fault = sample_fault(inst, t_pre + float(off), n)
        if fault:
            faults.append(f"t−t₀={off:.2f}s：{fault}")
    detail = (f"首个不合规 {faults[0]}" if faults
              else f"T={T:g}s，各帧 q/pose 至少一项有效且逐域有限（{form} 目标）")
    checks.append(record(f"{name}：有效目标采样序列全有限（{N_SAMPLE + 1} 点网格 + 越末 1 点）",
                         not faults, detail, f"{len(grid) - len(faults)}/{len(grid)} 帧"))
    # ⑥ 终点保持：取到达后两采样点比目标与静止度（不取 t_pre+T，防最短时长顺延误判）；fr_end 留给 ⑦⑩ 作基准
    offs = "/".join(f"+{off:.0f}s" for off in HOLD_OFFSETS)
    item = f"{name}：到达后保持终点且到达目标"
    fr_end = None
    try:
        fr_end = inst.sample(t_pre + T + HOLD_OFFSETS[0])
        frs = [fr_end] + [inst.sample(t_pre + T + off) for off in HOLD_OFFSETS[1:]]
        if fr_end.q is None and fr_end.pose is None:
            checks.append(record(item, False, "终点帧的 q 与 pose 均为 None，无可比的状态", "两域皆缺"))
        else:
            if not is_pose and fr_end.q is not None:     # 关节目标 · 关节输出
                what, tol = "q 与目标 q 的偏差", HOLD_TOL
                errs = [max_err(fr.q, q_goal) for fr in frs]
            elif not is_pose:                            # 关节目标 · 位姿输出：正解换算
                ref, what, tol = stub.solve_fkine(q_goal), "pose 与目标 q 正解位姿的偏差", HOLD_TOL
                errs = [pose_dev(fr.pose, ref) for fr in frs]
            elif fr_end.q is None:                       # 位姿目标 · 位姿输出
                ref, what, tol = end_ref, "pose 与目标位姿的偏差", HOLD_TOL
                errs = [pose_dev(fr.pose, ref) for fr in frs]
            else:                                        # 位姿目标 · 关节输出：经逆解到达，精度受逆解容差限制
                what, tol = "FK(q) 与目标位姿的偏差", REACH_TOL
                errs = [pose_dev(stub.solve_fkine(np.asarray(fr.q, dtype=float)), end_ref) for fr in frs]
            err = max_nan(errs)
            still = state_dev(frs[-1], fr_end)           # 第二次相对第一次：终点须保持不动
            worst = max_nan([err, still])
            key6 = f"{worst:.1e}" + (f"（阈 {tol:.0e}）" if tol != HOLD_TOL else "")
            checks.append(record(f"{name}：到达后保持终点且到达目标（{what} ≤ {tol:.0e}）",
                                 err <= tol and still <= HOLD_TOL,
                                 f"{offs} 采样：{what} {err:.1e}（阈 {tol:.0e}）；"
                                 f"+{HOLD_OFFSETS[1]:.0f}s 相对 +{HOLD_OFFSETS[0]:.0f}s 的保持偏差 {still:.1e}"
                                 f"（阈 {HOLD_TOL:.0e}）", key6))
    except Exception as e:
        checks.append(crashed(item, e))
    # ⑦ 起点连续
    item = f"{name}：起点连续（规划时刻采样 = 规划起点 home/零速，阈 {HOLD_TOL:.0e}）"
    if fr_end is None:
        checks.append(record(item, False, "命中轨迹的终点帧取不到（终点保持项采样已抛错），无从比较", "无终点帧"))
    else:
        try:
            fr0 = inst.sample(t_pre)
            if state_dev(fr0, fr_end) <= DEPART_TOL:     # 首帧已在终点：直发类成员，记观察行
                checks.append(record(item, None, "首帧已在终点（直发类成员）：起点连续不适用，记观察行",
                                     "直发·不适用"))
            else:
                devs = [state_gap(fr0, home, np.zeros(n), home_pos)]
                if fr0.q is None and fr0.twist is not None:  # 纯位姿帧另比起点速度（应为 0）
                    devs += [float(np.max(np.abs(np.asarray(v, dtype=float))))
                             for v in (fr0.twist.linear, fr0.twist.angular)]
                dev = max_nan(devs)
                checks.append(record(item, dev <= HOLD_TOL,
                                     f"规划时刻采样相对规划起点 (home, 零速) 的最大偏差 {dev:.1e}"
                                     f"（阈 {HOLD_TOL:.0e}）", f"{dev:.1e}"))
        except Exception as e:
            checks.append(crashed(item, e))
    # ⑧ 无效目标保持
    item = (f"{name}：五类无效目标 plan 返回 bool 且不抛异常，返 True 时保持替身当前状态、返 False 时保留已发布轨迹"
            f"（阈 {HOLD_TOL:.0e}）")
    notes, problems, n_hit, dev_max, keep_max = [], [], 0, 0.0, 0.0
    bads = invalid_targets(n)
    for bad, why in bads:
        ret, how, frs, fault, keep, pre = plan_probe(inst, stub, bad, n)
        st = stub.get_state_arm()
        dev = (max_nan([state_gap(fr, st.q, st.dq, home_pos) for fr in frs])
               if ret is True and not fault else 0.0)
        unctl = how.startswith(_UNCONTROLLED)
        good = not unctl and not fault and not pre and dev <= HOLD_TOL and keep <= HOLD_TOL
        n_hit += int(good)
        dev_max = max_nan([dev_max, dev])
        keep_max = max_nan([keep_max, keep])
        notes.append(f"{why}→{how}{'✓' if good else '✗'}")
        if pre:
            problems.append(f"{why}：plan 前 {pre}")
        if fault:
            problems.append(f"{why}：{fault}")
        if not good and not (unctl or pre or fault):
            if ret is True:
                problems.append(f"{why}：返 True 后采样偏离替身当前状态 {dev:.1e}")
            else:
                problems.append(f"{why}：{how} 却改动了已发布轨迹（变化 {keep:.1e}）")
    checks.append(record(item, n_hit == len(bads),
                         "；".join(notes) + f"；返 True 者采样与替身当前状态的最大偏差 {dev_max:.1e}，"
                         f"其余结果者已发布轨迹的最大变化 {keep_max:.1e}（阈 {HOLD_TOL:.0e}）"
                         + (f"；问题：{'；'.join(problems)}" if problems else ""),
                         f"{n_hit}/{len(bads)} 符合"))
    # ⑨ 重复规划沿用：重复 plan 前把替身对齐到参考（防超容差触发重规划）；末尾再把其余四类形态各 plan 一次
    item = (f"{name}：同一{form}目标重复 plan 3 次均返 True 且采样沿用（偏差 ≤ {REUSE_TOL:.0e}）；"
            "其余形态各 plan 一次返回 bool 且不抛异常、其后采样合规")
    probe_offs = (0.5, 1.5, 3.0)
    t_m, dev, rets, hows = time.time(), 0.0, [], []
    ok9, desc9, key9 = False, "", ""
    try:
        counter.messages.clear()
        target = build(t_m)
        ret, how = plan_return(inst, stub, target)
        rets.append(ret)
        hows.append(how)
        if ret is True:
            base = [inst.sample(t_m + off) for off in probe_offs]
            for _ in range(2):
                follow_reference(inst, stub, time.time())
                ret, how = plan_return(inst, stub, target)
                rets.append(ret)
                hows.append(how)
                for fr_a, off in zip(base, probe_offs):
                    dev = max_nan([dev, frame_dev(fr_a, inst.sample(t_m + off))])
        n_warn = len(counter.messages)
        unctl = any(h.startswith(_UNCONTROLLED) for h in hows)
        all_true = len(rets) == 3 and all(r is True for r in rets)
        ok9 = not unctl and all_true and dev <= REUSE_TOL
        key9 = _UNCONTROLLED if unctl else ("未返 True" if not all_true else f"最大偏差 {dev:.1e}")
        desc9 = f"plan {'、'.join(hows)}，采样最大偏差 {dev:.1e}（阈 {REUSE_TOL:.0e}），告警 {n_warn} 次"
    except Exception as e:
        key9, desc9 = f"抛 {type(e).__name__}", crash_note(e)
    finally:
        stub.set_state(home, np.zeros(n))                # 复位替身状态，供其余形态与 ⑩ 使用
    notes, problems, key_rest, keep_max = [], [], "", 0.0
    try:
        for k, (form_k, _is_pose, _end, build_k, _spec) in enumerate(battery):
            if k == k_hit:
                continue
            ret_k, how_k, _frs, fault_k, keep_k, pre_k = plan_probe(inst, stub, build_k(time.time()), n)
            unctl_k = how_k.startswith(_UNCONTROLLED)
            good_k = not unctl_k and not fault_k and not pre_k and keep_k <= HOLD_TOL
            keep_max = max_nan([keep_max, keep_k])
            if good_k:
                notes.append(f"{form_k}→{how_k}✓")
                continue
            kind, why_k = "改动轨迹", f"{how_k} 却改动了已发布轨迹（变化 {keep_k:.1e}）"
            if unctl_k:
                kind, why_k = _UNCONTROLLED, f"plan {how_k}"
            elif pre_k:
                kind, why_k = "采样抛错", f"plan 前 {pre_k}"
            elif fault_k:
                kind, why_k = "采样不合规", fault_k
            notes.append(f"{form_k}→{how_k.partition('：')[0]}✗")  # 短说法放这里，长原因进问题清单
            key_rest = key_rest or f"{form_k} {kind}"
            problems.append(f"{form_k}：{why_k}")
    except Exception as e:
        key_rest = key_rest or "执行抛错"
        problems.append(crash_note(e))
    if problems:
        tail = f"；其余形态 plan：{'、'.join(notes)}；问题：{'；'.join(problems)}"
    else:
        tail = (f"；其余形态 plan：{'、'.join(notes)}，其后采样均合规，"
                f"未返 True 者已发布轨迹的最大变化 {keep_max:.1e}（阈 {HOLD_TOL:.0e}）")
    checks.append(record(item, ok9 and not problems, desc9 + tail, key9 if not ok9 else (key_rest or key9)))
    # ⑩ 过期直发终点：比替身当前状态（直发类首帧本就在终点）；交叉域经逆解的解不唯一，只记录不判
    item = f"{name}：过期目标直发终点（plan 返 True、终点静止、已离开当前状态、同域时等于命中轨迹终点）"
    if fr_end is None:
        checks.append(record(item, False, "命中轨迹的终点帧取不到（终点保持项采样已抛错），无从比较", "无终点帧"))
    else:
        try:
            ret, how = plan_return(inst, stub, build(t_pre - EXPIRED_SHIFT))
            fr_a = inst.sample(time.time() + 0.5)
            fr_b = inst.sample(time.time() + HOLD_OFFSETS[1])
            fault = frame_fault(fr_a, n)
            dev_still = state_dev(fr_a, fr_b)
            if fr_a.q is not None:
                dev_home = max_err(fr_a.q, home)
            elif getattr(fr_a, "pose", None) is not None:
                dev_home = float(np.linalg.norm(np.asarray(fr_a.pose.position, dtype=float) - home_pos))
            else:
                dev_home = 0.0
            dev_end = state_dev(fr_a, fr_end)
            same_domain = (form_spec[0] == "joint") == (fr_a.q is not None)
            bad = []
            if ret is not True:
                bad.append(how.partition("：")[0])
            if fault:
                bad.append("采样不合规")
            if not dev_still <= HOLD_TOL:
                bad.append(f"未静止 {dev_still:.1e}")
            if not dev_home > DEPART_TOL:
                bad.append("保持当前状态")
            if same_domain and not dev_end <= HOLD_TOL:
                bad.append(f"终点偏差 {dev_end:.1e}")
            if same_domain:
                tail = f"与命中轨迹终点帧（同域）偏差 {dev_end:.1e}（阈 {HOLD_TOL:.0e}）"
            else:
                why = "位姿目标经逆解输出关节，逆解不唯一" if fr_a.q is not None else "关节目标而输出位姿"
                tail = f"交叉域偏差 {dev_end:.1e}（{why}，仅记录不计结论）"
            checks.append(record(item, not bad,
                                 f"plan {how}；其后采样{fault if fault else '合规'}；终点态静止偏差 {dev_still:.1e}"
                                 f"（阈 {HOLD_TOL:.0e}）；相对替身当前状态偏离 {dev_home:.3f}"
                                 f"（须 > {DEPART_TOL:.0e}）；{tail}",
                                 bad[0] if bad else
                                 (f"{dev_end:.1e}" if same_domain else f"静止 {dev_still:.1e}")))
        except Exception as e:
            checks.append(crashed(item, e))
    return checks, form, form_spec


def check_contract(model: str, stub: StubArm, q_goal, dq1, T: float, counter: _WarnCounter) -> dict:
    """遍历 REGISTRY 全部规划器：按 yaml 参数优先构造，再逐个跑 ②~⑩ 契约检查。

    构造失败或产物非 TrajPlanner 实例时：已配置成员记断言失败、未配置成员记观察行，且不再跑后续项。
    成员摘要 = (注册名, 类名, 适用形态说明, form_spec, 构造器)；构造器供独立计时重建实例。
    """
    specs, members, matrix, checks = yaml_traj_specs(model), [], [], []
    for name, cls in sorted(REGISTRY.items()):
        configured = name in specs
        how = "yaml 条目参数" if configured else "缺省无参"
        src = (f"yaml 条目参数 {specs[name]}（已剥离不传构造器的键）" if configured
               else "缺省无参（未配置于 yaml）")
        key = how
        make_inst = lambda c=cls, kw=specs.get(name, {}): c(**kw)  # noqa: E731  按同一参数重建实例
        try:
            inst = make_inst()
            if not isinstance(inst, TrajPlanner):
                src, key = f"产物为 {type(inst).__name__}，非 TrajPlanner 实例", "非 TrajPlanner"
                inst = None
        except Exception as e:
            inst = None
            src, key = f"构造抛 {type(e).__name__}：{brief(e, 48)}", f"抛 {type(e).__name__}"
        item = f"{name}：构造成功且为 TrajPlanner 实例（{how}）"
        if inst is None:
            recs = [record(item, False if configured else None,
                           f"本型号不适用：{src}" if not configured else src,
                           key if configured else "不适用")]
            form_out = "本型号不适用（构造未成功）" if not configured else "构造未成功"
            form_spec = None
        else:
            recs = [record(item, True, src, key)]
            rest, form_out, form_spec = generic_checks(name, inst, stub, q_goal, dq1, T, counter, configured,
                                                       make_inst)
            recs.extend(rest)
        checks.extend(recs)
        members.append((name, getattr(cls, "__name__", str(cls)), form_out, form_spec, make_inst))
        matrix.append((name, [(r["ok"], r["key"]) for r in recs]))
    return {"members": members, "matrix": matrix, "checks": checks}


def group_checks(checks: list) -> list:
    """断言记录按规划器分组 → [(注册名, [记录, ...])]（记录名形如「注册名：判据」）。"""
    groups, order = {}, []
    for rec in checks:
        name = rec["name"].partition("：")[0]
        if name not in groups:
            groups[name] = []
            order.append(name)
        groups[name].append(rec)
    return [(name, groups[name]) for name in order]


def print_checks(checks: list, indent: str = "   ") -> None:
    """按规划器分组打印断言：每个规划器一行标题，组内各条带真实序号 ①~⑩。"""
    for name, recs in group_checks(checks):
        print(f"{indent}{name}")
        for k, rec in enumerate(recs):
            _print_wrapped(f"{indent}   [{mark_of(rec['ok'])}] {ITEM_MARKS[k] if k < len(ITEM_MARKS) else ''} ",
                           rec["name"].partition("：")[2])
            if rec["detail"]:
                _print_wrapped(f"{indent}         ", rec["detail"])


def matrix_rows(matrix) -> list:
    """成员 × 契约项结论矩阵 → 表格行：单元格为「✅/❌ 关键数值」或「— 观察原因」，未执行项显「—」。"""
    rows = []
    for name, cells in matrix:
        texts = []
        for ok, key in cells:
            mark = mark_of(ok)
            texts.append(f"{mark} {key}" if key else mark)
        rows.append((name, *texts, *["—"] * (len(CONTRACT_ITEMS) - len(texts))))
    return rows


def time_plan_sample(make_inst, stub: StubArm, build, t_pre: float, T: float, reset_state=None) -> tuple:
    """同条件计时（只记录、不参与任何判据）→ (规划 (最大, 平均) s, 采样 (最大, 平均) s)；失败返回 None。

    规划：重复 N_TIME_REPEAT 次，每次新建实例——同一实例重复 plan 会沿用已有轨迹，测到的不是真实规划耗时。
    采样：在已规划实例上重复 N_TIME_REPEAT 次。每次试跑前替身复位到 reset_state（缺省 home/零速），
    计时结束后替身停在最后一次试跑的状态，调用方如需原状态须自行重写。
    """
    if reset_state is None:
        reset_state = (stub.home_arm, np.zeros_like(stub.home_arm))
    t_plans = []
    for _ in range(N_TIME_REPEAT):
        inst = make_inst()
        stub.set_state(*reset_state)
        t_start = time.perf_counter()
        ret = inst.plan(stub, build(t_pre))
        t_plans.append(time.perf_counter() - t_start)
        if ret is not True:
            return None
    t_samples = []
    for k in range(N_TIME_REPEAT):
        t_start = time.perf_counter()
        inst.sample(t_pre + T * k / N_TIME_REPEAT)
        t_samples.append(time.perf_counter() - t_start)
    return (max(t_plans), float(np.mean(t_plans))), (max(t_samples), float(np.mean(t_samples)))


def time_members(stub: StubArm, q_goal, dq1, T: float, members: list) -> dict:
    """各成员同条件独立计时 → {注册名: ((plan 最大, plan 平均) s, (sample 最大, sample 平均) s)}。

    对每个探测到适用形态的成员，用其命中形态的目标计时；plan 抛错或未返 True 的成员不记录。
    """
    timing = {}
    battery = goal_battery(stub, q_goal, dq1, T)         # 五类形态的目标构造器（与契约检查同源）
    for name, _cls, _form, form_spec, make_inst in members:
        if form_spec is None:
            continue
        try:
            build = next(b for _f, _p, _e, b, spec in battery if spec == form_spec)
            got = time_plan_sample(make_inst, stub, build, time.time(), T)
            if got is not None:
                timing[name] = got
        except Exception:
            continue
    return timing


# ============================================================
# 统计：全量检查入口与断言统计（GUI 与 headless 共用）
# ============================================================
def run_all_checks(model: str, kin, home, q_goal, T: float, counter: _WarnCounter) -> dict:
    """按目标 q_goal 与时长 T 跑全部检查：起点固定为 (home, 零速)，返回 setup 与 contract 两段结果。"""
    home = np.asarray(home, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    dq1 = np.full(home.size, DQ1_DEMO)
    stub = StubArm(home, kin)
    with counter:                                        # 只统计检查期间的告警
        ct = check_contract(model, stub, q_goal, dq1, float(T), counter)
    return {"setup": {"q0": home.copy(), "dq0": np.zeros(home.size), "q_goal": q_goal, "dq1": dq1, "T": float(T)},
            "contract": ct,
            "timing": time_members(stub, q_goal, dq1, float(T), ct["members"])}  # 独立计时，不参与判据


def fmt_mm(seconds: tuple) -> str:
    """(最大, 平均) 秒 → 「平均 0.027 / 最大 0.031 ms」；None 显「—」。"""
    if seconds is None:
        return "—"
    return f"平均 {fmt_ms(seconds[1])} / 最大 {fmt_ms(seconds[0])}"


def member_rows(res: dict) -> list:
    """成员表行：注册名 / 规划器类 / 适用形态 / 规划耗时 / 采样耗时（headless 与 GUI 共用）。"""
    timing = res["timing"]
    return [(m[0], m[1], m[2], *(fmt_mm(t) for t in timing.get(m[0], (None, None))))
            for m in res["contract"]["members"]]


def check_stats(checks: list) -> tuple:
    """断言统计 → (通过数, 分母, 观察行数)：观察行（ok=None）不计分母。"""
    ok_n = sum(1 for rec in checks if rec["ok"] is True)
    total = sum(1 for rec in checks if rec["ok"] is not None)
    return ok_n, total, len(checks) - total


def stats_line(ok_n: int, total: int, n_obs: int) -> str:
    """断言统计汇总句（headless 末行与 GUI 启动打印共用）。"""
    tail = f"，另有 {n_obs} 项观察行不计分母" if n_obs else ""
    return f"断言统计：{ok_n}/{total} 项通过{tail}" + ("" if total else "（无可测成员，记未通过）")


# ============================================================
# headless 形态：纯命令行打表（复用上方检查函数，零 Qt 依赖）
# ============================================================
def _disp_w(text: str) -> int:
    """字符串的终端显示宽度（中文/全角符号计 2 列），列宽自适应用。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)  # 逐字符累计


def _pad(text: str, width: int) -> str:
    """按终端显示宽度左对齐补空格（中文/全角符号计 2 列），使控制台表格列对齐。"""
    return text + " " * max(width - _disp_w(text), 0)    # 宽度不足则补空格


def _print_row(cells, widths) -> None:
    """按列宽打印一行控制台表格（首列缩进 3 格，与分节内容同缩进）。"""
    print(("   " + "".join(_pad(str(c), w) for c, w in zip(cells, widths))).rstrip())  # 去行尾补白


def _section(title: str) -> None:
    """打印大节标题：上下各一条 78 字符 = 分隔线。"""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _verdict(ok: bool) -> str:
    """布尔结论 → 「通过 / 未通过」。"""
    return "通过" if ok else "未通过"


def _split_lines(text: str, width: int) -> list:
    """长文本按终端显示宽度折成若干行（每行 ≤ width 列）：优先在「；，、。：）」之后断开，
    单段仍超宽时按字符硬切。"""
    width = max(width, 4)                                # 宽度下限：至少放得下一个全角字符
    chunks, cur = [], ""
    for ch in text:
        cur += ch
        if ch in "；，、。：）":
            chunks.append(cur)
            cur = ""
    if cur:
        chunks.append(cur)
    lines, cur = [], ""
    for chunk in chunks:
        if cur and _disp_w(cur) + _disp_w(chunk) > width:
            lines.append(cur)
            cur = ""
        while _disp_w(chunk) > width:                    # 单段超宽：按字符硬切
            k = 0
            while k < len(chunk) and _disp_w(chunk[:k + 1]) <= width:
                k += 1
            lines.append(chunk[:max(k, 1)].rstrip())
            chunk = chunk[max(k, 1):]
        cur += chunk
    if cur or not lines:
        lines.append(cur)
    return lines


def _print_wrapped(prefix: str, text: str, width: int = 120) -> None:
    """打印一行可能超宽的文本：首行接在 prefix 之后，折出的续行缩进到 prefix 末列（整行 ≤ width 列）。"""
    for i, line in enumerate(_split_lines(text, width - _disp_w(prefix))):
        print((prefix if not i else " " * _disp_w(prefix)) + line)


TRAJFRAME_FIELDS = (                                     # TrajFrame 九字段表（utils/types.py）
    ("time", "float", "绝对时间戳（Unix 秒）"), ("pose", "Pose", "末端位姿参考（笛卡尔任务）"),
    ("twist", "Twist", "末端速度参考"), ("accel", "Accel", "末端加速度参考"),
    ("wrench", "Wrench", "末端力/力矩参考"), ("q", "ndarray (n,)", "关节位置参考（rad）"),
    ("dq", "ndarray (n,)", "关节速度参考（rad/s）"), ("ddq", "ndarray (n,)", "关节加速度参考（rad/s²）"),
    ("tau", "ndarray (n,)", "前馈力矩参考（N·m）"),
)


def run_headless(arm, model: str) -> int:
    """headless 主流程：跑全部检查并按 ①~③ 分节打印（检查函数与 GUI 完全同源，结论一致）。

    :return: 退出码：全部断言通过 0，任一未过或无可测成员 1。
    """
    t0 = time.perf_counter()
    counter = _WarnCounter()
    home, n = np.asarray(arm.home_arm, dtype=float), arm.n_arm
    res = run_all_checks(model, arm, home, default_goal(home), T_DEMO, counter)
    st, ct = res["setup"], res["contract"]
    checks = ct["checks"]
    dash = "   " + "-" * 75

    _section(f"① 测试环境：traj 域（型号 {model}，离线，无需硬件）")
    solvers = arm.get_traj_solvers()
    print(f"   traj 域已加载规划器（{len(solvers)} 个）：")
    _print_wrapped("      ", "、".join(solvers))
    print(f"   traj 域默认激活：{arm.get_activated_traj_solver()}（cfg 列表首位 = 默认激活）")
    print(f"   REGISTRY 全部注册成员 {len(ct['members'])} 个（全部纳入 ② 通用契约，新注册成员自动进入）：")
    _print_wrapped("      ", "、".join(m[0] for m in ct["members"]))
    for name, _cls, _form, spec in [(m[0], m[1], m[2], m[3]) for m in ct["members"]]:
        if spec is None:
            rec = next(r for r in reversed(checks) if r["name"].startswith(f"{name}："))
            if rec["ok"] is False:                       # 已配置成员：构造失败或形态探测无命中 → 断言失败
                _print_wrapped(f"   [✗] {name} 已配置但构造未成功或形态探测无命中（记断言失败，不跑其余检查）：",
                               rec["detail"])
            else:                                        # 未配置成员：观察行，不计断言分母
                _print_wrapped(f"   [—] {name} 本型号不适用（未配置，观察行不计断言分母）：", rec["detail"])
    print(f"   n_arm = {n}，home_arm（rad）= {fmt_vec(home)}")
    print(f"   软限位 q_min = {fmt_vec(arm.joint_limits_soft_arm.q_min)}")
    print(f"   软限位 q_max = {fmt_vec(arm.joint_limits_soft_arm.q_max)}")
    print(dash)
    print("   1.1 TrajFrame 轨迹帧字段（utils/types.py；九字段均可缺省 None → 显「—」）")
    _print_row(("字段", "类型", "含义"), (8, 14, 32))
    print(dash)
    for row in TRAJFRAME_FIELDS:
        _print_row(row, (8, 14, 32))
    print("   本脚本按目标形态填字段：关节目标形态填 time/q/dq（末帧带终点速度），")
    print("   位姿目标形态填 time/pose（位姿取 fkine(位形)，保证可达）；")
    print("   采样帧按 q/pose 何者非 None 判输出域，两域均 None 视为不合规。")
    print(dash)
    print("   1.2 测试替身 StubArm：向全部被测成员提供确定的规划起点")
    logging.disable(logging.WARNING)                     # 离线读状态必产生「未连接」告警，临时静默
    try:
        real_state = arm.get_state_arm()
    finally:
        logging.disable(logging.NOTSET)
    _print_wrapped("   ", f"未连接硬件时 arm.get_state_arm() = {real_state if real_state is not None else '—'}"
                          "（无快照，规划器取不到实时状态时按规划失败处理：不发布、返回 False）→ 用 StubArm 提供确定起点")
    _print_wrapped("   ", f"起点 q0 = home = {fmt_vec(st['q0'])}，dq0 = {fmt_vec(st['dq0'])}"
                          "（各契约项的规划起点；仅 ⑨ 重复规划前临时对齐到已发布参考，做完复位）")
    _print_wrapped("   ", f"目标 q1 = {fmt_vec(st['q_goal'])}，dq1 = {fmt_vec(st['dq1'])}，T = {st['T']:.1f} s")

    _section(f"② 通用契约：REGISTRY 全成员构造（yaml 条目参数优先）+ 每成员 {len(CONTRACT_ITEMS)} 项契约（面向基类）")
    rows = member_rows(res)
    widths = [max(_disp_w(c) for c in col) + 2 for col in zip(MEMBER_HEADERS, *rows)]  # 列宽 = 最大显示宽度 + 2 格间隔
    _print_row(MEMBER_HEADERS, widths)
    print(dash)
    for row in rows:
        _print_row(row, widths)
    print("   耗时为同条件独立计时（单位 ms，精确到微秒位）：用命中形态目标 plan、sample 各 "
          f"{N_TIME_REPEAT} 次，给出平均与最大；plan 每次新建实例（同一实例重复 plan 会沿用已有轨迹，"
          "测不到真实规划耗时）。仅供参考、不参与判定。")
    print("   通用契约面向基类 TrajPlanner 的成文契约，对全体注册成员同一口径（构造口径同")
    print("   robotics_check.build_instance）；适用目标形态按序试探：单帧关节 → 两帧关节链 →")
    print("   两帧位姿链 → 三帧位姿链 → 单帧位姿，命中 = plan 返 True 且末帧采样显著离开 home；")
    print("   构造未成功或五类形态均未命中时：已配置成员记断言失败、未配置成员记观察行")
    print("   （本型号不适用，不计断言统计分母，其后契约项不再执行）。")
    print_checks(checks)

    _section("③ 分析结论")
    tip = f'arm.set_traj_solver("{solvers[0]}")' if solvers else "arm.set_traj_solver(<注册名>)"  # 不写死注册名
    print(f"   真机切换示例：{tip}")
    print("   3.1 成员 × 契约项结论矩阵（✅/❌ 关键数值；— 观察原因；未执行项显「—」）")
    rows = matrix_rows(ct["matrix"])
    widths = [max(_disp_w(c) for c in col) + 2 for col in zip(MATRIX_HEADERS, *rows)]
    _print_row(MATRIX_HEADERS, widths)
    print(dash)
    for row in rows:
        _print_row(row, widths)
    ok_n, total, n_obs = check_stats(checks)
    all_pass = ok_n == total and total > 0
    print(dash)                                          # 汇总行（与 GUI 矩阵下的断言统计同口径）
    print(f"   汇总：断言统计 {ok_n}/{total} 项通过 → "
          + ("无可测成员，记未通过" if total == 0 else _verdict(all_pass))
          + (f"；观察行 {n_obs} 项（不计分母）" if n_obs else ""))
    print(dash)
    print("   3.2 契约项判据（未通过项的完整原因见 ② 断言明细与下方未通过清单）")
    col = max(_disp_w(h) for h, _ in CONTRACT_ITEMS) + 2
    _print_row(("契约项", "判据"), (col, 4))
    print(dash)
    for head, crit in CONTRACT_ITEMS:
        _print_wrapped(f"   {head}{' ' * (col - _disp_w(head))}", crit)
    print(dash)
    print("   3.3 未通过清单")
    fails = [rec for rec in checks if rec["ok"] is False]
    for rec in fails:
        _print_wrapped("   ❌ 未通过 ", f"{rec['name']}：{rec['detail']}")
    if not fails:
        print("   （无）")
    print(f"   用时 {time.perf_counter() - t0:.2f} s")
    print("-" * 78)
    print(stats_line(ok_n, total, n_obs))
    return 0 if all_pass else 1


# ============================================================
# GUI 形态（仅非 headless 时导入 Qt/meshcat 并定义 GUI 类）
# ============================================================
if not HEADLESS:
    import ast                                           # 构造参数单元格文本 → Python 字面量（literal_eval）
    import inspect                                       # 规划器 __init__ 形参（构造参数表的行来源）
    import joyarm_core.robot_model as robot_model        # 资产包：仅用其包路径定位 URDF
    import meshcat                                       # meshcat 服务器（左栏 3D，失败整体降级）
    import meshcat.geometry as mg                        # 3D 叠加层的几何体与材质（轨迹线、末端点小球）
    import pinocchio as pin                              # 构建 COLLISION/VISUAL 几何模型
    import matplotlib                                    # rcParams：sans-serif 字体表
    import matplotlib.font_manager                       # 中文字体候选：只挑本机已安装的（同 chapt2_workspace 做法）
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # Figure → Qt 部件（qtagg 与 PySide6 同栈）
    from matplotlib.figure import Figure                 # 绘图容器（右侧曲线面板离屏构建，不引 pyplot）
    from matplotlib.ticker import MaxNLocator            # 三维轴刻度稀疏化（默认定位器在短边上会挤成一团）
    from pinocchio.visualize import MeshcatVisualizer    # meshcat 可视化器（与 start_state_viz 同法）
    from PySide6.QtCore import QEvent, QSize, Qt, QTimer, QUrl  # 事件类型/尺寸/常量/回放定时器/URL
    from PySide6.QtWebEngineCore import QWebEnginePage   # 网页页抽象（覆写 JS 控制台回调做静音）
    from PySide6.QtWebEngineWidgets import QWebEngineView    # 内嵌网页视图（显示 meshcat 页）
    from PySide6.QtWidgets import (                      # Qt 部件：窗口/布局/输入框/下拉框/表格/页签
        QApplication, QComboBox, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
        QPushButton, QScrollArea, QSizePolicy, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    )
    from joyarm_core.utils.transforms import quat_to_R   # 四元数 (w,x,y,z) → 旋转矩阵（姿态轴架来源）
    from joyarm_core.utils.types import Pose             # 笛卡尔目标帧的位姿（位置 + 姿态四元数）

    ROW_H = 26                                           # 表格行高（px）
    N_PLOT_SAMPLE = 200                                  # 每次绘图的采样点数
    PLOT_PAD_MIN = 2.0                                   # 采样区间余量的下限（s）
    PLOT_PAD_MAX = 60.0                                  # 采样区间余量的上限（s）
    N_POSE_FRAME = 15                                    # 沿程姿态坐标系的个数
    POSE_FRAME_SCALE = 0.08                              # 坐标系臂长 = 轨迹最大边长 × 此比例
    REPLAY_HZ = 30                                       # 回放频率（Hz）
    REPLAY_HOLD = 0.5                                    # 到点后保持时长（s）
    T_MIN_INPUT = 0.1                                    # 输入的时长 T 范围下限（s）
    T_MAX_INPUT = 60.0                                   # 输入的时长 T 范围上限（s）
    CJK_FONTS = ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei", "PingFang SC")  # 中文字体候选（按优先级）
    installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    matplotlib.rcParams["font.sans-serif"] = [f for f in CJK_FONTS if f in installed] + ["DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False    # 中文字体缺负号字形时用 ASCII 减号

    def _place(p) -> np.ndarray:
        """位置向量 → meshcat 齐次变换矩阵（仅平移、无旋转）。"""
        T = np.eye(4)
        T[:3, 3] = np.asarray(p, dtype=float)
        return T

    # ============================================================
    # 表格助手与采样区间探测
    # ============================================================
    def fit_table_height(table: QTableWidget) -> None:
        """表高精确贴合内容：固定行高，表高 = 表头 + 全部行 + 边框（行数变化后重新调用）。"""
        vh = table.verticalHeader()
        vh.setSectionResizeMode(QHeaderView.Fixed)
        vh.setDefaultSectionSize(ROW_H)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                             + table.rowCount() * ROW_H + table.frameWidth() * 2 + 2)

    def fit_table_width(table: QTableWidget) -> None:
        """各列按填好的内容重算宽度，表的最小宽度设成全部列宽之和（列不被挤窄，放不下由滚动区横滚）。"""
        table.resizeColumnsToContents()
        table.setMinimumWidth(table.horizontalHeader().length() + 2 * table.frameWidth())

    def table_scroll(table: QTableWidget) -> QScrollArea:
        """给列多而宽的表包一层只横向滚动的滚动区（表自带横滚条会占行高，且显示前改列宽后滚动范围不更新）。"""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(table)
        scroll.setFixedHeight(table.height() + table.horizontalScrollBar().sizeHint().height())
        return scroll

    def centered_item(text: str) -> QTableWidgetItem:
        """新建居中对齐的单元格（默认可编辑；只读列由调用方去掉编辑标志）。"""
        item = QTableWidgetItem(text)
        item.setTextAlignment(Qt.AlignCenter)
        return item

    def make_table(headers, n_rows: int, fit_all: bool = False) -> QTableWidget:
        """统一表格配置：隐藏行头、只读、不折行、「—」占位、定高；列宽缺省第 0 列贴合内容、
        其余等分表宽，fit_all 为 True 时各列都贴合内容（契约矩阵用）。"""
        table = QTableWidget(n_rows, len(headers))
        table.setWordWrap(False)
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        header = table.horizontalHeader()
        for c, text in enumerate(headers):
            table.horizontalHeaderItem(c).setToolTip(str(text))
            header.setSectionResizeMode(c, QHeaderView.ResizeToContents if (fit_all or not c)
                                        else QHeaderView.Stretch)
        for r in range(n_rows):
            for c in range(len(headers)):
                table.setItem(r, c, centered_item("—"))
        fit_table_height(table)
        return table

    def sample_segment(planner, t0: float, t_req: float) -> tuple:
        """从规划时刻 t0 起等距采样到轨迹走完 → (绝对时刻数组, 帧列表, 终点下标)。

        不读规划器内部属性，只凭 sample(t) 判断：相邻两帧状态相同即视为该处已静止。区间先取
        [t0, t0+t_req+pad]；末尾仍在变化则 pad 加倍重采（至多 4 轮，不超过 PLOT_PAD_MAX）。
        终点后再多留约一成采样点，用于显示走完后的平台。
        """
        n = N_PLOT_SAMPLE
        pad = float(max(PLOT_PAD_MIN, t_req))
        i_end = n - 1
        for _ in range(4):
            ts = np.linspace(t0, t0 + t_req + pad, n)
            frames = [planner.sample(float(t)) for t in ts]
            moving = [i for i in range(1, n) if state_dev(frames[i], frames[i - 1]) > 1e-12]
            if not moving:                               # 全程静止：轨迹一开始就在终点
                i_end = 0
                break
            i_end = moving[-1]
            if i_end < n - 2 or pad >= PLOT_PAD_MAX:
                break
            pad *= 2.0
        k = max(8, n // 10) if i_end == 0 else min(i_end + 1 + max(8, (i_end + 1) // 10), n)
        return ts[:k], frames[:k], i_end

    # ============================================================
    # 3D 视图、绘图面板与滚动区
    # ============================================================
    class _ContentScroll(QScrollArea):
        """高度随内容走的滚动区（QScrollArea 的 sizeHint 缺省与内容无关，放进竖向布局高度会不对）。"""

        def sizeHint(self) -> QSize:
            """内容在当前视口宽度下的高度（自动换行的标签按实际宽度折行计）。"""
            w = self.widget()
            if w is None:
                return super().sizeHint()
            height = w.heightForWidth(self.viewport().width()) if w.hasHeightForWidth() else w.sizeHint().height()
            return QSize(w.sizeHint().width(), height + 2 * self.frameWidth())

        def eventFilter(self, watched, event) -> bool:
            """内容的布局请求（增删部件、换行数变化）→ 自己的期望高度也变了。"""
            if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
                self.updateGeometry()
            return super().eventFilter(watched, event)

        def resizeEvent(self, event) -> None:
            """视口宽度变了：自动换行的内容高度随之变化。"""
            super().resizeEvent(event)
            self.updateGeometry()

    class _QuietPage(QWebEnginePage):
        """静音网页页：吞掉 meshcat 页面的 JS 控制台消息（STL 加载告警刷屏无行动价值）。"""

        def javaScriptConsoleMessage(self, level, message, line, source) -> None:
            """覆写为空：不转发任何 JS 控制台消息。"""
            pass

    class MeshcatPanel(QWidget):
        """URDF 真实外观的 3D 视图面板（QWebEngineView 内嵌 meshcat）；任一步失败降级为提示 QLabel。"""

        def __init__(self, arm, model: str, parent=None):
            """构建 meshcat 场景并嵌入网页视图；任一步失败降级为文字提示。"""
            super().__init__(parent)
            self._viz = None                             # MeshcatVisualizer（构建成功时持有）
            self._server_proc = None                     # meshcat-server 子进程（收尾终止用）
            self.view = None                             # QWebEngineView（构建成功时持有）
            self._marker_ready = False                   # 末端点小球是否已发布（之后只挪位置，不重建几何体）
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            try:
                urdf_dir = Path(next(iter(robot_model.__path__))) / model / "urdf"  # URDF 所在目录
                urdf = urdf_dir / f"{model}.urdf"
                geom_kw = dict(package_dirs=[str(urdf_dir)])  # mesh 为相对路径，须给包目录
                collision = pin.buildGeomFromUrdf(arm.pin_model, str(urdf), pin.GeometryType.COLLISION, **geom_kw)
                visual = pin.buildGeomFromUrdf(arm.pin_model, str(urdf), pin.GeometryType.VISUAL, **geom_kw)
                viewer = meshcat.Visualizer()            # 拉起 meshcat-server 子进程
                self._server_proc = viewer.window.server_proc  # 立即登记：后续失败也能回收
                viz = MeshcatVisualizer(arm.pin_model, collision, visual)
                viz.initViewer(viewer=viewer)
                viz.loadViewerModel()
                viz.display(np.zeros(arm.n_arm))
                self.view = QWebEngineView(self)
                self.view.setPage(_QuietPage(self.view))
                self.view.load(QUrl(viewer.url()))
                layout.addWidget(self.view)
                self._viz = viz                          # 全部成功才登记
                print(f"   meshcat 3D 视图已就绪（{viewer.url()}）")
            except Exception as e:                       # 构建失败：整体降级，不崩溃
                tip = QLabel("3D 视图不可用（meshcat 场景构建失败），右侧测试功能不受影响。\n"
                             f"原因：{type(e).__name__}: {e}")
                tip.setWordWrap(True)
                tip.setAlignment(Qt.AlignCenter)
                layout.addWidget(tip)
                print(f"   meshcat 3D 视图构建失败，降级为文字提示：{brief(e)}")

        @property
        def available(self) -> bool:
            """3D 视图是否可用（构建成功且未因刷新失败停用）。"""
            return self._viz is not None

        def display(self, q) -> None:
            """刷新机械臂姿态到关节角 q（失败即停用，避免反复报错）。"""
            if self._viz is None:
                return
            try:
                self._viz.display(np.asarray(q, dtype=float))
            except Exception as e:
                self._viz = None
                print(f"   meshcat 姿态刷新失败，3D 视图停用：{brief(e)}")

        def show_path(self, pos, start, end) -> None:
            """叠加显示末端要走的轨迹：半透明实线（与右侧二维图同色）+ 起点（绿）/ 终点（红）小球。"""
            if self._viz is None:
                return
            ok = np.isfinite(np.asarray(pos, dtype=float)).all(axis=1)
            pts = np.asarray(pos, dtype=float)[ok].T     # (3, N)；取不到位姿的点剔除，不跨断点连线
            vis = self._viz.viewer
            try:
                if pts.shape[1] >= 2:
                    vis["traj_path"].set_object(mg.Line(mg.PointsGeometry(position=pts.astype(np.float32)),
                                                        mg.LineBasicMaterial(color=0x1F77B4, opacity=0.55,
                                                                             transparent=True, linewidth=3.0)))
                else:
                    vis["traj_path"].delete()
                for key, p, color in (("traj_start", start, 0x2CA02C), ("traj_end", end, 0xD62728)):
                    if p is None:
                        vis[key].delete()
                        continue
                    vis[key].set_object(mg.Sphere(0.012), mg.MeshLambertMaterial(color=color))
                    vis[key].set_transform(_place(p))
            except Exception as e:
                self._viz = None
                print(f"   meshcat 轨迹叠加失败，3D 视图停用：{brief(e)}")

        def show_marker(self, pos) -> None:
            """移动末端点标记（亮黄小球）到 pos；首次调用时创建小球，之后只挪位置。pos 为 None 时本拍不动。"""
            if self._viz is None or pos is None:
                return
            try:
                node = self._viz.viewer["traj_cur"]
                if not self._marker_ready:
                    node.set_object(mg.Sphere(0.012), mg.MeshLambertMaterial(color=0xFFD400))
                    self._marker_ready = True
                node.set_transform(_place(pos))
            except Exception as e:
                self._viz = None
                print(f"   meshcat 末端点刷新失败，3D 视图停用：{brief(e)}")

        def shutdown(self) -> None:
            """收尾：预约删除网页视图并终止 meshcat-server（幂等）。"""
            if self.view is not None:
                self.view.deleteLater()                  # 由 dispose_window 冲刷执行
                self.view = None
            if self._server_proc is not None:
                try:
                    self._server_proc.terminate()
                    self._server_proc.wait(timeout=2.0)
                except Exception:
                    pass                                 # 收尾尽力而为
                self._server_proc = None

    class TrajPlotPanel(QWidget):
        """规划结果绘图面板，共 7 张图：最上面整幅为三维末端位姿轨迹；下方左侧为关节空间 q / dq / ddq 三图竖排，
        右侧为笛卡尔空间位置 / 线速度 / 角速度三图竖排。每张图都有中文图题与图例。数据到来前为空闲提示态。"""

        JOINT_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b")  # 关节 1~6 固定色
        AXIS_COLORS = ("#d62728", "#2ca02c", "#1f77b4")  # x / y / z 三轴颜色（姿态坐标系与笛卡尔曲线共用）
        # 曲线图：(轴属性名, 序列键, 图题, 纵轴标签, 纵轴单位, 下标组)。前三张关节空间、后三张笛卡尔空间
        CURVES = (("_ax_q", "q", "关节位置", "q", "rad", None), ("_ax_dq", "dq", "关节速度", r"\dot{q}", "rad/s", None),
                  ("_ax_ddq", "ddq", "关节加速度", r"\ddot{q}", "rad/s$^2$", None),
                  ("_ax_p", "pos", "末端位置", "p", "m", "xyz"), ("_ax_v", "vel_x", "末端线速度", "v", "m/s", "xyz"),
                  ("_ax_w", "vel_w", "末端角速度", r"\omega", "rad/s", "xyz"))
        IDLE_TEXT = "点「计算」后绘制：末端位姿轨迹、关节空间 q/dq/ddq、笛卡尔空间位置/线速度/角速度"

        def __init__(self, n_arm: int, parent=None):
            """构建画布：上排整幅三维位姿轨迹，下排左三图关节空间、右三图笛卡尔空间，进入空闲提示态。"""
            super().__init__(parent)
            self._n_arm = int(n_arm)
            self._version = 0                            # set_data 成功重绘的次数（外部据此判断「有没有刷新」）
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self._idle_label = QLabel(self.IDLE_TEXT)    # 空闲提示标签（中文留在 Qt 侧，不进 matplotlib）
            self._idle_label.setAlignment(Qt.AlignCenter)
            self._idle_label.setWordWrap(True)
            layout.addWidget(self._idle_label)
            self._fig = Figure(figsize=(9.0, 10.0), constrained_layout=True)  # constrained 布局兼容 3D 轴
            self._canvas = FigureCanvasQTAgg(self._fig)
            self._canvas.hide()
            layout.addWidget(self._canvas)
            outer = self._fig.add_gridspec(2, 1, height_ratios=(2.6, 3), hspace=0.08)  # 上：三维位姿；下：两列各三图
            upper = outer[0].subgridspec(1, 3, width_ratios=(1, 1.25, 1))  # 三维轴被强制方形：放中间格才能居中
            self._ax_pose = self._fig.add_subplot(upper[0, 1], projection="3d")  # 三维末端位姿轨迹（整幅居中）
            lower = outer[1].subgridspec(3, 2, wspace=0.28, hspace=0.62)  # 左列关节空间、右列笛卡尔空间
            self._ax_q = self._fig.add_subplot(lower[0, 0])  # 关节位置
            self._ax_dq = self._fig.add_subplot(lower[1, 0], sharex=self._ax_q)  # 关节速度
            self._ax_ddq = self._fig.add_subplot(lower[2, 0], sharex=self._ax_q)  # 关节加速度
            self._ax_p = self._fig.add_subplot(lower[0, 1])  # 末端位置
            self._ax_v = self._fig.add_subplot(lower[1, 1], sharex=self._ax_p)  # 末端线速度
            self._ax_w = self._fig.add_subplot(lower[2, 1], sharex=self._ax_p)  # 末端角速度
            self._tau = None                             # 当前曲线的 t−t0 网格（游标定位用）
            self._pos = None                             # 当前曲线的末端位置（三维游标定位用）
            self._cursors = []                           # 游标对象：六条 2D 竖线 + 末位三维移动点
            self.set_idle()

        @property
        def _axes_curves(self) -> tuple:
            """六个曲线轴：关节空间 q / dq / ddq，笛卡尔空间 p / v / ω。"""
            return tuple(getattr(self, attr) for attr, *_ in self.CURVES)

        def set_idle(self) -> None:
            """回到空闲态：清游标引用、隐藏画布、显示提示标签。"""
            self._tau = None
            self._pos = None
            self._cursors = []
            self._canvas.hide()
            self._idle_label.show()

        def set_data(self, tau, series: dict, tau_marks=(), tau_req: float = 0.0, late: bool = False) -> None:
            """按采样结果重绘全部图（每次清轴重建）。

            series 含 pos/Rs/via/vel 与可选 q/dq/ddq（为 None 时该图居中显「—」，NaN 处曲线断开）；
            tau_marks 画各目标到达时刻的竖虚线，late 为 True 时另画请求时刻灰虚线。
            """
            self._idle_label.hide()
            self._canvas.show()
            self._draw_pose(series["pos"], series["Rs"], series["via"])
            vel = series["vel"]
            data = dict(series, vel_x=vel[:, :3], vel_w=vel[:, 3:])
            for k, (attr, key, title, sym, unit, sub) in enumerate(self.CURVES):
                ax = getattr(self, attr)
                ax.clear()
                ax.set_title(title, fontsize=10, pad=16)  # 图题上方留一行给图例
                ax.set_ylabel(f"${sym}$ ({unit})")
                if k % 3 == 2:                           # 同列三图共享时间轴：只在最底下一张标 x 轴
                    ax.set_xlabel(r"$t - t_0$ (s)")
                arr = data[key]
                if arr is None:                          # 采样帧不含该域：该图居中显占位
                    ax.text(0.5, 0.5, "—", ha="center", va="center", transform=ax.transAxes, fontsize=14)
                    continue
                colors = self.AXIS_COLORS if sub else self.JOINT_COLORS
                for j in range(arr.shape[1]):            # 关节组的下标取关节序号，笛卡尔组取 x / y / z
                    tag = sub[j] if sub else str(j + 1)
                    ax.plot(tau, arr[:, j], lw=1.2, color=colors[j % len(colors)], label=f"${sym}_{{{tag}}}$")
                ax.grid(alpha=0.3)
                ax.legend(fontsize=7, ncol=arr.shape[1], loc="lower left", bbox_to_anchor=(0.0, 1.0),
                          borderaxespad=0.15, columnspacing=0.8, handlelength=1.2, frameon=False)  # 图例放图题上方一行
            curves = self._axes_curves
            for t in tau_marks:                          # 各目标帧到达时刻：竖虚线
                for ax in curves:
                    ax.axvline(float(t), color="#ff7f0e", ls="--", lw=0.9)
            if late:                                     # 实际终点晚于请求时刻：灰色虚线标出请求时刻
                for ax in curves:
                    ax.axvline(float(tau_req), color="0.45", ls="--", lw=1.3)
            self._cursors = [ax.axvline(float(tau[0]), color="k", lw=1.1, alpha=0.75) for ax in curves]
            p0 = series["pos"][0]
            self._cursors.append(self._ax_pose.plot([p0[0]], [p0[1]], [p0[2]], "o", color="k", ms=6, zorder=5)[0])
            self._tau = np.asarray(tau, dtype=float)
            self._pos = np.asarray(series["pos"], dtype=float)
            self._canvas.draw_idle()
            self._version += 1

        def _draw_pose(self, pos, Rs, pos_via) -> None:
            """绘三维组：位置曲线 + 起终点标记 + 路点星标 + 沿弧长等距的 RGB 姿态坐标系。"""
            ax = self._ax_pose
            ax.clear()
            ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], "-", color="#1f77b4", lw=1.6, label="末端位置轨迹")
            ok = np.isfinite(pos).all(axis=1)            # 位姿取不到的采样点为 NaN：曲线在此断开
            idx = np.flatnonzero(ok)
            if idx.size:                                 # 起点绿点、终点红点只标在取到位姿的点上
                ax.scatter(*pos[idx[0]], color="#2ca02c", s=30, depthshade=False, label="起点")
                ax.scatter(*pos[idx[-1]], color="#d62728", s=30, depthshade=False, label="终点")
            via = pos_via[np.isfinite(pos_via).all(axis=1)]
            if len(via):                                 # 路点星标：各路点到达时刻轨迹所在的位置
                ax.scatter(via[:, 0], via[:, 1], via[:, 2], color="#ff7f0e", marker="*", s=60, depthshade=False,
                           label="路点", zorder=4)
            arc = np.linalg.norm(np.diff(pos, axis=0), axis=1)  # 相邻两点弧长；跨断点的段不计
            arc[~(ok[:-1] & ok[1:])] = 0.0
            dist = np.concatenate(([0.0], np.cumsum(arc)))
            pick = np.unique(np.searchsorted(dist, np.linspace(0.0, dist[-1], N_POSE_FRAME)))  # 沿弧长等距
            center = pos[idx].mean(axis=0) if idx.size else np.zeros(3)
            half = np.maximum(np.ptp(pos[idx], axis=0) / 2.0, 0.008) if idx.size else np.full(3, 0.03)
            L = max(float(half.max()) * 2.0, 0.02) * POSE_FRAME_SCALE  # 坐标系臂长随轨迹尺度自适应
            for k, i in enumerate(pick):
                if not (ok[i] and np.isfinite(Rs[i]).all()):
                    continue
                p, R = pos[i], Rs[i]
                for c, colr, lbl in zip((0, 1, 2), self.AXIS_COLORS, ("末端坐标系 $x$", "末端坐标系 $y$", "末端坐标系 $z$")):
                    tip = p + L * R[:, c]                # 坐标系第 c 轴端点：p + L·R[:,c]
                    ax.plot([p[0], tip[0]], [p[1], tip[1]], [p[2], tip[2]], color=colr, lw=1.1,
                            label=lbl if k == 0 else None)  # 坐标系图例只在首个标一次
            ax.set_xlabel("$x$ (m)")
            ax.set_ylabel("$y$ (m)")
            ax.set_zlabel("$z$ (m)")
            lo, hi = center - half * 1.16, center + half * 1.16  # 上下各留约一成余量
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_zlim(lo[2], hi[2])
            ax.set_box_aspect(hi - lo)                   # 盒比例按各轴跨度：几何不变形
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):  # 刻度稀疏 + 小字号：三维轴边短，默认刻度会挤成一团
                axis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelsize=7)
            ax.view_init(elev=22, azim=-60)              # 略俯视：三条边都看得清，姿态坐标系不被遮挡
            ax.set_title("末端位姿轨迹", fontsize=10, pad=2)
            ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(-0.12, 1.0), frameon=False)  # 图例放盒左侧空白处

        def set_cursor(self, tau: float) -> None:
            """把游标推进到 t−t0 = tau（六条竖线 + 三维轨迹上的移动点；钳位到曲线范围，空闲态忽略）。"""
            if self._tau is None:
                return
            t = float(np.clip(tau, self._tau[0], self._tau[-1]))
            for ln in self._cursors[:-1]:                # 末位是三维移动点，其余是 2D 竖线
                ln.set_xdata([t])
            i = min(max(int(np.searchsorted(self._tau, t, side="right")) - 1, 0), len(self._pos) - 1)
            if np.isfinite(self._pos[i]).all():          # 该点位于断开处：三维移动点留在上一有效位置
                self._cursors[-1].set_data([self._pos[i, 0]], [self._pos[i, 1]])
                self._cursors[-1].set_3d_properties([self._pos[i, 2]])
            self._canvas.draw_idle()

    # ============================================================
    # 主窗口：左 3D 视图 + 输入区，右「规划结果」/「通用契约结论」
    # ============================================================
    class TrajTestWindow(QMainWindow):
        """traj 交互测试主窗口：左栏 3D 视图 + 三个输入区 +「计算」行，右栏「规划结果」与「通用契约结论」两页。"""

        JOINT_COLS = ("到达时刻 T (s)", "q (rad)", "dq (rad/s，可空)", "ddq (rad/s²，可空)")
        POSE_COLS = ("到达时刻 T (s)", "位置 x,y,z (m)", "姿态四元数 w,x,y,z")
        RED_STYLE = "color: #dc2626;"                    # 提示行的红字配色

        def __init__(self, arm, model: str):
            """构建窗口：启动时跑一次通用契约填结论页，再按默认目标计算并回放一次。"""
            super().__init__()
            self._arm = arm
            self._model = model
            self._home = np.asarray(arm.home_arm, dtype=float)  # 当前状态与默认目标的基准位形
            self._n = len(self._home)
            self._stub = StubArm(self._home, arm)        # GUI 自用替身（不与契约检查共用），状态由输入区写入
            self._counter = _WarnCounter()               # 告警计数器：「计算」时用来捕获 plan 的告警
            self._specs = yaml_traj_specs(model)         # 注册名 → yaml 构造参数
            self._param_repr = {}                        # {形参名: (载入时的单元格文本, 原值)}
            n_txt = f"逗号分隔的 {self._n} 个数"
            self._col_tips = {                           # 帧表各列表头的悬浮说明（按列名取）
                "到达时刻 T (s)": f"到达时刻偏移 T（s）：time = 点「计算」的时刻 + T，取值 "
                                 f"[{T_MIN_INPUT:g}, {T_MAX_INPUT:g}]；多行时须严格递增",
                "q (rad)": n_txt,
                "dq (rad/s，可空)": f"{n_txt}；留空 = 不写入",
                "ddq (rad/s²，可空)": f"{n_txt}；留空 = 不写入",
                "位置 x,y,z (m)": "逗号分隔的 3 个数",
                "姿态四元数 w,x,y,z": "逗号分隔的 4 个数",
            }
            self._replay_planner = None                  # 回放用规划器实例（每次「计算」新建）
            self._replay_t0 = 0.0                        # 本段规划时刻 t0（Unix 秒）
            self._replay_tend = 0.0                      # 本段实际终点时刻（Unix 秒）
            self._replay_timer = QTimer(self)            # 回放定时器（按 REPLAY_HZ 逐拍采样）
            self._replay_timer.setInterval(int(round(1000 / REPLAY_HZ)))
            self._replay_timer.timeout.connect(self._on_replay_tick)
            self.setWindowTitle(f"traj 轨迹规划交互测试（{model}）")
            self.resize(1500, 920)
            print("=" * 78)
            print(f"traj 轨迹规划交互测试：型号 {model}（离线，无需硬件）")
            print(f"   traj 域已加载：{arm.get_traj_solvers()}，默认激活：{arm.get_activated_traj_solver()}")
            print(f"   n_arm={arm.n_arm}，home_arm={fmt_vec(self._home)}；REGISTRY 全成员直接实例化 + StubArm")
            t_start = time.perf_counter()
            self._res = run_all_checks(model, arm, self._home, default_goal(self._home), T_DEMO, self._counter)
            checks = self._res["contract"]["checks"]     # 只在启动时跑这一次，结论页据此填写、此后不再更新
            print_checks(checks)                         # 按规划器分组，组内带真实序号 ①~⑩
            ok_n, total, n_obs = check_stats(checks)
            print(f"   启动检查完成：{stats_line(ok_n, total, n_obs)}"
                  + f"，用时 {time.perf_counter() - t_start:.3f} s")
            self._build_ui()
            self._fill_conclusion_tables()
            self._on_compute()                           # 启动即按默认目标演示一次规划并回放

        # ---------------- UI 构建 ----------------
        def _build_ui(self) -> None:
            """搭建界面（左右两栏约 4:6）：左 = 3D 视图 + 回放状态 + 滚动的输入区；右 = 两个页签。"""
            central = QWidget()
            self.setCentralWidget(central)
            h = QHBoxLayout(central)
            left = QWidget()                             # 左栏：上 3D 视图，下输入区
            lv = QVBoxLayout(left)
            self.meshcat_panel = MeshcatPanel(self._arm, self._model, self)
            self.meshcat_panel.setMinimumHeight(340)
            lv.addWidget(self.meshcat_panel, 1)          # 余下的高度都给 3D 视图
            self.replay_label = QLabel("3D 回放：—")        # 回放状态行（随定时器刷新）
            lv.addWidget(self.replay_label)
            inputs = QWidget()
            iv = QVBoxLayout(inputs)
            iv.addWidget(self._build_planner_group())
            iv.addWidget(self._build_state_group())
            iv.addWidget(self._build_target_group())
            iv.addWidget(self._build_compute_box())
            iv.addStretch(1)
            scroll = _ContentScroll()                    # 输入区要多少高度给多少，放不下时在其中滚动
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
            scroll.setWidget(inputs)
            lv.addWidget(scroll)
            h.addWidget(left, 4)
            tabs = QTabWidget()                          # 右栏：两个页签
            self.plot_panel = TrajPlotPanel(self._n)
            tabs.addTab(self.plot_panel, "规划结果")
            tabs.addTab(self._build_conclusion_page(), "通用契约结论")
            h.addWidget(tabs, 6)
            self._on_planner_changed()                   # 下拉框缺省选中第一项：刷新说明行、参数表与默认目标

        @staticmethod
        def _wrap(title: str, widget: QWidget) -> QGroupBox:
            """把部件装入带标题的 QGroupBox。"""
            box = QGroupBox(title)
            QVBoxLayout(box).addWidget(widget)
            return box

        def _build_planner_group(self) -> QGroupBox:
            """输入区 1「规划器选择」：下拉 + 说明行 + 构造参数表（值列可编辑，无构造参数时表隐藏）。"""
            box = QGroupBox("规划器选择")
            v = QVBoxLayout(box)
            row = QHBoxLayout()
            row.addWidget(QLabel("规划器:"))
            self.planner_box = QComboBox()
            for name in sorted(REGISTRY):                # 纯字典序：全体注册成员一视同仁（新注册自动入列）
                self.planner_box.addItem(name)
            self.planner_box.currentIndexChanged.connect(self._on_planner_changed)  # 填完选项再连：构造期不触发
            row.addWidget(self.planner_box, 1)
            v.addLayout(row)
            self.planner_info = QLabel("")
            self.planner_info.setWordWrap(True)
            v.addWidget(self.planner_info)
            self.param_table = QTableWidget(0, 2)
            self.param_table.setWordWrap(False)          # 行高固定：长文本省略显示，不折行
            self.param_table.setHorizontalHeaderLabels(("参数", "值"))
            self.param_table.verticalHeader().setVisible(False)
            self.param_table.setEditTriggers(QTableWidget.AllEditTriggers)
            header = self.param_table.horizontalHeader()
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
            header.setSectionResizeMode(1, QHeaderView.Stretch)
            v.addWidget(self.param_table)
            return box

        def _build_state_group(self) -> QGroupBox:
            """输入区 2「当前状态」：q / dq / ddq 三项并排（默认 home 位形、速度与加速度全 0）+「重置」。"""
            box = QGroupBox("当前状态（规划起点）")
            row = QHBoxLayout(box)
            zeros = np.zeros(self._n)
            edits = (QLineEdit(self._fmt(self._home)), QLineEdit(self._fmt(zeros)), QLineEdit(self._fmt(zeros)))
            self.state_q_edit, self.state_dq_edit, self.state_ddq_edit = edits
            labels = ("q (rad)", "dq (rad/s)", "ddq (rad/s²)")
            tips = (f"逗号分隔，个数须等于关节数（本型号 {self._n} 个）；非法输入红字提示且不刷新",
                    "逗号分隔，个数同 q；留空按 0 处理", "逗号分隔，个数同 q；留空按 0 处理")
            for label, edit, tip in zip(labels, edits, tips):  # 标签在输入框上方，三项并排
                col = QVBoxLayout()
                col.addWidget(QLabel(label))
                edit.setToolTip(tip)
                col.addWidget(edit)
                row.addLayout(col, 1)
            self.reset_state_btn = QPushButton("重置")
            self.reset_state_btn.setToolTip("当前状态恢复默认：home 位形，速度与加速度全 0")
            self.reset_state_btn.clicked.connect(self._reset_state)
            row.addWidget(self.reset_state_btn, 0, Qt.AlignBottom)
            return box

        def _build_target_group(self) -> QGroupBox:
            """输入区 3「目标帧」：类型下拉 + 帧的增删 / 载入默认目标 + 帧表（一行一帧，列随类型切换）。"""
            box = QGroupBox("目标帧")
            v = QVBoxLayout(box)
            row = QHBoxLayout()
            row.addWidget(QLabel("目标类型:"))
            self.target_type_box = QComboBox()
            self.target_type_box.addItems(("关节目标", "笛卡尔目标"))  # 下标 0 = 关节，1 = 笛卡尔
            row.addWidget(self.target_type_box)
            self.add_frame_btn = QPushButton("添加帧")
            self.del_frame_btn = QPushButton("删除末帧")
            self.default_target_btn = QPushButton("载入默认目标")
            self.add_frame_btn.setToolTip("复制末行，到达时刻顺延一个间隔")
            self.del_frame_btn.setToolTip("删除末帧（至少保留 1 行）")
            self.default_target_btn.setToolTip("按当前类型与帧数生成默认目标：终点位形由 home 逐关节加一小段偏移得到，"
                                               f"途经位形在 home 与终点之间线性内插，到达时刻在 (0, {T_DEMO:g} s] 等分")
            for btn in (self.add_frame_btn, self.del_frame_btn, self.default_target_btn):
                row.addWidget(btn)
            v.addLayout(row)
            self.frame_table = QTableWidget(0, len(self.JOINT_COLS))
            self.frame_table.setWordWrap(False)          # 行高固定：长文本省略显示（全文见悬浮提示），不折行
            self.frame_table.setEditTriggers(QTableWidget.AllEditTriggers)
            self._fill_frame_table(self._default_rows(False, 1))
            self.add_frame_btn.clicked.connect(self._add_frame)
            self.del_frame_btn.clicked.connect(self._del_frame)
            self.default_target_btn.clicked.connect(self._load_default_target)
            self.target_type_box.currentIndexChanged.connect(self._load_default_target)
            v.addWidget(self.frame_table)
            return box

        def _build_compute_box(self) -> QWidget:
            """「计算」行：提示行（占满余宽、自动换行）+「计算」按钮。"""
            box = QWidget()
            v = QVBoxLayout(box)
            v.setContentsMargins(0, 0, 0, 0)
            row = QHBoxLayout()
            self.hint = QLabel("启动检查中……")
            self.hint.setWordWrap(True)
            row.addWidget(self.hint, 1)
            self.calc_btn = QPushButton("计算")
            self.calc_btn.clicked.connect(self._on_compute)
            row.addWidget(self.calc_btn)
            v.addLayout(row)
            return box

        def _build_conclusion_page(self) -> QScrollArea:
            """右栏页签 2「通用契约结论」：成员表 + 契约矩阵 + 矩阵下一行断言统计（启动检查结果，只填一次），
            整页可滚动。"""
            ct = self._res["contract"]
            page = QWidget()
            v = QVBoxLayout(page)
            self.member_table = make_table(MEMBER_HEADERS, len(ct["members"]))
            v.addWidget(self._wrap("成员表（REGISTRY 全量：适用形态与计算耗时）", self.member_table))
            self.matrix_table = make_table(MATRIX_HEADERS, len(ct["matrix"]), fit_all=True)
            title = f"契约矩阵（成员 × {len(CONTRACT_ITEMS)} 项）"
            v.addWidget(self._wrap(title, table_scroll(self.matrix_table)))
            self.summary_label = QLabel("")              # 断言统计：矩阵下一行，不拆进单元格
            font = self.summary_label.font()
            font.setBold(True)
            self.summary_label.setFont(font)
            v.addWidget(self.summary_label)
            v.addStretch(1)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidget(page)
            return scroll

        # ---------------- 结论页填充（仅启动一次，不随「计算」变化） ----------------
        def _fill_conclusion_tables(self) -> None:
            """填结论页：成员表逐成员、契约矩阵逐项、矩阵下一行断言统计，此后不重填。"""
            ct = self._res["contract"]
            for r, cells in enumerate(member_rows(self._res)):
                for c, text in enumerate(cells):
                    self._set_cell(self.member_table, r, c, text)
            for r, cells in enumerate(matrix_rows(ct["matrix"])):
                for c, text in enumerate(cells):
                    self._set_cell(self.matrix_table, r, c, text)
            fit_table_width(self.matrix_table)
            ok_n, total, n_obs = check_stats(ct["checks"])
            verdict = "无可测成员" if total == 0 else ("全部通过" if ok_n == total else "存在未通过项")
            self.summary_label.setText(stats_line(ok_n, total, n_obs).replace("断言统计：", f"断言统计（{verdict}）："))

        @staticmethod
        def _set_cell(table: QTableWidget, row: int, col: int, text: str) -> None:
            """写单元格文本，悬浮提示同文本（长文本被列宽截断时可查看全文）。"""
            item = table.item(row, col)
            item.setText(text)
            item.setToolTip(text)

        @staticmethod
        def _fmt(vec) -> str:
            """向量 → 逗号分隔文本（输入框与帧表单元格的写法）。"""
            return ", ".join(f"{float(x):.6g}" for x in vec)

        # ---------------- 输入区 1：规划器选择 ----------------
        def _on_planner_changed(self) -> None:
            """换规划器：刷新说明行与构造参数表；适用形态与当前「类型 + 帧数」不一致时切换类型并载入默认目标。"""
            name = self.planner_box.currentText()
            cls = REGISTRY[name]
            checks = self._res["contract"]["checks"]
            member = next((m for m in self._res["contract"]["members"] if m[0] == name), None)
            spec = member[3] if member else None         # (目标域, 帧数)；未探测到适用形态为 None
            n_param = self._fill_param_table(name, cls)
            probed = any(r["name"].startswith(f"{name}：适用目标形态探测") for r in checks)
            if not member or (spec is None and probed):
                form = "未探测到适用形态"
            elif spec is not None:                       # 命中：写成与「目标类型」下拉一致的说法
                form = f"{'笛卡尔目标' if spec[0] == 'pose' else '关节目标'}（{member[2]}）"
            else:                                        # 构造未成功、没做形态探测：取成员记录里的原因
                form = member[2]
            how = next((r["key"] for r in checks if r["name"].startswith(f"{name}：构造成功")), "缺省无参")
            info = [member[1] if member else getattr(cls, "__name__", name), how, form]
            self.planner_info.setText(" · ".join(info + (["无构造参数"] if not n_param else [])))
            if spec is None:
                return                                   # 未探测到适用形态：保留用户已填内容
            is_pose = spec[0] == "pose"
            if is_pose == self._is_pose() and spec[1] == self.frame_table.rowCount():
                return                                   # 类型与帧数一致：保留用户已填内容
            self.target_type_box.blockSignals(True)      # 切类型只改下拉；帧表由下一行按适用形态重填
            self.target_type_box.setCurrentIndex(int(is_pose))
            self.target_type_box.blockSignals(False)
            self._fill_frame_table(self._default_rows(is_pose, spec[1]))

        def _fill_param_table(self, name: str, cls) -> int:
            """按 cls.__init__ 形参重建构造参数表，返回形参个数（0 时隐藏；留空 = 不传）。"""
            spec = self._specs.get(name, {})
            try:
                params = list(inspect.signature(cls.__init__).parameters.values())
            except (TypeError, ValueError):              # 取不到签名（如注册的是工厂函数）：按无构造参数处理
                params = []
            rows = []
            for p in params:
                if p.name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                    continue
                value = spec.get(p.name, p.default)
                rows.append((p.name, None if value is p.empty else value))
            table = self.param_table
            table.setRowCount(0)
            table.setRowCount(len(rows))
            self._param_repr = {}                        # {形参名: (单元格文本, 原值)}：文本未改动时直接用原值
            for r, (pname, value) in enumerate(rows):
                cell = centered_item(pname)
                cell.setFlags(cell.flags() & ~Qt.ItemIsEditable)
                table.setItem(r, 0, cell)
                text = "" if value is None else repr(value)
                cell = centered_item(text)
                cell.setToolTip("Python 字面量，如 [0.8, 0.8] 或 1.5；留空 = 不传")
                table.setItem(r, 1, cell)
                if value is not None:
                    self._param_repr[pname] = (text, value)
            table.setVisible(bool(rows))
            if rows:
                fit_table_height(table)
            return len(rows)

        def _read_params(self) -> tuple:
            """构造参数表 → ({形参名: 值}, 错误说明)：空单元格 = 不传；文本未改动时用原值，否则按 Python 字面量解析。"""
            params, errs = {}, []
            for r in range(self.param_table.rowCount()):
                pname = self.param_table.item(r, 0).text()
                text = self.param_table.item(r, 1).text().strip()
                if not text:
                    continue
                orig = self._param_repr.get(pname)
                if orig and orig[0] == text:
                    params[pname] = orig[1]
                    continue
                try:
                    params[pname] = ast.literal_eval(text)
                except (ValueError, SyntaxError, TypeError):
                    errs.append(f"构造参数 {pname} 的值无法解析（须为 Python 字面量，如 [0.8, 0.8] 或 1.5）")
            return params, "；".join(errs)

        # ---------------- 输入区 2：当前状态 ----------------
        def _reset_state(self) -> None:
            """「重置」：当前状态恢复默认（home 位形、速度与加速度全 0）。"""
            self.state_q_edit.setText(self._fmt(self._home))
            zeros = self._fmt(np.zeros(self._n))
            self.state_dq_edit.setText(zeros)
            self.state_ddq_edit.setText(zeros)

        def _read_state_inputs(self) -> tuple:
            """当前状态区 → ((q, dq, ddq), 错误说明)；dq 留空按零速处理，ddq 留空 = 不写入。"""
            q, err_q = self._parse_vec(self.state_q_edit.text(), self._n, "当前状态 q")
            dq, err_dq = self._parse_opt_vec(self.state_dq_edit.text(), "当前状态 dq")
            ddq, err_ddq = self._parse_opt_vec(self.state_ddq_edit.text(), "当前状态 ddq")
            if dq is None and not err_dq:                # dq 留空：按零速处理（替身状态须带 dq）
                dq = np.zeros(self._n)
            return (q, dq, ddq), "；".join(e for e in (err_q, err_dq, err_ddq) if e)

        # ---------------- 输入区 3：目标帧 ----------------
        def _is_pose(self) -> bool:
            """当前目标类型是否为笛卡尔目标。"""
            return self.target_type_box.currentIndex() == 1

        def _default_rows(self, is_pose: bool, n_frames: int) -> list:
            """默认目标的帧表行：终点位形取 default_goal(home)，途经位形在 home 与终点之间线性内插，到达时刻
            在 (0, T_DEMO] 等分；笛卡尔目标的位姿 = solve_fkine(位形)。"""
            goal = default_goal(self._home)
            rows = []
            for i in range(1, n_frames + 1):
                q_i = self._home + (goal - self._home) * (i / n_frames)
                T = f"{T_DEMO * i / n_frames:.6g}"
                if is_pose:
                    pose = self._arm.solve_fkine(q_i)
                    rows.append((T, self._fmt(pose.position), self._fmt(pose.orientation)))
                else:
                    rows.append((T, self._fmt(q_i), "", ""))
            return rows

        def _fill_frame_table(self, rows: list) -> None:
            """按当前目标类型设帧表的列并填入各行（rows 的每个元素 = 一帧各列的文本），表高贴合行数。"""
            headers = self.POSE_COLS if self._is_pose() else self.JOINT_COLS
            table = self.frame_table
            table.setColumnCount(len(headers))
            table.setHorizontalHeaderLabels(headers)
            table.setRowCount(len(rows))
            header = table.horizontalHeader()
            for c, text in enumerate(headers):
                table.horizontalHeaderItem(c).setToolTip(self._col_tips[text])
                header.setSectionResizeMode(c, QHeaderView.Stretch if c else QHeaderView.ResizeToContents)
            if not self._is_pose():                      # 关节目标：dq / ddq 两列通常留空，固定为窄列，余下宽度给 q
                for c in (2, 3):
                    header.setSectionResizeMode(c, QHeaderView.Interactive)
                    header.resizeSection(c, 110)
            for r, cells in enumerate(rows):
                self._set_row(r, cells)
            fit_table_height(table)

        def _set_row(self, r: int, cells) -> None:
            """把一帧的各列文本写进帧表第 r 行（文本同时作悬浮提示，内容比列宽长时可看全文）。"""
            for c, text in enumerate(cells):
                item = centered_item(text)
                item.setToolTip(text)
                self.frame_table.setItem(r, c, item)

        def _load_default_target(self) -> None:
            """「载入默认目标」（手动切类型时也走这里）：按当前类型与当前帧数生成。"""
            self._fill_frame_table(self._default_rows(self._is_pose(), self.frame_table.rowCount()))

        def _add_frame(self) -> None:
            """「添加帧」：复制末行，到达时刻顺延一个间隔（多帧时沿用最后两帧的间隔，单帧时等于末帧的 T）。
            顺延后会超过 T_MAX_INPUT 时不添加，红字说明原因（不塞进一个必非法的值）。"""
            table = self.frame_table
            r = table.rowCount() - 1
            cells = [self._cell_text(r, c) for c in range(table.columnCount())]
            try:
                last = float(cells[0])
                prev = float(self._cell_text(r - 1, 0)) if r >= 1 else last
            except ValueError:                           # 末行 T 还不是数：新行从演示时长起步
                last, prev = 0.0, -T_DEMO
            step = last - prev if last > prev else max(last, T_MIN_INPUT)
            new_T = last + step
            if new_T > T_MAX_INPUT:                      # 再顺延就越界：不添加，说明原因
                self._show_hint(f"无法添加帧：末帧 T = {last:g} s 再顺延 {step:g} s 会超过上限 {T_MAX_INPUT:g} s，"
                                f"请先把末帧的 T 改小（多行时 T 须严格递增）", bad=True)
                return
            cells[0] = f"{new_T:.6g}"
            table.insertRow(r + 1)
            self._set_row(r + 1, cells)
            fit_table_height(table)

        def _del_frame(self) -> None:
            """「删除末帧」：至少保留 1 行。"""
            if self.frame_table.rowCount() > 1:
                self.frame_table.setRowCount(self.frame_table.rowCount() - 1)
                fit_table_height(self.frame_table)

        def _cell_text(self, row: int, col: int) -> str:
            """读帧表单元格文本（空单元格返回空串）。"""
            item = self.frame_table.item(row, col)
            return item.text() if item is not None else ""

        @staticmethod
        def _parse_vec(text: str, size: int, what: str) -> tuple:
            """文本 → (向量, 错误说明)：逗号或空格分隔（可带方括号与中文逗号）；合法要求个数 = size 且全为有限数。"""
            parts = text.strip().strip("[]").replace("，", " ").replace(",", " ").split()
            try:
                vals = [float(s) for s in parts]
            except ValueError:
                return None, f"{what}：存在无法识别为数字的内容"
            if not vals:
                return None, f"{what}：不能为空"
            if len(vals) != size:
                return None, f"{what}：个数须为 {size}，实际 {len(vals)}"
            vec = np.asarray(vals, dtype=float)
            if not np.isfinite(vec).all():
                return None, f"{what}：含非有限数值（NaN/inf）"
            return vec, ""

        def _parse_opt_vec(self, text: str, what: str) -> tuple:
            """可选向量 → (向量, 错误说明)：留空 = (None, "")，即不写入该域。"""
            if not text.strip():
                return None, ""
            return self._parse_vec(text, self._n, what)

        @staticmethod
        def _parse_T(text: str, k: int, prev) -> tuple:
            """第 k 帧的到达时刻偏移 T → (T, 错误说明)：须为 [T_MIN_INPUT, T_MAX_INPUT] 内的数，且大于上一帧。"""
            try:
                T = float(text.strip())
            except ValueError:
                return None, f"第 {k} 帧的 T 无法识别为数字"
            if not np.isfinite(T) or not T_MIN_INPUT <= T <= T_MAX_INPUT:
                return None, f"第 {k} 帧的 T 须在 [{T_MIN_INPUT:g}, {T_MAX_INPUT:g}] s 内，实际 {T:g}"
            if prev is not None and T <= prev:
                return None, f"第 {k} 帧的 T 须大于上一帧（{prev:g} s），实际 {T:g}"
            return T, ""

        def _read_frame_rows(self) -> tuple:
            """读取目标帧表 → ([(T, 帧)], 错误说明)；帧的 time 留给「计算」按 t0 + T 补上。"""
            is_pose = self._is_pose()
            rows, errs = [], []
            for r in range(self.frame_table.rowCount()):
                k = r + 1
                T, err = self._parse_T(self._cell_text(r, 0), k, rows[-1][0] if rows else None)
                if err:
                    errs.append(err)
                if is_pose:
                    pos, e1 = self._parse_vec(self._cell_text(r, 1), 3, f"第 {k} 帧位置")
                    ori, e2 = self._parse_vec(self._cell_text(r, 2), 4, f"第 {k} 帧姿态四元数")
                    errs += [e for e in (e1, e2) if e]
                    fr = None if (e1 or e2) else TrajFrame(pose=Pose(position=pos, orientation=ori))
                else:
                    q, e1 = self._parse_vec(self._cell_text(r, 1), self._n, f"第 {k} 帧 q")
                    dq, e2 = self._parse_opt_vec(self._cell_text(r, 2), f"第 {k} 帧 dq")
                    ddq, e3 = self._parse_opt_vec(self._cell_text(r, 3), f"第 {k} 帧 ddq")
                    errs += [e for e in (e1, e2, e3) if e]
                    fr = None if (e1 or e2 or e3) else TrajFrame(q=q, dq=dq, ddq=ddq)
                rows.append((T, fr))
            return rows, "；".join(errs)

        # ---------------- 「计算」：解析输入 → 构造规划器 → 规划 → 采样 → 重绘 + 回放 ----------------
        def _show_hint(self, text: str, bad: bool = False) -> None:
            """写提示行；bad 为 True（输入非法，或构造 / 规划 / 采样抛错）时红字。"""
            self.hint.setStyleSheet(self.RED_STYLE if bad else "")
            self.hint.setText(text)

        def _on_compute(self) -> None:
            """「计算」：任一输入非法 → 红字提示、不刷新；否则构造规划器、写替身状态、规划、采样并重绘回放。"""
            params, err_params = self._read_params()
            state, err_state = self._read_state_inputs()
            rows, err_rows = self._read_frame_rows()
            err = "；".join(e for e in (err_params, err_state, err_rows) if e)
            if err:
                self._show_hint(f"输入非法：{err}（曲线与 3D 视图均不刷新）", bad=True)
                return
            name = self.planner_box.currentText()
            try:
                planner = REGISTRY[name](**params)       # 按参数表构造（已填入 yaml 条目参数或形参缺省值）
            except Exception as e:
                self._show_hint(f"构造 {name} 抛 {type(e).__name__}：{brief(e)}（曲线与 3D 视图均不刷新）", bad=True)
                return
            self._stub.set_state(*state)                 # 写替身状态 = 规划起点

            def target_at(t_plan):                       # 以规划时刻 t_plan 生成目标：各帧 time = t_plan + T
                for T, fr in rows:
                    fr.time = t_plan + T
                return rows[0][1] if len(rows) == 1 else [fr for _T, fr in rows]  # 单帧 → 帧，多帧 → 帧列表

            self._replay_timer.stop()                    # 重新规划：上一段的回放先停
            self.replay_label.setText("3D 回放：已停止")
            try:                                         # 耗时：新建实例重复 plan / sample 各 N_TIME_REPEAT 次
                t_plan, t_sample = time_plan_sample(lambda: REGISTRY[name](**params), self._stub, target_at,
                                                    time.time(), rows[-1][0], reset_state=state)
            except Exception as e:
                self._show_hint(f"计时抛 {type(e).__name__}：{brief(e)}（曲线与 3D 视图均不刷新）", bad=True)
                return
            self._stub.set_state(*state)                 # 计时后重写替身状态 = 规划起点（不依赖计时的副作用）
            t0 = time.time()                             # 真正用于绘图与回放的规划时刻（计时后重新取，防目标过期）
            try:
                self._counter.messages.clear()
                with self._counter:                      # 只捕获这一次 plan 的告警
                    ret = planner.plan(self._stub, target_at(t0))
                warns = list(self._counter.messages)
            except Exception as e:
                self._show_hint(f"plan 抛 {type(e).__name__}：{brief(e)}（曲线与 3D 视图均不刷新）", bad=True)
                return
            try:
                ts, frames, i_end = sample_segment(planner, t0, rows[-1][0])
                series = self._plot_series(frames)
                faults = []
                for t, fr in zip(ts, frames):            # 逐帧查合规，记下全部不合规的时刻与原因
                    why = frame_fault(fr, self._n)
                    if why:
                        faults.append((float(t - t0), why))
            except Exception as e:                       # sample 抛错（如 plan 返 False 后尚未规划）
                self._show_hint(f"plan → {ret}；采样抛 {type(e).__name__}：{brief(e)}（曲线与 3D 视图均不刷新）",
                                bad=True)
                return
            pos = series["pos"]
            finite = np.isfinite(pos).all(axis=1)        # 位姿取不到的采样点为 NaN
            end = pos[np.flatnonzero(finite)[-1]] if finite.any() else None  # 终点位置（全程取不到位姿时为 None）
            via = []                                     # 各路点到达时刻轨迹所在的位置（与终点重合的不标）
            for T, _fr in rows:
                i = min(int(np.searchsorted(ts, t0 + T)), len(ts) - 1)
                if finite[i] and not np.array_equal(pos[i], end):
                    via.append(pos[i])
            series["via"] = np.array(via, dtype=float).reshape(-1, 3)
            tau_end = float(ts[i_end] - t0)              # 实际终点：只能定位到一个采样步长以内
            late = i_end > int(np.searchsorted(ts, t0 + rows[-1][0]))  # 请求时刻之后仍在变化 = 晚于请求时刻
            try:
                self.plot_panel.set_data(ts - t0, series, [T for T, _fr in rows], rows[-1][0], late)
                self.meshcat_panel.show_path(pos[:i_end + 1], pos[0] if finite[0] else None,
                                             pos[i_end] if finite[i_end] else None)
                self._start_replay(planner, t0, float(ts[i_end]))
            except Exception as e:
                self._show_hint(f"plan → {ret}；绘图抛 {type(e).__name__}：{brief(e)}", bad=True)
                return
            if not faults:
                sample_note = f"采样 {len(frames)} 帧全部合规"
            else:
                sample_note = (f"采样 {len(frames)} 帧中 {len(faults)} 帧不合规，"
                               f"首个在 t−t0 = {faults[0][0]:.2f} s：{faults[0][1]}")
            end_note = f"请求 T = {rows[-1][0]:g} s，实际终点 t−t0 ≈ {tau_end:.2f} s"
            if faults:                                   # 帧不合规时「终点」只是按采样序列估的
                end_note += "（含不合规帧，仅供参考）"
            elif i_end == 0:                             # 全程不变时首帧等于当前状态，说明目标没被接受（如帧数不符）
                at_state = state_gap(frames[0], state[0], state[1],
                                     self._arm.solve_fkine(state[0]).position) <= DEPART_TOL
                end_note += ("（轨迹全程不变：停在当前状态，目标可能未被该规划器接受，请对照说明行的适用形态）"
                             if at_state else "（轨迹全程不变：首帧已在终点）")
            elif late:
                end_note += "（晚于请求时刻）"
            text = (f"plan → {ret}；规划 {fmt_mm(t_plan)}，采样 {fmt_mm(t_sample)}（各 {N_TIME_REPEAT} 次）；"
                    f"{sample_note}；{end_note}")
            if warns:
                text += "\n" + "\n".join(f"告警：{w}" for w in warns)
            self._show_hint(text)

        def _plot_series(self, frames: list) -> dict:
            """采样帧 → 绘图序列（按输出域取数：位姿取 pose 或 q 正解，速度取 twist 或 J@dq，缺域为 None/NaN）。"""
            n = len(frames)
            pos = np.full((n, 3), np.nan)
            Rs = np.full((n, 3, 3), np.nan)
            vel = np.full((n, 6), np.nan)
            for i, fr in enumerate(frames):
                pose, q, dq, twist = (getattr(fr, f, None) for f in ("pose", "q", "dq", "twist"))
                try:
                    if pose is not None:
                        pos[i], Rs[i] = pose.position, quat_to_R(pose.orientation)
                    elif q is not None:
                        p = self._arm.solve_fkine(np.asarray(q, dtype=float))
                        pos[i], Rs[i] = p.position, quat_to_R(p.orientation)
                except Exception:
                    pos[i], Rs[i] = np.nan, np.nan
                try:
                    if twist is not None:
                        vel[i] = (*twist.linear, *twist.angular)
                    elif q is not None and dq is not None:
                        vel[i] = self._arm.get_jac(np.asarray(q, dtype=float)) @ np.asarray(dq, dtype=float)
                except Exception:
                    pass                                 # 该点速度取不到：保持 NaN

            def stack(field: str):
                """同一字段叠成 (N,n)：全部帧都缺该域返回 None；个别帧缺失或形状不对记 NaN。"""
                vals = [getattr(fr, field, None) for fr in frames]
                if all(v is None for v in vals):
                    return None
                blank = np.full(self._n, np.nan)
                return np.array([v if np.shape(v) == blank.shape else blank for v in vals], dtype=float)

            return {"pos": pos, "Rs": Rs, "vel": vel, "q": stack("q"), "dq": stack("dq"), "ddq": stack("ddq")}

        # ---------------- 回放：按真实时间采样，刷新曲线游标与 3D 视图 ----------------
        def _start_replay(self, planner, t0: float, tend: float) -> None:
            """启动回放：登记本段规划器与起止时刻并启动定时器（3D 视图不可用时只推进曲线游标）。"""
            self._replay_planner, self._replay_t0, self._replay_tend = planner, t0, tend
            self._replay_timer.start()

        def _display_q(self, fr):
            """采样帧 → 3D 显示位形：帧带 q 直接用，只有 pose 时以 home 为种子逆解；取不到返 None。"""
            q, pose = getattr(fr, "q", None), getattr(fr, "pose", None)
            try:
                if q is None and pose is not None:
                    res = self._arm.solve_ikine(pose, q0=self._home)
                    q = res.q if res.success else None
                q = np.asarray(q, dtype=float)
            except Exception:
                return None
            return q if q.shape == self._home.shape and np.isfinite(q).all() else None

        def _on_replay_tick(self) -> None:
            """回放一拍：按真实时间采样并刷新游标与 3D 视图；到终点后保持 REPLAY_HOLD 秒停止。"""
            t = time.time()
            try:
                fr = self._replay_planner.sample(t)
                q_show = self._display_q(fr)
            except Exception as e:
                self._replay_timer.stop()
                self.replay_label.setText(f"3D 回放停止：sample 抛 {type(e).__name__}：{brief(e)}")
                return
            if q_show is not None:
                self.meshcat_panel.display(q_show)
                try:
                    self.meshcat_panel.show_marker(self._arm.solve_fkine(q_show).position)  # 末端点随位形走
                except Exception:
                    pass                                 # 末端点取不到：本拍只刷机械臂
            self.plot_panel.set_cursor(t - self._replay_t0)
            span = self._replay_tend - self._replay_t0
            note = "" if self.meshcat_panel.available else "（3D 视图不可用，只推进曲线游标）"
            if t < self._replay_tend + REPLAY_HOLD:
                tau = min(max(t - self._replay_t0, 0.0), span)
                self.replay_label.setText(f"3D 回放中：t−t0 = {tau:.2f} / {span:.2f} s{note}")
            else:
                self._replay_timer.stop()
                self.replay_label.setText(f"3D 回放结束：终点 t−t0 = {span:.2f} s{note}")

        def stop_replay(self) -> None:
            """停止回放定时器（收尾用）。"""
            self._replay_timer.stop()

    # ============================================================
    # QApplication 工厂与窗口回收
    # ============================================================
    def new_qapp() -> QApplication:
        """创建 QApplication；AA_ShareOpenGLContexts 须在构造之前设置（WebEngine 要求）。"""
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
        return QApplication(sys.argv)

    def dispose_window(win: TrajTestWindow) -> None:
        """销毁主窗口：停回放、回收 3D 视图与 meshcat-server、冲刷延迟删除（WebEnginePage 须先于 QApplication 析构）。"""
        win.stop_replay()
        win.meshcat_panel.shutdown()
        win.close()
        win.deleteLater()
        for _ in range(3):
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            QApplication.processEvents()


# ============================================================
# 命令行入口
# ============================================================
def main() -> None:
    """命令行入口：uv run python test/traj_test.py <型号> [--headless]；缺型号打印用法退出 1。"""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("用法：uv run python test/traj_test.py <型号> [--headless]")
        print("示例：uv run python test/traj_test.py rebot_arm_b601_dm --headless")
        print(f"可用型号：{listArm()}")
        sys.exit(1)
    model = args[0]
    arm = joyArm(model)                                  # 离线创建（无需硬件）
    if HEADLESS:
        try:
            code = run_headless(arm, model)
        finally:
            close_quiet(arm)
        sys.exit(code)
    app = QApplication.instance() or new_qapp()
    signal.signal(signal.SIGINT, lambda *_: app.quit())  # Ctrl+C → 退出事件循环（Qt 的 exec 会吞掉 Python 默认处理）
    watcher = QTimer()                                   # 让 Python 层定期拿回控制权，上面的 SIGINT 处理器才有机会执行
    watcher.timeout.connect(lambda: None)
    watcher.start(200)
    try:
        win = TrajTestWindow(arm, model)                 # 构造即跑启动检查并默认计算一次
        win.show()
        print("窗口已显示：左栏 3D 视图与输入区，右栏「规划结果」「通用契约结论」两页；"
              "选规划器、填状态与目标后点「计算」（Ctrl+C 退出）。")
        app.exec()
        dispose_window(win)                              # 视图/窗口先于 QApplication 销毁
    finally:
        close_quiet(arm)


def close_quiet(arm) -> None:
    """离线收尾并静默既有的「未连接」类告警（临时屏蔽 WARNING 及以下，收尾后恢复）。"""
    logging.disable(logging.WARNING)
    try:
        arm.close()                                      # 离线收尾（幂等）
    finally:
        logging.disable(logging.NOTSET)


if __name__ == "__main__":
    main()
