"""
==============================================================================
trajectory 轨迹规划双形态测试
==============================================================================
【功能概要】
    trajectory 域离线测试工具，无需硬件，双形态共用同一批检查函数；被测成员遍历 REGISTRY 全部注册名：
      - GUI 形态（默认，给人看）：左侧 3D 视图按采样率逐帧回放 cubic 轨迹；右侧输入目标 q 与时长 T、
        「计算」按钮和两张表——采样序列表（τ、q、dq）与边界与对比结论表（全部断言逐项结论）；
        启动即完成全部检查并填表，点「计算」按新输入全部重算并重播 3D 轨迹；
      - --headless 形态（给 agent 看）：纯命令行，不创建任何窗口，按 ①~⑥ 分节打印全部检查、
        末节「分析结论」表与「断言统计：k/n 项通过」行；全部通过退出码 0，任一未过退出码 1。
    检查内容：① 测试环境 ② 契约：REGISTRY 全成员逐个构造 + 每成员通用契约 6 项（未规划先采样抛错、
    单帧 plan 返 True、采样序列全有限、终点保持、无效目标受控处理、多帧告警去重）③ direct 专属：
    透传/拷贝隔离/无效回退/多帧告警去重 ④ cubic 专属：四边界/缺省末速/超末保持/过期目标/无效回退/
    多帧/time 缺失抛错/导数自洽 ⑤ 双规划器同目标并排对比 ⑥ 分析结论：成员 × 契约项结论表
    （按成员分行、附关键数值与判据）+ direct/cubic 行为对照表。
    ③④⑤ 按注册名点名检查域内既有 direct/cubic 两实现的特性；新注册成员自动进 ② 的构造与
    通用契约及 ⑥ 的成员结论表，不强制进对比。

【原理简介】
    规划器把"带到达时刻的目标"加工成随时间变化的轨迹：plan(arm, target) 结合机械臂当前状态算出
    轨迹并缓存于对象内，sample(t) 按 Unix 绝对秒 t 取回该时刻的轨迹帧 TrajFrame。
    - direct：只取单帧目标（q 锚定有效性），任意时刻恒透传该帧 q/dq/ddq/tau（缺失为 None），忽略时刻 t；
    - cubic：由起点 (q0,dq0) 与终点 (q1,dq1) 四个边界约束解 q(τ)=c0+c1τ+c2τ²+c3τ³，T=目标时刻−规划时刻，
      τ 钳位 [0,T]（超末保持末端状态）；目标已过期则不解多项式、恒定发布目标。
    被测成员遍历 REGISTRY 逐个直接实例化（无门面），构造口径同 robotics_check.build_instance：
    读型号 yaml 的 robotics.trajectory 段，已配置成员用其条目参数（剥离 plan_hz 起搏键）、
    未配置成员走缺省无参，构造抛错即记该成员未通过。通用契约只取基类与子类模板的成文口径，
    故对任何合规新成员都可判定；「回退 home 且返 True」「告警恰 1 次」等属 direct/cubic 自身特性，
    留在专属节断言。cubic 的起点取自 arm.get_state_arm()，离线真机该接口返回 None，
    故以接口同名的鸭子替身 StubArm 向全部成员提供确定起点（joyArm 仅用于打印域信息与取
    home_arm/软限位）。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
    # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync
    # 若 Linux 缺少 libxcb-cursor.so.0 ，则先安装：
    sudo apt-get install -y libxcb-cursor0

    # 2. 运行（离线，无需硬件；加 --headless 为纯命令行形态）
    uv run python test/traj_test.py <型号> [--headless]      # 如：rebot_arm_b601_dm

【预期输出】
    GUI 形态：控制台打印域信息与检查汇总后弹出窗口，3D 视图回放 cubic 轨迹，两张表填好结论。
    --headless 形态：①~⑥ 六节控制台输出 + 分析结论表 + 断言统计行，退出码 0 = 全部通过。
==============================================================================
"""

import logging                                           # 捕获规划器告警（多帧去重）+ 收尾静默既有告警
import sys                                               # 命令行参数解析与模块搜索路径注入
import time                                              # 目标到达时刻与采样时刻（Unix 绝对秒）
import unicodedata                                       # 终端显示宽度（全角字符占 2 列）保证表格对齐
from pathlib import Path                                 # URDF 路径与仓库路径的跨平台处理

import numpy as np                                       # 数值计算：向量构造与数值断言
import yaml                                              # 解析型号 yaml 的 robotics.trajectory 段（构造参数）

HEADLESS = "--headless" in sys.argv                      # 顶层预解析：True 时本脚本零 Qt 导入（meshcat 系 joyarm_core 传递依赖）

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 未安装 joyarm_core 时也可直接运行
from joyarm_core import JointState, TrajFrame, joyArm, listArm  # 数据类 + 离线创建入口 + 型号清单
from joyarm_core.robotics.trajectory import REGISTRY, TrajPlanner  # 轨迹域：注册表（被测成员来源）+ 基类
from joyarm_core.utils.limits import rand_within_limits  # 软限位内随机采样（显式传 rng 可复现）

# ============================================================
# 全局常量（规模/种子/阈值可微调；种子仅用本域号段 2060~2062）
# ============================================================
T_DEMO = 2.0                                             # 默认 cubic 段时长 T（s）：目标时刻 = 规划时刻 + T
T_MIN_INPUT = 0.1                                        # GUI 输入 T 下限（s）：过短则 plan 前已过期
T_MAX_INPUT = 30.0                                       # GUI 输入 T 上限（s）：控制 3D 回放时长
N_SAMPLE = 10                                            # [t0, t0+T] 均匀分段数（序列 11 点 + 1 行越末钳位行）
DQ0_DEMO = 0.05                                          # 规划起点关节速度 dq0（rad/s，全关节同值）
DQ1_DEMO = 0.02                                          # 目标终点关节速度 dq1（rad/s，全关节同值）
BOUND_TOL = 1e-9                                         # 四边界约束/导数自洽最大绝对误差（解析解应机器精度）
HOLD_TOL = 1e-6                                          # 终点保持最大绝对误差（同 robotics_check TOL_TRAJ_END 口径）
HOLD_OFFSETS = (10.0, 60.0)                              # 超末保持检查的采样偏移（s，相对 t0+T）
N_RAND_CASE = 20                                         # 随机用例组数（direct 透传 / cubic 边界 / 导数各一批）
SEED_DIRECT_RAND = 2060                                  # direct 随机单帧四域透传的种子
SEED_CUBIC_BOUND = 2061                                  # cubic 随机起终点四边界约束的种子
SEED_CUBIC_DERIV = 2062                                  # cubic 随机段导数自洽（dq/ddq）的种子
DQ_RAND_MAX = 0.5                                        # 随机用例起终点速度幅值上限（rad/s，均匀 ±）
T_RAND_RANGE = (0.5, 3.0)                                # 随机用例段时长范围（s，均匀）
REPLAY_HZ = 30                                           # GUI 3D 回放采样率（Hz）：每帧 sample(t)→display(q)
REPLAY_HOLD = 0.5                                        # 回放到达 τ=T 后再保持的时长（s）
ROW_H = 26                                               # 表格固定行高（px）：表高 = 表头 + 行数 × 行高
CONFIG_DIR = Path(__file__).resolve().parents[1] / "joyarm_core" / "config"  # 型号 yaml 目录（构造参数来源）
PACING_KEYS = ("name", "plan_hz", "ctrl_hz")             # yaml 条目中不传构造器的键：选型名 + 起搏键
CORE_LOGGER = "joyarm_core"                              # 包级 logger：各规划器模块 logger 均在其下（含新成员）
DIRECT_NAME = "single_joint_direct_traj_planner"         # 域内既有实现·单帧直传的注册名（③⑤ 专属节点名）
CUBIC_NAME = "single_joint_cubic_traj_planner"           # 域内既有实现·三次多项式的注册名（④⑤ 专属节点名）

TRAJFRAME_FIELDS = (                                     # ① TrajFrame 九字段表（utils/types.py）
    ("time", "float", "绝对时间戳（Unix 秒）"), ("pose", "Pose", "末端位姿参考（笛卡尔任务）"),
    ("twist", "Twist", "末端速度参考"), ("accel", "Accel", "末端加速度参考"),
    ("wrench", "Wrench", "末端力/力矩参考"), ("q", "ndarray (n,)", "关节位置参考（rad）"),
    ("dq", "ndarray (n,)", "关节速度参考（rad/s）"), ("ddq", "ndarray (n,)", "关节加速度参考（rad/s²）"),
    ("tau", "ndarray (n,)", "前馈力矩参考（N·m）"),
)
CONCLUSION_ROWS = (                                      # ⑥ 两规划器行为逐项对照（与检查项一一对应）
    ("单帧目标", "任意时刻逐域透传 q/dq/ddq/tau（缺失 None）", "[t0,t0+T] 三次多项式平滑过渡，τ=T 精确到达"),
    ("目标时刻 t", "忽略（不参与 plan 计算）", "决定 T = t − 规划时刻 与过渡节奏"),
    ("无效目标", "回退恒定 home 且三域置 None，plan 仍返回 True", "零系数退化段恒保持 home，plan 仍返回 True"),
    ("过期目标", "无时间概念，行为与单帧相同", "不规划多项式，恒定发布目标 q1（dq=0）"),
    ("超末采样", "恒为目标帧（四域不变）", "τ 钳位到 T，保持末端状态 (q1, dq1)"),
    ("多帧目标", "告警一次 + 回退 home，单帧规划后复位", "同左（同一语义）"),
    ("未规划先采样", "RuntimeError", "RuntimeError"),
    ("适用场景", "高频目标帧直传流（限速交电机与 backend）", "带到达时刻的单段平滑运动"),
)
CONTRACT_ITEMS = (                                       # ②⑥ 通用契约 7 项（列名, 判据）：顺序即每成员断言顺序
    ("构造", "型号 yaml 已配置则用其条目参数（剥离起搏键），否则缺省无参；构造成功且为 TrajPlanner 实例"),
    ("未规划先采样", "未 plan 先 sample 抛 RuntimeError"),
    ("单帧 plan", "单帧有效目标 plan 返回 True"),
    ("采样有限", f"[t0,t0+T] {N_SAMPLE + 1} 点网格 + 越末 1 点：各帧 q 与非 None 的 dq/ddq/tau 均为 (n,) 有限"),
    ("终点保持", f"到达时刻后 +{HOLD_OFFSETS[0]:.0f}s/+{HOLD_OFFSETS[1]:.0f}s 采样，q 与目标 q 的最大偏差 ≤ {HOLD_TOL:.0e}"),
    ("无效目标", "五类无效目标返 bool 或抛 ValueError（其他异常即未通过），且其后采样仍有限"),
    ("多帧告警", "同一多帧目标重复 plan 3 次均受控处理，且告警 ≤1 次（不随规划节拍刷屏）"),
)


# ============================================================
# 格式化辅助（控制台与表格统一口径；None 一律显「—」）
# ============================================================
def fmt_vec(vec, nd: int = 3) -> str:
    """向量格式化为 [+0.123, -0.456]（定宽正负号）；None 显「—」。"""
    if vec is None:
        return "—"
    return "[" + ", ".join(f"{float(v):+.{nd}f}" for v in np.asarray(vec).reshape(-1)) + "]"


def brief(msg, width: int = 96) -> str:
    """异常/消息单行摘要：折叠换行与多余空白，超宽截断加省略号。"""
    text = " ".join(str(msg).split())                    # 多行消息压成单行
    return text if len(text) <= width else text[:width] + "……"


def max_err(actual, expect) -> float:
    """两向量逐元素最大绝对误差（actual 为 None 时记 inf，判定必不过）。"""
    if actual is None:
        return float("inf")
    return float(np.max(np.abs(np.asarray(actual, dtype=float) - np.asarray(expect, dtype=float))))


def record(name: str, ok: bool, detail: str = "", key: str = "") -> dict:
    """构造一条断言记录（两形态共用的结构化结果单元）。

    :param key: 关键数值短文本（如 "1.2e-16"、"告警 1 次"），供 ⑥ 成员结论表单元格显示；缺省为空。
    """
    return {"name": name, "ok": bool(ok), "detail": detail, "key": key}


def expect_raise(name: str, exc_type, fn) -> dict:
    """断言 fn() 抛 exc_type：抛了记通过并留消息首行，未抛或抛其他类型记未通过。"""
    try:
        fn()                                             # 受检调用（预期抛错）
    except exc_type as e:
        head = (str(e).splitlines() or [""])[0]          # 消息首行（空消息的异常不致下标越界）
        return record(name, True, f"{exc_type.__name__}：{brief(head, 64)}", exc_type.__name__)
    except Exception as e:                               # 类型不符：如实记录实际异常
        return record(name, False, f"抛出 {type(e).__name__}（期望 {exc_type.__name__}）：{brief(e, 64)}",
                      f"抛 {type(e).__name__}")
    return record(name, False, f"未抛出 {exc_type.__name__}", "未抛出")


# ============================================================
# 鸭子替身与告警计数器
# ============================================================
class StubArm:
    """鸭子替身机械臂：只实现各规划器 plan 所需的最小接口（与 JoyArm 公开接口同名）。

    direct 的 plan 只读 home_arm；读起点型规划器（如 cubic）另调 get_state_arm() 取
    (q, dq)——离线真机该接口返回 None，故以本替身向全部被测成员提供确定起点。
    """

    def __init__(self, home_arm) -> None:
        """以真实 home 位形构造替身：当前状态置于 home、零速度。"""
        self.home_arm = np.asarray(home_arm, dtype=float).copy()  # home 位形（无效目标回退基准）
        self._st = JointState(q=self.home_arm.copy(), dq=np.zeros_like(self.home_arm))  # 状态快照

    def get_state_arm(self) -> JointState:
        """返回内部关节状态快照（cubic 的 plan 以其 q/dq 为起点）。"""
        return self._st

    def set_state(self, q, dq) -> None:
        """设定替身当前状态：模拟机械臂处在位形 q、以关节速度 dq 运动。"""
        self._st.q = np.asarray(q, dtype=float).copy()
        self._st.dq = np.asarray(dq, dtype=float).copy()


class _WarnCounter(logging.Handler):
    """joyarm_core 包级 logger 上的告警计数器：缓存 WARNING 消息文本，验证多帧告警去重。

    挂包级而非逐规划器模块 logger：域内各模块 logger 名均以 ``joyarm_core.`` 开头（含新注册成员），
    逐模块挂载覆盖不到注册名不可预知的新成员。仅在 with 块内挂载（即 run_all_checks 检查期间，
    其间只有受检 plan 调用）：块外不截留包内其他告警，也不改动包级 logger 的级别。
    """

    def __init__(self) -> None:
        """构造：处理级别 WARNING，消息列表置空，尚未挂载。"""
        super().__init__(level=logging.WARNING)
        self.messages: list = []                         # 按到达顺序缓存的告警文本
        self._saved_level = None                         # 进入时被临时放宽的包级 logger 原级别

    def emit(self, record_: logging.LogRecord) -> None:
        """Handler 钩子：追加消息文本（自身不做终端输出）。"""
        self.messages.append(record_.getMessage())

    def __enter__(self) -> "_WarnCounter":
        """进入检查期：挂到包级 logger；仅当告警会被级别过滤时才临时放宽到 WARNING。"""
        lg = logging.getLogger(CORE_LOGGER)              # 包级 logger：各规划器模块 logger 的共同祖先
        self._saved_level = None
        if lg.getEffectiveLevel() > logging.WARNING:     # 只放宽不收紧：不压掉包内既有 INFO 输出
            self._saved_level = lg.level
            lg.setLevel(logging.WARNING)
        lg.addHandler(self)
        return self

    def __exit__(self, *exc) -> None:
        """退出检查期：摘除挂载并还原被临时放宽的级别。"""
        lg = logging.getLogger(CORE_LOGGER)
        lg.removeHandler(self)
        if self._saved_level is not None:
            lg.setLevel(self._saved_level)


def invalid_targets(n: int) -> list:
    """五类无效目标（全体被测成员同一口径）：[(目标值, 说明), ...]。"""
    t_arr = time.time() + 1.0                            # 合法未来到达时刻（无效性只由 q/结构决定）
    return [(TrajFrame(time=t_arr), "q 为 None"),
            (TrajFrame(time=t_arr, q=np.zeros(0)), "q 为空数组"),
            (TrajFrame(time=t_arr, q=np.zeros(n - 1)), f"q 维度 n−1={n - 1}"),
            (None, "目标为 None"),
            ([], "目标为空列表 []")]


def multi_targets(home) -> list:
    """两帧目标（多帧路径探针）：home+0.1 / home+0.2，到达时刻 1s / 2s 后。"""
    now = time.time()
    return [TrajFrame(time=now + 1.0, q=home + 0.1), TrajFrame(time=now + 2.0, q=home + 0.2)]


def default_goal(home) -> np.ndarray:
    """默认目标位形：home 上叠单调小偏移 linspace(0.30, 0.05, n)（保留 2 位小数）。"""
    return np.asarray(home, dtype=float) + np.round(np.linspace(0.30, 0.05, len(home)), 2)


def rand_case(rng, soft, n: int) -> tuple:
    """随机 cubic 用例：(q0, dq0, q1, dq1, T)，位形取软限位内、速度 ±DQ_RAND_MAX、T 取 T_RAND_RANGE。"""
    q0 = rand_within_limits(soft, rng=rng)
    q1 = rand_within_limits(soft, rng=rng)
    dq0 = rng.uniform(-DQ_RAND_MAX, DQ_RAND_MAX, n)
    dq1 = rng.uniform(-DQ_RAND_MAX, DQ_RAND_MAX, n)
    return q0, dq0, q1, dq1, float(rng.uniform(*T_RAND_RANGE))


# ============================================================
# 检查 ②：契约（REGISTRY 全成员逐个构造 + 每成员通用契约）
# ============================================================
def yaml_traj_specs(model: str) -> dict:
    """解析型号 yaml 的 robotics.trajectory 段 → {注册名: 构造参数}（已剥离选型名与起搏键）。

    规格形态同 JoyArm._parse_domain_specs 与 robotics_check.yaml_specs：注册名字符串、
    {name:..., **参数} 字典或二者的列表；plan_hz 由 JoyArm 剥离消费、不传构造器，此处一并剥离。
    """
    with open(CONFIG_DIR / f"{model}.yaml", encoding="utf-8") as f:
        robotics = (yaml.safe_load(f) or {}).get("robotics") or {}  # robotics 段（缺段按空处理）
    spec = robotics.get("trajectory")
    items = spec if isinstance(spec, (list, tuple)) else ([spec] if spec else [])  # 单规格归一为列表
    out = {}
    for s in items:
        if isinstance(s, str):                           # 纯注册名字符串：无构造参数
            out[s] = {}
        elif isinstance(s, dict):                        # {name:..., **参数}：剥离选型名与起搏键
            out[s.get("name", "")] = {k: v for k, v in s.items() if k not in PACING_KEYS}
    return out


def frame_fault(fr, n: int) -> str:
    """采样帧合规性：合规返回空串，否则返回首个不合规原因。

    合规 = TrajFrame、time 有限、q 为 (n,) 有限数组；dq/ddq/tau 允许 None，非 None 者同 q 口径。
    """
    if not isinstance(fr, TrajFrame):
        return f"返回 {type(fr).__name__}（非 TrajFrame）"
    if fr.time is None or not np.isfinite(float(fr.time)):
        return "time 缺失或非有限"
    for field in ("q", "dq", "ddq", "tau"):
        val = getattr(fr, field)
        if val is None:
            if field == "q":
                return "q 为 None"
            continue                                     # dq/ddq/tau 缺失合法（该域未提供）
        arr = np.asarray(val, dtype=float)
        if arr.shape != (n,):
            return f"{field} 形状 {arr.shape} ≠ ({n},)"
        if not bool(np.all(np.isfinite(arr))):
            return f"{field} 含非有限值（NaN/inf）"
    return ""


def sample_fault(inst, t: float, n: int) -> str:
    """在时刻 t 采样并判合规：合规返回空串；采样抛错或帧不合规返回原因。"""
    try:
        return frame_fault(inst.sample(t), n)
    except Exception as e:                               # 采样抛错（含尚未规划的 RuntimeError）
        return f"sample 抛 {type(e).__name__}：{brief(e, 40)}"


def plan_handled(inst, stub, target) -> tuple:
    """受控处理判定：plan 返回 bool 或抛 ValueError 明确拒绝视为受控 → (是否受控, 形态摘要)。"""
    try:
        ret = inst.plan(stub, target)
    except ValueError:
        return True, "抛 ValueError"                     # 明确拒绝：子类模板允许的形态
    except Exception as e:                               # 其他异常（AttributeError/TypeError 等）：未受控
        return False, f"抛 {type(e).__name__}"
    return isinstance(ret, (bool, np.bool_)), f"返 {ret!r}"


def generic_checks(name: str, inst, stub: StubArm, q_goal, dq1, T: float, counter: _WarnCounter) -> list:
    """单成员通用契约 6 项：口径只取基类与子类模板的成文契约，对任何合规成员均可判定。

    恒返回 6 条记录（前项失败不提前返回，后项按实际行为自然判定），保证断言条数与输入无关；
    每条记录的 key 为关键数值短文本，供 ⑥ 成员结论表单元格显示。

    :param name: 注册名（断言名前缀）；:param inst: 刚构造、尚未 plan 的实例。
    :param stub: 鸭子替身（提供确定起点）；:param q_goal: 目标位形；:param dq1: 终点速度。
    :param T: 段时长（s）；:param counter: 告警计数器。
    :return: [断言记录]，依次为未规划先采样、单帧 plan、采样序列、终点保持、无效目标、多帧告警。
    """
    home, n = stub.home_arm, len(stub.home_arm)
    checks = [expect_raise(f"{name}：未 plan 先 sample 抛 RuntimeError", RuntimeError,
                           lambda: inst.sample(time.time()))]
    # 单帧有效目标：起点置 (home, 0)，目标 (q_goal, dq1) 于 T 秒后到达
    stub.set_state(home, np.zeros(n))
    t_pre = time.time()                                  # 锚定时刻（plan 之前捕获）
    item = f"{name}：单帧有效目标 plan 返回 True"
    try:
        ret = inst.plan(stub, TrajFrame(time=t_pre + T, q=q_goal, dq=dq1))
        checks.append(record(item, ret is True, f"plan={ret!r}", f"返 {ret!r}"))
    except Exception as e:                               # plan 抛错：记未通过，后项自然判定
        checks.append(record(item, False, f"plan 抛 {type(e).__name__}：{brief(e, 56)}",
                             f"抛 {type(e).__name__}"))
    # 采样序列：[t_pre, t_pre+T] 均匀网格 + 越末 1 点，逐帧判合规
    taus = (*np.linspace(0.0, T, N_SAMPLE + 1), T + HOLD_OFFSETS[0])
    faults = []
    for tau in taus:
        fault = sample_fault(inst, t_pre + float(tau), n)
        if fault:
            faults.append(f"τ={tau:.2f}s：{fault}")
    detail = f"首个不合规 {faults[0]}" if faults else f"T={T:g}s，q 与非 None 的 dq/ddq/tau 均为 (n,) 有限"
    checks.append(record(f"{name}：有效目标采样序列全有限（{N_SAMPLE + 1} 点网格 + 越末 1 点）",
                         not faults, detail, f"{len(taus) - len(faults)}/{len(taus)} 帧"))
    # 终点保持：到达时刻 t_pre+T 之后按 HOLD_OFFSETS 采样，q 与目标 q 的最大偏差 ≤ HOLD_TOL
    offs = "/".join(f"+{off:.0f}s" for off in HOLD_OFFSETS)
    item = f"{name}：到达时刻后保持终点（q 与目标 q 偏差 ≤ {HOLD_TOL:.0e}）"
    try:
        err = float(np.max([max_err(inst.sample(t_pre + T + off).q, q_goal)   # np.max：NaN 不被 max 吞掉
                            for off in HOLD_OFFSETS]))
        checks.append(record(item, err <= HOLD_TOL, f"{offs} 采样 q 最大偏差 {err:.1e}（阈 {HOLD_TOL:.0e}）",
                             f"{err:.1e}"))
    except Exception as e:                               # 采样抛错或形状不符：记未通过
        checks.append(record(item, False, f"{offs} 采样抛 {type(e).__name__}：{brief(e, 48)}",
                             f"抛 {type(e).__name__}"))
    # 五类无效目标：受控处理（返 bool 或抛 ValueError），且处理后采样仍合规
    notes, n_hit = [], 0
    bads = invalid_targets(n)
    for bad, why in bads:
        hit, how = plan_handled(inst, stub, bad)
        hit = hit and not sample_fault(inst, time.time(), n)
        n_hit += int(hit)
        notes.append(f"{why}→{how}{'✓' if hit else '✗'}")
    checks.append(record(f"{name}：五类无效目标受控处理（返 bool 或抛 ValueError）且其后采样仍有限",
                         n_hit == len(bads), "；".join(notes), f"{n_hit}/{len(bads)} 受控"))
    # 多帧目标：受控处理（同上口径），且重复 plan 3 次告警 ≤1 次（不随规划节拍刷屏）
    frames, bad_how, how = multi_targets(home), "", ""
    counter.messages.clear()
    for _ in range(3):
        hit, how = plan_handled(inst, stub, frames)
        if not hit and not bad_how:
            bad_how = how                                # 首个未受控形态（作关键数值展示）
    n_warn = len(counter.messages)
    checks.append(record(f"{name}：同一多帧目标重复 plan 3 次受控处理且告警 ≤1 次（去重）",
                         not bad_how and n_warn <= 1, f"plan {bad_how or how}，告警 {n_warn} 次",
                         bad_how or f"告警 {n_warn} 次"))
    return checks


def check_contract(model: str, stub: StubArm, q_goal, dq1, T: float, counter: _WarnCounter) -> dict:
    """遍历 REGISTRY 全部成员：逐个构造并跑通用契约（构造口径同 robotics_check.build_instance）。

    构造：型号 yaml robotics.trajectory 已配置的成员用其条目参数（已剥离起搏键），未配置的缺省无参；
    构造抛错或产物非 TrajPlanner 实例记该成员未通过，且不再跑其通用契约（无实例可测）。

    :param model: 型号名（定位型号 yaml）；其余参数同 :func:`generic_checks`。
    :return: {"members": [(注册名, 类名, 是否继承, 构造来源或失败原因)]，
              "matrix": [(注册名, [(是否通过, 关键数值), ...])]（供 ⑥ 成员结论表，构造失败后缺项补齐），
              "checks": [断言记录]}。
    """
    specs, members, matrix, checks = yaml_traj_specs(model), [], [], []
    for name, cls in sorted(REGISTRY.items()):
        configured = name in specs                       # 是否配置于型号 yaml
        how = "yaml 参数" if configured else "缺省无参"
        src = (f"yaml robotics.trajectory 条目参数 {specs[name]}（已剥离起搏键）" if configured
               else "缺省无参（未配置于 yaml）")
        key = how
        try:
            inst = cls(**specs.get(name, {}))            # 已配置传其参数，未配置等价无参构造
            ok = isinstance(inst, TrajPlanner)
            if not ok:
                src, key, inst = f"产物为 {type(inst).__name__}，非 TrajPlanner 实例", "非 TrajPlanner", None
        except Exception as e:                           # 构造失败：记未通过，不中断其余成员
            inst, ok, src, key = None, False, f"构造抛 {type(e).__name__}：{brief(e, 48)}", f"抛 {type(e).__name__}"
        inherits = isinstance(cls, type) and issubclass(cls, TrajPlanner)
        members.append((name, getattr(cls, "__name__", str(cls)), inherits, src))
        recs = [record(f"{name}：构造成功且为 TrajPlanner 实例（{how}）", ok, src, key)]
        if inst is not None:
            recs.extend(generic_checks(name, inst, stub, q_goal, dq1, T, counter))
        checks.extend(recs)
        matrix.append((name, [(r["ok"], r["key"]) for r in recs]))
    return {"members": members, "matrix": matrix, "checks": checks}


def matrix_rows(matrix) -> list:
    """成员 × 契约项结论矩阵 → ⑥ 表格行：单元格为「✅/❌ 关键数值」，构造失败后未执行的项显「—」。"""
    rows = []
    for name, cells in matrix:
        texts = [f"{'✅' if ok else '❌'} {key}" if key else ("✅" if ok else "❌") for ok, key in cells]
        rows.append((name, *texts, *["—"] * (len(CONTRACT_ITEMS) - len(texts))))
    return rows


# ============================================================
# 检查 ③：direct 单帧关节域直传（域内既有实现，按注册名点名）
# ============================================================
def check_direct(stub: StubArm, q_goal, soft, counter: _WarnCounter) -> dict:
    """direct 全部检查：单帧透传、拷贝隔离、五类无效回退、多帧告警去重与复位、随机四域透传。

    本节断言的是域内既有实现 single_joint_direct_traj_planner 的特性（回退语义、告警恰一次等），
    非全体成员契约——新注册成员不进本节，其检查在 ② 的通用契约。

    :param stub: 鸭子替身（只读 home_arm）。
    :param q_goal: 目标位形 (n,)。
    :param soft: 软限位（随机透传用例的采样域）。
    :param counter: 规划器告警计数器。
    :return: {"samples": [(时刻, TrajFrame)], "invalid": [(说明, plan 返回, q, 三域 None, 判定)],
              "warn_sample": 告警样例, "checks": [断言记录]}。
    """
    cls = REGISTRY.get(DIRECT_NAME)
    if cls is None:                                      # 既有成员被移出注册表：显性记未通过
        return {"samples": [], "invalid": [], "warn_sample": "",
                "checks": [record(f"{DIRECT_NAME}：仍在 REGISTRY（③ 专属节前提）", False,
                                  "注册表中无此注册名")]}
    n, home = len(stub.home_arm), stub.home_arm
    checks = []
    # 单帧透传：填 time/q/dq/tau、缺 ddq（缺失域应原样 None）
    p = cls()
    q_ext = np.asarray(q_goal, dtype=float).copy()       # 外部持有的目标数组（随后原地修改试隔离）
    ret = p.plan(stub, TrajFrame(time=time.time() + 5.0, q=q_ext, dq=np.ones(n), tau=np.ones(n)))
    fr_a, fr_b = p.sample(time.time()), p.sample(time.time() + 7.0)  # 立即 / 7 秒后采样
    ok = (ret is True and np.allclose(fr_a.q, q_goal) and np.allclose(fr_b.q, q_goal)
          and np.allclose(fr_a.dq, 1.0) and np.allclose(fr_b.dq, 1.0)
          and np.allclose(fr_a.tau, 1.0) and fr_a.ddq is None and fr_b.ddq is None)
    checks.append(record("direct：任意时刻逐域透传（q/dq/tau 恒为目标值、ddq 缺失为 None）", ok,
                         f"plan={ret}，now 与 now+7s 两次采样 q={fmt_vec(fr_a.q)}"))
    keep0 = float(q_ext[0])
    q_ext[0] = keep0 + 9.9                               # 外部原地修改已发布的目标
    got = float(p.sample(time.time()).q[0])
    checks.append(record("direct：目标发布为拷贝，外部原地修改不影响采样", np.isclose(got, keep0),
                         f"外部改 q[0]→{keep0 + 9.9:+.3f} 后采样 q[0]={got:+.3f}"))
    # 五类无效目标：回退 home 且 dq/ddq/tau 置 None，plan 仍返 True
    invalid, all_ok = [], True
    for bad, why in invalid_targets(n):
        r = p.plan(stub, bad)
        fr = p.sample(time.time())
        none3 = fr.dq is None and fr.ddq is None and fr.tau is None
        hit = r is True and np.allclose(fr.q, home) and none3
        all_ok = all_ok and hit
        invalid.append((why, r, fr.q, none3, hit))
    checks.append(record("direct：五类无效目标均回退恒定 home 且 dq/ddq/tau 置 None", all_ok,
                         "；".join(f"{w}{'✓' if h else '✗'}" for w, *_, h in invalid)))
    # 多帧目标：同一多帧连 plan 3 次只告警 1 次、回退 home；单帧规划后去重复位
    p_m, frames = cls(), multi_targets(home)
    counter.messages.clear()
    for _ in range(3):
        p_m.plan(stub, frames)
    n_warn = len(counter.messages)
    checks.append(record("direct：同一多帧目标重复 plan 3 次仅告警 1 次（去重）", n_warn == 1, f"告警 {n_warn} 次"))
    fr_m = p_m.sample(time.time())
    checks.append(record("direct：多帧目标回退恒定 home 且三域置 None",
                         np.allclose(fr_m.q, home) and fr_m.dq is None and fr_m.tau is None,
                         f"采样 q={fmt_vec(fr_m.q)}"))
    warn_sample = counter.messages[-1] if counter.messages else ""
    counter.messages.clear()
    p_m.plan(stub, TrajFrame(q=np.asarray(q_goal, dtype=float)))  # 有效单帧 → 复位去重标志
    mid = len(counter.messages)
    p_m.plan(stub, frames)                               # 复位后再遇多帧应再次告警
    checks.append(record("direct：单帧规划复位告警去重（再遇多帧会再次告警）",
                         mid == 0 and len(counter.messages) == 1,
                         f"单帧规划告警 {mid} 次，其后多帧告警 {len(counter.messages)} 次"))
    # 随机单帧四域透传（种子 SEED_DIRECT_RAND）：q/dq/ddq/tau 逐元素严格相等
    rng = np.random.default_rng(SEED_DIRECT_RAND)
    worst, p_r = 0.0, cls()
    for _ in range(N_RAND_CASE):
        q = rand_within_limits(soft, rng=rng)
        dq, ddq, tau = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
        p_r.plan(stub, TrajFrame(time=time.time() + 1.0, q=q, dq=dq, ddq=ddq, tau=tau))
        fr = p_r.sample(time.time() + float(rng.uniform(0.0, 100.0)))  # 任意时刻采样
        worst = np.max([worst, max_err(fr.q, q), max_err(fr.dq, dq), max_err(fr.ddq, ddq), max_err(fr.tau, tau)])
    checks.append(record(f"direct：{N_RAND_CASE} 组随机单帧四域严格透传（种子 {SEED_DIRECT_RAND}）",
                         worst == 0.0, f"q/dq/ddq/tau 最大偏差 {worst:.1e}"))
    return {"samples": [("now", fr_a), ("now+7s", fr_b)], "invalid": invalid,
            "warn_sample": warn_sample, "checks": checks}


# ============================================================
# 检查 ④：cubic 三次多项式（域内既有实现，按注册名点名）
# ============================================================
def check_cubic(stub: StubArm, q0, dq0, q_goal, dq1, T: float, soft, counter: _WarnCounter) -> dict:
    """cubic 全部检查：采样序列、四边界、缺省末速、超末保持、过期、无效、多帧、time 缺失、随机边界、导数自洽。

    本节断言的是域内既有实现 single_joint_cubic_traj_planner 的特性（四边界、过期语义等），
    非全体成员契约——新注册成员不进本节，其检查在 ② 的通用契约。

    :param stub: 鸭子替身（起点由 set_state 设定）。
    :param q0: 起点位形；:param dq0: 起点速度；:param q_goal: 终点位形；:param dq1: 终点速度。
    :param T: 段时长（s）。
    :param soft: 软限位（随机用例采样域）。
    :param counter: 规划器告警计数器。
    :return: {"seq": [(τ 标签, q, dq)], "bounds": [(约束, 期望 J1, 实测 J1, 最大误差, 判定)],
              "invalid": [(说明, plan 返回, 判定)], "checks": [断言记录]}。
    """
    cls = REGISTRY.get(CUBIC_NAME)
    if cls is None:                                      # 既有成员被移出注册表：显性记未通过
        return {"seq": [], "bounds": [], "invalid": [],
                "checks": [record(f"{CUBIC_NAME}：仍在 REGISTRY（④ 专属节前提）", False,
                                  "注册表中无此注册名")]}
    n, home = len(stub.home_arm), stub.home_arm
    checks = []
    # 采样序列：τ 网格锚定 plan 前时刻 t_pre（内部 t0 ≥ t_pre，首行被钳位到 τ=0）
    stub.set_state(q0, dq0)
    p = cls()
    t_pre = time.time()
    p.plan(stub, TrajFrame(time=t_pre + T, q=q_goal, dq=dq1))
    seq = []
    for tau in np.linspace(0.0, T, N_SAMPLE + 1):
        fr = p.sample(t_pre + float(tau))
        seq.append((f"{tau:.2f}", fr.q, fr.dq))
    fr_over = p.sample(time.time() + T + 1.0)
    seq.append(("钳位→T", fr_over.q, fr_over.dq))
    # 四边界约束（钳位采样得精确边界）
    fr_s, fr_e = p.sample(t_pre), p.sample(t_pre + T + 5.0)  # τ 精确为 0 / 精确为 T
    bounds, b_all = [], True
    for name_b, expect, actual in (("q(t0)=q0", q0, fr_s.q), ("dq(t0)=dq0", dq0, fr_s.dq),
                                   ("q(t0+T)=q1", q_goal, fr_e.q), ("dq(t0+T)=dq1", dq1, fr_e.dq)):
        err = max_err(actual, expect)
        ok = err <= BOUND_TOL
        b_all = b_all and ok
        bounds.append((name_b, float(expect[0]), float(actual[0]), err, ok))
    checks.append(record("cubic：四边界约束（起终点位置与速度）全部精确成立", b_all,
                         "；".join(f"{b[0]} 误差 {b[3]:.1e}" for b in bounds) + f"（阈 {BOUND_TOL:.0e}）"))
    p_nd = cls()                                         # 目标 dq 缺省 → 末速取 0
    p_nd.plan(stub, TrajFrame(time=time.time() + 0.5, q=q_goal))
    dq_end = p_nd.sample(time.time() + 1.0).dq
    checks.append(record("cubic：目标 dq 缺省（None）时终点速度取 0", np.allclose(dq_end, 0.0),
                         f"越末 dq 最大幅值 {max_err(dq_end, 0.0):.1e}"))
    # 超末保持：t0+T 之后 +10s / +60s 仍为 (q1, dq1)
    hold = np.max([np.max([max_err(fr.q, q_goal), max_err(fr.dq, dq1)])
                   for fr in (p.sample(time.time() + T + off) for off in HOLD_OFFSETS)])
    checks.append(record("cubic：远超末端的任意采样恒为末端状态", hold <= HOLD_TOL,
                         f"+{HOLD_OFFSETS[0]:.0f}s/+{HOLD_OFFSETS[1]:.0f}s 最大偏差 {hold:.1e}（阈 {HOLD_TOL:.0e}）"))
    # 过期目标：到达时刻已过 → 恒发 q1、dq=0
    p_exp = cls()
    ret_e = p_exp.plan(stub, TrajFrame(time=time.time() - 1.0, q=q_goal, dq=dq1))
    fr_e0, fr_e9 = p_exp.sample(time.time()), p_exp.sample(time.time() + 10.0)
    checks.append(record("cubic：过期目标恒定发布目标 q1（dq 恒 0）",
                         ret_e is True and np.allclose(fr_e0.q, q_goal) and np.allclose(fr_e9.q, q_goal)
                         and np.allclose(fr_e9.dq, 0.0),
                         f"plan={ret_e}，立即/+10s 采样 q 偏差 {np.max([max_err(fr_e0.q, q_goal), max_err(fr_e9.q, q_goal)]):.1e}"))
    # 五类无效目标：零系数退化段恒保持 home、dq=0
    p_bad, invalid, ok_all = cls(), [], True
    for bad, why in invalid_targets(n):
        r = p_bad.plan(stub, bad)
        fr = p_bad.sample(time.time() + 10.0)
        hit = r is True and np.allclose(fr.q, home) and np.allclose(fr.dq, 0.0)
        ok_all = ok_all and hit
        invalid.append((why, r, hit))
    checks.append(record("cubic：五类无效目标均回退恒定 home（dq 恒 0）", ok_all,
                         "；".join(f"{w}{'✓' if h else '✗'}" for w, _, h in invalid)))
    # 多帧目标：告警一次并回退 home
    p_m2 = cls()
    counter.messages.clear()
    ret_m = p_m2.plan(stub, multi_targets(home))
    fr_m = p_m2.sample(time.time() + 10.0)
    checks.append(record("cubic：多帧目标告警一次并回退恒定 home",
                         ret_m is True and len(counter.messages) == 1
                         and np.allclose(fr_m.q, home) and np.allclose(fr_m.dq, 0.0),
                         f"plan={ret_m}，告警 {len(counter.messages)} 次，采样 q={fmt_vec(fr_m.q)}"))
    # q 有效但 time=None：显性 ValueError
    p_v = cls()
    checks.append(expect_raise("cubic：q 有效但 time=None 抛 ValueError", ValueError,
                               lambda: p_v.plan(stub, TrajFrame(q=np.asarray(q_goal, dtype=float)))))
    # 随机起终点四边界（种子 SEED_CUBIC_BOUND）
    rng = np.random.default_rng(SEED_CUBIC_BOUND)
    worst, p_r = 0.0, cls()
    for _ in range(N_RAND_CASE):
        a0, da0, a1, da1, tr = rand_case(rng, soft, n)
        stub.set_state(a0, da0)
        t_r = time.time()
        p_r.plan(stub, TrajFrame(time=t_r + tr, q=a1, dq=da1))
        s, e = p_r.sample(t_r), p_r.sample(t_r + tr + 1.0)
        worst = np.max([worst, max_err(s.q, a0), max_err(s.dq, da0), max_err(e.q, a1), max_err(e.dq, da1)])
    checks.append(record(f"cubic：{N_RAND_CASE} 组随机起终点四边界约束（种子 {SEED_CUBIC_BOUND}）",
                         worst <= BOUND_TOL, f"最大误差 {worst:.1e}（阈 {BOUND_TOL:.0e}）"))
    # 导数自洽（种子 SEED_CUBIC_DERIV）：段内两点 a<b，h=t_b−t_a（同量级浮点相减精确）
    #   线性 ddq 梯形精确：dq_b−dq_a = h/2·(ddq_a+ddq_b)；
    #   二次 dq 修正梯形精确：q_b−q_a = h/2·(dq_a+dq_b) − h²/12·(ddq_b−ddq_a)
    rng = np.random.default_rng(SEED_CUBIC_DERIV)
    worst, p_d = 0.0, cls()
    for _ in range(N_RAND_CASE):
        a0, da0, a1, da1, tr = rand_case(rng, soft, n)
        stub.set_state(a0, da0)
        t_r = time.time()
        p_d.plan(stub, TrajFrame(time=t_r + tr, q=a1, dq=da1))
        ta, tb = t_r + 0.2 * tr, t_r + 0.8 * tr          # 段内两点（远离钳位边界）
        fa, fb = p_d.sample(ta), p_d.sample(tb)
        h = tb - ta
        e_dq = max_err(fb.dq - fa.dq, h / 2 * (fa.ddq + fb.ddq))
        e_q = max_err(fb.q - fa.q, h / 2 * (fa.dq + fb.dq) - h * h / 12 * (fb.ddq - fa.ddq))
        worst = np.max([worst, e_dq, e_q])
    checks.append(record(f"cubic：{N_RAND_CASE} 组随机段 dq/ddq 与 q 导数自洽（种子 {SEED_CUBIC_DERIV}）",
                         worst <= BOUND_TOL, f"积分恒等式最大残差 {worst:.1e}（阈 {BOUND_TOL:.0e}）"))
    stub.set_state(q0, dq0)                              # 复原起点，供后续对比使用
    return {"seq": seq, "bounds": bounds, "invalid": invalid, "checks": checks}


# ============================================================
# 检查 ⑤：同目标双规划器并排对比（域内既有 direct/cubic，按注册名点名）
# ============================================================
def compare_planners(stub: StubArm, q0, dq0, q_goal, dq1, T: float) -> dict:
    """同一目标帧、同一 τ 网格并排采样：direct 全程恒目标值（忽略 t），cubic 于 τ=T 到达。

    对比只在域内既有两成员之间有意义，故点名取用；新注册成员不强制进对比。

    :return: {"rows": [(τ 标签, direct q J1, direct dq J1, cubic q J1, cubic dq J1)], "checks": [断言记录]}。
    """
    cls_d, cls_c = REGISTRY.get(DIRECT_NAME), REGISTRY.get(CUBIC_NAME)
    if cls_d is None or cls_c is None:                   # 任一既有成员缺失：对比失去前提，显性记未通过
        lost = "、".join(nm for nm, c in ((DIRECT_NAME, cls_d), (CUBIC_NAME, cls_c)) if c is None)
        return {"rows": [], "checks": [record("对比：direct 与 cubic 均在 REGISTRY（⑤ 对比节前提）", False,
                                              f"注册表中缺失：{lost}")]}
    stub.set_state(q0, dq0)
    p_d, p_c = cls_d(), cls_c()
    t_cmp = time.time()                                  # 锚定时刻（两 plan 之前捕获）
    tgt = TrajFrame(time=t_cmp + T, q=q_goal, dq=dq1)
    p_d.plan(stub, tgt)
    p_c.plan(stub, tgt)
    rows, const = [], True
    for tau in np.linspace(0.0, T, N_SAMPLE + 1):
        fh, fc = p_d.sample(t_cmp + float(tau)), p_c.sample(t_cmp + float(tau))
        const = const and np.allclose(fh.q, q_goal) and np.allclose(fh.dq, dq1)
        rows.append((f"{tau:.2f}", fh.q[0], fh.dq[0], fc.q[0], fc.dq[0]))
    fh, fc = p_d.sample(t_cmp + T + 1.0), p_c.sample(t_cmp + T + 1.0)
    rows.append(("钳位→T", fh.q[0], fh.dq[0], fc.q[0], fc.dq[0]))
    ok = const and np.allclose(fc.q, q_goal) and np.allclose(fc.dq, dq1)
    return {"rows": rows, "checks": [record(
        "对比：direct 全程恒透传目标帧 q/dq（目标时刻 t 被忽略），cubic 于 τ=T 精确到达", ok,
        f"direct 恒定={const}，cubic 到达偏差 {np.max([max_err(fc.q, q_goal), max_err(fc.dq, dq1)]):.1e}")]}


# ============================================================
# 全量检查入口（GUI 与 headless 共用）
# ============================================================
def run_all_checks(model: str, home, soft, q_goal, T: float, counter: _WarnCounter) -> dict:
    """按目标 q_goal 与时长 T 跑全部检查：起点 (home, DQ0_DEMO) → 终点 (q_goal, DQ1_DEMO)。

    :param model: 型号名（② 据此读型号 yaml 的 robotics.trajectory 构造参数）。
    :return: {"setup": 起终点与 T, "contract"/"direct"/"cubic"/"compare": 各节结构化结果}。
    """
    home = np.asarray(home, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    n = home.size
    stub = StubArm(home)
    q0, dq0, dq1 = home.copy(), np.full(n, DQ0_DEMO), np.full(n, DQ1_DEMO)
    with counter:                                        # 仅检查期间挂载告警计数器（块外不截留包内告警）
        return {"setup": {"q0": q0, "dq0": dq0, "q_goal": q_goal, "dq1": dq1, "T": float(T)},
                "contract": check_contract(model, stub, q_goal, dq1, float(T), counter),
                "direct": check_direct(stub, q_goal, soft, counter),
                "cubic": check_cubic(stub, q0, dq0, q_goal, dq1, T, soft, counter),
                "compare": compare_planners(stub, q0, dq0, q_goal, dq1, T)}


def flatten_checks(res: dict) -> list:
    """按节序展开全部断言：[(节号, 断言记录)]（条数只随 REGISTRY 成员数定、与输入无关，GUI 表行数据此定死）。"""
    out = []
    for sec, key in (("②", "contract"), ("③", "direct"), ("④", "cubic"), ("⑤", "compare")):
        out.extend((sec, rec) for rec in res[key]["checks"])
    return out


# ============================================================
# headless 打印（纯 CLI，零 Qt 依赖）
# ============================================================
def _disp_width(s: str) -> int:
    """终端显示宽度：全角/宽字符计 2 列，其余计 1 列。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def print_table(headers, rows) -> None:
    """打印列对齐表格：表头、横线、数据行（列宽取该列最大显示宽度）。"""
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(_disp_width(h), *(_disp_width(r[i]) for r in rows)) for i, h in enumerate(headers)]
    def pad(s: str, w: int) -> str:
        """按显示宽度右补空格（不足才补，超宽不截断）。"""
        return s + " " * max(0, w - _disp_width(s))

    print("   " + "  ".join(pad(h, w) for h, w in zip(headers, widths)))
    print("   " + "  ".join("-" * w for w in widths))
    for r in rows:
        print("   " + "  ".join(pad(c, w) for c, w in zip(r, widths)))


def section(title: str) -> None:
    """大节标题：上下各一条 78 字符 '='。"""
    print("=" * 78)
    print(title)
    print("=" * 78)


def sub(title: str) -> None:
    """小节标题：上方一条 78 字符 '-'。"""
    print("-" * 78)
    print(title)


def print_checks(checks) -> None:
    """逐条打印断言（✅/❌ + 名称 + 数值详情）。"""
    for rec in checks:
        print(f"   [{'✅' if rec['ok'] else '❌'}] {rec['name']}")
        if rec["detail"]:
            print(f"         {rec['detail']}")


def run_headless(arm, model: str) -> bool:
    """headless 主流程：跑全部检查并按 ①~⑥ 打印；返回是否全部通过。"""
    counter = _WarnCounter()                             # 告警计数器（由 run_all_checks 在检查期间挂载）
    home, soft, n = np.asarray(arm.home_arm, dtype=float), arm.joint_limits_soft_arm, arm.n_arm
    res = run_all_checks(model, home, soft, default_goal(home), T_DEMO, counter)
    st, d, c = res["setup"], res["direct"], res["cubic"]

    section(f"① 测试环境：trajectory 域（型号 {model}，离线，无需硬件）")
    print(f"   traj 域已加载规划器：{arm.get_traj_solvers()}")
    print(f"   traj 域默认激活：{arm.get_activated_traj_solver()}（cfg 列表首位 = 默认激活）")
    print(f"   n_arm = {n}，home_arm（rad）= {fmt_vec(home)}")
    print(f"   软限位 q_min = {fmt_vec(soft.q_min)}")
    print(f"   软限位 q_max = {fmt_vec(soft.q_max)}（随机用例采样域）")
    sub("1.1 TrajFrame 轨迹帧字段（utils/types.py；九字段均可缺省 None → 显「—」）")
    print_table(["字段", "类型", "含义"], TRAJFRAME_FIELDS)
    print("   本脚本只填 time/q/dq/ddq/tau 关节域字段：direct 透传 q/dq/ddq/tau，cubic 用 time/q/dq。")
    sub("1.2 鸭子替身 StubArm：向全部被测成员提供确定的规划起点")
    logging.disable(logging.WARNING)                     # 离线读状态必产生「未连接」告警，临时静默
    try:
        real_state = arm.get_state_arm()
    finally:
        logging.disable(logging.NOTSET)
    print(f"   离线真机 arm.get_state_arm() = {real_state if real_state is not None else '—'}"
          "（无快照，cubic 取不到起点）→ 用 StubArm 提供起点")
    print(f"   起点 q0 = home = {fmt_vec(st['q0'])}，dq0 = {fmt_vec(st['dq0'])}")
    print(f"   目标 q1 = {fmt_vec(st['q_goal'])}，dq1 = {fmt_vec(st['dq1'])}，T = {st['T']:.1f} s")

    section("② 契约：REGISTRY 全成员构造（yaml 参数优先）+ 每成员通用契约")
    print_table(["注册名", "规划器类", "继承", "构造来源 / 失败原因"],
                [(m[0], m[1], "是" if m[2] else "否", m[3]) for m in res["contract"]["members"]])
    print("   通用契约对全体注册成员一致（构造口径同 robotics_check.build_instance）；")
    print("   ③④⑤ 为域内既有 direct/cubic 实现的特性检查，按注册名点名，新成员不适用。")
    print_checks(res["contract"]["checks"])

    section("③ single_joint_direct_traj_planner（单帧关节域直传）")
    sub("3.1 单帧目标：plan 后任意时刻逐域透传（time 仅回填采样时刻）")
    print_table(["采样时刻", "q（rad）", "dq（rad/s）", "ddq（rad/s²）", "tau（N·m）"],
                [(lbl, fmt_vec(f.q), fmt_vec(f.dq, 1), fmt_vec(f.ddq), fmt_vec(f.tau, 1))
                 for lbl, f in d["samples"]])
    sub("3.2 五类无效目标：回退恒定 home 且 dq/ddq/tau 置 None，plan 仍返回 True")
    print_table(["无效目标", "plan 返回", "采样 q（rad）", "dq/ddq/tau 均 None", "判定"],
                [(w, r, fmt_vec(q), "是" if n3 else "否", "✅" if h else "❌") for w, r, q, n3, h in d["invalid"]])
    sub("3.3 断言")
    print_checks(d["checks"])
    print(f"   告警消息样例：{brief(d['warn_sample'], 60)}")

    section("④ single_joint_cubic_traj_planner（三次多项式）")
    sub(f"4.1 [t0, t0+T] 均匀采样序列（T = {st['T']:.1f} s，{N_SAMPLE + 1} 点 + 1 行越末钳位行）")
    joints = [f"J{i + 1}" for i in range(n)]
    print("   位置 q（rad）：")
    print_table(["τ(s)", *joints], [(lbl, *(f"{v:+.3f}" for v in q)) for lbl, q, _ in c["seq"]])
    print("   速度 dq（rad/s）：")
    print_table(["τ(s)", *joints], [(lbl, *(f"{v:+.3f}" for v in dq)) for lbl, _, dq in c["seq"]])
    sub(f"4.2 四边界约束（钳位采样得精确边界，阈 {BOUND_TOL:.0e}）")
    print_table(["约束", "期望(J1)", "实测(J1)", "全关节最大误差", "判定"],
                [(b[0], f"{b[1]:+.3f}", f"{b[2]:+.3f}", f"{b[3]:.2e}", "✅" if b[4] else "❌") for b in c["bounds"]])
    sub("4.3 五类无效目标：零系数退化段恒保持 home（dq=0）")
    print_table(["无效目标", "plan 返回", "判定"], [(w, r, "✅" if h else "❌") for w, r, h in c["invalid"]])
    sub("4.4 断言")
    print_checks(c["checks"])

    section("⑤ 同一目标双规划器并排对比：direct 忽略目标时刻 t")
    print("   同一目标帧、同一 τ 网格并排采样（以关节 J1 为代表，其余关节同理）：")
    print_table(["τ(s)", "direct q(J1)", "direct dq(J1)", "cubic q(J1)", "cubic dq(J1)"],
                [(r[0], *(f"{v:+.3f}" for v in r[1:])) for r in res["compare"]["rows"]])
    print_checks(res["compare"]["checks"])
    print("   - direct 只取单帧关节域，目标时刻 t 不参与计算：采样一步到位，q/dq 原样透传；")
    print("   - cubic 以 T = t − 规划时刻 解三次多项式：沿 [0,T] 平滑过渡，τ=T 精确到达；")
    print("   - quick_start/06_fsm_motion.py 回放逐点下发 set_target_joint(t, q)：默认 direct 时 t 被忽略、")
    print("     退化为位置直传流——这正是该例程回放前将 traj 域切到 cubic 规划器的原因。")

    section("⑥ 分析结论")
    sub("6.1 全成员通用契约结论（按成员分行：构造 + 6 项契约的结论与关键数值，新成员按此表逐项对比优化）")
    print_table(["注册名", *(h for h, _ in CONTRACT_ITEMS)], matrix_rows(res["contract"]["matrix"]))
    print("   各列判据（未通过项的完整原因见下方「❌ 未通过」行与 ② 断言明细）：")
    print_table(["契约项", "判据"], CONTRACT_ITEMS)
    sub("6.2 域内既有 direct/cubic 行为对照（③④⑤ 专属节结论，新成员不适用）")
    print_table(["测试项", "direct（单帧关节域直传）", "cubic（三次多项式）"], CONCLUSION_ROWS)
    flat = flatten_checks(res)
    ok_n = sum(1 for _, rec in flat if rec["ok"])
    for sec, rec in flat:
        if not rec["ok"]:
            print(f"   ❌ 未通过 {sec} {rec['name']}：{rec['detail']}")
    print(f"\n   断言统计：{ok_n}/{len(flat)} 项通过" + (" ✅ 全部通过" if ok_n == len(flat) else " ❌ 存在未通过项"))
    print('   真机切换：arm.set_traj_solver("single_joint_cubic_traj_planner")（plan 成功后才替换激活）')
    return ok_n == len(flat)


# ============================================================
# GUI 形态（仅非 headless 时导入 Qt/meshcat 并定义 GUI 类）
# ============================================================
if not HEADLESS:
    import joyarm_core.robot_model as robot_model        # 资产包：仅用其包路径定位 URDF
    import meshcat                                       # meshcat 服务器（左栏 3D，失败整体降级）
    import pinocchio as pin                              # 构建 COLLISION/VISUAL 几何模型
    from pinocchio.visualize import MeshcatVisualizer    # meshcat 可视化器（与 start_state_viz 同法）
    from PySide6.QtCore import QEvent, Qt, QTimer, QUrl  # 事件类型/常量/回放定时器/URL
    from PySide6.QtWebEngineCore import QWebEnginePage   # 网页页抽象（覆写 JS 控制台回调做静音）
    from PySide6.QtWebEngineWidgets import QWebEngineView  # 内嵌网页视图（显示 meshcat 页）
    from PySide6.QtWidgets import (                      # Qt 部件：窗口/布局/输入框/表格
        QApplication, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
        QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    )

    def fit_table_height(table: QTableWidget) -> None:
        """表高精确贴合内容：固定行高，表高 = 表头 + 全部行 + 边框（行数定死后调用、终身不变）。"""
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

    def make_table(headers, n_rows: int, bold_last: bool = False) -> QTableWidget:
        """统一表格配置：隐藏行头、只读、第 0 列贴合内容其余等宽、「—」占位、可选末行加粗、定高。"""
        table = QTableWidget(n_rows, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        for c in range(1, len(headers)):
            header.setSectionResizeMode(c, QHeaderView.Stretch)
        for r in range(n_rows):
            for c in range(len(headers)):
                table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
        if bold_last:                                    # 汇总行加粗，与数据行区分
            for c in range(len(headers)):
                cell = table.item(n_rows - 1, c)
                font = cell.font()
                font.setBold(True)
                cell.setFont(font)
        fit_table_height(table)
        return table

    class _QuietPage(QWebEnginePage):
        """静音网页页：吞掉 meshcat 页面的 JS 控制台消息（STL 加载告警刷屏无行动价值）。"""

        def javaScriptConsoleMessage(self, level, message, line, source) -> None:
            """覆写为空：不转发任何 JS 控制台消息。"""
            pass

    class MeshcatPanel(QWidget):
        """URDF 真实外观的 3D 视图面板（QWebEngineView 内嵌 meshcat）；任一步失败降级为提示 QLabel。"""

        def __init__(self, arm, model: str, parent=None):
            """构建 meshcat 场景并嵌入网页视图；失败降级。

            :param arm: 离线 JoyArm 对象（提供 pin_model 与 home_arm）。
            :param model: 型号名（= robot_model/<型号>/ 目录名）。
            """
            super().__init__(parent)
            self._viz = None                             # MeshcatVisualizer（构建成功时持有）
            self._server_proc = None                     # meshcat-server 子进程（收尾终止用）
            self.view = None                             # QWebEngineView（构建成功时持有）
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

    class TrajTestWindow(QMainWindow):
        """trajectory 交互测试主窗口：启动检查填两表并回放 3D；「计算」按输入全量重算 + 重播。"""

        SEQ_HEADERS = ("τ (s)", "cubic q (rad)", "cubic dq (rad/s)")
        CHECK_HEADERS = ("节", "检查项", "结论", "数值 / 详情")

        def __init__(self, arm, model: str):
            """构建窗口并完成启动检查（毫秒级同步执行）。

            :param arm: 离线 JoyArm 对象（仅取域信息、home_arm、软限位与 pin_model）。
            :param model: 型号名。
            """
            super().__init__()
            self._arm = arm
            self._model = model
            self._home = np.asarray(arm.home_arm, dtype=float)  # 起点位形 / 无效目标回退基准
            self._soft = arm.joint_limits_soft_arm       # 随机用例采样域
            self._counter = _WarnCounter()               # 规划器告警计数器（检查期间由 run_all_checks 挂载）
            self._q_goal = default_goal(self._home)      # 当前生效目标 q
            self._T = T_DEMO                             # 当前生效段时长 T（s）
            self._res = None                             # 最近一次 run_all_checks 结果
            # 检查项条数与输入无关（条数只随 REGISTRY 成员数定）：以默认输入预跑一次定结论表行数（毫秒级）
            self._n_checks = len(flatten_checks(
                run_all_checks(self._model, self._home, self._soft, self._q_goal, self._T, self._counter)))
            self._replay_planner = None                  # 3D 回放用 cubic 实例（每次重播新建）
            self._replay_t0 = 0.0                        # 回放起始时刻（Unix 秒）
            self._replay_timer = QTimer(self)            # 回放定时器（按 REPLAY_HZ 逐帧采样）
            self._replay_timer.setInterval(int(round(1000 / REPLAY_HZ)))
            self._replay_timer.timeout.connect(self._on_replay_tick)
            self.setWindowTitle(f"trajectory 轨迹规划交互测试（{model}）")
            self.resize(1500, 920)
            print("=" * 78)
            print(f"trajectory 轨迹规划交互测试：型号 {model}（离线，无需硬件）")
            print(f"   traj 域已加载：{arm.get_traj_solvers()}，默认激活：{arm.get_activated_traj_solver()}")
            print(f"   n_arm={arm.n_arm}，home_arm={fmt_vec(self._home)}；REGISTRY 全成员直接实例化 + StubArm")
            self._build_ui()
            self._recompute_all(verbose=True)

        # ---------------- UI 构建 ----------------
        def _build_ui(self) -> None:
            """左 meshcat 3D，右滚动栏：输入组 + 采样序列表 + 边界与对比结论表 + 弹性留白。"""
            central = QWidget()
            self.setCentralWidget(central)
            h = QHBoxLayout(central)
            self.meshcat_panel = MeshcatPanel(self._arm, self._model, self)
            h.addWidget(self.meshcat_panel, 3)
            right = QWidget()
            rv = QVBoxLayout(right)
            rv.addWidget(self._build_input_group())
            self.seq_table = make_table(self.SEQ_HEADERS, N_SAMPLE + 2)  # 11 点 + 越末钳位行
            rv.addWidget(self._wrap("采样序列表（cubic，起点 home / dq0，终点目标 q / dq1）", self.seq_table))
            self.check_table = make_table(self.CHECK_HEADERS, self._n_checks + 1, bold_last=True)  # +汇总行
            rv.addWidget(self._wrap("边界与对比结论表", self.check_table))
            rv.addStretch(1)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidget(right)
            h.addWidget(scroll, 5)

        @staticmethod
        def _wrap(title: str, table: QTableWidget) -> QGroupBox:
            """把表格装入带标题的 QGroupBox。"""
            box = QGroupBox(title)
            QVBoxLayout(box).addWidget(table)
            return box

        def _build_input_group(self) -> QGroupBox:
            """输入区：目标 q（逗号分隔）+ 时长 T +「计算」按钮 + 提示标签 + 回放状态标签。"""
            box = QGroupBox("目标输入")
            v = QVBoxLayout(box)
            row = QHBoxLayout()
            row.addWidget(QLabel(f"目标 q（{self._arm.n_arm} 个，rad）:"))
            self.q_edit = QLineEdit(", ".join(f"{v:g}" for v in self._q_goal))
            self.q_edit.setToolTip("单位弧度，逗号分隔；非法输入红字提示且不刷新")
            row.addWidget(self.q_edit, 1)
            row.addWidget(QLabel("时长 T（s）:"))
            self.t_edit = QLineEdit(f"{self._T:g}")
            self.t_edit.setToolTip(f"取值范围 [{T_MIN_INPUT:g}, {T_MAX_INPUT:g}] s")
            self.t_edit.setFixedWidth(80)
            row.addWidget(self.t_edit)
            self.calc_btn = QPushButton("计算")
            self.calc_btn.clicked.connect(self._on_compute)
            row.addWidget(self.calc_btn)
            v.addLayout(row)
            self.hint = QLabel("启动检查完成（默认目标）；修改目标 q / T 后点击「计算」全部重算并重播 3D 轨迹。")
            self.hint.setWordWrap(True)
            v.addWidget(self.hint)
            self.replay_label = QLabel("3D 回放：—")
            v.addWidget(self.replay_label)
            return box

        # ---------------- 全量重算（启动与「计算」同一路径） ----------------
        def _recompute_all(self, verbose: bool = True) -> None:
            """按当前目标 q 与 T 重算全部检查（与输入无关者一并重算防过期）→ 填两表 → 重播 3D。"""
            t0 = time.perf_counter()
            self._res = run_all_checks(self._model, self._home, self._soft, self._q_goal, self._T, self._counter)
            self._fill_seq_rows()
            flat = self._fill_check_rows()
            ok_n = sum(1 for _, rec in flat if rec["ok"])
            if verbose:
                for sec, rec in flat:
                    print(f"   [{'✅' if rec['ok'] else '❌'}] {sec} {rec['name']}")
            print(f"   {'启动检查' if verbose else '重算'}完成：断言统计 {ok_n}/{len(flat)} 项通过，"
                  f"用时 {time.perf_counter() - t0:.3f} s")
            self._start_replay()

        def _fill_seq_rows(self) -> None:
            """填采样序列表：逐行 τ、cubic q、cubic dq。"""
            for r, (lbl, q, dq) in enumerate(self._res["cubic"]["seq"]):
                self._set_cell(self.seq_table, r, 0, lbl)
                self._set_cell(self.seq_table, r, 1, fmt_vec(q))
                self._set_cell(self.seq_table, r, 2, fmt_vec(dq))

        def _fill_check_rows(self) -> list:
            """填结论表：逐断言（节/检查项/结论/详情）+ 末行断言统计；返回展开的断言列表。"""
            flat = flatten_checks(self._res)
            if len(flat) != self._n_checks:              # 行数终身不变的前提被破坏：显性报错
                raise RuntimeError(f"traj_test.py - _fill_check_rows：断言条数 {len(flat)} ≠ 表行数 {self._n_checks}")
            for r, (sec, rec) in enumerate(flat):
                self._set_cell(self.check_table, r, 0, sec)
                self._set_cell(self.check_table, r, 1, rec["name"])
                self._set_cell(self.check_table, r, 2, "通过" if rec["ok"] else "未通过")
                self._set_cell(self.check_table, r, 3, rec["detail"] or "—")
            ok_n = sum(1 for _, rec in flat if rec["ok"])
            r = len(flat)
            self._set_cell(self.check_table, r, 0, "汇总")
            self._set_cell(self.check_table, r, 1, f"断言统计：{ok_n}/{len(flat)} 项通过")
            self._set_cell(self.check_table, r, 2, "全部通过" if ok_n == len(flat) else "存在未通过项")
            self._set_cell(self.check_table, r, 3, f"目标 q={fmt_vec(self._q_goal)}，T={self._T:g} s")
            return flat

        @staticmethod
        def _set_cell(table: QTableWidget, row: int, col: int, text: str) -> None:
            """写单元格文本，悬浮提示同文本（长文本被列宽截断时可查看全文）。"""
            item = table.item(row, col)
            item.setText(text)
            item.setToolTip(text)

        # ---------------- 3D 轨迹回放 ----------------
        def _start_replay(self) -> None:
            """新建 cubic 实例按当前目标规划（起点 home/dq0），启动定时器逐帧 sample(t)→display(q)。"""
            self._replay_timer.stop()
            if not self.meshcat_panel.available:
                self.replay_label.setText("3D 回放：视图不可用，已跳过")
                return
            st = self._res["setup"]
            cls = REGISTRY.get(CUBIC_NAME)                # 回放固定用域内既有 cubic 实现
            if cls is None:
                self.replay_label.setText("3D 回放：cubic 规划器不在 REGISTRY，已跳过")
                return
            stub = StubArm(self._home)
            stub.set_state(st["q0"], st["dq0"])
            self._replay_planner = cls()
            self._replay_t0 = time.time()
            self._replay_planner.plan(stub, TrajFrame(time=self._replay_t0 + self._T, q=st["q_goal"], dq=st["dq1"]))
            self._replay_timer.start()

        def _on_replay_tick(self) -> None:
            """回放一帧：按当前绝对时刻采样并刷新 3D；到达 τ=T 再保持 REPLAY_HOLD 后停止。"""
            t = time.time()
            fr = self._replay_planner.sample(t)
            self.meshcat_panel.display(fr.q)
            tau = t - self._replay_t0
            if tau >= self._T + REPLAY_HOLD or not self.meshcat_panel.available:
                self._replay_timer.stop()
                self.replay_label.setText(f"3D 回放：完成（T = {self._T:g} s，{REPLAY_HZ} Hz）")
            else:
                self.replay_label.setText(f"3D 回放中：τ = {min(tau, self._T):.2f} / {self._T:g} s")

        def stop_replay(self) -> None:
            """停止回放定时器（收尾用）。"""
            self._replay_timer.stop()

        # ---------------- 「计算」按钮 ----------------
        def _on_compute(self) -> None:
            """解析目标 q 与 T（非法 → 红字提示、不刷新）→ 全量重算 + 重播。"""
            q, err = self._parse_q(self.q_edit.text())
            T, err_t = self._parse_t(self.t_edit.text())
            if q is None or T is None:
                self.hint.setStyleSheet("color: #dc2626;")
                self.hint.setText(f"输入非法：{err or err_t}（表格与 3D 视图均不刷新）")
                return
            self._q_goal, self._T = q, T
            self._recompute_all(verbose=False)
            self.hint.setStyleSheet("")
            self.hint.setText(f"已按目标 q = {fmt_vec(q)}、T = {T:g} s 全部重算并重播 3D 轨迹")

        def _parse_q(self, text: str) -> tuple:
            """解析目标 q → (q, 错误说明)；合法要求个数 = n_arm 且全为有限数。"""
            parts = [s for s in text.replace("，", ",").replace(" ", "").split(",") if s]
            try:
                vals = [float(s) for s in parts]
            except ValueError:
                return None, "目标 q 存在无法识别为数字的内容"
            if len(vals) != self._arm.n_arm:
                return None, f"目标 q 个数须为 {self._arm.n_arm}，实际 {len(vals)}"
            q = np.asarray(vals, dtype=float)
            if not bool(np.all(np.isfinite(q))):
                return None, "目标 q 含非有限数值（NaN/inf）"
            return q, ""

        @staticmethod
        def _parse_t(text: str) -> tuple:
            """解析时长 T → (T, 错误说明)；合法要求有限且位于 [T_MIN_INPUT, T_MAX_INPUT]。"""
            try:
                T = float(text.strip())
            except ValueError:
                return None, "时长 T 无法识别为数字"
            if not (np.isfinite(T) and T_MIN_INPUT <= T <= T_MAX_INPUT):
                return None, f"时长 T 须在 [{T_MIN_INPUT:g}, {T_MAX_INPUT:g}] s 内"
            return T, ""

    def new_qapp() -> QApplication:
        """创建 QApplication；AA_ShareOpenGLContexts 须在构造之前设置（WebEngine 要求）。"""
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
        return QApplication(sys.argv)

    def dispose_window(win: TrajTestWindow) -> None:
        """销毁主窗口：停回放 → 回收 3D 视图与 meshcat-server → 删窗口 → 冲刷延迟删除。

        WebEnginePage 须先于 QApplication 析构，否则可能段错误；不在事件循环内时
        deleteLater 不自动执行，故显式 sendPostedEvents(DeferredDelete) 数轮覆盖级联删除。
        """
        win.stop_replay()
        win.meshcat_panel.shutdown()
        win.close()
        win.deleteLater()
        for _ in range(3):
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            QApplication.processEvents()


# ============================================================
# 收尾与命令行入口
# ============================================================
def close_quiet(arm) -> None:
    """离线收尾并静默既有「未连接」类告警（临时屏蔽 WARNING 及以下，收尾后恢复）。"""
    logging.disable(logging.WARNING)
    try:
        arm.close()                                      # 离线收尾（幂等）
    finally:
        logging.disable(logging.NOTSET)


def main() -> None:
    """命令行入口：python test/traj_test.py <型号> [--headless]；缺型号打印用法 + listArm() 并退出码 1。"""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]  # 位置参数（型号）
    if not args:
        print("用法：uv run python test/traj_test.py <型号> [--headless]")
        print("示例：uv run python test/traj_test.py rebot_arm_b601_dm --headless")
        print(f"可用型号：{listArm()}")
        sys.exit(1)
    model = args[0]
    arm = joyArm(model)                                  # 离线创建；型号非法由 joyArm 自行抛错
    if HEADLESS:
        ok = run_headless(arm, model)
        close_quiet(arm)
        sys.exit(0 if ok else 1)                         # 0 = 全部通过，1 = 任一未过
    app = QApplication.instance() or new_qapp()
    win = TrajTestWindow(arm, model)
    win.show()
    print("窗口已显示：左侧 3D 回放 cubic 轨迹；右侧修改目标 q / T 并点击「计算」全部重算。")
    app.exec()
    dispose_window(win)                                  # 视图/窗口先于 QApplication 销毁
    close_quiet(arm)


if __name__ == "__main__":
    main()
