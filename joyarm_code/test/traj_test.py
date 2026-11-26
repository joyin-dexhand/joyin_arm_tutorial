"""
==============================================================================
trajectory 轨迹规划测试（GUI / --headless 双形态）
==============================================================================
【功能概要】
    轨迹规划域的离线测试工具，不连硬件即可运行，两形态共用同一批检查函数、结论一致；
    测试面向基类 TrajPlanner 的通用契约（不针对任何具体规划器实现），被测成员遍历
    REGISTRY 全部注册名——新注册成员无需编辑本脚本即自动纳入全部检查：
      - GUI 形态（默认，给人看）：
          启动即完成全部检查并填「成员表 + 契约矩阵」（检查与「计算」输入解耦，此后不重跑）；
          右侧选规划器（REGISTRY 成员下拉）+ 输入目标 TrajFrame 帧（q/dq/ddq 与时长 T），
          点「计算」自当前 t 规划并采样至目标帧终点 t：
            三维图绘制末端位置轨迹与沿程姿态轴架（整条 T 矩阵轨迹），
            关节位置/速度/加速度三组曲线分组其下（T_min 拓展段以灰虚线标出请求到达时刻）；
          左侧 3D 视图与曲线游标按当前时间戳实时回放；起点链式衔接——上段终点即本段起点。
      - headless 形态（--headless，给 agent 看）：纯命令行，不创建窗口与 3D 视图，
          按 ①~③ 分节打印检查明细，末节「分析结论」给出契约矩阵与断言统计，退出码 0 全过 / 1 有未过。

【原理简介】
    规划器把"带到达时刻的目标"加工成随时间变化的参考轨迹：plan(arm, target) 目标变更才重新规划
    （起点从已发布参考续接，没有可用参考时取机械臂当前状态）并把轨迹缓存于对象内，目标非 None、未变更
    且实测仍在已发布参考上则沿用、不重规划（空目标 None 同样沿用：每段只规划一次、保持当前位置）；
    sample(t) 按绝对时刻取回该时刻的轨迹帧 TrajFrame。三节检查：
      ① 测试环境：型号加载、TrajFrame 字段与规划起点说明；
      ② 通用契约：REGISTRY 全成员逐个构造（已配置走型号 yaml 条目参数、未配置走缺省无参），
         每成员 7 项断言——构造为基类实例、未规划先采样抛受控异常（RuntimeError/ValueError）、
         适用目标形态探测
         （按序试探单帧关节 / 两帧关节链 / 两帧位姿链 / 三帧位姿链 / 单帧位姿，命中 = plan
         返回 True 且末帧采样显著离开 home）、采样序列有限、终点保持、无效目标受控、多帧重复规划受控；
      ③ 分析结论：成员 × 契约项矩阵 + 断言统计（观察行不计统计分母）。
    二分机制：构造抛错、产物非基类实例或形态探测无命中时——已配置进型号 yaml 的成员记断言失败，
    未配置的成员记观察行（本型号不适用），且不再跑该成员其余契约。
    没有可用参考时起点取自 arm.get_state_arm() 的 (q, dq)（取不到则本次规划失败：不发布、返回 False），
    故以接口同名的鸭子替身 StubArm 向全部成员提供确定起点。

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
    GUI 形态：控制台打印检查汇总后弹出窗口，左侧 3D 按当前时刻实时回放，
        右侧三维末端位姿轨迹 + 关节 θ/θ̇/θ̈ 曲线组与成员表、契约矩阵填好。
    headless 形态：①~③ 三节控制台输出 + 契约矩阵 + 断言统计行，退出码 0 = 全部通过。
==============================================================================
"""

import logging                                           # 捕获规划器告警（多帧重复规划次数观察）+ 收尾静默既有告警
import sys                                               # 命令行参数解析与模块搜索路径注入
import time                                              # 目标到达时刻与采样时刻（Unix 绝对秒）
import unicodedata                                       # 终端显示宽度（全角字符占 2 列）保证表格对齐
from pathlib import Path                                 # URDF 路径与仓库路径的跨平台处理

import numpy as np                                       # 数值计算：向量构造与数值断言
import yaml                                              # 解析型号 yaml 的 robotics.trajectory 段（构造参数）

HEADLESS = "--headless" in sys.argv                      # 顶层预解析：True 时零 Qt 导入（meshcat 系传递依赖）

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 未安装 joyarm_core 时也可直接运行
from joyarm_core import JointState, TrajFrame, joyArm, listArm  # 数据类 + 离线创建入口 + 型号清单
from joyarm_core.robotics.trajectory import REGISTRY, TrajPlanner  # 轨迹域：注册表（被测成员来源）+ 基类

# ============================================================
# 全局常量（规模/阈值可微调）
# ============================================================
T_DEMO = 2.0                                             # 默认段时长 T（s）：目标时刻 = 规划时刻 + T
T_MIN_INPUT = 0.1                                        # GUI 输入 T 下限（s）：过短则 plan 前已过期
T_MAX_INPUT = 30.0                                       # GUI 输入 T 上限（s）：控制 3D 回放时长
N_SAMPLE = 10                                            # [t0, t0+T] 均匀分段数（序列 11 点 + 1 行越末钳位行）
DQ0_DEMO = 0.05                                          # 演示起点关节速度 dq0（rad/s，全关节同值）
DQ1_DEMO = 0.02                                          # 演示目标终点关节速度 dq1（rad/s，全关节同值）
DEPART_TOL = 1e-3                                        # 形态探测命中阈（关节 rad / 位姿 m）：末帧采样离开 home
                                                         # 的最小幅，区分"保持恒定"的无效形态
HOLD_TOL = 1e-6                                          # 终点保持最大绝对误差（同 robotics_check TOL_TRAJ_END 口径）
HOLD_OFFSETS = (10.0, 60.0)                              # 超末保持检查的采样偏移（s，相对 t0+T）
REPLAY_HZ = 30                                           # GUI 3D 回放采样率（Hz）：每帧 sample(t)→display(q)
REPLAY_HOLD = 0.5                                        # 回放到达（τ=1）后再保持的时长（s）
N_PLOT_SAMPLE = 200                                      # 「计算」后 [t0, t_end] 曲线采样点数（绘制密度）
N_POSE_FRAME = 15                                        # 三维位姿图沿程姿态轴架个数（等距取点，含起终）
POSE_FRAME_SCALE = 0.08                                  # 姿态轴架臂长 = 轨迹最大边长 × 此比例（自适应尺度）
ROW_H = 26                                               # 表格固定行高（px）：表高 = 表头 + 行数 × 行高
CONFIG_DIR = Path(__file__).resolve().parents[1] / "joyarm_core" / "config"  # 型号 yaml 目录（构造参数来源）
PACING_KEYS = ("name", "plan_hz", "ctrl_hz")             # yaml 条目中不传构造器的键：选型名 + 起搏键
CORE_LOGGER = "joyarm_core"                              # 包级 logger：各规划器模块 logger 均在其下（含新成员）

TRAJFRAME_FIELDS = (                                     # ① TrajFrame 九字段表（utils/types.py）
    ("time", "float", "绝对时间戳（Unix 秒）"), ("pose", "Pose", "末端位姿参考（笛卡尔任务）"),
    ("twist", "Twist", "末端速度参考"), ("accel", "Accel", "末端加速度参考"),
    ("wrench", "Wrench", "末端力/力矩参考"), ("q", "ndarray (n,)", "关节位置参考（rad）"),
    ("dq", "ndarray (n,)", "关节速度参考（rad/s）"), ("ddq", "ndarray (n,)", "关节加速度参考（rad/s²）"),
    ("tau", "ndarray (n,)", "前馈力矩参考（N·m）"),
)
CONTRACT_ITEMS = (                                       # ②③ 通用契约 7 项（列名, 判据）：顺序即每成员断言顺序
    ("构造", "型号 yaml 已配置则用其条目参数（剥离起搏键），否则缺省无参；构造成功且为 TrajPlanner 实例"),
    ("未规划先采样", "未 plan 先 sample 抛受控异常（RuntimeError 或 ValueError，其他类型或静默返回即未通过）"),
    ("适用目标形态", "按序试探 [单帧关节, 两帧关节链, 两帧位姿链, 三帧位姿链, 单帧位姿]，至少一种形态 "
                    f"plan 返回 True 且末帧采样显著离开 home（阈 {DEPART_TOL:.0e}）"),
    ("采样有限", f"[t0, t0+T] {N_SAMPLE + 1} 点网格 + 越末 1 点：帧含 q 则 (n,) 有限、含 pose 则 "
                "position(3,)/orientation(4,) 有限（两者均 None 不合规），非 None 的 dq/ddq/tau 均 (n,) 有限"),
    ("终点保持", f"到达后 +{HOLD_OFFSETS[0]:.0f}s/+{HOLD_OFFSETS[1]:.0f}s 采样与终点状态最大偏差 ≤ {HOLD_TOL:.0e}"
                "（关节目标比目标 q、位姿目标比目标 pose 位置；输出域与目标域交叉时比首检查点帧）"),
    ("无效目标", "五类无效目标返 bool 或抛 ValueError（其他异常即未通过），且其后采样仍合规"),
    ("多帧重复规划", "同一多帧目标对象重复 plan 3 次均受控处理（返 bool 或受控异常）；告警次数如实记录"
                    "（目标非 None、未变更且仍在已发布参考上则沿用、不重规划）"),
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


def record(name: str, ok, detail: str = "", key: str = "") -> dict:
    """构造一条断言记录（两形态共用的结构化结果单元）。

    :param ok: True 通过 / False 未通过 / None 观察行（未配置成员的不适用项，不计断言统计分母）。
    :param key: 关键数值短文本（如 "1.2e-16"、"告警 1 次"），供契约矩阵单元格显示；缺省为空。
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


# ============================================================
# 鸭子替身与告警计数器
# ============================================================
class StubArm:
    """鸭子替身机械臂：只实现各规划器 plan 所需的最小接口（与 JoyArm 公开接口同名）。

    三个运动学转发方法签名对齐 JoyArm 门面原生形态（solve_fkine/get_jac 含 frame、
    solve_ikine 另含 **kw）——新成员按门面签名显式传 frame 调用同样可用，不会
    在 plan 内抛 TypeError 而被误判「形态探测无命中」。只读 home_arm 的成员直接取
    维度校验与期望基准；读起点型成员另调 get_state_arm() 取 (q, dq)（起点加速度再经
    getattr(st, "ddq") 读取）——离线真机该接口返回 None，故以本替身向全部被测
    成员提供确定起点。
    """

    def __init__(self, home_arm, kin=None) -> None:
        """以真实 home 位形构造替身：当前状态置于 home、零速度。

        :param kin: 离线 JoyArm 对象（提供 solve_fkine/solve_ikine/get_jac 运动学门面转发；
                    位姿目标成员的 plan 起点/IK 依赖它，两构造处均传入）。
        """
        self.home_arm = np.asarray(home_arm, dtype=float).copy()  # home 位形（维度校验与测试期望的基准）
        self._st = JointState(q=self.home_arm.copy(), dq=np.zeros_like(self.home_arm))  # 状态快照
        self._kin = kin                                   # 运动学门面来源（None 时转发方法不可用）

    def get_state_arm(self) -> JointState:
        """返回内部关节状态快照（读起点型规划器的 plan 以其 q/dq[/ddq] 为起点）。"""
        return self._st

    def solve_fkine(self, q=None, frame=None):
        """正运动学转发（q 缺省取替身当前位形，frame 原样透传、由门面解析缺省帧）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.solve_fkine：未注入运动学门面（kin=None）")
        return self._kin.solve_fkine(self._st.q if q is None else q, frame)

    def solve_ikine(self, pose, frame=None, q0=None, **kw):
        """逆运动学转发（q0 缺省取替身当前位形，规避离线真机无快照；frame 与 **kw 透传）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.solve_ikine：未注入运动学门面（kin=None）")
        return self._kin.solve_ikine(pose, frame=frame, q0=self._st.q if q0 is None else q0, **kw)

    def get_jac(self, q=None, frame=None):
        """雅可比转发（q 缺省取替身当前位形，frame 原样透传、由门面解析缺省帧）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.get_jac：未注入运动学门面（kin=None）")
        return self._kin.get_jac(self._st.q if q is None else q, frame)

    def set_state(self, q, dq, ddq=None) -> None:
        """设定替身当前状态：位形 q、关节速度 dq，可选关节加速度 ddq（起点加速度）。

        真机 JointState 无 ddq 字段，需要起点加速度的成员以 getattr(st, "ddq", None) 读取、
        缺省取 0；JointState 为无 slots 的 dataclass，可直接在其快照上动态挂/删 ddq 属性——
        ddq=None 时删除已挂属性即还原「真机无该字段」形态，保证各检查的起点口径确定。
        """
        self._st.q = np.asarray(q, dtype=float).copy()
        self._st.dq = np.asarray(dq, dtype=float).copy()
        if ddq is None:
            if hasattr(self._st, "ddq"):
                del self._st.ddq                     # 还原无该字段的真机形态（缺省起点加速度取 0）
        else:
            self._st.ddq = np.asarray(ddq, dtype=float).copy()


class _WarnCounter(logging.Handler):
    """joyarm_core 包级 logger 上的告警计数器：缓存 WARNING 消息文本，记录多帧重复规划的告警次数。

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


# ============================================================
# 检查 ②：通用契约（REGISTRY 全成员逐个构造 + 每成员 7 项契约，面向基类）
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

    合规 = TrajFrame、time 有限；q 与 pose 至少一项有效——q 须 (n,) 有限、pose 须
    position(3,)/orientation(4,) 有限（两域均 None 即不合规）；非 None 的 dq/ddq/tau
    须 (n,) 有限（缺失合法，该域未提供）。
    """
    if not isinstance(fr, TrajFrame):
        return f"返回 {type(fr).__name__}（非 TrajFrame）"
    if fr.time is None or not np.isfinite(float(fr.time)):
        return "time 缺失或非有限"
    if fr.q is None and fr.pose is None:
        return "q 与 pose 均为 None"
    fields = [("q", fr.q, (n,)), ("dq", fr.dq, (n,)),
              ("ddq", fr.ddq, (n,)), ("tau", fr.tau, (n,))]
    if fr.pose is not None:                              # 含 pose 的帧：position/orientation 两分量必填
        fields += [("pose.position", fr.pose.position, (3,)),
                   ("pose.orientation", fr.pose.orientation, (4,))]
    for name, val, shape in fields:
        if val is None:
            if name.startswith("pose"):                  # pose 已给出但缺分量：不合规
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


def plan_handled(inst, stub, target) -> tuple:
    """受控处理判定：plan 返回 bool 或抛 ValueError 明确拒绝视为受控 → (是否受控, 形态摘要)。"""
    try:
        ret = inst.plan(stub, target)
    except ValueError:
        return True, "抛 ValueError"                     # 明确拒绝：子类模板允许的形态
    except Exception as e:                               # 其他异常（AttributeError/TypeError 等）：未受控
        return False, f"抛 {type(e).__name__}"
    return isinstance(ret, (bool, np.bool_)), f"返 {ret!r}"


def goal_battery(stub: StubArm, q_goal, dq1, T: float) -> list:
    """构造五类适用目标形态的探测序列 → [(形态名, 位姿形态?, 末帧参考, 目标构造器)]。

    目标构造器接收锚定时刻 t_pre 返回该形态目标（到达时刻随锚定刷新，位形/位姿固定）：
    两帧链中途点取 (home+q_goal)/2 于 T/2、三帧链中途点取 0.4/0.7 档；位姿形态目标的位姿
    均取 fkine(位形)（保证可达，供 IK 闭环类成员驱动）；单帧关节目标含 q=q_goal 与 dq=dq1。
    """
    home = np.asarray(stub.home_arm, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    pose_mid = stub.solve_fkine(home + 0.5 * (q_goal - home))  # 两帧位姿链中途位姿（T/2 处）
    pose_m1 = stub.solve_fkine(home + 0.4 * (q_goal - home))   # 三帧位姿链中途位姿一（0.4 档）
    pose_m2 = stub.solve_fkine(home + 0.7 * (q_goal - home))   # 三帧位姿链中途位姿二（0.7 档）
    pose_goal = stub.solve_fkine(q_goal)                       # 末帧目标位姿（终点保持基准之一）
    return [
        ("单帧关节", False, q_goal,
         lambda t: TrajFrame(time=t + T, q=q_goal, dq=dq1)),
        ("两帧关节链", False, q_goal,
         lambda t: [TrajFrame(time=t + 0.5 * T, q=(home + q_goal) / 2.0),
                    TrajFrame(time=t + T, q=q_goal, dq=dq1)]),
        ("两帧位姿链", True, pose_goal,
         lambda t: [TrajFrame(time=t + 0.5 * T, pose=pose_mid),
                    TrajFrame(time=t + T, pose=pose_goal)]),
        ("三帧位姿链", True, pose_goal,
         lambda t: [TrajFrame(time=t + T / 3, pose=pose_m1),
                    TrajFrame(time=t + 2 * T / 3, pose=pose_m2),
                    TrajFrame(time=t + T, pose=pose_goal)]),
        ("单帧位姿", True, pose_goal, lambda t: TrajFrame(time=t + T, pose=pose_goal)),
    ]


def probe_goal_form(inst, stub: StubArm, battery: list, T: float, home_pos) -> tuple:
    """按序试探五类目标形态 → (首个命中项, 探测摘要)；无命中时首项为 None。

    命中 = plan 返回 True 且末帧目标时刻采样显著离开 home——关节输出取 max|q−home|、
    位姿输出取与 home 末端位置的距离（阈 DEPART_TOL，用于区分"无效保持恒定"的形态）；
    plan 或采样抛错、plan 返非 True、偏离不达标均视为该形态未命中，继续下一形态。

    :return: 命中项 (形态名, 位姿形态?, 末帧参考, 目标构造器, 锚定时刻)——锚定时刻供后续
        采样有限/终点保持检查复用（命中即已在该实例上发布有效规划，无需重发）。
    """
    home, n = stub.home_arm, len(stub.home_arm)
    for form, is_pose, end_ref, build in battery:
        stub.set_state(home, np.zeros(n))                # 每次试探前复位替身实时状态（口径确定、互不污染）
        t_pre = time.time()                              # 锚定时刻（plan 之前捕获）
        try:
            if inst.plan(stub, build(t_pre)) is not True:
                continue                                 # plan 拒绝或失败：该形态未命中
            fr = inst.sample(t_pre + T)                  # 末帧目标时刻采样（命中判据的采样点）
            if fr.q is not None:                         # 关节输出域：比 max|q−home|
                depart = float(np.max(np.abs(np.asarray(fr.q, dtype=float) - home)))
            elif fr.pose is not None:                    # 位姿输出域：比与 home 末端位置的距离
                depart = float(np.linalg.norm(np.asarray(fr.pose.position, dtype=float) - home_pos))
            else:
                depart = -1.0                            # 两域皆缺：视为未离开 home
            if depart > DEPART_TOL:
                return (form, is_pose, end_ref, build, t_pre), \
                    f"{form} 命中（plan 返 True，末帧离开 home {depart:.3f}）"
        except Exception:                                # 该形态 plan/采样抛错：未命中，继续下一形态
            continue
    return None, "五类形态均未命中（无 plan 返 True 且末帧离开 home 的形态）"


def generic_checks(name: str, inst, stub: StubArm, q_goal, dq1, T: float, counter: _WarnCounter,
                   configured: bool) -> tuple:
    """单成员通用契约后 6 项（构造项由 check_contract 记录）：口径只取基类与子类模板的成文契约。

    命中成员恒返回 6 条记录（前项失败不提前返回，后项按实际行为自然判定）；目标形态探测
    无命中时按二分机制截断——已配置成员记断言失败、未配置成员记观察行（ok=None，不计
    断言统计分母），其后契约项不再执行（矩阵行缺项由 matrix_rows 补「—」）。

    :param name: 注册名（断言名前缀）；:param inst: 刚构造、尚未 plan 的实例。
    :param stub: 鸭子替身（提供确定起点与 fkine/ikine 门面转发）。
    :param q_goal: 目标位形（位姿形态目标经 fkine(q_goal) 构造，保证可达）。
    :param dq1: 终点速度（关节形态末帧携带）；:param T: 段时长（s）。
    :param counter: 告警计数器；:param configured: 是否配置于型号 yaml（二分机制判据）。
    :return: (断言记录列表, 适用形态结论文本)——后者供成员表「适用形态」列显示。
    """
    home, n = stub.home_arm, len(stub.home_arm)
    home_pos = np.asarray(stub.solve_fkine(home).position, dtype=float)  # home 末端位置（探测基准）
    battery = goal_battery(stub, q_goal, dq1, T)
    # 断言 b：未规划先采样须抛受控异常（须先于该成员任何 plan 执行）——RuntimeError 为
    # 现有规划器的库内约定但未在基类成文，新成员以 ValueError 明确拒绝亦视为受控
    checks = [expect_raise(f"{name}：未 plan 先 sample 抛受控异常（RuntimeError/ValueError）",
                           (RuntimeError, ValueError), lambda: inst.sample(time.time()))]
    # 断言 c：适用目标形态探测——按序试探 battery，首个 plan 返 True 且末帧显著离开 home 者命中
    hit, note = probe_goal_form(inst, stub, battery, T, home_pos)
    if hit is None:                                      # 无命中：二分截断（已配置失败 / 未配置观察）
        why = "已配置于 yaml，记断言失败" if configured else "未配置于本型号 yaml，记观察行（不适用）"
        checks.append(record(f"{name}：适用目标形态探测（至少一种形态 plan 返 True 且末帧离开 home）",
                             False if configured else None, f"{note}；{why}",
                             "无命中" if configured else "不适用"))
        return checks, "本型号不适用（形态探测无命中）" if not configured else "形态探测无命中"
    form, is_pose, end_ref, build, t_pre = hit
    checks.append(record(f"{name}：适用目标形态探测（{form} 命中，plan 返 True 且末帧离开 home）",
                         True, note, form))
    # 断言 d：采样序列 [t_pre, t_pre+T] 均匀网格 + 越末 1 点，逐帧按 q/pose 输出域判合规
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
    # 断言 e：终点保持——基准按命中形态与实际输出域联合判定：关节目标比目标 q、位姿形态·
    # 位姿输出比目标 pose 位置、位姿形态·纯关节输出与关节目标·位姿输出比首检查点帧
    # （自保持分支基准取 t₀+T+首偏移时刻的采样：成员因 T_min 拓展实际到达晚于 t₀+T 时，
    #   t₀+T 帧仍在飞行、以其为基准会误红；到达性由比目标的两支与形态探测断言承载）
    offs = "/".join(f"+{off:.0f}s" for off in HOLD_OFFSETS)
    item = f"{name}：到达时刻后保持终点（偏差 ≤ {HOLD_TOL:.0e}）"
    try:
        fr_end = inst.sample(t_pre + T)                  # 请求到达时刻帧（输出域判定基准）
        if is_pose and fr_end.pose is not None:
            item = f"{name}：到达时刻后保持终点（pose 位置与目标偏差 ≤ {HOLD_TOL:.0e}）"
            ref, pick = np.asarray(end_ref.position, dtype=float), lambda fr: fr.pose.position
        elif is_pose:
            item = f"{name}：终点保持（q 与首检查点帧偏差 ≤ {HOLD_TOL:.0e}）"
            fr_ref = inst.sample(t_pre + T + HOLD_OFFSETS[0])   # 自保持基准：首检查点时刻采样
            ref, pick = np.asarray(fr_ref.q, dtype=float), lambda fr: fr.q
        elif fr_end.q is not None:
            item = f"{name}：到达时刻后保持终点（q 与目标 q 偏差 ≤ {HOLD_TOL:.0e}）"
            ref, pick = np.asarray(q_goal, dtype=float), lambda fr: fr.q
        else:
            item = f"{name}：终点保持（pose 位置与首检查点帧偏差 ≤ {HOLD_TOL:.0e}）"
            fr_ref = inst.sample(t_pre + T + HOLD_OFFSETS[0])   # 自保持基准：首检查点时刻采样
            ref, pick = np.asarray(fr_ref.pose.position, dtype=float), lambda fr: fr.pose.position
        err = float(np.max([max_err(pick(inst.sample(t_pre + T + off)), ref)   # np.max：NaN 不被 max 吞掉
                            for off in HOLD_OFFSETS]))
        checks.append(record(item, err <= HOLD_TOL, f"{offs} 采样最大偏差 {err:.1e}（阈 {HOLD_TOL:.0e}）",
                             f"{err:.1e}"))
    except Exception as e:                               # 采样抛错或形状不符：记未通过
        checks.append(record(item, False, f"{offs} 采样抛 {type(e).__name__}：{brief(e, 48)}",
                             f"抛 {type(e).__name__}"))
    # 断言 f：五类无效目标受控处理（返 bool 或抛 ValueError），且处理后采样仍合规
    notes, n_hit = [], 0
    bads = invalid_targets(n)
    for bad, why in bads:
        handled, how = plan_handled(inst, stub, bad)
        handled = handled and not sample_fault(inst, time.time(), n)
        n_hit += int(handled)
        notes.append(f"{why}→{how}{'✓' if handled else '✗'}")
    checks.append(record(f"{name}：五类无效目标受控处理（返 bool 或抛 ValueError）且其后采样仍合规",
                         n_hit == len(bads), "；".join(notes), f"{n_hit}/{len(bads)} 受控"))
    # 断言 g：同一多帧目标对象重复 plan 3 次均受控处理；告警次数不作判据、如实记录展示
    #（基类 plan：目标非 None、未变更且仍在已发布参考上则沿用、不进子类内核——首次规划成功者后两次不再进内核、
    #  告警只来自首次；内核返 False 或抛错者不记账、每次重进内核；多目标型对异类目标的无效目标告警去重属另一机制）
    frames, bad_how, how = multi_targets(home), "", ""
    counter.messages.clear()
    for _ in range(3):
        handled_g, how = plan_handled(inst, stub, frames)
        if not handled_g and not bad_how:
            bad_how = how                                # 首个未受控形态（作关键数值展示）
    n_warn = len(counter.messages)
    checks.append(record(f"{name}：同一多帧目标重复 plan 3 次受控处理",
                         not bad_how, f"plan {bad_how or how}，告警 {n_warn} 次",
                         bad_how or f"告警 {n_warn} 次"))
    return checks, form


def check_contract(model: str, stub: StubArm, q_goal, dq1, T: float, counter: _WarnCounter) -> dict:
    """遍历 REGISTRY 全部成员：逐个构造并跑通用契约（构造口径同 robotics_check.build_instance）。

    构造：型号 yaml robotics.trajectory 已配置的成员用其条目参数（已剥离起搏键），未配置的
    缺省无参；构造抛错或产物非 TrajPlanner 实例时按二分机制截断——已配置成员记断言失败、
    未配置成员记观察行，且不再跑其通用契约（无实例可测，矩阵行缺项补「—」）。

    :param model: 型号名（定位型号 yaml）；其余参数同 :func:`generic_checks`（除 configured）。
    :return: {"members": [(注册名, 类名, 是否继承, 配置, 适用形态或观察原因)]，
              "matrix": [(注册名, [(是否通过, 关键数值), ...])]（缺项由 matrix_rows 补「—」），
              "checks": [断言记录]}。
    """
    specs, members, matrix, checks = yaml_traj_specs(model), [], [], []
    for name, cls in sorted(REGISTRY.items()):
        configured = name in specs                       # 是否配置于型号 yaml（二分机制判据）
        how = "yaml 参数" if configured else "缺省无参"
        src = (f"yaml 条目参数 {specs[name]}（已剥离起搏键）" if configured
               else "缺省无参（未配置于 yaml）")
        key = how
        try:
            inst = cls(**specs.get(name, {}))            # 已配置传其参数，未配置等价无参构造
            if not isinstance(inst, TrajPlanner):
                src, key = f"产物为 {type(inst).__name__}，非 TrajPlanner 实例", "非 TrajPlanner"
                inst = None                              # 非基类实例：不进入通用契约
        except Exception as e:                           # 构造失败：按二分记失败/观察，不中断其余成员
            inst = None
            src, key = f"构造抛 {type(e).__name__}：{brief(e, 48)}", f"抛 {type(e).__name__}"
        inherits = isinstance(cls, type) and issubclass(cls, TrajPlanner)
        item = f"{name}：构造成功且为 TrajPlanner 实例（{how}）"
        if inst is None:                                 # 构造未成功：二分截断（已配置失败 / 未配置观察）
            recs = [record(item, False if configured else None,
                           f"本型号不适用：{src}" if not configured else src,
                           key if configured else "不适用")]
            form_out = "本型号不适用（构造未成功）" if not configured else "构造未成功"
        else:
            recs = [record(item, True, src, key)]
            rest, form_out = generic_checks(name, inst, stub, q_goal, dq1, T, counter, configured)
            recs.extend(rest)
        checks.extend(recs)
        members.append((name, getattr(cls, "__name__", str(cls)), inherits, how, form_out))
        matrix.append((name, [(r["ok"], r["key"]) for r in recs]))
    return {"members": members, "matrix": matrix, "checks": checks}


def matrix_rows(matrix) -> list:
    """成员 × 契约项结论矩阵 → 表格行：单元格为「✅/❌ 关键数值」或「— 观察原因」，未执行项显「—」。"""
    rows = []
    for name, cells in matrix:
        texts = []
        for ok, key in cells:
            if ok is None:                               # 观察行：显不适用原因（不计断言统计分母）
                texts.append(f"— {key}" if key else "—")
            else:
                texts.append(f"{'✅' if ok else '❌'} {key}" if key else ("✅" if ok else "❌"))
        rows.append((name, *texts, *["—"] * (len(CONTRACT_ITEMS) - len(texts))))
    return rows


# ============================================================
# 全量检查入口（GUI 与 headless 共用）
# ============================================================
def run_all_checks(model: str, kin, home, q_goal, T: float, counter: _WarnCounter) -> dict:
    """按目标 q_goal 与时长 T 跑全部检查：起点 (home, DQ0_DEMO) → 终点 (q_goal, DQ1_DEMO)。

    :param model: 型号名（据其 yaml 的 robotics.trajectory 段读构造参数）。
    :param kin: 离线 JoyArm 对象（StubArm 的运动学门面来源：位姿目标构造与 IK 闭环驱动）。
    :return: {"setup": 起终点与 T, "contract": 通用契约结构化结果}。
    """
    home = np.asarray(home, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    n = home.size
    stub = StubArm(home, kin)
    q0, dq0, dq1 = home.copy(), np.full(n, DQ0_DEMO), np.full(n, DQ1_DEMO)
    with counter:                                        # 仅检查期间挂载告警计数器（块外不截留包内告警）
        return {"setup": {"q0": q0, "dq0": dq0, "q_goal": q_goal, "dq1": dq1, "T": float(T)},
                "contract": check_contract(model, stub, q_goal, dq1, float(T), counter)}


def flatten_checks(res: dict) -> list:
    """展开通用契约全部断言：[(节号, 断言记录)]（条数只随 REGISTRY 成员数与命中情况定，与输入无关）。"""
    return [("②", rec) for rec in res["contract"]["checks"]]


def check_stats(flat: list) -> tuple:
    """断言统计 → (通过数, 分母, 观察行数)：观察行（ok=None，未配置成员的不适用项）不计分母。"""
    ok_n = sum(1 for _, rec in flat if rec["ok"] is True)
    total = sum(1 for _, rec in flat if rec["ok"] is not None)
    return ok_n, total, len(flat) - total


# ============================================================
# headless 打印（纯 CLI，零 Qt 依赖）
# ============================================================
def _disp_width(s: str) -> int:
    """终端显示宽度：全角/宽字符计 2 列，其余计 1 列。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def print_table(headers, rows) -> None:
    """打印列对齐表格：表头、横线、数据行（列宽取该列最大显示宽度；空表只打表头）。"""
    rows = [[str(c) for c in r] for r in rows]
    widths = [max([_disp_width(h)] + [_disp_width(r[i]) for r in rows])  # 列表化：空表也可求宽
              for i, h in enumerate(headers)]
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
    """逐条打印断言（✅/❌ + 名称 + 数值详情；— 为观察行，不计断言统计分母）。"""
    for rec in checks:
        mark = "✅" if rec["ok"] else ("❌" if rec["ok"] is False else "—")
        print(f"   [{mark}] {rec['name']}")
        if rec["detail"]:
            print(f"         {rec['detail']}")


def run_headless(arm, model: str) -> bool:
    """headless 主流程：跑全部检查并按 ①~③ 分节打印；返回是否全部通过（观察行不计分母）。"""
    counter = _WarnCounter()                             # 告警计数器（由 run_all_checks 在检查期间挂载）
    home, n = np.asarray(arm.home_arm, dtype=float), arm.n_arm
    res = run_all_checks(model, arm, home, default_goal(home), T_DEMO, counter)
    st, ct = res["setup"], res["contract"]

    section(f"① 测试环境：trajectory 域（型号 {model}，离线，无需硬件）")
    print(f"   traj 域已加载规划器：{arm.get_traj_solvers()}")
    print(f"   traj 域默认激活：{arm.get_activated_traj_solver()}（cfg 列表首位 = 默认激活）")
    print(f"   REGISTRY 全部注册成员 {len(ct['members'])} 个全部纳入 ② 通用契约（新注册成员自动进入）")
    print(f"   n_arm = {n}，home_arm（rad）= {fmt_vec(home)}")
    print(f"   软限位 q_min = {fmt_vec(arm.joint_limits_soft_arm.q_min)}")
    print(f"   软限位 q_max = {fmt_vec(arm.joint_limits_soft_arm.q_max)}")
    sub("1.1 TrajFrame 轨迹帧字段（utils/types.py；九字段均可缺省 None → 显「—」）")
    print_table(["字段", "类型", "含义"], TRAJFRAME_FIELDS)
    print("   本脚本按目标形态填字段：关节目标形态填 time/q/dq（末帧带终点速度），")
    print("   位姿目标形态填 time/pose（位姿取 fkine(位形)，保证可达、供 IK 闭环驱动）；")
    print("   采样帧按 q/pose 何者非 None 判输出域，两域均 None 视为不合规。")
    sub("1.2 鸭子替身 StubArm：向全部被测成员提供确定的规划起点")
    logging.disable(logging.WARNING)                     # 离线读状态必产生「未连接」告警，临时静默
    try:
        real_state = arm.get_state_arm()
    finally:
        logging.disable(logging.NOTSET)
    print(f"   离线真机 arm.get_state_arm() = {real_state if real_state is not None else '—'}"
          "（无快照，规划器取不到实时状态时按规划失败处理：不发布、返回 False）→ 用 StubArm 提供确定起点")
    print(f"   起点 q0 = home = {fmt_vec(st['q0'])}，dq0 = {fmt_vec(st['dq0'])}")
    print(f"   目标 q1 = {fmt_vec(st['q_goal'])}，dq1 = {fmt_vec(st['dq1'])}，T = {st['T']:.1f} s")

    section("② 通用契约：REGISTRY 全成员构造（yaml 参数优先）+ 每成员 7 项契约（面向基类）")
    print_table(["注册名", "规划器类", "继承", "配置", "适用形态"],
                [(m[0], m[1], "是" if m[2] else "否", m[3], m[4]) for m in ct["members"]])
    print("   通用契约面向基类 TrajPlanner 的成文契约，对全体注册成员同一口径（构造口径同")
    print("   robotics_check.build_instance）；适用目标形态按序试探：单帧关节 → 两帧关节链 →")
    print("   两帧位姿链 → 三帧位姿链 → 单帧位姿，命中 = plan 返 True 且末帧采样显著离开 home；")
    print("   二分机制——构造失败/产物非基类实例/形态探测无命中时，已配置成员记断言失败、")
    print("   未配置成员记观察行（本型号不适用，不计断言统计分母，其后契约项不再执行）。")
    print_checks(ct["checks"])

    section("③ 分析结论")
    sub("3.1 成员 × 契约项结论矩阵（按成员分行：7 项契约的结论与关键数值，未执行项显「—」）")
    print_table(["注册名", *(h for h, _ in CONTRACT_ITEMS)], matrix_rows(ct["matrix"]))
    sub("3.2 契约项判据（未通过项的完整原因见上方「❌ 未通过」行与 ② 断言明细）")
    print_table(["契约项", "判据"], CONTRACT_ITEMS)
    flat = flatten_checks(res)
    ok_n, total, n_obs = check_stats(flat)
    for sec, rec in flat:
        if rec["ok"] is False:
            print(f"   ❌ 未通过 {sec} {rec['name']}：{rec['detail']}")
    if total == 0:                                       # 无可测成员：异常态，显式红灯（退出码 1）
        line = "\n   断言统计：0/0 项——无可测成员（全部为观察行/未通过构造或探测），记未通过"
    else:
        line = f"\n   断言统计：{ok_n}/{total} 项通过" + (" ✅ 全部通过" if ok_n == total else " ❌ 存在未通过项")
    if n_obs:
        line += f"；另有观察行 {n_obs} 项（未配置于本型号 yaml，不计分母）"
    print(line)
    solvers = arm.get_traj_solvers()                     # 真机切换示例取本型号已配置成员（不写死注册名）
    tip = f'arm.set_traj_solver("{solvers[0]}")' if solvers else "arm.set_traj_solver(<注册名>)"
    print(f"   真机切换：{tip}（plan 成功后才替换激活）")
    return ok_n == total and total > 0


# ============================================================
# GUI 形态（仅非 headless 时导入 Qt/meshcat 并定义 GUI 类）
# ============================================================
if not HEADLESS:
    import joyarm_core.robot_model as robot_model        # 资产包：仅用其包路径定位 URDF
    import meshcat                                       # meshcat 服务器（左栏 3D，失败整体降级）
    import pinocchio as pin                              # 构建 COLLISION/VISUAL 几何模型
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # Figure → Qt 部件（qtagg 与 PySide6 同栈）
    from matplotlib.figure import Figure                 # 绘图容器（右侧曲线面板离屏构建，不引 pyplot）
    from pinocchio.visualize import MeshcatVisualizer    # meshcat 可视化器（与 start_state_viz 同法）
    from PySide6.QtCore import QEvent, Qt, QTimer, QUrl  # 事件类型/常量/回放定时器/URL
    from PySide6.QtWebEngineCore import QWebEnginePage   # 网页页抽象（覆写 JS 控制台回调做静音）
    from PySide6.QtWebEngineWidgets import QWebEngineView  # 内嵌网页视图（显示 meshcat 页）
    from PySide6.QtWidgets import (                      # Qt 部件：窗口/布局/输入框/下拉框/表格
        QApplication, QComboBox, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
        QMainWindow, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    )
    from joyarm_core.utils.transforms import quat_to_R   # 四元数 (w,x,y,z) → 旋转矩阵（姿态轴架来源）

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

    class TrajPlotPanel(QWidget):
        """轨迹曲线面板：上方三维末端位姿轨迹（位置曲线 + 沿程 RGB 姿态轴架），下方关节 θ/θ̇/θ̈ 三组共 x 曲线。"""

        JOINT_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b")  # 关节 1~6 固定色（三组一致）
        IDLE_TEXT = "点「计算」后绘制：三维末端位姿轨迹（位置 + 姿态轴架）与关节 θ/θ̇/θ̈ 曲线"

        def __init__(self, n_arm: int, parent=None):
            """构建画布与四轴（1×3D + 3×2D sharex），进入空闲提示态（数据到来前不显画布）。

            :param n_arm: 关节数（曲线条数与图例符号 θ₁~θₙ）。
            """
            super().__init__(parent)
            self._n_arm = int(n_arm)
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self._idle_label = QLabel(self.IDLE_TEXT)     # 空闲提示标签（中文留在 Qt 侧，不进 matplotlib）
            self._idle_label.setAlignment(Qt.AlignCenter)
            self._idle_label.setWordWrap(True)
            layout.addWidget(self._idle_label)
            self._fig = Figure(figsize=(8.6, 10.2), constrained_layout=True)  # constrained 布局兼容 3D 轴
            self._canvas = FigureCanvasQTAgg(self._fig)
            self._canvas.hide()
            layout.addWidget(self._canvas)
            self._ax_pose = self._fig.add_subplot(4, 1, 1, projection="3d")  # 三维末端位姿轨迹
            self._ax_q = self._fig.add_subplot(4, 1, 2)                      # 关节位置
            self._ax_dq = self._fig.add_subplot(4, 1, 3, sharex=self._ax_q)  # 关节速度（共 x）
            self._ax_ddq = self._fig.add_subplot(4, 1, 4, sharex=self._ax_q)  # 关节加速度（共 x）
            self._tau = None                              # 当前曲线 τ 网格（游标定位用）
            self._pos = None                              # 当前曲线末端位置（3D 游标定位用）
            self._cursors = []                            # 游标对象：前 3 个 2D 竖线 + 末位 3D 移动点
            self.set_idle()

        def set_idle(self) -> None:
            """回到空闲态：清游标引用、隐藏画布、显示提示标签。"""
            self._tau = None
            self._pos = None
            self._cursors = []
            self._canvas.hide()
            self._idle_label.show()

        def set_data(self, tau, pos, Rs, q, dq, ddq, tau_req=None) -> None:
            """按一次「计算」的采样结果重绘四轴（每次清轴重建，数据量小无性能压力）。

            :param tau: (N,) 相对规划时刻 τ（s），自 0 至段实际终点（含 T_min 拓展）。
            :param pos: (N,3) 末端位置序列（m）。
            :param Rs: (N,3,3) 末端姿态旋转矩阵序列（沿程轴架三列即 R/G/B 三轴）。
            :param q: (N,n) 关节位置；q/dq/ddq 同形或 None（规划器未输出该域时该组显「—」占位，
                位姿输出域成员三组均占位、曲线只看三维末端轨迹）。
            :param tau_req: 请求到达时刻的 τ（s）；实际终点更晚（T_min 拓展）时以灰虚线标出。
            """
            self._idle_label.hide()
            self._canvas.show()
            self._draw_pose(tau, pos, Rs)
            groups = ((self._ax_q, q, r"\theta", "rad"), (self._ax_dq, dq, r"\dot\theta", "rad/s"),
                      (self._ax_ddq, ddq, r"\ddot\theta", "rad/s$^2$"))
            for ax, data, sym, unit in groups:
                ax.clear()
                ax.set_ylabel(f"${sym}$ ({unit})")
                if data is None:                          # 规划器未输出该域（如位姿输出域无 q）：该组显占位
                    ax.text(0.5, 0.5, "—", ha="center", va="center", transform=ax.transAxes, fontsize=14)
                    continue
                for j in range(self._n_arm):
                    ax.plot(tau, data[:, j], lw=1.2, color=self.JOINT_COLORS[j % len(self.JOINT_COLORS)],
                            label=f"${sym}_{j + 1}$" if ax is self._ax_q else None)  # 图例仅位置组标一次
                ax.grid(alpha=0.3)
            if q is not None:                             # 三组同色同名：图例只在首组给出（无关节曲线则不出）
                self._ax_q.legend(fontsize=7, ncol=self._n_arm, loc="upper right", columnspacing=0.8,
                                  handlelength=1.2)
            self._ax_ddq.set_xlabel(r"$\tau$ (s)")
            if tau_req is not None and float(tau_req) < float(tau[-1]) - 1e-9:  # T_min 拓展：标请求到达时刻
                for ax in (self._ax_q, self._ax_dq, self._ax_ddq):
                    ax.axvline(float(tau_req), color="0.55", ls="--", lw=1.0)
            self._cursors = [ax.axvline(float(tau[0]), color="k", lw=1.0, alpha=0.75)  # 2D 三竖线游标
                             for ax in (self._ax_q, self._ax_dq, self._ax_ddq)]
            self._cursors.append(self._ax_pose.plot([pos[0, 0]], [pos[0, 1]], [pos[0, 2]], "o",
                                                    color="k", ms=6, zorder=5)[0])      # 3D 移动点游标
            self._tau = np.asarray(tau, dtype=float)
            self._pos = np.asarray(pos, dtype=float)
            self._canvas.draw_idle()

        def _draw_pose(self, tau, pos, Rs) -> None:
            """绘三维组：位置曲线 + 起终点标记 + 沿程等距 RGB 姿态轴架（整条 T 矩阵轨迹）。"""
            ax = self._ax_pose
            ax.clear()
            ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], "-", color="#1f77b4", lw=1.6, label="path")
            ax.scatter([pos[0, 0]], [pos[0, 1]], [pos[0, 2]], color="#2ca02c", s=30, depthshade=False, label="start")
            ax.scatter([pos[-1, 0]], [pos[-1, 1]], [pos[-1, 2]], color="#d62728", s=30, depthshade=False, label="end")
            L = max(float(np.max(np.ptp(pos, axis=0))), 0.02) * POSE_FRAME_SCALE  # 轴架臂长随轨迹尺度自适应
            idx = np.unique(np.linspace(0, len(tau) - 1, N_POSE_FRAME).round().astype(int))  # 等距索引（含起终）
            for k, i in enumerate(idx):
                p, R = pos[i], Rs[i]
                for c, colr, lbl in ((0, "#d62728", "$x$"), (1, "#2ca02c", "$y$"), (2, "#1f77b4", "$z$")):
                    tip = p + L * R[:, c]                 # 轴架第 c 轴端点：p + L·R[:,c]
                    ax.plot([p[0], tip[0]], [p[1], tip[1]], [p[2], tip[2]], color=colr, lw=1.1,
                            label=lbl if k == 0 else None)  # 轴架图例只在首个轴架标一次
            ax.set_xlabel("$x$ (m)")
            ax.set_ylabel("$y$ (m)")
            ax.set_zlabel("$z$ (m)")
            spans = []
            for c in range(3):
                lo, hi = float(pos[:, c].min()), float(pos[:, c].max())
                if hi - lo < 1e-6:                        # 近乎静止（如恒定直传）：给最小可视范围
                    lo, hi = lo - 0.03, hi + 0.03
                pad = (hi - lo) * 0.08
                spans.append((lo - pad, hi + pad))
            ax.set_xlim(*spans[0])
            ax.set_ylim(*spans[1])
            ax.set_zlim(*spans[2])
            ax.set_box_aspect([hi - lo for lo, hi in spans])  # 盒比例按各轴真实跨度：几何不变形
            ax.legend(fontsize=7, loc="upper left")

        def set_cursor(self, tau: float) -> None:
            """把游标推进到 τ（2D 三竖线 + 3D 曲线上移动点；钳位到曲线范围，空闲态忽略）。"""
            if self._tau is None:
                return
            t = float(np.clip(tau, self._tau[0], self._tau[-1]))
            for ln in self._cursors[:3]:
                ln.set_xdata([t])
            i = min(max(int(np.searchsorted(self._tau, t, side="right")) - 1, 0), len(self._pos) - 1)
            p = self._pos[i]
            dot = self._cursors[3]
            dot.set_data([p[0]], [p[1]])
            dot.set_3d_properties([p[2]])
            self._canvas.draw_idle()

    class TrajTestWindow(QMainWindow):
        """trajectory 交互测试主窗口：启动检查填成员表与契约矩阵；「计算」规划-采样-绘图并实时回放。"""

        MEMBER_HEADERS = ("注册名", "规划器类", "继承", "配置", "适用形态")   # ② 成员表列
        MATRIX_HEADERS = ("注册名", *(h for h, _ in CONTRACT_ITEMS))       # ③ 契约矩阵列

        def __init__(self, arm, model: str):
            """构建窗口：检查仅启动跑一次（与「计算」输入解耦），随后按默认目标演示一次规划回放。

            :param arm: 离线 JoyArm 对象（域信息、home_arm、软限位、pin_model 与 fkine/ikine 门面）。
            :param model: 型号名。
            """
            super().__init__()
            self._arm = arm
            self._model = model
            self._home = np.asarray(arm.home_arm, dtype=float)  # 链式起点初值 / 无效目标保持帧的基准
            self._counter = _WarnCounter()               # 规划器告警计数器（检查期间由 run_all_checks 挂载）
            self._specs = yaml_traj_specs(model)         # 注册名 → yaml 构造参数（下拉框成员构造用）
            self._stub = StubArm(self._home, arm)        # 链式状态替身：初始 home+零速，每段回放结束推进到终点
            self._replay_planner = None                  # 回放用规划器实例（每次「计算」新建）
            self._replay_t0 = 0.0                        # 本段规划时刻 t0（Unix 秒）
            self._replay_tend = 0.0                      # 本段实际终点时刻（含 T_min 拓展；Unix 秒）
            self._replay_timer = QTimer(self)            # 回放定时器（按 REPLAY_HZ 逐帧采样）
            self._replay_timer.setInterval(int(round(1000 / REPLAY_HZ)))
            self._replay_timer.timeout.connect(self._on_replay_tick)
            self.setWindowTitle(f"trajectory 轨迹规划交互测试（{model}）")
            self.resize(1500, 920)
            print("=" * 78)
            print(f"trajectory 轨迹规划交互测试：型号 {model}（离线，无需硬件）")
            print(f"   traj 域已加载：{arm.get_traj_solvers()}，默认激活：{arm.get_activated_traj_solver()}")
            print(f"   n_arm={arm.n_arm}，home_arm={fmt_vec(self._home)}；REGISTRY 全成员直接实例化 + StubArm")
            t0 = time.perf_counter()
            self._res = run_all_checks(model, self._arm, self._home,
                                       default_goal(self._home), T_DEMO, self._counter)
            flat = flatten_checks(self._res)             # 检查只此一次：结论表行数据此定死
            for sec, rec in flat:
                mark = "✅" if rec["ok"] else ("❌" if rec["ok"] is False else "—")
                print(f"   [{mark}] {sec} {rec['name']}")
            ok_n, total, n_obs = check_stats(flat)
            print(f"   启动检查完成：断言统计 {ok_n}/{total} 项通过"
                  + (f"，观察行 {n_obs} 项不计分母" if n_obs else "")
                  + f"，用时 {time.perf_counter() - t0:.3f} s")
            self._build_ui()
            self._fill_conclusion_tables()
            self._on_compute()                           # 启动即按默认目标演示一次规划并回放
            self.hint.setStyleSheet("")
            self.hint.setText("启动检查完成并已按默认目标演示；选规划器、改目标 q/dq/ddq/T 后点「计算」重新规划。")

        # ---------------- UI 构建 ----------------
        def _build_ui(self) -> None:
            """左 meshcat 3D 实时姿态，右滚动栏：输入组 + 轨迹曲线面板 + 成员表与契约矩阵。"""
            central = QWidget()
            self.setCentralWidget(central)
            h = QHBoxLayout(central)
            self.meshcat_panel = MeshcatPanel(self._arm, self._model, self)
            h.addWidget(self.meshcat_panel, 3)
            right = QWidget()
            rv = QVBoxLayout(right)
            rv.addWidget(self._build_input_group())
            self.plot_panel = TrajPlotPanel(self._arm.n_arm)  # 右侧曲线面板（三维位姿 + 关节三组）
            rv.addWidget(self._wrap("轨迹曲线（三维末端位姿轨迹 + 关节 θ/θ̇/θ̈）", self.plot_panel))
            ct = self._res["contract"]                    # 启动检查结果（表行数就此定死，此后不再重跑）
            self.member_table = make_table(self.MEMBER_HEADERS, len(ct["members"]))
            rv.addWidget(self._wrap("② 成员表（REGISTRY 全量：配置与适用形态）", self.member_table))
            self.matrix_table = make_table(self.MATRIX_HEADERS, len(ct["matrix"]) + 1, bold_last=True)  # +汇总行
            rv.addWidget(self._wrap("③ 契约矩阵（成员 × 7 项通用契约）", self.matrix_table))
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidget(right)
            h.addWidget(scroll, 5)

        @staticmethod
        def _wrap(title: str, widget: QWidget) -> QGroupBox:
            """把部件装入带标题的 QGroupBox。"""
            box = QGroupBox(title)
            QVBoxLayout(box).addWidget(widget)
            return box

        def _build_input_group(self) -> QGroupBox:
            """输入区：规划器下拉 + 目标 TrajFrame 帧（q/dq/ddq 与时长 T）+「计算」+ 提示与回放状态。"""
            box = QGroupBox("目标输入（TrajFrame 帧）")
            v = QVBoxLayout(box)
            row1 = QHBoxLayout()
            row1.addWidget(QLabel("规划器:"))
            self.planner_box = QComboBox()
            for name in sorted(REGISTRY):                 # 纯字典序：全体注册成员一视同仁（新注册自动入列）
                self.planner_box.addItem(name)
            self.planner_box.setToolTip("REGISTRY 注册名；构造参数取型号 yaml 对应条目（未配置则无参缺省）")
            row1.addWidget(self.planner_box, 1)
            row1.addWidget(QLabel("时长 T（s）:"))
            self.t_edit = QLineEdit(f"{T_DEMO:g}")
            self.t_edit.setToolTip(f"目标 time = 点击「计算」时刻 + T；取值范围 [{T_MIN_INPUT:g}, {T_MAX_INPUT:g}] s")
            self.t_edit.setFixedWidth(80)
            row1.addWidget(self.t_edit)
            self.calc_btn = QPushButton("计算")
            self.calc_btn.clicked.connect(self._on_compute)
            row1.addWidget(self.calc_btn)
            v.addLayout(row1)
            row2 = QHBoxLayout()
            row2.addWidget(QLabel(f"目标 q（{self._arm.n_arm} 个，rad）:"))
            self.q_edit = QLineEdit(", ".join(f"{x:g}" for x in default_goal(self._home)))
            self.q_edit.setToolTip("目标帧关节位置（rad），逗号分隔；非法输入红字提示且不刷新")
            row2.addWidget(self.q_edit, 1)
            v.addLayout(row2)
            row3 = QHBoxLayout()
            row3.addWidget(QLabel("目标 dq（rad/s）:"))
            self.dq_edit = QLineEdit("")
            self.dq_edit.setToolTip("目标帧关节速度；留空 = 不写入该域（规划器按 0 处理）")
            row3.addWidget(self.dq_edit, 1)
            row3.addWidget(QLabel("目标 ddq（rad/s²）:"))
            self.ddq_edit = QLineEdit("")
            self.ddq_edit.setToolTip("目标帧关节加速度（需要端加速度的规划器用）；留空 = 不写入该域")
            row3.addWidget(self.ddq_edit, 1)
            v.addLayout(row3)
            self.hint = QLabel("启动检查中……")
            self.hint.setWordWrap(True)
            v.addWidget(self.hint)
            self.replay_label = QLabel("3D 回放：—")
            v.addWidget(self.replay_label)
            return box

        # ---------------- 结论表填充（仅启动一次；检查与「计算」输入解耦） ----------------
        def _fill_conclusion_tables(self) -> None:
            """填结论区两表：成员表逐成员（含观察行原因）+ 契约矩阵逐项（末行断言统计，此后不重填）。"""
            ct = self._res["contract"]
            for r, (name, cls_name, inherits, how, form) in enumerate(ct["members"]):
                self._set_cell(self.member_table, r, 0, name)
                self._set_cell(self.member_table, r, 1, cls_name)
                self._set_cell(self.member_table, r, 2, "是" if inherits else "否")
                self._set_cell(self.member_table, r, 3, how)
                self._set_cell(self.member_table, r, 4, form)
            rows = matrix_rows(ct["matrix"])
            for r, row in enumerate(rows):
                for c, text in enumerate(row):
                    self._set_cell(self.matrix_table, r, c, text)
            ok_n, total, n_obs = check_stats(flatten_checks(self._res))
            r = len(rows)                                 # 末行汇总（加粗）
            self._set_cell(self.matrix_table, r, 0, "汇总")
            self._set_cell(self.matrix_table, r, 1, f"断言统计：{ok_n}/{total} 项通过")
            self._set_cell(self.matrix_table, r, 2, "无可测成员" if total == 0 else
                           ("全部通过" if ok_n == total else "存在未通过项"))
            self._set_cell(self.matrix_table, r, 3,
                           f"观察行 {n_obs} 项（未配置于 yaml，不计分母）" if n_obs else "—")
            for c in range(4, len(self.MATRIX_HEADERS)):  # 其余列占位
                self._set_cell(self.matrix_table, r, c, "—")

        @staticmethod
        def _set_cell(table: QTableWidget, row: int, col: int, text: str) -> None:
            """写单元格文本，悬浮提示同文本（长文本被列宽截断时可查看全文）。"""
            item = table.item(row, col)
            item.setText(text)
            item.setToolTip(text)

        # ---------------- 3D 实时回放（与曲线游标同步） ----------------
        def _start_replay(self, planner, t0: float, tend: float) -> None:
            """重启回放：登记本段规划器与起止时刻并启动定时器；3D 视图不可用时仅游标推进。"""
            self._replay_timer.stop()
            self._replay_planner = planner
            self._replay_t0, self._replay_tend = t0, tend
            if not self.meshcat_panel.available:
                self.replay_label.setText("3D 回放：视图不可用，仅曲线游标推进")
            self._replay_timer.start()

        def _display_q(self, fr):
            """采样帧 → 3D 显示位形：关节输出域直接取 q；位姿输出域经 IK 反解（失败返回 None 不刷新）。"""
            if fr.q is not None:
                return np.asarray(fr.q, dtype=float)
            if fr.pose is None:
                return None
            try:
                res = self._arm.solve_ikine(fr.pose, q0=self._stub.home_arm)
            except Exception:
                return None
            if getattr(res, "q", None) is None:
                return None
            return np.asarray(res.q, dtype=float)

        def _on_replay_tick(self) -> None:
            """回放一帧：按当前绝对时刻采样 → 刷新 3D 姿态与曲线游标；到点保持片刻并链式推进起点。"""
            t = time.time()
            fr = self._replay_planner.sample(t)
            q_show = self._display_q(fr)                  # 位姿输出域经 IK 反解为显示位形
            if q_show is not None:
                self.meshcat_panel.display(q_show)
            self.plot_panel.set_cursor(t - self._replay_t0)
            if t < self._replay_tend + REPLAY_HOLD:
                off = min(t - self._replay_t0, self._replay_tend - self._replay_t0)
                self.replay_label.setText(
                    f"3D 回放中：τ = {off:.2f} / {self._replay_tend - self._replay_t0:.2f} s")
                return
            self._replay_timer.stop()
            end = self._replay_planner.sample(self._replay_tend + 1.0)  # 终点后采样即钳位保持的终点态
            end_q = self._display_q(end)
            if end_q is not None:                         # 推进链式起点（位姿输出域同样反解为位形）
                self._stub.set_state(end_q, end.dq if end.dq is not None else np.zeros_like(end_q), end.ddq)
            self.replay_label.setText(f"3D 回放：完成（T = {self._replay_tend - self._replay_t0:.2f} s，"
                                      f"{REPLAY_HZ} Hz），起点已推进到终点")

        def stop_replay(self) -> None:
            """停止回放定时器（收尾用）。"""
            self._replay_timer.stop()

        # ---------------- 「计算」：规划 → 自当前 t 采样至终点 → 绘图 → 回放 ----------------
        def _on_compute(self) -> None:
            """解析输入（非法 → 红字提示、不刷新）→ 规划并自当前 t 采样至目标帧终点 t → 重绘 + 重播。"""
            q, err_q = self._parse_q(self.q_edit.text())
            dq, err_dq = self._parse_vec(self.dq_edit.text(), "目标 dq")
            ddq, err_ddq = self._parse_vec(self.ddq_edit.text(), "目标 ddq")
            T, err_t = self._parse_t(self.t_edit.text())
            errs = [e for e in (err_q, err_dq, err_ddq, err_t) if e]
            if errs:                                    # 任一解析错误即非法（q/T 必填；dq/ddq 留空 = None 合法）
                self.hint.setStyleSheet("color: #dc2626;")
                self.hint.setText(f"输入非法：{'；'.join(errs)}（曲线与 3D 视图均不刷新）")
                return
            name = self.planner_box.currentText()
            planner = REGISTRY[name](**self._specs.get(name, {}))  # yaml 条目参数构造（未配置走无参）
            t_now = time.time()
            planner.plan(self._stub, TrajFrame(time=t_now + T, q=q, dq=dq, ddq=ddq))  # 起点取替身当前状态（链式）
            seg = getattr(planner, "_seg", None)         # 同库白盒读实际段（无段时间的成员无 _seg）
            if seg is not None:
                # 单段实现 _seg=(t0, T, …)（seg[1] 为时长标量）；多路点拼接实现 _seg=(t0, times, …)
                #（seg[1] 为路点绝对时刻数组，末元素即实际终点时刻）——按 seg[1] 维度分派取终点
                t0 = float(seg[0])
                tend = (t0 + float(seg[1]) if np.ndim(seg[1]) == 0
                        else float(np.asarray(seg[1], dtype=float).reshape(-1)[-1]))
            else:
                t0, tend = t_now, t_now + T              # 无段时间成员：按请求区间采样
            ts = np.linspace(t0, tend, N_PLOT_SAMPLE)    # 自当前 t 采样至段实际终点（含 T_min 拓展）
            frames = [planner.sample(t) for t in ts]
            if frames[0].q is not None:                  # 关节输出域：q 序列 + fkine 逐点求末端位姿
                q_arr = np.array([fr.q for fr in frames], dtype=float)
                poses = [self._arm.solve_fkine(q_i) for q_i in q_arr]
            else:                                        # 位姿输出域：末端参考直接取采样帧 pose
                q_arr = None
                poses = [fr.pose for fr in frames]
            dq_arr = (None if frames[0].dq is None       # 规划器未输出域 → None：曲线组显占位
                      else np.array([fr.dq for fr in frames], dtype=float))
            ddq_arr = (None if frames[0].ddq is None
                       else np.array([fr.ddq for fr in frames], dtype=float))
            pos = np.array([p.position for p in poses], dtype=float)
            R_arr = np.array([quat_to_R(p.orientation) for p in poses], dtype=float)
            tau_req = (t_now + T) - t0                   # 请求到达 τ；实际终点更晚 = T_min 拓展
            self.plot_panel.set_data(ts - t0, pos, R_arr, q_arr, dq_arr, ddq_arr, tau_req=tau_req)
            self._start_replay(planner, t0, tend)
            ext = f"，T_min 拓展至 {tend - t0:.2f} s" if tend - t0 > T + 1e-9 else ""
            self.hint.setStyleSheet("")
            self.hint.setText(f"已按 {name} 自当前 t 规划并采样至终点（T = {T:g} s{ext}），3D 与游标实时回放")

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

        def _parse_vec(self, text: str, what: str) -> tuple:
            """解析可选向量 → (vec, 错误说明)；空串 = None（不写入该域，规划器按缺省处理）。"""
            if not text.strip():
                return None, ""
            parts = [s for s in text.replace("，", ",").replace(" ", "").split(",") if s]
            try:
                vals = [float(s) for s in parts]
            except ValueError:
                return None, f"{what}存在无法识别为数字的内容"
            if len(vals) != self._arm.n_arm:
                return None, f"{what}个数须为 {self._arm.n_arm}（留空 = 不写入），实际 {len(vals)}"
            vec = np.asarray(vals, dtype=float)
            if not bool(np.all(np.isfinite(vec))):
                return None, f"{what}含非有限数值（NaN/inf）"
            return vec, ""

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
    print("窗口已显示：左侧 3D 按当前时刻实时回放；右侧选规划器/输入目标帧点「计算」重新规划并重绘曲线。")
    app.exec()
    dispose_window(win)                                  # 视图/窗口先于 QApplication 销毁
    close_quiet(arm)


if __name__ == "__main__":
    main()
