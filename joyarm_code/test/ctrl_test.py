"""
==============================================================================
ctrl 控制律双形态交互测试
==============================================================================
【功能概要】
    control（控制律）域的双形态测试脚本，不连硬件即可运行：
      - GUI 形态（默认，给人看）：左侧 3D 视图 QTimer 逐拍回放闭环跟踪过程；
        右侧输入目标 q 与轨迹时长、两「计算」张表——契约检查表（REGISTRY 成员 × 检查）
        与闭环结果表（末态误差 / 容差 / 收敛拍数 / 下发数 / 结论）。
      - --headless 形态（给 agent 看）：纯 CLI，零 Qt 依赖，①~⑥ 大节输出：
        契约与 MODE 机制 / REGISTRY 全成员契约用例 / 闭环仿真（POSITION/VELOCITY 成员）/
        拖动示教平衡点缓释 / MIT 指令五元组核对 / 分析结论表 + 断言统计；全过退出码 0，任一未过 1。
    两形态共用同一批检查函数（纯计算、返回结构化结果），结论一致。

【原理简介】
    control 域「基类定契约、子类实现」：Controller（ABC）规定唯一接口
    step(arm, target, joint_state) -> bool——每控制拍一次，算出单步指令经 arm 下发；
    类属性 MODE 声明本控制律所需电机模式（基类缺省 MIT，子类覆写）。被测成员遍历
    robotics.control.REGISTRY 全体注册成员逐个构造（口径同 robotics_check 的 build_instance）：
    型号 yaml robotics.control 段已配置的成员用其条目参数（剥离 ctrl_hz 起搏键）构造，
    未配置成员缺省无参构造；构造抛异常记未通过。通用契约集逐成员必跑：MODE 是
    ControlMode 枚举；有效输入 step 返 True 且恰一次本模式下发；主参考量缺失抛
    ValueError、含 NaN 明确拒发（均零下发）——POSITION/VELOCITY 的无效项注入 target 的
    q/dq；MIT 成员 target 与 joint_state 同时无效须拒发（拖动示教由状态驱动、忽略 target，
    无效状态告警一次返 False）。
    闭环 = cubic 规划器 plan(t+T, q_goal) 逐拍 sample → step，50 拍 @50 Hz，末态误差
    < 0.01 rad 判到位（判据沿用旧版），供 POSITION/VELOCITY 成员复用；MIT 保持型成员记
    闭环不适用观察项（ok=None 不计断言，SKIP 语义同 robotics_check）。drag_teach 的平衡点
    缓释跟随与 MIT 五元组核对按注册名点名单列（系特性检查）：实例经 build_members 同口径
    构造（yaml 条目参数，未配置回退无参并在明细注明），判据参数（threshold/step_rate/kp/kd）
    取生效构造值而非文件常量。被控对象用自包含 StubArm（一阶仿真：send_position_arm 记录
    并按 tau 时间常数推进关节；send_velocity_arm 记录并按速度积分推进；send_mit_arm 记录
    五元组；重力从离线 joyArm 实例的 pin 门面取真值），下发通道按成员 MODE 选用。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
    # 若 Linux 缺少 libxcb-cursor.so.0 ，则先安装：
    sudo apt-get install -y libxcb-cursor0
    # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync

    # 2. 运行（离线，无需硬件）
    uv run python test/ctrl_test.py <型号>              # GUI 形态
    uv run python test/ctrl_test.py <型号> --headless   # CLI 形态（agent 用）

【预期输出】
    GUI：弹出窗口（左 3D 闭环回放 / 右两表），启动即完成全部检查，输入目标点「计算」全量重算。
    headless：①~⑥ 六节文本报告，末节分析结论表（观察项显「观察」、不计断言）
    + 「断言统计：k/n 项通过」行。
==============================================================================
"""

import inspect                                           # 构造器签名缺省（专属节生效参数取值）
import logging                                            # 收尾静默离线 close 的既有告警
import sys                                               # 参数解析 / HEADLESS 预解析 / path 注入
import time                                              # 规划器绝对时间采样与总耗时计时
from pathlib import Path                                 # joyarm_code 根定位（免安装可运行）

import numpy as np                                       # 数值计算（向量运算 / NaN 判定）

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # joyarm_code 入 sys.path
from joyarm_core import (                                # 路径注入后再导入核心库
    Controller,                                          # 控制律基类（ABC，① 基类缺省 MODE 判定用）
    SingleJointCubicTrajPlanner,                         # cubic 三次多项式规划器（闭环仿真用）
    joyArm,                                              # 离线机械臂创建入口（型号校验/重力门面）
    listArm,                                             # 可用型号清单（用法提示用）
)
from joyarm_core.robotics.control import REGISTRY        # 控制律注册表（被测成员遍历源：新成员自动纳入）
from joyarm_core.utils.limits import rand_within_limits  # 限位内随机采样（固定种子可复现）
from joyarm_core.utils.types import (                   # 共享数据类型与枚举
    ControlMode,                                         # 电机控制模式枚举 MIT / POSITION / VELOCITY
    JointLimits,                                         # 关节限位声明（随机目标缩幅域构造用）
    JointState,                                          # 关节状态快照（StubArm 内部持有）
    TrajFrame,                                           # 轨迹帧（控制器 step 的目标输入）
)

HEADLESS = "--headless" in sys.argv                       # 形态预解析：headless 路径零 Qt 依赖

# ============================================================
# 全局常量（检查规模与阈值可微调；改动后须同步注释与表头口径）
# ============================================================
CTRL_HZ = 50.0                                           # StubArm 控制频率 Hz（一拍 20 ms，与旧版一致）
SIM_TAU = 0.08                                           # 一阶跟随时间常数 s（越小跟随越快，旧版值）
N_TICKS = 50                                             # 位置闭环拍数（0.9 s 轨迹 + 5 拍保持段，旧版值）
TRAJ_DUR = 0.9                                           # 默认轨迹时长 s（GUI 可改；判据口径默认值）
TOL_ARRIVE = 0.01                                        # 到位容差 rad：末态 max|q_act − q_goal| 上限（旧版值）
Q_GOAL = np.array([0.60, -0.45, 0.30, -0.30, 0.45, -0.60])  # 固定闭环目标 rad（限位内、各关节幅值不同，旧版值）
LOOP_RAND_AMP = 0.35                                     # 随机闭环目标幅值域 ±rad（缩幅保证 50 拍内进容差）
N_DRAG_STEPS = 5                                         # 拖动示教：外部拖动阶跃步数（分 5 步逼近目标）
N_DRAG_PER_STEP = 12                                     # 拖动示教：每步驻留拍数（阶跃后缓释观察窗）
N_DRAG_HOLD = 25                                         # 拖动示教：末步后保持拍数（充分缓释入阈再判定）
DRAG_NAME = "joint_drag_teach_controller"                # ④⑤ 专属节按注册名点名（判据参数取构造口径生效值）
SEED_CONTRACT = 2070                                     # ② 契约有效目标随机种子（本域号段）
SEED_LOOP = 2071                                         # ③ 随机目标闭环种子（与 ② 区分）
SEED_DRAG = 2072                                         # ④ 随机目标缓释种子（与 ②③ 区分）
SEED_NAN = 2073                                          # ② NaN 注入关节种子（ctrl 号段增补，与 ②③④ 各项区分）
ROW_H = 26                                               # GUI 表格固定行高（px）：表高 = 表头 + 行数 × 行高
SEND_KEY_OF = {ControlMode.MIT: "mits",                  # MODE → StubArm 下发记录属性名（按成员 MODE 选通道）
               ControlMode.POSITION: "cmds", ControlMode.VELOCITY: "vels"}
LOOP_MODES = (ControlMode.POSITION, ControlMode.VELOCITY)  # 闭环集适用模式（MIT 成员闭环记不适用）


# ============================================================
# 文本输出辅助（headless 表格列对齐、None 显「—」）
# ============================================================
def disp_len(s: str) -> int:
    """字符串的终端显示宽度（CJK 全角字符按 2 列计，其余按 1 列）。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)  # 逐字符累计显示宽度


def pad(s: str, width: int) -> str:
    """按显示宽度右侧补空格到 width 列（列对齐用，超出原样返回）。"""
    return s + " " * max(width - disp_len(s), 0)          # 不足 width 列才补


def print_table(header: list, rows: list, widths: list) -> None:
    """打印列对齐表格：header 表头、rows 数据行、widths 各列显示宽度。"""
    print("    " + "".join(pad(h, w) for h, w in zip(header, widths)))  # 表头行（统一缩进 4 空格）
    for r in rows:                                       # 逐行同宽拼接保证列对齐
        print("    " + "".join(pad(str(c), w) for c, w in zip(r, widths)))


def vec_str(v, nd: int = 3) -> str:
    """向量转字符串：None 显「—」，数组逐元素保留 nd 位小数。"""
    return "—" if v is None else str(np.round(np.asarray(v, dtype=float), nd).tolist())  # list 形式更易读


def brief(msg, width: int = 96) -> str:
    """消息单行摘要：折叠换行与多余空白，超宽截断加省略号。"""
    text = " ".join(str(msg).split())                    # 多行异常压成单行
    return text if len(text) <= width else text[:width] + "……"  # 一行放得下


def verdict(ok) -> str:
    """结果文字：True → 通过 / False → 未通过 / None → 观察（观察项不计断言，dyn_test 同口径）。"""
    return "通过" if ok is True else "未通过" if ok is False else "观察"   # 三态映射


def fmt_param(v) -> str:
    """逐关节参数显示：各关节取值一致显标量（如 0.05），否则显列表（逐关节不同）。"""
    arr = np.asarray(v, dtype=float).reshape(-1)         # 统一一维 float 向量
    return f"{float(arr[0]):g}" if bool(np.all(arr == arr[0])) else vec_str(arr, 4)   # 一致 → 标量


# ============================================================
# StubArm：自包含一阶仿真桩（ctrl_test 旧版扩展）
# ============================================================
class StubArm:
    """离线替代真机的最小桩：记录下发指令 + 一阶跟随模型模拟关节响应。

    - ctrl_hz / home_arm / joint_limits_hard_arm 为类属性（与 JoyArm 公开接口同名）；
    - send_position_arm：记录指令并按一阶模型推进关节（dq=(q_cmd−q)/tau，q+=dq·dt），
      模拟「电机内部位置环驱动关节」的闭环跟踪效果；
    - send_mit_arm：仅记录五元组 (q, dq, kp, kd, tau) 不推进关节——MIT 保持型指令
      的关节位置由外部拖动力决定（拖动示教语义），记录供 ④⑤ 核对缓释与重力补偿；
    - send_velocity_arm：记录速度指令并按速度积分推进关节（q+=dq·dt）——VELOCITY 通道，
      桩原缺该方法，REGISTRY 遍历按成员 MODE 选通道时按需补齐；
    - get_gravity：从构造传入的 joyArm 实例经门面取 pin 真值 G(q)（教学上 tau=G(q)
      可数值核对）；未传实例时退化为 zeros(n)（控制器 dyn 缺失退化路径同理）。
    """

    ctrl_hz = CTRL_HZ                                     # 控制频率 50 Hz（闭环仿真步长与之同步）
    home_arm = np.zeros(6)                                # 类属性缺省：六关节全零（构造按 n_arm 重定维）

    def __init__(self, arm=None, tau: float = SIM_TAU):
        """初始化关节状态与指令记录。

        :param arm: 离线 joyArm 实例（取 n_arm / 硬限位真值 / 重力门面；None 用缺省）。
        :param tau: 关节一阶跟随时间常数（秒），越小跟随越快。
        """
        self._facade = arm                                # 门面 arm（重力真值来源；可为 None）
        self.n_arm = int(arm.n_arm) if arm is not None else 6   # 关节数（控制器首拍广播用）
        self.home_arm = np.zeros(self.n_arm)              # 起点 zeros（到位判据口径与旧版一致）
        self.joint_limits_hard_arm = (                    # 硬限位（有 arm 取真值，无则 ±3 rad 缺省）
            arm.joint_limits_hard_arm if arm is not None
            else JointLimits(q_min=np.full(self.n_arm, -3.0), q_max=np.full(self.n_arm, 3.0),
                             dq_max=np.full(self.n_arm, 5.0), tau_max=np.full(self.n_arm, 30.0)))
        self._st = JointState(q=self.home_arm.copy(), dq=np.zeros(self.n_arm))  # 关节状态（仿真维护）
        self.cmds = []                                    # send_position_arm 指令记录（闭环断言用）
        self.mits = []                                    # send_mit_arm 五元组记录（④⑤核对用）
        self.vels = []                                    # send_velocity_arm 速度指令记录（VELOCITY 通道）
        self._tau = tau                                   # 一阶跟随时间常数

    def n_sends(self) -> int:
        """三通道累计下发条数（契约「零下发 / 仅本模式下发」判定用）。"""
        return len(self.cmds) + len(self.mits) + len(self.vels)   # 位置 + MIT + 速度

    def get_state_arm(self) -> JointState:
        """当前关节状态快照（规划器取规划起点、控制器收状态入参均用它）。"""
        return self._st                                   # 直返内部引用：随推进就地更新

    def get_gravity(self, q) -> np.ndarray:
        """重力矩 G(q)：有门面 arm 时经 pin 门面取真值，否则 zeros(n)（退化口径）。"""
        if self._facade is not None:
            return np.asarray(self._facade.get_gravity(np.asarray(q, dtype=float)), dtype=float)
        return np.zeros(np.asarray(q, dtype=float).shape[0])  # 无门面：无重力补偿（纯阻尼+刚度）

    def drag_to(self, q) -> None:
        """外部拖动：把关节位置直接置为 q（模拟人手拖动到位），速度清零。"""
        self._st.q = np.asarray(q, dtype=float).reshape(-1).copy()  # 拖动后位置（拷贝防外部污染）
        self._st.dq = np.zeros(self.n_arm)                # 缓慢拖动近似零速

    def send_position_arm(self, q, vlim=None, flim=None) -> None:
        """记录位置指令，并按一阶模型把关节向指令位置推进一拍。

        :param q: 目标关节位置向量 (n,)，弧度。
        :param vlim: 速度限制（桩不实现，保留签名与 JoyArm 接口一致）。
        :param flim: follow 限制（同上）。
        """
        q_cmd = np.asarray(q, dtype=float).reshape(-1)    # 统一一维 float 向量
        self.cmds.append(q_cmd.copy())                    # 拷贝存档，防外部原地修改污染记录
        dt = 1.0 / self.ctrl_hz                           # 一拍时长 = 控制周期（20 ms）
        self._st.dq = (q_cmd - self._st.q) / self._tau    # 一阶模型：速度正比位置偏差
        self._st.q = self._st.q + self._st.dq * dt        # 位置按本拍速度推进（模拟电机位置环）

    def send_mit_arm(self, q=None, dq=None, kp=None, kd=None, tau=None) -> None:
        """记录 MIT 五元组指令（不推进关节——关节位置由外部拖动决定，见类 docstring）。"""
        self.mits.append((None if q is None else np.asarray(q, dtype=float).copy(),
                          None if dq is None else np.asarray(dq, dtype=float).copy(),
                          None if kp is None else np.asarray(kp, dtype=float).copy(),
                          None if kd is None else np.asarray(kd, dtype=float).copy(),
                          None if tau is None else np.asarray(tau, dtype=float).copy()))

    def send_velocity_arm(self, dq) -> None:
        """记录速度指令，并按速度积分把关节推进一拍（VELOCITY 通道；桩原缺，按需补齐）。

        与 robotics_check 的 ProbeArm.send_velocity_arm 同口径：q += dq·dt，状态速度置为指令值。

        :param dq: 目标关节速度向量 (n,)，rad/s。
        """
        dq_cmd = np.asarray(dq, dtype=float).reshape(-1)  # 统一一维 float 向量
        self.vels.append(dq_cmd.copy())                   # 拷贝存档，防外部原地修改污染记录
        dt = 1.0 / self.ctrl_hz                           # 一拍时长 = 控制周期（20 ms）
        self._st.q = self._st.q + dq_cmd * dt             # 位置按指令速度积分推进（模拟电机速度环）
        self._st.dq = dq_cmd.copy()                       # 状态速度 = 指令速度


# ============================================================
# 检查函数层：纯计算、返回结构化结果（GUI 填表与 headless 打表共用）
# 每行结果 = {"item": 测试项, "ok": 是否通过, "detail": 证据说明}
# ============================================================
def check_mode_mechanism() -> list:
    """① MODE 机制判定：基类缺省 MIT（各注册成员的 MODE 枚举判定入 ② 通用契约逐成员执行）。

    :return: 单行判定结果（供 ① 节展示与 ⑥ 结论表汇总）。
    """
    return [{"item": "Controller.MODE == MIT（基类缺省）", "ok": Controller.MODE == ControlMode.MIT,
             "detail": f"MODE = {Controller.MODE}；REGISTRY 共 {len(REGISTRY)} 个成员，逐成员 MODE 枚举判定见 ②"}]


def ctrl_yaml_params(arm) -> dict:
    """型号 yaml `robotics.control` 段 → {注册名: 构造参数}（口径同 robotics_check 的 yaml_specs）。

    规格单项为注册名字符串或 {name:..., **参数} 字典；`ctrl_hz` 是 JoyArm 剥离消费的起搏键、
    不传构造器，此处连同选型键 `name` 一并剥离。键存在 = 该成员已配置进 yaml。

    :param arm: 离线 joyArm 对象（get_config 取型号配置深拷贝）。
    :return: {注册名: 构造参数 dict}（空 dict = 已配置但条目仅含起搏键）。
    """
    robotics = arm.get_config().get("robotics") or {}     # robotics 段（缺段按空处理）
    spec = robotics.get("control") or []                  # control 段（缺段按空列表处理）
    out = {}                                              # 返回值累积器
    for s in (spec if isinstance(spec, (list, tuple)) else [spec]):   # 单规格归一为列表
        if isinstance(s, str):                            # 纯注册名字符串：无构造参数
            out[s] = {}
        elif isinstance(s, dict):                         # {name:..., **参数} 字典：剥离选型/起搏键
            out[s.get("name", "")] = {k: v for k, v in s.items() if k not in ("name", "ctrl_hz")}
    return out


def build_ctrl_instance(name: str, params_of: dict) -> tuple:
    """按 robotics_check 的 build_instance 口径构造注册成员：yaml 已配置用其条目参数，否则缺省无参。

    :param name: 注册名（REGISTRY 键）。
    :param params_of: ctrl_yaml_params 的结果（键存在 = 已配置；参数已剥离 ctrl_hz 起搏键）。
    :return: (实例, 参数来源说明) 二元组。
    :raises Exception: 构造失败原样上抛（由调用方记未通过）。
    """
    if name in params_of:                                 # 已配置：yaml 条目参数
        params = params_of[name]                          # 本成员构造参数（可能为空 dict）
        src = f"yaml robotics.control 条目参数 {params}" if params else "yaml robotics.control 条目（仅起搏键）"
        return REGISTRY[name](**params), src
    return REGISTRY[name](), "缺省参数（未配置于 yaml）"    # 未配置：缺省无参构造


def build_members(arm) -> list:
    """遍历 REGISTRY 构造全部被测成员（② 契约与 ③ 闭环共用实例；构造异常记未通过、不中断遍历）。

    :param arm: 离线 joyArm 对象（读型号 yaml robotics.control 段）。
    :return: [{"name", "cls", "mode", "inst"（构造失败为 None）, "src"（参数来源）, "err",
              "params"（yaml 条目参数，未配置为空 dict）, "configured"（yaml 是否配置）}, ...]，
             顺序 = REGISTRY 注册顺序。
    """
    params_of = ctrl_yaml_params(arm)                     # yaml 已配置成员的构造参数
    members = []                                          # 成员记录累积器
    for name, cls in REGISTRY.items():                    # 注册表全成员逐个构造（新成员自动纳入）
        mode = getattr(cls, "MODE", None)                 # 类属性 MODE（合法性在 ② 判定）
        try:
            inst, src = build_ctrl_instance(name, params_of)   # 与 robotics_check 第二级同口径
            members.append({"name": name, "cls": cls, "mode": mode, "inst": inst, "src": src, "err": None,
                            "params": params_of.get(name, {}), "configured": name in params_of})
        except Exception as e:                            # 构造失败：② 出一行未通过，成员保留供展示
            members.append({"name": name, "cls": cls, "mode": mode, "inst": None, "src": "构造失败",
                            "err": e, "params": params_of.get(name, {}), "configured": name in params_of})
    return members


def effective_params(cls, params: dict, n: int) -> dict:
    """生效构造参数（④⑤ 专属节判据真值）：yaml 条目参数覆盖构造器签名缺省，逐项广播为 (n,)。

    :param cls: 成员类（取构造器签名缺省值）。
    :param params: yaml 条目参数（已剥离起搏键；未配置为空 dict → 全取签名缺省）。
    :param n: 关节数 n_arm（标量广播目标维数）。
    :return: {参数名: (n,) float 数组}。
    :raises ValueError: 参数长度 ≠ n（无法广播；② 首拍同样会暴露该错配）。
    """
    eff = {k: p.default for k, p in inspect.signature(cls).parameters.items()   # 签名缺省值
           if p.default is not inspect.Parameter.empty}
    eff.update(params)                                    # yaml 条目参数覆盖缺省
    return {k: np.broadcast_to(np.asarray(v, dtype=float), (n,)).copy() for k, v in eff.items()}


def fresh_ctrl_instance(member: dict):
    """按成员记录的构造口径新建实例（与 build_ctrl_instance 同表达式，④⑤ 每序列新建）。

    控制器有状态（drag_teach 平衡点锚定首拍），复用实例会把上一序列的 q_eq 带入下一序列。
    """
    return REGISTRY[member["name"]](**member["params"])   # 未配置成员 params={} → 无参构造


def src_note(setup: dict) -> str:
    """④⑤ 明细的构造来源短注：yaml 未配置回退无参时注明（已配置时 ① 表已示来源，留空）。"""
    return "" if setup["member"]["configured"] else "；构造：缺省无参（yaml 未配置）"


def drag_setup(arm, members: list) -> dict:
    """④⑤ 专属节准备（按注册名 DRAG_NAME 点名，系特性检查）：构造口径与生效判据参数。

    :param arm: 离线 joyArm 对象。
    :param members: build_members 的结果。
    :return: {"state": "ok" | "obs" | "fail", "member"（成员记录，仅 ok）, "src"（构造来源，仅 ok）,
              "kd"/"kp"/"threshold"/"step_rate"（生效参数 (n,)，仅 ok）, "row"（非 ok 时一行结果）}。
              ok = 已注册且构造成功；obs（ok=None 不计断言）= 构造失败或判据参数不可广播
              （失败已在 ② 记录）；fail（计断言）= REGISTRY 无该成员（防专属节静默缩水）。
    """
    m = next((x for x in members if x["name"] == DRAG_NAME), None)
    if m is None:                                         # 未注册：专属节失去被测对象
        return {"state": "fail", "row": {"item": f"专属节成员已注册（{DRAG_NAME}）", "ok": False,
                                         "detail": "REGISTRY 无该成员：④⑤ 失去被测对象"
                                                   "（成员改名/移除时须同步更新 DRAG_NAME）"}}
    if m["err"] is not None:                              # 构造失败：失败已在 ② 记录，④⑤ 不适用
        return {"state": "obs", "row": {"item": "④⑤ 不适用（构造失败，见 ② 契约表）", "ok": None,
                                        "detail": f"{type(m['err']).__name__}：{brief(m['err'])}"}}
    try:
        eff = effective_params(m["cls"], m["params"], arm.n_arm)   # 判据参数（长度 ≠ n_arm 在此暴露）
    except Exception as e:
        return {"state": "obs", "row": {"item": "④⑤ 不适用（判据参数无法按 n_arm 广播，② 首拍将记未通过）",
                                        "ok": None, "detail": f"{type(e).__name__}：{brief(e)}"}}
    return {"state": "ok", "member": m, "src": m["src"], **eff}


def refusal_case(rows: list, inst, arm, kind: str, item: str, target, state, accept_false: bool) -> None:
    """追加一行「无效输入明确拒发」判定：抛 ValueError（或允许时返 False）且三通道零下发。

    :param rows: 结果行累积器（就地追加）。
    :param inst: 被测控制器实例。
    :param arm: 离线 joyArm 对象（新建 StubArm 用）。
    :param kind: 行类别键（"missing" / "nan"，GUI 建表取列用）。
    :param item: 测试项文案。
    :param target: 目标帧（POSITION/VELOCITY 的无效项注入处）。
    :param state: 关节状态（MIT 的无效项注入处；None = 用桩自身有效状态）。
    :param accept_false: 返 False 是否也算明确拒发（False 时只认 ValueError）。
    """
    stub = StubArm(arm)                                   # 全新桩：验证拒发时零下发
    try:
        ret = inst.step(stub, target, stub.get_state_arm() if state is None else state)
        refused = isinstance(ret, (bool, np.bool_)) and not bool(ret)   # 返回布尔 False
        ok = accept_false and refused and stub.n_sends() == 0           # 返 False 且零下发
        detail = f"返回 {ret}；下发 {stub.n_sends()} 条" + ("" if accept_false else "（未抛 ValueError）")
    except ValueError as e:                               # 按契约抛错拒发（消息原文摘要）
        ok = stub.n_sends() == 0                          # 抛错且零下发才算通过
        detail = f"{brief(e)}；下发 {stub.n_sends()} 条"
    except Exception as e:                                # 其他异常不属明确拒发，记未通过
        ok, detail = False, f"{type(e).__name__}：{brief(e)}（非明确拒发）"
    rows.append({"kind": kind, "item": item, "ok": ok, "detail": detail})


def check_contract(arm, q_valid: np.ndarray, members: list) -> dict:
    """② 通用契约集（REGISTRY 全成员逐个必跑，返回逐用例实测记录）。

    每成员四项：MODE 是 ControlMode 枚举 / 有效输入 step 返 True 且恰一次本模式下发 /
    主参考量缺失拒发零下发 / 主参考量含 NaN 拒发零下发。域特有逻辑按 MODE 适配：
      - 有效输入：全量有效目标帧（q/dq/ddq/tau 齐备）+ 有效状态，各模式通用；POSITION /
        VELOCITY 另核对下发 == 主参考量（target.q / target.dq），MIT 只核对条数；
      - POSITION / VELOCITY 拒发：无效项注入 target 主参考量（状态保持有效）——TrajFrame()
        缺参考量须抛 ValueError，含 NaN 须明确拒发（ValueError 或返 False）；
      - MIT 拒发：target 与 joint_state 同时无效才是必拒输入（MIT 成员可能由状态驱动如
        拖动示教忽略 target，也可能跟踪 target），缺失与含 NaN 均须明确拒发。
    构造失败的成员只出 MODE 行 + 一行构造未通过（其余用例失去前提）。

    :param arm: 离线 joyArm 对象（StubArm 取真值重力/限位）。
    :param q_valid: 有效目标 q（软限位内随机采样，种子 SEED_CONTRACT）。
    :param members: build_members 的结果（实例与 MODE 信息）。
    :return: {注册名: [行...]}（行结构见本层注释，另含 "kind" 供 GUI 建表取列）。
    """
    out = {}                                              # 逐成员用例记录
    rng_nan = np.random.default_rng(SEED_NAN)             # NaN 注入关节抽取（独立种子，逐成员各抽一次）
    dq_max = arm.joint_limits_soft_arm.dq_max             # 软限位速度上界（速度参考不得越出）
    dq_valid = np.clip(q_valid / TRAJ_DUR, -dq_max, dq_max)   # 有效速度参考（目标尺度的确定性换算）
    for m in members:                                     # 注册表全成员逐个核对
        name, mode, inst = m["name"], m["mode"], m["inst"]
        rows = [{"kind": "mode", "item": "MODE 是 ControlMode 枚举",   # 通用契约 1：MODE 合法
                 "ok": isinstance(mode, ControlMode), "detail": f"MODE = {mode}"}]
        out[name] = rows                                  # 先登记：后续用例就地追加
        if inst is None:                                  # 构造失败：记一行未通过，跳过其余用例
            rows.append({"kind": "construct", "item": "构造被测实例（yaml 条目参数 / 缺省无参）",
                         "ok": False, "detail": f"{type(m['err']).__name__}：{brief(m['err'])}"})
            continue
        key = SEND_KEY_OF.get(mode)                       # 本模式下发通道（MODE 非法时为 None）
        main = "dq" if mode is ControlMode.VELOCITY else "q"   # 主参考量字段（VELOCITY 为 dq，其余为 q）
        ref = None if mode is ControlMode.MIT else (dq_valid if main == "dq" else q_valid)   # 直发核对参考
        zeros = np.zeros_like(q_valid)                    # 零向量（加速度 / 前馈力矩 / 状态速度占位）
        full = TrajFrame(q=q_valid.copy(), dq=dq_valid.copy(), ddq=zeros.copy(), tau=zeros.copy())  # 全量有效帧（拷贝）

        stub = StubArm(arm)                               # 全新桩：指令记录从零开始
        try:                                              # 通用契约 2：有效输入恰一次本模式下发
            ret = inst.step(stub, full, stub.get_state_arm())
            own = getattr(stub, key) if key else []       # 本模式通道记录
            n_other = stub.n_sends() - len(own)           # 其他通道下发条数（须为 0）
            same = ref is None or (len(own) == 1 and bool(np.allclose(own[0], ref)))   # 下发 == 参考
            note = "MIT 只核对条数" if ref is None else f"== 参考 {main}：{same}"
            ok = isinstance(ret, (bool, np.bool_)) and bool(ret) and len(own) == 1 and n_other == 0 and same
            detail = f"返回 {ret}；本模式下发 {len(own)} 条 / 其他模式 {n_other} 条（{note}）"
        except Exception as e:                            # 有效输入不应抛错
            ok, detail = False, f"{type(e).__name__}：{brief(e)}"
        rows.append({"kind": "valid", "item": f"有效输入 → True 且恰一次 {getattr(mode, 'name', mode)} 下发",
                     "ok": ok, "detail": detail})

        bad = np.asarray(dq_valid if main == "dq" else q_valid, dtype=float).copy()   # 复制有效参考再注入坏值
        bad[int(rng_nan.integers(0, len(bad)))] = np.nan  # 本成员 NaN 注入关节（随机选一关节）
        if mode is ControlMode.MIT:                       # 通用契约 3/4（MIT）：target 与状态同时无效
            refusal_case(rows, inst, arm, "missing", "target 与 joint_state 均缺 q → 明确拒发且零下发",
                         TrajFrame(), JointState(q=None), accept_false=True)
            refusal_case(rows, inst, arm, "nan", "target.q 与 joint_state.q 均含 NaN → 明确拒发且零下发",
                         TrajFrame(q=bad), JointState(q=bad.copy(), dq=zeros), accept_false=True)
        else:                                             # 通用契约 3/4（POSITION/VELOCITY）：无效项在 target
            refusal_case(rows, inst, arm, "missing", f"TrajFrame() 缺 {main} → ValueError 且零下发",
                         TrajFrame(), None, accept_false=False)
            refusal_case(rows, inst, arm, "nan", f"target.{main} 含 NaN → 明确拒发且零下发",
                         TrajFrame(**{main: bad}), None, accept_false=True)
    return out


def run_closed_loop(arm, inst, q_goal: np.ndarray, t_traj: float = TRAJ_DUR, n_tick: int = N_TICKS) -> dict:
    """③ 闭环仿真（POSITION/VELOCITY 成员复用集）：cubic 规划器 + 被测控制器 + StubArm 串联。

    逐拍「规划器 sample 出参考帧 → 控制器 step 下发 → 桩推进一拍」。主参考量与通道按
    成员 MODE 选用：POSITION 跟踪 frame.q（桩一阶推进）；VELOCITY 跟踪 frame.dq（桩按速度
    积分，cubic sample 恒含 dq）。MIT 成员不进本函数（闭环记不适用，见 run_all_checks）。

    :param arm: 离线 joyArm 对象（StubArm 取真值重力/限位）。
    :param inst: 被测控制器实例（MODE 须为 POSITION 或 VELOCITY）。
    :param q_goal: 目标关节角 rad。
    :param t_traj: 轨迹时长 s（plan 目标时刻 = now + t_traj）。
    :param n_tick: 闭环拍数。
    :return: {"ok_plan", "q_refs"（逐拍主参考量）, "q_acts", "oks", "err_final", "arrived",
              "sent_eq_ref", "conv_tick", "n_cmds"}。
    """
    mode = type(inst).MODE                                # 成员电机模式（决定主参考量与下发通道）
    stub = StubArm(arm)                                   # 被控对象：一阶跟随（tau=SIM_TAU）
    planner = SingleJointCubicTrajPlanner()               # 规划器：三次多项式到单点目标
    ok_plan = planner.plan(stub, TrajFrame(time=time.time() + t_traj, q=q_goal))  # now 起 t_traj 到达
    t0 = time.time()                                      # 仿真零点（sample 按绝对时间求值）
    dt = 1.0 / stub.ctrl_hz                               # 一拍时长（20 ms）
    sent = getattr(stub, SEND_KEY_OF[mode])               # 本模式通道记录（逐拍下发核对用）
    q_refs, q_acts, oks = [], [], []                      # 每拍参考 / 实际 / step 返回记录
    for k in range(n_tick):                               # 闭环主循环
        frame = planner.sample(t0 + k * dt)               # 本拍参考帧（超末端自动钳位保持）
        oks.append(inst.step(stub, frame, stub.get_state_arm()))  # 控制器下发本拍指令
        ref = frame.q if mode is ControlMode.POSITION else frame.dq   # 本拍主参考量（q 或 dq）
        q_refs.append(np.asarray(ref, dtype=float).copy())    # 存参考（拷贝防篡改）
        q_acts.append(stub.get_state_arm().q.copy())      # 存指令作用后的实际关节角
    err = np.abs(q_acts[-1] - q_goal)                     # 末拍逐关节绝对误差
    conv_tick = next((k for k in range(n_tick)            # 收敛拍数：首拍进入到位容差
                      if float(np.abs(q_acts[k] - q_goal).max()) < TOL_ARRIVE), None)
    eq_ref = len(sent) == n_tick and all(bool(np.allclose(sent[k], q_refs[k])) for k in range(n_tick))  # 下发==参考
    return {"ok_plan": bool(ok_plan), "q_refs": q_refs, "q_acts": q_acts, "oks": oks, "err_final": float(err.max()),
            "arrived": bool(err.max() < TOL_ARRIVE), "sent_eq_ref": eq_ref, "conv_tick": conv_tick, "n_cmds": len(sent)}


def run_drag_release(arm, drag: dict, q_drag: np.ndarray) -> dict:
    """④ 拖动示教平衡点缓释：外部拖动分阶跃逼近目标，逐拍 step 观测 q_eq 收敛。

    drag_teach 专属节（系特性检查，按注册名 DRAG_NAME 点名）：每序列经 fresh_ctrl_instance
    以 build_members 同口径（yaml 条目参数，未配置回退无参）新建实例——控制器有状态（平衡点
    锚定首拍），复用实例会把上一序列的 q_eq 带入下一序列；判据参数（threshold/step_rate）取
    drag_setup 的生效构造值而非文件常量，yaml 改配置即改判据。
    拖动序列 = N_DRAG_STEPS 步阶跃（每步驻留 N_DRAG_PER_STEP 拍）+ N_DRAG_HOLD 拍保持；
    逐拍记录外部 q（拖动位置）与下发 q_eq（MIT 指令首元），判定缓释四性质。

    :param arm: 离线 joyArm 对象（重力门面真值）。
    :param drag: drag_setup 的结果（state 须为 "ok"）。
    :param q_drag: 拖动目标 rad（终点位置）。
    :return: {"qs", "q_eqs", "taus", "thr_txt", "rate_txt", "src", "gap_final", "converged",
              "step_ok", "thresh_ok", "bounded", "conv_tick", "n_cmds"}。
    """
    ctrl = fresh_ctrl_instance(drag["member"])           # 全新实例（防平衡点跨序列携带）
    thr, rate = drag["threshold"], drag["step_rate"]     # 生效判据参数（逐关节 (n,)）
    stub = StubArm(arm)                                   # 桩：drag_to 模拟外力，mits 记录 q_eq
    qs, q_eqs = [], []                                    # 逐拍外部 q / 下发平衡点 q_eq
    for i in range(N_DRAG_STEPS):                         # 分步阶跃逼近拖动目标
        q_step = q_drag * (i + 1) / N_DRAG_STEPS          # 本步拖到位置（线性插值）
        for _ in range(N_DRAG_PER_STEP):                  # 每步驻留：观察缓释跟随
            stub.drag_to(q_step)                          # 人手拖到位（外力决定位置）
            ctrl.step(stub, TrajFrame(), stub.get_state_arm())  # 每拍保持指令
            qs.append(stub.get_state_arm().q.copy())      # 记录外部位置
            q_eqs.append(stub.mits[-1][0].copy())         # 记录本拍下发 q_eq
    for _ in range(N_DRAG_HOLD):                          # 末步后保持：充分缓释入阈
        stub.drag_to(q_drag)
        ctrl.step(stub, TrajFrame(), stub.get_state_arm())
        qs.append(stub.get_state_arm().q.copy())
        q_eqs.append(stub.mits[-1][0].copy())
    n_all = len(qs)                                       # 总拍数（85 = 5×12 + 25）
    gap = [float(np.abs(q_eqs[k] - q_drag).max()) for k in range(n_all)]  # 逐拍 max|q_eq − q_drag|
    in_thr = [bool(np.all(np.abs(q_eqs[k] - q_drag) <= thr)) for k in range(n_all)]   # 逐拍逐关节入阈
    conv_tick = next((k for k in range(n_all) if in_thr[k]), None)  # 首拍全关节入阈
    step_ok, thresh_ok = True, True                       # 步进率上限 / 阈值语义判定
    for k in range(1, n_all):                             # 逐拍核对平衡点增量（控制器内部口径）
        diff = qs[k] - q_eqs[k - 1]                       # 本拍偏差：step 读本拍拖动后的 q（非上拍）
        mask = np.abs(diff) > thr                         # 越阈关节集合（逐关节 threshold）
        delta = q_eqs[k] - q_eqs[k - 1]                   # 本拍平衡点增量
        expect = rate * diff                              # 期望增量 = step_rate × 偏差
        step_ok &= bool(np.all(np.abs(delta) <= np.abs(expect) + 1e-12))  # 增量不超步进率上限
        thresh_ok &= bool(np.allclose(delta[mask], expect[mask], atol=1e-12))  # 越阈按率跟随
        thresh_ok &= bool(np.all(delta[~mask] == 0.0))    # 未越阈关节不动（threshold 语义）
    bound = float(np.abs(q_drag).max()) + float(thr.max()) + 1e-9  # 平衡点理论上界
    return {"qs": qs, "q_eqs": q_eqs, "dqs": [m[1] for m in stub.mits],   # 逐拍外部 q / q_eq / dq
            "kps": [m[2] for m in stub.mits], "kds": [m[3] for m in stub.mits],  # 逐拍 kp / kd
            "taus": [m[4] for m in stub.mits], "gap_final": gap[-1],
            "thr_txt": fmt_param(thr), "rate_txt": fmt_param(rate), "src": src_note(drag),
            "converged": in_thr[-1], "step_ok": bool(step_ok), "thresh_ok": bool(thresh_ok),
            "bounded": bool(max(float(np.abs(q).max()) for q in q_eqs) <= bound),
            "conv_tick": conv_tick, "n_cmds": len(stub.mits)}


def check_mit_commands(arm, drag_res: dict, setup: dict) -> list:
    """⑤ MIT 指令五元组核对：dq 恒 0、kp/kd 恒等于生效构造参数、tau == 门面 G(q)。

    全部逐拍实测（数据源 = ④ 固定目标缓释序列的 StubArm.mits 记录）；kp/kd 期望值取
    drag_setup 的生效构造参数（yaml 条目参数覆盖签名缺省），非文件常量。

    :param arm: 离线 joyArm 对象（重力门面真值）。
    :param drag_res: run_drag_release 的结果（逐拍 qs / dqs / kps / kds / taus）。
    :param setup: drag_setup 的结果（生效 kp / kd）。
    :return: 三行判定结果。
    """
    qs, dqs, kps, kds, taus = (drag_res["qs"], drag_res["dqs"],   # 逐拍记录五元组（q 见 q_eqs）
                               drag_res["kps"], drag_res["kds"], drag_res["taus"])
    kp_exp, kd_exp = setup["kp"], setup["kd"]             # 期望增益（生效构造参数 (n,)）
    n = len(qs)                                           # 总拍数
    rows = []                                             # 结果行累积器
    ok_dq = all(d is not None and bool(np.all(d == 0.0)) for d in dqs)  # dq 逐拍全 0
    rows.append({"item": "MIT 指令 dq 恒 0（平衡点保持，无速度前馈）", "ok": ok_dq,
                 "detail": f"{n} 拍逐拍实测 dq 全 0：{ok_dq}"})
    ok_gain = all(bool(np.allclose(kp, kp_exp)) and bool(np.allclose(kd, kd_exp))  # 增益恒等生效值
                  for kp, kd in zip(kps, kds))
    rows.append({"item": "MIT kp/kd 恒等于构造参数（首拍广播后）", "ok": ok_gain,
                 "detail": f"kp 恒 {fmt_param(kp_exp)}、kd 恒 {fmt_param(kd_exp)}"
                           f"（{n} 拍逐拍比对{src_note(setup)}）"})
    devs = [float(np.abs(taus[k] - arm.get_gravity(qs[k])).max()) for k in range(n)]  # 逐拍 tau 偏差
    rows.append({"item": "MIT tau == 门面 G(q)（重力补偿，atol 1e-9）", "ok": max(devs) <= 1e-9,
                 "detail": f"{n} 拍逐拍对比 pin 重力门面（max 偏差 {max(devs):.1e} N·m）"})
    return rows


def loop_rows(loop: dict, label: str) -> list:
    """③ 闭环仿真断言行：到位 / 逐拍下发=参考 / step 全 True。"""
    conv = loop["conv_tick"] if loop["conv_tick"] is not None else f">{N_TICKS}"  # 收敛拍数（或未达）
    return [{"item": f"{label}：末态到位（max|q_act−q_goal| < {TOL_ARRIVE}）", "ok": loop["arrived"],
             "detail": f"末态误差 {loop['err_final']:.5f} rad；收敛拍 {conv}"},
            {"item": f"{label}：逐拍下发 == 参考值", "ok": loop["sent_eq_ref"],
             "detail": f"{loop['n_cmds']} 拍指令与规划参考逐拍一致"},
            {"item": f"{label}：step 全部返回 True", "ok": all(loop["oks"]) and loop["ok_plan"],
             "detail": f"规划成功 {loop['ok_plan']}；{len(loop['oks'])} 拍全 True：{all(loop['oks'])}"}]


def drag_rows(drag: dict, label: str) -> list:
    """④ 缓释断言行：收敛 / 步进率上限 / threshold 语义 / 有界不发散（判据参数取生效值）。"""
    conv = f"拍 {drag['conv_tick']}" if drag["conv_tick"] is not None else "未入阈"
    return [{"item": f"{label}：平衡点收敛入阈（max|q_eq−q_drag| ≤ {drag['thr_txt']}）",
             "ok": drag["converged"], "detail": f"末拍差距 {drag['gap_final']:.5f} rad；{conv}{drag['src']}"},
            {"item": f"{label}：每拍增量 ≤ step_rate×|偏差|（步进率上限）", "ok": drag["step_ok"],
             "detail": f"逐拍核对 {len(drag['q_eqs'])} 拍（step_rate={drag['rate_txt']}{drag['src']}）"},
            {"item": f"{label}：未越阈关节不动 / 越阈按率跟随（threshold 语义）", "ok": drag["thresh_ok"],
             "detail": f"逐拍 mask 核对（threshold={drag['thr_txt']}{drag['src']}）"},
            {"item": f"{label}：有界不发散", "ok": drag["bounded"],
             "detail": f"max|q_eq| ≤ max|q_drag| + threshold{drag['src']}"}]


def rand_goal_lims(arm) -> JointLimits:
    """随机闭环目标的缩幅限位域：±LOOP_RAND_AMP 与软限位求交（保证 50 拍内进容差）。"""
    soft = arm.joint_limits_soft_arm                     # 软限位（采样域不得越出）
    amp = np.full(arm.n_arm, LOOP_RAND_AMP)              # 缩幅幅值
    return JointLimits(q_min=np.clip(-amp, soft.q_min, soft.q_max),   # 下限（交软限位）
                       q_max=np.clip(amp, soft.q_min, soft.q_max),    # 上限
                       dq_max=soft.dq_max, tau_max=soft.tau_max)      # 其余限位透传


def run_all_checks(arm, q_goal: np.ndarray, t_traj: float) -> dict:
    """执行全部检查（GUI 与 headless 共用入口），返回结构化结果。

    :param arm: 离线 joyArm 对象。
    :param q_goal: 固定用例目标 q（GUI 输入或 headless 缺省 Q_GOAL）。
    :param t_traj: 轨迹时长 s（固定用例；随机用例同值）。
    :return: {"mode": [...], "members": [...], "contract": {注册名: [...]}, "loop_cases": [...],
              "loop_skips": [...]（观察项 ok=None）, "drag_setup", "drag_goal", "drag_rand",
              "q_rand_drag", "mit": [...], "drag_extra": [...]}。
    """
    rng_c = np.random.default_rng(SEED_CONTRACT)          # 契约有效目标（固定种子可复现）
    q_valid = rand_within_limits(arm.joint_limits_soft_arm, rng=rng_c)   # 软限位内随机
    q_rand_loop = rand_within_limits(rand_goal_lims(arm), rng=np.random.default_rng(SEED_LOOP))    # ③ 随机目标
    q_rand_drag = rand_within_limits(rand_goal_lims(arm), rng=np.random.default_rng(SEED_DRAG))    # ④ 随机目标
    members = build_members(arm)                          # REGISTRY 全成员构造（②③④⑤ 共用）
    drag = drag_setup(arm, members)                       # ④⑤ 专属节准备（点名 + 生效判据参数）
    loop_names = {m["name"] for m in members if m["inst"] is not None and m["mode"] in LOOP_MODES}   # 闭环集成员
    multi = len(loop_names) > 1                           # 多成员时闭环标签附注册名区分
    loop_cases = []                                       # ③ 闭环用例（每成员固定 + 随机两目标）
    for m in members:
        if m["name"] not in loop_names:
            continue                                      # MIT / 构造失败成员不进闭环集
        tag = f"（{m['name']}）" if multi else ""          # 标签后缀（单成员保持旧版短标签）
        loop_cases.append({"name": m["name"], "label": f"闭环-固定目标{tag}", "q_src": None,
                           "loop": run_closed_loop(arm, m["inst"], q_goal, t_traj)})
        loop_cases.append({"name": m["name"], "label": f"闭环-随机目标{tag}", "q_src": q_rand_loop,
                           "loop": run_closed_loop(arm, m["inst"], q_rand_loop, t_traj)})
    loop_skips = []                                       # ③ 闭环不适用观察项（ok=None，不计断言）
    for m in members:
        if m["name"] in loop_names:
            continue                                      # 已进闭环集
        if m["err"] is not None:                          # 构造失败：闭环失去前提（失败已在 ② 记录）
            reason = "构造失败（见 ② 契约表），闭环不适用"
        else:                                             # MIT：离线一阶模型无法判定（robotics_check 同口径）
            reason = "MIT 模式离线一阶模型无法判定收敛（SKIP 语义，同 robotics_check，真机/仿真验收）"
            reason += "；缓释跟随特性见 ④" if m["name"] == DRAG_NAME else ""   # drag_teach 另有专属节
        item = f"闭环不适用（{m['name']}）"                 # 测试项文案（结果列显「观察」，不计断言）
        loop_skips.append({"name": m["name"], "row": {"item": item, "ok": None, "detail": reason}})
    if drag["state"] == "ok":                             # 专属节正常：两目标缓释 + 五元组核对
        try:
            drag_goal = run_drag_release(arm, drag, q_goal)       # ④ 固定目标缓释（目标同输入 q）
            drag_rand = run_drag_release(arm, drag, q_rand_drag)  # ④ 随机目标缓释
            mit_rows = check_mit_commands(arm, drag_goal, drag)   # ⑤ 五元组（数据源 = ④ 固定序列）
            drag_extra = []                               # 正常路径无前提/执行失败行
        except Exception as e:                            # 执行异常：记一行未通过（不静默崩溃）
            drag_goal = drag_rand = None
            mit_rows, drag_extra = [], [{"item": "④⑤ 专属节可执行（缓释序列步进无异常）", "ok": False,
                                         "detail": f"{type(e).__name__}：{brief(e)}"}]
    else:                                                 # 前提失败：一行结果（fail 计断言 / obs 观察）
        drag_goal = drag_rand = None
        mit_rows, drag_extra = [], [drag["row"]]
    return {"mode": check_mode_mechanism(),               # ① MODE 机制（基类缺省）
            "members": members,                           # REGISTRY 全成员构造信息
            "contract": check_contract(arm, q_valid, members),   # ② 通用契约（逐成员）
            "loop_cases": loop_cases,                     # ③ 闭环用例（POSITION/VELOCITY 成员）
            "loop_skips": loop_skips,                     # ③ 闭环不适用观察项（不计断言）
            "drag_setup": drag,                           # ④⑤ 专属节构造信息（headless/GUI 共用）
            "drag_goal": drag_goal,                       # ④ 固定目标缓释结果（前提失败为 None）
            "drag_rand": drag_rand,                       # ④ 随机目标缓释（同上）
            "q_rand_drag": q_rand_drag,                   # ④ 随机目标（展示用）
            "mit": mit_rows,                              # ⑤ 五元组断言（前提失败为空）
            "drag_extra": drag_extra}                     # ④⑤ 前提/执行失败行（正常为空）


def all_rows(res: dict) -> list:
    """汇总全部结果行（⑥ 结论表数据源）：顺序 = ①②③④⑤；观察项 ok=None 不计断言。

    :return: [(节号, 行), ...]；行含 {"item", "ok"（True/False/None=观察）, "detail"}。
    """
    rows = []                                             # (节号, 行) 累积
    for r in res["mode"]:                                 # ① 基类 MODE 机制
        rows.append(("①", r))
    for m in res["members"]:                              # ② 逐成员通用契约（MODE/构造/下发/拒发）
        for r in res["contract"][m["name"]]:              # 测试项前缀注册名：同 MODE 多成员时不混淆
            rows.append(("②", {**r, "item": f"{m['name']}：{r['item']}"}))
    for case in res["loop_cases"]:                        # ③ 闭环断言（POSITION/VELOCITY 成员）
        for r in loop_rows(case["loop"], case["label"]):
            rows.append(("③", r))
    for skip in res["loop_skips"]:                        # ③ 闭环不适用观察项（ok=None 不计断言）
        rows.append(("③", skip["row"]))
    for r in res["drag_extra"]:                           # ④⑤ 前提/执行失败行（正常为空）
        rows.append(("④⑤", r))
    if res["drag_goal"] is not None:                      # ④ 缓释断言（前提失败时无序列）
        for r in drag_rows(res["drag_goal"], "缓释-固定目标"):
            rows.append(("④", r))
        for r in drag_rows(res["drag_rand"], "缓释-随机目标"):
            rows.append(("④", r))
    for r in res["mit"]:                                  # ⑤ 五元组断言
        rows.append(("⑤", r))
    return rows


# ============================================================
# headless 形态：纯 CLI 输出（①~⑥ 大节 + 分析结论表 + 断言统计）
# ============================================================
def print_headless(res: dict, arm, model: str) -> int:
    """headless 全量输出：六节报告 + 结论表 + 断言统计行；返回退出码（全过 0）。"""
    dt = 1.0 / CTRL_HZ                                    # 一拍时长（展示用）
    print("=" * 78)
    print(f"ctrl 控制律测试：型号 {model}（离线，无需硬件，--headless CLI 形态）")
    print(f"   StubArm 一阶仿真：ctrl_hz={CTRL_HZ:g} Hz、tau={SIM_TAU} s、起点 zeros({arm.n_arm})、"
          f"重力经 joyArm 门面 get_gravity")
    print(f"   被测成员遍历 REGISTRY 构造（{len(REGISTRY)} 个）：yaml robotics.control 已配置用"
          f"条目参数（剥离 ctrl_hz）、未配置缺省无参（口径同 robotics_check）")

    print("=" * 78)                                       # ①
    print("① control 域契约与 MODE 机制（Controller 基类 / REGISTRY 全体注册成员）")
    print("-" * 78)
    print("    step(arm, target, joint_state) -> bool——每控制拍一次，算出单步指令经 arm 下发；")
    print("    MODE 类属性声明本控制律所需电机模式：POSITION/VELOCITY 查 target 主参考量（q/dq，缺失或")
    print("    含 NaN 拒发）；MIT 成员 target 与 joint_state 同时无效须拒发（拖动示教由状态驱动、忽略 target）。")
    print("    机制：切换控制器时 JoyArm 校验 MODE 合法性；MOTION 态每拍 FSM 自愈——")
    print("    只读一次实际模式，与 MODE 不一致先切模式、再核使能，失败下一拍重试。")
    mode_ok_of = {m["name"]: res["contract"][m["name"]][0]["ok"] for m in res["members"]}   # ② 首行 MODE 枚举判定
    print_table(["控制律成员", "MODE 类属性", "构造来源", "枚举判定"],
                [["Controller（基类）", str(Controller.MODE), "—（仅机制说明）",
                  "通过" if res["mode"][0]["ok"] else "未通过"]]
                + [[m["name"], str(m["mode"]), brief(m["src"], 40),
                    "通过" if mode_ok_of[m["name"]] else "未通过"] for m in res["members"]],
                [33, 21, 48, 8])

    print("=" * 78)                                       # ②
    print(f"② 契约测试：StubArm 捕获下发序列，REGISTRY 全成员通用契约逐条核对（有效目标种子 {SEED_CONTRACT}；"
          f"NaN 注入种子 {SEED_NAN}）")
    print("    MIT 成员无效状态将触发一次 logger 告警（终端上方仅一条为预期行为）。")
    for m in res["members"]:
        print("-" * 78)
        print(f"    {m['name']}（{m['mode']}；构造：{brief(m['src'])}）")
        for r in res["contract"][m["name"]]:
            print(f"    [{verdict(r['ok'])}] {r['item']}")
            print(f"            {r['detail']}")

    print("=" * 78)                                       # ③
    print("③ 闭环仿真：cubic 规划器 + 被测成员（POSITION/VELOCITY）+ 一阶跟随 StubArm")
    for case in res["loop_cases"]:
        loop = case["loop"]                               # 本用例闭环结果
        print("-" * 78)
        src = "Q_GOAL" if case["q_src"] is None else f"种子 {SEED_LOOP} 采样"
        print(f"    {case['label']}（{src}；控制器 {case['name']}；轨迹 {TRAJ_DUR:.2f} s / "
              f"{CTRL_HZ:g} Hz / {N_TICKS} 拍，容差 {TOL_ARRIVE} rad）")
        if case["q_src"] is not None:
            print(f"    q_goal (rad)：{vec_str(case['q_src'], 2)}")
        print_table(["拍", "τ(s)", "关节0 参考", "关节0 q_act", "‖e‖ (rad)"],
                    [[f"{k}", f"{k * dt:.2f}", f"{loop['q_refs'][k][0]:+.4f}",
                      f"{loop['q_acts'][k][0]:+.4f}",
                      f"{np.linalg.norm(loop['q_refs'][k] - loop['q_acts'][k]):.5f}"]
                     for k in range(N_TICKS) if k % 10 == 0 or k == N_TICKS - 1],
                    [6, 8, 14, 14, 12])
        for tag, k in (("首拍", 0), ("中拍", N_TICKS // 2), ("末拍", N_TICKS - 1)):  # 三代表时刻全关节对比
            print(f"    {pad(tag + f'（k={k}）', 14)}参考：{vec_str(loop['q_refs'][k], 2)}")
            print(f"    {pad('', 14)}q_act：{vec_str(loop['q_acts'][k], 2)}")
        print(f"    末态 max|q_act−q_goal| = {loop['err_final']:.5f} rad → "
              f"{'到位' if loop['arrived'] else '未到位'}；"
              f"收敛拍 {loop['conv_tick'] if loop['conv_tick'] is not None else f'>{N_TICKS}'}")
    if res["loop_skips"]:                                 # 闭环不适用成员（观察项，不计断言）
        print("-" * 78)
    for skip in res["loop_skips"]:
        print(f"    [{verdict(skip['row']['ok'])}] {skip['row']['item']}")
        print(f"            {skip['row']['detail']}")

    print("=" * 78)                                       # ④
    print("④ 拖动示教平衡点缓释：外部拖动分阶跃逼近 + 逐拍 step 观测 q_eq（MIT 保持）")
    for row in res["drag_extra"]:                         # ④⑤ 前提/执行失败行（正常为空，不打印）
        print(f"    [{verdict(row['ok'])}] {row['item']}")
        print(f"            {row['detail']}")
    if res["drag_goal"] is not None:                      # 正常路径：被测实例说明 + 两目标缓释序列
        setup = res["drag_setup"]                         # 专属节构造信息（生效判据参数）
        print(f"    被测实例：{DRAG_NAME}（构造：{brief(setup['src'])}；"
              f"threshold={fmt_param(setup['threshold'])}、step_rate={fmt_param(setup['step_rate'])}）")
        for drag, label, q_drag in ((res["drag_goal"], "固定目标", Q_GOAL),
                                    (res["drag_rand"], "随机目标", res["q_rand_drag"])):
            print("-" * 78)
            src = "Q_GOAL" if label == "固定目标" else f"种子 {SEED_DRAG} 采样"
            n_all = len(drag["q_eqs"])                    # 总拍数
            print(f"    {label}（{src}；{N_DRAG_STEPS} 步阶跃 × {N_DRAG_PER_STEP} 拍 + "
                  f"{N_DRAG_HOLD} 拍保持 = {n_all} 拍）")
            print(f"    q_drag (rad)：{vec_str(q_drag, 2)}")
            print_table(["拍", "阶段", "关节0 q（外力）", "关节0 q_eq（下发）", "max|q_eq−q_drag|"],
                        [[f"{k}", "拖动" if k < N_DRAG_STEPS * N_DRAG_PER_STEP else "保持",
                          f"{drag['qs'][k][0]:+.4f}", f"{drag['q_eqs'][k][0]:+.4f}",
                          f"{float(np.abs(drag['q_eqs'][k] - q_drag).max()):.5f}"]
                         for k in range(n_all) if k % 12 == 0 or k == n_all - 1],
                        [6, 8, 16, 18, 18])
            print(f"    末拍 max|q_eq−q_drag| = {drag['gap_final']:.5f} rad ≤ 阈 {drag['thr_txt']} → "
                  f"{'已入阈' if drag['converged'] else '未入阈'}；"
                  f"收敛拍 {drag['conv_tick'] if drag['conv_tick'] is not None else f'>{n_all}'}")

    print("=" * 78)                                       # ⑤
    print("⑤ MIT 指令五元组核对：dq / kp / kd / tau（数据源 = ④ 固定目标缓释序列记录）")
    for row in res["drag_extra"]:                         # ④⑤ 前提/执行失败行（正常为空，不打印）
        print(f"    [{verdict(row['ok'])}] {row['item']}")
        print(f"            {row['detail']}")
    for r in res["mit"]:
        print(f"    [{verdict(r['ok'])}] {r['item']}")
        print(f"            {r['detail']}")

    rows = all_rows(res)                                  # ⑥ 数据源（顺序 ①②③④⑤；观察项 ok=None）
    w_item = max(disp_len(r["item"]) for _, r in rows) + 2   # 测试项列宽贴合最长项（② 行含注册名前缀）
    seq = iter(range(1, len(rows) + 1))                   # 断言序号发生器（观察项不占号，显「—」）
    print("=" * 78)                                       # ⑥
    print("⑥ 分析结论")
    print_table(["序号", "节", "测试项", "结果", "说明"],
                [["—" if r["ok"] is None else f"{next(seq)}", sec, r["item"], verdict(r["ok"]), r["detail"]]
                 for sec, r in rows],
                [6, 4, w_item, 8, 48])
    flags = [r["ok"] for _, r in rows if r["ok"] is not None]   # 仅断言项（观察项 None 不计，dyn 同口径）
    n_pass, n_all = sum(flags), len(flags)                # 通过数 / 断言总数
    print(f"断言统计：{n_pass}/{n_all} 项通过")
    return 0 if n_pass == n_all else 1                    # 全过 0 / 任一未过 1（观察项不影响）


# ============================================================
# GUI 形态（默认）：QMainWindow + 左 3D 回放 + 右两表（全部仅在非 headless 导入）
# ============================================================
if not HEADLESS:
    import joyarm_core.robot_model as robot_model         # 资产包：仅用其包路径定位 URDF
    import meshcat                                        # meshcat 服务器（左栏 3D，失败整体降级）
    import pinocchio as pin                               # pinocchio：构建 COLLISION/VISUAL 几何模型
    from pinocchio.visualize import MeshcatVisualizer     # meshcat 可视化器（与 start_state_viz 同法）
    from PySide6.QtCore import QEvent, QTimer, Qt, QUrl   # Qt 事件/定时器/常量/URL（回放与 WebEngine）
    from PySide6.QtWebEngineCore import QWebEnginePage    # 网页页抽象（覆写 JS 控制台回调做静音）
    from PySide6.QtWebEngineWidgets import QWebEngineView  # 内嵌网页视图（显示 meshcat 页）
    from PySide6.QtWidgets import (                       # Qt 部件：窗口/布局/输入框/表格
        QApplication, QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
        QPushButton, QScrollArea, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    )

    def fit_table_height(table: QTableWidget) -> None:
        """表高精确贴合内容：固定行高，表高 = 表头 + 全部行 + 边框，关闭竖向滚动条。

        不用 QSizePolicy.Maximum：它依据 QTableWidget 默认 sizeHint（与行数无关），
        行少时留白、行多时被布局压缩出滚动条并裁掉末行（与 chapt2_R_demo 同法规避）。
        须在行数定死后调用且行数终身不变。
        """
        vh = table.verticalHeader()                       # 行表头（已隐藏，只用其行高设置）
        vh.setSectionResizeMode(QHeaderView.Fixed)        # 行高固定，不随布局伸缩
        vh.setDefaultSectionSize(ROW_H)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # 全部行可见，无需内滚动
        table.setFixedHeight(table.horizontalHeader().sizeHint().height()
                             + table.rowCount() * ROW_H + table.frameWidth() * 2 + 2)

    def centered_item(text: str) -> QTableWidgetItem:
        """新建居中对齐的只读单元格（两张表统一对齐口径）。"""
        item = QTableWidgetItem(text)                     # 单元格文本
        item.setTextAlignment(Qt.AlignCenter)             # 水平垂直居中
        return item

    def fmt_vec(vec, nd: int = 3) -> str:
        """向量格式化为 [+0.123, -0.456, +0.789]（定宽正负号，GUI 表格统一格式）。"""
        return "[" + ", ".join(f"{float(v):+.{nd}f}" for v in vec) + "]"  # 逗号+空格分隔便于阅读

    class _QuietPage(QWebEnginePage):
        """静音网页页：吞掉 meshcat 页面的 JS 控制台消息。

        Qt 默认把网页 console 输出透传到终端（meshcat 加载 STL 会刷数十行
        「_meshfile is deprecated」弃用告警）；页面整体异常已由 MeshcatPanel
        的降级路径兜底，故全部静默。
        """

        def javaScriptConsoleMessage(self, level, message, line, source) -> None:
            """覆写为空：不转发任何 JS 控制台消息（QtWebEngine 约定回调）。"""
            pass

    class MeshcatPanel(QWidget):
        """URDF 真实外观的 3D 视图面板（QWebEngineView 内嵌 meshcat 页面）。

        构建与 joyarm.py start_state_viz 同法：robot_model/<型号>/urdf/<型号>.urdf →
        pin.buildGeomFromUrdf（COLLISION/VISUAL）→ meshcat.Visualizer →
        MeshcatVisualizer.initViewer/loadViewerModel/display(zeros)；任一步失败
        （含离屏渲染受限）→ 面板降级为提示 QLabel，不影响右侧测试功能。
        """

        def __init__(self, arm, model: str, parent=None):
            """构建 meshcat 场景并嵌入网页视图；失败降级。

            :param arm: 离线 JoyArm 对象（提供 pin_model）。
            :param model: 型号名（= robot_model/<型号>/ 目录名）。
            """
            super().__init__(parent)
            self._viz = None                              # MeshcatVisualizer（成功时持有）
            self._server_proc = None                      # meshcat-server 子进程（收尾终止用）
            self.view = None                              # QWebEngineView（成功时持有）
            layout = QVBoxLayout(self)                    # 布局：成功放视图，失败放提示
            layout.setContentsMargins(0, 0, 0, 0)
            try:
                urdf_dir = Path(next(iter(robot_model.__path__))) / model / "urdf"  # URDF 所在目录
                urdf = urdf_dir / f"{model}.urdf"         # robot_model/<型号>/urdf/<型号>.urdf
                geom_kw = dict(package_dirs=[str(urdf_dir)])  # URDF 内 mesh 为相对路径，须给包目录
                collision = pin.buildGeomFromUrdf(arm.pin_model, str(urdf),   # 碰撞几何
                                                  pin.GeometryType.COLLISION, **geom_kw)
                visual = pin.buildGeomFromUrdf(arm.pin_model, str(urdf),      # 外观几何
                                               pin.GeometryType.VISUAL, **geom_kw)
                viewer = meshcat.Visualizer()             # 拉起 meshcat-server 子进程
                self._server_proc = viewer.window.server_proc  # 立即登记：后续失败也能回收
                viz = MeshcatVisualizer(arm.pin_model, collision, visual)    # 缩减模型 + 两类几何
                viz.initViewer(viewer=viewer)
                viz.loadViewerModel()
                viz.display(np.zeros(arm.n_arm))          # 初始零位形
                self.view = QWebEngineView(self)          # 共享 OpenGL 上下文（入口已设）
                self.view.setPage(_QuietPage(self.view))  # 静音页：拦截 meshcat JS 控制台刷屏
                self.view.load(QUrl(viewer.url()))        # 加载 meshcat 页面
                layout.addWidget(self.view)
                self._viz = viz                           # 全部成功才登记，供 display 使用
                print(f"   meshcat 3D 视图已就绪（{viewer.url()}）")
            except Exception as e:                        # 构建失败：整体降级，不崩溃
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
                self._viz = None                          # 置空：后续调用直接跳过
                print(f"   meshcat 姿态刷新失败，3D 视图停用：{brief(e)}")

        def shutdown(self) -> None:
            """收尾：预约删除网页视图，并终止 meshcat-server 子进程。"""
            if self.view is not None:
                self.view.deleteLater()                   # 预约删除（dispose_window 冲刷执行）
                self.view = None
            if self._server_proc is not None:
                try:
                    self._server_proc.terminate()
                    self._server_proc.wait(timeout=2.0)
                except Exception:
                    pass                                  # 收尾尽力而为，异常不再上抛
                self._server_proc = None                  # 幂等：重复调用不再终止

    class CtrlTestWindow(QMainWindow):
        """ctrl 交互测试主窗口：启动检查填两表，「计算」按输入目标全量刷新 + 3D 回放。"""

        CHECK_HEADERS = ("控制器", "MODE", "有效输入下发", "缺参考拒发", "NaN 拒发", "结论")
        LOOP_HEADERS = ("用例", "末态误差 (rad)", "阈值 (rad)", "收敛拍数", "下发数", "结论")

        def __init__(self, arm, model: str):
            """构建窗口并完成启动检查（秒级同步执行，规模见模块常量注释）。

            :param arm: 离线 JoyArm 对象（域信息/重力门面/限位真值）。
            :param model: 型号名（窗口标题与 URDF 定位）。
            """
            super().__init__()
            self._arm = arm                               # 离线 JoyArm 对象
            self._model = model                           # 型号名
            self._q_goal = Q_GOAL.copy()                  # 当前生效目标 q（初始缺省 Q_GOAL）
            self._t_traj = TRAJ_DUR                       # 当前生效轨迹时长 s
            self._res = {}                                # 最新检查结果（_recompute_all 填充）
            self._replay = []                             # 3D 回放序列（闭环 q_acts）
            self._replay_idx = 0                          # 回放当前拍
            self._replay_timer = QTimer(self)             # 回放定时器（50 ms/拍 = 控制频率）
            self._replay_timer.timeout.connect(self._on_replay_tick)
            self.setWindowTitle(f"ctrl 控制律交互测试（{model}）")
            self.resize(1500, 920)
            print("=" * 78)
            print(f"ctrl 控制律测试：型号 {model}（离线，无需硬件，GUI 形态）")
            print(f"   n_arm={arm.n_arm}，ctrl_hz（JoyArm 门面）={arm.ctrl_hz:g}，"
                  f"StubArm 一阶仿真 ctrl_hz={CTRL_HZ:g} Hz / tau={SIM_TAU} s")
            print(f"   control 域已加载控制器（arm.get_ctrl_solvers()，仅打印域信息）："
                  f"{arm.get_ctrl_solvers()}")
            print(f"   被测成员遍历 REGISTRY 构造：{', '.join(REGISTRY)}"
                  "（yaml 已配置用条目参数、未配置缺省无参）")
            self._build_ui()
            self._recompute_all(verbose=True)             # 启动即完成全部检查并填表

        # ---------------- UI 构建 ----------------
        def _build_ui(self) -> None:
            """搭建界面：左右分栏——左 meshcat 3D，右输入行 + 契约表 + 闭环表。"""
            central = QWidget()                           # 中央部件（承载左右分栏）
            self.setCentralWidget(central)
            h = QHBoxLayout(central)                      # 左右分栏布局
            self.meshcat_panel = MeshcatPanel(self._arm, self._model, self)  # 左栏（失败自降级）
            h.addWidget(self.meshcat_panel, 3)
            right = QWidget()                             # 右栏容器（便于按比例分配宽度）
            rv = QVBoxLayout(right)                       # 右栏自上而下：输入 / 表 1 / 表 2
            rv.addWidget(self._build_input_group())
            rv.addWidget(self._build_check_table())
            rv.addWidget(self._build_loop_table())
            rv.addStretch(1)                              # 表高贴合内容，余量留在底部
            scroll = QScrollArea()                        # 内容超高时整栏滚动（不裁单表）
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setWidget(right)
            h.addWidget(scroll, 5)

        def _build_input_group(self) -> QGroupBox:
            """输入区：目标 q + 轨迹时长两输入框（初始缺省值）+「计算」按钮 + 提示标签。"""
            box = QGroupBox("闭环目标输入")               # 输入分组框
            v = QVBoxLayout(box)                          # 分组内纵向布局
            row = QHBoxLayout()                           # 输入行：标签 + 目标 q 框 + 时长框 + 按钮
            row.addWidget(QLabel(f"目标 q（{self._arm.n_arm} 个）:"))
            self.q_edit = QLineEdit(", ".join(f"{x:g}" for x in Q_GOAL))  # 初始内容 = Q_GOAL
            self.q_edit.setToolTip("单位弧度，逗号分隔；非法输入红字提示且不刷新")
            row.addWidget(self.q_edit, 3)                 # 目标框吃余宽
            row.addWidget(QLabel("轨迹时长 (s):"))
            self.t_edit = QLineEdit(f"{TRAJ_DUR:g}")      # 初始内容 = TRAJ_DUR
            self.t_edit.setToolTip("cubic 规划时长（plan 目标时刻 = now + 时长）")
            row.addWidget(self.t_edit, 1)
            self.calc_btn = QPushButton("计算")           # 「计算」按钮
            self.calc_btn.clicked.connect(self._on_compute)
            row.addWidget(self.calc_btn)
            v.addLayout(row)
            self.hint = QLabel("启动检查完成（目标=缺省 Q_GOAL）；改目标或时长后点「计算」全量重算并回放。")
            self.hint.setWordWrap(True)
            v.addWidget(self.hint)
            return box

        def _build_check_table(self) -> QGroupBox:
            """表 1「契约检查表」：行 = REGISTRY 成员，列 = MODE 与三类用例结论 + 汇总结论。"""
            box = QGroupBox("契约检查表")                 # 表 1 分组框
            v = QVBoxLayout(box)                          # 分组内纵向布局
            members = list(REGISTRY.items())              # 行 = 注册表全成员（顺序与 ② 一致）
            n_col = len(self.CHECK_HEADERS)               # 列数（6）
            self.check_table = QTableWidget(len(members), n_col)  # 行数随注册表伸缩
            self.check_table.setHorizontalHeaderLabels(self.CHECK_HEADERS)
            self.check_table.verticalHeader().setVisible(False)
            self.check_table.setEditTriggers(QTableWidget.NoEditTriggers)  # 只读结果表
            header = self.check_table.horizontalHeader()  # 表头（逐列设伸缩模式）
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 控制器列贴合内容
            for c in range(1, n_col):
                header.setSectionResizeMode(c, QHeaderView.Stretch)  # 结论列等宽铺满
            for r, (_name, cls) in enumerate(members):
                for c in range(n_col):
                    self.check_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
                self.check_table.setItem(r, 0, centered_item(cls.__name__))  # 行名 = 类名
            fit_table_height(self.check_table)            # 表高贴合行数（无留白、无内滚动）
            v.addWidget(self.check_table)
            return box

        def _build_loop_table(self) -> QGroupBox:
            """表 2「闭环结果表」：闭环/缓释用例数据行（随 REGISTRY 成员伸缩）+ 汇总行加粗。"""
            box = QGroupBox("闭环结果表")                 # 表 2 分组框
            v = QVBoxLayout(box)                          # 分组内纵向布局
            n_col = len(self.LOOP_HEADERS)                # 列数（6）
            n_loop = 2 * sum(1 for cls in REGISTRY.values() if getattr(cls, "MODE", None) in LOOP_MODES)   # 闭环用例行
            n_data = n_loop + 2                           # 数据行 = 闭环用例 + 缓释两用例（drag_teach 点名）
            self.loop_table = QTableWidget(n_data + 1, n_col)  # 数据行 + 1 汇总行
            self.loop_table.setHorizontalHeaderLabels(self.LOOP_HEADERS)
            self.loop_table.verticalHeader().setVisible(False)
            self.loop_table.setEditTriggers(QTableWidget.NoEditTriggers)  # 只读结果表
            header = self.loop_table.horizontalHeader()   # 表头（逐列设伸缩模式）
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 用例列贴合内容
            for c in range(1, n_col):
                header.setSectionResizeMode(c, QHeaderView.Stretch)  # 其余列等宽铺满
            for r in range(n_data + 1):
                for c in range(n_col):
                    self.loop_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            for c in range(n_col):                        # 表尾汇总行加粗，与数据行区分
                cell = self.loop_table.item(n_data, c)
                font = cell.font()
                font.setBold(True)
                cell.setFont(font)
            fit_table_height(self.loop_table)             # 全部行可见
            v.addWidget(self.loop_table)
            return box

        # ---------------- 全量重算（启动与「计算」同一路径） ----------------
        def _recompute_all(self, verbose: bool = True) -> None:
            """按 self._q_goal / self._t_traj 重算全部检查并填两表 + 重启 3D 回放。

            与输入无关的检查（MODE / 契约 / 随机用例）也一并重算——保证任何时刻
            两表与最新状态一致、无过期单元格；verbose=True 打印逐用例详情（启动一次）。
            """
            t0 = time.perf_counter()                      # 计时起点
            if verbose:
                print("-" * 78)
                print("   启动检查：① MODE / ② 契约（REGISTRY 全成员）/ ③ 闭环（固定+随机）/ "
                      "④ 缓释（固定+随机）/ ⑤ MIT 五元组 ……")
            res = run_all_checks(self._arm, self._q_goal, self._t_traj)   # 全部检查（共用入口）
            self._res = res                               # 存最新结果
            self._fill_check_rows()                       # 表 1
            self._fill_loop_rows()                        # 表 2
            cases = res["loop_cases"]                     # ③ 闭环用例（首个 = 首成员固定目标）
            self._replay = cases[0]["loop"]["q_acts"] if cases else []   # 回放序列 = 固定目标闭环实际轨迹
            self._replay_start()                          # 重启 3D 逐拍回放
            if verbose:                                   # 逐用例详情（启动一次）
                for sec, r in all_rows(res):
                    print(f"   [{sec}] [{verdict(r['ok'])}] {r['item']}：{r['detail']}")
            rows = all_rows(res)
            flags = [r["ok"] for _, r in rows if r["ok"] is not None]   # 仅断言项（观察项不计）
            print(f"   {'启动检查' if verbose else '重算'}完成：断言统计 {sum(flags)}/{len(flags)} 项通过，"
                  f"用时 {time.perf_counter() - t0:.2f} s")

        def _fill_check_rows(self) -> None:
            """填表 1：行 = REGISTRY 成员，MODE 与三类用例结论 + 汇总（细节进悬浮提示）。"""
            for r, m in enumerate(self._res["members"]):
                rows = self._res["contract"][m["name"]]  # 本成员全部契约行
                by_kind = {row["kind"]: row for row in rows}   # kind → 行（建表取列用）
                mode_row = by_kind["mode"]                # MODE 枚举判定行
                self._set_cell(self.check_table, r, 1,
                               str(m["mode"]) if mode_row["ok"] else f"{m['mode']}（非枚举）",
                               mode_row["detail"])
                for c, kind in ((2, "valid"), (3, "missing"), (4, "nan")):   # 三用例列
                    case = by_kind.get(kind) or by_kind.get("construct")    # 构造失败时空缺用例归并
                    self._set_cell(self.check_table, r, c, "通过" if case["ok"] else "未通过", case["detail"])
                ok_all = all(row["ok"] for row in rows)   # 汇总结论
                self._set_cell(self.check_table, r, 5, "通过" if ok_all else "未通过",
                               "\n".join(f"{row['item']} → {row['detail']}" for row in rows))

        def _fill_loop_rows(self) -> None:
            """填表 2：闭环/缓释用例行（末态误差/阈值/收敛拍数/下发数/结论）+ 汇总行。"""
            cases = [{"label": c["label"], "ok": c["loop"]["arrived"],         # ③ 闭环用例
                      "err": c["loop"]["err_final"], "tol": f"{TOL_ARRIVE:g}", "tick": c["loop"]["conv_tick"],
                      "n_tot": N_TICKS, "n_cmds": c["loop"]["n_cmds"]}
                     for c in self._res["loop_cases"]]
            for label, key in (("缓释-固定目标", "drag_goal"), ("缓释-随机目标", "drag_rand")):   # ④ 缓释用例
                drag = self._res[key]                     # 本用例缓释结果（④ 前提失败为 None）
                if drag is None:
                    break                                 # 前提失败：预留行保持「—」
                cases.append({"label": label, "ok": drag["converged"], "err": drag["gap_final"],
                              "tol": drag["thr_txt"], "tick": drag["conv_tick"],
                              "n_tot": len(drag["q_eqs"]), "n_cmds": drag["n_cmds"]})
            n_rows = self.loop_table.rowCount() - 1       # 可填数据行数（末行为汇总行）
            for r, case in enumerate(cases[:n_rows]):     # 构造失败致用例少于预留行时余行保持「—」
                self.loop_table.item(r, 0).setText(case["label"])
                self.loop_table.item(r, 1).setText(f"{case['err']:.5f}")
                self.loop_table.item(r, 2).setText(case["tol"])   # 阈值文本（缓释行取生效 threshold）
                tick = case["tick"]                       # 收敛拍数（None = 未收敛）
                self.loop_table.item(r, 3).setText(str(tick) if tick is not None else f">{case['n_tot']}")
                self.loop_table.item(r, 4).setText(str(case["n_cmds"]))
                self.loop_table.item(r, 5).setText("通过" if case["ok"] else "未通过")
            r = n_rows                                    # 汇总行
            self.loop_table.item(r, 0).setText(f"最大末态误差（{len(cases)} 用例）")
            self.loop_table.item(r, 1).setText(f"{max((c['err'] for c in cases), default=0.0):.5f}")
            for c in (2, 3, 4):
                self.loop_table.item(r, c).setText("—")   # 阈值/拍数/下发数不适用
            n_ok = sum(1 for c in cases if c["ok"])
            self.loop_table.item(r, 5).setText(f"{n_ok}/{len(cases)} 通过")

        def _set_cell(self, table: QTableWidget, row: int, col: int, text: str, tip: str = "") -> None:
            """写指定表格单元格（居中）；tip 非空时作悬浮提示（完整证据说明）。"""
            item = table.item(row, col)                   # 目标单元格
            item.setText(text)
            item.setToolTip(tip if tip else text)

        # ---------------- 3D 回放（QTimer 逐拍推进闭环） ----------------
        def _replay_start(self) -> None:
            """启动/重启 3D 回放：从第 0 拍按控制频率逐拍 display(q_act)。"""
            if not self._replay:
                return
            self._replay_idx = 0
            self._replay_timer.start(int(round(1000.0 / CTRL_HZ)))  # 20 ms/拍（= 控制周期实时回放）

        def _on_replay_tick(self) -> None:
            """回放单拍：display 当前拍实际关节角；到末拍停止。"""
            if self._replay_idx >= len(self._replay):
                self._replay_timer.stop()
                return
            self.meshcat_panel.display(self._replay[self._replay_idx])
            self._replay_idx += 1

        def _replay_stop(self) -> None:
            """停止回放定时器（dispose 前调用，避免悬空回调）。"""
            self._replay_timer.stop()

        # ---------------- 「计算」按钮 ----------------
        def _on_compute(self) -> None:
            """「计算」：解析目标 q 与时长（非法红字不刷新）→ 全量重算 + 回放。"""
            q, err = self._parse_q(self.q_edit.text())   # 解析目标 q
            if q is None:
                self._hint_bad(f"目标 q 输入非法：{err}")
                return
            t_traj, err = self._parse_t(self.t_edit.text())  # 解析时长
            if t_traj is None:
                self._hint_bad(f"轨迹时长非法：{err}")
                return
            self._q_goal, self._t_traj = q, t_traj        # 更新当前生效输入
            self._recompute_all(verbose=False)            # 两表按新输入全量重算（含无关检查）
            self.hint.setStyleSheet("")                   # 恢复正常配色
            self.hint.setText(f"已按目标 q = {fmt_vec(q)}、时长 {t_traj:g} s 重算并重启 3D 回放")

        def _hint_bad(self, msg: str) -> None:
            """非法输入提示：红字说明原因，表格与 3D 均不刷新。"""
            self.hint.setStyleSheet("color: #dc2626;")
            self.hint.setText(f"{msg}（表格与 3D 回放均不刷新）")

        def _parse_q(self, text: str) -> tuple:
            """解析目标 q 文本 → (q, 错误说明)；合法要求个数 = n_arm 且全为有限数。"""
            parts = [t for t in text.replace("，", ",").replace(" ", "").split(",") if t]  # 容错切分
            try:
                vals = [float(t) for t in parts]          # 逐段转 float
            except ValueError:
                return None, "存在无法识别为数字的内容"
            if len(vals) != self._arm.n_arm:
                return None, f"关节角个数须为 {self._arm.n_arm}，实际 {len(vals)}"
            q = np.asarray(vals, dtype=float)             # 个数合法后转数组
            if not bool(np.all(np.isfinite(q))):
                return None, "含非有限数值（NaN/inf）"
            return q, ""

        def _parse_t(self, text: str) -> tuple:
            """解析时长文本 → (t_traj, 错误说明)；合法要求正有限数。"""
            try:
                t = float(text.strip())                   # 去空白转 float
            except ValueError:
                return None, "无法识别为数字"
            if not (np.isfinite(t) and t > 0.0):
                return None, "须为正有限数（秒）"
            return t, ""

    def new_qapp() -> QApplication:
        """创建 QApplication；AA_ShareOpenGLContexts 须在构造之前设置（WebEngine 要求）。"""
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
        return QApplication(sys.argv)

    def dispose_window(win: CtrlTestWindow) -> None:
        """销毁主窗口：停回放 → 回收 3D 视图与 meshcat-server → 删窗口 → 冲刷延迟删除。

        WebEnginePage 须先于 QApplication 析构释放，否则退出时报「Release of profile
        requested but WebEnginePage still not deleted」并可能段错误（fkine_test 实测）；
        不在事件循环内时 deleteLater 不会自动执行，故显式 sendPostedEvents(DeferredDelete)，
        重复数轮以覆盖视图析构级联投递的新删除事件。
        """
        win._replay_stop()                                # 先停 QTimer（防冲刷期间悬空回调）
        win.meshcat_panel.shutdown()
        win.close()
        win.deleteLater()                                 # 整棵部件树随窗口一并删除
        for _ in range(3):                                # 级联删除可能再投递，冲刷数轮
            QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            QApplication.processEvents()


# ============================================================
# 收尾与命令行入口（两形态共用）
# ============================================================
def close_quiet(arm) -> None:
    """离线收尾并静默既有的「未连接豁免跳过/操作跳过」类告警。

    本脚本全程离线，close() 必然触发 joyarm/backend 的未连接告警（每次退出固定
    数行、无信息量）；临时压低日志级别到 ERROR 屏蔽之，收尾后恢复。
    """
    logging.disable(logging.WARNING)                      # 屏蔽 WARNING 及以下（含 INFO）
    try:
        arm.close()                                       # 离线收尾（幂等）
    finally:
        logging.disable(logging.NOTSET)                   # 恢复日志级别（不影响后续）


def main() -> None:
    """命令行入口：uv run python test/ctrl_test.py <型号> [--headless]。

    缺型号参数 → 打印用法 + listArm() 清单并以退出码 1 结束；型号非法由 joyArm(model)
    自行抛错；--headless 走纯 CLI 形态（零 Qt 依赖），缺省弹 GUI 窗口。
    """
    args = [a for a in sys.argv[1:] if not a.startswith("--")]  # 位置参数（型号）
    if not args:
        print("用法：uv run python test/ctrl_test.py <型号> [--headless]")
        print("示例：uv run python test/ctrl_test.py rebot_arm_b601_dm           # GUI 形态")
        print("      uv run python test/ctrl_test.py rebot_arm_b601_dm --headless # CLI 形态")
        print(f"可用型号：{listArm()}")
        sys.exit(1)
    model = args[0]                                       # 型号名（首个位置参数）
    arm = joyArm(model)                                   # 离线创建（无需硬件；非法型号自行抛错）
    if HEADLESS:                                          # CLI 形态：全量检查 + 结论表 + 退出码
        code = print_headless(run_all_checks(arm, Q_GOAL, TRAJ_DUR), arm, model)
        close_quiet(arm)
        sys.exit(code)
    app = QApplication.instance() or new_qapp()           # 复用或新建 QApplication
    win = CtrlTestWindow(arm, model)                      # 主窗口（构造即跑启动检查）
    win.show()
    print("窗口已显示：左侧 3D 逐拍回放闭环跟踪；右侧改目标后点「计算」全量重算。")
    app.exec()                                            # 交互事件循环（关窗返回）
    dispose_window(win)                                   # 视图/窗口先于 QApplication 销毁
    close_quiet(arm)                                      # 离线收尾（幂等；静默未连接类既有告警）


if __name__ == "__main__":                                # 直接运行本文件时执行入口
    main()                                                # 解析参数后按形态分发
