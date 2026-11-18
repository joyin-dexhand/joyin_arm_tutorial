"""
==============================================================================
ctrl 控制律双形态交互测试
==============================================================================
【功能概要】
    control（控制律）域的双形态测试脚本，不连硬件即可运行：
      - GUI 形态（默认，给人看）：左侧 3D 视图 QTimer 逐拍回放闭环跟踪过程；
        右侧输入目标 q 与轨迹时长、两「计算」张表——契约检查表（REGISTRY 成员 × 检查）
        与闭环结果表（末态误差 / 容差 / 收敛拍数 / 下发数 / 结论）。
      - --headless 形态（给 agent 看）：纯 CLI，零 Qt 依赖，①~④ 大节输出：
        测试环境（StubArm 仿真口径 + 闭环参考轨迹 fixture 探测）/ 通用契约（REGISTRY
        全成员 + MODE 行为路由）/ 闭环仿真（POSITION/VELOCITY 成员，MIT 成员观察行
        不适用）/ 分析结论表 + 断言统计；全过退出码 0，任一未过 1。
    两形态共用同一批检查函数（纯计算、返回结构化结果），结论一致。

【原理简介】
    测试面向 Controller 基类契约、不针对具体子类——测试逻辑不按注册名点名、不 import
    任何具体控制器/规划器子类，未来新注册成员自动纳入。被测成员遍历
    robotics.control.REGISTRY 全体注册成员逐个构造（口径同 robotics_check 的
    build_instance）：型号 yaml robotics.control 段已配置的成员用其条目参数（剥离
    ctrl_hz 起搏键）构造，未配置成员缺省无参构造；构造失败与 MODE 非法二分——已配置
    进型号 yaml 的成员记断言失败，未配置成员记观察行（本型号不适用，ok=None 不计断言）。
    通用契约集逐成员必跑：MODE 是 ControlMode 枚举；有效输入 step 返 True 且恰一次
    本模式下发、指令 (n,) 全有限（不核下发内容与主参考量等值——滤波/前馈/缓动型实现
    同样合法）；主参考量缺失抛 ValueError、含 NaN 明确拒发（均零下发）——
    POSITION/VELOCITY 的无效项注入 target 的 q/dq；MIT 成员 target 与 joint_state
    同时无效须拒发（状态驱动型成员可忽略 target，无效状态告警一次返 False）。
    闭环 = 参考轨迹 fixture + 被测成员 + StubArm 串联：fixture 同样不点名，启动时对
    robotics.trajectory.REGISTRY 按字典序行为探测，取首个「单帧关节目标 plan 返
    True、sample 帧 q/dq 非 None、末目标时刻到达偏差 ≤ 1e-6」的成员（每序列新建
    实例），无一命中则 ③ 记观察行；闭环用例同样按构造口径为每成员新建被测实例（不携
    ② 已 step 过的残态）；逐拍「sample 出参考帧 → step 下发 → 桩推进一拍」，
    50 拍 @50 Hz 末态误差 < 0.01 rad 判到位（判据沿用旧版），供 POSITION/VELOCITY
    成员复用；逐拍恰一次本模式下发为断言、逐拍下发 == 参考值为观察项（直传型全一致、
    滤波/缓动型可低于——跟踪质量由到位断言承载）；MIT 保持型成员记闭环不适用
    观察项（SKIP 语义同 robotics_check）。
    被控对象用自包含 StubArm（一阶仿真：send_position_arm 记录并按 tau 时间常数推进
    关节；send_velocity_arm 记录并按速度积分推进；send_mit_arm 记录五元组；重力从
    离线 joyArm 实例的 pin 门面取真值），下发通道按成员 MODE 选用。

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
    headless：①~④ 四节文本报告，末节分析结论表（观察项显「观察」、不计断言）
    + 「断言统计：k/n 项通过」行。
==============================================================================
"""

import logging                                            # 收尾静默离线 close 的既有告警
import sys                                               # 参数解析 / HEADLESS 预解析 / path 注入
import time                                              # 规划器绝对时间采样与总耗时计时
from pathlib import Path                                 # joyarm_code 根定位（免安装可运行）

import numpy as np                                       # 数值计算（向量运算 / NaN 判定）

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # joyarm_code 入 sys.path
from joyarm_core import (                                # 路径注入后再导入核心库
    Controller,                                          # 控制律基类（ABC，② 基类缺省 MODE 判定用）
    joyArm,                                              # 离线机械臂创建入口（型号校验/重力门面）
    listArm,                                             # 可用型号清单（用法提示用）
)
from joyarm_core.robotics.control import REGISTRY        # 控制律注册表（被测成员遍历源：新成员自动纳入）
from joyarm_core.robotics.trajectory import REGISTRY as TRAJ_REGISTRY  # 轨迹注册表（③ fixture 行为探测源）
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
LOOP_RAND_AMP = 0.35                                     # 随机闭环目标幅值域 ±rad（缩幅保证 50 拍内进容差）
FIX_ARRIVE_TOL = 1e-6                                    # fixture 探测到达容差 rad（末目标时刻采样偏差上限）
SEED_CONTRACT = 2070                                     # ② 契约有效目标随机种子（本域号段）
SEED_LOOP = 2071                                         # ③ 随机目标闭环种子（与 ② 区分）
SEED_NAN = 2073                                          # ② NaN 注入关节种子（ctrl 号段增补，与 ②③ 各项区分）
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


# ============================================================
# StubArm：自包含一阶仿真桩（ctrl_test 旧版扩展）
# ============================================================
class StubArm:
    """离线替代真机的最小桩：记录下发指令 + 一阶跟随模型模拟关节响应。

    - ctrl_hz / home_arm / joint_limits_hard_arm 为类属性（与 JoyArm 公开接口同名）；
    - send_position_arm：记录指令并按一阶模型推进关节（dq=(q_cmd−q)/tau，q+=dq·dt），
      模拟「电机内部位置环驱动关节」的闭环跟踪效果；
    - send_mit_arm：仅记录五元组 (q, dq, kp, kd, tau) 不推进关节——MIT 保持型指令
      的关节位置由外力决定（示教语义），记录供 ② 契约核对恰一次本模式下发；
    - send_velocity_arm：记录速度指令并按速度积分推进关节（q+=dq·dt）——VELOCITY 通道，
      桩原缺该方法，REGISTRY 遍历按成员 MODE 选通道时按需补齐；
    - get_gravity：从构造传入的 joyArm 实例经门面取 pin 真值 G(q)（MIT 成员 step 内
      重力补偿的取值来源）；未传实例时退化为 zeros(n)（控制器 dyn 缺失退化路径同理）。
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
        self.mits = []                                    # send_mit_arm 五元组记录（② 契约核对用）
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
        """记录 MIT 五元组指令（不推进关节——关节位置由外力决定，见类 docstring）。"""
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
    """② MODE 机制判定：基类缺省 MIT（各注册成员的 MODE 枚举判定入 ② 通用契约逐成员执行）。

    :return: 单行判定结果（供 ② 节展示与 ④ 结论表汇总）。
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


def build_members(arm, params_of: dict) -> list:
    """遍历 REGISTRY 构造全部被测成员（② 契约用；构造异常记录、不中断遍历）。

    构造失败不在此判定结论，由 ② 通用契约按 yaml 配置二分：已配置成员记断言失败、
    未配置成员记观察行（本型号不适用，不计断言）。③ 闭环不复用这里的实例——有内部
    状态的控制器（积分项、首拍锚定）会带 ② 已 step 过的残态进闭环，闭环用例另按
    build_ctrl_instance 同口径新建（见 run_all_checks）。

    :param arm: 离线 joyArm 对象（读型号 yaml robotics.control 段）。
    :param params_of: ctrl_yaml_params 的结果（键存在 = 已配置；参数已剥离 ctrl_hz 起搏键）。
    :return: [{"name", "cls", "mode", "inst"（构造失败为 None）, "src"（参数来源）, "err",
              "params"（yaml 条目参数，未配置为空 dict）, "configured"（yaml 是否配置）}, ...]，
             顺序 = REGISTRY 注册顺序。
    """
    members = []                                          # 成员记录累积器
    for name, cls in REGISTRY.items():                    # 注册表全成员逐个构造（新成员自动纳入）
        mode = getattr(cls, "MODE", None)                 # 类属性 MODE（合法性在 ② 判定）
        try:
            inst, src = build_ctrl_instance(name, params_of)   # 与 robotics_check 第二级同口径
            members.append({"name": name, "cls": cls, "mode": mode, "inst": inst, "src": src, "err": None,
                            "params": params_of.get(name, {}), "configured": name in params_of})
        except Exception as e:                            # 构造失败：② 按配置二分记断言/观察，成员保留供展示
            members.append({"name": name, "cls": cls, "mode": mode, "inst": None, "src": "构造失败",
                            "err": e, "params": params_of.get(name, {}), "configured": name in params_of})
    return members


def probe_traj_fixture(arm, q_goal: np.ndarray, t_traj: float) -> dict:
    """③ 参考轨迹 fixture 行为探测：trajectory REGISTRY 按字典序取首个行为达标成员。

    逐成员（缺省无参构造，须带参构造者自然跳过）以单帧关节目标
    TrajFrame(time=now+t_traj, q=q_goal, dq=0) 试规划，达标条件：
      1) plan 返回 True；2) 轨迹中点与末时刻 sample 帧的 q、dq 均非 None；
      3) 末目标时刻 sample 的 q 与 q_goal 偏差 ≤ FIX_ARRIVE_TOL（到达）。
    测试逻辑不出现具体成员名——命中者由行为决定，新注册规划器自动纳入候选。

    :param arm: 离线 joyArm 对象（StubArm 取关节数与规划起点）。
    :param q_goal: 探测目标 q rad（与 ③ 固定用例同目标）。
    :param t_traj: 探测轨迹时长 s。
    :return: {"name": 注册名, "cls": 规划器类}；无一命中时两值均为 None（③ 记观察行）。
    """
    stub = StubArm(arm)                                   # 探测用桩（规划器读起点 q/dq，不推进）
    n = stub.n_arm                                        # 关节数（探测目标帧定维）
    logging.disable(logging.WARNING)                      # 压制不合格成员的无效目标回退类告警
    try:
        for name in sorted(TRAJ_REGISTRY):                # 字典序探测：顺序确定、结果可复现
            try:
                planner = TRAJ_REGISTRY[name]()           # 缺省无参构造（须带参在此失败自然跳过）
                t_goal = time.time() + t_traj             # 目标到达时刻（绝对时间）
                if not planner.plan(stub, TrajFrame(time=t_goal, q=q_goal, dq=np.zeros(n))):
                    continue                              # plan 未成功
                mid = planner.sample(t_goal - t_traj / 2.0)  # 轨迹中点帧
                end = planner.sample(t_goal)              # 末目标时刻帧
                if any(getattr(fr, k) is None for fr in (mid, end) for k in ("q", "dq")):
                    continue                              # 采样帧主参考量缺失（q/dq 任一 None）
                if float(np.abs(np.asarray(end.q, dtype=float) - q_goal).max()) > FIX_ARRIVE_TOL:
                    continue                              # 末时刻未到达（回退恒定段等）
                return {"name": name, "cls": TRAJ_REGISTRY[name]}  # 命中：作 ③ 参考 fixture
            except Exception:
                continue                                  # 构造/plan/sample 异常：换下一成员
    finally:
        logging.disable(logging.NOTSET)                   # 恢复日志级别（不影响后续输出）
    return {"name": None, "cls": None}                    # 无一命中：③ 记观察行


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
      - 有效输入：全量有效目标帧（q/dq/ddq/tau 齐备）+ 有效状态，各模式通用；核对恰一次
        且仅本模式下发 + 指令 (n,) 全有限，不核下发内容与主参考量等值（滤波/前馈/缓动
        型实现同样合法，跟踪质量由 ③ 闭环到位承载）；
      - POSITION / VELOCITY 拒发：无效项注入 target 主参考量（状态保持有效）——TrajFrame()
        缺参考量须抛 ValueError，含 NaN 须明确拒发（ValueError 或返 False）；
      - MIT 拒发：target 与 joint_state 同时无效才是必拒输入（MIT 成员可能由状态驱动
        而忽略 target，也可能跟踪 target），缺失与含 NaN 均须明确拒发。
    构造失败与 MODE 非法二分：yaml 已配置成员 = 断言失败（ok=False）；未配置成员 =
    观察行（ok=None，本型号不适用，不计断言）——其余用例以构造成功为前提。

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
        if isinstance(mode, ControlMode):                 # 通用契约 1：MODE 枚举合法
            mode_ok, mode_detail = True, f"MODE = {mode}"
        elif m["configured"]:                             # 非法 MODE 二分：已配置 = 断言失败
            mode_ok, mode_detail = False, f"MODE = {mode}（非 ControlMode 枚举）"
        else:                                             # 未配置 = 观察行（本型号不适用）
            mode_ok, mode_detail = None, f"MODE = {mode}（非枚举；本型号未配置，仅观察）"
        rows = [{"kind": "mode", "item": "MODE 是 ControlMode 枚举",   # 通用契约 1：MODE 合法
                 "ok": mode_ok, "detail": mode_detail}]
        out[name] = rows                                  # 先登记：后续用例就地追加
        if inst is None:                                  # 构造失败：二分记断言失败 / 观察行
            item = ("构造被测实例（yaml 条目参数 / 缺省无参）" if m["configured"]
                    else "本型号不适用（未配置于 yaml，缺省构造失败）")
            rows.append({"kind": "construct", "item": item, "ok": False if m["configured"] else None,
                         "detail": f"{type(m['err']).__name__}：{brief(m['err'])}"})
            continue
        key = SEND_KEY_OF.get(mode)                       # 本模式下发通道（MODE 非法时为 None）
        main = "dq" if mode is ControlMode.VELOCITY else "q"   # 主参考量字段（VELOCITY 为 dq，其余为 q）
        zeros = np.zeros_like(q_valid)                    # 零向量（加速度 / 前馈力矩 / 状态速度占位）
        full = TrajFrame(q=q_valid.copy(), dq=dq_valid.copy(), ddq=zeros.copy(), tau=zeros.copy())  # 全量有效帧（拷贝）

        stub = StubArm(arm)                               # 全新桩：指令记录从零开始
        try:                                              # 通用契约 2：有效输入恰一次本模式下发且指令合规
            ret = inst.step(stub, full, stub.get_state_arm())
            own = getattr(stub, key) if key else []       # 本模式通道记录
            n_other = stub.n_sends() - len(own)           # 其他通道下发条数（须为 0）
            cmd = own[0] if own else None                 # 本条指令（MIT 通道为五元组）
            parts = cmd if isinstance(cmd, tuple) else (cmd,)   # 统一为元组逐项核对（None 项跳过）
            shaped = all(p is None or np.asarray(p).shape == (arm.n_arm,) for p in parts)   # 各项 (n,)
            finite = all(p is None or bool(np.all(np.isfinite(np.asarray(p, dtype=float))))
                         for p in parts)                  # 各项全有限（不限直传等值：滤波/缓动合法）
            ok = (isinstance(ret, (bool, np.bool_)) and bool(ret) and len(own) == 1
                  and n_other == 0 and shaped and finite)
            note = "指令 (n,) 全有限" if shaped and finite else "指令形状/有限性不合规"
            detail = f"返回 {ret}；本模式下发 {len(own)} 条 / 其他模式 {n_other} 条（{note}）"
        except Exception as e:                            # 有效输入不应抛错
            ok, detail = False, f"{type(e).__name__}：{brief(e)}"
        rows.append({"kind": "valid",
                     "item": f"有效输入 → True 且恰一次 {getattr(mode, 'name', mode)} 下发（指令 (n,) 全有限）",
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


def run_closed_loop(arm, inst, planner_cls, q_goal: np.ndarray, t_traj: float = TRAJ_DUR,
                    n_tick: int = N_TICKS) -> dict:
    """③ 闭环仿真（POSITION/VELOCITY 成员复用集）：参考轨迹 fixture + 被测控制器 + StubArm 串联。

    逐拍「规划器 sample 出参考帧 → 控制器 step 下发 → 桩推进一拍」。规划器取
    probe_traj_fixture 命中成员（每序列新建实例），目标帧构造口径与探测一致
    （time / q / dq=0 单帧）。主参考量与通道按成员 MODE 选用：POSITION 跟踪 frame.q
    （桩一阶推进）；VELOCITY 跟踪 frame.dq（桩按速度积分）。MIT 成员不进本函数
    （闭环记不适用，见 run_all_checks）。断言只含到位 / 逐拍恰一次本模式下发 /
    step 全 True——逐拍下发 == 参考值为观察项（直传型全一致、滤波/缓动型可低于，
    跟踪质量由到位断言承载）。

    :param arm: 离线 joyArm 对象（StubArm 取真值重力/限位）。
    :param inst: 被测控制器实例（MODE 须为 POSITION 或 VELOCITY；宜为新建实例，不携前序残态）。
    :param planner_cls: 参考轨迹 fixture 类（probe_traj_fixture 命中者）。
    :param q_goal: 目标关节角 rad。
    :param t_traj: 轨迹时长 s（plan 目标时刻 = now + t_traj）。
    :param n_tick: 闭环拍数。
    :return: {"ok_plan", "q_refs"（逐拍主参考量）, "q_acts", "oks", "err_final", "arrived",
              "tick_once"（逐拍恰一次标记）, "n_eq"（与参考一致拍数，观察项）, "conv_tick", "n_cmds"}。
    """
    mode = type(inst).MODE                                # 成员电机模式（决定主参考量与下发通道）
    stub = StubArm(arm)                                   # 被控对象：一阶跟随（tau=SIM_TAU）
    planner = planner_cls()                               # fixture 新建实例（每序列独立）
    goal = TrajFrame(time=time.time() + t_traj, q=q_goal, dq=np.zeros(stub.n_arm))  # 单帧目标（口径同探测）
    ok_plan = planner.plan(stub, goal)                    # now 起 t_traj 到达
    t0 = time.time()                                      # 仿真零点（sample 按绝对时间求值）
    dt = 1.0 / stub.ctrl_hz                               # 一拍时长（20 ms）
    sent = getattr(stub, SEND_KEY_OF[mode])               # 本模式通道记录（逐拍下发核对用）
    q_refs, q_acts, oks, onces = [], [], [], []           # 每拍参考 / 实际 / step 返回 / 恰一次标记
    for k in range(n_tick):                               # 闭环主循环
        frame = planner.sample(t0 + k * dt)               # 本拍参考帧（超末端自动钳位保持）
        n_pre, n_own_pre = stub.n_sends(), len(sent)      # 本拍下发前计数（恰一次判定基准）
        oks.append(inst.step(stub, frame, stub.get_state_arm()))  # 控制器下发本拍指令
        onces.append(stub.n_sends() - n_pre == 1 and len(sent) - n_own_pre == 1)   # 恰一次且仅本模式
        ref = frame.q if mode is ControlMode.POSITION else frame.dq   # 本拍主参考量（q 或 dq）
        q_refs.append(np.asarray(ref, dtype=float).copy())    # 存参考（拷贝防篡改）
        q_acts.append(stub.get_state_arm().q.copy())      # 存指令作用后的实际关节角
    err = np.abs(q_acts[-1] - q_goal)                     # 末拍逐关节绝对误差
    conv_tick = next((k for k in range(n_tick)            # 收敛拍数：首拍进入到位容差
                      if float(np.abs(q_acts[k] - q_goal).max()) < TOL_ARRIVE), None)
    n_eq = sum(bool(np.allclose(sent[k], q_refs[k])) for k in range(n_tick))   # 与参考一致拍数（观察项）
    if len(sent) != n_tick:                               # 下发条数异常（恰一次断言将红）：无整比可比
        n_eq = 0
    return {"ok_plan": bool(ok_plan), "q_refs": q_refs, "q_acts": q_acts, "oks": oks, "err_final": float(err.max()),
            "arrived": bool(err.max() < TOL_ARRIVE), "tick_once": onces, "n_eq": n_eq, "conv_tick": conv_tick,
            "n_cmds": len(sent)}


def loop_rows(loop: dict, label: str) -> list:
    """③ 闭环仿真断言/观察行：到位 / 逐拍恰一次本模式下发 / step 全 True；下发==参考为观察项。"""
    conv = loop["conv_tick"] if loop["conv_tick"] is not None else f">{N_TICKS}"  # 收敛拍数（或未达）
    n_once = sum(loop["tick_once"])                       # 恰一次且仅本模式的拍数
    return [{"item": f"{label}：末态到位（max|q_act−q_goal| < {TOL_ARRIVE}）", "ok": loop["arrived"],
             "detail": f"末态误差 {loop['err_final']:.5f} rad；收敛拍 {conv}"},
            {"item": f"{label}：逐拍恰一次本模式下发", "ok": all(loop["tick_once"]),
             "detail": f"{n_once}/{N_TICKS} 拍恰一次且仅本模式通道"},
            {"item": f"{label}：逐拍下发 == 参考值", "ok": None,
             "detail": f"{loop['n_eq']}/{N_TICKS} 拍指令与规划参考一致（观察项：直传型全一致、"
                       "滤波/缓动型可低于；跟踪质量由到位断言承载）"},
            {"item": f"{label}：step 全部返回 True", "ok": all(loop["oks"]) and loop["ok_plan"],
             "detail": f"规划成功 {loop['ok_plan']}；{len(loop['oks'])} 拍全 True：{all(loop['oks'])}"}]


def rand_goal_lims(arm) -> JointLimits:
    """随机闭环目标的缩幅限位域：±LOOP_RAND_AMP 与软限位求交（保证 50 拍内进容差）。"""
    soft = arm.joint_limits_soft_arm                     # 软限位（采样域不得越出）
    amp = np.full(arm.n_arm, LOOP_RAND_AMP)               # 缩幅幅值
    return JointLimits(q_min=np.clip(-amp, soft.q_min, soft.q_max),   # 下限（交软限位）
                       q_max=np.clip(amp, soft.q_min, soft.q_max),    # 上限
                       dq_max=soft.dq_max, tau_max=soft.tau_max)      # 其余限位透传


def default_goal(arm) -> np.ndarray:
    """闭环缺省目标 q（型号派生）：home 叠单调小偏移后钳回软限位（traj_test.default_goal 同法）。

    目标维度随 arm.home_arm 派生——非 6 关节新型号自动得到正确维度（fixture 探测与
    闭环不因维度不符静默降级）；偏移幅度沿用 traj_test 的 linspace(0.30, 0.05)，
    叠加后 clip 到软限位内防越限。
    """
    home = np.asarray(arm.home_arm, dtype=float)          # home 位形（型号派生基准）
    goal = home + np.round(np.linspace(0.30, 0.05, home.size), 2)   # 单调小偏移（保留 2 位小数）
    soft = arm.joint_limits_soft_arm                      # 软限位（目标不得越出）
    return np.clip(goal, soft.q_min, soft.q_max)          # 钳回软限位内


def run_all_checks(arm, q_goal: np.ndarray, t_traj: float) -> dict:
    """执行全部检查（GUI 与 headless 共用入口），返回结构化结果。

    :param arm: 离线 joyArm 对象。
    :param q_goal: 固定用例目标 q（GUI 输入或 headless 缺省 default_goal(arm) 型号派生）。
    :param t_traj: 轨迹时长 s（固定用例；随机用例同值）。
    :return: {"mode": [...], "members": [...], "fixture"（probe_traj_fixture 结果）,
              "contract": {注册名: [...]}, "loop_cases": [...], "loop_skips": [...]（观察项 ok=None）}。
    """
    rng_c = np.random.default_rng(SEED_CONTRACT)          # 契约有效目标（固定种子可复现）
    q_valid = rand_within_limits(arm.joint_limits_soft_arm, rng=rng_c)   # 软限位内随机
    q_rand_loop = rand_within_limits(rand_goal_lims(arm), rng=np.random.default_rng(SEED_LOOP))    # ③ 随机目标
    fixture = probe_traj_fixture(arm, q_goal, t_traj)     # ③ 参考轨迹 fixture（行为探测，每轮一次）
    params_of = ctrl_yaml_params(arm)                     # yaml 已配置成员的构造参数（②③ 共用）
    members = build_members(arm, params_of)               # REGISTRY 全成员构造（② 契约用）
    loop_names = {m["name"] for m in members if m["inst"] is not None and m["mode"] in LOOP_MODES}   # 闭环集成员
    multi = len(loop_names) > 1                           # 多成员时闭环标签附注册名区分
    loop_cases = []                                       # ③ 闭环用例（每成员固定 + 随机两目标）
    if fixture["cls"] is not None:                        # fixture 就绪才生成闭环用例
        for m in members:
            if m["name"] not in loop_names:
                continue                                  # MIT / 构造失败成员不进闭环集
            tag = f"（{m['name']}）" if multi else ""          # 标签后缀（单成员保持短标签）
            for label, q_src in (("闭环-固定目标", None), ("闭环-随机目标", q_rand_loop)):
                q_tgt = q_goal if q_src is None else q_src   # 本用例目标（固定用例取入参 q_goal）
                inst, _src = build_ctrl_instance(m["name"], params_of)   # ③ 新建实例（不携 ② 残态）
                loop_cases.append({"name": m["name"], "label": f"{label}{tag}", "q_src": q_src,
                                   "loop": run_closed_loop(arm, inst, fixture["cls"], q_tgt, t_traj)})
    loop_skips = []                                       # ③ 闭环不适用观察项（ok=None，不计断言）
    for m in members:
        if m["name"] in loop_names or m["inst"] is None:
            continue                                      # 已进闭环集 / 构造失败（② 已记结论，不进 ③）
        if m["mode"] is ControlMode.MIT:                  # MIT：离线一阶模型无法判定收敛
            reason = "MIT 模式离线一阶模型无法判定收敛（SKIP 语义，同 robotics_check，真机/仿真验收）"
        else:                                             # MODE 非法：合法性已在 ② 二分记结论
            reason = f"MODE={m['mode']} 非 POSITION/VELOCITY，闭环不适用（MODE 合法性见 ②）"
        item = f"闭环不适用（{m['name']}）"                 # 测试项文案（结果列显「观察」，不计断言）
        loop_skips.append({"name": m["name"], "row": {"item": item, "ok": None, "detail": reason}})
    if fixture["cls"] is None:                            # 探测未命中：③ 整节一条观察行（不生成用例）
        loop_skips.append({"name": None, "row": {"item": "无可用参考轨迹 fixture（闭环不适用）", "ok": None,
                                                 "detail": "trajectory REGISTRY 按字典序行为探测未命中："
                                                           "单帧关节目标 plan 返 True、sample q/dq 非 None、"
                                                           "末目标时刻到达偏差 ≤ 1e-6"}})
    return {"mode": check_mode_mechanism(),               # ② 基类 MODE 机制（缺省 MIT）
            "members": members,                           # REGISTRY 全成员构造信息
            "fixture": fixture,                           # ③ 参考轨迹 fixture 探测结果
            "contract": check_contract(arm, q_valid, members),   # ② 通用契约（逐成员）
            "loop_cases": loop_cases,                     # ③ 闭环用例（POSITION/VELOCITY 成员）
            "loop_skips": loop_skips}                     # ③ 闭环不适用观察项（不计断言）


def all_rows(res: dict) -> list:
    """汇总全部结果行（④ 结论表数据源）：顺序 = ②③；观察项 ok=None 不计断言。

    :return: [(节号, 行), ...]；行含 {"item", "ok"（True/False/None=观察）, "detail"}。
    """
    rows = []                                             # (节号, 行) 累积
    for r in res["mode"]:                                 # ② 基类 MODE 机制
        rows.append(("②", r))
    for m in res["members"]:                              # ② 逐成员通用契约（MODE/构造/下发/拒发）
        for r in res["contract"][m["name"]]:              # 测试项前缀注册名：同 MODE 多成员时不混淆
            rows.append(("②", {**r, "item": f"{m['name']}：{r['item']}"}))
    for case in res["loop_cases"]:                        # ③ 闭环断言（POSITION/VELOCITY 成员）
        for r in loop_rows(case["loop"], case["label"]):
            rows.append(("③", r))
    for skip in res["loop_skips"]:                        # ③ 闭环不适用观察项（ok=None 不计断言）
        rows.append(("③", skip["row"]))
    return rows


# ============================================================
# headless 形态：纯 CLI 输出（①~④ 大节 + 分析结论表 + 断言统计）
# ============================================================
def print_headless(res: dict, arm, model: str) -> int:
    """headless 全量输出：四节报告 + 结论表 + 断言统计行；返回退出码（全过 0）。"""
    dt = 1.0 / CTRL_HZ                                    # 一拍时长（展示用）
    print("=" * 78)
    print(f"ctrl 控制律测试：型号 {model}（离线，无需硬件，--headless CLI 形态）")

    print("=" * 78)                                       # ①
    print("① 测试环境：StubArm 一阶仿真 / REGISTRY 构造口径 / 闭环参考轨迹 fixture 探测")
    print("-" * 78)
    print(f"    StubArm 一阶仿真：ctrl_hz={CTRL_HZ:g} Hz、tau={SIM_TAU} s、起点 zeros({arm.n_arm})、"
          f"重力经 joyArm 门面 get_gravity")
    print(f"    被测成员遍历 REGISTRY 构造（{len(REGISTRY)} 个）：yaml robotics.control 已配置用"
          f"条目参数（剥离 ctrl_hz）、未配置缺省无参（口径同 robotics_check）")
    fx = res["fixture"]                                   # ③ 参考 fixture 探测结果
    if fx["cls"] is not None:                             # 命中：展示成员名与探测依据
        print(f"    闭环参考轨迹 fixture：{fx['name']}（trajectory REGISTRY 字典序行为探测首个命中："
              f"单帧关节目标 plan 返 True、sample q/dq 非 None、末目标时刻到达偏差 ≤ 1e-6）")
    else:                                                 # 未命中：③ 将记观察行
        print("    闭环参考轨迹 fixture：无可用成员（探测未命中，③ 记观察行、闭环用例不生成）")

    print("=" * 78)                                       # ②
    print("② 通用契约：Controller 基类接口与 MODE 行为路由，REGISTRY 全成员逐条核对")
    print("-" * 78)
    print("    step(arm, target, joint_state) -> bool——每控制拍一次，算出单步指令经 arm 下发；")
    print("    MODE 类属性声明本控制律所需电机模式：POSITION/VELOCITY 查 target 主参考量（q/dq，缺失或")
    print("    含 NaN 拒发）；MIT 成员 target 与 joint_state 同时无效须拒发（状态驱动型可忽略 target）。")
    print("    机制：切换控制器时 JoyArm 校验 MODE 合法性；MOTION 态每拍 FSM 自愈——")
    print("    只读一次实际模式，与 MODE 不一致先切模式、再核使能，失败下一拍重试。")
    print("    二分：构造失败 / MODE 非法——yaml 已配置成员记断言失败，未配置成员仅观察（本型号不适用）。")
    mode_ok_of = {m["name"]: res["contract"][m["name"]][0]["ok"] for m in res["members"]}   # ② 首行 MODE 枚举判定
    print_table(["控制律成员", "MODE 类属性", "构造来源", "枚举判定"],
                [["Controller（基类）", str(Controller.MODE), "—（仅机制说明）",
                  "通过" if res["mode"][0]["ok"] else "未通过"]]
                + [[m["name"], str(m["mode"]), brief(m["src"], 40), verdict(mode_ok_of[m["name"]])]
                   for m in res["members"]],
                [33, 21, 48, 8])
    print(f"    用例种子：有效目标 {SEED_CONTRACT} / NaN 注入 {SEED_NAN}；"
          f"MIT 成员无效状态将触发一次 logger 告警（属预期行为）。")
    for m in res["members"]:
        print("-" * 78)
        print(f"    {m['name']}（{m['mode']}；构造：{brief(m['src'])}）")
        for r in res["contract"][m["name"]]:
            print(f"    [{verdict(r['ok'])}] {r['item']}")
            print(f"            {r['detail']}")

    print("=" * 78)                                       # ③
    fx_txt = fx["name"] if fx["cls"] is not None else "无（探测未命中）"
    print(f"③ 闭环仿真：参考轨迹 fixture（{fx_txt}）+ 被测成员（POSITION/VELOCITY）+ 一阶跟随 StubArm")
    for case in res["loop_cases"]:
        loop = case["loop"]                               # 本用例闭环结果
        print("-" * 78)
        src = "缺省目标（home+偏移）" if case["q_src"] is None else f"种子 {SEED_LOOP} 采样"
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

    rows = all_rows(res)                                  # ④ 数据源（顺序 ②③；观察项 ok=None）
    w_item = max(disp_len(r["item"]) for _, r in rows) + 2   # 测试项列宽贴合最长项（② 行含注册名前缀）
    seq = iter(range(1, len(rows) + 1))                   # 断言序号发生器（观察项不占号，显「—」）
    print("=" * 78)                                       # ④
    print("④ 分析结论")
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
            self._q_goal = default_goal(arm)              # 当前生效目标 q（初始缺省 = 型号派生）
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
            self.q_edit = QLineEdit(", ".join(f"{x:g}" for x in self._q_goal))  # 初始内容 = 缺省目标
            self.q_edit.setToolTip("单位弧度，逗号分隔；非法输入红字提示且不刷新")
            row.addWidget(self.q_edit, 3)                 # 目标框吃余宽
            row.addWidget(QLabel("轨迹时长 (s):"))
            self.t_edit = QLineEdit(f"{TRAJ_DUR:g}")      # 初始内容 = TRAJ_DUR
            self.t_edit.setToolTip("参考轨迹规划时长（plan 目标时刻 = now + 时长）")
            row.addWidget(self.t_edit, 1)
            self.calc_btn = QPushButton("计算")           # 「计算」按钮
            self.calc_btn.clicked.connect(self._on_compute)
            row.addWidget(self.calc_btn)
            v.addLayout(row)
            self.hint = QLabel("启动检查完成（目标=型号派生缺省）；改目标或时长后点「计算」全量重算并回放。")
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
            """表 2「闭环结果表」：闭环用例数据行（随 REGISTRY 成员伸缩）+ 汇总行加粗。"""
            box = QGroupBox("闭环结果表")                 # 表 2 分组框
            v = QVBoxLayout(box)                          # 分组内纵向布局
            n_col = len(self.LOOP_HEADERS)                # 列数（6）
            n_loop = 2 * sum(1 for cls in REGISTRY.values() if getattr(cls, "MODE", None) in LOOP_MODES)   # 闭环用例行
            self.loop_table = QTableWidget(n_loop + 1, n_col)  # 闭环用例行 + 1 汇总行
            self.loop_table.setHorizontalHeaderLabels(self.LOOP_HEADERS)
            self.loop_table.verticalHeader().setVisible(False)
            self.loop_table.setEditTriggers(QTableWidget.NoEditTriggers)  # 只读结果表
            header = self.loop_table.horizontalHeader()   # 表头（逐列设伸缩模式）
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)  # 用例列贴合内容
            for c in range(1, n_col):
                header.setSectionResizeMode(c, QHeaderView.Stretch)  # 其余列等宽铺满
            for r in range(n_loop + 1):
                for c in range(n_col):
                    self.loop_table.setItem(r, c, centered_item("—"))  # 未计算前显「—」
            for c in range(n_col):                        # 表尾汇总行加粗，与数据行区分
                cell = self.loop_table.item(n_loop, c)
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
                print("   启动检查：① 环境（闭环参考轨迹 fixture 探测）/ ② 契约（REGISTRY 全成员）/ "
                      "③ 闭环（固定+随机）……")
            res = run_all_checks(self._arm, self._q_goal, self._t_traj)   # 全部检查（共用入口）
            self._res = res                               # 存最新结果
            if verbose:                                   # fixture 探测结果（① 节同口径）
                fx = res["fixture"]                       # ③ 参考 fixture 探测结果
                name = fx["name"] if fx["cls"] is not None else "无可用成员（③ 记观察行）"
                print(f"   闭环参考轨迹 fixture：{name}（trajectory REGISTRY 字典序行为探测）")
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
                    self._set_cell(self.check_table, r, c, verdict(case["ok"]), case["detail"])
                oks = [row["ok"] for row in rows]         # 汇总结论（False 优先、次观察、全过才通过）
                ok_all = False if False in oks else (None if None in oks else True)
                self._set_cell(self.check_table, r, 5, verdict(ok_all),
                               "\n".join(f"{row['item']} → {row['detail']}" for row in rows))

        def _fill_loop_rows(self) -> None:
            """填表 2：闭环用例行（末态误差/阈值/收敛拍数/下发数/结论）+ 汇总行。"""
            cases = [{"label": c["label"], "ok": c["loop"]["arrived"],         # ③ 闭环用例
                      "err": c["loop"]["err_final"], "tol": f"{TOL_ARRIVE:g}", "tick": c["loop"]["conv_tick"],
                      "n_tot": N_TICKS, "n_cmds": c["loop"]["n_cmds"]}
                     for c in self._res["loop_cases"]]
            n_rows = self.loop_table.rowCount() - 1       # 可填数据行数（末行为汇总行）
            for r, case in enumerate(cases[:n_rows]):     # fixture 未命中致用例少于预留行时余行保持「—」
                self.loop_table.item(r, 0).setText(case["label"])
                self.loop_table.item(r, 1).setText(f"{case['err']:.5f}")
                self.loop_table.item(r, 2).setText(case["tol"])  # 阈值文本（到位容差）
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
        code = print_headless(run_all_checks(arm, default_goal(arm), TRAJ_DUR), arm, model)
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
