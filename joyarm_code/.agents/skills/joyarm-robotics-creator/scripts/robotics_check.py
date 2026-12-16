"""
==============================================================================
robotics 六域算法离线自检  (joyarm-robotics-creator skill)
==============================================================================
【功能概要】
    1. 第一级（注册与命名）：注册名在域 REGISTRY 中、是对应基类的子类、抽象方法已全部实现，
       且满足命名链约定：注册名 = 类名小写+下划线、文件名 = <基类文件>_<snake 前缀>.py，
       另查源码不 import joyarm（约束 7）、无 <new>/<New>/Template 占位残留；
    2. 第二级（构造）：优先用型号 yaml robotics 段该算法的构造参数（剥离 plan_hz/ctrl_hz），
       未配置时用缺省参数，验证构造参数自足；
    3. 第三级（契约与数值）：以离线 joyArm(model) 为鸭子 arm，按域判定数学契约——
       fkine 与其余探测通过成员两两互差、ikine 可达成功率+门面回代+不可达不抛、
       jacobian 对中心差分、dynamics 对称正定+RNEA 恒等式、traj 五类目标形态行为探测+终点保持、
       ctrl 用探针 arm 做记录并由行为探测 fixture 驱动一阶闭环仿真；
    4. 第四级（整机接入）：算法配置进 yaml 时核对 get/set 求解器与门面冒烟——fkine/ikine/jacobian/dynamics
       调数学门面，trajectory 经 set_target_trajframe 发布单帧目标后验证激活规划器 plan/sample 链路，
       control 验证控制器 MODE 对应的下发通道；未配置记 SKIP 并给接入提示；
    5. 无 --domain/--name 时逐域检查全部已注册算法，并自检本 skill assets/ 下六个子类模板。

【原理简介】
    JoyArm 算法层六域（fkine/ikine/jacobian/dynamics/trajectory/control）均为
    「ABC 基类 + 子类实现 + REGISTRY 注册 + yaml 选配」。新增算法只改两处——子类文件与
    注册表一行——却没有任何机制把关命名、契约与数值正确性；本脚本把 joyarm_code/AGENTS.md
    约束 2/5/6/7/9/10 落成可执行判据：显式注册、命名链与 abc 完备性查结构（约束 2/9/10），
    构造参数自足、不 import joyarm 与通用参数在前/特有参数仅关键字的调用形态查接口契约（约束 5/7），
    字典化装配、热切换与门面冒烟查整机接入链路（约束 6）。数值契约面向基类、不点名任何注册成员：
    fkine 与其余探测通过成员两两互差（动态构造参考，无一名字写死）、ikine 以门面 FK 生成可达
    位姿并回代、jacobian 以门面 FK 中心差分为数值参考、dynamics 以恒等式自洽（M 对称正定 +
    idyn=M·ddq+C·dq+G + idyn(q,0,0)=G）、trajectory 按五类目标形态行为探测驱动（命中 = plan
    返 True 且末帧采样显著离开 home）、control 闭环由 trajectory 域行为探测出的规划器驱动。
    二分机制：sweep（不带 --name）时成员构造失败或形态探测无命中——已配置进型号 yaml 记 FAIL、
    未配置记 SKIP（本型号不适用）；--name 指名模式一律 FAIL（门控被检新算法，不得静默跳过）。
    全程离线、无需硬件。

【环境与运行】
    # 0. 安装 uv（仅首次）
    curl -LsSf https://astral.sh/uv/install.sh | sh            # Linux
    # irm https://astral.sh/uv/install.ps1 | iex               # Windows PowerShell

    # 1. 创建虚拟环境并同步依赖
    cd <仓库路径>/joyarm_code && uv sync
    source .venv/bin/activate

    # 2. 运行本脚本（在 joyarm_code/ 目录下；离线脚本，无需硬件）
    python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py                          # 全域全部算法+模板
    python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py --domain fkine                    # 单域全部算法
    python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py --domain fkine --name <注册名>    # 单个算法

【预期输出】
    每个算法四张「检查项 | 结果 | 证据」表（PASS/FAIL/SKIP），末尾按域统计并给出结论；
    全 PASS/SKIP 退出码 0，任一 FAIL 退出码 1，参数用法错误退出码 2。
==============================================================================
"""
from __future__ import annotations

import argparse                        # 命令行参数解析（--model/--domain/--name）
import importlib                      # 动态导入域包
import importlib.util                 # 按文件路径加载 assets/ 下的子类模板
import inspect                        # 定位已注册类的源码文件、取桩方法签名
import logging                        # 离线收尾告警静默（未连接的 disable/close 告警属预期）
import re                             # 命名链正则与源码扫描
import sys                            # sys.path 注入与进程退出码
import time                           # 轨迹/控制的绝对时间采样
import unicodedata                    # 判定全角字符宽度（表格列对齐用）
from pathlib import Path              # 路径定位（模板目录 / 型号 yaml）

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # joyarm_code 入 path（上溯 4 级），免安装可运行

import numpy as np                    # 数值计算（path 注入后导入）
import pinocchio as pin               # 中心差分雅可比的旋转差向量（log3）
import yaml                           # 解析型号 yaml 的 robotics 段

from joyarm_core.utils.limits import rand_within_limits                # 软限位内可复现随机采样
from joyarm_core.utils.transforms import quat_conj, quat_mul           # 四元数相对旋转（姿态误差）
from joyarm_core.utils.types import ControlMode, JointState, Pose, TrajFrame   # 契约类型

# ---- 路径常量（模板目录与型号配置目录） ----
ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"       # 本 skill 模板目录（六个 *_template.py）
JOYARM_CODE = Path(__file__).resolve().parents[4]                 # 代码库根 joyarm_code（4 级上溯）
CONFIG_DIR = JOYARM_CODE / "joyarm_core" / "config"               # 型号 yaml 配置目录

# ---- 结果三态标记（与 backend_check.py 一致） ----
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"

# ---- 六域元数据：域 → (基类属性名, 域包名, 基类文件名主干, yaml 段键, JoyArm 域缩写) ----
DOMAINS = {
    "fkine":      ("FkineSolver",     "fkine",      "fkine_solver",     "fkine",      "fkine"),
    "ikine":      ("IkineSolver",     "ikine",      "ikine_solver",     "ikine",      "ikine"),
    "jacobian":   ("JacobianSolver",  "jacobian",   "jacobian_solver",  "jacobian",   "jac"),
    "dynamics":   ("DynamicsSolver",  "dynamics",   "dynamics_solver",  "dynamics",   "dyn"),
    "trajectory": ("TrajPlanner",     "trajectory", "traj_planner",     "trajectory", "traj"),
    "control":    ("Controller",      "control",    "controller",       "control",    "ctrl"),
}

# ---- 数值判据容差（沿用 test/*_test.py 既有口径） ----
TOL_QUAT_UNIT = 1e-9      # fkine 四元数单位化偏差
TOL_VS_REF = 1e-6         # fkine 对其余探测通过成员两两互差：位置/姿态（m、rad）
TOL_JAC_DIFF = 1e-6       # jacobian 对中心差分逐元偏差
H_DIFF = 1e-6             # 中心差分步长（rad）
IK_TOL = 1e-4             # ikine 显式请求的收敛容差 tol；成功解回代位置(m)/姿态(rad)误差均须 ≤ 此值
IK_RATE_MIN = 0.9         # ikine 可达位姿成功率下限
N_IK = 20                 # ikine 可达位姿采样组数
N_SAMPLE = 3              # fkine/jacobian/dynamics 随机关节角采样组数
SEED_Q = 2026             # 关节角采样种子（与 test/ 口径一致）
SYM_TOL = 1e-12           # dynamics M 对称性
RNEA_TOL = 1e-8           # dynamics idyn = M·ddq + C + G
STATIC_TOL = 1e-12        # dynamics idyn(q,0,0) = G
TOL_TRAJ_END = 1e-6       # traj 到达后终点保持
TOL_DEPART = 1e-3         # traj 目标形态探测命中阈：末帧采样离开 home 的最小幅（关节 rad / 位姿 m）
TOL_FIX_ARRIVE = 1e-6     # ctrl 闭环 fixture 探测：末目标时刻采样到达目标 q 的容差（rad）
CTRL_HZ = 50.0            # 控制闭环仿真节拍（与 test/ctrl_test.py 一致）
N_CTRL_TICK = 50          # 控制闭环仿真拍数
TOL_CTRL_ARRIVE = 0.01    # 控制闭环终点误差（rad）
TRAJ_T_DEMO = 0.9         # 轨迹演示目标到达时长（s）

# 占位符残留扫描正则（模板拷贝后应全部替换）
RE_PLACEHOLDER = re.compile(
    r"<new>|<New>|Template(?:FkineSolver|IkineSolver|JacobianSolver|DynamicsSolver|TrajPlanner|Controller)")
# 源码 joyarm 依赖扫描正则（约束 7）：绝对/相对导入 joyarm 包，或从任意包导入 joyArm/JoyArm
RE_JOYARM_IMPORT = re.compile(
    r"^\s*(?:from|import)\s+[.\w]*\bjoyarm\b(?!_)|^\s*from\s+[.\w]+\s+import\s+.*\b(?:joyArm|JoyArm)\b",
    re.MULTILINE)


def disp_w(text: str) -> int:
    """计算字符串的终端显示宽度（全角/宽字符计 2 列，其余 1 列）。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)  # 逐字符累计列宽


def pad(text: str, width: int) -> str:
    """按显示宽度右补空格到 width 列（中英文混排列对齐的关键）。"""
    return text + " " * max(0, width - disp_w(text))  # 负余量时补零格


def fmt(value) -> str:
    """表格证据列格式化：None 显「—」，浮点保留 3 位有效，其余转字符串。"""
    if value is None:
        return "—"                                              # 任务书约定：None 一律显「—」
    if isinstance(value, float):
        return f"{value:.3g}"                                   # 误差等浮点证据保留 3 位有效数字
    return str(value)


def print_rows(rows: list) -> None:
    """打印一张「检查项 | 结果 | 证据」三列对齐表（列宽自适应最长检查项）。"""
    if not rows:                                                # 空表（前序检查失败被跳过）
        print("（本表无检查项——前序失败已跳过）")
        return                                                  # 直接返回不再打印表头
    w_item = max(disp_w(item) for item, _, _ in rows)           # 检查项列宽 = 最长项显示宽度
    print(f"{pad('检查项', w_item)}  结果  证据")               # 表头（结果列固定 4 字符宽）
    for item, result, evidence in rows:                         # 逐行输出，证据列经 fmt 格式化
        print(f"{pad(item, w_item)}  {result:<4}  {fmt(evidence)}")


def to_snake(name: str) -> str:
    """驼峰类名 → snake_case 注册名（如 `DhFkineSolver` → `dh_fkine_solver`）。"""
    s = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)             # 大写词首前补下划线
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()    # 小写字母/数字后跟大写处再补，转小写


def domain_pkg(domain: str):
    """取域包模块（含 REGISTRY 与基类）。"""
    return importlib.import_module(f"joyarm_core.robotics.{DOMAINS[domain][1]}")


def domain_registry(domain: str) -> dict:
    """取域 REGISTRY（dict[注册名 → 子类]）。"""
    return getattr(domain_pkg(domain), "REGISTRY")


def domain_base(domain: str):
    """取域基类（ABC）。"""
    return getattr(domain_pkg(domain), DOMAINS[domain][0])


def yaml_specs(model: str) -> dict:
    """解析型号 yaml robotics 段 → {yaml 段键: [(注册名, 构造参数 dict), ...]}。

    规格形态与 JoyArm._parse_domain_specs 一致：注册名字符串 / {name:..., **参数} / 二者的列表。
    plan_hz/ctrl_hz 由 JoyArm 剥离消费、不传构造器，此处一并剥离。
    """
    cfg_path = CONFIG_DIR / f"{model}.yaml"                     # 型号 yaml 路径
    with open(cfg_path, encoding="utf-8") as f:                 # 读取型号 yaml
        robotics = yaml.safe_load(f).get("robotics") or {}      # robotics 段（缺段按空处理）
    out = {}                                                    # 返回值累积器
    for key, spec in robotics.items():                          # 逐域段键展开
        specs = spec if isinstance(spec, list) else [spec]      # 单规格归一为列表
        pairs = []                                              # 本域 (注册名, 参数) 累积器
        for s in specs:                                         # 逐规格归一
            if isinstance(s, str):                              # 纯注册名字符串
                pairs.append((s, {}))
            elif isinstance(s, dict):                           # {name:..., **参数} 字典
                params = {k: v for k, v in s.items() if k not in ("name", "plan_hz", "ctrl_hz")}   # 剥离选型/起搏键
                pairs.append((s.get("name", ""), params))
        out[key] = pairs                                        # 记入返回值
    return out


def quat_angle(q1, q2) -> float:
    """两单位四元数（wxyz）的相对旋转角（rad）。"""
    rel = quat_mul(np.asarray(q1, float), quat_conj(np.asarray(q2, float)))   # 相对旋转四元数
    return 2.0 * float(np.arctan2(np.linalg.norm(rel[1:]), abs(rel[0])))      # 转角（模长消符号歧义）


def build_instance(domain: str, name: str, specs: dict):
    """按第二级口径构造实例：yaml 已配置用其参数（已剥离起搏键），否则缺省参数。

    :return: (实例, 参数来源说明) 二元组。
    :raises Exception: 构造失败原样上抛（由调用方记 FAIL）。
    """
    yaml_key = DOMAINS[domain][3]                               # yaml 段键
    pairs = dict(specs.get(yaml_key, []))                       # 本域 {注册名: 参数}
    if name in pairs:                                           # 已配置：yaml 参数
        return domain_registry(domain)[name](**pairs[name]), f"yaml robotics.{yaml_key} 参数 {pairs[name]}"
    return domain_registry(domain)[name](), "缺省参数（未配置于 yaml）"   # 未配置：缺省参数


class ProbeArm:
    """探针机械臂：包装离线 JoyArm，记录三类下发并按一阶模型仿真（供 traj/ctrl 契约检查）。

    与 test/ctrl_test.py 的 StubArm 同思路：send_* 记录指令并把关节推进一拍；
    未覆写的属性经 __getattr__ 透传内层真实离线 arm（pin_model / get_config / get_gravity / home_arm …）。
    """

    def __init__(self, inner) -> None:
        """包装内层离线 arm，初始状态取 home。

        :param inner: 离线 `joyArm(model)` 对象。
        """
        self._inner = inner                                     # 内层真实离线 arm（属性透传）
        self.n_arm = inner.n_arm                                # 关节数（控制器构造广播用）
        self.home_arm = np.asarray(inner.home_arm, dtype=float).copy()   # 起点位姿（规划器读）
        self.joint_limits_hard_arm = inner.joint_limits_hard_arm          # 硬限位（越界判定用）
        self.ctrl_hz = CTRL_HZ                                  # 仿真节拍（Hz）
        self._tau = 0.05                                        # 一阶模型时间常数（s）
        self._state = JointState(t=time.time(), q=self.home_arm.copy(),   # 当前关节状态（仿真维护）
                                 dq=np.zeros(self.n_arm))
        self.cmds_mit, self.cmds_pos, self.cmds_vel = [], [], []          # 三类下发指令记录
        self.cmds = []                                          # POSITION/VELOCITY 闭环断言用指令流

    def get_state_arm(self) -> JointState:
        """当前关节状态（可变对象，仿真就地推进）。"""
        return self._state                                      # 直返内部状态（与 JoyArm 契约一致）

    def send_mit_arm(self, q, dq=None, tau=None, kp=None, kd=None) -> None:
        """记录 MIT 下发并按位置前馈推进一拍。"""
        self.cmds_mit.append((np.array(q, copy=True) if q is not None else None, dq, tau, kp, kd))   # 记录
        if q is not None:                                       # q 缺失时不推进（控制器也不该发）
            self._advance(np.asarray(q, float))                 # 一阶趋近指令位置

    def send_position_arm(self, q, vlim=None, flim=None) -> None:
        """记录位置下发并推进一拍。"""
        q_arr = np.array(q, copy=True) if q is not None else self._state.q   # 缺省保持
        self.cmds_pos.append(q_arr)                             # 记录
        self.cmds.append(q_arr.copy())                          # 闭环指令流
        self._advance(q_arr)                                    # 一阶趋近

    def send_velocity_arm(self, dq) -> None:
        """记录速度下发并按速度积分推进一拍。"""
        dq_arr = np.asarray(dq, float)                          # 速度指令
        self.cmds_vel.append(dq_arr.copy())                     # 记录
        self.cmds.append(dq_arr.copy())                         # 闭环指令流
        dt = 1.0 / self.ctrl_hz                                 # 拍长
        self._state.q = self._state.q + dq_arr * dt             # 位置积分
        self._state.dq = dq_arr                                 # 速度置为指令

    def _advance(self, q_cmd) -> None:
        """一阶模型：速度正比位置偏差，推进一拍。"""
        dt = 1.0 / self.ctrl_hz                                 # 拍长
        dq = (q_cmd - self._state.q) / self._tau                # 一阶速度
        self._state.q = self._state.q + dq * dt                 # 位置推进
        self._state.dq = dq                                     # 速度更新

    def __getattr__(self, item):                                # 未覆写属性一律透传内层 arm
        return getattr(self._inner, item)


# ============================================================
# 第一级：注册与命名（静态检查）
# ============================================================
def check_static(domain: str, name: str) -> list:
    """第一级检查：注册链可取到、继承正确、命名链三处一致、源码无违规。

    :param domain: 域名（DOMAINS 键）。
    :param name: 注册名（REGISTRY 键）。
    :return: (检查项, 结果, 证据) 三元组列表。
    """
    rows = []                                                   # 本级结果行累积器
    base_name, _, base_stem, _, _ = DOMAINS[domain]             # 域元数据
    registry = domain_registry(domain)                          # 域注册表
    base_cls = domain_base(domain)                              # 域基类
    # ---- ① 注册名在 REGISTRY 中 ----
    if name not in registry:                                    # 不在表内 = 注册链路未通
        rows.append((f"注册名『{name}』在 {domain} REGISTRY 中", FAIL,
                     f"未注册；可用：{', '.join(sorted(registry)) or '无'}"))
        return rows                                             # 后续检查失去前提，提前返回
    rows.append((f"注册名『{name}』在 {domain} REGISTRY 中", PASS,
                 f"可用：{', '.join(sorted(registry))}"))
    cls = registry[name]                                        # 取出已注册类
    # ---- ② 继承与抽象完备 ----
    ok_sub = issubclass(cls, base_cls)                          # 继承关系判定
    rows.append((f"该类是 {base_name} 的子类", PASS if ok_sub else FAIL,
                 f"{cls.__name__} → {base_name}" if ok_sub else f"{cls.__name__} 未继承 {base_name}"))
    if not ok_sub:                                              # 非子类时后续无意义
        return rows                                             # 提前返回
    n_abs = len(cls.__abstractmethods__)                        # 未实现的抽象方法数
    rows.append(("抽象方法已全部实现（可实例化）", PASS if n_abs == 0 else FAIL,
                 "已清空" if n_abs == 0 else f"__abstractmethods__ 剩余 {n_abs} 个"))
    # ---- ③ 命名链：注册名 = 类名 snake；文件名 = <基类文件主干>_<snake 前缀>.py ----
    suffix = to_snake(base_name)                                # 注册名应处的后缀（如 fkine_solver）
    ok_regex = re.fullmatch(rf"[a-z][a-z0-9]*(?:_[a-z0-9]+)*_{suffix}", name) is not None   # 结构正则
    ok_snake = name == to_snake(cls.__name__)                   # 与类名逐字对应
    try:                                                        # 定位类所在源码文件
        file_path = Path(inspect.getfile(cls))                  # 源码路径（动态定义会抛 TypeError）
        in_pkg = "joyarm_core" in file_path.parts               # 是否位于库内（排除进程内注入的动态类）
    except TypeError:                                           # __main__/exec 定义的动态类
        file_path, in_pkg = None, False                         # 标记跳过文件级检查
    if ok_regex and in_pkg:                                     # 有文件可查：核对文件名主干
        stem = file_path.name[:-3] if file_path.suffix == ".py" else file_path.name   # 去扩展名
        slug = name[: -(len(suffix) + 1)]                       # 注册名去掉后缀 = 算法前缀
        ok_file = stem == f"{base_stem}_{slug}"                 # 文件名 = 基类主干_前缀
    else:
        ok_file = None                                          # 无文件（动态定义）时不判
    if not ok_regex or not ok_snake or ok_file is False:        # 命名链任一环不符
        detail = []                                             # 证据拼装
        if not ok_regex:
            detail.append(f"注册名结构应为 <前缀>_{suffix}")
        if not ok_snake:
            detail.append(f"类名 snake 应为『{name}』，实际类名 {cls.__name__} → {to_snake(cls.__name__)}")
        if ok_file is False:
            detail.append(f"文件名应为 {base_stem}_{name[: -(len(suffix) + 1)]}.py，实际 {file_path.name}")
        rows.append(("命名链一致（注册名/类名/文件名）", FAIL, "；".join(detail)))
    else:
        ev = f"{cls.__name__} / {name}" + (f" / {file_path.name}" if file_path else " /（动态定义，跳过文件名核对）")
        rows.append(("命名链一致（注册名/类名/文件名）", PASS, ev))
    # ---- ④ 源码扫描：不 import joyarm、无占位符残留（仅库内文件可查） ----
    if file_path is not None and in_pkg:                        # 有源码文件才扫
        try:
            src = file_path.read_text(encoding="utf-8")         # 读源码
            ok_no_joyarm = RE_JOYARM_IMPORT.search(src) is None     # 约束 7
            rows.append(("源码不 import joyarm（约束 7）", PASS if ok_no_joyarm else FAIL,
                         "通过" if ok_no_joyarm else "发现 joyarm 依赖（robotics 须鸭子类型消费 arm）"))
            n_ph = len(RE_PLACEHOLDER.findall(src))             # 占位符残留计数
            rows.append(("占位符已清空（<new>/<New>/Template 类名）", PASS if n_ph == 0 else FAIL,
                         "通过" if n_ph == 0 else f"残留 {n_ph} 处（拷贝模板后未改名）"))
        except OSError as exc:                                  # 读文件失败按 FAIL 记
            rows.append(("源码扫描（joyarm import / 占位符）", FAIL, repr(exc)))
    return rows                                                 # 返回本级全部结果行


# ============================================================
# 第二级：构造（yaml 参数或缺省参数）
# ============================================================
def check_construct(domain: str, name: str, specs: dict, named: bool = False) -> list:
    """第二级检查：构造参数自足——优先 yaml 配置参数（剥离起搏键），未配置用缺省参数。

    构造失败二分（sweep 模式）：已配置进型号 yaml = FAIL；未配置 = SKIP（本型号不适用，
    原因注明）；--name 指名模式一律 FAIL（门控被检新算法，不得静默跳过）。

    :param domain: 域名。
    :param name: 注册名。
    :param specs: `yaml_specs()` 返回的域规格表。
    :param named: 是否为 --name 指名模式（True 时构造失败一律 FAIL）。
    :return: 结果行列表。
    """
    try:
        inst, source = build_instance(domain, name, specs)     # 构造自检（参数来源同第三级）
        return [("构造参数自足", PASS, f"{type(inst).__name__}：{source}")]
    except Exception as exc:                                    # 构造失败：二分记 FAIL/SKIP
        if named or name in dict(specs.get(DOMAINS[domain][3], [])):
            return [("构造参数自足", FAIL, repr(exc))]
        return [("构造参数自足", SKIP, f"本型号不适用（未配置于 yaml，缺省构造失败）：{exc!r}")]


# ============================================================
# 第三级：契约与数值（按域判定）
# ============================================================
def _fkine_peers(name: str, arm, specs: dict, q_samples, frame) -> list:
    """动态构造其余 fkine 成员中「探测通过」者，作两两互差参考 → [(注册名, 实例), ...]。

    参考成员按 REGISTRY 动态枚举（无名字写死）：注册名 ≠ 被检名、可按第二级口径构造、
    逐样本 solve 返回四元数单位的 Pose，才纳入互差；构造/求解异常或结构不合规者剔除。
    """
    peers = []                                                  # 参考成员累积器
    for nm in sorted(domain_registry("fkine")):                 # 字典序（顺序确定、证据可复现）
        if nm == name:                                          # 被检成员自身不参与
            continue
        try:
            inst, _ = build_instance("fkine", nm, specs)        # 与第二级同口径构造
            for q in q_samples:                                 # 逐样本探测求解结构
                p = inst.solve(arm, q, frame)
                if not isinstance(p, Pose):                     # Pose 类型契约
                    raise ValueError("返回结构不合规（非 Pose）")
                quat = np.asarray(p.orientation, float)         # 四元数（wxyz）
                if quat.shape != (4,) or abs(float(np.linalg.norm(quat)) - 1.0) > TOL_QUAT_UNIT:
                    raise ValueError("四元数非 (4,) 单位四元数")
        except Exception:                                       # 探测不通过：不作参考
            continue
        peers.append((nm, inst))                                # 登记 (注册名, 实例)
    return peers


def _contract_fkine(inst, arm, peers, q_samples, frame) -> list:
    """fkine 契约：Pose 结构 + 四元数单位 + 与其余探测通过成员两两互差（无其余成员 SKIP）。"""
    rows = []                                                   # 结果行累积器
    worst_of = {}                                               # 参考名 → [最差位置, 最差姿态]
    bad_struct = None                                           # 结构异常累积
    try:
        for q in q_samples:                                     # 逐随机关节角求解
            p = inst.solve(arm, q, frame)                       # 调用求解
            if not isinstance(p, Pose):                         # 返回类型契约
                bad_struct = f"返回 {type(p).__name__}，应为 Pose"
                break
            quat = np.asarray(p.orientation, float)             # 四元数（wxyz）
            if quat.shape != (4,) or abs(float(np.linalg.norm(quat)) - 1.0) > TOL_QUAT_UNIT:
                bad_struct = "四元数非 (4,) 单位四元数（|norm-1| 超限）"   # 结构契约
                break
            for nm_ref, inst_ref in peers:                      # 逐参考成员两两互差
                r = inst_ref.solve(arm, q, frame)               # 参考解（探测已保证合规）
                errs = worst_of.setdefault(nm_ref, [0.0, 0.0])  # 该参考的最差误差槽
                errs[0] = max(errs[0], float(np.linalg.norm(p.position - r.position)))   # 位置
                errs[1] = max(errs[1], quat_angle(p.orientation, r.orientation))          # 姿态
    except Exception as exc:                                    # 求解异常即 FAIL
        rows.append(("随机 3 组 q 求解不抛异常", FAIL, repr(exc)))
        return rows                                             # 提前返回
    rows.append(("随机 3 组 q 求解不抛异常", PASS, "全部返回 Pose（xyz+单位四元数 wxyz）"))
    if bad_struct is not None:                                  # 结构违约单独记行
        rows.append(("返回结构（Pose + 单位四元数）", FAIL, bad_struct))
    else:
        rows.append(("返回结构（Pose + 单位四元数）", PASS, f"四元数偏差 ≤ {TOL_QUAT_UNIT:g}"))
    if not peers:                                               # 无其余探测通过成员：不自比
        rows.append(("与其余成员两两一致（动态参考）", SKIP,
                     "无其余探测通过的成员（REGISTRY 仅此一项或其余不可用），跳过互差"))
    else:
        worst = max((e[0] for e in worst_of.values()), default=float("inf"))    # 全局最差位置
        worst_a = max((e[1] for e in worst_of.values()), default=float("inf"))  # 全局最差姿态
        ok = worst <= TOL_VS_REF and worst_a <= TOL_VS_REF      # 双指标判定
        detail = "；".join(f"{nm}：{e[0]:.3g}/{e[1]:.3g}" for nm, e in sorted(worst_of.items()))
        rows.append(("与其余成员两两一致（动态参考）", PASS if ok else FAIL,
                     f"对 {len(peers)} 个成员最差位置 {worst:.3g} m / 姿态 {worst_a:.3g} rad"
                     f"（限 {TOL_VS_REF:g}）；{detail}"))
    return rows


def _contract_ikine(inst, arm, q_targets, frame, home, hard) -> list:
    """ikine 契约：可达成功率 + 成功解门面回代与硬限位 + 不可达不抛 + solve_all 覆写时逐解回代。

    可达位姿 fixture 由门面 FK 生成（fkine(q_t)，q_t 软限位内随机 → 天然可达），
    成功解同样经门面 FK 回代核对——不 import 任何具体求解器子类。
    """
    rows = []                                                   # 结果行累积器
    n_ok, worst_pos, worst_ang, bad_limit = 0, 0.0, 0.0, 0      # 成功计数与最差误差累积
    try:
        for q_t in q_targets:                                   # 逐可达目标位姿求逆解
            pose = arm.solve_fkine(q_t, frame)                  # 由随机关节角经门面生成目标位姿
            res = inst.solve(arm, pose, frame, home, tol=IK_TOL)    # 以 home 为参考、显式请求容差求单解
            if not getattr(res, "success", False) or res.q is None:
                continue                                        # 未成功计入失败
            q_fk = arm.solve_fkine(res.q, frame)                # 门面回代正解
            worst_pos = max(worst_pos, float(np.linalg.norm(q_fk.position - pose.position)))
            worst_ang = max(worst_ang, quat_angle(q_fk.orientation, pose.orientation))
            if np.any(res.q < hard.q_min - 1e-9) or np.any(res.q > hard.q_max + 1e-9):
                bad_limit += 1                                  # 超硬限位计数
            n_ok += 1                                           # 成功计数
    except Exception as exc:                                    # 求解异常即 FAIL
        rows.append((f"可达位姿 {N_IK} 组求解不抛异常", FAIL, repr(exc)))
        return rows                                             # 提前返回
    rows.append((f"可达位姿 {N_IK} 组求解不抛异常", PASS, "全部正常返回 IKResult"))
    rate = n_ok / len(q_targets)                                # 成功率
    ok_rate = rate >= IK_RATE_MIN                               # 成功率判定
    rows.append((f"可达成功率 ≥ {IK_RATE_MIN:.0%}", PASS if ok_rate else FAIL,
                 f"{n_ok}/{len(q_targets)} 成功"))
    ok_round = worst_pos <= IK_TOL and worst_ang <= IK_TOL and bad_limit == 0   # 回代 ≤ 请求容差 + 限位
    rows.append((f"成功解回代 ≤ 请求容差 tol={IK_TOL:g} 且在硬限位内", PASS if ok_round else FAIL,
                 f"最差位置 {worst_pos:.3g} m / 姿态 {worst_ang:.3g} rad / 超限 {bad_limit} 组"))
    try:                                                        # 不可达位姿应优雅失败
        res_far = inst.solve(arm, Pose(position=np.full(3, 5.0)), frame, home)   # 5 m 外目标必不可达
        ok_far = getattr(res_far, "success", True) is False     # 须 success=False 而非抛异常
        rows.append(("不可达位姿返回 success=False（不抛异常）", PASS if ok_far else FAIL,
                     "优雅失败" if ok_far else "success=True 或未按契约返回 False"))
    except Exception as exc:                                    # 抛异常违反失败语义
        rows.append(("不可达位姿返回 success=False（不抛异常）", FAIL, repr(exc)))
    base = domain_base("ikine")                                 # 判断是否覆写 solve_all
    if getattr(type(inst), "solve_all", None) is getattr(base, "solve_all", None):
        rows.append(("solve_all 逐解回代", SKIP, "未覆写 solve_all（数值法，门面 solve_ikine_all 将转 RuntimeError）"))
        return rows                                             # 收尾返回
    try:                                                        # 覆写则逐解回代（不剔限位，只查回代）
        res_all = inst.solve_all(arm, arm.solve_fkine(q_targets[0], frame))    # 全解
        q_all = np.asarray(res_all.q, float)                    # (K,n)
        ok_shape = q_all.ndim == 2 and q_all.shape[1] == arm.n_arm and q_all.shape[0] >= 1
        worst_p = worst_a = 0.0                                 # 逐解回代误差
        if ok_shape:
            for qk in q_all:                                    # 逐解回代
                pk = arm.solve_fkine(qk, frame)                 # 该解的正解
                p0 = arm.solve_fkine(q_targets[0], frame)       # 目标位姿
                worst_p = max(worst_p, float(np.linalg.norm(pk.position - p0.position)))
                worst_a = max(worst_a, quat_angle(pk.orientation, p0.orientation))
        ok_all = ok_shape and worst_p <= IK_TOL and worst_a <= IK_TOL
        rows.append(("solve_all 逐解回代", PASS if ok_all else FAIL,
                     f"{q_all.shape[0]} 组解，最差位置 {worst_p:.3g} m / 姿态 {worst_a:.3g} rad"))
    except Exception as exc:                                    # solve_all 异常记 FAIL
        rows.append(("solve_all 逐解回代", FAIL, repr(exc)))
    return rows


def _jac_numeric(arm, q, frame) -> np.ndarray:
    """中心差分数值雅可比（数值参考，独立于任何实现）：前 3 行位置差分、后 3 行 log3 旋转差分。"""
    n = len(q)                                                  # 关节数
    jac = np.zeros((6, n))                                      # 数值雅可比
    for i in range(n):                                          # 逐关节扰动
        qp, qm = q.copy(), q.copy()                             # ±h 扰动位形
        qp[i] += H_DIFF                                         # 正扰动
        qm[i] -= H_DIFF                                         # 负扰动
        pp, pm = arm.solve_fkine(qp, frame), arm.solve_fkine(qm, frame)   # 门面 FK 两端位姿
        jac[:3, i] = (pp.position - pm.position) / (2 * H_DIFF)          # 线速度列
        r_rel = pp.T[:3, :3] @ pm.T[:3, :3].T                            # 相对旋转
        jac[3:, i] = pin.log3(r_rel) / (2 * H_DIFF)                      # 角速度列
    return jac


def _contract_jacobian(inst, arm, q_samples, frame) -> list:
    """jacobian 契约：(6,n) 形状 + 对门面 FK 中心差分 + 阻尼伪逆 (n,6)。"""
    rows = []                                                   # 结果行累积器
    try:
        js = [inst.jac(arm, q, frame) for q in q_samples]       # 逐位形求解
    except Exception as exc:                                    # 求解异常即 FAIL
        rows.append(("随机 3 组 q 求解不抛异常", FAIL, repr(exc)))
        return rows                                             # 提前返回
    rows.append(("随机 3 组 q 求解不抛异常", PASS, "全部返回矩阵"))
    ok_shape = all(np.asarray(j).shape == (6, arm.n_arm) for j in js)    # 形状契约
    rows.append(("形状 (6,n) 基座系", PASS if ok_shape else FAIL,
                 f"{np.asarray(js[0]).shape}（n={arm.n_arm}）"))
    worst_fd = 0.0                                              # 对中心差分最差偏差
    try:
        for j, q in zip(js, q_samples):                         # 逐位形差分比对
            worst_fd = max(worst_fd, float(np.max(np.abs(j - _jac_numeric(arm, q, frame)))))
        rows.append(("与中心差分一致", PASS if worst_fd <= TOL_JAC_DIFF else FAIL,
                     f"最差逐元偏差 {worst_fd:.3g}（限 {TOL_JAC_DIFF:g}）"))
    except Exception as exc:                                    # 差分比对异常记 FAIL
        rows.append(("与中心差分一致", FAIL, repr(exc)))
    try:                                                        # 基类模板方法阻尼伪逆
        pinv = inst.jac_pinv_damped(arm, q_samples[0], frame)   # 继承方法直接调用
        ok_pinv = np.asarray(pinv).shape == (arm.n_arm, 6)      # 形状契约
        rows.append(("继承 jac_pinv_damped 形状 (n,6)", PASS if ok_pinv else FAIL,
                     f"{np.asarray(pinv).shape}"))
    except Exception as exc:                                    # 伪逆异常记 FAIL
        rows.append(("继承 jac_pinv_damped 形状 (n,6)", FAIL, repr(exc)))
    return rows


def _contract_dynamics(inst, arm, q, dq, ddq) -> list:
    """dynamics 契约：四内核形状 + M 对称正定 + RNEA 分解 + 静力恒等式（自洽，不依赖参考实现）。"""
    rows = []                                                   # 结果行累积器
    try:                                                        # 一次调齐四内核
        tau, m = inst.idyn(arm, q, dq, ddq), inst.mass_matrix(arm, q)
        c, g = inst.coriolis(arm, q, dq), inst.gravity(arm, q)
    except Exception as exc:                                    # 任一内核异常即 FAIL
        rows.append(("四内核求解不抛异常", FAIL, repr(exc)))
        return rows                                             # 提前返回
    rows.append(("四内核求解不抛异常", PASS, "idyn/M/C/G 全部返回"))
    n = arm.n_arm                                               # 关节数
    ok_shape = (np.asarray(tau).shape == (n,) and np.asarray(m).shape == (n, n)
                and np.asarray(c).shape == (n,) and np.asarray(g).shape == (n,))    # 形状契约
    rows.append(("形状：τ/C/G (n,)、M (n,n)", PASS if ok_shape else FAIL,
                 f"{np.asarray(tau).shape}/{np.asarray(m).shape}/{np.asarray(c).shape}/{np.asarray(g).shape}"))
    sym_err = float(np.max(np.abs(m - m.T)))                    # 对称性偏差
    eig_min = float(np.min(np.linalg.eigvalsh(np.asarray(m, float))))    # 最小特征值
    ok_m = sym_err <= SYM_TOL and eig_min > 0.0                 # 对称 + 正定
    rows.append(("M 对称且正定", PASS if ok_m else FAIL,
                 f"对称偏差 {sym_err:.3g}（限 {SYM_TOL:g}）/ λmin {eig_min:.3g}"))
    rnea_err = float(np.max(np.abs(tau - (m @ ddq + c + g))))   # RNEA 分解残差
    rows.append(("idyn = M·ddq + C + G", PASS if rnea_err <= RNEA_TOL else FAIL,
                 f"最大残差 {rnea_err:.3g}（限 {RNEA_TOL:g}）"))
    st_err = float(np.max(np.abs(inst.idyn(arm, q, np.zeros(n), np.zeros(n)) - g)))   # 静力一致性
    rows.append(("idyn(q,0,0) = G", PASS if st_err <= STATIC_TOL else FAIL,
                 f"最大偏差 {st_err:.3g}（限 {STATIC_TOL:g}）"))
    return rows


def _traj_goal_battery(arm, home, q_goal, T: float) -> list:
    """构造五类适用目标形态的探测序列 → [(形态名, 位姿形态?, 末帧参考, 目标构造器), ...]。

    目标构造器接收锚定时刻 t 返回该形态目标（到达时刻随锚定刷新，位形/位姿固定）；
    位姿形态目标的位姿一律取门面 fkine(位形)（保证可达，供 IK 闭环类成员驱动），
    口径同 test/traj_test.py 的 goal_battery。
    """
    pose_mid = arm.solve_fkine(home + 0.5 * (q_goal - home))    # 两帧位姿链中途位姿（T/2 处）
    pose_m1 = arm.solve_fkine(home + 0.4 * (q_goal - home))     # 三帧位姿链中途位姿一（0.4 档）
    pose_m2 = arm.solve_fkine(home + 0.7 * (q_goal - home))     # 三帧位姿链中途位姿二（0.7 档）
    pose_goal = arm.solve_fkine(q_goal)                         # 末帧目标位姿（终点保持基准之一）
    return [
        ("单帧关节", False, q_goal, lambda t: TrajFrame(time=t + T, q=q_goal)),
        ("两帧关节链", False, q_goal,
         lambda t: [TrajFrame(time=t + 0.5 * T, q=(home + q_goal) / 2.0),
                    TrajFrame(time=t + T, q=q_goal)]),
        ("两帧位姿链", True, pose_goal,
         lambda t: [TrajFrame(time=t + 0.5 * T, pose=pose_mid),
                    TrajFrame(time=t + T, pose=pose_goal)]),
        ("三帧位姿链", True, pose_goal,
         lambda t: [TrajFrame(time=t + T / 3, pose=pose_m1),
                    TrajFrame(time=t + 2 * T / 3, pose=pose_m2),
                    TrajFrame(time=t + T, pose=pose_goal)]),
        ("单帧位姿", True, pose_goal, lambda t: TrajFrame(time=t + T, pose=pose_goal)),
    ]


def _probe_traj_form(inst, arm, battery: list, T: float) -> tuple:
    """按序试探五类目标形态 → (首个命中项, 探测摘要)；无命中时首项为 None。

    命中 = plan 返 True 且末帧目标时刻采样显著离开 home——关节输出取 max|q−home|、
    位姿输出取与 home 末端位置的距离（阈 TOL_DEPART，区分「保持恒定」的无效形态）；
    plan/采样抛错、返非 True、偏离不达标均视为该形态未命中，继续下一形态。
    命中项 = (形态名, 位姿形态?, 末帧参考, 目标构造器, 锚定时刻)——锚定时刻供后续采样
    有限/终点保持检查复用（命中即已在该实例上发布有效规划，无需重发）。
    """
    home = np.asarray(arm.home_arm, dtype=float)                # home 位形（探测基准）
    home_pos = np.asarray(arm.solve_fkine(home).position, dtype=float)   # home 末端位置（位姿输出域基准）
    for form, is_pose, end_ref, build in battery:
        probe = ProbeArm(arm)                                   # 每次试探全新探针（起点回 home，互不污染）
        t_pre = time.time()                                     # 锚定时刻（plan 之前捕获）
        try:
            if inst.plan(probe, build(t_pre)) is not True:
                continue                                        # plan 拒绝或失败：该形态未命中
            fr = inst.sample(t_pre + T)                         # 末帧目标时刻采样（命中判据的采样点）
            if fr.q is not None:                                # 关节输出域：比 max|q−home|
                depart = float(np.max(np.abs(np.asarray(fr.q, dtype=float) - home)))
            elif fr.pose is not None:                           # 位姿输出域：比与 home 末端位置的距离
                depart = float(np.linalg.norm(np.asarray(fr.pose.position, dtype=float) - home_pos))
            else:
                depart = -1.0                                   # 两域皆缺：视为未离开 home
            if depart > TOL_DEPART:
                return (form, is_pose, end_ref, build, t_pre), \
                    f"{form} 命中：plan 返 True，末帧离开 home {depart:.3g}（阈 {TOL_DEPART:g}）"
        except Exception:                                       # 该形态 plan/采样抛错：未命中，继续下一形态
            continue
    return None, "五类形态均未命中（无 plan 返 True 且末帧采样离开 home 的形态）"


def _contract_trajectory(inst, arm, rng, configured: bool, named: bool) -> list:
    """trajectory 契约：目标形态探测命中、采样帧有限、到达后保持终点（基准行为化）。

    被检成员由探测命中的目标形态驱动（不按注册名路由）：无任何形态命中时不得静默
    通过——--name 指名或已配置进 yaml 记 FAIL，未配置记 SKIP（本型号不适用）。
    终点保持基准按「目标形态 × 采样帧实际输出域（q/pose 何者非 None）」行为判定：
    有显式目标参考的分支比目标（+5 s 核对）；自保持分支（基准者为采样帧）取保持
    检查点一（+5 s）帧为基准、检查点二（+10 s）帧核对——T_min 拓展迟到时基准不取
    飞行中帧（到达性由其他断言承载，与 test/traj_test.py 同口径）。
    """
    rows = []                                                   # 结果行累积器
    home = np.asarray(arm.home_arm, dtype=float)                # home 位形（探测基准）
    q_goal = rand_within_limits(arm.joint_limits_soft_arm, rng=rng)   # 软限位内随机终点
    battery = _traj_goal_battery(arm, home, q_goal, TRAJ_T_DEMO)    # 五类目标形态探测序列
    logging.disable(logging.WARNING)                            # 压制不适配形态试探触发的保持类告警（预期行为）
    try:
        hit, note = _probe_traj_form(inst, arm, battery, TRAJ_T_DEMO)
    finally:
        logging.disable(logging.NOTSET)                         # 恢复日志级别
    label = "适用目标形态探测（五类按序试探）"                  # 本项检查名
    if hit is None:                                             # 无命中：二分（指名/已配置 FAIL，未配置 SKIP）
        if named or configured:
            rows.append((label, FAIL, note))
        else:
            rows.append((label, SKIP, f"{note}；本型号不适用（未配置于 yaml）"))
        return rows                                             # 后续检查失去前提，提前返回
    form, is_pose, end_ref, _, t_pre = hit                      # 命中项（目标已发布在该实例上）
    rows.append((label, PASS, note))
    n = arm.n_arm                                               # 关节数

    def _frame_ok(f) -> bool:                                   # 帧合规：q 有限（关节输出）或 pose 分量有限（纯末端输出）
        if not isinstance(f, TrajFrame):
            return False
        if f.q is not None:
            return np.asarray(f.q).shape == (n,) and bool(np.all(np.isfinite(np.asarray(f.q, float))))
        if f.pose is None:
            return False
        return (np.asarray(f.pose.position).shape == (3,)
                and np.asarray(f.pose.orientation).shape == (4,)
                and bool(np.all(np.isfinite(np.asarray(f.pose.position, float))))
                and bool(np.all(np.isfinite(np.asarray(f.pose.orientation, float)))))

    try:                                                        # 到达时刻前网格采样
        frames = [inst.sample(t_pre + tau) for tau in np.linspace(0.0, TRAJ_T_DEMO, 10)]   # 10 帧
        ok_smpl = all(_frame_ok(f) for f in frames)
        rows.append(("sample 输出 TrajFrame 且 q (n,) / pose 分量有限", PASS if ok_smpl else FAIL,
                     f"10 帧全部有效（{form} 目标）" if ok_smpl else "存在无效帧（类型/形状/非有限值）"))
    except Exception as exc:                                    # 采样异常记 FAIL
        rows.append(("sample 输出 TrajFrame 且 q (n,) / pose 分量有限", FAIL, repr(exc)))
        return rows                                             # 提前返回
    try:                                                        # 超过到达时刻应保持终点（基准按形态×输出域行为判定）
        fr_end = inst.sample(t_pre + TRAJ_T_DEMO)               # 到达时刻帧（输出域判定用；T 拓展迟到时仍在飞行）
        if is_pose and fr_end.pose is not None:                 # 位姿形态·位姿输出：比目标 pose 位置（+5 s 核对）
            ref, base, pose_domain, t_chk = (np.asarray(end_ref.position, dtype=float),
                                             "目标 pose 位置", True, 5.0)
        elif is_pose:                                           # 位姿形态·关节输出：IK 解自保持——基准取 +5 s 帧
            ref, base, pose_domain, t_chk = (None, "保持检查点 q（IK 解自保持）", False, 10.0)
        elif fr_end.q is not None:                              # 关节形态·关节输出：比目标 q（+5 s 核对）
            ref, base, pose_domain, t_chk = (np.asarray(q_goal, dtype=float), "目标 q", False, 5.0)
        else:                                                   # 关节形态·位姿输出：自保持——基准取 +5 s 帧
            ref, base, pose_domain, t_chk = (None, "保持检查点 pose 位置", True, 10.0)
        if ref is None:                                         # 自保持分支：基准 = 保持检查点一（+5 s）采样帧
            fr_base = inst.sample(t_pre + TRAJ_T_DEMO + 5.0)    # 基准帧（晚于到达 5 s，T 拓展迟到时也已稳定）
            ref = np.asarray(fr_base.pose.position if pose_domain else fr_base.q, dtype=float)
        f_hold = inst.sample(t_pre + TRAJ_T_DEMO + t_chk)       # 保持核对时刻采样（目标分支 +5 s / 自保持 +10 s）
        got = np.asarray(f_hold.pose.position if pose_domain else f_hold.q, dtype=float)
        err_end = float(np.max(np.abs(got - ref)))              # 终点保持误差
        rows.append(("到达后保持终点", PASS if err_end <= TOL_TRAJ_END else FAIL,
                     f"基准 {base}，误差 {err_end:.3g}（限 {TOL_TRAJ_END:g}）"))
    except Exception as exc:                                    # 终点采样异常记 FAIL
        rows.append(("到达后保持终点", FAIL, repr(exc)))
    return rows


def _finite_cmd(cmd) -> bool:
    """探针记录的一条下发是否全部有限（MIT 记录为五元组，位置/速度为数组；None 项跳过）。"""
    parts = cmd if isinstance(cmd, tuple) else (cmd,)            # 统一为元组
    return all(p is None or bool(np.all(np.isfinite(np.asarray(p, float)))) for p in parts)


def _probe_ctrl_fixture(arm, q_goal, T: float):
    """闭环参考轨迹 fixture 行为探测：trajectory REGISTRY 按字典序取首个行为达标成员的类。

    达标 = 缺省无参构造成功、单帧关节目标 plan 返 True、轨迹中点与末时刻采样帧 q/dq
    非 None、末目标时刻 q 到达 q_goal（阈 TOL_FIX_ARRIVE）；无名字面量——命中者由行为
    决定，新注册规划器自动纳入候选（口径同 test/ctrl_test.py 的 probe_traj_fixture）。

    :param arm: 离线 `joyArm(model)` 对象（探针取关节数与规划起点）。
    :param q_goal: 探测目标 q（rad，软限位内）。
    :param T: 探测轨迹时长（s）。
    :return: 命中成员的类；无一命中时 None（闭环记 SKIP）。
    """
    registry = domain_registry("trajectory")                    # 轨迹域注册表（探测源）
    logging.disable(logging.WARNING)                            # 压制不合格成员试探的保持类告警
    try:
        for nm in sorted(registry):                             # 字典序探测：顺序确定、结果可复现
            try:
                planner = registry[nm]()                        # 缺省无参构造（须带参在此失败自然跳过）
                probe = ProbeArm(arm)                           # 探测用探针（规划器读起点，不推进）
                t_goal = time.time() + T                        # 目标到达时刻（绝对时间）
                if planner.plan(probe, TrajFrame(time=t_goal, q=q_goal,
                                                dq=np.zeros(arm.n_arm))) is not True:
                    continue                                    # plan 未成功
                mid = planner.sample(t_goal - 0.5 * T)          # 轨迹中点帧
                end = planner.sample(t_goal)                    # 末目标时刻帧
                if any(getattr(fr, k) is None for fr in (mid, end) for k in ("q", "dq")):
                    continue                                    # 采样帧主参考量缺失（q/dq 任一 None）
                if float(np.max(np.abs(np.asarray(end.q, dtype=float) - q_goal))) > TOL_FIX_ARRIVE:
                    continue                                    # 末时刻未到达（保持恒定段等）
                return registry[nm]                             # 命中：作闭环参考 fixture 类
            except Exception:
                continue                                        # 构造/plan/采样异常：换下一成员
    finally:
        logging.disable(logging.NOTSET)                         # 恢复日志级别
    return None                                                 # 无一命中


def _contract_control(inst, arm, rng) -> list:
    """control 契约：MODE 合法、每拍恰一次对应模式下发、NaN 输入不发非有限指令、一阶闭环收敛（MIT SKIP）。"""
    rows = []                                                   # 结果行累积器
    mode = getattr(type(inst), "MODE", None)                    # 类属性 MODE
    ok_mode = isinstance(mode, ControlMode)                     # 必须是 ControlMode 枚举
    rows.append(("MODE 是 ControlMode 枚举", PASS if ok_mode else FAIL, f"MODE = {mode}"))
    probe = ProbeArm(arm)                                       # 探针 arm（记录三类下发）
    send_of = {ControlMode.MIT: probe.cmds_mit,                 # 本模式对应的记录列表
               ControlMode.POSITION: probe.cmds_pos, ControlMode.VELOCITY: probe.cmds_vel}
    try:                                                        # 合法目标单步契约
        ret = inst.step(probe, TrajFrame(q=probe.home_arm.copy()), probe.get_state_arm())
        ok_bool = isinstance(ret, (bool, np.bool_))             # 返回须为布尔
        n_own = len(send_of[mode]) if ok_mode else -1           # 本模式下发次数
        n_other = sum(len(v) for k, v in send_of.items() if ok_mode and k is not mode)   # 其他模式次数
        ok_step = ok_bool and ((bool(ret) and n_own == 1 and n_other == 0)
                               or (not bool(ret) and n_own + n_other == 0))   # 发一次且仅本模式，或明确拒发
        rows.append(("合法目标：恰一次本模式下发（或明确拒发）", PASS if ok_step else FAIL,
                     f"返回 {ret!r}；本模式 {n_own} 次 / 其他模式 {n_other} 次"))
    except NotImplementedError as exc:                          # 未实现桩在第三级暴露
        rows.append(("合法目标：恰一次本模式下发（或明确拒发）", FAIL, f"功能缺失：{exc}"))
        return rows                                             # 提前返回
    except ValueError as exc:                                   # 抛 ValueError 且零下发 = 明确拒发（同 NaN 用例口径）
        n_total = sum(len(v) for v in send_of.values())         # 三通道累计下发条数（拒发须为零）
        ok_refuse = n_total == 0                                # 抛错前不得有下发
        rows.append(("合法目标：恰一次本模式下发（或明确拒发）", PASS if ok_refuse else FAIL,
                     "ValueError 拒发且零下发（契约允许）" if ok_refuse
                     else f"ValueError 但已下发 {n_total} 条：{exc!r}"))
    except Exception as exc:                                    # 其他异常按 FAIL 记
        rows.append(("合法目标：恰一次本模式下发（或明确拒发）", FAIL, repr(exc)))
    n = arm.n_arm                                               # 关节数
    nan = np.full(n, np.nan)                                    # 非有限注入向量
    n_before = {k: len(v) for k, v in send_of.items()}          # 注入前各模式下发计数
    try:                                                        # 安全契约：目标与状态全 NaN 时不得发出非有限指令
        inst.step(probe, TrajFrame(q=nan.copy(), dq=nan.copy(), ddq=nan.copy(), tau=nan.copy()),
                  JointState(q=nan.copy(), dq=nan.copy(), tau=nan.copy()))
        new = [c for k, v in send_of.items() for c in v[n_before[k]:]]   # 注入后新增的下发
        ok_nan = all(_finite_cmd(c) for c in new)               # 新增指令（若有）须全部有限
        rows.append(("NaN 输入不下发非有限指令", PASS if ok_nan else FAIL,
                     f"新增下发 {len(new)} 次，均有限" if ok_nan else "下发了含 NaN/inf 的指令（电机安全隐患）"))
    except (ValueError, RuntimeError):                          # 明确抛错拒发 = 符合契约
        rows.append(("NaN 输入不下发非有限指令", PASS, "抛错拒发（契约允许）"))
    except Exception as exc:                                    # 其他异常记 FAIL
        rows.append(("NaN 输入不下发非有限指令", FAIL, repr(exc)))
    if mode is ControlMode.MIT:                                 # MIT 闭环依赖动力学，离线不判
        rows.append(("一阶闭环收敛到目标", SKIP, "MIT 模式离线一阶模型无法判定，请真机/仿真验收"))
        return rows                                             # 收尾返回
    probe2 = ProbeArm(arm)                                      # 闭环探针（全新状态）
    goal = rand_within_limits(arm.joint_limits_soft_arm, rng=rng)   # 软限位内随机终点
    fixture = _probe_ctrl_fixture(arm, goal, TRAJ_T_DEMO)       # 参考轨迹 fixture（行为探测，无名字面量）
    if fixture is None:                                         # 无可用 fixture：闭环无法离线判定
        rows.append(("一阶闭环收敛到目标", SKIP,
                     "无可用参考轨迹 fixture（trajectory 域行为探测无命中），闭环检查不适用"))
        return rows                                             # 收尾返回
    planner = fixture()                                         # fixture 新建实例（每序列独立）
    t0 = time.time()                                            # 闭环起点时刻
    try:                                                        # 规划 + 闭环步进（目标帧形态同探测口径）
        planner.plan(probe2, TrajFrame(time=t0 + TRAJ_T_DEMO, q=goal, dq=np.zeros(arm.n_arm)))
        dt = 1.0 / probe2.ctrl_hz                               # 拍长
        for k in range(N_CTRL_TICK):                            # 50 拍闭环
            frame = planner.sample(t0 + k * dt)                 # 期望帧
            inst.step(probe2, frame, probe2.get_state_arm())    # 单步控制
        err = float(np.max(np.abs(probe2.get_state_arm().q - goal)))    # 终点误差
        rows.append(("一阶闭环收敛到目标", PASS if err < TOL_CTRL_ARRIVE else FAIL,
                     f"终点误差 {err:.3g} rad（限 {TOL_CTRL_ARRIVE:g}）"))
    except Exception as exc:                                    # 闭环异常记 FAIL
        rows.append(("一阶闭环收敛到目标", FAIL, repr(exc)))
    return rows


def check_contract(domain: str, name: str, arm, specs: dict, named: bool = False) -> list:
    """第三级检查入口：按域取样本并执行契约判定。

    构造失败二分（sweep 模式）：已配置进型号 yaml = FAIL；未配置 = SKIP（本型号不适用，
    原因注明）；--name 指名模式一律 FAIL（门控被检新算法，不得静默跳过）。

    :param domain: 域名。
    :param name: 注册名。
    :param arm: 离线 `joyArm(model)` 对象。
    :param specs: `yaml_specs()` 返回的域规格表（构造参数口径同第二级）。
    :param named: 是否为 --name 指名模式（True 时构造失败一律 FAIL）。
    :return: 结果行列表。
    """
    configured = name in dict(specs.get(DOMAINS[domain][3], []))   # 是否配置进型号 yaml（二分判据）
    try:
        inst, _ = build_instance(domain, name, specs)           # 与第二级同口径构造
    except Exception as exc:                                    # 构造失败：二分记 FAIL/SKIP
        if named or configured:
            return [("构造被检实例", FAIL, repr(exc))]
        return [("构造被检实例", SKIP, f"本型号不适用（未配置于 yaml，缺省构造失败）：{exc!r}")]
    rng = np.random.default_rng(SEED_Q)                         # 固定种子（可复现）
    frame = arm.get_config()["joyarm"]["frame_end"]             # 末端帧名
    q_samples = rand_within_limits(arm.joint_limits_soft_arm, size=N_SAMPLE, rng=rng)   # 随机关节角
    if domain == "fkine":                                       # 正运动学契约
        peers = _fkine_peers(name, arm, specs, q_samples, frame)    # 其余探测通过成员（动态参考）
        return _contract_fkine(inst, arm, peers, q_samples, frame)
    if domain == "ikine":                                       # 逆运动学契约
        q_targets = rand_within_limits(arm.joint_limits_soft_arm, size=N_IK, rng=rng)    # 可达目标
        return _contract_ikine(inst, arm, q_targets, frame,
                               arm.home_arm, arm.joint_limits_hard_arm)
    if domain == "jacobian":                                    # 雅可比契约
        return _contract_jacobian(inst, arm, q_samples, frame)
    if domain == "dynamics":                                    # 动力学契约
        q = q_samples[0]                                        # 单位形样本
        dq, ddq = rng.uniform(-1.0, 1.0, arm.n_arm), rng.uniform(-1.0, 1.0, arm.n_arm)   # 速度/加速度
        return _contract_dynamics(inst, arm, q, dq, ddq)
    if domain == "trajectory":                                  # 轨迹契约
        return _contract_trajectory(inst, arm, rng, configured, named)
    return _contract_control(inst, arm, rng)                    # 控制契约


# ============================================================
# 第四级：整机接入（yaml 已配置时）
# ============================================================
def check_integration(domain: str, name: str, arm, specs: dict) -> list:
    """第四级检查：算法配置进型号 yaml 时核对装配链路与门面冒烟。

    冒烟按域分发：fkine/ikine/jacobian/dynamics 调数学门面；trajectory 走
    `set_target_trajframe` 发布单帧目标 + 激活规划器 plan/sample（`_smoke_trajectory`）；
    control 查 MODE 对应下发通道（`_smoke_control`）。检查前记录本域原激活项、
    结束后恢复——同一 arm 贯穿全部域检查，激活态残留会影响后续域经门面取参考。

    :param domain: 域名。
    :param name: 注册名。
    :param arm: 离线 `joyArm(model)` 对象。
    :param specs: `yaml_specs()` 返回的域规格表。
    :return: 结果行列表。
    """
    _, _, _, yaml_key, short = DOMAINS[domain]                 # 域元数据
    if name not in dict(specs.get(yaml_key, [])):              # 未配置进 yaml → SKIP 并给接入提示
        pacing = {"trajectory": ", plan_hz: 10.0", "control": ", ctrl_hz: 100.0"}.get(domain, "")   # 起搏键仅 traj/ctrl
        hint = f"在 robotics.{yaml_key} 列表加 {{name: {name}{pacing}}} 后复测"
        return [(f"整机接入（robotics.{yaml_key} 已配置）", SKIP, f"未配置；{hint}")]
    rows = [(f"整机接入（robotics.{yaml_key} 已配置）", PASS, "进入装配链路核对")]
    getters, setters = f"get_{short}_solvers", f"set_{short}_solver"    # 域三件套方法名
    loaded = getattr(arm, getters)()                           # 已加载成员名列表
    rows.append((f"{getters}() 含『{name}』", PASS if name in loaded else FAIL, f"已加载：{loaded}"))
    prev_active = getattr(arm, f"get_activated_{short}_solver")()   # 原激活项（结束后恢复，防残留影响后续域）
    ok_set = getattr(arm, setters)(name) is True               # 热切换激活
    if not ok_set and domain == "trajectory" and arm.is_connected_arm is not True:
        # traj 域切换须试规划成功；离线取不到实时状态时按规划失败处理 → 留待真机/仿真验收
        rows.append((f"{setters}('{name}') → True", SKIP, "切换未生效（离线取不到实时状态，试规划失败）——真机/仿真验收"))
    else:
        rows.append((f"{setters}('{name}') → True", PASS if ok_set else FAIL, "已激活" if ok_set else "切换失败（warn 并保持原激活）"))
    try:                                                        # 冒烟主体（激活项在 finally 恢复）
        rng = np.random.default_rng(SEED_Q)                    # 冒烟采样（固定种子）
        q = rand_within_limits(arm.joint_limits_soft_arm, rng=rng)   # 随机关节角
        frame = arm.get_config()["joyarm"]["frame_end"]        # 末端帧名
        if domain == "trajectory":                              # traj 无单发数学门面：走目标通道 + plan/sample
            return rows + _smoke_trajectory(name, arm, specs, q)
        if domain == "control":                                 # ctrl 无单发数学门面：查 MODE 对应下发通道
            return rows + _smoke_control(name, arm)
        try:                                                    # 数学门面冒烟（四个求解器域）
            if domain == "fkine":
                arm.solve_fkine(q, frame)                       # 正解冒烟
            elif domain == "ikine":
                arm.solve_ikine(arm.solve_fkine(q, frame), frame, q0=arm.home_arm)   # 逆解冒烟
            elif domain == "jacobian":
                arm.get_jac(q, frame)                           # 雅可比冒烟
            elif domain == "dynamics":
                arm.solve_idyn(q, np.zeros(arm.n_arm), np.zeros(arm.n_arm))   # 逆动力学冒烟
            rows.append(("门面调用冒烟", PASS, "激活成员经 JoyArm 门面调用成功"))
        except Exception as exc:                                # 门面异常记 FAIL
            rows.append(("门面调用冒烟", FAIL, repr(exc)))
        return rows
    finally:
        getattr(arm, setters)(prev_active)                      # 恢复原激活项（同一 arm 贯穿全部域检查）


def _smoke_trajectory(name: str, arm, specs: dict, q) -> list:
    """第四级 traj 冒烟：`set_target_trajframe` 发布单帧目标 → plan/sample 链路。

    与运行期链路同形：应用线程 `set_target_trajframe` 原子发布，规划线程 `plan(arm, 目标)` 消费，
    控制线程 `sample(t)` 取帧。激活对象无公开取用口，plan/sample 以 yaml 同参构造的同名注册实例
    对真离线 arm 驱动；离线取不到实时状态时基类按规划失败处理（不发布、返 False）；plan 未成功且离线未连接时
    记 SKIP（与 control 的 MIT 闭环同口径，真机/仿真验收），通道往返仍如实判定。

    :param name: 注册名（已由调用方激活）。
    :param arm: 离线 `joyArm(model)` 对象。
    :param specs: `yaml_specs()` 返回的域规格表（同参构造用）。
    :param q: `(n,)` 软限位内的目标关节角，rad。
    :return: 结果行列表（单行）。
    """
    label = "目标通道 → plan/sample 冒烟"                       # 本项检查名
    try:
        arm.set_target_trajframe(TrajFrame(time=time.time() + TRAJ_T_DEMO, q=q))   # 发布单帧目标
        tgt = arm.get_target_trajframe()                        # 读回（深拷贝往返应无损）
        ok_chan = isinstance(tgt, TrajFrame) and np.array_equal(np.asarray(tgt.q, float), q)   # 通道往返
        if not ok_chan:                                         # 通道失真：后序链路失去前提
            return [(label, FAIL, "目标通道往返失真（set_target_trajframe / get_target_trajframe 不一致）")]
        planner, _ = build_instance("trajectory", name, specs)  # 激活成员同参实例（激活对象无公开取用口）
        try:
            ok_plan = bool(planner.plan(arm, [tgt]))            # plan 链路（真离线整机作 arm）
            plan_ev = "plan 成功"
        except Exception as exc:                                # plan 抛错：按未成功计，异常消息折入证据
            ok_plan = False
            msg = " ".join(str(exc).split())                    # 折叠空白压成单行
            plan_ev = f"plan 拒绝：{msg[:60]}{'……' if len(msg) > 60 else ''}"
        if not ok_plan:
            if arm.is_connected_arm is not True:                # 离线未连接：规划未成功留待真机/仿真验收
                return [(label, SKIP, f"目标往返一致；{plan_ev}（离线未连接，真机/仿真验收）")]
            return [(label, FAIL, f"目标往返一致；{plan_ev}")]
        ok_act = arm.set_traj_solver(name) is True              # 激活规划器按已发布目标试规划（同规划线程调用形态）
        frame = planner.sample(time.time())                     # sample 链路：当前时刻一帧

        def _frame_ok(f) -> bool:                               # 帧合规：q 有限（关节输出）或 pose 分量有限（纯末端输出）
            if not isinstance(f, TrajFrame):
                return False
            if f.q is not None:
                return np.asarray(f.q).shape == (arm.n_arm,) \
                    and bool(np.all(np.isfinite(np.asarray(f.q, float))))
            if f.pose is None:
                return False
            return (np.asarray(f.pose.position).shape == (3,)
                    and np.asarray(f.pose.orientation).shape == (4,)
                    and bool(np.all(np.isfinite(np.asarray(f.pose.position, float))))
                    and bool(np.all(np.isfinite(np.asarray(f.pose.orientation, float)))))

        ok_smpl = _frame_ok(frame)                              # 帧类型/形状/有限
        return [(label, PASS if (ok_act and ok_smpl) else FAIL,
                 f"目标往返一致 / 激活规划器试规划{'成功' if ok_act else '失败'} / "
                 f"sample 帧{'有效（q (n,) / pose 分量有限）' if ok_smpl else '无效'}")]
    except Exception as exc:                                    # 链路任一环异常记 FAIL
        return [(label, FAIL, repr(exc))]
    finally:
        arm.set_target_trajframe(None)                          # 清空目标通道，还原离线 arm


def _smoke_control(name: str, arm) -> list:
    """第四级 ctrl 冒烟：控制器 MODE 须对应 arm 上存在的下发通道（只核对语义，不实际下发）。

    运行期控制线程每拍调 `step`，控制器经与 `MODE` 对应的 `arm.send_*_arm` 下发；
    离线 arm 未连接，实发会被后端连接门禁拒绝，故此处只核对「MODE → 通道」映射与通道可调用。

    :param name: 注册名（已由调用方激活）。
    :param arm: 离线 `joyArm(model)` 对象。
    :return: 结果行列表（单行）。
    """
    label = "MODE 对应下发通道冒烟"                             # 本项检查名
    mode = getattr(domain_registry("control")[name], "MODE", None)   # 控制器类属性 MODE
    channel = {ControlMode.MIT: "send_mit_arm", ControlMode.POSITION: "send_position_arm",
               ControlMode.VELOCITY: "send_velocity_arm"}.get(mode)  # MODE → 下发通道名（非枚举得 None）
    if channel is None:                                         # MODE 不在三态内：无通道可对应
        return [(label, FAIL, f"MODE = {mode} 无对应下发通道（须为 ControlMode 三态之一）")]
    ok = callable(getattr(arm, channel, None))                  # 通道在 arm 上存在且可调用
    return [(label, PASS if ok else FAIL,
             f"MODE = {mode} → arm.{channel}" + ("" if ok else " 不存在或不可调用"))]


# ============================================================
# 模板自检（assets/ 六域子类模板）
# ============================================================
def check_templates() -> list:
    """自检本 skill assets/ 六个模板：可加载、可实例化、抽象桩全且消息格式正确。"""
    rows = []                                                   # 结果行累积器
    for domain, (base_name, _, base_stem, _, _) in DOMAINS.items():   # 逐域模板
        label = f"模板 {base_stem}_template.py"
        path = ASSETS_DIR / f"{base_stem}_template.py"         # 模板路径
        base_cls = domain_base(domain)                          # 域基类
        if not path.is_file():                                  # 模板缺失记 FAIL
            rows.append((label, FAIL, f"未找到：{path}"))
            continue                                            # 下一域
        try:                                                    # 按路径加载（绝对导入 joyarm_core）
            spec = importlib.util.spec_from_file_location(f"{base_stem}_template_under_check", path)
            mod = importlib.util.module_from_spec(spec)         # 建模块对象（不注册 sys.modules）
            spec.loader.exec_module(mod)                        # 执行模块体
            tpl = getattr(mod, f"Template{base_name}")          # 取模板类
        except Exception as exc:                                # 加载失败记 FAIL
            rows.append((label, FAIL, f"加载失败：{exc!r}"))
            continue                                            # 下一域
        if len(tpl.__abstractmethods__) != 0:                   # 桩不全则无法实例化
            rows.append((label, FAIL, f"抽象方法桩缺 {len(tpl.__abstractmethods__)} 个"))
            continue                                            # 下一域
        try:
            t = tpl()                                           # 缺省构造实例化
        except Exception as exc:                                # 构造失败记 FAIL
            rows.append((label, FAIL, f"实例化失败：{exc!r}"))
            continue                                            # 下一域
        bad = []                                                # 消息格式不符的桩
        for meth in sorted(base_cls.__abstractmethods__):       # 逐抽象桩单独调用
            sig = inspect.signature(getattr(t, meth))           # 绑定方法签名（不含 self）
            n_pos = sum(1 for p in sig.parameters.values()      # 无缺省的位置参数个数
                        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty)
            prefix = f"{base_stem}_<new>.py - <New>{base_name}.{meth}：功能缺失"   # 约定消息前缀
            try:
                getattr(t, meth)(*(None,) * n_pos)              # 全 None 入参直调（桩应立即上抛）
                bad.append(f"{meth} 未抛 NotImplementedError")
            except NotImplementedError as exc:                  # 预期：按约定格式上抛
                if not str(exc).startswith(prefix):             # 前缀不符 = 约定被破坏
                    bad.append(f"{meth} 消息前缀异常：{exc}")
            except Exception as exc:                            # 其他异常 = 桩行为偏离
                bad.append(f"{meth} 调用异常：{exc!r}")
        n_stub = len(base_cls.__abstractmethods__)              # 桩总数
        rows.append((label, PASS if not bad else FAIL,
                     f"{n_stub} 个桩齐全且消息格式正确" if not bad else "；".join(bad)))
    return rows                                                 # 返回全部模板结果行


# ============================================================
# 入口：参数解析 → 检查编排 → 表格输出 → 总结
# ============================================================
def check_solver(domain: str, name: str, arm, specs: dict, show_title: bool = True,
                 named: bool = False) -> list:
    """对单个算法执行第一~四级检查并打印（供 main 与外部复用）。

    :param domain: 域名。
    :param name: 注册名。
    :param arm: 离线 `joyArm(model)` 对象。
    :param specs: `yaml_specs()` 返回的域规格表。
    :param show_title: 是否打印算法标题行。
    :param named: 是否为 --name 指名模式（True 时构造失败/探测无命中一律 FAIL，不静默跳过）。
    :return: 全部结果行。
    """
    if show_title:                                              # 算法小节标题
        print(f"── {domain} / {name} ──")
    all_rows = []                                               # 四级全部结果行
    for title, fn in (("第一级：注册与命名", lambda: check_static(domain, name)),
                      ("第二级：构造", lambda: check_construct(domain, name, specs, named)),
                      ("第三级：契约与数值", lambda: check_contract(domain, name, arm, specs, named)),
                      ("第四级：整机接入", lambda: check_integration(domain, name, arm, specs))):
        rows = fn()                                             # 执行本级检查
        print(title)                                            # 级标题
        print_rows(rows)                                        # 打印本级表格
        all_rows += rows                                        # 汇总
    return all_rows                                             # 返回汇总行


def main() -> None:
    """脚本入口：解析参数 → 逐算法四级检查 → 模板自检 → 总结与退出码。"""
    parser = argparse.ArgumentParser(                           # 命令行参数定义（中文帮助）
        description="robotics 六域算法离线自检（joyarm-robotics-creator）：注册命名链 / 构造 / 契约数值 / 整机接入四级检查")
    parser.add_argument("--model", default="rebot_arm_b601_dm", metavar="型号",   # --model 参数
                        help="型号名（config/<型号>.yaml）；缺省 rebot_arm_b601_dm")
    parser.add_argument("--domain", choices=sorted(DOMAINS), metavar="域",        # --domain 参数
                        help="只检查该域（fkine/ikine/jacobian/dynamics/trajectory/control）")
    parser.add_argument("--name", metavar="注册名",             # --name 参数
                        help="只检查该注册名（须与 --domain 同用）")
    args = parser.parse_args()                                  # 解析命令行参数
    sys.stdout.reconfigure(line_buffering=True)                 # 行缓冲：管道输出时与库告警按时序交错
    if args.name and not args.domain:                           # --name 依赖 --domain
        parser.error("--name 须与 --domain 同用（如 --domain fkine --name <注册名>）")
    domains = [args.domain] if args.domain else list(DOMAINS)   # 待查域列表
    cfg_path = CONFIG_DIR / f"{args.model}.yaml"                # 型号 yaml 路径
    if not cfg_path.is_file():                                  # 型号无配置：用法错误，退出码 2
        models = ", ".join(sorted(p.stem for p in CONFIG_DIR.glob("*.yaml")))
        print(f"错误：型号『{args.model}』无配置文件 {cfg_path}；可用型号：{models}")
        sys.exit(2)
    specs = yaml_specs(args.model)                              # 型号 yaml robotics 规格
    for d in domains:                                           # 参数与注册表一致性预检
        if args.name and args.name not in domain_registry(d):
            print(f"错误：注册名『{args.name}』不在 {d} REGISTRY；可用：{', '.join(sorted(domain_registry(d)))}")
            sys.exit(2)                                         # 用法错误退出码 2
    scope = (f"{args.domain} / {args.name}" if args.name       # 检查范围文案
             else f"域 {args.domain}" if args.domain else "全部已注册算法 + 模板")
    print("=" * 78)                                             # 大节：脚本标题
    print(f"robotics 六域算法离线自检（joyarm-robotics-creator）    型号：{args.model}")   # 标题行 1
    print(f"检查范围：{scope}    （离线脚本，无需硬件）")       # 标题行 2
    print("=" * 78)                                             # 大节：标题下边框
    from joyarm_core import joyArm                              # 离线整机（仅装配数字模型与算法，不触硬件）
    with joyArm(args.model) as arm:                             # with 收尾幂等关闭
        summary = {d: [0, 0, 0] for d in domains}               # 逐域 [PASS, FAIL, SKIP] 计数
        for d in domains:                                       # 逐域
            print(f"\n◇ {d} 域")
            names = [args.name] if args.name else sorted(domain_registry(d))    # 待查注册名
            for i, nm in enumerate(names):                      # 逐算法
                if i:                                           # 算法间空行分隔
                    print()
                rows = check_solver(d, nm, arm, specs, named=bool(args.name))   # 四级检查并打印
                for _, r, _ in rows:                            # 逐域计数
                    summary[d][{PASS: 0, FAIL: 1, SKIP: 2}[r]] += 1
        if not args.name and not args.domain:                   # 全域模式追加模板自检
            print("\n◇ 模板自检（assets/ 六域子类模板）")
            tpl_rows = check_templates()                        # 模板检查
            print_rows(tpl_rows)                                # 打印模板表
            summary.setdefault("templates", [0, 0, 0])          # 模板计数行
            for _, r, _ in tpl_rows:
                summary["templates"][{PASS: 0, FAIL: 1, SKIP: 2}[r]] += 1
        logging.disable(logging.WARNING)                        # 离线 arm 收尾的「未连接」告警属预期，静默
    logging.disable(logging.NOTSET)                             # 恢复日志
    n_fail = sum(v[1] for v in summary.values())                # 全部 FAIL 计数
    print("\n" + "=" * 78)                                      # 大节：总结
    print("总结")
    print("-" * 78)                                             # 小节分隔线
    for d, (p, f, s) in summary.items():                        # 逐域统计行
        print(f"{d:<12} {p} PASS / {f} FAIL / {s} SKIP")
    if n_fail == 0:                                             # 全 PASS/SKIP 即通过
        print("结论：全部通过——六域算法与模板的注册命名、构造、契约数值、整机接入自检均正常")
        sys.exit(0)                                             # 退出码 0（供脚本/门控判定）
    print(f"结论：FAIL——共 {n_fail} 项未通过，请按上表证据列逐项排查修复后复测")
    sys.exit(1)                                                 # 任一 FAIL 退出码 1


if __name__ == "__main__":                                      # 直接运行入口（被导入时不执行）
    main()
