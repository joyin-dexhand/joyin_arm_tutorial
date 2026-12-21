"""Backend 子类接入测试。

默认打开可交互 GUI，`--headless` 使用 Agent CLI。两种形态共用同一套测试逻辑。
GUI 提供参数输入、测试启动、确认按钮和终端输出窗口，供人工使用。
CLI 直接在终端输入和输出，适合 Agent 调用。

接入与复测规则见 .agents/skills/joyarm-arm-creator/references/backend.md。`--sub` 填后端注册名。

在仓库根目录切换到代码库
    cd joyarm_code

创建环境并安装项目指定的 Python 和依赖
    uv sync

CLI 列出测试项或运行离线检查
    uv run python test/backend_test.py --headless --list
    uv run python test/backend_test.py --headless --sub backend_rebot_arm_b601_dm --step offline

GUI 直接运行脚本，填写后端注册名和测试组
    uv run python test/backend_test.py

默认由现场人员在交互终端执行真机项目。只有用户明确要求 Agent 代为连接或读取，并且现场人员确认设备、支撑、急停、工作区安全，以及允许设置默认模式、可能写增益和断开时失能后，Agent 才可执行
    uv run python test/backend_test.py --headless --sub backend_rebot_arm_b601_dm --step connect,read --confirm-connection

控制、运动和清错仅由现场人员在交互终端逐项确认。运动发送前再次确认，设零仅可单独选择 38 并逐组二次确认。
PASS 表示已测行为符合预期，SKIP 表示未验证。任何 FAIL 返回 1，命令或配置问题返回 2，其余返回 0。
"""
from __future__ import annotations

import argparse
import copy
import enum
import importlib.util
import logging
import sys
import time
from pathlib import Path

# 未安装 joyarm_core 时兜底（本脚本可直接 python 运行）
ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / ".agents/skills/joyarm-arm-creator/assets/backend_template.py"
CONFIG_DIR = ROOT / "joyarm_core/config"
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from joyarm_core.backend import REGISTRY, Backend
from joyarm_core.utils.types import ControlMode

# ---------------- 安全常量（真机测试的小幅参数，子型中立） ----------------
POS_AMP = 0.025       # 位置测试目标偏移 rad
VEL_TEST = 0.1        # 速度测试目标 rad/s
VEL_DUR = 0.5         # 速度测试持续时间 s
SAFE_KP = 5.0         # MIT 原位保持用保守位置增益
SAFE_KD = 0.5         # MIT 原位保持用保守速度阻尼
SAFE_VLIM = 0.5       # 位置测试限速 rad/s
SAFE_FLIM = 0.5       # 位置测试归一化力矩电流上限（0~1）
LIMIT_MARGIN = 0.01   # 目标距硬限位的安全余量 rad
SETTLE = 0.5          # 发送后观测等待 s
WATCH_TICKS = 10      # item 21 实时刷新监视拍数（无 CLI 参数）
SAMPLE_IV = 0.17      # item 21 采样间隔 s：与常见承诺周期（10/20/50Hz）均非整数倍，防采样相位锁定（整倍会恒显同一帧龄读数，掩盖真实锯齿）
ZERO_TOL = 0.05       # item 38 设零后回读关节位置归零容差 rad

# 子类未实现内核的桩消息标记（backend_template.py 桩约定；基类转 warn 后保留原文）
CAP_MISSING = "功能缺失"
CAP_MISSING2 = "未实现"

# 基类 warn 消息文本标记（注意：须按消息内容匹配，且须选取在消息中唯一的子串——如"存在空值"
# 同时出现在发送空值门禁与状态数据异常两种消息里，须用发送门禁独有的尾部"，本次不发送"区分，
# 防刷新线程的并发 warn 误判）
GATE_CONN = "未连接或状态未知"      # 连接门禁（_require_connected 唯一）
GATE_MODE = "≠ 所需"                # 模式门禁（_require_mode 唯一）
GATE_TYPE = "非 ControlMode 枚举"   # set_mode 类型门禁（唯一）
KERN_EXC = "内核异常"               # 子类内核异常（基类 _call 唯一）
EMPTY_VAL = "，本次不发送"          # 发送前空值检查（_require_present 唯一尾部）
DIM_SEND = "指令维度"               # 发送维度校验（唯一）

ALL_MODES = (ControlMode.MIT, ControlMode.POSITION, ControlMode.VELOCITY)


# ---------------- 日志捕获（joyarm_core 全包，含各子类 logger） ----------------
class _Cap(logging.Handler):
    """收集 joyarm_core 包内全部日志消息，供测试证据与能力缺失判定。"""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.msgs: list[str] = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


_cap = _Cap()
_pkg_logger = logging.getLogger("joyarm_core")


def _mark() -> int:
    """记录当前日志水位（调用前打点，调用后取增量）。"""
    return len(_cap.msgs)


def _since(i0: int) -> list[str]:
    return _cap.msgs[i0:]


def _recent(msgs: list[str], k: int = 2) -> str:
    """最近 k 条日志作为证据摘要。"""
    return " | ".join(msgs[-k:]) if msgs else "无"


class _UsageError(Exception):
    """用法错误（退出码 2）。"""


# ---------------- 会话（进程内复用实例与状态，前置自动补齐） ----------------
class Session:
    """持有子类、cfg 与会话实例；离线项经 fresh() 另建全新实例，用毕 close。"""

    def __init__(self, cls: type, cfg: dict, args: argparse.Namespace, cfg_path: Path | None):
        self.cls = cls
        self.cfg = cfg
        self.args = args
        self.cfg_path = cfg_path
        self.b: Backend | None = None
        self.preview: dict[str, np.ndarray] = {}  # 人工确认的本次目标，发送前核对实测位置

    def backend(self) -> Backend:
        if self.b is None:
            self.b = self.cls(copy.deepcopy(self.cfg))
        return self.b

    def fresh(self) -> Backend:
        """全新未连接实例（离线构造类测试用），用毕由调用方 close。"""
        return self.cls(copy.deepcopy(self.cfg))


# ---------------- 通用小工具 ----------------
def _n_family_cfg(cfg: dict, fam: str) -> int:
    return len(((cfg.get(fam) or {}).get("joints")) or [])


def _cfg_default_mode(b: Backend, fam: str) -> ControlMode:
    """按基类同规则解析 cfg 默认模式（缺省/非法回退 MIT）。"""
    raw = (b.cfg.get(fam) or {}).get("default_mode")
    if raw is None:
        return ControlMode.MIT
    try:
        return ControlMode(str(raw).lower())
    except ValueError:
        return ControlMode.MIT


def _mode_name(m):
    """模式显示名（None=无回读能力）。"""
    return m.name if isinstance(m, ControlMode) else str(m)


def _safe_target(lim, q: np.ndarray, amp: float) -> np.ndarray:
    """选择剩余行程较大的一侧，裕量不足时保留实测位置。"""
    room_hi, room_lo = lim.q_max - q, q - lim.q_min
    margin = amp + LIMIT_MARGIN
    offset = np.where((room_hi > margin) & (room_hi >= room_lo), amp, np.where(room_lo > margin, -amp, 0.0))
    return q + offset


def _safe_vel_dirs(lim, q: np.ndarray, v: float) -> np.ndarray:
    """速度测试只选能容纳预计行程和 0.1 rad 余量的方向。"""
    room_hi, room_lo = lim.q_max - q, q - lim.q_min
    margin = v * VEL_DUR + 0.1
    return np.where((room_hi > margin) & (room_hi >= room_lo), v, np.where(room_lo > margin, -v, 0.0))


def _current_q(b: Backend, fam: str):
    """原位保持、位置和速度测试在预览和发送前核对反馈及限位。"""
    st = getattr(b, f"get_state_{fam}")()
    if st is None or st.q is None or not 0 <= time.time() - st.t <= 2.0 / b._refresh_hz:
        raise ValueError(f"backend_test.py - 运动测试：{fam} 缺少有效的最新位置反馈")
    if st.error is not None and np.any(~np.isin(st.error, (0, 1))):
        raise ValueError(f"backend_test.py - 运动测试：{fam} 状态码异常 {st.error}")
    q = np.asarray(st.q, dtype=float)
    lim = getattr(b, f"joint_limits_{fam}")
    if (q.shape != (getattr(b, f"n_joints_{fam}"),) or not np.isfinite(q).all() or lim is None
            or not np.isfinite([lim.q_min, lim.q_max]).all() or np.any(q < lim.q_min) or np.any(q > lim.q_max)):
        raise ValueError(f"backend_test.py - 运动测试：{fam} 位置或硬限位异常")
    return q


def _both_fams(s: Session) -> list[str]:
    """非空族列表（cfg 未配置关节的族不参与双族测试）。"""
    return [f for f in ("arm", "end") if _n_family_cfg(s.cfg, f) > 0]


def _aggregate(results: list[tuple[str, str, str]]) -> tuple[str, str]:
    """任一组失败即失败。部分跳过时保留各组的实际判定，避免误报全部通过。"""
    if not results:
        return "SKIP", "arm/end 均为空组"
    verdicts = {v for _, v, _ in results}
    verdict = "FAIL" if "FAIL" in verdicts else "SKIP" if "SKIP" in verdicts else "PASS"
    return verdict, "；".join(f"{fam} {v}：{ev}" for fam, v, ev in results)


def _cap_missing(msgs: list[str]) -> bool:
    return any((CAP_MISSING in m) or (CAP_MISSING2 in m) for m in msgs)


def _classify_send(msgs: list[str]) -> str:
    """发送类测试的三分判定：桩/未实现→SKIP；门禁/内核异常→FAIL；干净→PASS。

    只匹配与发送路径强相关的消息文本（见常量注释）——刷新线程并发的状态类
    warn（读状态失败/数据异常等）不在此列，不会被误判。
    """
    if _cap_missing(msgs):
        return "SKIP"
    bad = (GATE_CONN, GATE_MODE, KERN_EXC, EMPTY_VAL, DIM_SEND, "非数值", "一维序列")
    if any(any(mk in m for mk in bad) for m in msgs):
        return "FAIL"
    return "PASS"


# ---------------- 前置自动补齐与风险确认 ----------------
def _prefill_fams(fam: str) -> tuple:
    return ("arm", "end") if fam == "both" else (fam,)


def _prefill(s: Session, needs: list) -> tuple[str, list[str], str]:
    """按声明顺序补齐缺失前置（已就绪则跳过，不重复连接）。

    只有人工确认的测试项能要求设置模式或使能。
    无前置的项不构造会话实例（纯离线单项不应留下需收尾的硬件对象）。
    返回 (状态, 已执行的补齐动作描述, 原因)，状态：
      "ok"   全部就绪；
      "skip" 所需模式不可用——型号能力缺失（部分型号仅支持部分模式），该项应判 SKIP 非缺陷；
      "fail" 连接/使能等必实现核心前置未达成，该项判 FAIL。
    """
    if not needs:
        return "ok", [], ""
    b = s.backend()
    actions: list[str] = []
    for nd in needs:
        kind = nd[0]
        for fam in _prefill_fams(nd[1]):
            if _n_family_cfg(s.cfg, fam) == 0:
                continue
            if kind == "connected":
                if getattr(b, f"is_connected_{fam}") is True:
                    continue
                getattr(b, f"connect_{fam}")()
                actions.append(f"connect_{fam}")
                ev, ok = _check_connected(b, fam)
                if not ok:
                    return "fail", actions, f"connect_{fam}：{ev}"
            elif kind == "mode":
                mode = nd[2]
                if getattr(b, f"_mode_{fam}") == mode:
                    continue
                i0 = _mark()
                ret = getattr(b, f"set_mode_{fam}")(mode)
                actions.append(f"set_mode_{fam}({mode.name})")
                if ret != 1:
                    status = "skip" if _cap_missing(_since(i0)) else "fail"
                    return status, actions, f"{fam} 无法设置 {mode.name} 模式，见日志"
            elif kind == "enabled":
                if getattr(b, f"is_enabled_{fam}") is True:
                    continue
                if getattr(b, f"is_connected_{fam}") is not True:
                    return "fail", actions, "连接缺失"
                ret = getattr(b, f"enable_{fam}")()
                actions.append(f"enable_{fam}")
                if ret != 1:
                    return "fail", actions, f"enable_{fam} 未成功（使能为必实现核心能力，详见上方 warn）"
    return "ok", actions, ""


def _describe_needs(needs: list) -> str:
    parts = []
    for nd in needs:
        fams = "/".join(_prefill_fams(nd[1]))
        if nd[0] == "connected":
            parts.append(f"已连接（{fams}）")
        elif nd[0] == "enabled":
            parts.append(f"已使能（{fams}）")
        else:
            parts.append(f"{nd[2].name} 模式（{fams}）")
    return "、".join(parts)


# 测试项实现（fn(s) -> (verdict, evidence)，verdict ∈ PASS/FAIL/SKIP）
# ============================================================

# ---------------- 00 组（离线：构造与初值） ----------------
def _it00(s: Session):
    cls = s.cls
    ok = REGISTRY.get(s.args.sub) is cls and issubclass(cls, Backend)
    ev = f"模块 {cls.__module__}，类 {cls.__name__}，继承 Backend={ok}"
    return ("PASS" if ok else "FAIL"), ev


def _it01(s: Session):
    b = s.backend()  # 契约：构造不做任何总线 I/O
    ev = (f"完整 cfg 构造成功（无总线 I/O）：name={b.name!r}，"
          f"arm={b.n_joints_arm} 关节，end={b.n_joints_end} 关节")
    return ("PASS" if b.name == s.args.sub else "FAIL"), ev


def _it02(s: Session):
    b = s.cls({})  # 契约：空 cfg 可构造
    try:
        ok = (b.n_joints_arm == 0 and b.n_joints_end == 0
              and b.joint_limits_arm is None and b.joint_limits_end is None)
        ev = (f"空 cfg 构造成功：n_joints_arm={b.n_joints_arm}，n_joints_end={b.n_joints_end}，"
              f"joint_limits 均为 None={b.joint_limits_arm is None and b.joint_limits_end is None}")
        return ("PASS" if ok else "FAIL"), ev
    finally:
        b.close()


def _it03(s: Session):
    cfg = copy.deepcopy(s.cfg)
    cfg["state_refresh_hz"] = -1.0  # 非法：应回退默认并 warn
    i0 = _mark()
    b = s.cls(cfg)
    try:
        hits = [m for m in _since(i0) if "state_refresh_hz" in m and "沿用默认" in m]
        ev = (f"非正数 state_refresh_hz 构造未崩溃；回退 warn："
              f"{hits[0] if hits else '未捕获（契约要求 warn）'}")
        return ("PASS" if hits else "FAIL"), ev
    finally:
        b.close()


def _it04(s: Session):
    b = s.fresh()
    try:
        fails = []
        for fam in ("arm", "end"):
            if getattr(b, f"n_joints_{fam}") != _n_family_cfg(s.cfg, fam):
                fails.append(f"{fam} 关节数 {getattr(b, f'n_joints_{fam}')} ≠ cfg {_n_family_cfg(s.cfg, fam)}")
            for attr in (f"is_connected_{fam}", f"is_enabled_{fam}"):
                if getattr(b, attr) is not None:
                    fails.append(f"{attr} 初值非 None")
            if hasattr(b, f"mode_{fam}"):
                fails.append(f"mode_{fam} 直读属性应不存在（契约：模式经 get_mode_{fam} 读时刷新）")
            if getattr(b, f"get_mode_{fam}")() is not None:
                fails.append(f"get_mode_{fam}() 未连接初值应 None（跳过 warn 不达总线）")
        exp_name = str(s.cfg.get("name", ""))
        if b.name != exp_name:
            fails.append(f"name={b.name!r} ≠ cfg {exp_name!r}")
        ev = (f"name={b.name!r}，arm={b.n_joints_arm} 关节，end={b.n_joints_end} 关节，"
              f"is_connected*/is_enabled* 初值 None；无 mode_* 直读属性；未连接 get_mode_* 返 None")
        return ("FAIL" if fails else "PASS"), ev + (f"；异常：{fails}" if fails else "")
    finally:
        b.close()


def _it05(s: Session):
    b = s.fresh()
    try:
        fails = []
        for fam in ("arm", "end"):
            joints = (s.cfg.get(fam) or {}).get("joints") or []
            lim = getattr(b, f"joint_limits_{fam}")
            if not joints:
                if lim is not None:
                    fails.append(f"{fam} 空族 joint_limits 应为 None")
                continue
            if lim is None:
                fails.append(f"{fam} joint_limits 为 None（有关节却未解析）")
                continue
            for key, default in (("q_min", -np.inf), ("q_max", np.inf),
                                 ("dq_max", np.inf), ("tau_max", np.inf)):
                exp = np.array([float(j.get(key, default)) for j in joints])
                got = np.asarray(getattr(lim, key), dtype=float)
                if not np.isfinite(exp).all():
                    fails.append(f"{fam}.{key} 缺失或非有限值")
                elif got.shape != exp.shape or not np.allclose(got, exp):
                    fails.append(f"{fam}.{key}: {np.round(got, 3).tolist()} ≠ cfg {np.round(exp, 3).tolist()}")
        ev = "已核对本体和末端各关节的 q_min、q_max、dq_max 和 tau_max"
        return ("FAIL" if fails else "PASS"), ev + (f"；异常：{fails}" if fails else "")
    finally:
        b.close()


def _it06(s: Session):
    b = s.fresh()
    try:
        fails = []
        for fam in ("arm", "end"):
            st = getattr(b, f"joint_state_{fam}")
            n = getattr(b, f"n_joints_{fam}")
            if st.t != 0.0:
                fails.append(f"{fam}.t={st.t} ≠ 0")
            if st.q.shape != (n,):
                fails.append(f"{fam}.q shape={st.q.shape}")
            elif n and not np.isnan(st.q).all():
                fails.append(f"{fam}.q 初值非 NaN")
            if n and not np.all(np.asarray(st.error) == -1):
                fails.append(f"{fam}.error 初值非 -1")
        ev = "joint_state 初值：t=0、q=NaN、error=-1（未读取约定）"
        return ("FAIL" if fails else "PASS"), ev + (f"；异常：{fails}" if fails else "")
    finally:
        b.close()


# 只调用模板桩。测试真实子类时，不能用这些示例入参直接调用其硬件内核。
_KERNEL_ARGS = {
    "_connect": ("/dev/null", "demo"), "_disconnect": (),
    "_enable_joint": (0,), "_disable_joint": (0,),
    "_read_joint_param": (0, "pos_kp"), "_write_joint_param": (0, "pos_kp", 1.0),
    "_read_joint_mode": (0,), "_set_joint_mode": (0, ControlMode.MIT),
    "_read_joint_state": (0,), "_set_joint_zero": (0,), "_clear_joint_error": (0,),
    "_send_joint_mit": (0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "_send_joint_position": (0, 0.0, 0.0, 0.0), "_send_joint_velocity": (0, 0.0),
}


def _it07(s: Session):
    """独立加载 skill 模板，核对基类方法集合、初值及每个桩的异常格式。"""
    samples = {f"{name}_{fam}": args for name, args in _KERNEL_ARGS.items() for fam in ("arm", "end")}
    samples["_send_action_end"] = ("open",)
    diff = samples.keys() ^ Backend.__abstractmethods__
    if diff:
        return "FAIL", f"测试项与基类抽象方法不一致：{sorted(diff)}"
    spec = importlib.util.spec_from_file_location("backend_template", TEMPLATE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    template = module.BackendTemplate
    if not issubclass(template, Backend) or template.__abstractmethods__:
        return "FAIL", "模板须继承 Backend 并定义全部抽象方法"
    b = template({})
    failures = []
    try:
        if b.n_joints_arm or b.n_joints_end or b.is_connected_arm is not None or b.is_enabled_end is not None:
            failures.append("模板空配置初值异常")
        for name, args in samples.items():
            try:
                getattr(b, name)(*args)
            except NotImplementedError as exc:
                if not str(exc).startswith(f"backend_<型号>.py - {name}：功能缺失"):
                    failures.append(f"{name} 异常消息不符：{exc}")
            except Exception as exc:
                failures.append(f"{name} 异常类型不符：{exc!r}")
            else:
                failures.append(f"{name} 未抛 NotImplementedError")
    finally:
        b.close()
    if failures:
        return "FAIL", "；".join(failures)
    return "PASS", f"模板可构造，{len(samples)} 个方法桩及异常消息与基类约定一致"


# ---------------- 10 组（真机：连接编排） ----------------
def _snap(b: Backend, fam: str) -> tuple:
    """族三值状态快照（连接/模式/使能；模式取私有乐观缓存 _mode_*），用于对侧族隔离断言对比。"""
    return (getattr(b, f"is_connected_{fam}"), getattr(b, f"_mode_{fam}"),
            getattr(b, f"is_enabled_{fam}"))


def _reset_disconnected(b: Backend) -> list[str]:
    """仅断开已连接的组。断开过程由基类处理失能。"""
    acts = []
    for fam in ("arm", "end"):
        if getattr(b, f"is_connected_{fam}") is True:
            getattr(b, f"disconnect_{fam}")()
            acts.append(f"disconnect_{fam}")
    return acts


def _check_connected(b: Backend, fam: str) -> tuple[str, bool]:
    conn = getattr(b, f"is_connected_{fam}")
    if conn is not True:
        return f"is_connected={conn}（连接失败——核心能力）", False
    exp = _cfg_default_mode(b, fam)
    mode = getattr(b, f"_mode_{fam}")
    if mode != exp:
        return f"已连接但 mode={_mode_name(mode)} ≠ cfg 默认 {exp.name}（默认模式未回填）", False
    return f"is_connected=True，mode={exp.name}", True


def _disable_failed(msgs: list[str]) -> bool:
    return any("Backend.disable_" in msg and ("失败" in msg or "异常" in msg) for msg in msgs)


def _check_disconnected(b: Backend, fam: str) -> tuple[str, bool]:
    conn = getattr(b, f"is_connected_{fam}")
    mode = getattr(b, f"_mode_{fam}")
    enabled = getattr(b, f"is_enabled_{fam}")
    ok = conn is False and mode is None and enabled is None
    return f"is_connected={conn}，mode={mode}，is_enabled={enabled}（缓存清空）", ok


def _seq_item(seq: list):
    """连接编排项：按 seq=[("connect"/"disconnect", 族), ...] 依序执行。

    每步断言本族三值状态（连=True+默认模式回填；断=False+缓存清空）与对侧族
    状态不受影响（共享单总线型号断一族不得影响另一族）；任一步失败即停止。
    """
    def fn(s: Session):
        fams_needed = {fam for _, fam in seq}
        missing = sorted(f for f in fams_needed if _n_family_cfg(s.cfg, f) == 0)
        if missing:
            return "SKIP", f"{'、'.join(missing)} 族未配置关节（n=0），该连接编排无法执行"
        b = s.backend()
        acts = _reset_disconnected(b)
        if acts:
            print(f"（已复位到全断开态：{'、'.join(acts)}）")
        lines = []
        for op, fam in seq:
            other = "end" if fam == "arm" else "arm"
            prev = _snap(b, other) if _n_family_cfg(s.cfg, other) > 0 else None
            i0 = _mark()
            if op == "connect":
                getattr(b, f"connect_{fam}")()
                ev, ok = _check_connected(b, fam)
            else:
                getattr(b, f"disconnect_{fam}")()
                ev, ok = _check_disconnected(b, fam)
            if not ok:
                ev += f"；warn：{_recent(_since(i0), 1)}"
            if prev is not None:
                iso = _snap(b, other) == prev
                ev += f"；对侧 {other} 不受影响={iso}"
                ok = ok and iso
            lines.append(f"{op}_{fam}: {'OK' if ok else 'FAIL'}（{ev}）")
            if not ok:
                return "FAIL", "；".join(lines)
        return "PASS", "；".join(lines)
    return fn


def _repeat_connection(s: Session, ops: tuple[str, ...]):
    """按同一套判断分别验证每组的重复操作或重连。"""
    results = []
    for fam in _both_fams(s):
        verdict, ev = _seq_item([(op, fam) for op in ops])(s)
        results.append((fam, verdict, ev))
        if verdict == "FAIL":
            break
    return _aggregate(results)


def _it16(s: Session):
    return _repeat_connection(s, ("connect", "connect", "disconnect", "disconnect"))


def _it17(s: Session):
    return _repeat_connection(s, ("connect", "disconnect", "connect"))


# ---------------- 20 组（真机：只读） ----------------
def _fmt_state(st) -> str:
    """JointState 实测值单行摘要（None 字段以 — 表示；位数与 21 项表格一致）。"""
    parts = []
    for name, nd in (("q", 4), ("dq", 4), ("tau", 4), ("temp_mos", 1), ("temp_rotor", 1)):
        v = getattr(st, name)
        parts.append(f"{name}=" + ("—" if v is None
                                   else str(np.round(np.asarray(v, dtype=float), nd).tolist())))
    err = st.error
    parts.append("error=" + ("—" if err is None else str([int(e) for e in err])))
    return "；".join(parts)


def _it20(s: Session):
    """单次状态获取（双族）：输出实测值（q/dq/tau/温度/错误码），并校验返回值契约
    （在场字段 (n,) 且有限、t>0 且随调用更新），核对 joint_state_* 快照更新。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        st1 = getattr(b, f"get_state_{fam}")()
        if st1 is None:
            return "FAIL", f"{fam} 首次读取状态失败，见日志"
        old = getattr(b, f"joint_state_{fam}")
        time.sleep(max(0.05, 1.0 / b._refresh_hz))
        st2 = getattr(b, f"get_state_{fam}")()
        if st2 is None:
            return "FAIL", f"{fam} 第二次读取状态失败，见日志"
        new = getattr(b, f"joint_state_{fam}")
        n = getattr(b, f"n_joints_{fam}")
        fails = []
        for name in ("q", "dq", "tau", "temp_mos", "temp_rotor", "error"):
            v = getattr(st1, name)
            if v is None:  # 硬件不提供的量 → 合法缺席
                continue
            arr = np.asarray(v, dtype=float)
            if arr.shape != (n,):
                fails.append(f"{name} shape={arr.shape} ≠ ({n},)")
            elif name != "error" and not np.isfinite(arr).all():
                fails.append(f"{name} 含非有限值")
        if not 0 < st1.t < st2.t <= time.time():
            fails.append("反馈时间戳无效或未更新")
        # 读取属性前，后台线程可能已发布更新的快照。
        if old is new or old.t < st1.t or new.t < st2.t:
            fails.append("快照未更新或时间戳倒退")
        if any(st.error is not None and np.any(~np.isin(st.error, (0, 1))) for st in (st1, st2)):
            fails.append("存在异常状态码，请现场核实")
        ev = f"实测：{_fmt_state(st1)}；t={st1.t:.3f}→{st2.t:.3f}"
        results.append((fam, "FAIL" if fails else "PASS", ev + (f"；异常：{fails}" if fails else "")))
    return _aggregate(results)


def _it21(s: Session):
    """实时状态刷新监视（10 拍错相采样，无参数）：连接后按间隔读**被动快照**（不主动
    get_state），打印 arm/end 全部关节量表格——测试点正是基类低频刷新线程在无主动读取时
    持续更新快照；采样间隔与承诺周期非整数倍，防相位锁定恒显同一读数、漏看真实帧龄锯齿；
    Ctrl+C 中断本轮测试。"""
    b = s.backend()
    fams = _both_fams(s)
    ticks = WATCH_TICKS
    names = {fam: [j.get("name", f"joint{i}")
                   for i, j in enumerate((s.cfg.get(fam) or {}).get("joints") or [])]
             for fam in fams}
    header = (f"{'族.关节':<14}{'q(rad)':>10}{'dq(rad/s)':>11}{'tau(N·m)':>10}"
              f"{'T_mos(℃)':>10}{'T_rot(℃)':>10}{'error':>7}{'快照龄(ms)':>10}")
    ages: dict[str, list[float]] = {fam: [] for fam in fams}
    print(f"── 实时状态刷新监视（{ticks} 拍 × {SAMPLE_IV}s 错相采样被动快照 joint_state_*；Ctrl+C 提前结束）")
    try:
        for k in range(1, ticks + 1):
            print(f"── {k}/{ticks} 拍 " + "─" * 52)
            print(header)
            for fam in fams:
                st = getattr(b, f"joint_state_{fam}")  # 被动读快照（不触发主动读帧）
                now = time.time()
                if not 0 < st.t <= now:
                    return "FAIL", f"{fam} 状态时间戳无效：{st.t}"
                if st.error is not None and np.any(~np.isin(st.error, (0, 1))):
                    return "FAIL", f"{fam} 存在异常状态码：{st.error}"
                ages[fam].append(now - st.t)
                age_ms = str(int((now - st.t) * 1000))
                for i, jn in enumerate(names[fam]):
                    cells = [f"{fam}.{jn}"]
                    for arr, nd in ((st.q, 4), (st.dq, 4), (st.tau, 4),
                                    (st.temp_mos, 1), (st.temp_rotor, 1)):
                        cells.append("—" if arr is None
                                     else f"{np.asarray(arr, dtype=float)[i]:.{nd}f}")
                    cells.append("—" if st.error is None
                                 else str(int(np.asarray(st.error)[i])))
                    cells.append(age_ms)
                    print(f"{cells[0]:<14}{cells[1]:>10}{cells[2]:>11}{cells[3]:>10}"
                          f"{cells[4]:>10}{cells[5]:>10}{cells[6]:>7}{cells[7]:>10}")
            if k < ticks:
                time.sleep(SAMPLE_IV)
    except KeyboardInterrupt:
        return "QUIT", "人工中断监视"
    results = []
    for fam in fams:
        if max(ages[fam]) < 0.5:
            results.append((fam, "PASS",
                            f"{len(ages[fam])} 次采样快照龄 {int(min(ages[fam]) * 1000)}"
                            f"~{int(max(ages[fam]) * 1000)}ms"))
        else:
            results.append((fam, "FAIL",
                            f"快照龄最大 {int(max(ages[fam]) * 1000)}ms ≥500ms（刷新存在停滞，见上方 warn）"))
    return _aggregate(results)


def _it22(s: Session):
    """控制模式获取（双族）：输出逐 joint 模式与族模式（get_mode 返回值），并校验
    私有缓存 _mode_*/_joint_mode_* 与之一致（无公开 mode_* 直读属性）。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        ret = getattr(b, f"get_mode_{fam}")()
        # 测试基建：逐 joint 模式无公开访问器，读私有缓存 _joint_mode_* 仅作结果展示
        jm = list(getattr(b, f"_joint_mode_{fam}"))
        cache = getattr(b, f"_mode_{fam}")
        jm_disp = "[" + "、".join(_mode_name(m) for m in jm) + "]"
        if isinstance(ret, ControlMode):
            ok = cache == ret == _cfg_default_mode(b, fam) and bool(jm) and all(m == ret for m in jm)
            ev = (f"单joint={jm_disp}；族模式 get_mode 返回={ret.name}；"
                  f"_mode_{fam}={_mode_name(cache)}（一致={'OK' if ok else '矛盾'}）")
            results.append((fam, "PASS" if ok else "FAIL", ev))
        else:
            results.append((fam, "FAIL",
                            f"单joint={jm_disp}；族模式 get_mode 返回 None（读失败、各 joint 模式"
                            f"不一致或无回读能力——见上方 warn；_mode_{fam}={_mode_name(cache)}）"))
    return _aggregate(results)


def _it23(s: Session):
    key = s.args.param
    if not key:
        return "SKIP", "未提供 --param（参数键由子类定义，须显式指定）"
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        i0 = _mark()
        vals = getattr(b, f"read_param_{fam}")(key)
        if vals is None:
            verdict = "SKIP" if _cap_missing(_since(i0)) else "FAIL"
            results.append((fam, verdict, f"read_param({key!r}) 返回 None，请检查参数键及日志"))
            continue
        n = getattr(b, f"n_joints_{fam}")
        if len(vals) != n or not all(np.isscalar(v) for v in vals):
            results.append((fam, "FAIL", f"返回非逐关节标量列表：{vals!r}（长度 {len(vals)} ≠ {n}）"))
            continue
        results.append((fam, "PASS", f"read_param({key!r}) = {vals}"))
    return _aggregate(results)


def _it24(s: Session):
    """错误码读取（双族）：get_error 逐关节状态码（0=失能、1=使能、≥2 故障）。"""
    b = s.backend()
    time.sleep(0.3)  # 等低频刷新更新状态快照（get_error 读槽不发帧）
    results = []
    for fam in _both_fams(s):
        errs = getattr(b, f"get_error_{fam}")()
        if errs is None:
            missing = getattr(b, f"joint_state_{fam}").error is None
            results.append((fam, "SKIP" if missing else "FAIL", "无状态码反馈" if missing else "状态码读取失败"))
            continue
        n = getattr(b, f"n_joints_{fam}")
        codes = [int(e) for e in errs]
        fault = [c for c in codes if c not in (0, 1)]
        ok = len(codes) == n
        ev = f"get_error={codes}"
        ev += f"；⚠ 故障码 {fault}（硬件状态，非 backend 缺陷）" if fault else "（0=失能、1=使能，均正常）"
        if not ok:
            ev += f"；长度 {len(codes)} ≠ 关节数 {n}"
        results.append((fam, "PASS" if ok and not fault else "FAIL", ev))
    return _aggregate(results)


def _it25(s: Session):
    """错误码检查（双族）：check_error 返回 bool 且与 get_error 一致
    （全部 0/1→True；读到 None→False）。"""
    b = s.backend()
    time.sleep(0.3)  # 等低频刷新更新状态快照
    results = []
    for fam in _both_fams(s):
        errs = getattr(b, f"get_error_{fam}")()
        ret = getattr(b, f"check_error_{fam}")()
        if not isinstance(ret, bool):
            results.append((fam, "FAIL", f"check_error 返回非 bool：{ret!r}"))
            continue
        if errs is None:
            ok = ret is False
            results.append((fam, "PASS" if ok else "FAIL",
                            f"get_error=None（不可读），check_error={ret}"
                            f"（契约：读不到应 False，{'符合' if ok else '违反'}）"))
        else:
            fault = any(int(e) not in (0, 1) for e in errs)
            ok = ret == (not fault)
            results.append((fam, "PASS" if ok else "FAIL",
                            f"check_error={ret}；get_error={[int(e) for e in errs]}"
                            f"（一致性={'OK' if ok else '矛盾'}）"))
    return _aggregate(results)


# ---------------- 30 组（真机：模式 / 使能 / 写参 / 设零） ----------------
def _modes_item(fam: str):
    """三模式循环设置：逐模式「先读（设前真值）→ 设 → 再读（设后真值）」，回读验证。"""
    def fn(s: Session):
        b = s.backend()
        lines, fails, any_ok = [], [], False
        for mode in ALL_MODES:
            before = getattr(b, f"get_mode_{fam}")()  # 先读
            i0 = _mark()
            ret = getattr(b, f"set_mode_{fam}")(mode)  # 再设
            cache = getattr(b, f"_mode_{fam}")
            after = getattr(b, f"get_mode_{fam}")()  # 再读
            if ret == 1:
                any_ok = True
                bad = []
                if cache != mode:
                    bad.append(f"缓存={_mode_name(cache)}")
                if after != mode:
                    bad.append(f"读回={_mode_name(after)}")
                if bad:
                    fails.append(f"set {mode.name}：" + "、".join(bad))
                lines.append(f"{mode.name}: 先读{_mode_name(before) if before is not None else 'None'}"
                             f"→设(1)→再读{_mode_name(after) if after is not None else 'None'}")
            else:
                lines.append(f"{mode.name}: 不可用（先读{_mode_name(before) if before is not None else 'None'}；"
                             f"{_recent(_since(i0), 1)}）")
                if mode == _cfg_default_mode(b, fam) or not _cap_missing(_since(i0)):
                    fails.append(f"{mode.name} 设置失败，需核实硬件支持情况及通信日志")
        if not any_ok:
            return "FAIL", f"{fam} 全部模式设置失败，" + "；".join(lines)
        return ("FAIL" if fails else "PASS"), "；".join(lines) + (f"；异常：{fails}" if fails else "")
    return fn


class _UndefMode(enum.Enum):
    """未被 ControlMode 定义的模式（模拟新型号可能具备的额外模式，如力矩/步进）。"""
    UNDEFINED = "undefined"


def _it32(s: Session):
    """set_mode 非法/未定义模式门禁（双族）：非法入参（字符串）与未被 ControlMode
    定义的模式（伪枚举）均被类型门禁拒绝（返回 0 + warn，不达内核）。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        parts, ok_all = [], True
        for label, bad in (("字符串入参", "mit"), ("未定义模式", _UndefMode.UNDEFINED)):
            i0 = _mark()
            ret = getattr(b, f"set_mode_{fam}")(bad)
            hit = any(GATE_TYPE in m for m in _since(i0))
            ok = ret == 0 and hit
            ok_all = ok_all and ok
            parts.append(f"{label}→返回{ret}/门禁warn={hit}")
        results.append((fam, "PASS" if ok_all else "FAIL",
                        "、".join(parts) + "（均不达内核）"))
    return _aggregate(results)


def _power_item(fam: str):
    """使能和失能：读 is_enabled → enable → 回读 → disable → 回读（返回值均应为 1）。"""
    def fn(s: Session):
        b = s.backend()
        i0 = _mark()
        pre = getattr(b, f"is_enabled_{fam}")          # 读
        r_en = getattr(b, f"enable_{fam}")()           # 使能
        enabled_en = getattr(b, f"is_enabled_{fam}")   # 回读
        r_dis = getattr(b, f"disable_{fam}")()         # 失能
        enabled_dis = getattr(b, f"is_enabled_{fam}")  # 回读
        fails = []
        if r_en != 1:
            fails.append(f"enable 返回 {r_en}（核心能力失败；warn：{_recent(_since(i0))}）")
        if enabled_en is not True:
            fails.append(f"使能后 is_enabled={enabled_en}（应 True）")
        if r_dis != 1:
            fails.append(f"disable 返回 {r_dis}")
        if enabled_dis is not False:
            fails.append(f"失能后 is_enabled={enabled_dis}（应 False）")
        ev = (f"1.读 is_enabled_{fam}={pre}（执行前）\n"
              f"2.使能 enable_{fam}() 返回 {r_en}\n"
              f"3.回读 is_enabled_{fam}={enabled_en}\n"
              f"4.失能 disable_{fam}() 返回 {r_dis}\n"
              f"5.回读 is_enabled_{fam}={enabled_dis}\n"
              f"——五步{'全部符合' if not fails else '存在不符'}")
        return ("FAIL" if fails else "PASS"), ev + (f"；异常：{fails}" if fails else "")
    return fn


def _it35(s: Session):
    """使能重复调用（双族）：enable×2 均返回 int 且首次为 1、终态 True；收尾 disable 复位安全态。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        i0 = _mark()
        try:
            r1, r2 = getattr(b, f"enable_{fam}")(), getattr(b, f"enable_{fam}")()
            enabled = getattr(b, f"is_enabled_{fam}")
            rd = getattr(b, f"disable_{fam}")()
            ok = r1 == 1 and isinstance(r2, int) and enabled is True and rd == 1
            ev = f"enable×2→({r1},{r2})，终态 is_enabled={enabled}；收尾 disable→{rd}"
            results.append((fam, "PASS" if ok else "FAIL",
                            ev + ("" if ok else f"；warn：{_recent(_since(i0), 1)}")))
        except Exception as e:
            results.append((fam, "FAIL", f"重复使能调用异常：{e!r}"))
    return _aggregate(results)


def _it36(s: Session):
    """失能重复调用（双族）：disable×2 均返回 1 且终态 False（幂等安全）。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        i0 = _mark()
        try:
            r1, r2 = getattr(b, f"disable_{fam}")(), getattr(b, f"disable_{fam}")()
            enabled = getattr(b, f"is_enabled_{fam}")
            ok = r1 == 1 and r2 == 1 and enabled is False
            ev = f"disable×2→({r1},{r2})，终态 is_enabled={enabled}"
            results.append((fam, "PASS" if ok else "FAIL",
                            ev + ("" if ok else f"；warn：{_recent(_since(i0), 1)}")))
        except Exception as e:
            results.append((fam, "FAIL", f"重复失能调用异常：{e!r}"))
    return _aggregate(results)


def _it37(s: Session):
    """写参数（双族）：读原值 → 写回原值 → 读回核对。"""
    key = s.args.param
    if not key:
        return "SKIP", "未提供 --param，无法做写回核对"
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        orig = getattr(b, f"read_param_{fam}")(key)
        if orig is None:
            results.append((fam, "SKIP",
                            f"read_param({key!r}) 不可用（键对该族无效或未实现——无法获取原值）"))
            continue
        i0 = _mark()
        ret = getattr(b, f"write_param_{fam}")(key, orig)  # 写回原值
        if ret != 1:
            results.append((fam, "FAIL", f"写回原值失败（返回 {ret}）；warn：{_recent(_since(i0))}"))
            continue
        back = getattr(b, f"read_param_{fam}")(key)
        if back is None:
            results.append((fam, "FAIL", "写后读回失败（返回 None）"))
            continue
        same = all(np.allclose(float(a), float(v), rtol=1e-6, atol=1e-9)
                   for a, v in zip(orig, back))
        results.append((fam, "PASS" if same else "FAIL",
                        f"读原值 {orig} → 写回 → 读回 {back}（一致={same}）"))
    return _aggregate(results)


def _it38(s: Session):
    """设置零点（双族，极高风险）：每族「二次确认」后 set_zero 并回读关节位置≈0。

    仅显式 --step=38 执行（任何组展开不含本项）；任一确认非 yes 即跳过该族及
    后续（两族之间可中断）。
    """
    b = s.backend()
    fams = _both_fams(s)
    lines: list[str] = []
    fails: list[str] = []
    n_pass = 0
    aborted = False
    for fam in fams:
        if aborted:
            lines.append(f"{fam}: SKIP（前面族被跳过/中断，不再执行）")
            continue
        n = getattr(b, f"n_joints_{fam}")
        st = getattr(b, f"get_state_{fam}")()
        q_now = None if (st is None or st.q is None) else np.round(np.asarray(st.q, dtype=float), 4).tolist()
        print(f"  ⚠ 即将永久改写 {fam} 族 {n} 个关节的零位标定（当前 q={q_now}；"
              f"设零后当前位置被定义为 0，不可逆）")
        if not sys.stdin.isatty() and not s.args.gui:
            lines.append(f"{fam}: SKIP（非终端自动跳过）")
            aborted = True
            continue
        ans = input("    第二次确认（yes=对该族执行设零，其他输入=跳过该族及后续）: ").strip().lower()
        if ans != "yes":
            lines.append(f"{fam}: SKIP（用户在二次确认跳过）")
            aborted = True
            continue
        i0 = _mark()
        ret = getattr(b, f"set_zero_{fam}")()
        msgs = _since(i0)
        if ret == 1:
            time.sleep(0.1)  # 等设零生效后状态可读
            st2 = getattr(b, f"get_state_{fam}")()
            q2 = None if (st2 is None or st2.q is None) else np.asarray(st2.q, dtype=float)
            if q2 is None:
                lines.append(f"{fam}: 设零返回 1，但回读位置不可读（无法核对归零）")
                fails.append(f"{fam} 设零后位置不可读")
            else:
                ok = bool(np.max(np.abs(q2)) <= ZERO_TOL)
                lines.append(f"{fam}: 设零成功，回读 q={np.round(q2, 4).tolist()}"
                             f"（|q|max={np.max(np.abs(q2)):.4f} ≤ {ZERO_TOL}={ok}）")
                if ok:
                    n_pass += 1
                else:
                    fails.append(f"{fam} 回读位置未归零")
        elif _cap_missing(msgs):
            lines.append(f"{fam}: SKIP（子类未实现设零内核——能力缺失）")
        else:
            lines.append(f"{fam}: 返回 0；warn：{_recent(msgs)}")
            fails.append(f"{fam} set_zero 返回 0")
    verdict = "FAIL" if fails else ("PASS" if n_pass == len(fams) else "SKIP")
    return verdict, "；".join(lines)


# ---------------- 40 组（真机：运动发送，高风险；均发送前预览 + 确认） ----------------
def _it40(s: Session):
    """send mit 零力矩（双族）：tau/kp/kd/q/dq 全 0 下发——电机不上力、自由悬垂。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        n = getattr(b, f"n_joints_{fam}")
        i0 = _mark()
        getattr(b, f"send_mit_{fam}")(np.zeros(n), np.zeros(n), np.zeros(n),
                                      np.zeros(n), np.zeros(n))
        verdict = _classify_send(_since(i0))
        results.append((fam, verdict,
                        f"MIT 全零指令 ×{n} 关节（tau=0, q=0, dq=0, kp=0, kd=0）→ 自由悬垂"))
    return _aggregate(results)


def _it41(s: Session):
    """send mit 原位保持（双族）：以当前实测位置为 MIT 目标原地保持（保守增益）。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        q0 = s.preview[fam]
        if np.any(np.abs(_current_q(b, fam) - q0) > LIMIT_MARGIN):
            return "FAIL", f"{fam} 位置与预览不符，停止发送"
        n = getattr(b, f"n_joints_{fam}")
        i0 = _mark()
        getattr(b, f"send_mit_{fam}")(q0, np.zeros(n), np.zeros(n),
                                      np.full(n, SAFE_KP), np.full(n, SAFE_KD))
        verdict = _classify_send(_since(i0))
        time.sleep(SETTLE)
        st = getattr(b, f"get_state_{fam}")()
        ev = (f"目标 q=当前实测 {np.round(q0, 4).tolist()}（tau=0, dq=0, "
              f"kp={SAFE_KP}, kd={SAFE_KD}）原地保持")
        if st is not None and st.q is not None:
            drift = float(np.max(np.abs(np.asarray(st.q, dtype=float) - q0)))
            ev += f"；{SETTLE}s 后 |偏差|max={drift:.4f} rad"
        results.append((fam, verdict, ev))
    return _aggregate(results)


def _it42(s: Session):
    """send position（双族）：自动小幅目标（限位裕量自动选向）。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        n = getattr(b, f"n_joints_{fam}")
        q0 = _current_q(b, fam)
        target = s.preview[fam]
        updated = _safe_target(getattr(b, f"joint_limits_{fam}"), q0, POS_AMP)
        if np.any(np.abs(updated - target) > LIMIT_MARGIN):
            return "FAIL", f"{fam} 目标与预览不符，停止发送"
        i0 = _mark()
        getattr(b, f"send_position_{fam}")(target, np.full(n, SAFE_VLIM), np.full(n, SAFE_FLIM))
        verdict = _classify_send(_since(i0))
        time.sleep(SETTLE)
        st = getattr(b, f"get_state_{fam}")()
        ev = (f"目标 q={np.round(target, 4).tolist()}（按限位裕量自动选向 ±{POS_AMP} rad，"
              f"vlim={SAFE_VLIM} rad/s，flim={SAFE_FLIM}）")
        if st is not None and st.q is not None:
            ev += f"；{SETTLE}s 后实测 q={np.round(np.asarray(st.q, dtype=float), 4).tolist()}"
        results.append((fam, verdict, ev))
    return _aggregate(results)


def _it43(s: Session):
    """send velocity（双族）：低速短时下发（按限位裕量逐关节选向 + 运动
    时间 VEL_DUR）后发 dq=0 停止。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        n = getattr(b, f"n_joints_{fam}")
        q0 = _current_q(b, fam)
        dq_cmd = s.preview[fam]
        if not np.array_equal(dq_cmd, _safe_vel_dirs(getattr(b, f"joint_limits_{fam}"), q0, VEL_TEST)):
            return "FAIL", f"{fam} 速度方向与预览不符，停止发送"
        i0 = _mark()
        try:
            getattr(b, f"send_velocity_{fam}")(dq_cmd)
            time.sleep(VEL_DUR)
            st = getattr(b, f"get_state_{fam}")()
        finally:
            getattr(b, f"send_velocity_{fam}")(np.zeros(n))
        verdict = _classify_send(_since(i0))
        ev = (f"dq 指令={np.round(dq_cmd, 2).tolist()} rad/s（按限位裕量逐关节选向，"
              f"裕量不足侧不发、两端皆近为 0）持续 {VEL_DUR}s 后已发 dq=0 停止")
        if st is not None and st.dq is not None:
            ev += f"；运动中实测 dq={np.round(np.asarray(st.dq, dtype=float), 3).tolist()}"
        results.append((fam, verdict, ev))
    return _aggregate(results)


def _it44(s: Session):
    """send action end：离散动作下发（动作名经 --action 输入）+ 到位延迟
    （0.2s 采样、连续 3 拍变化 <0.01 rad 提前结束，最长 4s）。"""
    acts = s.args.action
    b = s.backend()
    worst, lines = "PASS", []
    for a in acts:
        i0 = _mark()
        b.send_action_end(a)
        msgs = _since(i0)
        v = _classify_send(msgs)
        ev = v
        if v == "PASS":
            # 动作目标由子类定义（上层不可知），以位置连续稳定判到位
            prev, trace, stable = None, [], 0
            for _ in range(20):
                time.sleep(0.2)
                st = b.get_state_end()
                q = None if (st is None or st.q is None) else np.asarray(st.q, dtype=float)
                if q is not None:
                    trace.append(np.round(q, 3).tolist())
                    moved = prev is not None and np.max(np.abs(q - prev)) >= 0.01
                    stable = 0 if moved else stable + 1
                    prev = q
                    if stable >= 3 and len(trace) >= 5:
                        break
            if trace:
                ev += f"；到位监测 {len(trace)}×0.2s：q 起 {trace[0]} → 末 {trace[-1]}"
            else:
                ev += "；执行期间状态不可读（未监测到位置）"
        lines.append(f"{a}: {ev}")
        if v == "FAIL":
            return "FAIL", "；".join(lines)
        elif v == "SKIP" and worst == "PASS":
            worst = "SKIP"
    return worst, "；".join(lines)


# ---------------- 50 组（真机：清错，高风险） ----------------
def _it50(s: Session):
    """清除错误（双族，四步序列）：1.使能 2.读错误码 3.清除错误 4.再读错误码核对。
    清错后全部关节码应为 0 或 1（0=失能、1=使能，≥2 故障；正常码下的清错链路验证）。"""
    b = s.backend()
    results = []
    for fam in _both_fams(s):
        i0 = _mark()
        lines: list[str] = []
        fails: list[str] = []
        # 1. 使能
        r_en = getattr(b, f"enable_{fam}")()
        enabled = getattr(b, f"is_enabled_{fam}")
        if r_en != 1 or enabled is not True:
            results.append((fam, "FAIL",
                            f"1.使能 enable_{fam}() 返回 {r_en}，is_enabled={enabled}"
                            f"（核心能力失败）；warn：{_recent(_since(i0))}"))
            continue
        lines.append(f"1.使能 enable_{fam}() 返回 {r_en}，is_enabled_{fam}={enabled}")
        # 2. 读错误码
        time.sleep(0.2)  # 等使能生效与快照刷新（get_error 读槽不发帧）
        e1 = getattr(b, f"get_error_{fam}")()
        if e1 is None:
            lines.append("2.读错误码 get_error=None（不可读——快照过期或硬件不提供状态码）")
        else:
            codes1 = [int(e) for e in e1]
            fault1 = [c for c in codes1 if c not in (0, 1)]
            lines.append(f"2.读错误码 get_error={codes1}"
                         + (f"；⚠ 存在故障码 {fault1}（正待清除）" if fault1 else "（0=失能、1=使能，均正常）"))
        # 3. 清除错误
        i1 = _mark()
        r_cl = getattr(b, f"clear_error_{fam}")()
        msgs = _since(i1)
        if _cap_missing(msgs):
            lines.append("3.清除错误 子类未实现清错内核（能力缺失）")
            lines.append("4.（未执行）")
            results.append((fam, "SKIP", "\n".join(lines)))
            continue
        if r_cl is True:
            lines.append(f"3.清除错误 clear_error_{fam}() 返回 True（指令已发送）")
        else:
            lines.append(f"3.清除错误 clear_error_{fam}() 返回 {r_cl}（失败）；warn：{_recent(msgs)}")
            fails.append(f"clear_error_{fam} 返回 {r_cl}")
        # 4. 再读错误码核对
        time.sleep(0.2)
        e2 = getattr(b, f"get_error_{fam}")()
        if e2 is None:
            lines.append("4.读错误码 get_error=None（不可读，无法核对清除效果）")
            fails.append("清错后错误码不可读，无法核对")
        else:
            codes2 = [int(e) for e in e2]
            clean = bool(codes2) and all(c in (0, 1) for c in codes2)
            lines.append(f"4.读错误码 get_error={codes2}（全部为 0 或 1={'OK' if clean else '仍存在故障码'}）")
            if not clean:
                fails.append(f"清错后仍存在故障码 {[c for c in codes2 if c not in (0, 1)]}（硬件故障持续或清除无效）")
        verdict = "FAIL" if fails else "PASS"
        results.append((fam, verdict, "\n".join(lines) + (f"\n——异常：{fails}" if fails else "")))
    return _aggregate(results)


# ---------------- 40 组发送前参数预览（预览 + 二次确认由框架统一执行） ----------------
def _preview40(s: Session):
    b = s.backend()
    for fam in _both_fams(s):
        n = getattr(b, f"n_joints_{fam}")
        print(f"  预览[{fam}]：MIT 全零指令（tau=0, q=0, dq=0, kp=0, kd=0）× {n} 关节 → 自由悬垂（电机不上力）")


def _preview41(s: Session):
    b = s.backend()
    for fam in _both_fams(s):
        q0 = _current_q(b, fam)
        s.preview[fam] = q0.copy()
        print(f"  预览[{fam}] 当前 q = {np.round(q0, 4).tolist()}")
        print(f"           MIT 目标 q 同当前（tau=0, dq=0, kp={SAFE_KP}, kd={SAFE_KD}）→ 原地保持")


def _preview42(s: Session):
    b = s.backend()
    for fam in _both_fams(s):
        q0 = _current_q(b, fam)
        target = _safe_target(getattr(b, f"joint_limits_{fam}"), q0, POS_AMP)
        s.preview[fam] = target
        print(f"  预览[{fam}] 当前 q = {np.round(q0, 4).tolist()}")
        print(f"           目标 q = {np.round(target, 4).tolist()}（限位裕量自动选向 ±{POS_AMP} rad，"
              f"vlim={SAFE_VLIM} rad/s，flim={SAFE_FLIM}）")


def _preview43(s: Session):
    b = s.backend()
    for fam in _both_fams(s):
        q0 = _current_q(b, fam)
        dq = _safe_vel_dirs(getattr(b, f"joint_limits_{fam}"), q0, VEL_TEST)
        s.preview[fam] = dq
        q_pred = q0 + dq * VEL_DUR
        print(f"  预览[{fam}] 当前位置 q = {np.round(q0, 4).tolist()}")
        print(f"           期望速度 dq = {np.round(dq, 2).tolist()} rad/s（按限位裕量逐关节选向）")
        print(f"           期望到达 q ≈ {np.round(q_pred, 4).tolist()}（{VEL_DUR}s 后，估算值），随后发 dq=0 停止")


def _preview44(s: Session):
    acts = s.args.action
    print(f"  预览[end]：离散动作 {acts}（动作目标由子类定义；执行后到位延迟=稳定判据等待，最长 4s）")


# ============================================================
# 测试项注册表（编号=两位数十位组+序号，风险递进；family 空/非空的族自动跳过）
# ============================================================
ITEMS: list[dict] = []


def _item(num, name, group, risk, family, purpose, needs, fn, requires_args=(), preview=None,
          hold=False):
    ITEMS.append(dict(num=num, name=name, group=group, risk=risk, family=family,
                      purpose=purpose, needs=needs, fn=fn, requires_args=tuple(requires_args),
                      preview=preview, hold=hold))


# —— 00 组（离线：backend 初始化验证）——
_item(0, "注册与继承关系", "init", "低", None,
      "验证注册名在 REGISTRY 中且对应类继承 Backend", [], _it00)
_item(1, "完整 cfg 构造", "init", "低", None,
      "验证以 cfg backend 段构造成功且不做任何总线 I/O（离线可构造）", [], _it01)
_item(2, "空 cfg 构造容错", "init", "低", None,
      "验证空 cfg {} 可构造（基类对缺段/缺键全部容错的契约）", [], _it02)
_item(3, "运行参数非法回退", "init", "低", None,
      "验证 state_refresh_hz 等运行参数非法（非正数）时回退默认并 warn", [], _it03)
_item(4, "只读属性初值", "init", "低", None,
      "核对配置、连接与使能初值，以及未连接时的模式读取行为", [], _it04)
_item(5, "硬限位解析核对", "init", "低", None,
      "验证 joint_limits_* 的 q_min/q_max/dq_max/tau_max 与 cfg 各关节四键一致（发送裁剪的唯一依据）", [], _it05)
_item(6, "joint_state 初值", "init", "低", None,
      "验证初始快照 t=0、q=NaN、error=-1（从未读取的约定标记）", [], _it06)

_item(7, "后端模板完整性", "init", "低", None,
      "核对模板继承、初值、抽象方法集合和各桩的 NotImplementedError 消息", [], _it07)

# —— 10 组（真机：连接编排）——
_item(10, "arm 连接→arm 断开", "connect", "需现场确认", "arm",
      "验证 connect_arm 后 is_connected_arm=True 且默认模式回填，disconnect_arm 后三值复位",
      [], _seq_item([("connect", "arm"), ("disconnect", "arm")]))
_item(11, "end 连接→end 断开", "connect", "需现场确认", "end",
      "验证末端族连接/断开契约（与 10 对称）",
      [], _seq_item([("connect", "end"), ("disconnect", "end")]))
_item(12, "arm 连→end 连→arm 断→end 断", "connect", "需现场确认", None,
      "双族先后连接、按先 arm 后 end 次序断开：逐步验证三值状态与对侧族隔离",
      [], _seq_item([("connect", "arm"), ("connect", "end"),
                     ("disconnect", "arm"), ("disconnect", "end")]))
_item(13, "arm 连→end 连→end 断→arm 断", "connect", "需现场确认", None,
      "双族先后连接、按先 end 后 arm 次序断开（断开次序相反）",
      [], _seq_item([("connect", "arm"), ("connect", "end"),
                     ("disconnect", "end"), ("disconnect", "arm")]))
_item(14, "end 连→arm 连→arm 断→end 断", "connect", "需现场确认", None,
      "连接次序相反（先 end 后 arm），断开先 arm 后 end",
      [], _seq_item([("connect", "end"), ("connect", "arm"),
                     ("disconnect", "arm"), ("disconnect", "end")]))
_item(15, "end 连→arm 连→end 断→arm 断", "connect", "需现场确认", None,
      "连接与断开次序均相反（先 end 后 arm）",
      [], _seq_item([("connect", "end"), ("connect", "arm"),
                     ("disconnect", "end"), ("disconnect", "arm")]))
_item(16, "重复连接重复断开", "connect", "需现场确认", None,
      "验证 connect×2 / disconnect×2 幂等：连接标志保持 True、断连后缓存清空（不崩溃）",
      [], _it16)
_item(17, "断开重联", "connect", "需现场确认", None,
      "验证断开后重连可恢复（is_connected=True 且默认模式重新乐观回填），双族",
      [], _it17)

# —— 20 组（真机：只读）——
_item(20, "单次状态获取", "read", "需现场确认", None,
      "双族验证 get_state：输出实测值（q/dq/tau/温度/错误码），并校验返回值契约"
      "（在场字段 (n,) 且有限、t>0 且更新）+ 成员变量 joint_state_* 更新"
      "（检查快照替换及时间戳）",
      [("connected", "both")], _it20)
_item(21, "实时状态刷新监视（10 拍错相）", "read", "需现场确认", None,
      "验证连接后基类低频刷新线程持续更新快照：10 错相采样打印 arm/end 全部关节量表"
      "（被动快照，无 CLI 参数；间隔与承诺周期非整数倍防相位锁定；全程快照龄 <500ms 判 PASS）",
      [("connected", "both")], _it21)
_item(22, "控制模式获取", "read", "需现场确认", None,
      "双族输出逐 joint 模式 + 族模式（get_mode 返回值），并校验私有缓存 _mode_*/_joint_mode_* "
      "与默认模式一致",
      [("connected", "both")], _it22)
_item(23, "参数读取", "read", "需现场确认", None,
      "双族验证参数读取返回逐关节标量 list（须 --param 指定子类定义的键；不可用则 SKIP）",
      [("connected", "both")], _it23, requires_args=("param",))
_item(24, "错误码读取", "read", "需现场确认", None,
      "双族验证 get_error 逐关节状态码（0=失能、1=使能、≥2 故障；硬件不提供时 SKIP）",
      [("connected", "both")], _it24)
_item(25, "错误码检查", "read", "需现场确认", None,
      "双族验证 check_error 返回 bool 且与 get_error 一致（全 0/1→True；读不到→False）",
      [("connected", "both")], _it25)

# —— 30 组（真机：模式/使能/写参/设零）——
_item(30, "arm 三模式设置", "ctrl", "高", "arm",
      "循环设 MIT/POSITION/VELOCITY：逐模式先读→设→再读（回读验证；切换 POSITION/VELOCITY 随模式写增益）",
      [("connected", "arm")], _modes_item("arm"))
_item(31, "end 三模式设置", "ctrl", "高", "end",
      "末端三模式循环设置和读回（与 30 对称）",
      [("connected", "end")], _modes_item("end"))
_item(32, "set_mode 非法/未定义模式门禁", "ctrl", "高", None,
      "双族验证非法入参（字符串）与未被 ControlMode 定义的模式（伪枚举）均被类型门禁拒绝"
      "（返回 0 + warn，不达内核）",
      [("connected", "both")], _it32)
_item(33, "arm 使能和失能", "ctrl", "高", "arm",
      "验证读 is_enabled→enable（返回 1、回读 True）→disable（返回 1、回读 False）（电机上力）",
      [("connected", "arm")], _power_item("arm"))
_item(34, "end 使能和失能", "ctrl", "高", "end",
      "末端族使能/失能契约（与 33 对称）",
      [("connected", "end")], _power_item("end"))
_item(35, "使能重复调用", "ctrl", "高", None,
      "双族验证 enable×2 安全（首次返回 1、重复返回 int 不崩溃、终态 True；收尾自动失能复位）",
      [("connected", "both")], _it35)
_item(36, "失能重复调用", "ctrl", "高", None,
      "双族验证 disable×2 幂等（均返回 1、终态 False）",
      [("connected", "both")], _it36)
_item(37, "写参数", "ctrl", "高", None,
      "双族验证参数写入：读原值→写回原值→读回核对（须 --param）",
      [("connected", "both")], _it37, requires_args=("param",))
_item(38, "设置零点", "ctrl", "极高", None,
      "【永久改写零位标定，不可逆】双族逐族：二次确认后 set_zero 并回读关节位置≈0"
      "（容差 0.05 rad）；仅显式 --step=38 执行（任何组不含本项；每族二次确认，"
      "任一次非 yes 即跳过该族及后续）",
      [("connected", "both")], _it38)

# —— 40 组（真机：运动发送，高风险；五项均发送前预览+确认）——
_item(40, "send mit 零力矩", "motion", "高", None,
      "双族 MIT 全零指令（tau=0, q=0, dq=0, kp=0, kd=0）→ 自由悬垂（电机不上力）",
      [("connected", "both"), ("mode", "both", ControlMode.MIT), ("enabled", "both")],
      _it40, preview=_preview40, hold=True)
_item(41, "send mit 原位保持", "motion", "高", None,
      "双族以当前实测位置为 MIT 目标原地保持（tau=0, dq=0, kp=5, kd=0.5 保守增益）",
      [("connected", "both"), ("mode", "both", ControlMode.MIT), ("enabled", "both")],
      _it41, preview=_preview41, hold=True)
_item(42, "send position", "motion", "高", None,
      "双族位置指令：自当前位置自动小幅 ±0.025 rad（按限位裕量自动选向——"
      "零位在极限位置时自动往行程内走），限速 0.5 rad/s",
      [("connected", "both"), ("mode", "both", ControlMode.POSITION), ("enabled", "both")],
      _it42, preview=_preview42, hold=True)
_item(43, "send velocity", "motion", "高", None,
      "双族速度指令：0.1 rad/s按限位裕量逐关节选向 × 0.5s（运动时间）"
      "后发 dq=0 停止",
      [("connected", "both"), ("mode", "both", ControlMode.VELOCITY), ("enabled", "both")],
      _it43, preview=_preview43, hold=True)
_item(44, "send action end", "motion", "高", "end",
      "末端离散动作下发（--action 输入动作名）+ 到位延迟（稳定判据等待，最长 4s）",
      [("connected", "end"), ("mode", "end", ControlMode.POSITION), ("enabled", "end")],
      _it44, requires_args=("action",), preview=_preview44, hold=True)

# —— 50 组（真机：清错，高风险）——
_item(50, "清除错误", "error", "高", None,
      "双族四步序列：1.使能 2.读错误码 3.清除错误 4.再读错误码核对（清后全部为 0 或 1；"
      "未实现清错内核 SKIP 属能力缺失）",
      [("connected", "both")], _it50)

ALL_NUMS = {it["num"] for it in ITEMS}
_BY_NUM = {it["num"]: it for it in ITEMS}

# 组名 → 编号集合（38 极高危排除出 ctrl/online/all，仅显式编号执行）
GROUPS: dict[str, list[int]] = {
    "init": [0, 1, 2, 3, 4, 5, 6, 7],
    "connect": [10, 11, 12, 13, 14, 15, 16, 17],
    "read": [20, 21, 22, 23, 24, 25],
    "ctrl": [30, 31, 32, 33, 34, 35, 36, 37],
    "motion": [40, 41, 42, 43, 44],
    "error": [50],
}
GROUPS["offline"] = GROUPS["init"]
GROUPS["online"] = (GROUPS["connect"] + GROUPS["read"] + GROUPS["ctrl"]
                    + GROUPS["motion"] + GROUPS["error"])
GROUPS["all"] = GROUPS["offline"] + GROUPS["online"]


# ============================================================
# 子类发现与配置加载
# ============================================================
def load_cfg(args: argparse.Namespace) -> tuple[dict, Path | None]:
    """只加载目标后端配置。支持第三方型号和官方 joyarm_<版本>，未建 YAML 时仍可做部分离线检查。"""
    short = args.sub.removeprefix("backend_")
    candidates = [Path(args.config)] if args.config else [
        path for path in (CONFIG_DIR / f"{short}.yaml", CONFIG_DIR / f"joyarm_{short}.yaml") if path.is_file()
    ]
    if not candidates:
        return {}, None
    if len(candidates) > 1:
        raise _UsageError(f"存在多个候选配置，请用 --config 指定：{candidates}")
    path = candidates[0]
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise _UsageError(f"读取配置 {path} 失败：{exc}") from exc
    cfg = data.get("backend") if isinstance(data, dict) else None
    if not isinstance(cfg, dict) or cfg.get("name") != args.sub:
        raise _UsageError(f"{path} 的 backend.name 必须为 {args.sub!r}")
    for fam in ("arm", "end"):
        section = cfg.get(fam)
        if section is None:
            continue
        joints = section.get("joints", []) if isinstance(section, dict) else None
        if not isinstance(joints, list) or not all(isinstance(j, dict) for j in joints):
            raise _UsageError(f"{path} 的 backend.{fam}.joints 应为关节配置列表")
    return cfg, path


def resolve_steps(spec: str) -> list[int]:
    """解析 --step：编号（支持 00/0 两种写法）与组名逗号混选。"""
    nums: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok.isdigit():
            n = int(tok)
            if n not in ALL_NUMS:
                raise _UsageError(f"未知步骤编号 {n}；有效编号：{sorted(ALL_NUMS)}")
            nums.append(n)
        elif tok in GROUPS:
            nums.extend(GROUPS[tok])
        else:
            raise _UsageError(f"未知步骤 {tok!r}；有效组名：{sorted(GROUPS)}，或编号 {sorted(ALL_NUMS)}")
    if 38 in nums and nums != [38]:
        raise _UsageError("设零会改写标定，只能单独选择 --step 38")
    if not nums:
        raise _UsageError(f"--step={spec!r} 未解析出任何测试项")
    return sorted(set(nums))


# ============================================================
# 执行框架
# ============================================================
def run_item(it: dict, s: Session) -> tuple[str, str]:
    """单项执行：打印项与目的 → 风险确认 → 前置补齐 → （运动项）预览+二次确认 → 执行 → 打印结果。"""
    num = it["num"]
    print()
    print(f"[{num:02d}] {it['name']} | 组={it['group']} | 风险={it['risk']}")
    print(f"目的：{it['purpose']}")
    if s.cfg_path is None and num not in (0, 2, 7):
        ev = "尚无型号配置，完成 YAML 后须重测"
        return "SKIP", ev
    if it["family"] and _n_family_cfg(s.cfg, it["family"]) == 0:
        ev = f"{it['family']} 族未配置任何关节（n=0），空族自动跳过"
        return "SKIP", ev
    missing = [k for k in it.get("requires_args", ()) if not getattr(s.args, k, None)]
    if missing:
        ev = (f"未提供 --{'/'.join(missing)}（该值由子类定义，须显式指定后方可测试）")
        return "SKIP", ev
    if it["needs"]:
        print(f"执行前会自动补齐：{_describe_needs(it['needs'])}")
    if it["group"] not in ("init", "connect", "read"):
        if (not sys.stdin.isatty() and not s.args.gui) or s.args.confirm_connection:
            return "SKIP", "仅限现场人工执行"
        tip = "将改写零位标定" if num == 38 else "可能改变设备状态或引起运动"
        ans = input(f"⚠ {tip}。输入 yes 执行本项及其前置操作（回车跳过，q 退出） ").strip().lower()
        if ans == "q":
            return "QUIT", "人工退出"
        if ans != "yes":
            return "SKIP", "未确认执行"
    status, actions, reason = _prefill(s, it["needs"])
    if status == "fail":
        ev = f"前置补齐失败：{'；'.join(actions) or '（无）'}——{reason}"
        return "FAIL", ev
    if status == "skip":
        ev = f"前置不可用：{reason}"
        return "SKIP", ev
    if actions:
        print(f"（已自动补齐前置：{'；'.join(actions)}）")
    if it.get("preview"):
        # 运动参数预览 + 二次确认：前置就绪后列出当前/期望值，用户确认才发送
        s.preview.clear()
        try:
            it["preview"](s)
        except Exception as e:
            return "FAIL", f"预览失败，停止发送：{e}"
        if not sys.stdin.isatty() and not s.args.gui:
            ans2 = "skip"
        else:
            ans2 = input("⚠ 以上为即将下发的运动参数，输入 yes 执行发送（回车/s=跳过  q=退出）: ").strip().lower()
        if ans2 in ("q", "quit", "退出"):
            ev = "用户在预览后退出（q）"
            return "QUIT", ev
        if ans2 != "yes":
            ev = "用户在预览后跳过发送"
            return "SKIP", ev
    verdict, evidence = it["fn"](s)
    if verdict == "PASS" and it.get("hold") and (sys.stdin.isatty() or s.args.gui):
        print(evidence)
        input("观察完毕后按回车，脚本将尝试失能并断开连接 ")
    return verdict, evidence


def _cleanup(s: Session) -> list[str]:
    """断开已连接的设备并关闭实例。继续清理其他资源，同时保留失败原因。"""
    errors = []
    b, s.b = s.b, None
    if b is None:
        return errors
    for fam in ("arm", "end"):
        try:
            if getattr(b, f"is_connected_{fam}") is True:
                i0 = _mark()
                getattr(b, f"disconnect_{fam}")()
                if getattr(b, f"is_connected_{fam}") is not False or _disable_failed(_since(i0)):
                    errors.append(f"{fam} 失能或断开失败，请现场核实")
        except Exception as exc:
            errors.append(f"disconnect_{fam} 异常：{exc}")
    try:
        b.close()
    except Exception as exc:
        errors.append(f"close 异常：{exc}")
    return errors


def print_list():
    print("Backend 子类测试验证项清单（编号=两位数十位组+序号，按风险递进；arm/end 对称覆盖）")
    print("=" * 68)
    for it in sorted(ITEMS, key=lambda x: x["num"]):
        tag = "　★极高危：仅显式 --step=编号 执行，不含于 ctrl/online/all" if it["risk"] == "极高" else ""
        print(f"[{it['num']:02d}] {it['name']}｜组={it['group']}｜风险={it['risk']}{tag}")
        print(f"      目的：{it['purpose']}")
    print("=" * 68)
    print("组名：init / connect / read / ctrl / motion / error。数字只选择单项。")
    print("复合组：offline=init（--step 缺省）｜online=真机全组（不含 38）｜all=offline+online（不含 38）")
    print("连接时设置默认模式，可能写入增益。断开时可能失能。控制、运动和清错只限现场人工执行。")
    print("参数项须 --param，末端动作须 --action。SKIP 表示未验证。")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backend 子类接入测试，默认仅离线检查。", allow_abbrev=False)
    p.add_argument("--list", action="store_true", help="列出测试项，不执行测试")
    p.add_argument("--sub", "--backend", help="REGISTRY 中的后端注册名，如 backend_rebot_arm_b601_dm")
    p.add_argument("--step", default="offline", help="编号或组名，逗号分隔。默认 offline，详见 --list")
    p.add_argument("--config", help="指定型号 YAML 文件，backend.name 必须与注册名一致")
    p.add_argument("--param", help="项目 23、37 的参数键")
    p.add_argument("--action", help="项目 44 的末端动作名，多个用逗号分隔")
    p.add_argument("--confirm-connection", action="store_true",
                   help="现场已确认安全并允许设默认模式、写增益和断开时失能。仅限用户明确要求 Agent 执行的连接与读取测试")
    p.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--gui", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def _check_access(args: argparse.Namespace, nums: list[int], cfg: dict) -> None:
    """先检查完整选项组合，再构造实例。混入人工项时整条自动命令都不能执行。"""
    online = set(nums) - set(GROUPS["offline"])
    if not online:
        if args.confirm_connection:
            raise _UsageError("离线测试无需 --confirm-connection")
        return
    if not _n_family_cfg(cfg, "arm"):
        raise _UsageError("真机测试需要完整的型号配置和本体关节列表")
    if args.confirm_connection:
        if not online.issubset(GROUPS["connect"] + GROUPS["read"]):
            raise _UsageError("--confirm-connection 仅允许连接和读取，其他项目由现场人员在终端运行")
    elif not sys.stdin.isatty() and not args.gui:
        raise _UsageError("未经现场确认，拒绝连接。控制、运动和清错必须由现场人员在终端运行")


def cli_main(argv=None) -> int:
    args = parse_args(argv)
    if args.list:
        print_list()
        return 0
    if not args.sub:
        print("请用 --sub 指定后端注册名，或用 --list 查看测试项", file=sys.stderr)
        return 2
    cls = REGISTRY.get(args.sub)
    if not isinstance(cls, type) or not issubclass(cls, Backend) or cls is Backend:
        print(f"[00] FAIL —— {args.sub!r} 未注册为 Backend 子类，可用注册名：{sorted(REGISTRY)}")
        return 1
    args.action = [a.strip() for a in (args.action or "").split(",") if a.strip()]
    try:
        nums = resolve_steps(args.step)
        cfg, cfg_path = load_cfg(args)
        _check_access(args, nums, cfg)
    except _UsageError as exc:
        print(f"用法错误：{exc}", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    s = Session(cls, cfg, args, cfg_path)
    print(f"后端：{cls.__name__}（{args.sub}）  配置：{cfg_path or '未创建'}")
    print(f"测试项：{[f'{n:02d}' for n in nums]}")
    if any(n not in GROUPS["offline"] for n in nums):
        for fam in _both_fams(s):
            section = cfg[fam]
            print(f"{fam}：通道 {section.get('channel')}，{_n_family_cfg(cfg, fam)} 关节，"
                  f"默认模式 {section.get('default_mode', 'mit')}")
        print("⚠ 连接会设置默认模式，可能写增益，断开时可能失能。请确认设备、支撑、急停和工作区安全。")
        if not args.confirm_connection and input("现场人员输入 yes 允许以上操作，其他输入退出 ").strip() != "yes":
            print("未确认，未连接硬件")
            return 2

    _cap.msgs.clear()
    _pkg_logger.addHandler(_cap)
    results = []
    interrupted = False
    try:
        for num in nums:
            it = _BY_NUM[num]
            if interrupted:
                verdict, evidence = "SKIP", "已中断"
            elif "FAIL" in results and it["group"] != "init":
                verdict, evidence = "SKIP", "前项失败，停止后续真机测试"
            else:
                try:
                    i0 = _mark()
                    verdict, evidence = run_item(it, s)
                    if _disable_failed(_since(i0)):
                        verdict, evidence = "FAIL", f"{evidence}；失能失败，请现场核实"
                except (KeyboardInterrupt, EOFError):
                    verdict, evidence = "QUIT", "人工中断"
                except Exception as exc:
                    verdict, evidence = "FAIL", f"{type(exc).__name__}: {exc}"
                # 每个人工项结束（含取消发送）都断开，避免带着使能状态等待下一项。
                if it["group"] in ("ctrl", "motion", "error"):
                    errors = _cleanup(s)
                    if errors:
                        verdict, evidence = "FAIL", "；".join([evidence, *errors])
                if verdict == "QUIT":
                    verdict, interrupted = "SKIP", True
            print(f"[{num:02d}] {verdict} —— {evidence}")
            results.append(verdict)
    finally:
        errors = _cleanup(s)
        _pkg_logger.removeHandler(_cap)
        if errors:
            print("收尾 FAIL —— " + "；".join(errors))
            results.append("FAIL")
    n_fail = results.count("FAIL")
    n_skip = results.count("SKIP")
    print(f"SUMMARY: total={len(results)} pass={results.count('PASS')} fail={n_fail} skip={n_skip}")
    if n_skip:
        print("SKIP 项尚未验证，请核实原因并补测适用项。")
    return 1 if n_fail else 0


main = cli_main


def _gui_args(values: dict[str, str]) -> list[str]:
    args = []
    for key in ("sub", "step", "config", "param", "action"):
        if values.get(key):
            args.extend([f"--{key}", values[key]])
    if values.get("confirm", "").lower() in ("yes", "true", "1"):
        args.append("--confirm-connection")
    return args


def gui_main() -> int:
    """启动后端测试窗口，用 --gui 子进程执行本脚本并接收交互确认。"""
    from PySide6.QtCore import QProcess, Qt
    from PySide6.QtWidgets import (
        QApplication, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
        QPushButton, QPlainTextEdit, QVBoxLayout, QWidget,
    )

    fields = [
        ("后端注册名 --sub", "sub", "backend_rebot_arm_b601_dm"),
        ("测试组或编号 --step", "step", "offline"),
        ("配置文件 --config", "config", ""),
        ("参数名 --param", "param", ""),
        ("末端动作 --action", "action", ""),
        ("连接读取已获现场许可", "confirm", ""),
    ]
    defaults = {key: default for _, key, default in fields}
    raw = sys.argv[1:]
    for index, token in enumerate(raw):
        if token == "--confirm-connection":
            defaults["confirm"] = "yes"
            continue
        if token == "--backend":
            token = "--sub"
        if not token.startswith("--"):
            continue
        key = token[2:]
        if key in defaults and index + 1 < len(raw) and not raw[index + 1].startswith("--"):
            defaults[key] = raw[index + 1]

    class TestWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("JoyArm 后端测试")
            self.resize(1050, 720)
            self.process = QProcess(self)
            self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            self.process.readyRead.connect(self._read_output)
            self.process.finished.connect(self._finished)
            self.edits: dict[str, QLineEdit] = {}

            root = QWidget()
            layout = QVBoxLayout(root)
            form = QFormLayout()
            for label, key, _default in fields:
                edit = QLineEdit(defaults[key])
                edit.setPlaceholderText(defaults[key] or label)
                self.edits[key] = edit
                form.addRow(QLabel(label), edit)
            layout.addLayout(form)

            buttons = QHBoxLayout()
            self.run_button = QPushButton("运行测试")
            self.stop_button = QPushButton("停止进程")
            self.stop_button.setEnabled(False)
            self.run_button.clicked.connect(self._run)
            self.stop_button.clicked.connect(self._stop)
            buttons.addWidget(self.run_button)
            buttons.addWidget(self.stop_button)
            for text, payload in (("发送 yes", "yes"), ("跳过", "s"), ("退出", "q")):
                button = QPushButton(text)
                button.clicked.connect(lambda _checked=False, value=payload: self._send(value))
                buttons.addWidget(button)
            layout.addLayout(buttons)

            self.status = QLabel("填写参数后运行。窗口会同步显示 CLI 终端输出。")
            self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(self.status)
            self.output = QPlainTextEdit()
            self.output.setReadOnly(True)
            self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            layout.addWidget(self.output, 1)
            self.setCentralWidget(root)

        def _run(self):
            if self.process.state() != QProcess.ProcessState.NotRunning:
                return
            values = {key: edit.text().strip() for key, edit in self.edits.items()}
            args = [str(Path(__file__).resolve()), "--gui", *_gui_args(values)]
            command = "$ " + " ".join([sys.executable, *args])
            print(command, flush=True)
            self.output.appendPlainText(command)
            self.process.start(sys.executable, args)
            self.run_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.status.setText("测试运行中。可用按钮回复终端中的 yes、s 或 q 提示。")

        def _read_output(self):
            data = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
            if data:
                print(data, end="", flush=True)
                self.output.appendPlainText(data.rstrip("\n"))

        def _send(self, value: str):
            if self.process.state() == QProcess.ProcessState.Running:
                self.process.write((value + "\n").encode())

        def _stop(self):
            if self.process.state() != QProcess.ProcessState.NotRunning:
                self._send("q")
                self.process.terminate()
                if not self.process.waitForFinished(1500):
                    self.process.kill()

        def _finished(self, code: int, _status):
            self.run_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.status.setText(f"测试进程结束，退出码 {code}。")

        def closeEvent(self, event):
            self._stop()
            event.accept()

    app = QApplication.instance() or QApplication(sys.argv)
    window = TestWindow()
    window.show()
    app.exec()
    return 0


if __name__ == "__main__":
    if any(flag in sys.argv for flag in ("--headless", "--gui", "--help", "--list")):
        sys.exit(cli_main())
    sys.exit(gui_main())
