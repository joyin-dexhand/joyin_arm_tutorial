"""
==============================================================================
trajectory 轨迹规划测试（GUI / --headless 双形态）
==============================================================================
【功能概要】
    轨迹规划域的离线测试工具，不连硬件即可运行，两形态共用同一批检查函数、结论一致；
    被测成员遍历 REGISTRY 全部注册名（新注册成员自动纳入契约检查与结论表）：
      - GUI 形态（默认，给人看）：
          启动即完成全部检查并填「边界与对比结论表」（检查与「计算」输入解耦，此后不重跑）；
          右侧选规划器（REGISTRY 成员下拉）+ 输入目标 TrajFrame 帧（q/dq/ddq 与时长 T），
          点「计算」自当前 t 规划并采样至目标帧终点 t：
            三维图绘制末端位置轨迹与沿程姿态轴架（整条 T 矩阵轨迹），
            关节位置/速度/加速度三组曲线分组其下（T_min 拓展段以灰虚线标出请求到达时刻）；
          左侧 3D 视图与曲线游标按当前时间戳实时回放；起点链式衔接——上段终点即本段起点。
      - headless 形态（--headless，给 agent 看）：纯命令行，不创建窗口与 3D 视图，
          按 ①~⑥ 分节打印检查明细，末节「分析结论」给出结论表与断言统计，退出码 0 全过 / 1 有未过。

【原理简介】
    规划器把"带到达时刻的目标"加工成随时间变化的参考轨迹：plan(arm, target) 结合机械臂当前状态
    算出轨迹并缓存于对象内，sample(t) 按绝对时刻取回该时刻的轨迹帧 TrajFrame。六节检查：
      ① 测试环境：型号加载与成员清单；
      ② 通用契约：REGISTRY 全成员逐个构造（已选配走 yaml 条目参数、未选配走缺省无参），
         每成员断言未规划先采样抛错、单帧 plan 返 True、采样全有限、终点保持、
         无效目标受控、多帧告警去重；
      ③ direct 专属：逐域透传、拷贝隔离、无效回退、告警去重与复位；
      ④ cubic/quintic/trapezoid 专属：cubic 四边界与导数自洽；quintic 六边界（含非零端加速度）与辛普森型导数自洽；
         trapezoid 四边界、密网格限速、加速度三值、四情形定向、T_min 拓展与 v_max 卡位、位移面积恒等；
         多路点三实现专属：cubic_heuristic 路点精确经过 + 拼接速度启发式公式 + 独立重算 C¹；
         smooth_poly 起末三要素 + 路点精确 + 外推恒等式 C¹/C²；multi_trapezoid 起末 (q,dq) +
         逐关节限速 + ddq 三值 + 中间路点滑过偏差公式 + 不可行停-走回退 + 逐关节 v_max；
      ⑤ direct×cubic 同目标并排对比；
      ⑥ 分析结论：成员 × 契约项结论表 + 四实现行为对照表。
    起点取自 arm.get_state_arm() 的 (q, dq)（离线真机该接口返回 None），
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
    GUI 形态：控制台打印域信息与检查汇总后弹出窗口，左侧 3D 按当前时刻实时回放，
        右侧三维末端位姿轨迹 + 关节 θ/θ̇/θ̈ 曲线组与结论表填好。
    headless 形态：①~⑥ 六节控制台输出 + 分析结论表 + 断言统计行，退出码 0 = 全部通过。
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
from joyarm_core import JointState, Pose, TrajFrame, joyArm, listArm  # 数据类 + 离线创建入口 + 型号清单
from joyarm_core.robotics.trajectory import REGISTRY, TrajPlanner  # 轨迹域：注册表（被测成员来源）+ 基类
from joyarm_core.utils.limits import rand_within_limits  # 软限位内随机采样（显式传 rng 可复现）

# ============================================================
# 全局常量（规模/种子/阈值可微调；种子仅用本域号段 2060~2069）
# ============================================================
T_DEMO = 2.0                                             # 默认 cubic 段时长 T（s）：目标时刻 = 规划时刻 + T
T_MIN_INPUT = 0.1                                        # GUI 输入 T 下限（s）：过短则 plan 前已过期
T_MAX_INPUT = 30.0                                       # GUI 输入 T 上限（s）：控制 3D 回放时长
N_SAMPLE = 10                                            # [t0, t0+T] 均匀分段数（序列 11 点 + 1 行越末钳位行）
DQ0_DEMO = 0.05                                          # 规划起点关节速度 dq0（rad/s，全关节同值）
DQ1_DEMO = 0.02                                          # 目标终点关节速度 dq1（rad/s，全关节同值）
DDQ0_DEMO = 0.08                                         # quintic 规划起点关节加速度 ddq0（rad/s²，全关节同值）
DDQ1_DEMO = -0.04                                        # quintic 目标终点关节加速度 ddq1（rad/s²，全关节同值）
BOUND_TOL = 1e-9                                         # 边界约束/导数自洽/限速超速的最大绝对误差（解析解应机器精度）
HOLD_TOL = 1e-6                                          # 终点保持最大绝对误差（同 robotics_check TOL_TRAJ_END 口径）
HOLD_OFFSETS = (10.0, 60.0)                              # 超末保持检查的采样偏移（s，相对 t0+T）
N_RAND_CASE = 20                                         # 随机用例组数（direct 透传 / cubic 边界 / quintic 六约束 / 梯形性质 / 多路点三实现各一批）
SEED_DIRECT_RAND = 2060                                  # direct 随机单帧四域透传的种子
SEED_CUBIC_BOUND = 2061                                  # cubic 随机起终点四边界约束的种子
SEED_CUBIC_DERIV = 2062                                  # cubic 随机段导数自洽（dq/ddq）的种子
SEED_QUINTIC_BOUND = 2063                                # quintic 随机起终点六边界约束（含非零端加速度）的种子
SEED_QUINTIC_DERIV = 2064                                # quintic 随机段导数自洽（dq/ddq）的种子
SEED_TRAPEZOID_RAND = 2065                               # trapezoid 随机段全套性质 + 位移面积恒等的种子
SEED_CUBIC_HEUR_RAND = 2067                              # cubic_heuristic 随机多路点（路点/拼接速度/C¹）的种子
SEED_SMOOTH_POLY_RAND = 2068                             # smooth_poly 随机多路点（三要素/路点/C²）的种子
SEED_MULTI_TRAP_RAND = 2069                              # multi_trapezoid 随机多路点（待用号段，定向检查为主）的种子
DQ_RAND_MAX = 0.5                                        # 随机用例起终点速度幅值上限（rad/s，均匀 ±；梯形须 < min(v_max)）
DDQ_RAND_MAX = 1.0                                       # 随机用例起终点加速度幅值上限（rad/s²，均匀 ±）
T_RAND_RANGE = (0.5, 3.0)                                # 随机用例段时长范围（s，均匀；梯形可被 T_min 拓展）
TRAP_GRID_N = 6000                                       # 梯形密网格分段数（限速/ddq 三值/位移面积恒等共用）
AREA_TOL = 1e-6                                          # 位移面积恒等（θ̇ 梯形数值积分 ≈ q1−q0）容差（折点误差 O(a·h²)）
SLIP_TOL = 1e-6                                          # 多路点梯形中间路点滑过偏差核对容差（rad）：区段起始时刻
                                                         # 受 Unix 时刻量化（ulp≈2⁻²²s）影响，位置误差 ~ v_max·ulp
REPLAY_HZ = 30                                           # GUI 3D 回放采样率（Hz）：每帧 sample(t)→display(q)
REPLAY_HOLD = 0.5                                        # 回放到达（τ=1）后再保持的时长（s）
N_PLOT_SAMPLE = 200                                      # 「计算」后 [t0, t_end] 曲线采样点数（绘制密度）
N_POSE_FRAME = 15                                        # 三维位姿图沿程姿态轴架个数（等距取点，含起终）
POSE_FRAME_SCALE = 0.08                                  # 姿态轴架臂长 = 轨迹最大边长 × 此比例（自适应尺度）
ROW_H = 26                                               # 表格固定行高（px）：表高 = 表头 + 行数 × 行高
CONFIG_DIR = Path(__file__).resolve().parents[1] / "joyarm_core" / "config"  # 型号 yaml 目录（构造参数来源）
PACING_KEYS = ("name", "plan_hz", "ctrl_hz")             # yaml 条目中不传构造器的键：选型名 + 起搏键
CORE_LOGGER = "joyarm_core"                              # 包级 logger：各规划器模块 logger 均在其下（含新成员）
DIRECT_NAME = "single_joint_direct_traj_planner"         # 域内既有实现·单帧直传的注册名（③⑤ 专属节点名）
CUBIC_NAME = "single_joint_cubic_traj_planner"           # 域内既有实现·三次多项式的注册名（④⑤ 专属节点名）
QUINTIC_NAME = "single_joint_quintic_traj_planner"       # 域内既有实现·五次多项式的注册名（④ 专属节点名）
TRAPEZOID_NAME = "single_joint_trapezoid_traj_planner"   # 域内既有实现·梯形速度规划的注册名（④ 专属节点名）
CUBIC_HEURISTIC_NAME = "multi_joint_cubic_heuristic_traj_planner"   # 域内既有实现·多路点速度启发式三次拼接的注册名（④ 专属节点名）
SMOOTH_POLY_NAME = "multi_joint_smooth_poly_traj_planner"           # 域内既有实现·多路点加速度平滑拼接的注册名（④ 专属节点名）
MULTI_TRAPEZOID_NAME = "multi_joint_trapezoid_traj_planner"         # 域内既有实现·多路点抛物线过渡拼接的注册名（④ 专属节点名）
MULTI_WAYPOINT_NAMES = {SMOOTH_POLY_NAME, MULTI_TRAPEZOID_NAME}     # 多路点成员（≥2 帧目标才有效，单帧回退恒定）：
                                                                      # ② 通用契约对其以两帧路点链驱动（cubic_heuristic 单帧亦有效）
IK_CUBIC_NAME = "single_cart_ik_cubic_traj_planner"     # 域内既有实现·位姿 IK + 关节三次的注册名（④ 专属节点名）
LINE_SLERP_NAME = "single_cart_line_slerp_traj_planner" # 域内既有实现·位置直线 + 姿态球面插值的注册名（④ 专属节点名）
CART_GOAL_NAMES = {IK_CUBIC_NAME, LINE_SLERP_NAME}      # 笛卡尔位姿目标成员：② 通用契约以 pose 目标驱动、终点保持
                                                        # 比对 pose 位置（ik_cubic 的 q 终点是 IK 解、非输入 q）
CART_POSE_NAMES = {LINE_SLERP_NAME}                     # 纯末端输出成员：q 恒 None，采样合规走 pose/twist 口径

TRAJFRAME_FIELDS = (                                     # ① TrajFrame 九字段表（utils/types.py）
    ("time", "float", "绝对时间戳（Unix 秒）"), ("pose", "Pose", "末端位姿参考（笛卡尔任务）"),
    ("twist", "Twist", "末端速度参考"), ("accel", "Accel", "末端加速度参考"),
    ("wrench", "Wrench", "末端力/力矩参考"), ("q", "ndarray (n,)", "关节位置参考（rad）"),
    ("dq", "ndarray (n,)", "关节速度参考（rad/s）"), ("ddq", "ndarray (n,)", "关节加速度参考（rad/s²）"),
    ("tau", "ndarray (n,)", "前馈力矩参考（N·m）"),
)
CONCLUSION_ROWS = (                                      # ⑥ 九实现行为逐项对照（与检查项一一对应）
    ("单帧目标", "任意时刻逐域透传 q/dq/ddq/tau（缺失 None）", "[t0,t0+T] 三次多项式平滑过渡，τ=1 精确到达",
     "[t0,t0+T] 五次多项式平滑过渡，τ=1 精确到达（加速度连续）", "匀变速-巡航-匀变速三区段过渡，τ=1 精确到达",
     "单帧即 N=2 退化：单段三次精确到达（多帧为路点链拼接）",
     "单帧 <2 无效：回退恒定 home（≥2 帧路点链拼接）", "单帧 <2 无效：回退恒定 home（≥2 帧路点链拼接）",
     "位姿先 IK 成关节目标，再关节三次平滑过渡，τ=1 精确到达",
     "位置直线 + SLERP 姿态各配三次时间律，τ=1 精确到达（起点投影衔接）"),
    ("目标时刻 t", "忽略（不参与 plan 计算）", "决定 T = t − 规划时刻 与过渡节奏", "同 cubic（六约束定节奏）",
     "决定 T；过短无可行解则拓展为 T_min（宁迟到不超限）",
     "各帧绝对到达时刻定各段时长（非严格递增/首帧过期即无效）", "同 cubic_heuristic（首帧须晚于当前时刻）",
     "同 cubic_heuristic；回退段过短拓展至 T_min（宁迟到不超限）",
     "决定 T = t − 规划时刻（关节三次节奏）", "决定 T（直线与 SLERP 各配三次时间律）"),
    ("无效目标", "回退恒定 home 且三域置 None，plan 仍返回 True", "零系数退化段恒保持 home，plan 仍返回 True",
     "零系数退化段恒保持 home，plan 仍返回 True", "零速度退化段恒保持 home，plan 仍返回 True",
     "零系数退化段恒保持 home，plan 仍返回 True", "零阶退化段恒保持 home，plan 仍返回 True",
     "零速退化段恒保持 home，plan 仍返回 True",
     "回退恒定 q_home（pose 定值同步），plan 仍返回 True",
     "回退恒定当前末端位姿（零速度），plan 仍返回 True"),
    ("过期目标", "无时间概念，行为与单帧相同", "不规划多项式，恒定发布目标 q1（dq=0）",
     "不规划多项式，恒定发布目标 q1（dq=ddq=0）", "不规划梯形段，恒定发布目标 q1（dq=0）",
     "首帧过期视为无效：回退恒定 home", "首帧过期视为无效：回退恒定 home", "首帧过期视为无效：回退恒定 home",
     "不规划多项式，恒定发布 IK 解 q1（dq=0）", "不规划插值，恒定发布目标位姿（零速度）"),
    ("超末采样", "恒为目标帧（四域不变）", "τ 钳位到 1，保持末端状态 (q1, dq1)", "钳位保持末端状态 (q1, dq1, ddq1)",
     "钳位保持末端状态 (q1, dq1)", "钳位保持末段末端 (q1, dq1)", "钳位保持末端 (q1, dq1, ddq1)",
     "t≥t_end 保持末端 (q1, 末速)", "钳位保持末端状态 (q1, dq1) + pose 定值",
     "钳位保持末端位姿与零速度"),
    ("多帧目标", "告警一次 + 回退 home，单帧规划后复位", "同左（同一语义）", "同左（同一语义）", "同左（同一语义）",
     "多帧即正常语义：路点链速度启发式拼接（C¹）", "多帧即正常语义：整体联立 C² 拼接",
     "多帧即正常语义：抛物线过渡线性拼接（不可行回退停-走）",
     "告警一次 + 回退 home，单帧规划后复位", "告警一次 + 回退当前位姿，单帧规划后复位"),
    ("未规划先采样", "RuntimeError", "RuntimeError", "RuntimeError", "RuntimeError", "RuntimeError",
     "RuntimeError", "RuntimeError", "RuntimeError", "RuntimeError"),
    ("适用场景", "高频目标帧直传流（限速交电机与 backend）", "带到达时刻的单段平滑运动",
     "端加速度受控/需衔接的平滑运动", "显式限速 v_max、限加速度 a 的运动",
     "多路点关节空间过渡（速度连续即可）", "多路点需加速度连续的平稳拼接",
     "多路点显式限速 v_max、限加速度 a 的拼接运动",
     "只管到达目标位姿、不要求末端路径形状", "末端走直线且姿态平滑转动（插入、擦拭、工具换向等）"),
)
CONTRACT_ITEMS = (                                       # ②⑥ 通用契约 7 项（列名, 判据）：顺序即每成员断言顺序
    ("构造", "型号 yaml 已配置则用其条目参数（剥离起搏键），否则缺省无参；构造成功且为 TrajPlanner 实例"),
    ("未规划先采样", "未 plan 先 sample 抛 RuntimeError"),
    ("有效目标 plan", "有效目标 plan 返回 True（单帧；多路点成员 single 帧无效，改以两帧路点链驱动）"),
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

    direct 的 plan 只读 home_arm；读起点型规划器（cubic/trapezoid）另调 get_state_arm() 取
    (q, dq)（quintic 再经 getattr(st,"ddq") 取起点加速度）——离线真机该接口返回 None，
    故以本替身向全部被测成员提供确定起点。
    """

    def __init__(self, home_arm, kin=None) -> None:
        """以真实 home 位形构造替身：当前状态置于 home、零速度。

        :param kin: 离线 JoyArm 对象（提供 solve_fkine/solve_ikine/get_jac 运动学门面转发；
                    笛卡尔成员的 plan 起点/IK 依赖它，两构造处均传入）。
        """
        self.home_arm = np.asarray(home_arm, dtype=float).copy()  # home 位形（无效目标回退基准）
        self._st = JointState(q=self.home_arm.copy(), dq=np.zeros_like(self.home_arm))  # 状态快照
        self._kin = kin                                   # 运动学门面来源（None 时转发方法不可用）

    def get_state_arm(self) -> JointState:
        """返回内部关节状态快照（读起点型规划器的 plan 以其 q/dq[/ddq] 为起点）。"""
        return self._st

    def solve_fkine(self, q=None):
        """正运动学转发（q 缺省取替身当前位形——与 JoyArm 同名门面的缺省语义一致）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.solve_fkine：未注入运动学门面（kin=None）")
        return self._kin.solve_fkine(self._st.q if q is None else q)

    def solve_ikine(self, pose, q0=None):
        """逆运动学转发（q0 缺省取替身当前位形，规避离线真机无快照）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.solve_ikine：未注入运动学门面（kin=None）")
        return self._kin.solve_ikine(pose, q0=self._st.q if q0 is None else q0)

    def get_jac(self, q=None):
        """雅可比转发（q 缺省取替身当前位形）。"""
        if self._kin is None:
            raise RuntimeError("traj_test.py - StubArm.get_jac：未注入运动学门面（kin=None）")
        return self._kin.get_jac(self._st.q if q is None else q)

    def set_state(self, q, dq, ddq=None) -> None:
        """设定替身当前状态：位形 q、关节速度 dq，可选关节加速度 ddq（quintic 起点）。

        真机 JointState 无 ddq 字段，quintic 的 plan 以 getattr(st,"ddq",None) 读取、缺省取 0；
        JointState 为无 slots 的 dataclass，可直接在其快照上动态挂/删 ddq 属性——ddq=None 时
        删除已挂属性即还原「真机无该字段」形态，保证各检查的起点口径确定。
        """
        self._st.q = np.asarray(q, dtype=float).copy()
        self._st.dq = np.asarray(dq, dtype=float).copy()
        if ddq is None:
            if hasattr(self._st, "ddq"):
                del self._st.ddq                     # 还原无该字段的真机形态（quintic 缺省取 0）
        else:
            self._st.ddq = np.asarray(ddq, dtype=float).copy()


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

    合规 = TrajFrame、time 有限；关节侧 q 为 (n,) 有限数组（dq/ddq/tau 允许 None，非 None 者同 q 口径），
    或笛卡尔侧 q 为 None 且 pose/twist 各分量（position(3,)/orientation(4,)/linear(3,)/angular(3,)）有限。
    """
    if not isinstance(fr, TrajFrame):
        return f"返回 {type(fr).__name__}（非 TrajFrame）"
    if fr.time is None or not np.isfinite(float(fr.time)):
        return "time 缺失或非有限"
    if fr.q is None:
        # 笛卡尔帧（纯末端输出成员，如 line_slerp）：位姿与速度参考须形状正确且有限
        if fr.pose is None:
            return "q 与 pose 均为 None"
        cart_fields = (("pose.position", fr.pose.position, (3,)),
                       ("pose.orientation", fr.pose.orientation, (4,)),
                       ("twist.linear", None if fr.twist is None else fr.twist.linear, (3,)),
                       ("twist.angular", None if fr.twist is None else fr.twist.angular, (3,)))
        for name, val, shape in cart_fields:
            if val is None:
                return f"{name} 为 None"
            arr = np.asarray(val, dtype=float)
            if arr.shape != shape:
                return f"{name} 形状 {arr.shape} ≠ {shape}"
            if not bool(np.all(np.isfinite(arr))):
                return f"{name} 含非有限值"
        return ""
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
    multi = name in MULTI_WAYPOINT_NAMES                 # 多路点成员：单帧为无效目标（回退恒定），改用两帧链
    cart = name in CART_GOAL_NAMES                       # 笛卡尔位姿目标成员：目标与终点保持均走 pose 口径
    checks = [expect_raise(f"{name}：未 plan 先 sample 抛 RuntimeError", RuntimeError,
                           lambda: inst.sample(time.time()))]
    # 有效目标：起点置 (home, 0)，目标 (q_goal, dq1) 于 T 秒后到达；多路点成员（smooth_poly/
    # multi_trapezoid 单帧无效）改发两帧链（中途 (home+q_goal)/2 于 T/2、终点 (q_goal, dq1) 于 T）；
    # 笛卡尔位姿目标成员改发 pose 目标（pose_goal = fkine(q_goal)，终点保持比对 pose 位置）。
    # 对梯形成员核过：demo 目标（偏移 ≤0.30 rad）在 T_DEMO=2.0s 下逐关节 T_min ≈0.20~0.49s、
    # 软限位内最坏 |Δθ| 也就 T_min≈2.02s——均 ≪ T+10s 保持窗，不触发 T_min 拓展，
    # 「终点保持 +10s」不会被「宁迟到」语义误红，故此输入无需对成员放宽目标时刻。
    stub.set_state(home, np.zeros(n))
    t_pre = time.time()                                  # 锚定时刻（plan 之前捕获）
    pose_goal = stub.solve_fkine(np.asarray(q_goal, float)) if cart else None   # 笛卡尔目标位姿
    item = f"{name}：{'两帧' if multi else '单帧'}有效目标 plan 返回 True"
    try:
        goal_tgt = ([TrajFrame(time=t_pre + 0.5 * T, q=(np.asarray(home, float) + q_goal) / 2.0),
                     TrajFrame(time=t_pre + T, q=q_goal, dq=dq1)] if multi
                    else TrajFrame(time=t_pre + T, pose=pose_goal) if cart
                    else TrajFrame(time=t_pre + T, q=q_goal, dq=dq1))
        ret = inst.plan(stub, goal_tgt)
        checks.append(record(item, ret is True, f"plan={ret!r}", f"返 {ret!r}"))
    except Exception as e:                               # plan 抛错：记未通过，后项自然判定
        checks.append(record(item, False, f"plan 抛 {type(e).__name__}：{brief(e, 56)}",
                             f"抛 {type(e).__name__}"))
    # 采样序列：[t_pre, t_pre+T] 均匀网格 + 越末 1 点，逐帧判合规
    grid = (*np.linspace(0.0, T, N_SAMPLE + 1), T + HOLD_OFFSETS[0])
    faults = []
    for off in grid:
        fault = sample_fault(inst, t_pre + float(off), n)
        if fault:
            faults.append(f"t−t₀={off:.2f}s：{fault}")
    detail = f"首个不合规 {faults[0]}" if faults else f"T={T:g}s，q 与非 None 的 dq/ddq/tau 均为 (n,) 有限"
    checks.append(record(f"{name}：有效目标采样序列全有限（{N_SAMPLE + 1} 点网格 + 越末 1 点）",
                         not faults, detail, f"{len(grid) - len(faults)}/{len(grid)} 帧"))
    # 终点保持：到达时刻 t_pre+T 之后按 HOLD_OFFSETS 采样，与目标的偏差 ≤ HOLD_TOL
    # （关节成员比 q；笛卡尔位姿目标成员比 pose 位置——ik_cubic 的 q 终点是 IK 解、非输入 q）
    offs = "/".join(f"+{off:.0f}s" for off in HOLD_OFFSETS)
    if cart:
        item = f"{name}：到达时刻后保持终点（pose 位置与目标偏差 ≤ {HOLD_TOL:.0e}）"
        ref, pick = pose_goal.position, lambda fr: fr.pose.position
    else:
        item = f"{name}：到达时刻后保持终点（q 与目标 q 偏差 ≤ {HOLD_TOL:.0e}）"
        ref, pick = q_goal, lambda fr: fr.q
    try:
        err = float(np.max([max_err(pick(inst.sample(t_pre + T + off)), ref)   # np.max：NaN 不被 max 吞掉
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
# 检查 ④（之一）：cubic 三次多项式（域内既有实现，按注册名点名）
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
    # 采样序列：归一化 τ 网格（τ = 耗时/T ∈ [0,1]）锚定 plan 前时刻 t_pre（内部 t0 ≥ t_pre，首行被钳位到 τ=0）
    stub.set_state(q0, dq0)
    p = cls()
    t_pre = time.time()
    p.plan(stub, TrajFrame(time=t_pre + T, q=q_goal, dq=dq1))
    seq = []
    for off in np.linspace(0.0, T, N_SAMPLE + 1):
        fr = p.sample(t_pre + float(off))
        seq.append((f"{off / T:.2f}", fr.q, fr.dq))
    fr_over = p.sample(time.time() + T + 1.0)
    seq.append(("钳位→1", fr_over.q, fr_over.dq))
    # 四边界约束（钳位采样得精确边界）
    fr_s, fr_e = p.sample(t_pre), p.sample(t_pre + T + 5.0)  # τ 精确为 0 / 精确为 1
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
                         f"plan={ret_e}，立即/+10s 采样 q 偏差 "
                         f"{np.max([max_err(fr_e0.q, q_goal), max_err(fr_e9.q, q_goal)]):.1e}"))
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
# 检查 ④：quintic 五次多项式（域内既有实现，按注册名点名）
# ============================================================
def check_quintic(stub: StubArm, q0, dq0, q_goal, dq1, T: float, soft, counter: _WarnCounter) -> dict:
    """quintic 全部检查：六边界、缺省取 0、超末保持、过期、无效、多帧、time 缺失、随机六约束、辛普森型导数自洽。

    本节断言的是域内既有实现 single_joint_quintic_traj_planner 的特性（六边界、缺省语义等），
    非全体成员契约——新注册成员不进本节，其检查在 ② 的通用契约。

    :param stub: 鸭子替身（起点由 set_state 设定，起点加速度经其 ddq 形参动态挂到状态快照）。
    :param q0: 起点位形；:param dq0: 起点速度；:param q_goal: 终点位形；:param dq1: 终点速度。
    :param T: 段时长（s）。
    :param soft: 软限位（随机用例采样域）。
    :param counter: 规划器告警计数器。
    :return: {"bounds": [(约束, 期望 J1, 实测 J1, 最大误差, 判定)]，"invalid": [(说明, plan 返回, 判定)]，
              "checks": [断言记录]}。
    """
    cls = REGISTRY.get(QUINTIC_NAME)
    if cls is None:                                      # 既有成员被移出注册表：显性记未通过
        return {"bounds": [], "invalid": [],
                "checks": [record(f"{QUINTIC_NAME}：仍在 REGISTRY（④ 专属节前提）", False,
                                  "注册表中无此注册名")]}
    n, home = len(stub.home_arm), stub.home_arm
    ddq0, ddq1 = np.full(n, DDQ0_DEMO), np.full(n, DDQ1_DEMO)  # 演示端加速度（均非零，验证六约束完整求解）
    checks = []
    # 六边界约束：起点动态挂非零 ddq0、目标帧带非零 ddq1（钳位采样得精确边界）
    stub.set_state(q0, dq0, ddq0)
    p = cls()
    t_pre = time.time()
    p.plan(stub, TrajFrame(time=t_pre + T, q=q_goal, dq=dq1, ddq=ddq1))
    fr_s, fr_e = p.sample(t_pre), p.sample(t_pre + T + 5.0)  # τ 精确为 0 / 精确为 1
    bounds, b_all = [], True
    for name_b, expect, actual in (("q(t0)=q0", q0, fr_s.q), ("dq(t0)=dq0", dq0, fr_s.dq),
                                   ("ddq(t0)=ddq0", ddq0, fr_s.ddq),
                                   ("q(t0+T)=q1", q_goal, fr_e.q), ("dq(t0+T)=dq1", dq1, fr_e.dq),
                                   ("ddq(t0+T)=ddq1", ddq1, fr_e.ddq)):
        err = max_err(actual, expect)
        ok = err <= BOUND_TOL
        b_all = b_all and ok
        bounds.append((name_b, float(expect[0]), float(actual[0]), err, ok))
    checks.append(record("quintic：六边界约束（位置/速度/加速度，含非零起点与目标端加速度）全部精确成立",
                         b_all, "；".join(f"{b[0]} 误差 {b[3]:.1e}" for b in bounds)
                         + f"（阈 {BOUND_TOL:.0e}）"))
    # 缺省语义两用例：目标 dq 缺省 → 末速 0（ddq 显式给定，隔离缺省项）；目标 ddq 缺省 → 末加速度 0
    p_nd = cls()
    stub.set_state(q0, dq0, ddq0)
    p_nd.plan(stub, TrajFrame(time=time.time() + 0.5, q=q_goal, ddq=ddq1))
    dq_end = p_nd.sample(time.time() + 1.0).dq
    checks.append(record("quintic：目标 dq 缺省（None）时终点速度取 0", np.allclose(dq_end, 0.0),
                         f"越末 dq 最大幅值 {max_err(dq_end, 0.0):.1e}"))
    p_na = cls()
    stub.set_state(q0, dq0, ddq0)
    p_na.plan(stub, TrajFrame(time=time.time() + 0.5, q=q_goal, dq=dq1))
    ddq_end = p_na.sample(time.time() + 1.0).ddq
    checks.append(record("quintic：目标 ddq 缺省（None）时终点加速度取 0", np.allclose(ddq_end, 0.0),
                         f"越末 ddq 最大幅值 {max_err(ddq_end, 0.0):.1e}"))
    # 超末保持：t0+T 之后 +10s / +60s 仍为 (q1, dq1, ddq1)
    hold = np.max([np.max([max_err(fr.q, q_goal), max_err(fr.dq, dq1), max_err(fr.ddq, ddq1)])
                   for fr in (p.sample(t_pre + T + off) for off in HOLD_OFFSETS)])
    checks.append(record("quintic：远超末端的任意采样恒为末端状态（含 ddq 末值）", hold <= HOLD_TOL,
                         f"+{HOLD_OFFSETS[0]:.0f}s/+{HOLD_OFFSETS[1]:.0f}s 最大偏差 {hold:.1e}（阈 {HOLD_TOL:.0e}）"))
    # 过期目标：到达时刻已过 → 恒发 q1（dq=ddq=0）
    p_exp = cls()
    ret_e = p_exp.plan(stub, TrajFrame(time=time.time() - 1.0, q=q_goal, dq=dq1, ddq=ddq1))
    fr_e0, fr_e9 = p_exp.sample(time.time()), p_exp.sample(time.time() + 10.0)
    checks.append(record("quintic：过期目标恒定发布目标 q1（dq=ddq 恒 0）",
                         ret_e is True and np.allclose(fr_e0.q, q_goal) and np.allclose(fr_e9.q, q_goal)
                         and np.allclose(fr_e9.dq, 0.0) and np.allclose(fr_e9.ddq, 0.0),
                         f"plan={ret_e}，立即/+10s 采样 q 偏差 "
                         f"{np.max([max_err(fr_e0.q, q_goal), max_err(fr_e9.q, q_goal)]):.1e}"))
    # 五类无效目标：零系数退化段恒保持 home、dq=ddq=0
    p_bad, invalid, ok_all = cls(), [], True
    for bad, why in invalid_targets(n):
        r = p_bad.plan(stub, bad)
        fr = p_bad.sample(time.time() + 10.0)
        hit = r is True and np.allclose(fr.q, home) and np.allclose(fr.dq, 0.0) and np.allclose(fr.ddq, 0.0)
        ok_all = ok_all and hit
        invalid.append((why, r, hit))
    checks.append(record("quintic：五类无效目标均回退恒定 home（dq=ddq 恒 0）", ok_all,
                         "；".join(f"{w}{'✓' if h else '✗'}" for w, _, h in invalid)))
    # 多帧目标：重复 plan 3 次告警恰一次并回退 home
    p_m = cls()
    counter.messages.clear()
    ret_m = None
    for _ in range(3):
        ret_m = p_m.plan(stub, multi_targets(home))
    fr_m = p_m.sample(time.time() + 10.0)
    checks.append(record("quintic：同一多帧目标重复 plan 3 次仅告警 1 次并回退恒定 home",
                         ret_m is True and len(counter.messages) == 1
                         and np.allclose(fr_m.q, home) and np.allclose(fr_m.dq, 0.0),
                         f"plan={ret_m}，告警 {len(counter.messages)} 次，采样 q={fmt_vec(fr_m.q)}"))
    # q 有效但 time=None：显性 ValueError
    p_v = cls()
    checks.append(expect_raise("quintic：q 有效但 time=None 抛 ValueError", ValueError,
                               lambda: p_v.plan(stub, TrajFrame(q=np.asarray(q_goal, dtype=float)))))
    # 随机起终点六边界（种子 SEED_QUINTIC_BOUND，端加速度 ±DDQ_RAND_MAX 非零纳入）
    rng = np.random.default_rng(SEED_QUINTIC_BOUND)
    worst, p_r = 0.0, cls()
    for _ in range(N_RAND_CASE):
        a0, da0, a1, da1, tr = rand_case(rng, soft, n)
        dda0 = rng.uniform(-DDQ_RAND_MAX, DDQ_RAND_MAX, n)
        dda1 = rng.uniform(-DDQ_RAND_MAX, DDQ_RAND_MAX, n)
        stub.set_state(a0, da0, dda0)
        t_r = time.time()
        p_r.plan(stub, TrajFrame(time=t_r + tr, q=a1, dq=da1, ddq=dda1))
        s, e = p_r.sample(t_r), p_r.sample(t_r + tr + 1.0)
        worst = np.max([worst, max_err(s.q, a0), max_err(s.dq, da0), max_err(s.ddq, dda0),
                        max_err(e.q, a1), max_err(e.dq, da1), max_err(e.ddq, dda1)])
    checks.append(record(f"quintic：{N_RAND_CASE} 组随机起终点六边界约束（种子 {SEED_QUINTIC_BOUND}，非零端加速度）",
                         worst <= BOUND_TOL, f"最大误差 {worst:.1e}（阈 {BOUND_TOL:.0e}）"))
    # 导数自洽（种子 SEED_QUINTIC_DERIV）：五次段 dq 为四次、ddq 为三次——辛普森型恒等式
    #（段内三点 a<m<b 含中点，另取半步外扩 ddq 两点，采样窗口 [0.1T,0.9T] 全在段内）：
    #   ddq 三次 → 辛普森精确：dq_b−dq_a = h/6·(ddq_a+4·ddq_m+ddq_b)；
    #   dq 四次 → 辛普森差四次项（系数 b4=ddq'''/24 由 ddq 三阶中心差分精确表出）：
    #   q_b−q_a = h/6·(dq_a+4·dq_m+dq_b) − h²/720·(ddq_{b+h/2}−2·ddq_b+2·ddq_a−ddq_{a−h/2})
    # 采样网格取 2 的幂次步长：Unix 时刻 ~1.7e9 的 float 格距为 2⁻²²，整数个 2⁻¹⁵ 步长的
    # 节点/间距均精确可表示（中点无舍入偏移），恒等式保持机器精度（任意 0.5*(ta+tb) 型
    # 中点在该量级有 ~1.2e-7s 舍入，会把残差抬到 ~1e-6）。
    delta = 2.0 ** -15                                   # 网格步长（s，2 的幂）：~3.05e-5
    rng = np.random.default_rng(SEED_QUINTIC_DERIV)
    worst, p_d = 0.0, cls()
    for _ in range(N_RAND_CASE):
        a0, da0, a1, da1, tr = rand_case(rng, soft, n)
        dda0 = rng.uniform(-DDQ_RAND_MAX, DDQ_RAND_MAX, n)
        dda1 = rng.uniform(-DDQ_RAND_MAX, DDQ_RAND_MAX, n)
        stub.set_state(a0, da0, dda0)
        t_r = time.time()
        p_d.plan(stub, TrajFrame(time=t_r + tr, q=a1, dq=da1, ddq=dda1))
        k = max(1, int(round(0.2 * tr / delta)))         # 半窗步数（a→m 与 m→b 各 k 步，h≈0.4T）
        t_mid = t_r + 0.5 * tr                           # 段中心锚点（= 采样中点 m；t0 与 t_r 差微秒级，窗口仍在段内）
        f_lo, fa, fm, fb, f_hi = (p_d.sample(t_mid + i * delta) for i in (-2 * k, -k, 0, k, 2 * k))
        h = 2.0 * k * delta                              # a→b 间距（整数×2 的幂，精确浮点）
        e_dq = max_err(fb.dq - fa.dq, h / 6 * (fa.ddq + 4.0 * fm.ddq + fb.ddq))
        d_ext = f_hi.ddq - 2.0 * fb.ddq + 2.0 * fa.ddq - f_lo.ddq
        e_q = max_err(fb.q - fa.q, h / 6 * (fa.dq + 4.0 * fm.dq + fb.dq) - h * h / 720.0 * d_ext)
        worst = np.max([worst, e_dq, e_q])
    checks.append(record(f"quintic：{N_RAND_CASE} 组随机段 q/dq/ddq 辛普森型积分自洽（种子 {SEED_QUINTIC_DERIV}）",
                         worst <= BOUND_TOL, f"积分恒等式最大残差 {worst:.1e}（阈 {BOUND_TOL:.0e}）"))
    stub.set_state(q0, dq0)                              # 复原起点（并清 ddq 挂载），供后续检查使用
    return {"bounds": bounds, "invalid": invalid, "checks": checks}


# ============================================================
# 检查 ④：trapezoid 梯形速度规划（域内既有实现，按注册名点名）
# ============================================================
def trapezoid_probe(p, v_ref, a_ref) -> dict:
    """已 plan 梯形实例的密网格性质探针 → 全套诊断数值。

    白盒说明：实际时长 T（可能被 T_min 拓展）与巡航速度 V、首末段归一化时长 τ1/τ3 无法从公开采样
    精确反演，此处直读发布段缓存（同库白盒测试，不构成对私有字段的接口承诺）。

    :param p: 已 plan 的梯形实例。
    :param v_ref: (n,) 巡航速度上限；:param a_ref: (n,) 加速度幅值。
    :return: {"t0","T","V","tau13","v_over","ddq_off","ts","dqs"}——v_over 为最大超速幅
        max(|dq|−v_max)（≤BOUND_TOL 即合规），ddq_off 为 ddq 距 {−a,0,+a} 的最大偏差，
        ts/dqs 为密网格时刻与速度矩阵（供位移面积恒等复用）。
    """
    t0, T, _, _, _, _, V, tau1, tau3, _, _ = p._seg     # 发布段：白盒读实际时长/巡航速度/τ1/τ3
    ts = t0 + T * np.linspace(0.0, 1.0, TRAP_GRID_N + 1)
    dqs = np.array([p.sample(float(t)).dq for t in ts])          # (k, n) 全程速度网格
    ddqs = np.array([p.sample(float(t)).ddq for t in ts])        # (k, n) 全程加速度网格
    return {"t0": t0, "T": T, "V": V.copy(), "tau13": float(np.max(tau1 + tau3)),
            "v_over": float(np.max(np.abs(dqs) - v_ref)),
            "ddq_off": float(np.max(np.minimum(np.abs(ddqs),
                                               np.minimum(np.abs(ddqs - a_ref), np.abs(ddqs + a_ref))))),
            "ts": ts, "dqs": dqs}


def check_trapezoid(model: str, stub: StubArm, q0, dq0, q_goal, dq1, T: float, soft,
                    counter: _WarnCounter) -> dict:
    """trapezoid 全部检查：默认实例四边界/密网格限速/ddq 三值/τ1+τ3；定向四情形、T_min 拓展、
    v_max 卡位、逆行三角形；拓展告警去重与复位；随机 20 组全套性质 + 位移面积恒等。

    本节断言的是域内既有实现 single_joint_trapezoid_traj_planner 的特性（限速语义、宁迟到拓展等），
    非全体成员契约——新注册成员不进本节，其检查在 ② 的通用契约。

    :param model: 型号名（默认实例经 yaml_traj_specs 读其 robotics.trajectory 条目 v_max/a）。
    :param stub: 鸭子替身（起点由 set_state 设定）。
    :param q0: 起点位形；:param dq0: 起点速度；:param q_goal: 终点位形；:param dq1: 终点速度。
    :param T: 段时长（s）。
    :param soft: 软限位（随机用例采样域）。
    :param counter: 规划器告警计数器（钉住 T_min 拓展告警的去重与复位）。
    :return: {"cases": [(定向用例, 构造摘要, 关键结果, 判定)]，"checks": [断言记录]}。
    """
    cls = REGISTRY.get(TRAPEZOID_NAME)
    if cls is None:                                      # 既有成员被移出注册表：显性记未通过
        return {"cases": [],
                "checks": [record(f"{TRAPEZOID_NAME}：仍在 REGISTRY（④ 专属节前提）", False,
                                  "注册表中无此注册名")]}
    n = len(stub.home_arm)
    ent = yaml_traj_specs(model).get(TRAPEZOID_NAME, {})  # 型号条目（v_max/a 已按关节选配；缺省 4.5/5.0）
    v_ref = np.broadcast_to(np.asarray(ent.get("v_max", 4.5), dtype=float), (n,))
    a_ref = np.broadcast_to(np.asarray(ent.get("a", 5.0), dtype=float), (n,))
    checks = []
    # 默认实例（yaml 参数）四边界：demo 目标逐关节 T_min≈0.20~0.49s ≪ T_DEMO，无拓展（钳位采样得精确边界）
    stub.set_state(q0, dq0)
    p = cls(**ent)
    t_pre = time.time()
    p.plan(stub, TrajFrame(time=t_pre + T, q=q_goal, dq=dq1))
    pr = trapezoid_probe(p, v_ref, a_ref)
    fr_s, fr_e = p.sample(t_pre), p.sample(t_pre + pr["T"] + 5.0)
    bounds, b_all = [], True
    for name_b, expect, actual in (("q(t0)=q0", q0, fr_s.q), ("dq(t0)=dq0", dq0, fr_s.dq),
                                   ("q(t0+T)=q1", q_goal, fr_e.q), ("dq(t0+T)=dq1", dq1, fr_e.dq)):
        err = max_err(actual, expect)
        ok = err <= BOUND_TOL
        b_all = b_all and ok
        bounds.append((name_b, float(expect[0]), float(actual[0]), err, ok))
    checks.append(record("trapezoid：四边界约束（起终点位置与速度）全部精确成立", b_all,
                         "；".join(f"{b[0]} 误差 {b[3]:.1e}" for b in bounds)
                         + f"（阈 {BOUND_TOL:.0e}，实际时长 {pr['T']:.3f}s 无拓展）"))
    checks.append(record(f"trapezoid：密网格（{TRAP_GRID_N + 1} 点）全程 |dq| ≤ v_max（逐关节，阈 {BOUND_TOL:.0e}）",
                         pr["v_over"] <= BOUND_TOL,
                         f"超速幅 max(|dq|−v_max) = {pr['v_over']:.1e}（v_max={fmt_vec(v_ref, 1)}）"))
    checks.append(record("trapezoid：密网格 ddq 逐点 ∈ {−a, 0, +a}（逐关节）", pr["ddq_off"] <= BOUND_TOL,
                         f"距三值最大偏差 {pr['ddq_off']:.1e}（a={fmt_vec(a_ref, 1)}）"))
    checks.append(record("trapezoid：首末匀变速段归一化时长 τ1+τ3 ≤ 1（逐关节，白盒读发布段）",
                         pr["tau13"] <= 1.0 + BOUND_TOL, f"max τ1+τ3 = {pr['tau13']:.6f}"))

    # 定向用例（显式构造 v_max/a 标量）：每例核「四边界精确 + 限速全程 + ddq 三值 + τ1+τ3 + 情形专属关系」
    cases = []

    def run_case(label, dth, dq0v, dq1v, T_req, v_max, a, extra, brief_case) -> None:
        """规划一个定向用例（起点 0 位形）并核全套性质；extra(pr) 为该用例专属判据，brief_case 供展示。"""
        p_c = cls(v_max=v_max, a=a)
        stub.set_state(np.zeros(n), np.full(n, dq0v))
        t_c = time.time()
        p_c.plan(stub, TrajFrame(time=t_c + T_req, q=np.full(n, dth), dq=np.full(n, dq1v)))
        pr_c = trapezoid_probe(p_c, np.full(n, v_max), np.full(n, a))
        fs, fe = p_c.sample(t_c), p_c.sample(t_c + pr_c["T"] + 5.0)
        b_err = np.max([max_err(fs.q, np.zeros(n)), max_err(fs.dq, np.full(n, dq0v)),
                        max_err(fe.q, np.full(n, dth)), max_err(fe.dq, np.full(n, dq1v))])
        ok = (b_err <= BOUND_TOL and pr_c["v_over"] <= BOUND_TOL and pr_c["ddq_off"] <= BOUND_TOL
              and pr_c["tau13"] <= 1.0 + BOUND_TOL and bool(extra(pr_c)))
        note = brief_case(pr_c)
        cases.append((label, f"Δθ={dth:g}，dq0={dq0v:g}，dq1={dq1v:g}，T={T_req:g}s，v_max={v_max:g}，a={a:g}",
                      note, "✅" if ok else "❌"))
        checks.append(record(f"trapezoid：定向·{label}", ok,
                             f"边界误差 {b_err:.1e}，超速 {pr_c['v_over']:.1e}，ddq 偏差 {pr_c['ddq_off']:.1e}，"
                             f"τ1+τ3={pr_c['tau13']:.6f}；{note}"))

    # 四情形各一（_solve_cruise 的四个代数分支，固定顺序取首个可行）：以 V 与两端速度的大小关系区分
    run_case("情形一 居大（V≥max(dq0,dq1)）", 1.0, 0.0, 0.0, 1.0, 4.5, 5.0,
             lambda pr: np.all(pr["V"] >= -BOUND_TOL), lambda pr: f"V={pr['V'][0]:+.4f} ≥ max=0")
    run_case("情形二 居小（V≤min(dq0,dq1)）", 0.2, 1.0, 1.0, 1.0, 4.5, 5.0,
             lambda pr: np.all(pr["V"] <= 1.0 + BOUND_TOL), lambda pr: f"V={pr['V'][0]:+.4f} ≤ min=1")
    run_case("情形三 居中升（dq0≤V≤dq1）", 0.5, 0.0, 1.0, 1.0, 4.5, 5.0,
             lambda pr: np.all((pr["V"] >= -BOUND_TOL) & (pr["V"] <= 1.0 + BOUND_TOL)),
             lambda pr: f"V={pr['V'][0]:+.4f} ∈ [0,1]")
    run_case("情形四 居中降（dq1≤V≤dq0）", 0.5, 1.0, 0.0, 1.0, 4.5, 5.0,
             lambda pr: np.all((pr["V"] >= -BOUND_TOL) & (pr["V"] <= 1.0 + BOUND_TOL)),
             lambda pr: f"V={pr['V'][0]:+.4f} ∈ [0,1]")
    # T 过短 → T_min 拓展（零端速对称情形 T_min=2√(Δθ/a)）：实际到达延后、边界精确、限速全程成立
    t_min_e = 2.0 * np.sqrt(1.0 / 5.0)
    run_case("T 过短拓展为 T_min", 1.0, 0.0, 0.0, 0.3, 4.5, 5.0,
             lambda pr: pr["T"] > 0.3 and abs(pr["T"] - t_min_e) <= BOUND_TOL,
             lambda pr: f"T 0.3s→{pr['T']:.6f}s（=2√(Δθ/a)={t_min_e:.6f}s）")
    # v_max 卡位（小 v_max 强制，零端速 T_min=(Δθ+v_max²/a)/v_max）：V 恰卡在 v_max 巡航
    t_clamp = (2.0 + 0.5 ** 2 / 5.0) / 0.5
    run_case("v_max 卡位（巡航恰达上限）", 2.0, 0.0, 0.0, 3.0, 0.5, 5.0,
             lambda pr: pr["T"] > 3.0 and abs(pr["T"] - t_clamp) <= BOUND_TOL
                        and float(np.max(np.abs(pr["V"] - 0.5))) <= BOUND_TOL,
             lambda pr: f"T 3s→{pr['T']:.6f}s，V={pr['V'][0]:+.6f}=v_max")
    # Δθ=0 且两端同速非零 → 逆行三角形（T_min=4v/a，V=−v，τ1+τ3=1 巡航段恰退化）
    run_case("逆行三角形（Δθ=0 同速往返）", 0.0, 0.5, 0.5, 0.3, 4.5, 5.0,
             lambda pr: abs(pr["T"] - 0.4) <= BOUND_TOL
                        and float(np.max(np.abs(pr["V"] + 0.5))) <= BOUND_TOL
                        and pr["tau13"] >= 1.0 - BOUND_TOL,
             lambda pr: f"T 0.3s→{pr['T']:.6f}s=4v/a，V={pr['V'][0]:+.6f}=−v，τ1+τ3={pr['tau13']:.6f}")

    # T_min 拓展告警去重与复位（模块头「同一拓展场景只告警一次」）：同一实例 T 过短连 plan 3 次
    # 只告警 1 次；未拓展的规划复位标志，再遇拓展场景会再次告警（与多帧告警去重同语义）
    p_w = cls(v_max=4.5, a=5.0)
    stub.set_state(np.zeros(n), np.zeros(n))
    counter.messages.clear()
    for _ in range(3):
        p_w.plan(stub, TrajFrame(time=time.time() + 0.3, q=np.full(n, 1.0)))  # T=0.3s < T_min≈0.894s → 拓展
    n_warn = len(counter.messages)
    checks.append(record("trapezoid：同一拓展场景重复 plan 3 次仅告警 1 次（去重）", n_warn == 1,
                         f"告警 {n_warn} 次"))
    counter.messages.clear()
    p_w.plan(stub, TrajFrame(time=time.time() + 5.0, q=np.full(n, 1.0)))      # 充足时长 → 未拓展、复位标志
    mid = len(counter.messages)
    p_w.plan(stub, TrajFrame(time=time.time() + 0.3, q=np.full(n, 1.0)))      # 复位后再拓展应再次告警
    checks.append(record("trapezoid：未拓展规划复位拓展告警去重（再拓展会再次告警）",
                         mid == 0 and len(counter.messages) == 1,
                         f"未拓展规划告警 {mid} 次，其后拓展告警 {len(counter.messages)} 次"))

    # 随机 20 组（种子 SEED_TRAPEZOID_RAND，种子 2066 段并入本循环）：锚定实际时长核全套性质
    #（大位移短时长用例会被 T_min 拓展，边界/网格均按拓展后的实际段核），另核位移面积恒等
    rng = np.random.default_rng(SEED_TRAPEZOID_RAND)
    p_r = cls(**ent)
    worst_b = worst_v = worst_d = worst_tau = worst_area = 0.0
    n_ext = 0
    for _ in range(N_RAND_CASE):
        a0, da0, a1, da1, tr = rand_case(rng, soft, n)
        stub.set_state(a0, da0)
        t_r = time.time()
        p_r.plan(stub, TrajFrame(time=t_r + tr, q=a1, dq=da1))
        pr_r = trapezoid_probe(p_r, v_ref, a_ref)
        n_ext += int(pr_r["T"] > tr + 1e-6)              # 该用例实际时长超期望 → 被 T_min 拓展（宁迟到）
        fs, fe = p_r.sample(t_r), p_r.sample(t_r + pr_r["T"] + 1.0)
        worst_b = np.max([worst_b, max_err(fs.q, a0), max_err(fs.dq, da0),
                          max_err(fe.q, a1), max_err(fe.dq, da1)])
        worst_v = np.max([worst_v, pr_r["v_over"]])
        worst_d = np.max([worst_d, pr_r["ddq_off"]])
        worst_tau = np.max([worst_tau, pr_r["tau13"]])
        area = np.sum(0.5 * (pr_r["dqs"][1:] + pr_r["dqs"][:-1]) * np.diff(pr_r["ts"])[:, None], axis=0)
        worst_area = np.max([worst_area, max_err(area, a1 - a0)])
    checks.append(record(f"trapezoid：{N_RAND_CASE} 组随机段全套性质（种子 {SEED_TRAPEZOID_RAND}，"
                         f"其中 {n_ext} 组被 T_min 拓展）",
                         worst_b <= BOUND_TOL and worst_v <= BOUND_TOL and worst_d <= BOUND_TOL
                         and worst_tau <= 1.0 + BOUND_TOL,
                         f"边界 {worst_b:.1e}，超速 {worst_v:.1e}，ddq 偏差 {worst_d:.1e}，"
                         f"max τ1+τ3={worst_tau:.6f}"))
    checks.append(record(f"trapezoid：{N_RAND_CASE} 组随机段位移面积恒等（θ̇ 梯形数值积分 ≈ q1−q0，"
                         f"种子 {SEED_TRAPEZOID_RAND}，阈 {AREA_TOL:.0e}）",
                         worst_area <= AREA_TOL,
                         f"最大偏差 {worst_area:.1e}（网格 {TRAP_GRID_N + 1} 点，折点误差 O(a·h²)）"))
    stub.set_state(q0, dq0)                              # 复原起点，供后续对比使用
    return {"cases": cases, "checks": checks}


# ============================================================
# 检查 ④：cubic_heuristic 多路点速度启发式三次拼接（域内既有实现，按注册名点名）
# ============================================================
def check_cubic_heuristic(stub: StubArm, q0, dq0, q_goal, dq1, T: float, soft,
                          counter: _WarnCounter) -> dict:
    """cubic_heuristic 全部检查：随机多路点（路点精确 + 拼接速度=启发式公式 + 独立重算 C¹）、
    定向拼接点（同向公式值/反号置 0/零位移置 0）、单帧退化、终点 dq 两例、
    五类无效回退 + 告警去重复位、time 缺失、未规划采样。

    本节断言的是域内既有实现 multi_joint_cubic_heuristic_traj_planner 的特性（拼接语义、
    启发式公式等），非全体成员契约——新注册成员不进本节，其检查在 ② 的通用契约。

    白盒口径：规划时刻 t0 由 plan 内部 ``time.time()`` 定，首段时长不可精确复现，
    故拼接速度公式与段多项式独立重算只核「两侧时长均已知」的段边界 j≥2
    （各帧时刻均给定，段 j≥1 的时长 = 相邻帧时刻之差，与实现 np.diff 同一浮点减法）。

    :param stub: 鸭子替身（起点由 set_state 设定）。
    :param q0: 起点位形；:param dq0: 起点速度；:param q_goal: 终点位形；:param dq1: 终点速度。
    :param T: 段时长基准（s，未直接使用——多路点各段时长由用例自带）。
    :param soft: 软限位（随机用例采样域）。
    :param counter: 规划器告警计数器。
    :return: {"junctions": [(拼接点, 期望 dq(J1), 实测 dq(J1), 最大误差, 判定)]，
              "invalid": [(说明, plan 返回, 判定)]，"checks": [断言记录]}。
    """
    cls = REGISTRY.get(CUBIC_HEURISTIC_NAME)
    if cls is None:                                      # 既有成员被移出注册表：显性记未通过
        return {"junctions": [], "invalid": [],
                "checks": [record(f"{CUBIC_HEURISTIC_NAME}：仍在 REGISTRY（④ 专属节前提）", False,
                                  "注册表中无此注册名")]}
    n, home = len(stub.home_arm), stub.home_arm
    checks = []
    # 随机 N_RAND_CASE 组（种子 SEED_CUBIC_HEUR_RAND）：4 帧路点链（N=5 点、4 段）——
    #   路点位置精确经过（起点钳位 τ=0、各路点时刻左段末端、越末保持）；
    #   拼接点速度 = 启发式公式 2·d1·d2/((d1+d2)(T1+T2))（j=2..3，两侧段时长均已知可精确重算）；
    #   C¹：段 j≥2 的三次系数按（端点位置 + 拼接速度）独立重算，比对 τ=δ 处 q/dq/ddq
    delta = 2.0 ** -15                                   # 外推/重算比对步长（s，2 的幂：时刻差精确可表示）
    rng = np.random.default_rng(SEED_CUBIC_HEUR_RAND)
    worst_wp = worst_jv = worst_rec = 0.0
    p_r = cls()

    def heur(d1, d2, tl, tr):
        """启发式拼接速度的独立重算：θ̇=2·d1·d2/((d1+d2)(T1+T2))，d1·d2 ≤ 0（逐关节）置 0。"""
        prod = d1 * d2                                   # 逐关节掩码判据（>0 才用公式）
        return np.divide(2.0 * prod, (d1 + d2) * (tl + tr), out=np.zeros_like(prod), where=prod > 0.0)

    for _ in range(N_RAND_CASE):
        a0, da0, a1, da1, _ = rand_case(rng, soft, n)    # a0/da0 起点、a1/da1 末帧位置与速度
        wps = rand_within_limits(soft, size=3, rng=rng)  # 3 个中间路点 (3, n)
        stub.set_state(a0, da0)
        t_r = time.time()
        tks = t_r + np.cumsum(rng.uniform(0.5, 1.5, 4))  # 4 帧到达时刻（严格递增、未过期）
        frames = [TrajFrame(time=float(tks[k]), q=wps[k]) for k in range(3)]
        frames.append(TrajFrame(time=float(tks[3]), q=a1, dq=da1))
        p_r.plan(stub, frames)
        qs = np.vstack((a0, wps, a1))                    # 路点链 (5, n)：θ0 + 4 帧
        seg_T = np.diff(tks)                             # 段 1..3 时长（与实现 np.diff 同一浮点减法）
        fs = p_r.sample(t_r)                             # 起点钳位 τ=0
        worst_wp = float(np.max([worst_wp, max_err(fs.q, a0), max_err(fs.dq, da0)]))
        for j in range(1, 5):                            # 各路点时刻（左段末端）
            fj = p_r.sample(float(tks[j - 1]))
            worst_wp = max(worst_wp, max_err(fj.q, qs[j]))
        fe = p_r.sample(float(tks[3]) + 5.0)             # 越末保持末端 (a1, da1)
        worst_wp = float(np.max([worst_wp, max_err(fe.q, a1), max_err(fe.dq, da1)]))
        for j in (2, 3):                                 # 拼接点速度（两侧段时长已知）
            v_exp = heur(qs[j] - qs[j - 1], qs[j + 1] - qs[j], seg_T[j - 2], seg_T[j - 1])
            worst_jv = max(worst_jv, max_err(p_r.sample(float(tks[j - 1])).dq, v_exp))
        for j in (2, 3):                                 # C¹：段 j 系数独立重算后比对 τ=δ
            That = float(seg_T[j - 1])                   # 段 j 时长（与实现同一减法结果）
            vs = heur(qs[j] - qs[j - 1], qs[j + 1] - qs[j], seg_T[j - 2], seg_T[j - 1])
            ve = (heur(qs[j + 1] - qs[j], qs[j + 2] - qs[j + 1], seg_T[j - 1], seg_T[j])
                  if j + 1 <= 3 else da1)                # 段末速度：内点公式 / 末帧速度
            dth = qs[j + 1] - qs[j]
            c1 = vs
            c2 = (3.0 * dth - (2.0 * vs + ve) * That) / That ** 2
            c3 = (-2.0 * dth + (vs + ve) * That) / That ** 3
            fr = p_r.sample(float(tks[j - 1]) + delta)   # τ=δ 精确（2 的幂步长无舍入）
            worst_rec = float(np.max([worst_rec,
                                      max_err(fr.q, qs[j] + c1 * delta + c2 * delta ** 2 + c3 * delta ** 3),
                                      max_err(fr.dq, c1 + 2.0 * c2 * delta + 3.0 * c3 * delta ** 2),
                                      max_err(fr.ddq, 2.0 * c2 + 6.0 * c3 * delta)]))
    checks.append(record(f"cubic_heuristic：{N_RAND_CASE} 组随机多路点位置精确经过（起点/各路点/越末保持，"
                         f"种子 {SEED_CUBIC_HEUR_RAND}）", worst_wp <= BOUND_TOL,
                         f"最大误差 {worst_wp:.1e}（阈 {BOUND_TOL:.0e}）"))
    checks.append(record(f"cubic_heuristic：{N_RAND_CASE} 组随机拼接点速度 = 启发式公式（种子 {SEED_CUBIC_HEUR_RAND}）",
                         worst_jv <= BOUND_TOL, f"最大误差 {worst_jv:.1e}（阈 {BOUND_TOL:.0e}）"))
    checks.append(record(f"cubic_heuristic：{N_RAND_CASE} 组随机段独立重算一致（C¹，种子 {SEED_CUBIC_HEUR_RAND}）",
                         worst_rec <= BOUND_TOL, f"q/dq/ddq 最大偏差 {worst_rec:.1e}（阈 {BOUND_TOL:.0e}）"))
    # 定向拼接点：同向（公式值）/ 反号（置 0）/ 零位移（置 0）——路点偏移 0.20→0.50→0.70→0.40→0.40，各段 1s
    stub.set_state(home, np.zeros(n))
    p_d = cls()
    t_d = time.time()
    offs = (0.20, 0.50, 0.70, 0.40, 0.40)
    tks_d = [t_d + 1.0 * (k + 1) for k in range(5)]
    p_d.plan(stub, [TrajFrame(time=tks_d[k], q=home + offs[k]) for k in range(5)])
    junctions, j_all = [], True
    for label, j, v_exp in (("同向（公式值）", 2, 0.12), ("反号（置 0）", 3, 0.0), ("零位移（置 0）", 4, 0.0)):
        fr = p_d.sample(tks_d[j - 1])                    # 拼接点 j = 帧 j−1 的到达时刻、位置 offs[j−1]
        expect = np.full(n, v_exp)
        err = float(np.max([max_err(fr.dq, expect), max_err(fr.q, home + offs[j - 1])]))
        ok = err <= BOUND_TOL
        j_all = j_all and ok
        junctions.append((f"路点{j}（{offs[j - 1]:+.2f}）·{label}", v_exp, float(fr.dq[0]), err, ok))
    checks.append(record("cubic_heuristic：定向拼接点速度（同向公式值 / 反号置 0 / 零位移置 0）且路点位置精确",
                         j_all, "；".join(f"{j[0]} 误差 {j[3]:.1e}" for j in junctions)
                         + f"（阈 {BOUND_TOL:.0e}）"))
    # 单帧退化（N=2 无中间路点）：plan 返 True、起点/终点精确、末帧 dq 缺省 → 末速 0
    p_s = cls()
    stub.set_state(q0, dq0)
    t_s = time.time()
    ret_s = p_s.plan(stub, TrajFrame(time=t_s + 0.5, q=q_goal))
    fr_s, fr_e = p_s.sample(t_s), p_s.sample(t_s + 2.0)
    err_s = float(np.max([max_err(fr_s.q, q0), max_err(fr_s.dq, dq0),
                          max_err(fr_e.q, q_goal), max_err(fr_e.dq, np.zeros(n))]))
    checks.append(record("cubic_heuristic：单帧退化（N=2）合法（plan 返 True、精确到达、dq 缺省末速取 0）",
                         ret_s is True and err_s <= BOUND_TOL,
                         f"plan={ret_s}，起点/终点/末速最大误差 {err_s:.1e}（阈 {BOUND_TOL:.0e}）"))
    # 终点 dq 非零一例：末速精确取末帧 dq
    p_e = cls()
    stub.set_state(q0, dq0)
    t_e = time.time()
    p_e.plan(stub, TrajFrame(time=t_e + 0.5, q=q_goal, dq=dq1))
    err_e = float(np.max([max_err(p_e.sample(t_e + 2.0).q, q_goal),
                          max_err(p_e.sample(t_e + 2.0).dq, dq1)]))
    checks.append(record("cubic_heuristic：终点 dq 非零一例（末速精确取末帧 dq）", err_e <= BOUND_TOL,
                         f"终点 (q,dq) 最大误差 {err_e:.1e}（阈 {BOUND_TOL:.0e}）"))
    # 五类无效目标（空/维度/非递增/首帧过期 + q None）：回退恒定 home（dq=0），plan 仍返 True
    p_bad, invalid, ok_all = cls(), [], True
    now_b = time.time()
    bads = [([], "空列表 []"),
            ([TrajFrame(time=now_b + 1.0)], "q 为 None"),
            ([TrajFrame(time=now_b + 1.0, q=np.zeros(n - 1))], "q 维度 n−1"),
            ([TrajFrame(time=now_b + 2.0, q=q_goal), TrajFrame(time=now_b + 2.0, q=q_goal)],
             "帧 time 相等（非严格递增）"),
            ([TrajFrame(time=now_b - 1.0, q=q_goal)], "首帧到达时刻已过期")]
    counter.messages.clear()
    for bad, why in bads:
        r = p_bad.plan(stub, bad)
        fr = p_bad.sample(now_b + 10.0)
        hit = r is True and np.allclose(fr.q, home) and np.allclose(fr.dq, 0.0)
        ok_all = ok_all and hit
        invalid.append((why, r, hit))
    for _ in range(2):                                   # 同一无效目标重复 plan（告警去重）
        p_bad.plan(stub, bads[0][0])
    n_warn = len(counter.messages)
    checks.append(record("cubic_heuristic：五类无效目标（空/q None/维度/非递增/首帧过期）均回退恒定 home",
                         ok_all, "；".join(f"{w}{'✓' if h else '✗'}" for w, _, h in invalid)))
    p_bad.plan(stub, TrajFrame(time=time.time() + 1.0, q=np.asarray(q_goal, dtype=float)))  # 有效 → 复位
    counter.messages.clear()
    p_bad.plan(stub, bads[0][0])                         # 复位后再遇无效应再次告警
    checks.append(record("cubic_heuristic：无效告警去重与复位（5 无效 + 重复 2 次仅 1 条；复位后再告警）",
                         n_warn == 1 and len(counter.messages) == 1,
                         f"去重期告警 {n_warn} 次，复位后再遇无效告警 {len(counter.messages)} 次"))
    # q 有效但 time=None：显性 ValueError；未规划先采样：RuntimeError
    p_v = cls()
    checks.append(expect_raise("cubic_heuristic：q 有效但 time=None 抛 ValueError", ValueError,
                               lambda: p_v.plan(stub, [TrajFrame(q=np.asarray(q_goal, dtype=float))])))
    checks.append(expect_raise("cubic_heuristic：未 plan 先 sample 抛 RuntimeError", RuntimeError,
                               lambda: cls().sample(time.time())))
    stub.set_state(q0, dq0)                              # 复原起点，供后续检查使用
    return {"junctions": junctions, "invalid": invalid, "checks": checks}


# ============================================================
# 检查 ④：smooth_poly 多路点加速度平滑拼接（域内既有实现，按注册名点名）
# ============================================================
def check_smooth_poly(stub: StubArm, q0, dq0, q_goal, dq1, T: float, soft,
                      counter: _WarnCounter) -> dict:
    """smooth_poly 全部检查：随机 N=3..5 路点（起末三要素精确 + 各路点精确 + 拼接点 C¹/C²）、
    帧数 <2 回退、time 缺失、未规划采样。

    本节断言的是域内既有实现 multi_joint_smooth_poly_traj_planner 的特性（C² 拼接、
    回退语义等），非全体成员契约——新注册成员不进本节，其检查在 ② 的通用契约。

    白盒口径：拼接点连续性以等距外推恒等式核——段内 dq 至多三次（四次段）、ddq 至多二次，
    4 点三次外推 / 3 点二次外推分别精确重建拼接点两侧单侧极限（步长 2 的幂，时刻差无舍入），
    两侧一致即 C¹/C²（机器精度，无需白盒读系数）。

    :param stub: 鸭子替身（起点由 set_state 设定，起点加速度经其 ddq 形参动态挂到状态快照）。
    :param q0: 起点位形；:param dq0: 起点速度；:param q_goal: 终点位形；:param dq1: 终点速度。
    :param T: 段时长基准（s，未直接使用——各段时长由用例自带）。
    :param soft: 软限位（随机用例采样域）。
    :param counter: 规划器告警计数器。
    :return: {"checks": [断言记录]}。
    """
    cls = REGISTRY.get(SMOOTH_POLY_NAME)
    if cls is None:                                      # 既有成员被移出注册表：显性记未通过
        return {"checks": [record(f"{SMOOTH_POLY_NAME}：仍在 REGISTRY（④ 专属节前提）", False,
                                  "注册表中无此注册名")]}
    n, home = len(stub.home_arm), stub.home_arm
    checks = []
    # 随机 N_RAND_CASE 组（种子 SEED_SMOOTH_POLY_RAND）：帧数 2~4 → 路点数 N=帧数+1 ∈ 3..5；
    #   起点三要素挂非零 (dq0, ddq0)、终点三要素取末帧非零 (dq, ddq)；
    #   各路点时刻采样位置 = 路点值（左段 τ=1 末端）；
    #   拼接点 C¹/C²：两侧单侧极限经 4 点三次 / 3 点二次外推精确重建后比对
    delta = 2.0 ** -15                                   # 外推步长（s，2 的幂：时刻差精确可表示）
    rng = np.random.default_rng(SEED_SMOOTH_POLY_RAND)
    worst_end = worst_wp = worst_c = 0.0
    p_r = cls()
    for _ in range(N_RAND_CASE):
        m = int(rng.integers(2, 5))                      # 帧数 2~4（N = m+1 ∈ 3..5）
        a0, da0, a1, da1, _ = rand_case(rng, soft, n)    # 起点 / 末帧位置与速度
        dda0 = rng.uniform(-DDQ_RAND_MAX, DDQ_RAND_MAX, n)   # 非零端加速度
        dda1 = rng.uniform(-DDQ_RAND_MAX, DDQ_RAND_MAX, n)
        wps = rand_within_limits(soft, size=m - 1, rng=rng)  # m−1 个中间路点
        stub.set_state(a0, da0, dda0)
        t_r = time.time()
        tks = t_r + np.cumsum(rng.uniform(0.5, 1.5, m))  # m 帧到达时刻（严格递增、未过期）
        frames = [TrajFrame(time=float(tks[k]), q=wps[k]) for k in range(m - 1)]
        frames.append(TrajFrame(time=float(tks[m - 1]), q=a1, dq=da1, ddq=dda1))
        p_r.plan(stub, frames)
        fs, fe = p_r.sample(t_r), p_r.sample(float(tks[m - 1]) + 5.0)   # 起点钳位 / 越末保持
        worst_end = float(np.max([worst_end, max_err(fs.q, a0), max_err(fs.dq, da0), max_err(fs.ddq, dda0),
                                  max_err(fe.q, a1), max_err(fe.dq, da1), max_err(fe.ddq, dda1)]))
        for k in range(m):                               # 各路点：位置 = 路点值
            exp = wps[k] if k < m - 1 else a1
            worst_wp = max(worst_wp, max_err(p_r.sample(float(tks[k])).q, exp))
        for k in range(m - 1):                           # 拼接点（帧 0..m−2 时刻）C¹/C²
            tk = float(tks[k])
            sl = [p_r.sample(tk - i * delta) for i in (1, 2, 3, 4)]   # 左侧 4 点（段内）
            sr = [p_r.sample(tk + i * delta) for i in (1, 2, 3, 4)]   # 右侧 4 点（段内）
            dq_l = 4.0 * sl[0].dq - 6.0 * sl[1].dq + 4.0 * sl[2].dq - sl[3].dq   # 三次外推至 tk
            dq_r = 4.0 * sr[0].dq - 6.0 * sr[1].dq + 4.0 * sr[2].dq - sr[3].dq
            ddq_l = 3.0 * sl[0].ddq - 3.0 * sl[1].ddq + sl[2].ddq                 # 二次外推至 tk
            ddq_r = 3.0 * sr[0].ddq - 3.0 * sr[1].ddq + sr[2].ddq
            worst_c = float(np.max([worst_c, max_err(dq_l, dq_r), max_err(ddq_l, ddq_r)]))
    checks.append(record(f"smooth_poly：{N_RAND_CASE} 组随机 N=3..5 起点与终点三要素精确"
                         f"（非零端加速度，种子 {SEED_SMOOTH_POLY_RAND}）",
                         worst_end <= BOUND_TOL, f"最大误差 {worst_end:.1e}（阈 {BOUND_TOL:.0e}）"))
    checks.append(record(f"smooth_poly：{N_RAND_CASE} 组随机各路点位置精确经过（种子 {SEED_SMOOTH_POLY_RAND}）",
                         worst_wp <= BOUND_TOL, f"最大误差 {worst_wp:.1e}（阈 {BOUND_TOL:.0e}）"))
    checks.append(record(f"smooth_poly：{N_RAND_CASE} 组随机拼接点速度/加速度连续（C¹/C² 外推恒等式，"
                         f"种子 {SEED_SMOOTH_POLY_RAND}）", worst_c <= BOUND_TOL,
                         f"两侧极限最大偏差 {worst_c:.1e}（阈 {BOUND_TOL:.0e}）"))
    # 帧数 <2（单帧与空列表）：warn 去重 + 零阶退化段恒保持 home（dq=ddq=0），plan 仍返 True
    p_bad = cls()
    counter.messages.clear()
    rets = [p_bad.plan(stub, TrajFrame(time=time.time() + 1.0, q=q_goal)),
            p_bad.plan(stub, [])]
    fr_bad = p_bad.sample(time.time() + 10.0)
    checks.append(record("smooth_poly：帧数 <2（单帧/空列表）回退恒定 home（dq=ddq=0）且告警恰一次",
                         all(r is True for r in rets) and np.allclose(fr_bad.q, home)
                         and np.allclose(fr_bad.dq, 0.0) and np.allclose(fr_bad.ddq, 0.0)
                         and len(counter.messages) == 1,
                         f"plan={rets}，告警 {len(counter.messages)} 次，采样 q={fmt_vec(fr_bad.q)}"))
    # q 有效但 time=None：显性 ValueError；未规划先采样：RuntimeError
    p_v = cls()
    checks.append(expect_raise("smooth_poly：q 有效但 time=None 抛 ValueError", ValueError,
                               lambda: p_v.plan(stub, [TrajFrame(q=np.asarray(q_goal, dtype=float)),
                                                       TrajFrame(time=time.time() + 1.0, q=q_goal)])))
    checks.append(expect_raise("smooth_poly：未 plan 先 sample 抛 RuntimeError", RuntimeError,
                               lambda: cls().sample(time.time())))
    stub.set_state(q0, dq0)                              # 复原起点（并清 ddq 挂载），供后续检查使用
    return {"checks": checks}


# ============================================================
# 检查 ④：multi_trapezoid 多路点抛物线过渡线性拼接（域内既有实现，按注册名点名）
# ============================================================
def multi_trapezoid_probe(p, v_ref, a_ref) -> dict:
    """已 plan 多路点梯形实例的密网格性质探针 → 全套诊断数值（白盒，同 trapezoid_probe 先例）。

    白盒说明：末端时刻与逐关节区段表无法从公开采样精确反演，此处直读发布规划包
    ``p._plan``（(t_end, q_end, dq_end, pieces, starts)，同库白盒测试，不构成对私有字段的
    接口承诺）。

    :param p: 已 plan 的 MultiJointTrapezoidTrajPlanner 实例。
    :param v_ref: (n,) 巡航速度上限；:param a_ref: (n,) 加速度幅值。
    :return: {"t0","t_end","pieces","v_over","ddq_off"}——v_over 为最大超速幅 max(|dq|−v_max)
        （≤BOUND_TOL 即合规），ddq_off 为 ddq 距 {0,−a,+a} 的最大偏差（0 = 巡航段）。
    """
    t_end, _, _, pieces, _ = p._plan                     # 发布包：白盒读末端时刻与区段表
    t0 = float(pieces[0][0][0])                          # 首关节首区段起始时刻 = 规划时刻
    ts = t0 + (float(t_end) - t0) * np.linspace(0.0, 1.0, TRAP_GRID_N + 1)
    dqs = np.array([p.sample(float(t)).dq for t in ts])          # (k, n) 全程速度网格
    ddqs = np.array([p.sample(float(t)).ddq for t in ts])        # (k, n) 全程加速度网格
    return {"t0": t0, "t_end": float(t_end), "pieces": pieces,
            "v_over": float(np.max(np.abs(dqs) - v_ref)),
            "ddq_off": float(np.max(np.minimum(np.abs(ddqs),
                                               np.minimum(np.abs(ddqs - a_ref), np.abs(ddqs + a_ref)))))}


def check_multi_trapezoid(model: str, stub: StubArm, q0, dq0, q_goal, dq1, T: float, soft,
                          counter: _WarnCounter) -> dict:
    """multi_trapezoid 全部检查：主路非零起末速（起末 (q,dq) 精确 + 限速 + ddq 三值 + 巡航段 0 +
    中间路点滑过偏差公式 θ+λ(V₂−V₁)/8 定向）、不可行停-走回退（路点精确、衔接 dq=0）、
    v_max 逐关节 (n,) 一例、随机 20 组全套、time 缺失、未规划采样。

    本节断言的是域内既有实现 multi_joint_trapezoid_traj_planner 的特性（限速语义、回退等），
    非全体成员契约——新注册成员不进本节，其检查在 ② 的通用契约。

    :param model: 型号名（默认实例经 yaml_traj_specs 读其 robotics.trajectory 条目 v_max/a）。
    :param stub: 鸭子替身（起点由 set_state 设定）。
    :param q0: 起点位形；:param dq0: 起点速度；:param q_goal: 终点位形；:param dq1: 终点速度。
    :param T: 段时长基准（s，未直接使用——各段时长由用例自带）。
    :param soft: 软限位（随机用例采样域）。
    :param counter: 规划器告警计数器。
    :return: {"cases": [(定向用例, 构造摘要, 关键结果, 判定)]，"checks": [断言记录]}。
    """
    cls = REGISTRY.get(MULTI_TRAPEZOID_NAME)
    if cls is None:                                      # 既有成员被移出注册表：显性记未通过
        return {"cases": [],
                "checks": [record(f"{MULTI_TRAPEZOID_NAME}：仍在 REGISTRY（④ 专属节前提）", False,
                                  "注册表中无此注册名")]}
    n, home = len(stub.home_arm), stub.home_arm
    ent = yaml_traj_specs(model).get(MULTI_TRAPEZOID_NAME, {})  # 型号条目（v_max/a；缺省 4.5/5.0）
    v_ref = np.broadcast_to(np.asarray(ent.get("v_max", 4.5), dtype=float), (n,))
    a_ref = np.broadcast_to(np.asarray(ent.get("a", 5.0), dtype=float), (n,))
    checks, cases = [], []
    # 主路定向一：非零起末速（dq0=+0.2、dq1=−0.1，home→+0.15→+0.30 各 1.5s）——起末 (q,dq) 精确
    stub.set_state(home, np.full(n, 0.2))
    p = cls(**ent)
    t_pre = time.time()
    p.plan(stub, [TrajFrame(time=t_pre + 1.5, q=home + 0.15),
                  TrajFrame(time=t_pre + 3.0, q=home + 0.30, dq=np.full(n, -0.1))])
    pr = multi_trapezoid_probe(p, v_ref, a_ref)
    fs, fe = p.sample(t_pre), p.sample(pr["t_end"] + 5.0)
    err_b = float(np.max([max_err(fs.q, home), max_err(fs.dq, np.full(n, 0.2)),
                          max_err(fe.q, home + 0.30), max_err(fe.dq, np.full(n, -0.1))]))
    ok_b = err_b <= BOUND_TOL
    checks.append(record("multi_trapezoid：非零起末速下起点/终点 (q,dq) 精确（yaml 参数实例）",
                         ok_b, f"四边界最大误差 {err_b:.1e}（阈 {BOUND_TOL:.0e}，实际末端 {pr['t_end'] - pr['t0']:.3f}s）"))
    # 主路定向二：密网格 |dq| ≤ v_max + ddq ∈ {0,±a}（三值含 0 即巡航段）+ 巡航区段 ddq 恒 0（白盒）
    cruise_pts = [(pc[0] + 0.5 * (pn[0] - pc[0])) for pcs in pr["pieces"] for pc, pn in zip(pcs, pcs[1:])
                  if pc[2] == 0.0 and pn[0] > pc[0]]                            # 各巡航区段中点
    worst_cz = float(np.max([np.max(np.abs(p.sample(t).ddq)) for t in cruise_pts])) if cruise_pts else 0.0
    ok_grid = pr["v_over"] <= BOUND_TOL and pr["ddq_off"] <= BOUND_TOL and worst_cz <= BOUND_TOL
    checks.append(record(f"multi_trapezoid：密网格（{TRAP_GRID_N + 1} 点）|dq| ≤ v_max 且 ddq ∈ {{0,±a}}，"
                         "巡航区段 ddq 恒 0", ok_grid,
                         f"超速幅 {pr['v_over']:.1e}，ddq 三值偏差 {pr['ddq_off']:.1e}，"
                         f"巡航中点 ddq {worst_cz:.1e}（v_max={fmt_vec(v_ref, 1)}，a={fmt_vec(a_ref, 1)}）"))
    # 主路定向三：中间路点位置 = θ+λ(V₂−V₁)/8（λ、V 白盒从 pieces 反推：巡航区段 v0 即 V、λ=|ΔV|/a）
    wq1 = home + 0.15
    slip_err, pieces5 = 0.0, all(len(pcs) == 5 for pcs in pr["pieces"])       # 主路 2 帧 = 5 区段/关节
    for i, pcs in enumerate(pr["pieces"]):
        v1, v2 = float(pcs[1][1]), float(pcs[3][1])                            # 两段巡航速度
        lam = abs(v2 - v1) / float(a_ref[i])
        expect = wq1[i] + lam * (v2 - v1) / 8.0
        slip_err = max(slip_err, abs(float(p.sample(t_pre + 1.5).q[i]) - expect))
    checks.append(record("multi_trapezoid：中间路点位置 = θ+λ(V₂−V₁)/8（λ/V 白盒反推，定向一例）",
                         pieces5 and slip_err <= SLIP_TOL,
                         f"最大偏差 {slip_err:.1e}（阈 {SLIP_TOL:.0e} 含时刻量化，主路 5 区段/关节={pieces5}）"))
    cases.append(("主路·非零起末速 + 滑过偏差", "dq0=+0.2，dq1=−0.1，+0.15/+0.30 各 1.5s，yaml v_max/a",
                  f"边界 {err_b:.1e}，滑过偏差 {slip_err:.1e}，超速 {pr['v_over']:.1e}",
                  "✅" if (ok_b and ok_grid and pieces5 and slip_err <= SLIP_TOL) else "❌"))
    # 定向四：不可行算例（V 需 5 rad/s ≫ v_max=0.5）→ 整体回退逐段 2.3 停-走（路点精确、衔接 dq=0）
    stub.set_state(home, np.full(n, 0.3))
    p_f = cls(v_max=0.5, a=1.0)
    t_f = time.time()
    counter.messages.clear()
    p_f.plan(stub, [TrajFrame(time=t_f + 0.3, q=home + 1.5), TrajFrame(time=t_f + 0.6, q=home + 3.0)])
    pr_f = multi_trapezoid_probe(p_f, np.full(n, 0.5), np.full(n, 1.0))
    fs_f, n_fallback = p_f.sample(t_f), 0
    for pcs in pr_f["pieces"]:
        n_fallback += int(len(pcs) == 6)                # 回退 2 段 × 3 区段 = 6 区段/关节
    junc_t = float(pr_f["pieces"][0][3][0])             # 段 2 首区段起始 = 中间路点实际到达时刻
    fr_j = p_f.sample(junc_t)
    fe_f = p_f.sample(pr_f["t_end"] + 1.0)
    err_f = float(np.max([max_err(fs_f.q, home), max_err(fs_f.dq, np.full(n, 0.3)),
                          max_err(fr_j.q, home + 1.5), max_err(fr_j.dq, np.zeros(n)),
                          max_err(fe_f.q, home + 3.0), max_err(fe_f.dq, np.zeros(n))]))
    ok_f = (n_fallback == n * 1 and all(len(pcs) == 6 for pcs in pr_f["pieces"]) and err_f <= BOUND_TOL
            and pr_f["v_over"] <= BOUND_TOL and len(counter.messages) >= 1
            and pr_f["t_end"] > t_f + 0.6)              # 宁迟到：末端晚于请求到达时刻
    checks.append(record("multi_trapezoid：不可行算例整体回退停-走（路点精确、中间衔接 dq=0、告警一次）",
                         ok_f, f"边界/衔接最大误差 {err_f:.1e}，回退形态 {n_fallback}/{n} 关节，"
                         f"末端 {(pr_f['t_end'] - pr_f['t0']):.3f}s > 0.6s，告警 {len(counter.messages)} 次"))
    cases.append(("停-走回退", "v_max=0.5，a=1.0，+1.5/+3.0 各 0.3s（V 需 5 ≫ 0.5）",
                  f"路点/衔接误差 {err_f:.1e}，末端拓展至 {pr_f['t_end'] - pr_f['t0']:.3f}s",
                  "✅" if ok_f else "❌"))
    # 定向五：v_max 逐关节 (n,)（0.2~0.45 递增）+ a=2.0——逐关节限速与边界
    v_arr = np.linspace(0.2, 0.45, n)
    stub.set_state(home, np.zeros(n))
    p_v = cls(v_max=v_arr, a=2.0)
    t_v = time.time()
    p_v.plan(stub, [TrajFrame(time=t_v + 1.0, q=home + 0.1), TrajFrame(time=t_v + 2.0, q=home + 0.2)])
    pr_v = multi_trapezoid_probe(p_v, v_arr, np.full(n, 2.0))
    fs_v, fe_v = p_v.sample(t_v), p_v.sample(pr_v["t_end"] + 1.0)
    err_v = float(np.max([max_err(fs_v.q, home), max_err(fs_v.dq, np.zeros(n)),
                          max_err(fe_v.q, home + 0.2), max_err(fe_v.dq, np.zeros(n))]))
    ok_v = pr_v["v_over"] <= BOUND_TOL and err_v <= BOUND_TOL
    checks.append(record("multi_trapezoid：v_max 逐关节 (n,) 参数一例（逐关节限速 + 边界精确）",
                         ok_v, f"超速幅 {pr_v['v_over']:.1e}（v_max={fmt_vec(v_arr, 2)}），"
                         f"边界误差 {err_v:.1e}"))
    cases.append(("逐关节 v_max", f"v_max=linspace(0.2,0.45,{n})，a=2.0，+0.1/+0.2 各 1s",
                  f"超速 {pr_v['v_over']:.1e}，边界 {err_v:.1e}", "✅" if ok_v else "❌"))
    # 随机 N_RAND_CASE 组（种子 SEED_MULTI_TRAP_RAND）：随机位形/速度 + 1 中间路点——
    #   起末 (q,dq) 精确（末端按实际 t_end 采样，含拓展）、密网格限速 + ddq 三值
    rng = np.random.default_rng(SEED_MULTI_TRAP_RAND)
    p_r = cls(**ent)
    worst_b = worst_v = worst_d = 0.0
    n_fb = 0
    for _ in range(N_RAND_CASE):
        a0, da0, a1, da1, _ = rand_case(rng, soft, n)
        wps = rand_within_limits(soft, size=1, rng=rng)
        stub.set_state(a0, da0)
        t_r = time.time()
        tks = t_r + np.cumsum(rng.uniform(0.5, 1.5, 2))
        p_r.plan(stub, [TrajFrame(time=float(tks[0]), q=wps[0]),
                        TrajFrame(time=float(tks[1]), q=a1, dq=da1)])
        pr_r = multi_trapezoid_probe(p_r, v_ref, a_ref)
        n_fb += int(all(len(pcs) == 6 for pcs in pr_r["pieces"]))   # 6 区段/关节 = 停-走回退
        fs_r, fe_r = p_r.sample(t_r), p_r.sample(pr_r["t_end"] + 1.0)
        worst_b = float(np.max([worst_b, max_err(fs_r.q, a0), max_err(fs_r.dq, da0),
                                max_err(fe_r.q, a1), max_err(fe_r.dq, da1)]))
        worst_v = max(worst_v, pr_r["v_over"])
        worst_d = max(worst_d, pr_r["ddq_off"])
    checks.append(record(f"multi_trapezoid：{N_RAND_CASE} 组随机多路点起末 (q,dq) 精确 + 限速 + ddq 三值"
                         f"（种子 {SEED_MULTI_TRAP_RAND}，其中 {n_fb} 组停-走回退）",
                         worst_b <= BOUND_TOL and worst_v <= BOUND_TOL and worst_d <= BOUND_TOL,
                         f"边界 {worst_b:.1e}，超速 {worst_v:.1e}，ddq 偏差 {worst_d:.1e}"))
    # q 有效但 time=None：显性 ValueError；未规划先采样：RuntimeError
    p_t = cls()
    checks.append(expect_raise("multi_trapezoid：q 有效但 time=None 抛 ValueError", ValueError,
                               lambda: p_t.plan(stub, [TrajFrame(q=np.asarray(q_goal, dtype=float)),
                                                       TrajFrame(time=time.time() + 1.0, q=q_goal)])))
    checks.append(expect_raise("multi_trapezoid：未 plan 先 sample 抛 RuntimeError", RuntimeError,
                               lambda: cls().sample(time.time())))
    stub.set_state(q0, dq0)                              # 复原起点，供后续对比使用
    return {"cases": cases, "checks": checks}


# ============================================================
# 检查 ⑤：同目标双规划器并排对比（域内既有 direct/cubic，按注册名点名）
# ============================================================
def compare_planners(stub: StubArm, q0, dq0, q_goal, dq1, T: float) -> dict:
    """同一目标帧、同一 τ 网格并排采样：direct 全程恒目标值（忽略 t），cubic 于 τ=1 到达。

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
    for off in np.linspace(0.0, T, N_SAMPLE + 1):
        fh, fc = p_d.sample(t_cmp + float(off)), p_c.sample(t_cmp + float(off))
        const = const and np.allclose(fh.q, q_goal) and np.allclose(fh.dq, dq1)
        rows.append((f"{off / T:.2f}", fh.q[0], fh.dq[0], fc.q[0], fc.dq[0]))
    fh, fc = p_d.sample(t_cmp + T + 1.0), p_c.sample(t_cmp + T + 1.0)
    rows.append(("钳位→1", fh.q[0], fh.dq[0], fc.q[0], fc.dq[0]))
    ok = const and np.allclose(fc.q, q_goal) and np.allclose(fc.dq, dq1)
    return {"rows": rows, "checks": [record(
        "对比：direct 全程恒透传目标帧 q/dq（目标时刻 t 被忽略），cubic 于 τ=1 精确到达", ok,
        f"direct 恒定={const}，cubic 到达偏差 {np.max([max_err(fc.q, q_goal), max_err(fc.dq, dq1)]):.1e}")]}


# ============================================================
# ============================================================
# 检查 ④ 之笛卡尔两实现：位姿 IK + 关节三次 / 位置直线 + 姿态球面插值
# ============================================================
def check_cart_ik_cubic(stub: StubArm, q_goal, T: float) -> dict:
    """ik_cubic 全部检查：IK 闭环到达、末端参考定值、起点实时、无效/不可达口径。

    目标位姿取 fkine(q_goal)（IK 闭环即 q(T) 的正运动学位姿回到该目标）；不可达探针 = 目标位置
    沿 x 平移 5 m（远超臂展，逆解必失败）。
    """
    checks = []
    home = np.asarray(stub.home_arm, dtype=float)
    n = home.size
    inst = REGISTRY[IK_CUBIC_NAME]()
    pose_goal = stub.solve_fkine(np.asarray(q_goal, dtype=float))
    stub.set_state(home, np.zeros(n))
    ok_plan = inst.plan(stub, TrajFrame(time=time.time() + T, pose=pose_goal))
    checks.append(record(f"{IK_CUBIC_NAME}：单帧位姿目标 plan 返回 True", ok_plan is True, f"plan={ok_plan!r}"))
    t0 = inst._seg[0] if inst._seg is not None else time.time()   # 白盒取规划时刻（采样基准；GUI 回放同此先例）
    fr = inst.sample(t0 + T)
    p_end = stub.solve_fkine(fr.q)
    err_p = float(np.linalg.norm(p_end.position - pose_goal.position))
    checks.append(record(f"{IK_CUBIC_NAME}：终点 IK 闭环（fkine(q(T)) 位置偏差 ≤ 1e-3）",
                         err_p <= 1e-3, f"位置偏差 {err_p:.2e}（阈 1e-3，同 IK tol 口径）", f"{err_p:.1e}"))
    R_rel = p_end.T[:3, :3] @ pose_goal.T[:3, :3].T
    err_a = float(np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)))
    checks.append(record(f"{IK_CUBIC_NAME}：终点 IK 闭环姿态（等效转角 ≤ 1e-2）",
                         err_a <= 1e-2, f"姿态角 {err_a:.2e}（阈 1e-2）", f"{err_a:.1e}"))
    grid = np.linspace(0.0, T, N_SAMPLE + 1)
    pose_const = all(np.allclose(inst.sample(t0 + tt).pose.position, pose_goal.position, atol=1e-12)
                     and np.allclose(inst.sample(t0 + tt).pose.orientation, pose_goal.orientation, atol=1e-12)
                     for tt in grid)
    checks.append(record(f"{IK_CUBIC_NAME}：末端参考恒为目标位姿定值（{N_SAMPLE + 1} 点）", pose_const,
                         "position/orientation 全程逐点恒等" if pose_const else "存在偏离点"))
    f0 = inst.sample(t0)
    checks.append(record(f"{IK_CUBIC_NAME}：起点取实时状态（q(0)=home、dq(0)=0）",
                         bool(np.allclose(f0.q, home, atol=1e-12))
                         and bool(np.allclose(f0.dq, np.zeros(n), atol=1e-12)),
                         "q(0)=home、dq(0)=0"))
    ret = inst.plan(stub, TrajFrame(time=time.time() + 1.0))      # 仅 q 无 pose：无效目标（关节目标对位姿成员无效）
    checks.append(record(f"{IK_CUBIC_NAME}：仅 q 无 pose 的目标回退恒定 home 且 plan True",
                         ret is True and bool(np.allclose(inst.sample(time.time()).q, home, atol=1e-9)),
                         f"plan={ret!r}，回退恒 home"))
    far = Pose(position=pose_goal.position + np.array([5.0, 0.0, 0.0]),
               orientation=np.asarray(pose_goal.orientation, dtype=float).copy())
    stub.set_state(home, np.zeros(n))
    ret = inst.plan(stub, TrajFrame(time=time.time() + T, pose=far))
    checks.append(record(f"{IK_CUBIC_NAME}：不可达位姿规划失败（plan False，不发布新段）",
                         ret is False, f"plan={ret!r}"))
    return {"checks": checks}


def check_cart_line_slerp(stub: StubArm, q_goal, T: float) -> dict:
    """line_slerp 全部检查：位置共线、SLERP 端点、速度解析式、起点投影衔接、纯末端输出。

    目标位姿 = fkine(home) 的位置平移 [0.10, −0.05, 0.06] + fkine(q_other) 的姿态（FK 保证有效四元数）；
    起点速度取全关节 0.05 rad/s（验证实时速度的直线投影 / 转轴投影衔接）。
    """
    checks = []
    home = np.asarray(stub.home_arm, dtype=float)
    n = home.size
    inst = REGISTRY[LINE_SLERP_NAME]()
    p0 = stub.solve_fkine(home)
    q_other = home + np.round(np.linspace(-0.2, 0.25, n), 2)      # 另一位形：其姿态作目标姿态
    quat_goal = np.asarray(stub.solve_fkine(q_other).orientation, dtype=float)
    x1 = p0.position + np.array([0.10, -0.05, 0.06])
    pose_goal = Pose(position=x1, orientation=quat_goal)
    dq0 = np.full(n, DQ0_DEMO)
    stub.set_state(home, dq0)
    ok_plan = inst.plan(stub, TrajFrame(time=time.time() + T, pose=pose_goal))
    checks.append(record(f"{LINE_SLERP_NAME}：单帧位姿目标 plan 返回 True", ok_plan is True, f"plan={ok_plan!r}"))
    t0 = inst._seg[0] if inst._seg is not None else time.time()
    ts = np.linspace(0.0, T, 2 * N_SAMPLE + 1)
    frames = [inst.sample(t0 + tt) for tt in ts]
    dx = x1 - p0.position
    area = max(float(np.linalg.norm(np.cross(f.pose.position - p0.position, dx))) for f in frames)
    checks.append(record(f"{LINE_SLERP_NAME}：全程位置共线（叉积面积 ≤ 1e-12）",
                         area <= 1e-12, f"最大面积 {area:.1e}（阈 1e-12）", f"{area:.1e}"))
    ep = max(float(np.linalg.norm(frames[0].pose.position - p0.position)),
             float(np.linalg.norm(frames[-1].pose.position - x1)))
    checks.append(record(f"{LINE_SLERP_NAME}：端点位置精确（≤ 1e-9）", ep <= 1e-9,
                         f"端点偏差 {ep:.1e}", f"{ep:.1e}"))
    h = ts[1] - ts[0]
    v_err = max(float(np.linalg.norm((frames[i + 1].pose.position - frames[i - 1].pose.position) / (2 * h)
                                     - frames[i].twist.linear)) for i in range(1, len(ts) - 1))
    checks.append(record(f"{LINE_SLERP_NAME}：线速度 = (x1−x0)·ṡ（中心差分对拍 ≤ 5e-3）",
                         v_err <= 5e-3, f"最大偏差 {v_err:.1e}（阈 5e-3，差分 O(h²)）", f"{v_err:.1e}"))
    c0 = abs(float(frames[0].pose.orientation @ np.asarray(p0.orientation, dtype=float)))
    c1 = abs(float(frames[-1].pose.orientation @ quat_goal))
    checks.append(record(f"{LINE_SLERP_NAME}：SLERP 端点姿态精确（|内积| ≥ 1−1e-9）",
                         c0 >= 1.0 - 1e-9 and c1 >= 1.0 - 1e-9,
                         f"|q(0)·Q0|={c0:.12f}，|q(1)·Q1|={c1:.12f}"))
    axes = [f.twist.angular / np.linalg.norm(f.twist.angular)
            for f in frames if np.linalg.norm(f.twist.angular) > 1e-12]
    ax_dev = max(float(np.linalg.norm(a - axes[0])) for a in axes) if len(axes) > 1 else 0.0
    checks.append(record(f"{LINE_SLERP_NAME}：角速度轴向恒定（沿等效转轴 ê）", ax_dev <= 1e-9,
                         f"轴向最大偏差 {ax_dev:.1e}" if axes else "全程零角速度（目标姿态与起点相同）"))
    v_all = np.asarray(stub.get_jac(home), dtype=float) @ dq0     # 起点实时末端速度（前 3 线 / 后 3 角）
    proj_l = (v_all[:3] @ dx) / (dx @ dx) * dx                    # 线速度的直线方向投影
    proj_w = (v_all[3:] @ axes[0]) * axes[0] if axes else np.zeros(3)   # 角速度的转轴投影
    e0 = float(np.linalg.norm(frames[0].twist.linear - proj_l)) \
        + float(np.linalg.norm(frames[0].twist.angular - proj_w))
    checks.append(record(f"{LINE_SLERP_NAME}：起点速度 = 实时速度的投影（直线方向 / 转轴，≤ 1e-12）",
                         e0 <= 1e-12, f"线+角投影偏差 {e0:.1e}", f"{e0:.1e}"))
    checks.append(record(f"{LINE_SLERP_NAME}：终点速度为 0（缺省口径）",
                         float(np.linalg.norm(frames[-1].twist.linear)) <= 1e-12
                         and float(np.linalg.norm(frames[-1].twist.angular)) <= 1e-12,
                         "线 / 角速度均 ≈ 0"))
    no_joint = all(f.q is None and f.dq is None and f.ddq is None for f in frames)
    checks.append(record(f"{LINE_SLERP_NAME}：纯末端输出（q/dq/ddq 恒 None，不含关节三要素）",
                         no_joint, "不含关节三要素"))
    return {"checks": checks}


# 全量检查入口（GUI 与 headless 共用）
# ============================================================
def run_all_checks(model: str, kin, home, soft, q_goal, T: float, counter: _WarnCounter) -> dict:
    """按目标 q_goal 与时长 T 跑全部检查：起点 (home, DQ0_DEMO) → 终点 (q_goal, DQ1_DEMO)。

    :param model: 型号名（② 与 trapezoid/multi_trapezoid 据此读型号 yaml 的 robotics.trajectory 构造参数）。
    :param kin: 离线 JoyArm 对象（StubArm 的运动学门面来源：笛卡尔两实现的起点位姿/速度与 IK）。
    :return: {"setup": 起终点与 T,
              "contract"/"direct"/"cubic"/"quintic"/"trapezoid"/"cubic_heuristic"/"smooth_poly"/
              "multi_trapezoid"/"cart_ik_cubic"/"cart_line_slerp"/"compare": 各节结构化结果}。
    """
    home = np.asarray(home, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)
    n = home.size
    stub = StubArm(home, kin)
    q0, dq0, dq1 = home.copy(), np.full(n, DQ0_DEMO), np.full(n, DQ1_DEMO)
    with counter:                                        # 仅检查期间挂载告警计数器（块外不截留包内告警）
        return {"setup": {"q0": q0, "dq0": dq0, "q_goal": q_goal, "dq1": dq1, "T": float(T)},
                "contract": check_contract(model, stub, q_goal, dq1, float(T), counter),
                "direct": check_direct(stub, q_goal, soft, counter),
                "cubic": check_cubic(stub, q0, dq0, q_goal, dq1, T, soft, counter),
                "quintic": check_quintic(stub, q0, dq0, q_goal, dq1, T, soft, counter),
                "trapezoid": check_trapezoid(model, stub, q0, dq0, q_goal, dq1, T, soft, counter),
                "cubic_heuristic": check_cubic_heuristic(stub, q0, dq0, q_goal, dq1, T, soft, counter),
                "smooth_poly": check_smooth_poly(stub, q0, dq0, q_goal, dq1, T, soft, counter),
                "multi_trapezoid": check_multi_trapezoid(model, stub, q0, dq0, q_goal, dq1, T, soft, counter),
                "cart_ik_cubic": check_cart_ik_cubic(stub, q_goal, float(T)),
                "cart_line_slerp": check_cart_line_slerp(stub, q_goal, float(T)),
                "compare": compare_planners(stub, q0, dq0, q_goal, dq1, T)}


def flatten_checks(res: dict) -> list:
    """按节序展开全部断言：[(节号, 断言记录)]（条数只随 REGISTRY 成员数定、与输入无关，GUI 表行数据此定死）。"""
    out = []
    for sec, key in (("②", "contract"), ("③", "direct"), ("④", "cubic"), ("④", "quintic"),
                     ("④", "trapezoid"), ("④", "cubic_heuristic"), ("④", "smooth_poly"),
                     ("④", "multi_trapezoid"), ("④", "cart_ik_cubic"), ("④", "cart_line_slerp"),
                     ("⑤", "compare")):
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
    res = run_all_checks(model, arm, home, soft, default_goal(home), T_DEMO, counter)
    st, d, c = res["setup"], res["direct"], res["cubic"]
    q5, tp = res["quintic"], res["trapezoid"]
    ch, sp, mt = res["cubic_heuristic"], res["smooth_poly"], res["multi_trapezoid"]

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
    print("   通用契约对全体注册成员一致（构造口径同 robotics_check.build_instance；")
    print("   笛卡尔位姿目标成员以 pose 目标驱动、终点保持比对 pose 位置）；")
    print("   ③④⑤ 为域内既有 direct/cubic/quintic/trapezoid、多路点三实现（cubic_heuristic/smooth_poly/")
    print("   multi_trapezoid）与笛卡尔两实现（cart_ik_cubic/cart_line_slerp）的特性检查，按注册名点名")
    print("   （⑤ 对比限 direct×cubic），其余新成员不适用。")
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

    section("④ cubic / quintic / trapezoid / 多路点三实现专属检查（域内既有实现，按注册名点名）")
    sub(f"4.1 cubic [t0, t0+T] 均匀采样序列（T = {st['T']:.1f} s，{N_SAMPLE + 1} 点 + 1 行越末钳位行）")
    joints = [f"J{i + 1}" for i in range(n)]
    print("   位置 q（rad）：")
    print_table(["τ", *joints], [(lbl, *(f"{v:+.3f}" for v in q)) for lbl, q, _ in c["seq"]])
    print("   速度 dq（rad/s）：")
    print_table(["τ", *joints], [(lbl, *(f"{v:+.3f}" for v in dq)) for lbl, _, dq in c["seq"]])
    sub(f"4.2 cubic 四边界约束（钳位采样得精确边界，阈 {BOUND_TOL:.0e}）")
    print_table(["约束", "期望(J1)", "实测(J1)", "全关节最大误差", "判定"],
                [(b[0], f"{b[1]:+.3f}", f"{b[2]:+.3f}", f"{b[3]:.2e}", "✅" if b[4] else "❌") for b in c["bounds"]])
    sub("4.3 cubic 五类无效目标：零系数退化段恒保持 home（dq=0）")
    print_table(["无效目标", "plan 返回", "判定"], [(w, r, "✅" if h else "❌") for w, r, h in c["invalid"]])
    sub("4.4 cubic 断言")
    print_checks(c["checks"])
    sub(f"4.5 quintic 六边界约束（位置/速度/加速度，非零端加速度，阈 {BOUND_TOL:.0e}）")
    print_table(["约束", "期望(J1)", "实测(J1)", "全关节最大误差", "判定"],
                [(b[0], f"{b[1]:+.3f}", f"{b[2]:+.3f}", f"{b[3]:.2e}", "✅" if b[4] else "❌") for b in q5["bounds"]])
    sub("4.6 quintic 五类无效目标：零系数退化段恒保持 home（dq=ddq=0）")
    print_table(["无效目标", "plan 返回", "判定"], [(w, r, "✅" if h else "❌") for w, r, h in q5["invalid"]])
    sub("4.7 quintic 断言")
    print_checks(q5["checks"])
    sub("4.8 trapezoid 定向用例（四情形 / T_min 拓展 / v_max 卡位 / 逆行三角形，均核边界+限速+ddq 三值）")
    print_table(["定向用例", "构造", "关键结果", "判定"], tp["cases"])
    sub("4.9 trapezoid 断言")
    print_checks(tp["checks"])
    sub("4.10 cubic_heuristic 定向拼接点速度（同向公式值 / 反号置 0 / 零位移置 0）")
    print_table(["拼接点", "期望 dq(J1)", "实测 dq(J1)", "全关节最大误差", "判定"],
                [(j[0], f"{j[1]:+.4f}", f"{j[2]:+.4f}", f"{j[3]:.2e}", "✅" if j[4] else "❌")
                 for j in ch["junctions"]])
    sub("4.11 cubic_heuristic 断言")
    print_checks(ch["checks"])
    sub("4.12 smooth_poly 断言")
    print_checks(sp["checks"])
    sub("4.13 multi_trapezoid 定向用例（主路非零起末速 + 滑过偏差 / 停-走回退 / 逐关节 v_max）")
    print_table(["定向用例", "构造", "关键结果", "判定"], mt["cases"])
    sub("4.14 multi_trapezoid 断言")
    print_checks(mt["checks"])
    ci, cl = res["cart_ik_cubic"], res["cart_line_slerp"]
    sub("4.15 cart_ik_cubic 断言（位姿 IK + 关节三次：IK 闭环 / pose 定值 / 无效与不可达口径）")
    print_checks(ci["checks"])
    sub("4.16 cart_line_slerp 断言（位置直线 + SLERP：共线 / 端点 / 速度解析式 / 起点投影 / 纯末端输出）")
    print_checks(cl["checks"])

    section("⑤ 同一目标双规划器并排对比：direct 忽略目标时刻 t")
    print("   同一目标帧、同一 τ 网格并排采样（以关节 J1 为代表，其余关节同理）：")
    print_table(["τ", "direct q(J1)", "direct dq(J1)", "cubic q(J1)", "cubic dq(J1)"],
                [(r[0], *(f"{v:+.3f}" for v in r[1:])) for r in res["compare"]["rows"]])
    print_checks(res["compare"]["checks"])
    print("   - direct 只取单帧关节域，目标时刻 t 不参与计算：采样一步到位，q/dq 原样透传；")
    print("   - cubic 以 T = t − 规划时刻 解三次多项式：沿 [0,T] 平滑过渡，τ=1 精确到达；")
    print("   - quick_start/06_fsm_motion.py 回放逐点下发 set_target_joint(t, q)：默认 direct 时 t 被忽略、")
    print("     退化为位置直传流——这正是该例程回放前将 traj 域切到 cubic 规划器的原因。")

    section("⑥ 分析结论")
    sub("6.1 全成员通用契约结论（按成员分行：构造 + 6 项契约的结论与关键数值，新成员按此表逐项对比优化）")
    print_table(["注册名", *(h for h, _ in CONTRACT_ITEMS)], matrix_rows(res["contract"]["matrix"]))
    print("   各列判据（未通过项的完整原因见下方「❌ 未通过」行与 ② 断言明细）：")
    print_table(["契约项", "判据"], CONTRACT_ITEMS)
    sub("6.2 域内既有九实现行为对照（direct/cubic/quintic/trapezoid + 多路点三实现 + 笛卡尔两实现，③④ 专属节结论）")
    print_table(["测试项", "direct（单帧关节域直传）", "cubic（三次多项式）",
                 "quintic（五次多项式）", "trapezoid（梯形速度）",
                 "cubic_heuristic（启发式三次拼接）", "smooth_poly（加速度平滑拼接）",
                 "multi_trapezoid（抛物线过渡拼接）",
                 "cart_ik_cubic（位姿 IK + 关节三次）", "cart_line_slerp（直线 + 姿态球面插值）"],
                CONCLUSION_ROWS)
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
            :param q: (N,n) 关节位置；dq/ddq 同形或 None（规划器未透传时该组显「—」占位）。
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
                if data is None:                          # 规划器未透传该域（如 direct 缺 dq）：该组显占位
                    ax.text(0.5, 0.5, "—", ha="center", va="center", transform=ax.transAxes, fontsize=14)
                    continue
                for j in range(self._n_arm):
                    ax.plot(tau, data[:, j], lw=1.2, color=self.JOINT_COLORS[j % len(self.JOINT_COLORS)],
                            label=f"${sym}_{j + 1}$" if ax is self._ax_q else None)  # 图例仅位置组标一次
                ax.grid(alpha=0.3)
            self._ax_q.legend(fontsize=7, ncol=self._n_arm, loc="upper right", columnspacing=0.8,
                              handlelength=1.2)          # 三组同色同名：图例只在首组给出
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
                if hi - lo < 1e-6:                        # 近乎静止（如 direct 透传）：给最小可视范围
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
        """trajectory 交互测试主窗口：启动检查填结论表；「计算」规划-采样-绘图并按当前时刻实时回放。"""

        CHECK_HEADERS = ("节", "检查项", "结论", "数值 / 详情")

        def __init__(self, arm, model: str):
            """构建窗口：检查仅启动跑一次（与「计算」输入解耦），随后按默认目标演示一次规划回放。

            :param arm: 离线 JoyArm 对象（域信息、home_arm、软限位、pin_model 与 fkine 门面）。
            :param model: 型号名。
            """
            super().__init__()
            self._arm = arm
            self._model = model
            self._home = np.asarray(arm.home_arm, dtype=float)  # 链式起点初值 / 无效目标回退基准
            self._soft = arm.joint_limits_soft_arm       # 随机用例采样域（启动检查用）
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
            self._res = run_all_checks(model, self._arm, self._home, self._soft,
                                       default_goal(self._home), T_DEMO, self._counter)
            flat = flatten_checks(self._res)             # 检查只此一次：条数与输入无关，结论表行数据此定死
            self._n_checks = len(flat)
            for sec, rec in flat:
                print(f"   [{'✅' if rec['ok'] else '❌'}] {sec} {rec['name']}")
            ok_n = sum(1 for _, rec in flat if rec["ok"])
            print(f"   启动检查完成：断言统计 {ok_n}/{len(flat)} 项通过，用时 {time.perf_counter() - t0:.3f} s")
            self._build_ui()
            self._fill_check_rows(flat)
            self._on_compute()                           # 启动即按默认目标演示（cubic 自 home 起规划并回放）
            self.hint.setStyleSheet("")
            self.hint.setText("启动检查完成并已按默认目标演示；选规划器、改目标 q/dq/ddq/T 后点「计算」重新规划。")

        # ---------------- UI 构建 ----------------
        def _build_ui(self) -> None:
            """左 meshcat 3D 实时姿态，右滚动栏：输入组 + 轨迹曲线面板 + 边界与对比结论表。"""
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
            self.check_table = make_table(self.CHECK_HEADERS, self._n_checks + 1, bold_last=True)  # +汇总行
            rv.addWidget(self._wrap("边界与对比结论表", self.check_table))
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
            names = self._planner_names()
            for name in names:
                self.planner_box.addItem(name)
            if CUBIC_NAME in names:                      # 默认选 cubic：单段平滑、边界行为最直观
                self.planner_box.setCurrentIndex(names.index(CUBIC_NAME))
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
            self.dq_edit.setToolTip("目标帧关节速度；留空 = 不写入该域（规划器按 0，direct 透传 None）")
            row3.addWidget(self.dq_edit, 1)
            row3.addWidget(QLabel("目标 ddq（rad/s²）:"))
            self.ddq_edit = QLineEdit("")
            self.ddq_edit.setToolTip("目标帧关节加速度（quintic 端加速度用）；留空 = 不写入该域")
            row3.addWidget(self.ddq_edit, 1)
            v.addLayout(row3)
            self.hint = QLabel("启动检查中……")
            self.hint.setWordWrap(True)
            v.addWidget(self.hint)
            self.replay_label = QLabel("3D 回放：—")
            v.addWidget(self.replay_label)
            return box

        def _planner_names(self) -> list:
            """下拉框成员清单：既有四实现按教学序在前，其余 REGISTRY 成员按字典序追加（新注册自动入列）。"""
            known = [n for n in (DIRECT_NAME, CUBIC_NAME, QUINTIC_NAME, TRAPEZOID_NAME) if n in REGISTRY]
            return known + sorted(n for n in REGISTRY if n not in known)

        # ---------------- 结论表填充（仅启动一次；检查与「计算」输入解耦） ----------------
        def _fill_check_rows(self, flat: list) -> None:
            """填结论表：逐断言（节/检查项/结论/详情）+ 末行断言统计（启动后不再重填）。"""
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
            self._set_cell(self.check_table, r, 3, f"启动默认目标 q={fmt_vec(default_goal(self._home))}，T={T_DEMO:g} s")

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

        def _on_replay_tick(self) -> None:
            """回放一帧：按当前绝对时刻采样 → 刷新 3D 姿态与曲线游标；到点保持片刻并链式推进起点。"""
            t = time.time()
            fr = self._replay_planner.sample(t)
            self.meshcat_panel.display(fr.q)
            self.plot_panel.set_cursor(t - self._replay_t0)
            if t < self._replay_tend + REPLAY_HOLD:
                off = min(t - self._replay_t0, self._replay_tend - self._replay_t0)
                self.replay_label.setText(
                    f"3D 回放中：τ = {off:.2f} / {self._replay_tend - self._replay_t0:.2f} s")
                return
            self._replay_timer.stop()
            end = self._replay_planner.sample(self._replay_tend + 1.0)  # 终点后采样即钳位保持的终点态
            self._stub.set_state(end.q, end.dq if end.dq is not None else np.zeros_like(end.q), end.ddq)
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
            seg = getattr(planner, "_seg", None)         # 同库白盒读实际段（同 trapezoid_probe）；direct 无 _seg
            if seg is not None:
                # 单段实现 _seg=(t0, T, …)（seg[1] 为时长标量）；多路点拼接实现 _seg=(t0, times, …)
                #（seg[1] 为路点绝对时刻数组，末元素即实际终点时刻）——按 seg[1] 维度分派取终点
                t0 = float(seg[0])
                tend = (t0 + float(seg[1]) if np.ndim(seg[1]) == 0
                        else float(np.asarray(seg[1], dtype=float).reshape(-1)[-1]))
            elif getattr(planner, "_plan", None) is not None:  # multi_joint_trapezoid 发布 _plan=(t_end, …)
                t0, tend = t_now, float(planner._plan[0])
            else:
                t0, tend = t_now, t_now + T              # direct 无段时间：按请求区间采样
            ts = np.linspace(t0, tend, N_PLOT_SAMPLE)    # 自当前 t 采样至段实际终点（含 T_min 拓展）
            frames = [planner.sample(t) for t in ts]
            q_arr = np.array([fr.q for fr in frames], dtype=float)
            dq_arr = (None if frames[0].dq is None       # 规划器未透传域 → None：曲线组显占位
                      else np.array([fr.dq for fr in frames], dtype=float))
            ddq_arr = (None if frames[0].ddq is None
                       else np.array([fr.ddq for fr in frames], dtype=float))
            poses = [self._arm.solve_fkine(q_i) for q_i in q_arr]  # fkine 门面逐点求末端位姿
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
