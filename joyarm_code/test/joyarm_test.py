"""通过 JoyArm 公开接口测试指定型号。

默认打开可交互 GUI，`--headless` 使用 Agent CLI。两种形态共用同一套测试逻辑。
GUI 提供型号、测试编号、参数输入、确认按钮和终端输出窗口，供人工使用。
CLI 直接在终端输入和输出，适合 Agent 调用。真机项目仍仅由现场人员逐项确认。

接入与复测流程见 .agents/skills/joyarm-arm-creator/SKILL.md。--model 填型号名。

切换到代码库
    cd joyarm_code

创建虚拟环境并安装项目指定的 Python 和依赖
    uv sync

CLI 列出测试项
    uv run python test/joyarm_test.py --headless --list

CLI 检查三件套和离线功能（只查工厂四步用 --step factory）
    uv run python test/joyarm_test.py --headless --model rebot_arm_b601_dm --step offline

GUI 直接运行脚本，填写型号和测试编号
    uv run python test/joyarm_test.py

离线检查、后端验收和整机标定完成后，由现场人员在交互终端逐项测试
    uv run python test/joyarm_test.py --model rebot_arm_b601_dm --step 10

连接时会设模式，可能写增益，退出时可能失能。支撑好机械臂，清空工作区，确认急停可用。
真机每次只选一个编号。设零会改写整组标定。状态机启动后会经 home 进入运动，正常停机会回零。
退出码 0 表示所选项通过，1 表示失败，2 表示用法错误，3 表示有未验证项，130 表示中断。
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from joyarm_core import ControlMode, JointState, MotionState, Pose, SafetyEvent, STATE_FROM, TrajFrame, joyArm, listArm
from joyarm_core.backend import REGISTRY
from joyarm_core.joyarm import load_config
from joyarm_core.robotics.trajectory import REGISTRY as PLANNERS

# 与后端小幅测试一致的幅度上限。目标的关节、方向和数值须由现场人员指定。
MAX_DELTA = 0.025  # rad
MAX_SPEED = 0.1    # rad/s
PULSE = 0.5        # s
MOVE_TIME = 2.0    # s，状态机目标时刻相对下发时刻的偏移
GUI_MODE = False   # GUI 子进程通过 stdin 接收窗口按钮发送的确认
OFFLINE = {
    0: "型号配置与三个配置段", 1: "硬件后端注册", 2: "模型目录、网格目录和 URDF 路径",
    3: "型号列表、工厂构造与初始状态", 4: "配置副本、关节顺序、限位、位形与采样",
    5: "六域算法查询、切换、频率与恢复（规划器用模拟反馈）", 6: "正逆运动学及位姿回代",
    7: "雅可比、阻尼伪逆与逆动力学", 8: "关节、笛卡尔目标和帧序列", 9: "事件映射与监视规则",
}
ONLINE = {
    10: "本体与末端连接、反馈、模式、故障码、在线计算与断开",
    11: "状态可视化与实物核对",
    23: "读参数 --part --param", 30: "切换模式并读回 --part --mode",
    33: "使能再失能 --part", 37: "参数原值写回并复读 --part --param",
    38: "永久改写整组零位 --part（仅重新标定时）",
    41: "MIT 按配置增益原位保持 --part", 42: "位置直控 --part --joint --delta",
    43: "速度直控后发零速 --part --joint --speed", 44: "末端动作 --action",
    50: "清错并复读故障码 --part（先排除故障原因）",
    60: "状态机关节目标 --joint --delta", 61: "状态机笛卡尔目标 --joint --delta --planner --controller",
    62: "监视规则触发 HOLD 并恢复 MOTION", 63: "状态机单个事件 --event",
}


class Skip(Exception):
    """本项尚未验证。"""


def check(ok, reason):
    if not ok:
        raise AssertionError(f"joyarm_test.py - 验证失败：{reason}")


def finite(value, shape, label):
    a = np.asarray(value, dtype=float)
    check(a.shape == shape and np.isfinite(a).all(), f"{label} 应为有限数组 {shape}，实测 {value}")
    return a


def check_range(q, limits, label):
    check(np.all((limits.q_min <= q) & (q <= limits.q_max)), f"{label} 越限，q={q}")


def check_model(model, step):
    """前三项可在型号缺件时单独排障。构造仍由工厂执行全套自检。"""
    if step == 2:
        base = ROOT / "joyarm_core" / "robot_model" / model
        urdf = base / "urdf" / f"{model}.urdf"
        missing = [p for p in (base, base / "meshes", urdf.parent) if not p.is_dir()]
        if not urdf.is_file():
            missing.append(urdf)
        check(not missing, f"请补齐模型路径 {missing}")
        print(urdf)
        return
    cfg = load_config(model)
    if step == 0:
        for key in ("joyarm", "robotics", "backend"):
            check(isinstance(cfg.get(key), dict), f"config/{model}.yaml 缺少字典段 {key}")
    else:
        name = cfg["backend"].get("name")
        check(isinstance(name, str) and name in REGISTRY, f"backend.name={name!r} 未注册，可选 {sorted(REGISTRY)}")
        print(f"{name} → {REGISTRY[name].__name__}")


def check_initial(arm):
    check(arm.is_connected_arm is not True and arm.is_connected_end is not True, "构造后意外连接")
    check(arm.get_current_motion_state() is MotionState.DISABLE and arm.get_event() is SafetyEvent.DISABLE,
          "初始状态或事件不是 DISABLE")
    check(arm.get_target_trajframe() is None, "初始目标非空")


def check_config(arm):
    cfg = arm.get_config()
    frame = cfg["joyarm"]["frame_end"]
    cfg["joyarm"]["frame_end"] = None
    check(arm.get_config()["joyarm"]["frame_end"] == frame, "修改配置副本影响原对象")
    check(arm.pin_model.nq == arm.n_arm and arm.pin_model.existFrame(frame), f"本体维度或工具帧 {frame} 不匹配")
    for part in ("arm", "end"):
        joints = cfg["backend"].get(part, {}).get("joints", [])
        n = getattr(arm, f"n_{part}")
        names = getattr(arm, f"get_joint_names_{part}")
        check(n == len(joints) and names() == tuple(j["name"] for j in joints), f"{part} 关节顺序不符")
        check(all(names(i) == name for i, name in enumerate(names(), 1)), f"{part} 单关节查询不符")
        if not n:
            continue
        hard = getattr(arm, f"joint_limits_hard_{part}")
        soft = getattr(arm, f"joint_limits_soft_{part}")
        for key in ("q_min", "q_max", "dq_max", "tau_max"):
            np.testing.assert_allclose(getattr(hard, key), [j[key] for j in joints])
        np.testing.assert_array_equal(getattr(arm, f"zero_{part}"), np.zeros(n))
        np.testing.assert_allclose(getattr(arm, f"neutral_{part}"), (soft.q_min + soft.q_max) / 2)
        home = getattr(arm, f"home_{part}")
        np.testing.assert_allclose(home, cfg["joyarm"][f"home_{part}"])
        check_range(home, soft, f"{part} home")
        check_range(finite(getattr(arm, f"rand_q_{part}")(), (n,), "采样"), soft, f"{part} 采样")
        print(f"{part} 软限位 [{soft.q_min}, {soft.q_max}]，home={home}")


def check_solvers(arm):
    specs = arm.get_config()["robotics"]
    missing = []
    # 切换规划器会先试规划。空目标也需要起点，仅在本项用 home 模拟静止反馈。
    state = JointState(t=time.time(), q=arm.home_arm.copy(), dq=np.zeros(arm.n_arm), tau=np.zeros(arm.n_arm))
    with patch.object(arm, "get_state_arm", return_value=state):
        for key, domain in (("fkine", "fkine"), ("ikine", "ikine"), ("jacobian", "jac"),
                            ("dynamics", "dyn"), ("trajectory", "traj"), ("control", "ctrl")):
            entries = specs.get(key)
            if not entries:
                missing.append(key)
                continue
            entries = entries if isinstance(entries, list) else [entries]
            names = [s if isinstance(s, str) else s["name"] for s in entries]
            loaded = getattr(arm, f"get_{domain}_solvers")()
            active = getattr(arm, f"get_activated_{domain}_solver")
            select = getattr(arm, f"set_{domain}_solver")
            check(sorted(names) == sorted(loaded) and active() == names[0], f"{key} 加载列表或默认项不符")
            print(f"{key} 默认 {names[0]}，已加载 {loaded}")
            for i in [*range(1, len(names)), 0]:
                check(select(names[i]) and active() == names[i], f"{key} 切换到 {names[i]} 失败")
                hz = {"traj": "plan_hz", "ctrl": "ctrl_hz"}.get(domain)
                if hz:
                    check(getattr(arm, hz) == entries[i][hz], f"{names[i]} 的 {hz} 不符")
    if missing:
        raise Skip(f"未配置 {missing}，其余域已检查")


def check_kinematics(arm):
    specs = arm.get_config()["robotics"]
    if not specs.get("fkine"):
        raise Skip("未配置正运动学，无法做位姿回代")
    q = arm.home_arm
    pose = arm.solve_fkine(q)
    finite(pose.position, (3,), "TCP 位置")
    np.testing.assert_allclose(np.linalg.norm(finite(pose.orientation, (4,), "四元数")), 1, atol=1e-6)
    print(f"home TCP={pose}")
    if not specs.get("ikine"):
        raise Skip("正运动学已检查，未配置逆运动学")
    default = arm.get_activated_ikine_solver()
    for name in arm.get_ikine_solvers():
        check(arm.set_ikine_solver(name), f"无法选择 {name}")
        result = arm.solve_ikine(pose, q0=q)
        check(result.success, f"{name} 未找到 home 位姿的逆解")
        solution = finite(result.q, (arm.n_arm,), name)
        np.testing.assert_allclose(arm.solve_fkine(solution).T, pose.T, atol=1e-4, err_msg=name)
        try:
            results = arm.solve_ikine_all(pose)
        except RuntimeError as exc:
            if not isinstance(exc.__cause__, NotImplementedError):
                raise
            print(f"{name} 仅支持单解")
            continue
        check(results.success and len(results.q) > 0, f"{name} 全解为空")
        for row in finite(results.q, (len(results.q), arm.n_arm), name):
            np.testing.assert_allclose(arm.solve_fkine(row).T, pose.T, atol=1e-4, err_msg=name)
    check(arm.set_ikine_solver(default), "逆解算法恢复失败")


def check_math(arm):
    specs = arm.get_config()["robotics"]
    q, n = arm.home_arm, arm.n_arm
    if specs.get("jacobian"):
        jac = finite(arm.get_jac(q), (6, n), "雅可比")
        inv = finite(arm.get_jac_pinv_damped(q, damping=1e-3), (n, 6), "阻尼伪逆")
        np.testing.assert_allclose((jac.T @ jac + 1e-6 * np.eye(n)) @ inv, jac.T, atol=1e-8)
    if specs.get("dynamics"):
        dq = np.linspace(0.01, 0.05, n)
        mass = finite(arm.get_mass_matrix(q), (n, n), "质量矩阵")
        np.testing.assert_allclose(mass, mass.T, atol=1e-8)
        tau = finite(arm.solve_idyn(q, dq, -dq), (n,), "逆动力学")
        coriolis = finite(arm.get_coriolis(q, dq), (n,), "科氏项")
        gravity = finite(arm.get_gravity(q), (n,), "重力项")
        np.testing.assert_allclose(tau, mass @ (-dq) + coriolis + gravity, atol=1e-8)
    missing = [key for key in ("jacobian", "dynamics") if not specs.get(key)]
    if missing:
        raise Skip(f"未配置 {missing}")


def check_targets(arm):
    t = time.time() + 1
    q = arm.home_arm.copy()
    arm.set_target_joint(t, q)
    joint = arm.get_target_trajframe()
    check(joint.time == t and np.array_equal(joint.q, q), "关节目标读回不符")
    pose = Pose()
    arm.set_target_cart(t + 1, pose)
    cart = arm.get_target_trajframe()
    check(cart.time == t + 1 and cart.pose == pose, "笛卡尔目标读回不符")
    arm.set_target_trajframe([joint, cart])
    copy = arm.get_target_trajframe()
    check(copy == [joint, cart], "帧序列读回不符")
    joint.q[0] += 1
    copy[0].q[0] -= 1
    check(np.array_equal(arm.get_target_trajframe()[0].q, q), "目标帧未隔离输入或输出")
    arm.set_target_trajframe(None)
    check(arm.get_target_trajframe() is None, "清空目标失败")


def check_monitor(arm):
    for event, target in STATE_FROM.items():
        arm.set_event(event)
        check(arm.get_event() is event and arm.get_target_motion_state() is target, f"{event} 映射不符")
        check(arm.get_current_motion_state() is MotionState.DISABLE, "未启动 FSM 却发生状态迁移")
    arm.set_event(SafetyEvent.NORMAL)
    arm.set_monitor_rules([lambda *_: SafetyEvent.HOLDING, lambda *_: SafetyEvent.DISABLE])
    try:
        arm.start_monitor()
        fsm = arm.get_config()["joyarm"]["MotionFSM"]
        deadline = time.monotonic() + 1 + 2 / float(fsm.get("monitor_hz", fsm.get("fsm_hz", 50)))
        while arm.get_event() is not SafetyEvent.DISABLE and time.monotonic() < deadline:
            time.sleep(0.01)
        check(arm.get_event() is SafetyEvent.DISABLE, "监视器未选中最高级别事件")
    finally:
        arm.stop_monitor()
        arm.set_monitor_rules([])


CHECKS = {4: check_config, 5: check_solvers, 6: check_kinematics, 7: check_math, 8: check_targets, 9: check_monitor}


# ---------- 现场单项测试 ----------
def confirm(prompt):
    if (not sys.stdin.isatty() and not GUI_MODE) or input(f"{prompt}。输入 yes 确认，其他输入取消：").strip() != "yes":
        raise Skip("未获现场确认")


class BackendWarnings(logging.Handler):
    """send_* 没有成功返回值，后端拒绝命令或内核失败时可能仅记录告警。"""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.message = None

    def emit(self, record):
        if record.name.startswith("joyarm_core.backend") and self.message is None:
            self.message = record.getMessage()

    def verify(self):
        check(self.message is None, f"后端告警，须核实：{self.message}")


class Motors:
    """本体和末端共用同一组 JoyArm *_arm / *_end 公开接口。"""

    def __init__(self, arm, part, warnings):
        self.arm = arm
        self.part = part
        self.warnings = warnings
        self.n = getattr(arm, f"n_{part}")
        if not self.n:
            raise Skip(f"{part} 未配置驱动关节")
        cfg = arm.get_config()["backend"]
        self.cfg = cfg[part]
        self.period = 1 / float(cfg.get("state_refresh_hz", 20))
        check(0 < self.period < np.inf, "刷新周期无效")
        self.hard = getattr(arm, f"joint_limits_hard_{part}")
        self.soft = getattr(arm, f"joint_limits_soft_{part}")

    def call(self, method, *args):
        return getattr(self.arm, f"{method}_{self.part}")(*args)

    def read(self, *, allow_fault=False):
        self.warnings.verify()
        check(getattr(self.arm, f"is_connected_{self.part}") is True, f"{self.part} 已失连")
        state = self.call("get_state")
        check(state is not None and 0 <= time.time() - state.t <= 2 * self.period, f"{self.part} 无新鲜反馈")
        finite(state.q, (self.n,), "q")
        codes = finite(state.error, (self.n,), "状态码")
        for key in ("dq", "tau", "temp_mos", "temp_rotor"):
            value = getattr(state, key)
            if value is not None:
                finite(value, (self.n,), key)
        if not allow_fault:
            check(np.isin(codes, (0, 1)).all() and self.call("check_error"), f"{self.part} 故障码 {codes}")
        self.warnings.verify()
        return state

    def updated(self, since, *, allow_fault=False):
        """只接受操作之后的新帧，防止从缓存读到操作前的状态。"""
        deadline = time.monotonic() + max(1, 4 * self.period)
        while time.monotonic() < deadline:
            state = self.read(allow_fault=allow_fault)
            if state.t > since:
                return state
            time.sleep(min(self.period, 0.02))
        raise TimeoutError(f"joyarm_test.py - {self.part} 反馈时间戳未更新")

    def connect(self, allow_fault):
        check(self.call("connect") is True, f"{self.part} 连接失败")
        mode = self.call("get_mode")
        expected = ControlMode(self.cfg.get("default_mode", "mit").lower())
        check(mode is expected, f"{self.part} 默认模式应为 {expected}，实际 {mode}")
        state = self.updated(time.time(), allow_fault=allow_fault)
        snapshot = getattr(self.arm, f"joint_state_{self.part}")
        check(snapshot.t >= state.t, f"{self.part} 缓存时间戳落后")
        print(f"{self.part} {mode.name}，状态码 {self.call('get_error')}，反馈 {state}")
        return state

    def mode(self, mode):
        check(self.call("set_mode", mode) == 1 and self.call("get_mode") is mode, f"{mode.name} 设置或读回失败")

    def disabled_state(self):
        state = self.read()
        check(np.all(state.error == 0), f"{self.part} 电机未全部失能，请先核实")
        return state

    def power(self, enabled):
        method = "enable" if enabled else "disable"
        check(self.call(method) == 1, f"{self.part} {method} 失败")
        state = self.updated(time.time())
        check(getattr(self.arm, f"is_enabled_{self.part}") is enabled and np.all(state.error == int(enabled)),
              f"{self.part} {method} 后反馈不符 {state.error}")


def check_settings(group, args):
    step = args.step
    if step in (23, 37):
        original = group.call("read_param", args.param)
        values = finite(original, (group.n,), args.param)
        print(f"{group.part} {args.param}={original}")
        if step == 37:
            confirm("已确认该键可写，允许整组写回上述原值")
            group.disabled_state()
            check(np.array_equal(group.call("read_param", args.param), values), "等待期间原值变化，取消写入")
            check(group.call("write_param", args.param, original) == 1, "参数写回失败")
            actual = finite(group.call("read_param", args.param), (group.n,), args.param)
            np.testing.assert_allclose(actual, values, rtol=1e-6, atol=1e-9)
    elif step == 30:
        confirm(f"允许整组切换到 {args.mode} 模式，可能写增益")
        group.disabled_state()
        group.mode(ControlMode(args.mode))
    elif step == 33:
        confirm("支撑已就绪，允许整组使能再失能")
        group.disabled_state()
        try:
            group.power(True)
        finally:
            group.power(False)
    elif step == 38:
        q = group.disabled_state().q
        print(f"{group.part} 全部 {group.n} 个关节当前 q={q}")
        confirm(f"确认 {group.part} 整组已在标定零位，允许永久改写原标定")
        check(np.allclose(group.disabled_state().q, q, atol=1e-3, rtol=0), "位置变化，取消设零")
        check(group.call("set_zero") == 1, "设零失败，须逐关节复核标定")
        state = group.updated(time.time())
        print(f"设零后 q={state.q}")
        check(group.call("is_in_q", np.zeros(group.n)), "设零后读数不在零位容差内")
    elif step == 50:
        confirm("已排除故障原因，允许清除整组错误")
        check(not np.any(group.read(allow_fault=True).error == 1), "清错前仍有电机使能")
        check(group.call("clear_error") is True, "清错失败")
        # 缓存中可能还有旧故障码，等新帧到达再判断结果。
        codes = group.updated(time.time(), allow_fault=True).error
        print(f"清错后状态码 {codes}")
        check(np.all(codes == 0) and group.call("check_error"), "清错后仍有故障或未失能")


def offset_target(group, q, args):
    """直控以当前反馈为起点，FSM 以 home 为起点。速度项检查脉冲期间的预计行程。"""
    index = args.joint - 1
    check(0 <= index < group.n, f"关节号须在 1～{group.n}")
    target = q.copy()
    if args.step == 43:
        check(abs(args.speed) <= min(group.soft.dq_max[index], group.hard.dq_max[index]), "超过关节限速")
        target[index] += args.speed * PULSE
    else:
        target[index] += args.delta
    for limits in (group.soft, group.hard):
        check_range(q, limits, "起点")
        check_range(target, limits, "目标")
    return target


def direct_motion(group, args):
    step = args.step
    mode = {41: ControlMode.MIT, 42: ControlMode.POSITION, 43: ControlMode.VELOCITY, 44: ControlMode.POSITION}[step]
    q = group.disabled_state().q.copy()
    check_range(q, group.hard, "当前位置")
    target = offset_target(group, q, args) if step in (42, 43) else q
    print(f"{group.part} 切换 {mode.name} 后使能，当前 q={q} rad")
    if step == 41:
        check_range(q, group.soft, "保持位置")
        gains = finite([[j["MIT"]["kp"], j["MIT"]["kd"]] for j in group.cfg["joints"]], (group.n, 2), "MIT 增益")
        check(np.all(gains[:, 0] > 0) and np.all(gains[:, 1] >= 0), "原位保持需要正 kp、非负 kd")
        print(f"原位保持 {PULSE} s，逐关节 [kp, kd]={gains.tolist()}")
    elif step == 42:
        print(f"关节 {args.joint} 偏移 {args.delta} rad，整组目标 q={target}，限速与限流取配置")
    elif step == 43:
        dq = np.zeros(group.n)
        dq[args.joint - 1] = args.speed
        print(f"dq={dq} rad/s，持续 {PULSE} s 后发零速，预计 q={target}")
    else:
        print(f"末端动作 {args.action!r}，按后端定义的行程执行")
    confirm("已核对方向、行程和控制参数，允许执行并失能")
    group.disabled_state()
    group.mode(mode)
    check(np.allclose(group.disabled_state().q, q, atol=1e-3, rtol=0), "状态变化，请重新预览")
    try:
        group.power(True)
        start = group.read().q
        check(np.allclose(start, q, atol=1e-3, rtol=0), "使能后位置变化，停止发送")
        if step in (42, 43):
            offset_target(group, start, args)
        if step == 42:
            check(abs(start[args.joint - 1] - q[args.joint - 1]) < abs(args.delta) / 2, "起点偏差过大")
        if step == 43:
            try:
                group.call("send_velocity", dq)
                deadline = time.monotonic() + PULSE
                while time.monotonic() < deadline:
                    moving = group.read()
                    check_range(moving.q, group.soft, "速度测试反馈")
                    time.sleep(max(0, min(0.02, deadline - time.monotonic())))
            finally:
                group.call("send_velocity", np.zeros(group.n))
        elif step == 44:
            group.arm.set_action_end(args.action)
        elif step == 42:
            group.call("send_position", target)
        else:
            group.call("send_mit", start)
        group.warnings.verify()
        time.sleep(PULSE if step != 44 else 2)
        state = group.updated(time.time())
        print(f"执行后 q={state.q}，dq={state.dq}")
        check_range(state.q, group.hard, "执行后位置")
        if step == 41:
            check(group.call("is_in_q", start), "MIT 保持偏差超过到位容差")
        if step in (42, 43):
            i = args.joint - 1
            check((state.q[i] - start[i]) * (target[i] - q[i]) > 0, "未测得指定方向的位移")
            if step == 42:
                check(group.call("is_in_q", target) and abs(state.q[i] - target[i]) < abs(args.delta) / 2,
                      "位置未到达指定目标")
            else:
                check(state.dq is not None and abs(state.dq[i]) < abs(args.speed) / 2, "零速后未确认减速")
    finally:
        group.power(False)


def preview_path(arm, target, pose):
    """独立试规划，排除把目标当绘图中心或退回保持帧的规划器。不向运行中的对象写目标。"""
    name = arm.get_activated_traj_solver()
    specs = arm.get_config()["robotics"]["trajectory"]
    specs = specs if isinstance(specs, list) else [specs]
    params = next(spec for spec in specs if spec["name"] == name)
    planner = PLANNERS[name](**{k: v for k, v in params.items() if k not in ("name", "plan_hz")})
    home = arm.home_arm
    state = JointState(t=time.time(), q=home.copy(), dq=np.zeros_like(home), tau=np.zeros_like(home))
    frame = TrajFrame(time=state.t + MOVE_TIME, q=target if pose is None else None, pose=pose)
    preview = SimpleNamespace(home_arm=home, get_state_arm=lambda: state, solve_fkine=arm.solve_fkine,
                              solve_ikine=arm.solve_ikine, get_jac=arm.get_jac)
    check(planner.plan(preview, frame), "试规划失败")
    # 各采样点按上一步姿态求最近逆解，检查是否偏离预览的小幅运动。
    q = home
    box = arm.tcp_limits.workspace_box
    for t in np.linspace(state.t, frame.time, 11):
        sample = planner.sample(t)
        if sample.q is not None:
            q = finite(sample.q, home.shape, "规划关节角")
            if sample.dq is not None:
                dq = finite(sample.dq, home.shape, "规划关节速度")
                check(np.all(abs(dq) <= arm.joint_limits_soft_arm.dq_max), "规划采样超过软限速")
        else:
            solution = arm.solve_ikine(sample.pose, q0=q)
            check(solution.success, "采样位姿无逆解")
            q = finite(solution.q, home.shape, "采样逆解")
        check_range(q, arm.joint_limits_soft_arm, "规划采样")
        check(np.max(abs(q - home)) <= MAX_DELTA + 1e-3, "规划采样超出小幅运动范围")
        if box is not None:
            xyz = arm.solve_fkine(q).position
            check(np.all((box[:, 0] <= xyz) & (xyz <= box[:, 1])), f"采样点超出 TCP 工作空间 {xyz}")
    check(np.max(abs(q - target)) < np.max(abs(target - home)) / 2, "规划终点不符，请核对单点规划器")


def fsm_motion(group, args):
    arm = group.arm
    if args.planner:
        check(arm.set_traj_solver(args.planner), "规划器切换失败")
    if args.controller:
        check(arm.set_ctrl_solver(args.controller), "控制器切换失败")
    print(f"规划器 {arm.get_activated_traj_solver()}，控制器 {arm.get_activated_ctrl_solver()}")
    initial = group.disabled_state().q
    check_range(initial, group.hard, "当前关节位置")
    print(f"启动将切模式并使能，当前 q={initial} → home={arm.home_arm} → MOTION")
    event = SafetyEvent.NORMAL
    pose = None
    if args.step in (60, 61):
        target = offset_target(group, arm.home_arm, args)
        print(f"关节 {args.joint} 相对 home 偏移 {args.delta} rad，目标 q={target}，目标时刻为下发后 {MOVE_TIME} s")
        if args.step == 61:
            pose = arm.solve_fkine(target)
            print(f"由目标关节角求得 TCP 目标 {pose}，实际逆解可能带动多个关节")
        preview_path(arm, target, pose)
    elif args.step == 62:
        print("用一次测试规则触发 HOLDING → HOLD，再恢复 NORMAL → HOME → MOTION")
    else:
        event = SafetyEvent(args.event)
        print(f"请求 {event.name} → {STATE_FROM[event].name}")
    direct_stop = event in (SafetyEvent.DAMPING, SafetyEvent.DISABLE)
    if direct_stop:
        print("阻尼或失能后直接失能，不回零。进入 DISABLE 时状态机会尝试清错。")
    else:
        print(f"正常停机经 home → 零位 {arm.zero_arm} → 失能，不改写标定")
    confirm("已核对算法、路径、支撑与急停，允许上述自动动作")
    check(np.allclose(group.disabled_state().q, initial, atol=1e-3, rtol=0), "位置变化，请重新预览")
    timeout = float(arm.get_config()["joyarm"].get("runtime", {}).get("move_wait_timeout", 10))
    check(np.isfinite(timeout) and timeout > 0, "等待超时配置无效")

    def wait_event(expected):
        state = STATE_FROM[expected]
        deadline = time.monotonic() + timeout
        while arm.get_current_motion_state() is not state and time.monotonic() < deadline:
            group.read()
            time.sleep(0.02)
        check(arm.get_current_motion_state() is state and arm.wait_for_motion_state(state) == 1
              and arm.get_target_motion_state() is state and arm.get_event() is expected,
              f"未完成 {expected.name} → {state.name}，当前 {arm.get_current_motion_state().name}")
        print(f"{expected.name} → {state.name}")

    arm.start_motion_fsm()
    wait_event(SafetyEvent.NORMAL)
    check(arm.is_in_q_arm(arm.home_arm), "进入 MOTION 时未到 home")
    if args.step in (60, 61):
        i = args.joint - 1
        # 默认到位容差可能比测试偏移还大，起点和终点分别用半个偏移量复核。
        radius = abs(args.delta) / 2
        start = group.read().q
        check(abs(start[i] - arm.home_arm[i]) < radius, "起点偏差过大，无法检验该偏移")
        arrival = time.time() + MOVE_TIME
        if pose is None:
            arm.set_target_joint(arrival, target)
        else:
            arm.set_target_cart(arrival, pose)
        deadline = time.monotonic() + timeout + MOVE_TIME
        while time.monotonic() < deadline:
            state = group.read()
            actual = state.q
            check_range(actual, group.soft, "运动反馈")
            check(arm.get_event() is SafetyEvent.NORMAL, "运动期间事件变化")
            if state.t >= arrival and abs(actual[i] - target[i]) < radius and arm.is_in_q_arm(target):
                if pose is None or arm.is_in_pose_arm(pose):
                    print(f"到位反馈 q={actual}")
                    break
            time.sleep(0.02)
        else:
            raise TimeoutError(f"joyarm_test.py - 目标等待超时：实测 {actual}，目标 {target}")
    elif args.step == 62:
        def hold_on_feedback(state, end, motion, current):
            if state is not None and motion is MotionState.MOTION:
                return SafetyEvent.HOLDING

        arm.set_monitor_rules(hold_on_feedback)
        try:
            arm.start_monitor()
            wait_event(SafetyEvent.HOLDING)
        finally:
            arm.stop_monitor()
            arm.set_monitor_rules([])
        arm.set_event(SafetyEvent.NORMAL)
        wait_event(SafetyEvent.NORMAL)
    else:
        arm.set_event(event)
        wait_event(event)
    arm.stop_motion_fsm()
    state = group.updated(time.time())
    check(arm.get_current_motion_state() is MotionState.DISABLE and arm.get_target_trajframe() is None,
          "停机后状态或目标缓存未复位")
    check(arm.is_enabled_arm is False and np.all(state.error == 0), "停机后未确认失能")
    if not direct_stop:
        check(arm.is_in_q_arm(arm.zero_arm), f"停机后未确认回零，q={state.q}")


def run_online(arm, args):
    warnings = BackendWarnings()
    parts = [args.part]
    if args.step in (10, 11):
        parts = ["arm", "end"] if arm.n_end else ["arm"]
    groups = [Motors(arm, part, warnings) for part in parts]
    for group in groups:
        if args.joint is not None:
            check(1 <= args.joint <= group.n, f"关节号须为 1～{group.n}")
        print(f"{group.part} {group.cfg.get('channel')}，协议 {group.cfg.get('protocol')}，"
              f"默认模式 {group.cfg.get('default_mode', 'mit')}，{group.call('get_joint_names')}")
    confirm("已完成离线与后端验收，设备、支撑、工作区和急停已核对。允许连接、设置模式、可能写入增益和退出失能")
    logger = logging.getLogger("joyarm_core")
    logger.addHandler(warnings)
    try:
        for group in groups:
            state = group.connect(allow_fault=args.step == 50)
            if args.step != 50:
                check(np.all(state.error == 0), "连接时电机未全部失能，请先核实")
            if args.step == 10:
                check(group.call("is_in_q", state.q), "快照到位判断与反馈不一致")
                if group.part == "arm" and arm.get_config()["robotics"].get("fkine"):
                    pose = arm.solve_fkine()
                    check(arm.is_in_pose_arm(pose), "在线位姿与反馈不符")
                    print(f"实测 TCP={pose}")
        if args.step == 11:
            try:
                arm.start_state_viz()
                confirm("已观察模型、关节反馈与实物，结束显示")
            finally:
                arm.stop_state_viz()
        elif args.step in (41, 42, 43, 44):
            direct_motion(groups[0], args)
        elif args.step >= 60:
            fsm_motion(groups[0], args)
        elif args.step != 10:
            check_settings(groups[0], args)
        for group in reversed(groups):
            group.disabled_state()
            group.call("disconnect")
            check(getattr(arm, f"is_connected_{group.part}") is False, f"{group.part} 断开失败")
        warnings.verify()
    finally:
        logger.removeHandler(warnings)


def parse_args(argv):
    parser = argparse.ArgumentParser(description="JoyArm 整臂测试，默认离线", allow_abbrev=False)
    parser.add_argument("--list", action="store_true", help="仅列出测试项")
    parser.add_argument("--model", help="型号名（YAML 文件主名）")
    parser.add_argument("--step", action="append", help="offline（默认 00～09）、factory（00～03）或单个编号，真机仅限人工")
    parser.add_argument("--part", choices=("arm", "end"), help="本体或末端电机组")
    parser.add_argument("--param", help="已核实可读或可写的参数键")
    parser.add_argument("--mode", choices=[m.value for m in ControlMode])
    parser.add_argument("--joint", type=int, help="组内关节号，从 1 开始")
    parser.add_argument("--delta", type=float, help=f"42 相对当前位置，60、61 相对 home，0 < |偏移| ≤ {MAX_DELTA} rad")
    parser.add_argument("--speed", type=float, help=f"0 < |速度| ≤ {MAX_SPEED} rad/s，{PULSE} s 后发送零速指令")
    parser.add_argument("--action", help="该型号支持的无额外参数的末端动作名")
    parser.add_argument("--planner", help="已配置、与目标匹配的单点规划器注册名")
    parser.add_argument("--controller", help="与规划器输出匹配的控制器注册名")
    parser.add_argument("--event", choices=[e.value for e in SafetyEvent if e is not SafetyEvent.NORMAL])
    parser.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gui", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.list:
        return args
    if args.step and len(args.step) != 1:
        parser.error("每次只能指定一个 --step")
    args.step = args.step[0] if args.step else "offline"
    if not args.model or Path(args.model).name != args.model or args.model in (".", ".."):
        parser.error("用 --model 指定型号名，或用 --list 查看测试项")
    if args.step.isdecimal():
        args.step = int(args.step)
    step = args.step
    if step not in ("offline", "factory") and step not in OFFLINE and step not in ONLINE:
        parser.error("请用 --step 指定 offline、factory 或单个编号，详见 --list")
    required = {
        23: ("part", "param"), 30: ("part", "mode"), 33: ("part",), 37: ("part", "param"),
        38: ("part",), 41: ("part",), 42: ("part", "joint", "delta"), 43: ("part", "joint", "speed"),
        44: ("action",), 50: ("part",), 60: ("joint", "delta"), 61: ("joint", "delta", "planner", "controller"),
        63: ("event",),
    }.get(step, ())
    for key in required:
        if getattr(args, key) in (None, ""):
            parser.error(f"第 {step} 项需要 --{key}")
    allowed = {"model", "list", "step", "headless", "gui", *required}
    if step in (60, 61, 62, 63):
        allowed.update(("planner", "controller"))
    for key, value in vars(args).items():
        if key not in allowed and value is not None:
            parser.error(f"第 {step} 项不接受 --{key}")
    if args.joint is not None and args.joint < 1:
        parser.error("--joint 从 1 开始")
    for key, limit in (("delta", MAX_DELTA), ("speed", MAX_SPEED)):
        value = getattr(args, key)
        if value is not None and not 0 < abs(value) <= limit:
            parser.error(f"--{key} 须满足 0 < 绝对值 ≤ {limit}")
    if step in ONLINE:
        if not sys.stdin.isatty() and not args.gui:
            parser.error("真机项目仅限现场人员在交互终端逐项确认")
        if args.part is None:
            args.part = "end" if step == 44 else "arm"
    return args


def cli_main(argv=None):
    args = parse_args(argv)
    global GUI_MODE
    GUI_MODE = args.gui
    if args.list:
        for title, items in (("离线 offline，前四项为 factory", OFFLINE), ("真机，仅限人工单项确认", ONLINE)):
            print(title)
            for step, label in items.items():
                print(f"  {step:02}  {label}")
        return 0

    steps = {"offline": list(OFFLINE), "factory": list(range(4))}.get(args.step, [args.step])
    print(f"型号 {args.model}，测试项 {args.step}")
    results = []
    for step in steps:
        label = OFFLINE[step] if step in OFFLINE else ONLINE[step]
        print(f"\n{step:02} {label}", flush=True)
        try:
            if step < 3:
                check_model(args.model, step)
            else:
                if step == 3:
                    check(args.model in listArm(), "未列入可用型号")
                with joyArm(args.model) as arm:
                    check_initial(arm)
                    if step == 3:
                        print(f"本体 {arm.n_arm} 轴 {arm.get_joint_names_arm()}")
                        print(f"末端 {arm.n_end} 轴 {arm.get_joint_names_end()}")
                        print(f"home={arm.home_arm} rad，规划/控制频率 {arm.plan_hz}/{arm.ctrl_hz} Hz")
                    elif step in CHECKS:
                        CHECKS[step](arm)
                    elif step in ONLINE:
                        run_online(arm, args)
                if step in ONLINE:
                    answer = input("实物动作、反馈和停止情况均符合预期？yes=符合，no=不符，其他=待核实：").strip()
                    check(answer != "no", "现场反馈不符")
                    if answer != "yes":
                        raise Skip("待核实实物表现")
            result = "PASS"
        except (Skip, EOFError) as exc:
            result = "SKIP"
            print(exc or "未确认")
        except KeyboardInterrupt:
            print(f"\n[中断] {step:02}，真机测试请立即核实设备状态")
            return 130
        except Exception as exc:
            result = "FAIL"
            print(f"{type(exc).__name__} {exc}")
        results.append(result)
        print(f"[{result}] {step:02} {label}")
        if result == "FAIL":
            break
    print(f"\nSUMMARY  PASS={results.count('PASS')}  FAIL={results.count('FAIL')}  SKIP={results.count('SKIP')}"
          f"  未执行={len(steps) - len(results)}")
    if "FAIL" in results:
        return 1
    return 3 if "SKIP" in results else 0


main = cli_main


def _gui_args(values: dict[str, str]) -> list[str]:
    args = []
    for key in ("model", "step", "part", "param", "mode", "joint", "delta", "speed", "action",
                "planner", "controller", "event"):
        if values.get(key):
            args.extend([f"--{key}", values[key]])
    return args


def gui_main() -> int:
    """启动整臂测试窗口，用 --gui 子进程执行本脚本并接收交互确认。"""
    from PySide6.QtCore import QProcess, Qt
    from PySide6.QtWidgets import (
        QApplication, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
        QPushButton, QPlainTextEdit, QVBoxLayout, QWidget,
    )

    fields = [
        ("型号 --model", "model", "rebot_arm_b601_dm"),
        ("测试组或编号 --step", "step", "offline"),
        ("本体或末端 --part", "part", ""),
        ("参数名 --param", "param", ""),
        ("电机模式 --mode", "mode", ""),
        ("关节号 --joint", "joint", ""),
        ("位置偏移 --delta", "delta", ""),
        ("速度 --speed", "speed", ""),
        ("末端动作 --action", "action", ""),
        ("规划器 --planner", "planner", ""),
        ("控制器 --controller", "controller", ""),
        ("安全事件 --event", "event", ""),
    ]
    defaults = {key: default for _, key, default in fields}
    raw = sys.argv[1:]
    for index, token in enumerate(raw):
        if not token.startswith("--"):
            continue
        key = token[2:]
        if key in defaults and index + 1 < len(raw) and not raw[index + 1].startswith("--"):
            defaults[key] = raw[index + 1]

    class TestWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("JoyArm 整臂测试")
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
    logging.basicConfig(format="%(levelname)s %(message)s")
    if any(flag in sys.argv for flag in ("--headless", "--gui", "--help", "--list")):
        sys.exit(cli_main())
    sys.exit(gui_main())
