"""
==============================================================================
JoyArm 机械臂 agent 操控 CLI  (joyarm-ros2-operator skill)
==============================================================================
【功能概要】
    经 ROS2 接口操控运行中的 JoyArm 节点（joyarm_node 或同接口节点），全部子命令输出
    统一 JSON（{"ok": bool, "data": … | "error": …}，退出码 0/1），供 AI agent 直接调用：
        status      只读：joint_states 一帧 + 末端位姿 + get_state（运动态/事件/连接/使能）
        tcp         只读：末端位姿（基座系）
        move_joints 运动级：按关节名发目标（未指定关节保持当前位形），可选等待到位
        gripper     运动级：夹爪 open/close
        event       安全类：hold / resume / stop / disable（stop/disable 永远放行）
        wait_state  只读：等待指定运动态

【原理简介】
    操控链路 = 本 CLI（rclpy 客户端）→ 运行中的 arm_node（话题 joint_states / ~/tcp_pose /
    ~/target_joint，服务 ~/connect、~/enable、~/gripper、~/start_motion、~/stop_motion、
    ~/get_state、~/set_event）→ joyarm_core → 硬件。安全门控在 CLI 侧前置：只读命令直行；
    运动级命令（move_joints/gripper）须 --confirm 显式确认，且 move_joints 先经 joyarm_core
    离线对象校验关节名与软限位（越限直接拒绝并列出合法区间），未指定的关节保持当前值
    （防单关节指令意外牵动其他关节）；安全类（stop/disable）无门控永远放行。四元数换序、
    类型互转等约定与 arm_node 的 adapters 一致（CLI 侧只组 JointState，不涉及四元数）。

【环境与运行】
    # 0. ROS2 Jazzy + apt 依赖 + joyarm_code.pth（仅首次；见 joyarm-ros2pkg-creator SKILL.md §1）

    # 1. source ROS2（每次新终端）
    source /opt/ros/jazzy/setup.bash

    # 2. 启动目标臂的节点（离线联调用 offline:=true；另一终端）
    ros2 launch joyarm_node arm.launch.py offline:=true

    # 3. 运行本 CLI（在 joyarm_code/ 目录下；<ns> 为多臂命名空间，缺省无）
    python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py status
    python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py --namespace arm1 tcp
    python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py move_joints \
        --joints joint1=0.5,joint2=-0.3 --confirm           # 运动级须 --confirm
    python3 .agents/skills/joyarm-ros2-operator/scripts/arm_operator.py event stop    # 安全停止，无门控

【预期输出】
    每条命令一行 JSON（UTF-8 中文原样）。ok=true 退出码 0；ok=false 退出码 1。
    节点未运行 / 话题无数据 / 服务超时 / 目标被门控或限位拒绝，均输出 {"ok": false, "error": …}。
==============================================================================
"""
from __future__ import annotations

import argparse                        # 命令行参数解析（子命令）
import json                           # 统一 JSON 输出
import math                           # 有限值校验
import sys                            # sys.path 注入与进程退出码
import time                           # 超时与到位轮询
from pathlib import Path              # 路径定位

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # joyarm_code 入 path（上溯 4 级），供 joyarm_core 导入

import rclpy                                                    # ROS2 Python 客户端库
from rclpy.node import Node                                     # 客户端节点基类
from sensor_msgs.msg import JointState as JointStateMsg         # 关节状态（目标通道与状态帧）
from std_srvs.srv import SetBool, Trigger                       # 通用服务类型

MODEL_DEFAULT = "rebot_arm_b601_dm"     # 缺省型号（关节名与软限位查询用）
TOL_ARRIVE_DEFAULT = 0.05               # 到位判据（rad，与 cfg arrival_tol.q 同口径）
EVENT_MAP = {                           # event 子命令 → (服务名, 载荷)
    "hold": ("~/set_event", "HOLDING"),     # 保持
    "resume": ("~/set_event", "NORMAL"),    # 恢复运动
    "disable": ("~/set_event", "DISABLE"),  # 失能
    "stop": ("~/stop_motion", None),        # 安全停止（回零并失能，阻塞服务）
}
STATES = ("disable", "zero", "home", "motion", "hold", "damp")   # wait_state 可等待的运动态


def emit(ok: bool, data=None, error=None, hint=None) -> int:
    """统一 JSON 输出与退出码；hint 为恢复建议（如先 event stop）。"""
    payload = {"ok": ok}                                        # 基本结构
    if ok:
        payload["data"] = data                                  # 成功数据
    else:
        payload["error"] = error                                # 失败原因
        if hint:
            payload["hint"] = hint                              # 恢复建议
    print(json.dumps(payload, ensure_ascii=False))              # 单行 JSON
    return 0 if ok else 1                                       # 退出码


class OperatorClient:
    """rclpy 一次性客户端：话题单帧读取 + 服务调用（带超时），供各子命令复用。"""

    def __init__(self, namespace: str, timeout: float) -> None:
        """创建客户端节点并按命名空间解析绝对话题/服务名。

        :param namespace: 多臂命名空间（可为空串）。
        :param timeout: 话题/服务默认超时秒数。
        """
        self.node = Node("arm_operator")                        # 客户端节点（不复用目标节点名）
        self.timeout = timeout                                  # 默认超时
        ns = namespace.strip("/")                               # 去首尾斜杠
        self.base = f"/{ns}/arm_node" if ns else "/arm_node"    # 目标节点私有名前缀
        self.prefix = f"/{ns}" if ns else ""                    # 全局名前缀（joint_states）

    def spin_for(self, condition, timeout: float) -> bool:
        """自旋直到条件为真或超时。"""
        deadline = time.monotonic() + timeout                   # 截止时刻
        while not condition():                                  # 条件未满足
            if time.monotonic() > deadline:                     # 超时
                return False
            rclpy.spin_once(self.node, timeout_sec=0.05)        # 短自旋
        return True                                             # 条件达成

    def topic_frame(self, topic: str, msg_type, timeout: float = None):
        """读取指定话题一帧消息；超时返回 None。"""
        timeout = self.timeout if timeout is None else timeout  # 超时缺省
        holder = {}                                             # 消息持有器（闭包写入）

        def _cb(msg):                                           # 订阅回调
            holder["msg"] = msg                                 # 存首帧

        sub = self.node.create_subscription(msg_type, topic, _cb, 10)   # 订阅
        try:                                                    # 保证销毁
            if not self.spin_for(lambda: "msg" in holder, timeout):     # 等一帧
                return None                                     # 超时
            return holder["msg"]                                # 首帧
        finally:
            self.node.destroy_subscription(sub)                 # 清理订阅

    def call_service(self, srv_name: str, srv_type, request=None, timeout: float = None):
        """调用服务并等待应答；返回 (成功?, 应答对象)；超时/无服务返回 (False, None)。"""
        timeout = self.timeout if timeout is None else timeout  # 超时缺省
        rel = srv_name.split("~/", 1)[-1] if "~/" in srv_name else srv_name   # 私有名 → 相对名
        client = self.node.create_client(srv_type, f"{self.base}/{rel}")     # 客户端（绝对名）
        try:                                                    # 保证销毁
            if not client.wait_for_service(timeout_sec=timeout):  # 服务不存在（节点未运行/旧版节点）
                return False, None                              # 无服务
            future = client.call_async(request if request is not None else srv_type.Request())   # 异步调用
            if not self.spin_for(future.done, timeout * 3):     # 阻塞服务（如 stop_motion）给足时间
                return False, None                              # 超时
            return True, future.result()                        # 应答
        finally:
            self.node.destroy_client(client)                    # 清理客户端


# ============================================================
# 只读命令
# ============================================================
def cmd_status(op: OperatorClient, args) -> int:
    """status：joint_states 一帧 + 末端位姿 + get_state JSON。"""
    js = op.topic_frame(f"{op.prefix}/joint_states", JointStateMsg)   # 关节状态帧
    if js is None:                                              # 无数据
        return emit(False, error=f"joint_states {op.timeout:g}s 内无消息（节点未运行或未发布？）")
    data = {                                                    # 成功数据组装
        "joint_states": {"name": list(js.name), "position": [round(v, 6) for v in js.position]},
        "tcp": _tcp_data(op),                                   # 末端位姿（可能 None）
        "state": _state_data(op),                               # get_state JSON（可能 None）
    }
    return emit(True, data=data)


def _tcp_data(op: OperatorClient):
    """读取 ~/tcp_pose 一帧并转 dict；无数据返回 None。"""
    from geometry_msgs.msg import PoseStamped                   # 局部导入（仅 status/tcp 用）
    msg = op.topic_frame(f"{op.base}/tcp_pose", PoseStamped)    # 一帧
    if msg is None:                                             # 无数据
        return None
    p, q = msg.pose.position, msg.pose.orientation              # 位置与四元数（xyzw）
    return {"frame_id": msg.header.frame_id,                    # 基座系帧名
            "position_m": [round(p.x, 6), round(p.y, 6), round(p.z, 6)],
            "quaternion_xyzw": [round(q.x, 6), round(q.y, 6), round(q.z, 6), round(q.w, 6)]}


def _state_data(op: OperatorClient):
    """调用 ~/get_state 并解析 message JSON；无服务/解析失败返回 None。"""
    ok, resp = op.call_service("~/get_state", Trigger)          # 状态查询服务
    if not ok or resp is None or not resp.success:              # 不可用（旧版节点/离线异常）
        return None
    try:                                                        # message 承载 JSON
        return json.loads(resp.message)
    except json.JSONDecodeError:                                # 非 JSON（理论不至）
        return None


def cmd_tcp(op: OperatorClient, args) -> int:
    """tcp：末端位姿一帧。"""
    tcp = _tcp_data(op)                                         # 末端位姿
    if tcp is None:                                             # 无数据
        return emit(False, error=f"~/tcp_pose {op.timeout:g}s 内无消息（节点未运行或未发布？）")
    return emit(True, data=tcp)


# ============================================================
# 运动级命令（--confirm 门控 + 软限位校验）
# ============================================================
def _arm_model_info(model: str):
    """离线构造 joyArm 取关节名与软限位（只读，不触硬件）。"""
    from joyarm_core import joyArm                              # 局部导入（缺依赖时给出环境提示）
    arm = joyArm(model)                                         # 离线构造
    try:                                                        # 保证关闭
        return (tuple(arm.get_joint_names_arm("all")), arm.joint_limits_soft_arm)
    finally:
        arm.close()


def _parse_joints(spec: str) -> dict:
    """解析 "joint1=0.5,joint2=-0.3" → {joint1: 0.5, …}；格式错返回 None。"""
    out = {}                                                    # 解析结果
    for item in filter(None, spec.split(",")):                  # 逐对
        if "=" not in item:                                     # 无等号
            return None
        name, _, val = item.partition("=")                      # 拆名值
        try:                                                    # 数值转换
            out[name.strip()] = float(val)
        except ValueError:                                      # 非数值
            return None
    return out or None                                          # 空规格拒绝


def cmd_move_joints(op: OperatorClient, args) -> int:
    """move_joints：软限位校验 → 未指定关节保持当前值 → 发布 ~/target_joint → 可选等待到位。"""
    if not args.confirm:                                        # 运动级门控
        return emit(False, error="运动级命令需 --confirm 显式确认（先 status 复核当前位形）",
                   hint="加 --confirm 重发；随时可 `event stop` 安全停止")
    wanted = _parse_joints(args.joints)                         # 解析目标
    if wanted is None:                                          # 格式非法
        return emit(False, error=f"joints 规格无法解析：{args.joints!r}（应为 joint1=0.5,joint2=-0.3）")
    try:                                                        # 关节名与软限位（离线只读）
        names, limits = _arm_model_info(args.model)
    except Exception as exc:                                    # joyarm_core 不可用
        return emit(False, error=f"joyarm_core 不可用：{exc}",
                   hint="按 joyarm-ros2pkg-creator SKILL.md §1 装环境（apt + joyarm_code.pth）")
    unknown = [n for n in wanted if n not in names]             # 非法关节名
    if unknown:                                                 # 有则拒绝
        return emit(False, error=f"未知关节 {unknown}；可用：{list(names)}")
    for i, n in enumerate(names):                               # 逐目标软限位校验
        if n in wanted and not (limits.q_min[i] - 1e-9 <= wanted[n] <= limits.q_max[i] + 1e-9):
            return emit(False, error=f"{n}={wanted[n]:.4g} 超软限位 "
                                     f"[{limits.q_min[i]:.4g}, {limits.q_max[i]:.4g}]，已拒绝")
    state_probe = _state_data(op)                               # 离线预检（节点侧亦拒收，此为前置反馈）
    if state_probe is not None and state_probe.get("offline") is True:
        return emit(False, error="目标臂节点处于离线模式（offline:=true），拒收运动目标",
                   hint="offline:=false 重启节点后再发；离线联调请只用只读命令")
    js = op.topic_frame(f"{op.prefix}/joint_states", JointStateMsg)   # 当前帧（补未指定关节）
    if js is None:                                              # 无当前位形
        return emit(False, error="joint_states 无消息，无法确定未指定关节的保持值")
    table = dict(zip(js.name, js.position))                     # 当前名 → 角
    q_goal = [wanted.get(n, table.get(n, float("nan"))) for n in names]   # 按名序组装
    if any(math.isnan(v) for v in q_goal):                      # 帧缺名
        return emit(False, error="当前帧缺少部分关节，无法组装完整目标")
    msg = JointStateMsg()                                       # 目标消息
    msg.name = list(names)                                      # 本体关节名序
    msg.position = [float(v) for v in q_goal]                   # 目标角
    pub = op.node.create_publisher(JointStateMsg, f"{op.base}/target_joint", 10)   # 目标通道
    try:                                                        # 发布（等匹配到订阅端再发）
        deadline = time.monotonic() + op.timeout                # 等待窗口
        while pub.get_subscription_count() < 1 and time.monotonic() < deadline:
            rclpy.spin_once(op.node, timeout_sec=0.05)          # 短自旋
        pub.publish(msg)                                        # 发布目标
    finally:
        op.node.destroy_publisher(pub)                          # 清理
    data = {"published": True, "names": list(names),            # 基础结果
            "q_goal_rad": [round(v, 6) for v in q_goal]}
    if not args.wait:                                           # 不等到位即返回
        data["note"] = "目标已发布；到达时长由节点 target_duration 参数决定，运动执行需 FSM 运行中"
        return emit(True, data=data)
    t0 = time.monotonic()                                       # 到位轮询
    while time.monotonic() - t0 < args.arrive_timeout:          # 限时轮询
        js2 = op.topic_frame(f"{op.prefix}/joint_states", JointStateMsg, timeout=1.0)   # 最新帧
        if js2 is not None:                                     # 有帧
            cur = dict(zip(js2.name, js2.position))             # 当前位形
            err = max(abs(cur.get(n, float("inf")) - v) for n, v in zip(names, q_goal))   # 最大误差
            if err <= args.tol:                                 # 到位
                data["arrived"] = True
                data["err_rad"] = round(err, 6)
                return emit(True, data=data)
    data["arrived"] = False                                     # 超时未到位
    return emit(False, error=f"{args.arrive_timeout:g}s 内未到位（tol={args.tol:g} rad）",
               hint="FSM 未运行或目标不可达？先 `status` 查看 state，必要时 `event stop`")


def cmd_gripper(op: OperatorClient, args) -> int:
    """gripper：open/close 经 ~/gripper 服务。"""
    if not args.confirm:                                        # 运动级门控
        return emit(False, error="运动级命令需 --confirm 显式确认", hint="加 --confirm 重发")
    req = SetBool.Request()                                     # true=open / false=close
    req.data = args.action == "open"
    ok, resp = op.call_service("~/gripper", SetBool, req)       # 调用服务
    if not ok or resp is None:                                  # 无服务/超时
        return emit(False, error=f"~/gripper 服务不可用或超时（节点未运行/离线模式拒绝？）")
    if not resp.success:                                        # 节点拒绝（离线模式等）
        return emit(False, error=resp.message)
    return emit(True, data={"action": args.action, "message": resp.message})


# ============================================================
# 安全类与等待命令
# ============================================================
def cmd_event(op: OperatorClient, args) -> int:
    """event：hold/resume/disable 经 ~/set_event；stop 经 ~/stop_motion（均无门控放行）。"""
    srv_name, payload = EVENT_MAP[args.action]                  # 映射
    req = Trigger.Request()                                     # 通用请求
    if payload is not None:                                     # set_event 走 message
        req.message = payload
    ok, resp = op.call_service(srv_name, Trigger, req, timeout=30.0)   # stop 阻塞，给足超时
    if not ok or resp is None:                                  # 无服务/超时
        return emit(False, error=f"{srv_name} 服务不可用或超时（节点未运行？）")
    if not resp.success:                                        # 节点拒绝（如离线模式）
        return emit(False, error=resp.message)
    return emit(True, data={"action": args.action, "message": resp.message})


def cmd_wait_state(op: OperatorClient, args) -> int:
    """wait_state：轮询 ~/get_state 直至运动态达成或超时。"""
    t0 = time.monotonic()                                       # 起始时刻
    state = None                                                # 最近一次状态（超时报告用）
    while time.monotonic() - t0 < args.timeout:                 # 限时轮询
        state = _state_data(op)                                 # 当前状态
        if state is not None and state.get("state") == args.state:   # 达成
            return emit(True, data={"state": state["state"], "event": state.get("event"),
                                    "waited_s": round(time.monotonic() - t0, 3)})
        time.sleep(0.2)                                         # 轮询间隔
    cur = state.get("state") if state else "未知"               # 当前态
    return emit(False, error=f"{args.timeout:g}s 内未到 {args.state} 态（当前 {cur}）")


# ============================================================
# 入口
# ============================================================
def build_parser() -> argparse.ArgumentParser:
    """子命令与公共参数定义。"""
    parser = argparse.ArgumentParser(                            # 顶层解析器
        description="JoyArm 机械臂 agent 操控 CLI（joyarm-ros2-operator）：JSON 进出，运动级命令需 --confirm")
    parser.add_argument("--namespace", default="", metavar="NS", help="目标臂命名空间（多臂；缺省无）")   # ns
    parser.add_argument("--model", default=MODEL_DEFAULT, metavar="型号", help="关节名/软限位查询用型号")   # 型号
    parser.add_argument("--timeout", type=float, default=3.0, metavar="秒", help="话题/服务默认超时")   # 超时
    sub = parser.add_subparsers(dest="command", required=True)  # 子命令
    sub.add_parser("status", help="读状态：joint_states + 末端位姿 + get_state")   # status
    sub.add_parser("tcp", help="读末端位姿")                    # tcp
    p_mv = sub.add_parser("move_joints", help="发关节目标（运动级，--confirm）")   # move_joints
    p_mv.add_argument("--joints", required=True, metavar="名=值,…", help='如 "joint1=0.5,joint2=-0.3"')
    p_mv.add_argument("--confirm", action="store_true", help="运动级确认开关")
    p_mv.add_argument("--wait", action="store_true", help="发布后等待到位（在线 FSM 有效）")
    p_mv.add_argument("--tol", type=float, default=TOL_ARRIVE_DEFAULT, metavar="rad", help="到位容差")
    p_mv.add_argument("--arrive-timeout", type=float, default=10.0, metavar="秒", help="到位等待上限")
    p_gr = sub.add_parser("gripper", help="夹爪 open/close（运动级，--confirm）")   # gripper
    p_gr.add_argument("action", choices=["open", "close"], help="动作")
    p_gr.add_argument("--confirm", action="store_true", help="运动级确认开关")
    p_ev = sub.add_parser("event", help="安全事件 hold/resume/stop/disable（无门控）")   # event
    p_ev.add_argument("action", choices=sorted(EVENT_MAP), help="动作")
    p_ws = sub.add_parser("wait_state", help="等待运动态")       # wait_state
    p_ws.add_argument("--state", required=True, choices=STATES, help="目标运动态")
    p_ws.add_argument("--timeout", type=float, default=10.0, metavar="秒", help="等待上限")
    return parser


def main() -> None:
    """入口：解析 → 建 rclpy 客户端 → 分发子命令 → 统一 JSON 输出。"""
    args = build_parser().parse_args()                          # 解析参数
    rclpy.init()                                                # 初始化 rclpy
    try:                                                        # 保证关闭
        op = OperatorClient(args.namespace, args.timeout)       # 客户端
        try:                                                    # 分发（wait_state 的 timeout 覆盖）
            handlers = {"status": cmd_status, "tcp": cmd_tcp, "move_joints": cmd_move_joints,
                        "gripper": cmd_gripper, "event": cmd_event, "wait_state": cmd_wait_state}
            sys.exit(handlers[args.command](op, args))          # 以命令退出码退出
        finally:
            op.node.destroy_node()                              # 清理客户端节点
    finally:
        rclpy.try_shutdown()                                    # 收尾 rclpy


if __name__ == "__main__":                                      # 直接运行入口
    main()
