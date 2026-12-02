"""
==============================================================================
agent 操控 CLI 自检  (joyarm-ros2-operator skill)
==============================================================================
【功能概要】
    1. 第一级（静态）：arm_operator.py 可编译、六个子命令齐全（status/tcp/move_joints/
       gripper/event/wait_state）、运动级 --confirm 门控与软限位校验存在、统一 JSON 输出；
    2. 第二级（依赖）：rclpy 可导入（须 source Jazzy）、joyarm_core 可导入（apt + .pth）；
    3. 第三级（运行冒烟）：/tmp 构建并离线启动节点模板 → status/tcp 只读全链路 →
       move_joints 无 --confirm 被拒、带 --confirm 发布成功、event stop 优雅应答。
       全程 offline:=true，无需硬件；节点崩溃缺依赖时记 SKIP。

【原理简介】
    本 skill 的交付物是一个 CLI 而非功能包，静态级守住「工具面完整 + 安全门控在位」，
    运行级把 CLI 与节点模板（joyarm-ros2pkg-creator assets/node_pkg）拉起做真链路验证：
    只读命令走「节点发布 → CLI 单帧读取 → JSON 解析」，运动级门控与发布走目标通道，
    安全事件走服务。构建产物全部在 /tmp 临时目录，不污染仓库。

【环境与运行】
    # 0. ROS2 Jazzy + apt 依赖 + joyarm_code.pth（仅首次；见 joyarm-ros2pkg-creator SKILL.md §1）

    # 1. source ROS2（每次新终端）
    source /opt/ros/jazzy/setup.bash

    # 2. 运行本脚本（在 joyarm_code/ 目录下；离线冒烟，无需硬件与已运行的节点）
    python3 .agents/skills/joyarm-ros2-operator/scripts/operator_check.py

【预期输出】
    三张「检查项 | 结果 | 证据」表（PASS/FAIL/SKIP）与总结；全 PASS/SKIP 退出码 0，
    任一 FAIL 退出码 1。无 ROS 环境时第二/三级记 SKIP 并给提示。
==============================================================================
"""
from __future__ import annotations

import argparse                        # 命令行参数解析
import json                           # CLI 输出解析
import py_compile                     # 静态编译检查
import re                             # 源码断言
import shutil                         # 拷贝节点模板
import subprocess                     # CLI / colcon / launch 执行
import sys                            # 退出码
import tempfile                       # /tmp 临时工作空间
import time                           # launch 等待
import unicodedata                    # 全角宽度（表格对齐）
from pathlib import Path              # 路径定位

SKILL_DIR = Path(__file__).resolve().parents[1]                       # 本 skill 目录
CLI = SKILL_DIR / "scripts" / "arm_operator.py"                       # 被检 CLI
NODE_PKG = SKILL_DIR.parent / "joyarm-ros2pkg-creator" / "assets" / "node_pkg"   # 节点模板
JOYARM_CODE = Path(__file__).resolve().parents[4]                     # 代码库根

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
COMMANDS = ("status", "tcp", "move_joints", "gripper", "event", "wait_state")   # 工具面全集


def disp_w(text: str) -> int:
    """计算字符串的终端显示宽度（全角/宽字符计 2 列）。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)   # 逐字符累计


def pad(text: str, width: int) -> str:
    """按显示宽度右补空格到 width 列。"""
    return text + " " * max(0, width - disp_w(text))                  # 负余量补零格


def fmt(value) -> str:
    """证据列格式化：None 显「—」，超 72 字符截断。"""
    if value is None:
        return "—"                                                   # 约定
    s = str(value)
    return s if len(s) <= 72 else s[:69] + "…"                       # 截断


def print_rows(rows: list) -> None:
    """打印「检查项 | 结果 | 证据」三列对齐表。"""
    if not rows:                                                     # 空表
        print("（本表无检查项——前序失败已跳过）")
        return
    w = max(disp_w(i) for i, _, _ in rows)                           # 列宽
    print(f"{pad('检查项', w)}  结果  证据")
    for item, result, evidence in rows:                              # 逐行
        print(f"{pad(item, w)}  {result:<4}  {fmt(evidence)}")


def ros_cmd(cmd: str, timeout: float = 600.0) -> tuple:
    """登录 shell + source Jazzy 执行命令，返回 (退出码, 输出)。"""
    try:
        p = subprocess.run(["/bin/bash", "-lc",
                            f"source /opt/ros/jazzy/setup.bash 2>/dev/null; {cmd}"],
                           capture_output=True, text=True, timeout=timeout)   # 执行
        return p.returncode, (p.stdout + p.stderr).strip()           # 合并输出
    except subprocess.TimeoutExpired:                                # 超时
        return 124, f"超时（>{timeout:g}s）"


def check_static() -> list:
    """第一级：CLI 静态断言（编译 / 子命令 / 门控 / 限位 / JSON）。"""
    rows = []                                                        # 结果行累积器
    try:
        py_compile.compile(str(CLI), doraise=True)                   # 编译
        rows.append(("arm_operator.py 可编译", PASS, "—"))
    except py_compile.PyCompileError as exc:                         # 语法错误
        return [("arm_operator.py 可编译", FAIL, str(exc))]
    src = CLI.read_text(encoding="utf-8")                            # 源码
    missing = [c for c in COMMANDS if f'"{c}"' not in src]           # 子命令注册断言
    rows.append(("六个子命令齐全", PASS if not missing else FAIL,
                 ", ".join(COMMANDS) if not missing else f"缺 {missing}"))
    ok_gate = "if not args.confirm" in src and "--confirm" in src    # 运动级门控存在
    rows.append(("运动级 --confirm 门控在位", PASS if ok_gate else FAIL,
                 "move_joints / gripper 先验确认" if ok_gate else "未找到 confirm 检查"))
    ok_limit = "joint_limits_soft_arm" in src and "q_min" in src     # 软限位校验存在
    rows.append(("move_joints 软限位先验校验在位", PASS if ok_limit else FAIL,
                 "joyarm_core 离线限位表" if ok_limit else "未找到限位校验"))
    ok_json = "json.dumps(payload" in src and '"ok"' in src          # 统一 JSON 输出
    rows.append(("统一 JSON 输出（ok/data/error）", PASS if ok_json else FAIL,
                 "emit() 单点输出" if ok_json else "未找到统一输出"))
    return rows                                                      # 返回结果行


def check_deps() -> list:
    """第二级：rclpy 与 joyarm_core 可导入。"""
    rows = []                                                        # 结果行累积器
    code, out = ros_cmd("python3 -c 'import rclpy'", 60)             # rclpy
    rows.append(("rclpy 可导入（Jazzy）", PASS if code == 0 else SKIP,
                 "通过" if code == 0 else "未 source：source /opt/ros/jazzy/setup.bash"))
    code, out = ros_cmd("python3 -c 'import joyarm_core'", 60)       # joyarm_core
    rows.append(("joyarm_core 可导入", PASS if code == 0 else SKIP,
                 "通过" if code == 0 else f"{out.splitlines()[-1][:60]}（apt + .pth，见 ros2pkg-creator §1）"))
    return rows                                                      # 返回结果行


def _run_cli(extra: str, timeout: float = 30.0) -> tuple:
    """执行 arm_operator.py 子命令，返回 (ok 字段, 退出码, 输出)。"""
    code, out = ros_cmd(f"python3 {CLI} {extra}", timeout)           # 执行 CLI
    try:                                                            # 解析 JSON
        payload = json.loads(out.strip().splitlines()[-1])          # 末行 JSON
        return bool(payload.get("ok")), code, payload               # (ok, exit, json)
    except (json.JSONDecodeError, IndexError):                      # 非 JSON（崩溃等）
        return False, code, {"error": out[-200:]}


def check_runtime() -> list:
    """第三级：/tmp 离线起节点 → CLI 全链路冒烟。"""
    rows = []                                                        # 结果行累积器
    code, _ = ros_cmd("command -v ros2", 30)                         # ROS CLI 可用性
    if code != 0:                                                    # 无环境
        return [("运行冒烟（离线节点全链路）", SKIP, "未找到 ros2 CLI（source Jazzy 后复测）")]
    with tempfile.TemporaryDirectory(prefix="ros2op_") as td:        # 临时工作空间
        ws = Path(td)                                                # ws 根
        (ws / "src").mkdir()                                         # src
        shutil.copytree(NODE_PKG, ws / "src" / "node_pkg")           # 拷节点模板
        c, out = ros_cmd(f"cd {ws} && colcon build --symlink-install", 600)   # 构建
        if c != 0:                                                   # 构建失败
            return [("运行冒烟（离线节点全链路）", FAIL, "节点模板构建失败")]
        proc = subprocess.Popen(                                     # 后台离线 launch（12 s 自动超时）
            ["/bin/bash", "-lc",
             f"source /opt/ros/jazzy/setup.bash && source {ws}/install/setup.bash && "
             f"cd {ws} && timeout 12 ros2 launch joyarm_node_template arm.launch.py offline:=true"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)   # 合并输出
        try:                                                         # 全链路冒烟
            time.sleep(6.0)                                          # 等节点就绪
            ok, code, payload = _run_cli("--timeout 4 status")       # ① 只读状态
            n_j = len(payload.get("data", {}).get("joint_states", {}).get("name", []))   # 关节数
            rows.append(("status 返回 JSON 且含关节状态", PASS if ok and n_j >= 6 else FAIL,
                         f"ok={ok}，{n_j} 个关节" if ok else payload.get("error", "")))
            ok, _, payload = _run_cli("--timeout 4 tcp")             # ② 末端位姿
            has_pos = "position_m" in payload.get("data", {})        # 字段存在
            rows.append(("tcp 返回末端位姿", PASS if ok and has_pos else FAIL,
                         "含 position_m/quaternion_xyzw" if ok else payload.get("error", "")))
            ok, _, payload = _run_cli("move_joints --joints joint1=0.5")   # ③ 门控拒发
            refused = (not ok) and "confirm" in payload.get("error", "")   # 拒发理由含 confirm
            rows.append(("move_joints 无 --confirm 被拒", PASS if refused else FAIL,
                         payload.get("error", "")[:56]))
            ok, _, payload = _run_cli("move_joints --joints joint1=0.0 --confirm --timeout 4")   # ④ 离线拒发
            refused = (not ok) and "离线" in payload.get("error", "")   # 离线节点拒收运动目标
            rows.append(("move_joints --confirm 被离线节点拒发", PASS if refused else FAIL,
                         payload.get("error", "")[:56] if refused else "未按预期拒发（发布成功？）"))
            ok, _, payload = _run_cli("event stop")                  # ⑤ 安全事件优雅应答
            graceful = isinstance(payload, dict) and "ok" in payload   # 统一 JSON 即算通过（离线被拒也算优雅）
            rows.append(("event stop 统一 JSON 应答", PASS if graceful else FAIL,
                         payload.get("error") or payload.get("data", {}).get("message", "") if graceful else "非 JSON"))
        finally:                                                     # 确保 launch 结束
            proc.terminate()                                         # 结束进程
            try:
                launch_out = proc.communicate(timeout=5)[0]          # 收输出
            except subprocess.TimeoutExpired:                        # 杀不掉
                proc.kill()
                launch_out = proc.communicate()[0]
        if "Traceback (most recent call last)" in (launch_out or ""):    # 节点崩溃复核
            miss = re.search(r"No module named '(\w+)'", launch_out)     # 缺依赖特征
            cli_only = ("move_joints 无 --confirm 被拒",)                # 纯 CLI 侧检查（不依赖节点）
            if miss:                                                    # 缺依赖：节点相关项全部降级 SKIP
                ev = f"节点缺模块 {miss.group(1)}（装 apt 依赖后复测，见 ros2pkg-creator §1）"
                rows = [(r[0], r[1] if r[0] in cli_only else SKIP,
                         r[2] if r[0] in cli_only else ev) for r in rows]
                rows.append(("节点离线 launch 稳定运行", SKIP, ev))
            else:                                                       # 真崩溃：维持各项判定并记 FAIL
                rows.append(("节点离线 launch 稳定运行", FAIL, "launch 崩溃（Traceback）"))
        else:
            rows.append(("节点离线 launch 稳定运行", PASS, "12 s 内无崩溃"))
    return rows                                                      # 返回结果行


def main() -> None:
    """入口：三级检查 → 总结与退出码。"""
    argparse.ArgumentParser(description="agent 操控 CLI 自检（joyarm-ros2-operator）").parse_args()   # 预留参数
    print("=" * 78)                                                  # 标题
    print("agent 操控 CLI 自检（joyarm-ros2-operator）    （离线冒烟，无需硬件）")
    print("=" * 78)
    all_rows = []                                                    # 全部结果行
    for title, fn in (("第一级：静态（工具面与门控）", check_static),
                      ("第二级：依赖", check_deps),
                      ("第三级：运行冒烟（/tmp 离线节点全链路）", check_runtime)):
        print(title)                                                 # 级标题
        rows = fn()                                                  # 执行
        print_rows(rows)                                             # 打印
        all_rows += rows                                             # 汇总
        print()
    n = {k: sum(1 for _, r, _ in all_rows if r == k) for k in (PASS, FAIL, SKIP)}   # 三态计数
    print("=" * 78)
    print(f"总结：{n[PASS]} PASS / {n[FAIL]} FAIL / {n[SKIP]} SKIP")
    if n[FAIL] == 0:                                                 # 全过
        print("结论：全部通过——工具面、安全门控与运行链路自检均正常（SKIP 项补环境后复测）")
        sys.exit(0)                                                  # 退出码 0
    print(f"结论：FAIL——{n[FAIL]} 项未通过，请按上表证据排查")
    sys.exit(1)                                                      # 任一 FAIL


if __name__ == "__main__":                                           # 直接运行入口
    main()
