"""`TemplateController` —— Controller 子类实现模板（控制律）

新增控制律的步骤（详见本 skill 的 SKILL.md 第 3 节「七步接入新算法」）：
    1. 拷贝本文件为 `joyarm_core/robotics/control/controller_<new>.py`，类名改为 `<New>Controller`，
       并把全文占位符 `<new>` / `<New>` 替换为算法名（snake_case / 驼峰，如 `joint_pd` / `JointPd`）；
    2. 按控制律所需电机模式覆写类属性 `MODE`，并按 :meth:`step` 的实现要点完成算法；
    3. 在 `robotics/control/__init__.py` 导入新类，并在 `REGISTRY` 加一行 `"<new>_controller": <New>Controller`；
    4. 在 `joyarm_code/` 目录下运行四级自检脚本，按 FAIL 行证据逐项修复，循环至退出码 0：
       `uv run python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py`
       `--domain control --name <new>_controller`；
    5. 运行 `uv run python test/ctrl_test.py <型号> --headless`，按「分析结论」表逐项对比优化，循环至退出码 0
       （GUI 形态去掉 --headless；本域直接实例化被测实现并以 StubArm 仿真，无需 yaml 选配）；
    6. 需经 FSM 使用时，在 `config/<型号>.yaml` 的 `robotics.control` 列表末尾追加（必配 `ctrl_hz`，
       首位默认激活不变），复跑第 4 步：第四级「整机接入」由 SKIP 转为逐项实检；
    7. 全域回归与文档同步（命令见 SKILL.md 第 7 步）：把本文件头 docstring 改为算法介绍
       （算法 / 数据 / 用法三段，参照 `controller_joint_drag_teach.py`）。

契约要点：
    - `MODE` 决定 FSM 进入 MOTION 态时给电机设的模式，`step` 只能用与之对应的下发方法；
    - cfg `robotics.control` 条目必配 `ctrl_hz`（JoyArm 剥离消费，不传构造器），其余键透传构造器；
    - 不得 import `joyarm`（约束 7）；异常消息格式『文件名 - 故障的功能：具体原因』。
"""
from __future__ import annotations

from joyarm_core.robotics.control.controller import Controller                   # 基类（绝对导入：自检脚本按路径加载模板）
from joyarm_core.utils.types import ControlMode, JointState, TrajFrame           # 电机模式枚举、关节状态、轨迹帧

__all__ = ["TemplateController"]


class TemplateController(Controller):
    """<New>Controller —— <一句话说明算法>。"""

    MODE: ControlMode = ControlMode.MIT  # 按控制律所需电机模式覆写：MIT（力矩/阻抗）/ POSITION（位置）/ VELOCITY（速度）

    def step(self, arm, target: TrajFrame, joint_state: JointState) -> bool:
        """单步控制：由目标帧与当前状态计算本拍指令并经 arm 下发。

        实现要点：
        - 每拍恰好调用一次与 `MODE` 对应的下发方法：MIT → `arm.send_mit_arm(q, dq, tau, kp, kd)`、
          POSITION → `arm.send_position_arm(q, vlim, flim)`、VELOCITY → `arm.send_velocity_arm(dq)`；
        - 目标或状态缺失、含非有限值时不下发：抛 `ValueError` 或返回 `False`（在 docstring 写明选哪种）；
        - 需要重力补偿时调 `arm.get_gravity(q)`（dyn 域未配置会抛 `RuntimeError`，按需降级）。

        :param arm: 机械臂对象（鸭子类型）。
        :param target: 目标轨迹帧（`TrajFrame`；q/dq/ddq/tau 单位 rad / rad/s / rad/s² / N·m）。
        :param joint_state: 当前关节状态（`JointState`；q/dq/tau 单位 rad / rad/s / N·m）。
        :return: 是否已成功计算并下发本拍指令。
        """
        raise NotImplementedError("controller_<new>.py - <New>Controller.step：功能缺失：子类内核方法未实现，请按基类契约实现。")
