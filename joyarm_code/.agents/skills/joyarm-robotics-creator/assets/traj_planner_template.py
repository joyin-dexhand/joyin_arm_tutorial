"""`TemplateTrajPlanner` —— TrajPlanner 子类实现模板（轨迹规划）

新增轨迹规划算法的步骤（详见本 skill 的 SKILL.md 第 3 节「七步接入新算法」）：
    1. 拷贝本文件为 `joyarm_core/robotics/trajectory/traj_planner_<new>.py`，类名改为 `<New>TrajPlanner`，
       并把全文占位符 `<new>` / `<New>` 替换为算法名（snake_case / 驼峰，如 `single_joint_quintic` / `SingleJointQuintic`）；
    2. 按 :meth:`plan` / :meth:`sample` 的实现要点完成算法；
    3. 在 `robotics/trajectory/__init__.py` 导入新类，并在 `REGISTRY` 加一行 `"<new>_traj_planner": <New>TrajPlanner`；
    4. 在 `joyarm_code/` 目录下运行四级自检脚本，按 FAIL 行证据逐项修复，循环至退出码 0：
       `uv run python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py`
       `--domain trajectory --name <new>_traj_planner`；
    5. 运行 `uv run python test/traj_test.py <型号> --headless`，按「分析结论」表逐项对比优化，循环至退出码 0
       （GUI 形态去掉 --headless；本域直接实例化被测实现并以 StubArm 仿真，无需 yaml 选配）；
    6. 需经 FSM 使用时，在 `config/<型号>.yaml` 的 `robotics.trajectory` 列表末尾追加（必配 `plan_hz`，
       首位默认激活不变），复跑第 4 步：第四级「整机接入」由 SKIP 转为逐项实检；
    7. 全域回归与文档同步（命令见 SKILL.md 第 7 步）：把本文件头 docstring 改为算法介绍
       （算法 / 数据 / 用法三段，参照 `traj_planner_single_joint_cubic.py`）。

契约要点：
    - 规划线程调 `plan`、控制线程调 `sample`：规划结果打包为单一不可变对象，在 `plan` 末尾一次性原子赋值发布；
    - cfg `robotics.trajectory` 条目必配 `plan_hz`（JoyArm 剥离消费，不传构造器），其余键透传构造器；
    - 不得 import `joyarm`（约束 7）；异常消息格式『文件名 - 故障的功能：具体原因』。
"""
from __future__ import annotations

from typing import List                                                     # 目标序列类型注解

from joyarm_core.robotics.trajectory.traj_planner import TrajPlanner        # 基类（绝对导入：自检脚本按路径加载模板）
from joyarm_core.utils.types import TrajFrame                               # 入参/返回类型：轨迹帧

__all__ = ["TemplateTrajPlanner"]


class TemplateTrajPlanner(TrajPlanner):
    """<New>TrajPlanner —— <一句话说明算法>。"""

    def __init__(self) -> None:
        """构造：只初始化缓存成员（构造参数自足，按需增加如最大速度等算法参数）。"""
        self._traj = None                                           # 规划结果（单一不可变对象；plan 内一次性原子赋值发布）

    def plan(self, arm, target: List[TrajFrame]) -> bool:
        """规划：由 arm 当前状态与目标计算时间平滑的轨迹。

        实现要点：
        - 起点取 `arm.get_state_arm()` 的 `q` / `dq`（返回 `None` 时回退 `arm.home_arm`、速度取零）；
        - 目标取 `target` 中的 `q` 与到达时刻 `time`（绝对 Unix 秒；`time` 为空或已过期时按算法约定处理并在 docstring 写明）；
        - 规划结果全部算好后一次性赋给 `self._traj`，成功返回 `True`；目标非法时返回 `False` 或抛 `ValueError`。

        :param arm: 机械臂对象（鸭子类型）。
        :param target: 目标帧，单点或序列。
        :return: 本次是否成功规划。
        """
        raise NotImplementedError("traj_planner_<new>.py - <New>TrajPlanner.plan：功能缺失：子类内核方法未实现，请按基类契约实现。")

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间取此刻的轨迹帧。

        实现要点：
        - 先把 `self._traj` 读入局部变量再计算（保证与规划线程的原子发布一致）；尚未规划时抛 `RuntimeError`；
        - 超过到达时刻后保持终点（`q` = 目标、`dq` / `ddq` = 0）；
        - 返回 `TrajFrame(time=t, q=..., dq=..., ddq=...)`，各量 `(n,)` 且有限。

        :param t: 当前绝对时间（Unix 秒）。
        :return: `TrajFrame` 此刻的轨迹帧。
        """
        raise NotImplementedError("traj_planner_<new>.py - <New>TrajPlanner.sample：功能缺失：子类内核方法未实现，请按基类契约实现。")
