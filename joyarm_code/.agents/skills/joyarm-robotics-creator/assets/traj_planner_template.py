"""`TemplateTrajPlanner` —— TrajPlanner 子类实现模板（轨迹规划）

新增算法七步（详见 SKILL.md 第 3 节）：
    1. 拷贝本文件为 `traj_planner_<new>.py`，类名改 `<New>TrajPlanner`，全文替换占位符 `<new>` / `<New>`；
    2. 实现 `_plan` 与 `sample`；
    3. 在 `robotics/trajectory/__init__.py` 的 `REGISTRY` 加一行 `"<new>_traj_planner": <New>TrajPlanner`；
    4. `uv run python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py`
       `--domain trajectory --name <new>_traj_planner`，按 FAIL 行修到退出码 0；
    5. `uv run python test/traj_test.py <型号> --headless` 按「分析结论」表对比优化到退出码 0（GUI 去掉 --headless）；
    6. 需经 FSM 使用时在 `config/<型号>.yaml` 的 `robotics.trajectory` 末尾追加（必配 `plan_hz`），复跑第 4 步；
    7. 全域回归与文档同步（命令见 SKILL.md 第 7 步）：头 docstring 改为算法介绍（参照
       `traj_planner_single_joint_cubic.py` 的三段式）。

契约：
    - 目标未变更（含 None）且仍在参考上 → 基类 `plan` 沿用；否则调子类 `_plan(arm, target, now)`，
      `sample` 供控制线程采样；停管线 / 换出规划器时 JoyArm 调 `_forget_reference()` 作废参考；
    - 规划结果为单一不可变对象、末尾一次性原子赋值发布；沿用、起点、过期、保持帧全部由基类负责；
    - cfg 条目必配 `plan_hz`（JoyArm 剥离消费）；不得 import `joyarm`；异常消息『文件名 - 故障的功能：具体原因』。
"""
from __future__ import annotations

from typing import List                                  # 目标序列类型注解

# 基类（自检脚本按路径加载本模板：绝对导入）
from joyarm_core.robotics.trajectory.traj_planner import TrajPlanner
from joyarm_core.utils.types import TrajFrame            # 入参/返回类型：轨迹帧

__all__ = ["TemplateTrajPlanner"]


class TemplateTrajPlanner(TrajPlanner):
    """<New>TrajPlanner —— <一句话说明算法>。"""

    def __init__(self) -> None:
        """构造：初始化缓存成员（基类公共状态为类属性；算法参数按需加）。"""
        super().__init__()
        self._traj = None                                # 规划结果（单一对象，_plan 末尾原子赋值）

    def _plan(self, arm, target: List[TrajFrame], now: float) -> bool:
        """规划内核：由起点与目标计算轨迹并缓存。

        - 起点：`_start_joint(arm, now)`（关节输出）或 `_start_pose(arm, now)`（位姿输出）；None → return False；
        - 空目标：`_hold_joint(arm)` / `_hold_pose(arm, now)` 取实时状态保持当前，None → return False；
        - 过期：`time` ≤ now + `_expired_tol` → 直接发布终点状态；
        - 结果全部算好后一次性赋 `self._traj`，返回 True；无效目标保持当前状态（告警后返回 True 或 False）。
        """
        raise NotImplementedError("traj_planner_<new>.py - <New>TrajPlanner._plan：功能缺失：子类内核未实现。")

    def sample(self, t: float) -> TrajFrame:
        """采样：按绝对时间取此刻的轨迹帧。

        - 先把 `self._traj` 读入局部变量再算（与规划线程的原子发布一致）；未规划抛 `RuntimeError`；
        - 超过到达时刻保持终点（q = 目标，dq / ddq = 0）；段时长 ≤ `_expired_tol` 直发终点（防小分母）；返回各量 `(n,)` 且有限的 TrajFrame。
        """
        raise NotImplementedError("traj_planner_<new>.py - <New>TrajPlanner.sample：功能缺失：子类内核未实现。")
