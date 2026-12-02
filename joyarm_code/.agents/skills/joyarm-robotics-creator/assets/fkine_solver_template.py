"""`TemplateFkineSolver` —— FkineSolver 子类实现模板（正运动学）

新增正运动学算法的步骤（详见本 skill 的 SKILL.md 第 3 节「七步接入新算法」）：
    1. 拷贝本文件为 `joyarm_core/robotics/fkine/fkine_solver_<new>.py`，类名改为 `<New>FkineSolver`，
       并把全文占位符 `<new>` / `<New>` 替换为算法名（snake_case / 驼峰，如 `dh` / `Dh`）；
    2. 按 :meth:`solve` 的实现要点完成算法；
    3. 在 `robotics/fkine/__init__.py` 导入新类，并在 `REGISTRY` 加一行 `"<new>_fkine_solver": <New>FkineSolver`；
    4. 在 `joyarm_code/` 目录下运行四级自检脚本，按 FAIL 行证据逐项修复，循环至退出码 0：
       `uv run python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py`
       `--domain fkine --name <new>_fkine_solver`；
    5. 运行 `uv run python test/fkine_test.py <型号> --headless`，按「分析结论」表逐项对比优化，循环至退出码 0
       （GUI 形态去掉 --headless；本域经门面测 cfg 已加载成员，新算法须先做第 6 步 yaml 选配才被覆盖）；
    6. 在 `config/<型号>.yaml` 的 `robotics.fkine` 列表末尾追加 `"<new>_fkine_solver"`（首位默认激活不变），
       复跑第 4 步：第四级「整机接入」由 SKIP 转为逐项实检；
    7. 全域回归与文档同步（命令见 SKILL.md 第 7 步）：把本文件头 docstring 改为算法介绍
       （算法 / 数据 / 用法三段，参照 `fkine_solver_pin.py`）。

契约要点：
    - 构造参数自足（不接收 arm/cfg）；机器人数据在调用时从鸭子类型 `arm` 读取（`arm.pin_model` / `arm.get_config()`）；
    - 不得 import `joyarm`（约束 7）；异常消息格式『文件名 - 故障的功能：具体原因』。
"""
from __future__ import annotations

import numpy as np                                                  # 数值计算

from joyarm_core.robotics.fkine.fkine_solver import FkineSolver     # 基类（绝对导入：自检脚本按路径加载模板）
from joyarm_core.utils.types import Pose                            # 返回类型：位姿（xyz + 四元数 wxyz）

__all__ = ["TemplateFkineSolver"]


class TemplateFkineSolver(FkineSolver):
    """<New>FkineSolver —— <一句话说明算法>。"""

    def solve(self, arm, q: np.ndarray, frame: str) -> Pose:
        """正运动学求解：`q` → 指定帧在基座系下的位姿。

        实现要点：
        - 模型数据在调用时取：Pinocchio 系读 `arm.pin_model`；MDH/DH 等解析法读 `arm.get_config()["joyarm"]`；
        - 逐关节齐次变换连乘得 4×4 矩阵 `T`，经 `Pose.from_T(T)` 转为位姿（四元数 wxyz、单位化）；
        - 仅支持部分帧（如只支持末端帧）时，对其余帧抛 `ValueError` 并写明可用帧。

        :param arm: 机械臂对象（鸭子类型）。
        :param q: `(n,)` 关节角，弧度。
        :param frame: 目标帧名（`str`，如 cfg `joyarm.frame_end`）。
        :return: `Pose`（xyz + 四元数 wxyz），该帧在基座系下的位姿。
        :raises ValueError: 帧不存在或本算法不支持该帧。
        """
        raise NotImplementedError("fkine_solver_<new>.py - <New>FkineSolver.solve：功能缺失：子类内核方法未实现，请按基类契约实现。")
