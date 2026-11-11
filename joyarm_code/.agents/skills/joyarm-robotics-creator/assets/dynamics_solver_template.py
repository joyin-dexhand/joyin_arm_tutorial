"""`TemplateDynamicsSolver` —— DynamicsSolver 子类实现模板（动力学）

新增动力学算法的步骤（详见本 skill 的 SKILL.md 第 3 节「七步接入新算法」）：
    1. 拷贝本文件为 `joyarm_core/robotics/dynamics/dynamics_solver_<new>.py`，类名改为 `<New>DynamicsSolver`，
       并把全文占位符 `<new>` / `<New>` 替换为算法名（snake_case / 驼峰，如 `newton_euler` / `NewtonEuler`）；
    2. 按四个抽象方法的实现要点完成算法（四者须全部实现，缺一即无法实例化）；
    3. 在 `robotics/dynamics/__init__.py` 导入新类，并在 `REGISTRY` 加一行 `"<new>_dynamics_solver": <New>DynamicsSolver`；
    4. 在 `joyarm_code/` 目录下运行四级自检脚本，按 FAIL 行证据逐项修复，循环至退出码 0：
       `uv run python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py`
       `--domain dynamics --name <new>_dynamics_solver`；
    5. 运行 `uv run python test/dyn_test.py <型号> --headless`，按「分析结论」表逐项对比优化，循环至退出码 0
       （GUI 形态去掉 --headless；本域经门面测 cfg 已加载成员，新算法须先做第 6 步 yaml 选配才被覆盖）；
    6. 在 `config/<型号>.yaml` 的 `robotics.dynamics` 列表末尾追加 `"<new>_dynamics_solver"`（首位默认激活不变），
       复跑第 4 步：第四级「整机接入」由 SKIP 转为逐项实检；
    7. 全域回归与文档同步（命令见 SKILL.md 第 7 步）：把本文件头 docstring 改为算法介绍
       （算法 / 数据 / 用法三段，参照 `dynamics_solver_pin.py`）。

契约要点：
    - 四项须自洽：`idyn(q,dq,ddq) = M(q)·ddq + C(q,dq) + G(q)`，`idyn(q,0,0) = G(q)`，`M` 对称正定；
    - 构造参数自足（不接收 arm/cfg）；惯量参数在调用时从鸭子类型 `arm` 读取（`arm.pin_model` 含 URDF 惯量）；
    - 不得 import `joyarm`（约束 7）；异常消息格式『文件名 - 故障的功能：具体原因』。
"""
from __future__ import annotations

import numpy as np                                                          # 数值计算

from joyarm_core.robotics.dynamics.dynamics_solver import DynamicsSolver    # 基类（绝对导入：自检脚本按路径加载模板）

__all__ = ["TemplateDynamicsSolver"]


class TemplateDynamicsSolver(DynamicsSolver):
    """<New>DynamicsSolver —— <一句话说明算法>。"""

    def idyn(self,
        arm,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
    ) -> np.ndarray:
        """求逆动力学：关节状态与加速度 → 关节力矩。

        实现要点：牛顿-欧拉递推（外推速度/加速度、内推力/力矩）或 `M·ddq + C + G` 组合；重力方向取基座系 −z。

        :param arm: 机械臂对象（鸭子类型）。
        :param q: `(n,)` 关节角，弧度。
        :param dq: `(n,)` 关节速度，rad/s。
        :param ddq: `(n,)` 关节加速度，rad/s²。
        :return: `(n,)` 实现该运动所需的各关节力矩 `τ`，N·m。
        """
        raise NotImplementedError("dynamics_solver_<new>.py - <New>DynamicsSolver.idyn：功能缺失：子类内核方法未实现，请按基类契约实现。")

    def mass_matrix(self, arm, q: np.ndarray) -> np.ndarray:
        """求关节空间惯量矩阵。

        实现要点：结果须严格对称（数值实现可做 `(M + Mᵀ)/2` 对称化）且正定。

        :param arm: 机械臂对象（鸭子类型）。
        :param q: `(n,)` 关节角，弧度。
        :return: `(n,n)` 惯量矩阵 `M(q)`。
        """
        raise NotImplementedError("dynamics_solver_<new>.py - <New>DynamicsSolver.mass_matrix：功能缺失：子类内核方法未实现，请按基类契约实现。")

    def coriolis(self, arm, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """求科氏/向心项。

        实现要点：返回向量形式 `C(q,q̇)q̇`（非矩阵）；可由 `idyn(q,dq,0) − G(q)` 求得。

        :param arm: 机械臂对象（鸭子类型）。
        :param q: `(n,)` 关节角，弧度。
        :param dq: `(n,)` 关节速度，rad/s。
        :return: `(n,)` 科氏/向心项 `C(q,q̇)q̇`，N·m。
        """
        raise NotImplementedError("dynamics_solver_<new>.py - <New>DynamicsSolver.coriolis：功能缺失：子类内核方法未实现，请按基类契约实现。")

    def gravity(self, arm, q: np.ndarray) -> np.ndarray:
        """求重力项。

        实现要点：等价于 `idyn(q, 0, 0)`。

        :param arm: 机械臂对象（鸭子类型）。
        :param q: `(n,)` 关节角，弧度。
        :return: `(n,)` 重力项 `G(q)`，N·m。
        """
        raise NotImplementedError("dynamics_solver_<new>.py - <New>DynamicsSolver.gravity：功能缺失：子类内核方法未实现，请按基类契约实现。")
