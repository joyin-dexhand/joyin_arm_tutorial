"""`TemplateJacobianSolver` —— JacobianSolver 子类实现模板（雅可比）

新增雅可比算法的步骤（详见本 skill 的 SKILL.md 第 3 节「接入步骤」）：
    1. 拷贝本文件为 `joyarm_core/robotics/jacobian/jacobian_solver_<new>.py`，类名改为 `<New>JacobianSolver`，
       并把全文占位符 `<new>` / `<New>` 替换为算法名（snake_case / 驼峰，如 `geom` / `Geom`）；
    2. 按 :meth:`jac` 的实现要点完成算法（`jac_pinv_damped` 阻尼伪逆由基类模板方法直接继承，无需实现）；
    3. 在 `robotics/jacobian/__init__.py` 导入新类，并在 `REGISTRY` 加一行 `"<new>_jacobian_solver": <New>JacobianSolver`；
    4. 运行本域测试脚本的 `--headless` Agent 自动测试，按 FAIL 行证据逐项修复，循环至退出码 0：
       `uv run python test/jac_test.py <型号> --headless`；
    5. 省略 `--headless` 运行同一测试脚本的 GUI 人工测试，检查结果并确认与 Agent 自动测试结论一致；
    6. 在 `config/<型号>.yaml` 的 `robotics.jacobian` 列表末尾追加 `"<new>_jacobian_solver"`（首位默认激活不变），
       重新运行本域测试，确认整机接入项按配置执行；
    7. 六域回归与文档同步（命令见 SKILL.md 第 4.4 节）：把本文件头 docstring 改为算法介绍
       （算法 / 数据 / 用法三段，参照 `jacobian_solver_pin.py`）。

契约要点：
    - 构造参数自足（不接收 arm/cfg）；机器人数据在调用时从鸭子类型 `arm` 读取；
    - 不得 import `joyarm`（约束 7）；异常消息格式『文件名 - 故障的功能：具体原因』。
"""
from __future__ import annotations

import numpy as np                                                          # 数值计算

from joyarm_core.robotics.jacobian.jacobian_solver import JacobianSolver    # 基类（绝对导入：自检脚本按路径加载模板）

__all__ = ["TemplateJacobianSolver"]


class TemplateJacobianSolver(JacobianSolver):
    """<New>JacobianSolver —— <一句话说明算法>。"""

    def jac(self,
        arm,
        q: np.ndarray,
        frame: str,
    ) -> np.ndarray:
        """求雅可比矩阵。

        实现要点：
        - 行序：前 3 行线速度、后 3 行角速度，均在基座系下表达，线速度参照点取该帧原点
          （与 `PinJacobianSolver` 的 `LOCAL_WORLD_ALIGNED` 一致，`jac_test.py` 以中心差分与之逐元比对）；
        - 几何法：第 i 列 = [z_i × (p_e − p_i); z_i]（旋转关节，z_i / p_i 为关节轴方向与原点，均为基座系）。

        :param arm: 机械臂对象（鸭子类型）。
        :param q: `(n,)` 关节角，弧度。
        :param frame: 目标帧名（`str`）。
        :return: `(6,n)` 基座参考系下的雅可比矩阵 `J(q)`。
        """
        raise NotImplementedError("jacobian_solver_<new>.py - <New>JacobianSolver.jac：功能缺失：子类内核方法未实现，请按基类契约实现。")
