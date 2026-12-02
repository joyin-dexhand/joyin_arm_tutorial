"""`joyarm_core.robotics` —— 算法层（六个子包，策略接口）。

机器人学中的算法层：正运动学、逆运动学、雅可比矩阵、动力学、轨迹规划、运动控制。
各子包内：策略 ABC + 子类实现 + `REGISTRY` 注册表。

各子类实现步骤详见各子包的 `__init__.py`。
"""
from .fkine import FkineSolver, PinFkineSolver, MdhFkineSolver
from .ikine import IkineSolver, PinIkineSolver, AnalyticIkineSolver
from .jacobian import JacobianSolver, PinJacobianSolver
from .dynamics import DynamicsSolver, PinDynamicsSolver
from .trajectory import TrajPlanner, SingleJointDirectTrajPlanner, SingleJointCubicTrajPlanner
from .control import Controller, JointPositionDirectController, JointDragTeachController

__all__ = [
    "FkineSolver",
    "PinFkineSolver",
    "MdhFkineSolver",
    "IkineSolver",
    "PinIkineSolver",
    "AnalyticIkineSolver",
    "JacobianSolver",
    "PinJacobianSolver",
    "DynamicsSolver",
    "PinDynamicsSolver",
    "TrajPlanner",
    "SingleJointDirectTrajPlanner",
    "SingleJointCubicTrajPlanner",
    "Controller",
    "JointPositionDirectController",
    "JointDragTeachController",
]
