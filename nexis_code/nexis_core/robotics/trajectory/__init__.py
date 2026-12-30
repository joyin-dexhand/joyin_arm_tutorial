"""轨迹规划：基类接口 + 子类注册表。

- `TrajPlanner`：规划器基类（ABC，见 traj_planner.py）——公共入口 `plan(arm, target)` 为模板方法（子类不覆盖），
                规划内核 `_plan(arm, target, now)` 与采样 `sample(t)` 由子类实现；
- `REGISTRY`：注册表 `{注册名: 规划器子类}`

新子类实现步骤：
    1. 在本包内创建 `traj_planner_<new>.py` 子类文件，实现子类 `<New>TrajPlanner`
       （继承自 `traj_planner.py` 的 `TrajPlanner` 类，实现 `_plan` 与 `sample`）；
    2. 在本文件中 import 新子类，并在 `REGISTRY` 显式加一行注册（注册名 = 类名小写+下划线）；
"""
from .traj_planner import TrajPlanner
from .traj_planner_single_joint_direct import SingleJointDirectTrajPlanner
from .traj_planner_single_joint_cubic import SingleJointCubicTrajPlanner
from .traj_planner_single_joint_quintic import SingleJointQuinticTrajPlanner
from .traj_planner_single_joint_trapezoid import SingleJointTrapezoidTrajPlanner
from .traj_planner_multi_joint_cubic_heuristic import MultiJointCubicHeuristicTrajPlanner
from .traj_planner_multi_joint_smooth_poly import MultiJointSmoothPolyTrajPlanner
from .traj_planner_multi_joint_trapezoid import MultiJointTrapezoidTrajPlanner
from .traj_planner_single_cart_ik_cubic import SingleCartIkCubicTrajPlanner
from .traj_planner_single_cart_line_slerp import SingleCartLineSlerpTrajPlanner
from .traj_planner_single_cart_direct import SingleCartDirectTrajPlanner
from .traj_planner_multi_cart_ik_heuristic import MultiCartIkHeuristicTrajPlanner
from .traj_planner_multi_cart_polyline import MultiCartPolylineTrajPlanner
from .traj_planner_multi_cart_arc_slerp import MultiCartArcSlerpTrajPlanner
from .traj_planner_cart_heart import CartHeartTrajPlanner

REGISTRY: dict = {
    "single_joint_direct_traj_planner": SingleJointDirectTrajPlanner,
    "single_joint_cubic_traj_planner": SingleJointCubicTrajPlanner,
    "single_joint_quintic_traj_planner": SingleJointQuinticTrajPlanner,
    "single_joint_trapezoid_traj_planner": SingleJointTrapezoidTrajPlanner,
    "multi_joint_cubic_heuristic_traj_planner": MultiJointCubicHeuristicTrajPlanner,
    "multi_joint_smooth_poly_traj_planner": MultiJointSmoothPolyTrajPlanner,
    "multi_joint_trapezoid_traj_planner": MultiJointTrapezoidTrajPlanner,
    "single_cart_ik_cubic_traj_planner": SingleCartIkCubicTrajPlanner,
    "single_cart_line_slerp_traj_planner": SingleCartLineSlerpTrajPlanner,
    "single_cart_direct_traj_planner": SingleCartDirectTrajPlanner,
    "multi_cart_ik_heuristic_traj_planner": MultiCartIkHeuristicTrajPlanner,
    "multi_cart_polyline_traj_planner": MultiCartPolylineTrajPlanner,
    "multi_cart_arc_slerp_traj_planner": MultiCartArcSlerpTrajPlanner,
    "cart_heart_traj_planner": CartHeartTrajPlanner,
}

__all__ = ["TrajPlanner", "REGISTRY",
           "SingleJointDirectTrajPlanner", "SingleJointCubicTrajPlanner",
           "SingleJointQuinticTrajPlanner", "SingleJointTrapezoidTrajPlanner",
           "MultiJointCubicHeuristicTrajPlanner", "MultiJointSmoothPolyTrajPlanner",
           "MultiJointTrapezoidTrajPlanner",
           "SingleCartIkCubicTrajPlanner", "SingleCartLineSlerpTrajPlanner",
           "SingleCartDirectTrajPlanner",
           "MultiCartIkHeuristicTrajPlanner", "MultiCartPolylineTrajPlanner",
           "MultiCartArcSlerpTrajPlanner", "CartHeartTrajPlanner"]
