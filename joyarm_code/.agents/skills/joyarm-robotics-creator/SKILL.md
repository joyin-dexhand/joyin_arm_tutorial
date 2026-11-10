---
name: joyarm-robotics-creator
description: "为 JoyArm robotics 算法层新增或修复六域算法（fkine 正运动学 / ikine 逆运动学 / jacobian 雅可比 / dynamics 动力学 / trajectory 轨迹规划 / control 控制律）时使用：拷贝本域子类模板继承基类实现抽象方法、在域 REGISTRY 显式注册、按需在型号 yaml robotics 段选配，再用 robotics_check.py 离线四级检查（注册命名 / 构造 / 契约数值 / 整机接入）并逐项修复，直至全部 PASS；亦适用于排查注册名无效、实例化失败、与 Pinocchio 参考解不一致、控制律模式与下发不符等问题。"
---

# joyarm-robotics-creator：robotics 六域算法创建

为 JoyArm 算法层新增算法子类（`joyarm_core/robotics/<域>/`），并离线测试修复至全部通过。robotics 六域均为「ABC 基类 + 子类实现 + `REGISTRY` 注册 + yaml 选配」：新增算法只动**子类文件**与**注册表一行**，换算法只改 yaml 注册名（开闭原则，`joyarm_code/AGENTS.md` 约束 2/9）。本 skill 与新型号四件套（[joyarm-config-creator](../joyarm-config-creator/) → [joyarm-model-creator](../joyarm-model-creator/) → [joyarm-backend-creator](../joyarm-backend-creator/) → [joyarm-arm-creator](../joyarm-arm-creator/)）正交：四件套造整机，本 skill 扩算法；yaml `robotics` 段逐键说明见 joyarm-config-creator §1.2。

## 1. 六域速览

| 域（yaml 段键） | 基类（文件） | 子类需实现 | 返回约定 | 现有实现（注册名） | 门面 | 章节 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| fkine | `FkineSolver`（`fkine_solver.py`） | `solve(arm, q, frame)` | `Pose`（xyz + 四元数 wxyz） | `pin_fkine_solver`、`mdh_fkine_solver` | `solve_fkine` | Ch2 |
| ikine | `IkineSolver`（`ikine_solver.py`） | `solve(arm, pose, frame, q0, *, tol, iters, **kw)`；解析法可选 `solve_all` | `IKResult`（`q` 为 `(n,)` / 全解 `(K,n)`） | `pin_ikine_solver`、`analytic_ikine_solver` | `solve_ikine` / `solve_ikine_all` | Ch3 |
| jacobian | `JacobianSolver`（`jacobian_solver.py`） | `jac(arm, q, frame)`；`jac_pinv_damped` 继承 | `(6,n)` 基座系（前 3 行线速度） | `pin_jacobian_solver` | `get_jac` / `get_jac_pinv_damped` | Ch4 |
| dynamics | `DynamicsSolver`（`dynamics_solver.py`） | `idyn` / `mass_matrix` / `coriolis` / `gravity` | τ/C/G 为 `(n,)`、M 为 `(n,n)` | `pin_dynamics_solver` | `solve_idyn` / `get_mass_matrix` / `get_coriolis` / `get_gravity` | Ch8 |
| trajectory | `TrajPlanner`（`traj_planner.py`） | `plan(arm, target)`、`sample(t)` | `bool` / `TrajFrame` | `single_joint_direct_traj_planner`、`single_joint_cubic_traj_planner` | FSM 规划线程（`set_traj_solver` 热切换） | Ch5 |
| control | `Controller`（`controller.py`） | `step(arm, target, joint_state)` + 类属性 `MODE` | `bool`（经 arm 下发一拍） | `joint_position_direct_controller`、`joint_drag_teach_controller` | FSM 控制线程（`set_ctrl_solver` 热切换） | Ch6/8 |

## 2. 命名与契约规则

| 规则 | 要求 | 示例 |
|:---:|:---:|:---:|
| 命名链 | 文件 `<基类文件>_<new>.py`、类 `<New><基类名>`、注册名 = 类名小写+下划线 | `fkine_solver_dh.py` / `DhFkineSolver` / `dh_fkine_solver` |
| 显式注册 | 在域 `__init__.py` 导入新类并在 `REGISTRY` 加一行；禁止导入副作用式隐式注册（约束 10） | `"dh_fkine_solver": DhFkineSolver,` |
| 构造参数自足 | 构造器只收算法参数（不收 arm/cfg）；yaml 条目除 `name` 外的键原样透传构造器 | `PinIkineSolver(damping, step_max, restarts)` |
| 鸭子类型 arm | 机器人数据在调用时从 `arm` 读取，**不得 import `joyarm`**（约束 7） | `arm.pin_model`、`arm.get_config()`、`arm.home_arm` |
| 起搏键 | trajectory 条目必配 `plan_hz`、control 条目必配 `ctrl_hz`（JoyArm 剥离消费，不传构造器） | `{name: x_traj_planner, plan_hz: 10.0}` |
| 异常消息 | 『文件名 - 故障的功能：具体原因』 | `"fkine_solver_dh.py - DhFkineSolver.solve：frame 'x' 不支持"` |

## 3. 六步接入新算法

以在 fkine 域新增 `dh` 算法为例（其余五域把 `fkine` / `FkineSolver` 换成本域名即可）；命令均在 `joyarm_code/` 目录下执行。

### 3.1 第 1 步：拷贝模板、改名

```bash
cp .agents/skills/joyarm-robotics-creator/assets/fkine_solver_template.py joyarm_core/robotics/fkine/fkine_solver_dh.py
```

六域模板：`fkine_solver_template.py`、`ikine_solver_template.py`、`jacobian_solver_template.py`、`dynamics_solver_template.py`、`traj_planner_template.py`、`controller_template.py`（[assets/](assets/)）。拷贝后把类名 `TemplateFkineSolver` 改为 `DhFkineSolver`，并把全文占位符 `<new>` / `<New>` 替换为 `dh` / `Dh`（桩的异常消息里也有，一并替换）。

### 3.2 第 2 步：实现抽象方法

按模板各方法 docstring 的「实现要点」完成算法，各域关键点：

| 域 | 实现要点 |
|:---:|:---:|
| fkine | 逐关节齐次变换连乘得 `T`，`Pose.from_T(T)` 转位姿；只支持部分帧时对其余帧抛 `ValueError` |
| ikine | 解须在硬限位内；不可达/未收敛返回 `success=False` 而**不抛异常**；须遵守请求的 `tol`（回代误差 ≤ `tol`） |
| jacobian | 行序 `[线速度; 角速度]`，基座系表达，参照点为该帧原点（与 `PinJacobianSolver` 一致） |
| dynamics | 四项自洽：`idyn = M·ddq + C + G`、`idyn(q,0,0) = G`、`M` 对称正定 |
| trajectory | `plan` 末尾把结果打包为单一不可变对象**一次性原子赋值**；`sample` 先读入局部变量再算，到达后保持终点 |
| control | 覆写 `MODE`；每拍**恰好一次**与 `MODE` 对应的下发（MIT → `send_mit_arm`、POSITION → `send_position_arm`、VELOCITY → `send_velocity_arm`）；输入含 NaN 时不得下发非有限指令 |

### 3.3 第 3 步：REGISTRY 注册

编辑 `joyarm_core/robotics/fkine/__init__.py`：顶部导入新类，`REGISTRY` 加一行、`__all__` 同步追加：

```python
from .fkine_solver_dh import DhFkineSolver

REGISTRY: dict = {
    "pin_fkine_solver": PinFkineSolver,  # 默认实现
    "mdh_fkine_solver": MdhFkineSolver,  # MDH 解析实现
    "dh_fkine_solver": DhFkineSolver,    # ← 新增行
}
```

### 3.4 第 4 步：离线自检并修复，直至全部 PASS

```bash
# 在 joyarm_code/ 目录下（离线脚本，无需硬件）
python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py --domain fkine --name dh_fkine_solver
```

按表中 FAIL 行的证据列修复后复测，循环至退出码 0（检查项与判据见 §4）。修复只改本算法文件，不改检查容差、不改基类契约；若某项确属本算法不适用或无法通过（如契约与算法本质冲突），停下如实说明原因，不绕过、不伪造通过。

### 3.5 第 5 步：yaml 选配与整机接入（需经门面 / FSM 使用时）

在 `joyarm_core/config/<型号>.yaml` 的 `robotics.<域>` 列表追加一条规格（首条 = 默认激活，追加在后不改变现有默认）：

```yaml
robotics:
  fkine:
    - { name: pin_fkine_solver }
    - { name: mdh_fkine_solver }
    - { name: dh_fkine_solver }               # ← 新增；trajectory 须带 plan_hz、control 须带 ctrl_hz
```

再跑一次第 4 步命令：第四级「整机接入」由 SKIP 变为逐项 PASS（`get_<域>_solvers` 含该名 → `set_<域>_solver` 返回 True → 门面调用成功）。运行期切换：`arm.set_fkine_solver("dh_fkine_solver")`。

### 3.6 第 6 步：全域回归与文档同步

```bash
# 在 joyarm_code/ 目录下：全域全部算法 + 六模板回归（确认未影响其他算法）
python .agents/skills/joyarm-robotics-creator/scripts/robotics_check.py
python test/<域>_test.py        # 对应域分析脚本（fkine_test.py 为 GUI，需传型号参数）
```

文档同步（`joyarm_code/AGENTS.md` §4 同步义务）：把新文件文件头 docstring 改为算法介绍（算法 / 数据 / 用法三段，参照同域 `*_pin.py`）；在 `joyarm_code/AGENTS.md` §3.1 robotics 对应域行补上新实现。

## 4. 检查项与判据（scripts/robotics_check.py）

四级检查逐算法执行，PASS / FAIL / SKIP 三态；全 PASS/SKIP 退出码 0，任一 FAIL 退出码 1，参数错误退出码 2。不带参数时检查六域全部已注册算法，并自检六个模板的桩与基类抽象方法是否对齐（基类增删方法即红，提醒同步模板）。

| 级 | 检查项 | 判据 |
|:---:|:---:|:---:|
| 一、注册与命名 | 在域 REGISTRY / 是基类子类 / 抽象方法全实现 / 命名链 / 源码不 import joyarm / 占位符清空 | 结构性检查，任一不符即 FAIL |
| 二、构造 | 构造参数自足 | yaml 已配置用其参数（剥离 `plan_hz`/`ctrl_hz`），否则缺省参数构造成功 |
| 三、契约与数值 | fkine：Pose + 单位四元数 + 对 pin 参考 | 位姿偏差 ≤ 1e-6（m / rad） |
| 三、契约与数值 | ikine：可达 20 组成功率、回代、硬限位、不可达、solve_all | 成功率 ≥ 90%；以 `tol=1e-4` 请求时回代 ≤ 1e-4；不可达返回 `success=False` 不抛异常 |
| 三、契约与数值 | jacobian：形状、对 pin 参考、对中心差分、阻尼伪逆 | 对 pin ≤ 1e-9；对差分（h = 1e-6）≤ 1e-6；伪逆 `(n,6)` |
| 三、契约与数值 | dynamics：形状、M 对称正定、RNEA 分解、静力、对 pin 参考 | 对称 ≤ 1e-12；分解 ≤ 1e-8；静力 ≤ 1e-12；对 pin ≤ 1e-6 |
| 三、契约与数值 | trajectory：plan、采样有限、到达保持 | 返回 True；10 帧 `q (n,)` 有限；终点后误差 ≤ 1e-6 |
| 三、契约与数值 | control：MODE、单拍下发、NaN 防护、一阶闭环 | 恰一次本模式下发（或明确拒发）；NaN 输入不发非有限指令；POSITION/VELOCITY 闭环 50 拍终点误差 < 0.01 rad |
| 四、整机接入 | 成员登记、热切换、门面冒烟 | 仅 yaml 已配置时检查 |

**SKIP 规则**：被检算法本身就是 pin 参考实现时，「与 pin 参考解一致」SKIP（不自比）；ikine 未覆写 `solve_all`（数值法）时 SKIP；control 的 `MODE = MIT` 时闭环项 SKIP（力矩/阻抗类效果依赖动力学，离线一阶模型无法判定，须真机或仿真验收）；yaml 未配置该算法时第四级 SKIP 并给出接入提示。

**测试手段**：全程离线，以 `joyArm(<型号>)` 离线对象为鸭子 arm（只装配数字模型与算法，不触硬件），关节角在软限位内按固定种子 2026 采样（可复现）；trajectory / control 用包装离线 arm 的「探针」驱动——覆写 `get_state_arm` 与三种 `send_*`，记录每次下发并按一阶模型仿真关节响应。容差常量集中在脚本顶部。
