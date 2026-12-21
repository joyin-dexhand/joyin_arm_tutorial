---
name: joyarm-robotics-creator
description: "为 JoyArm robotics 六域算法（fkine 正运动学 / ikine 逆运动学 / jacobian 雅可比 / dynamics 动力学 / trajectory 轨迹规划 / control 控制律）创建新算法、运行域测试或优化完善现有实现时使用：从 skill 内对应模板创建子类、实现抽象方法、在域 REGISTRY 显式注册，按需在型号 yaml robotics 段选配，然后统一通过六个 test/<域>_test.py 完成 Agent 自动测试（--headless）和人工测试（GUI）两步验收。"
---

# joyarm-robotics-creator：robotics 六域算法创建、测试与优化

本 Skill 为 `joyarm_core/robotics/<域>/` 提供“子类实现 → 显式注册 → 离线验收”的完整链路。六个算法域均采用 ABC 基类、子类实现和 `REGISTRY` 显式注册。六个域测试脚本位于 `joyarm_code/test/`，每个脚本都包含完整的构造、契约、数值和整机接入检查，并提供两种形态：`--headless` 给 Agent 自动测试，省略该参数给人工测试。新增算法只需修改子类文件与注册表，是否写入型号 YAML 由使用场景决定。

## 1. 六域速览

| 域（yaml 段键） | 基类（文件） | 子类需实现 | 返回约定 | 测试脚本 | 章节 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| fkine | `FkineSolver`（`fkine_solver.py`） | `solve(arm, q, frame)` | `Pose`（xyz + 四元数 wxyz） | `test/fkine_test.py` | Ch2 |
| ikine | `IkineSolver`（`ikine_solver.py`） | `solve(arm, pose, frame, q0, *, tol, iters, **kw)`；解析法可选 `solve_all` | `IKResult`（`q` 为 `(n,)` / 全解 `(K,n)`） | `test/ikine_test.py` | Ch3 |
| jacobian | `JacobianSolver`（`jacobian_solver.py`） | `jac(arm, q, frame)`；`jac_pinv_damped` 继承 | `(6,n)` 基座系，前 3 行线速度 | `test/jac_test.py` | Ch4 |
| dynamics | `DynamicsSolver`（`dynamics_solver.py`） | `idyn` / `mass_matrix` / `coriolis` / `gravity` | τ/C/G 为 `(n,)`，M 为 `(n,n)` | `test/dyn_test.py` | Ch8 |
| trajectory | `TrajPlanner`（`traj_planner.py`） | `_plan(arm, target, now)`、`sample(t)` | `bool` / `TrajFrame` | `test/traj_test.py` | Ch5 |
| control | `Controller`（`controller.py`） | `step(arm, target, joint_state)` 和类属性 `MODE` | `bool`，经 `arm` 下发一拍 | `test/ctrl_test.py` | Ch6/8 |

六个测试脚本都按 `REGISTRY` 全量动态发现成员。脚本的 `--headless` 形态输出检查明细、分析结论和断言统计，退出码 0 表示全部断言通过。GUI 形态输出相同结论，并提供输入面板、表格和适用域的 3D 视图，供人工观察运动方向、轨迹形状和结果数值。

## 2. 命名与接口规则

| 规则 | 要求 | 示例 |
|:---:|:---:|:---:|
| 命名链 | 文件 `<基类文件>_<new>.py`，类 `<New><基类名>`，注册名为类名小写下划线形式 | `fkine_solver_dh.py` / `DhFkineSolver` / `dh_fkine_solver` |
| 显式注册 | 在域 `__init__.py` 导入新类，在 `REGISTRY` 加一行并同步 `__all__`，禁止导入副作用式注册 | `"dh_fkine_solver": DhFkineSolver,` |
| 构造与参数 | 构造器只收算法参数，不收 `arm` 或硬件连接。方法签名通用参数在前，算法特有参数放在 `*` 后并设置默认值 | `PinIkineSolver(damping, step_max, restarts)` |
| 鸭子类型 `arm` | 计算时从传入的 `arm.pin_model`、`arm.get_config()`、`arm.home_arm` 等公开属性读取数据，算法模块不得导入 `joyarm` | `model = arm.pin_model` |
| 起搏键 | `trajectory` 条目必须配置 `plan_hz`，`control` 条目必须配置 `ctrl_hz`，两项由 `JoyArm` 消费后不传给构造器 | `{name: x_traj_planner, plan_hz: 10.0}` |
| 异常消息 | 使用“文件名 - 故障的功能：具体原因”的格式 | `"fkine_solver_dh.py - solve：frame 不支持"` |

## 3. 接入步骤

以下命令均在 `joyarm_code/` 目录下执行。以 fkine 域新增 `dh` 算法为例。

### 3.1 从 Skill 模板创建子类

```bash
cp .agents/skills/joyarm-robotics-creator/assets/fkine_solver_template.py \
   joyarm_core/robotics/fkine/fkine_solver_dh.py
```

六个模板位于 `.agents/skills/joyarm-robotics-creator/assets/`：

- `fkine_solver_template.py`
- `ikine_solver_template.py`
- `jacobian_solver_template.py`
- `dynamics_solver_template.py`
- `traj_planner_template.py`
- `controller_template.py`

复制后将 `TemplateFkineSolver` 改为 `DhFkineSolver`，把 `<new>` 和 `<New>` 全部替换为 `dh` 和 `Dh`。模板中的 docstring、异常前缀和方法签名都要保留，算法实现补在标记位置。

### 3.2 实现抽象方法

按模板 docstring 的实现要点完成算法，并保持以下契约：

| 域 | 实现要点 |
|:---:|:---:|
| fkine | 计算目标帧位姿并返回 `Pose`，只支持部分帧时对其他帧抛 `ValueError` |
| ikine | 解在硬限位内，不可达或未收敛返回 `success=False`，遵守请求的 `tol` |
| jacobian | 行序为 `[线速度; 角速度]`，使用基座系并以目标帧原点为参照 |
| dynamics | 满足 `idyn = M·ddq + C + G`、`idyn(q,0,0) = G`，质量矩阵对称正定 |
| trajectory | `_plan` 一次性提交新轨迹，失败时保留旧轨迹，`sample` 到达后保持终点 |
| control | 覆写 `MODE`，有效输入每拍调用一次匹配下发，非有限输入拒绝下发非有限指令 |

算法应可脱离 `JoyArm` 直接实例化和测试。模型数据从调用时传入的 `arm` 读取，不能在模块中重新加载 YAML。

### 3.3 在 REGISTRY 显式注册

编辑 `joyarm_core/robotics/fkine/__init__.py`，同步导入区、`REGISTRY` 和 `__all__`：

```python
from .fkine_solver_dh import DhFkineSolver

REGISTRY: dict = {
    "pin_fkine_solver": PinFkineSolver,
    "mdh_fkine_solver": MdhFkineSolver,
    "dh_fkine_solver": DhFkineSolver,
}
```

其他五个域采用相同规则。不得修改 `JoyArm` 以接入新算法，也不得依靠导入副作用自动注册。

### 3.4 按需写入型号 YAML

需要由型号加载时，在 `joyarm_core/config/<型号>.yaml` 的 `robotics.<域>` 列表追加规格。首项仍为默认算法，规划器和控制器分别补齐起搏键：

```yaml
robotics:
  fkine:
    - { name: pin_fkine_solver }
    - { name: mdh_fkine_solver }
    - { name: dh_fkine_solver }
```

除 `name` 外的参数原样传给构造器。重新创建对象后，用 `get_<api域>_solvers()` 查看成员，用 `set_<api域>_solver(name)` 热切换。`jacobian`、`dynamics`、`trajectory`、`control` 的 API 域缩写分别是 `jac`、`dyn`、`traj`、`ctrl`。

## 4. 测试与验收

### 4.1 准备环境

```bash
cd joyarm_code
uv sync
```

### 4.2 Agent 自动测试

Agent 必须先运行对应脚本的 `--headless` 形态。测试脚本会自动发现该域 `REGISTRY` 的全部成员，优先使用型号 YAML 条目参数，未配置成员使用默认构造参数，并执行本域全部检查。新算法未写入 YAML 时，整机接入相关项按本型号不适用处理，需在结果中说明。

```bash
uv run python test/fkine_test.py rebot_arm_b601_dm --headless
```

按测试输出的分析结论逐项修复，循环运行到退出码 0。不能修改测试阈值、绕过失败项或把应判定失败的项目改成观察项。其他域使用相同形式：

```bash
uv run python test/ikine_test.py rebot_arm_b601_dm --headless
uv run python test/jac_test.py rebot_arm_b601_dm --headless
uv run python test/dyn_test.py rebot_arm_b601_dm --headless
uv run python test/traj_test.py rebot_arm_b601_dm --headless
uv run python test/ctrl_test.py rebot_arm_b601_dm --headless
```

### 4.3 人工测试

Agent 自动测试通过后，再由人工运行同一个测试脚本的 GUI 形态。人工测试重点观察自动测试无法替代的内容：机械臂模型姿态、关节方向、轨迹形状、目标帧含义、控制器响应和异常提示。测试时不连接真机，使用脚本提供的离线模型和仿真替身。

```bash
uv run python test/fkine_test.py rebot_arm_b601_dm
```

根据实际域选择 `ikine_test.py`、`jac_test.py`、`dyn_test.py`、`traj_test.py` 或 `ctrl_test.py`。人工测试应记录观察到的结果，并确认 GUI 与 `--headless` 的结论一致。

### 4.4 六域回归

新增或修改算法完成后，先跑六个脚本的 Agent 自动测试，再按需要逐个运行 GUI 人工测试：

```bash
for t in fkine ikine jac dyn traj ctrl; do
  uv run python test/${t}_test.py rebot_arm_b601_dm --headless || exit 1
done
```

全部自动断言通过，人工测试未发现模型、轨迹或交互异常，且新算法的文件头 docstring 和 `joyarm_code/AGENTS.md` robotics 清单已同步，才算接入完成。
