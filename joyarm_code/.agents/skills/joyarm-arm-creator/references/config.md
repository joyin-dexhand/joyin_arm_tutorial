# 型号配置的创建、完善与检查

在 `joyarm_code/` 下操作，全程离线。先确认目标型号和资料版本。仅要求检查时，报告差异，不改文件。

## 1. 确定目标文件

目标配置为 `joyarm_core/config/<型号>.yaml`，文件主名须与 `joyarm_core/robot_model/<型号>/urdf/<型号>.urdf` 的型号一致。

- **新建时**复制 [template.yaml](../assets/template.yaml)，按实际驱动关节数量增删条目和逐关节参数。模板参照 [rebot_arm_b601_dm.yaml](../../../../joyarm_core/config/rebot_arm_b601_dm.yaml) 的字段和算法清单，`null` 表示待填。不要照搬示例值或默认算法顺序。
- **已有配置时**直接核对原文件，只改有依据或用户指定的字段，保留其他标定值、注释和设置。

## 2. 按资料填写三段参数

直接阅读目标 URDF、[后端注册表](../../../../joyarm_core/backend/__init__.py)及对应子类，核对[算法子包](../../../../joyarm_core/robotics/)的注册表和构造参数。缺少[模型](model.md)或[后端](backend.md)时指出缺件，先完成不依赖它们的部分。

### 2.1 驱动关节与通信（`backend`）

1. 按 URDF 顺序分别建立 `arm.joints` 和 `end.joints`。本体从 `joint1`、末端从 `joint_end1` 连续编号，跳过 `fixed` 和 `mimic`。无末端驱动关节时，去掉示例电机和对应的逐关节参数。
2. 填齐每个驱动关节的四项硬限位。`q_min/q_max/dq_max/tau_max` 依次对应 URDF 的 `lower/upper/velocity/effort`，逐项绝对差 ≤ `1e-4`。零位须在硬限位内。缺值或与实测冲突时先询问，不改 URDF 来迁就 YAML。
3. `backend.name` 填实际注册名。按接线记录和电机资料核对本体与末端的 `channel`、`protocol`、`baud_rate`、`default_mode`，逐个确认 `model`、`motor_id`、`feedback_id`。检查同一总线的地址冲突，不按关节编号推算地址。
4. 按后端和 SDK 核对 `state_refresh_hz`、`write_settle` 和专用键（如达妙后端的 `rx_hz`）。按支持的模式核对 `MIT` 默认增益，以及 `POS_VEL` 的位置环和速度环增益、限速 `vlim` 和限流 `flim`。连接时可能写入增益，不能猜值。

模板和运动测试以旋转驱动为例。若有平移驱动关节，须按 m、m/s、N 核对限位，核实后端、求解器和测试是否适配。不要套用旋转关节的测试参数。由 `mimic` 联动的平移关节无需登记。

### 2.2 整机参数（`joyarm`）

- `frame_end` 取实际使用的工具参考系。选用 `mdh_fkine_solver` 或 `analytic_ikine_solver` 时，根据构型和建系资料填写 `arm_mdh`（每个本体关节一行）及 `T_linkn_endtcp`（4×4）。现有解析逆解要求六个转动关节，第 2～4 轴平行、第 5、6 轴相交。
- 本体和末端分别核对 `joint_limits_soft_arm/end` 与 `home_arm/end`。软限位不越出硬限位，归位位形在软限位内。软限位供状态判断，指令按硬限位裁剪。零位和软限位中点由代码生成。
- 按关节顺序调整归位、软限位、阻尼和到位容差等列表。`tcp_limits.workspace_box` 按 x、y、z 填三组上下限，速度、力和力矩上限须为正。`MotionFSM.damping_kd` 必须为正，`damping_k_gravity` 取值在 [0, 1] 内。

### 2.3 算法与参数（`robotics`）

- 核对 `fkine`、`ikine`、`jacobian`、`dynamics`、`trajectory`、`control` 六域的 `REGISTRY`。按构型和依赖数据筛选算法，确认规划器输出与控制器输入匹配、后端支持控制器的 `MODE`。列出不适用项和原因。
- 所有保留的算法都会实例化，每域首项默认激活。逐项核对构造参数。每个规划器必填 `plan_hz`，每个控制器必填 `ctrl_hz`，均为 ≥ 1 的整数或整值浮点数，单位 Hz。
- 逐关节速度、加速度和增益按本体关节数调整。末端位置和姿态各占 3 维，例如阻抗控制器的 `kx`、`dx` 仍为 6 维，`kd` 随关节数变化。

## 3. 确认未决参数和使用要求

先简述已核实的内容和依据，再集中询问未明确的要求。指出具体关节或字段、现值、单位和缺少的依据，可给出兼容选项及其影响。已明确的要求直接纳入。

- **硬件与标定**包括通信参数、默认模式、增益和限值。可请用户提供电机参数表或标定记录。
- **任务与运行**包括归位姿态、关节活动范围、工具工作空间、到位容差、运动等待超时、阻尼与重力补偿要求。
- **算法选择**包括运动和控制方式、各域默认算法、规划与控制频率。按答复调整条目、顺序、参数及状态机和监视频率。

按答复更新配置，复核与模型和后端的一致性。若要求超出硬限位、模式不受支持或资料仍有冲突，说明原因并追问。待确认项在新文件中保留 `null`，在已有文件中保留原值。只移除确认不适用的可选项，不为通过检查而删除必填字段或编造数据。

## 4. Agent 直接核对与离线复核

配置核对不使用专用检查脚本。Agent 必须直接读取目标 YAML、对应 URDF、后端注册表、后端子类和六个算法域的注册表，逐项记录通过、差异、待确认和不适用项。读取和核对配置时不能只依赖 `joyArm` 构造成功。

按以下顺序核对：

1. **文件与结构**。配置文件主名、模型目录和 URDF 主名一致。YAML 可解析为非空字典，且包含 `joyarm`、`robotics`、`backend` 三个字典段。所有待填 `null`、NaN、无穷大和类型错误都列为未通过或待确认。
2. **后端注册**。读取 `backend/__init__.py` 的 `REGISTRY` 和目标后端子类，确认 `backend.name` 在注册表中，关节分组、数量、名称、顺序、通道、协议、地址、模式和后端专用参数逐项有依据。
3. **模型对应**。把 `backend.arm.joints`、`backend.end.joints` 与 URDF 中的活动驱动关节逐一对照。固定关节和 `mimic` 从动关节不得登记。每个驱动关节的 `q_min`、`q_max`、`dq_max`、`tau_max` 分别与 URDF 的 `lower`、`upper`、`velocity`、`effort` 对照，绝对差不超过 `1e-4`。配置没有值时不能跳过对照，必须报告缺项。
4. **整机参数**。确认 `frame_end` 在模型中存在，零位和软限位在硬限位内，`home` 在软限位内，工作空间和到位容差的维度、单位、正负和关节顺序正确。按实际驱动类型核对旋转关节和移动关节的单位。
5. **算法配置**。逐一读取 `fkine`、`ikine`、`jacobian`、`dynamics`、`trajectory`、`control` 的注册名和构造参数。确认注册名存在，默认项是每域第一项，规划器和控制器的输出、输入及 `MODE` 匹配，规划器有合法 `plan_hz`，控制器有合法 `ctrl_hz`。明确省略的域和不适用算法，不为消除差异擅自添加算法。
6. **离线构造**。配置核对完成后运行后端离线测试和整臂离线测试，使用 `joyArm(<型号>)` 验证对象构造。构造失败时回到对应文件定位原因，不能把构造成功当作配置完整。

后端离线测试示例：

```bash
uv run python test/backend_test.py --headless --sub backend_rebot_arm_b601_dm --step offline
```

整臂离线测试示例：

```bash
uv run python test/joyarm_test.py --headless --model rebot_arm_b601_dm --step offline
```

修正后重新读取受影响的 YAML、URDF 和源码，再重建对象并复测。报告目标文件、字段、依据、改动、结果和待标定项，再按[主流程](../SKILL.md)执行后续验证。
