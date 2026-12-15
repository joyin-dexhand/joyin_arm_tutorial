# 程序代码库

> 📌 **概述**：本章介绍教程配套的代码库 `joyarm_code/`：先说明它有什么**特点**、目录怎样**分层**，再给出从**创建机械臂对象**到**下发运动**的基本用法，然后讲清**型号配置**与求解器选配，最后列出**全部 API** 与配套脚本，供后续各章查阅。

<!-- ✍️ 写作指引（HTML 注释，不渲染；完稿后可保留或删除）

【参考模板】以"目录树 + 分层表 + 最小 python 片段"为主；最小片段照 chapt2 5.2.1 的写法（创建对象、调用、读结果、close，逐行行尾注释），每段可单独照抄运行；API 清单全用表格。
【固定骨架】H1 无章号，第 3 行为「> 📌 **概述**：……」，正文按 ## → ### → #### 展开；本页是导览章，不设"本章实践"节，用法节内嵌最小片段即可。其余写法规范（表格居中、标题编号、提示块、相对链接、不设本章小结）见根 AGENTS.md 与《教程主章节撰写及配套代码要求.md》§2.1。
【数据来源，写作时以代码为准】
  · API 清单以 `joyarm_code/joyarm_core/joyarm/joyarm.py` 模块头的「全部公开功能列表」和运动状态机四表为准。
  · 六域注册表以各域 `__init__.py` 的 `REGISTRY` 为准；型号配置以 `joyarm_core/config/<型号>.yaml` 为准。
  · 章节与库模块、脚本的对应关系以《教程主章节撰写及配套代码要求.md》§1 表为准。
-->

## 1 代码库概览

### 1.1 特点

<!-- ✍️ 本节写作要点：
  · 目标：一张"特点 | 具体表现 | 对读者意味着什么"表讲清六个特点（依据 joyarm_code/AGENTS.md §0 约束，讲人话、不照搬条目）。
  · 六个特点：一个入口（JoyArm 门面）、六域可插拔（基类 + 子类 + 注册表，yaml 选配可热切换）、一型号三件套（yaml + 模型资产 + backend）、离线可用（计算类显式传参）、内置运动状态机与安全监视、教学优先（源码注释即讲解）。
-->

### 1.2 目录结构

<!-- ✍️ 本节写作要点：
  · 目标：给出 `joyarm_code/` 目录树，每个目录配一句话用途。
  · 一级目录：joyarm_core（核心库）、chapt（章节脚本）、quick_start（快速上手例程）、test（测试验证脚本）、joyarm_ros2（ROS2 包，占位）。
  · 配图：目录结构图放 docs/images/joyarm_code/。
-->

### 1.3 与教程各章的对应关系

<!-- ✍️ 本节写作要点：
  · 目标：一张"章节 | 用到的库模块 | 配套脚本"对应表，让读者按章找到该读的源码和该跑的脚本。
  · 末行指向基础篇综合实践：[综合实践：抓取放置](basics_pick_and_place.md)。
-->

## 2 分层结构

### 2.1 JoyArm 门面与运行管线

<!-- ✍️ 本节写作要点：
  · 目标：说明 JoyArm 是唯一入口，读者只同 `arm.*` 打交道；配"分层框图"（门面 → robotics / backend → utils / config / 模型资产）。
  · 画运行管线图：应用线程写目标帧 → 规划线程 plan → 控制线程 step → backend → 电机 → 编码器反馈。
  · 点明配套关系：规划器的输出须与控制器的输入匹配（关节 ↔ 关节、末端 ↔ 末端）。
-->

### 2.2 robotics 六域

<!-- ✍️ 本节写作要点：
  · 目标：一张"域 | 基类 | 职责 | 输入 → 输出 | 对应章"表（fkine / ikine / jacobian / dynamics / trajectory / control）。
  · 说明"基类 + 子类 + REGISTRY"三件套：换算法只改注册名，不改调用代码；六域只做纯计算，不碰硬件。
-->

### 2.3 backend 通信层

<!-- ✍️ 本节写作要点：
  · 目标：说明 backend 负责总线连接、电机模式、指令下发与状态回读；一个型号一个 backend；arm 侧与 end 侧各一套接口。
-->

### 2.4 utils、config 与模型资产

<!-- ✍️ 本节写作要点：
  · 目标：简介三者职责与位置——utils（共享数据类型、位姿变换、限位工具）、config（型号 yaml）、robot_model（URDF 与网格）。
-->

## 3 基本用法

### 3.1 创建机械臂对象

<!-- ✍️ 本节写作要点：
  · 目标：joyArm(<型号>)、listArm()、with 用法；点明创建对象不连接硬件，任一步校验失败会抛出带原因的异常。
-->

### 3.2 连接与状态读取

<!-- ✍️ 本节写作要点：
  · 目标：connect_arm / connect_end、get_state_arm 读时刷新、joint_state_arm 被动快照的区别。
-->

### 3.3 运动状态机与下发目标

<!-- ✍️ 本节写作要点：
  · 目标：给出最小运动流程片段：start_motion_fsm → wait_for_motion_state → set_target_joint / set_target_cart → 到位判断 → stop_motion_fsm。
  · 六个状态与转移用一张表，不逐条展开。
-->

### 3.4 离线计算

<!-- ✍️ 本节写作要点：
  · 目标：说明数学门面显式传参即可离线使用（solve_fkine(q)、solve_ikine(pose, q0=)、get_jac(q)），不连真机也能验证算法。
-->

### 3.5 切换求解器、规划器与控制器

<!-- ✍️ 本节写作要点：
  · 目标：讲清每个域的三件套 get_<域>_solvers / set_<域>_solver / get_activated_<域>_solver；切换只能在 yaml 已加载的成员之间进行。
-->

### 3.6 末端执行器与可视化

<!-- ✍️ 本节写作要点：
  · 目标：set_action_end 开合夹爪；start_state_viz / stop_state_viz 查看三维模型与曲线。
-->

## 4 型号配置

### 4.1 型号三件套

<!-- ✍️ 本节写作要点：
  · 目标：型号 = config/<型号>.yaml + robot_model/<型号>/ + 一个 backend；说明创建对象时工厂依次校验什么。
-->

### 4.2 yaml 三段结构

<!-- ✍️ 本节写作要点：
  · 目标：joyarm / robotics / backend 三段各管什么——帧名、MDH、软限位、home 位形；六域选配；总线与电机参数。
-->

### 4.3 选配与热切换规则

<!-- ✍️ 本节写作要点：
  · 目标：每域可写一个或一组，首个为默认激活；运行期可热切换；轨迹规划器的切换须试规划成功才生效。
-->

## 5 全部 API 清单

<!-- ✍️ 本节写作要点：供查阅的完整清单，按「全部公开功能列表」分组展开，列表统一为"方法 / 属性 | 功能 | 使用条件"，参数按 Python 签名风格写真实缺省值。-->

### 5.1 对象创建入口

<!-- ✍️ 本节写作要点：
  · 目标：joyArm、listArm、JoyArmFactory、load_config。
-->

### 5.2 配置、属性与关节查询

<!-- ✍️ 本节写作要点：
  · 目标：get_config、pin_model、n_arm / n_end、各类限位与特征位形属性、连接与使能标志、关节名查询、rand_q_arm / rand_q_end。
-->

### 5.3 硬件后端委托面

<!-- ✍️ 本节写作要点：
  · 目标：connect / disconnect、enable / disable、模式读写、状态读取、参数读写、错误码、send_mit / send_position / send_velocity、set_action_end。
  · 提醒：状态机运行期间，arm 侧指令类方法被外部调用会空操作并告警；end 侧不受影响。
-->

### 5.4 求解器管理与目标帧通道

<!-- ✍️ 本节写作要点：
  · 目标：六域的 get / set / get_activated 三件套；set_target_trajframe、get_target_trajframe、set_target_joint、set_target_cart。
-->

### 5.5 数学门面与到位判断

<!-- ✍️ 本节写作要点：
  · 目标：solve_fkine、solve_ikine、solve_ikine_all、get_jac、get_jac_pinv_damped、solve_idyn、get_mass_matrix、get_coriolis、get_gravity；is_in_q_arm / is_in_q_end、is_in_pose_arm。
-->

### 5.6 状态机、监视器与可视化

<!-- ✍️ 本节写作要点：
  · 目标：start / stop_motion_fsm、get_current / get_target_motion_state、wait_for_motion_state、set_event / get_event、set_monitor_rules、start / stop_monitor、start / stop_state_viz、close。
-->

### 5.7 共享数据类型

<!-- ✍️ 本节写作要点：
  · 目标：一张"类型 | 字段 | 用途"表：Pose、Twist、Accel、Wrench、TrajFrame、JointState、JointLimits、TcpLimits、IKResult、ControlMode、MotionState、SafetyEvent。
-->

### 5.8 六域注册表

<!-- ✍️ 本节写作要点：规划器与控制器两张"注册名 | 一句话功能 | 构造参数 | 电机模式"表，外加四个求解域的注册名清单。-->

## 6 配套脚本与测试

### 6.1 快速上手例程

<!-- ✍️ 本节写作要点：
  · 目标：`quick_start/01~09` 一张"例程 | 运行条件 | 演示内容"表，写明运行方式见各脚本头部注释。
-->

### 6.2 章节脚本

<!-- ✍️ 本节写作要点：
  · 目标：`chapt/chapt<N>/` 按章存放，脚本自包含、不设跨章共用模块；一张"章 | 脚本 | 类型（离线 / 真机）"表。
-->

### 6.3 测试验证脚本

<!-- ✍️ 本节写作要点：
  · 目标：`test/` 下六域测试脚本面向基类契约，均有图形界面与 `--headless` 两种形态；给出运行命令与各自验证什么。
-->
