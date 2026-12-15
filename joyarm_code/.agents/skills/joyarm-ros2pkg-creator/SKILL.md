---
name: joyarm-ros2pkg-creator
description: "为 JoyArm 创建 ROS2 功能包（Jazzy，工作空间 joyarm_ros2/）时使用：拷贝节点包模板（ament_python：arm_node 每机械臂一节点 + adapters 类型互转与四元数 wxyz↔xyzw + launch/config）或接口包模板（ament_cmake：rosidl 生成 msg/srv/action）实现并注册，再用 ros2pkg_check.py 四级离线自检（结构陷阱 / 环境 / colcon 构建测试 / launch 冒烟）逐项修复（节点包/接口包模板与 ros2pkg_check.py 尚未入库，§3~§5 为规划，见文首待补充提示）；亦适用于接入 joyarm_teleop、joyarm_vision、joyarm_agent、monitor 等第十章起的规划应用包，排查 colcon 构建失败、colcon test 零用例、ros2 找不到包等问题。"
---

# joyarm-ros2pkg-creator：ROS2 功能包创建

> 📌 **待补充**：本 skill 依赖的资产尚未入库——`assets/` 下的节点包模板、接口包模板与 `scripts/ros2pkg_check.py` 在仓库中均不存在（`assets/`、`scripts/` 目前为空目录）。§3~§5 中依赖这些资产的步骤与条目均为规划，不可当作现成内容照做。

在 `joyarm_ros2/` 工作空间创建 JoyArm 的 ROS2 功能包，并离线自检到构建、测试、启动全通过。第十章起各章规划的包：`joyarm_node` 驱动节点 + `joyarm_interfaces` 接口包（Ch10）、monitor 监测节点（Ch11）、`joyarm_teleop`（Ch12）、`joyarm_vision`（Ch13）、`joyarm_agent`（Ch15）——均由本 skill 创建；包内节点经 joyarm_core SDK 操控机械臂，接口约定与边界见 [joyarm_code/AGENTS.md](../../../AGENTS.md) §1.4。

## 1. 环境准备（Ubuntu 24.04 + ROS2 Jazzy，仅首次）

ROS2 侧用**系统 Python**（非 joyarm_code 的 uv 虚拟环境）；joyarm_core 经路径文件引入，不 pip 安装（其 pip 依赖 numpy≥2/PySide6/mujoco 会与 Jazzy 冲突）。

```bash
# ① apt：pinocchio 与 ROS 同源；zmq/tornado/u-msgpack/ipython3 是 meshcat 与 joyarm_core 的系统依赖
sudo apt install -y ros-jazzy-pinocchio python3-zmq python3-tornado python3-u-msgpack ipython3

# ② meshcat 无 apt 包：只装纯 Python 本体到用户目录（--no-deps，依赖全部来自 apt/系统）
uv pip install --python /usr/bin/python3 --target ~/.local/lib/python3.12/site-packages --no-deps meshcat

# ③ 让系统 python 能 import joyarm_core：路径文件指向仓库（删该文件即回退）
echo <仓库路径>/joyarm_code > ~/.local/lib/python3.12/site-packages/joyarm_code.pth

# ④ 验证：应能构造离线机械臂并输出正解位姿
python3 -c "from joyarm_core import joyArm; arm = joyArm('rebot_arm_b601_dm'); print(arm.solve_fkine(arm.home_arm))"

# ⑤ 每次新终端
source /opt/ros/jazzy/setup.bash
```

勿执行 `pip install -e joyarm_code`（陷阱③）；第 1~9 章的 uv 虚拟环境不受以上任何步骤影响。

## 2. 包类型、命名与接口约定

| 约定 | 内容 |
|:---:|:---:|
| 包名 | 一律 `joyarm_<功能>`（如 `joyarm_node`、`joyarm_interfaces`、`joyarm_teleop`）；包名 = 目录名 = package.xml `<name>` |
| 节点包（ament_python，模板待补充） | `arm_node.py` 每机械臂一节点（**namespace 区分多臂**）、`adapters.py` 内部类型 ↔ ROS2 消息互转（**四元数 wxyz↔xyzw 只在此换序**）、`config/<型号>.yaml`（model/rate/offline）、`launch/*.launch.py`（含 robot_state_publisher/rviz2，mesh 路径改写 file://） |
| 接口包（ament_cmake，模板待补充） | `msg/`、`srv/`、`action/` 接口文件 + `CMakeLists.txt` 的 `rosidl_generate_interfaces` 清单（**与文件双向对齐**） |
| 话题 | 状态广播：`joint_states`（sensor_msgs/JointState）、`~/tcp_pose`（geometry_msgs/PoseStamped） |
| 服务 | 连接/启停运动用 std_srvs/Trigger；使能/夹爪用 std_srvs/SetBool；自定义 srv/action 放 `joyarm_interfaces` |
| 依赖 | ws 包只依赖 `joyarm_core` + rclpy；**joyarm_core 永不 import rclpy/rosidl**（核心 ROS2-free）；纯算法管线放 `joyarm_core/apps/` 不进 ws |
| 边界 | 不做 ros2_control hardware_interface、不追求直接兼容 MoveIt2 |

## 3. 五步创建新包

以新增 `joyarm_demo` 节点包为例（接口包同构）；命令均在 `joyarm_code/` 目录下执行。第 1、2、4 步依赖的模板与检查脚本尚未入库，须待其入库后执行（见文首待补充提示）。

### 3.1 第 1 步：拷贝模板、改名

```bash
mkdir -p joyarm_ros2/src
cp -r .agents/skills/joyarm-ros2pkg-creator/assets/node_pkg joyarm_ros2/src/joyarm_demo
cd joyarm_ros2/src/joyarm_demo
mv joyarm_node_template joyarm_demo && mv resource/joyarm_node_template resource/joyarm_demo
grep -rl joyarm_node_template . | xargs sed -i s/joyarm_node_template/joyarm_demo/g
```

接口包模板规划放在 `assets/interface_pkg/`（尚未入库），含 `action/ExecuteTrajectory.action`、`srv/SetEvent.srv`、`msg/ArmStatus.msg` 三个示例接口，入库后删改成所需即可。

### 3.2 第 2 步：实现节点 / 定义接口

节点：按 `assets/node_pkg/joyarm_node_template/arm_node.py`（模板，尚未入库）各方法 docstring 的实现要点改写；类型互转一律调同目录的 `adapters.py`，不要在节点里手写四元数换序。接口：新增 `.msg/.srv/.action` 文件后**同步**在 CMakeLists.txt 的 rosidl 清单加一行，并确认 `<depend>` 覆盖文件内引用的外部类型包。

### 3.3 第 3 步：补全清单与安装项

package.xml 增删 `<exec_depend>`；setup.py 的 `entry_points`、`data_files`（launch/config 有新文件时）同步；接口包改 CMakeLists。

### 3.4 第 4 步：离线自检并修复，直至全部 PASS

```bash
# 在 joyarm_code/ 目录下（构建产物全在 /tmp，不污染仓库；launch 冒烟 offline:=true 无需硬件）
python3 .agents/skills/joyarm-ros2pkg-creator/scripts/ros2pkg_check.py --pkg joyarm_demo
```

按 FAIL 行证据修复复测，循环至退出码 0；SKIP 项多为环境未就绪，按提示补环境后复测。修复只改自己的包，不改检查判据；某项确属不适用时停下说明，不绕过。

### 3.5 第 5 步：真实构建与文档同步

```bash
cd joyarm_ros2 && colcon build --symlink-install && source install/setup.bash   # 真实工作空间构建
colcon test --packages-select joyarm_demo && colcon test-result --verbose       # 单包测试
ros2 launch joyarm_demo arm.launch.py offline:=true                             # 离线启动冒烟（rviz2 用 use_rviz:=true）
```

文档同步（AGENTS §4 义务）：joyarm_code/AGENTS.md §1.4 与 §3.1、joyarm_code/README.md 目录树补新包；节点 docstring 改为功能介绍。

## 4. 检查项与判据（scripts/ros2pkg_check.py）

检查脚本 `scripts/ros2pkg_check.py` 尚未入库，以下为其规划的检查项与判据：四级检查逐包执行，PASS/FAIL/SKIP 三态；全 PASS/SKIP 退出码 0，任一 FAIL 退出码 1，用法错误 2。无参数 = 两个模板 + `joyarm_ros2/src` 全部包；`--pkg` 单包；`--static` 只跑第一级。

| 级 | 检查项 | 判据 |
|:---:|:---:|:---:|
| 一、结构与陷阱（静态） | 清单/格式/包名三处同名、`joyarm_` 前缀、注释无 `--`；节点包另有 tests_require、entry 目标存在、data_files 四类目标、resource 标记、setup.cfg；接口包另有 rosidl 清单双向对齐、depend 覆盖 | 任一不符即 FAIL |
| 二、环境 | rclpy 可导入（已 source Jazzy）；系统 python 可导入 joyarm_core（.pth + apt 依赖）；joyarm_core 源码无 rclpy/rosidl 导入 | 环境缺依赖记 SKIP 并给提示 |
| 三、构建与测试 | /tmp 临时 ws `colcon build --packages-up-to` → `colcon test`（节点包须**用例 >0** 且 0 失败；接口包 lint 通过即可） | 构建失败即 FAIL；缺第三方依赖记 SKIP |
| 四、运行冒烟 | 节点包：`ros2 pkg executables` 列出入口 + `ros2 launch offline:=true` 8 s 无 Traceback 且 `/joint_states` 有消息；接口包：逐个 `ros2 interface show` 可见 | 缺依赖崩溃记 SKIP（提示装 apt） |

## 5. 陷阱清单

| # | 陷阱 | 后果 | 对策 |
|:---:|:---:|:---:|:---:|
| ① | package.xml 注释内出现 `--`（双连字符） | XML 非法、catkin_pkg 静默回退，`ros2 run/launch` 找不到包 | 注释只用中文/单横线；检查脚本第一级将拦截 |
| ② | ament_python 的 setup.py 缺 `tests_require=["pytest"]` | `colcon test` 发现 0 个用例、假绿 | 模板将声明；检查脚本第三级将按「用例 >0」判定 |
| ③ | `pip install -e joyarm_code` 装进系统 Python | 拉入 numpy≥2/PySide6/mujoco，与 Jazzy 系统 numpy 冲突 | 只用 §1 的 .pth 路径文件引入 |
| ④ | FSM 运行期间从服务回调直接调 `send_*_arm` | 被 `_fsm_guard` 互斥拦截为空操作（仅 warn），指令不生效 | 运动目标一律经 `set_target_*`；状态切换经 `set_event` / `stop_motion_fsm` |
| ⑤ | 在单线程执行器里调 `stop_motion_fsm` 等阻塞调用 | 卡死整个节点（该调用最长等 `move_wait_timeout` ≈10 s） | MultiThreadedExecutor + 服务用 ReentrantCallbackGroup（模板将如此配置），状态发布定时器独占组 |
