# 第十章 ROS2

> 📌 **概述**：本章介绍 ROS2 机器人操作系统的核心概念与生态：包括基本概念和工作空间结构、话题通讯、服务通信、常用工具与生态，以及 moveit2 的集成，并在 JoyArm 上实践其 ROS2 结构与实现。

<!-- ✍️ 写作指引（HTML 注释，不会渲染到线上；完稿后可保留或删除）

【本章定位】进阶篇·生态章，把前述运动学/轨迹/控制"接到 ROS2 生态"，是工程化部署的入口。
【参考模板】概念/生态部分以对比表+命令示例为主（参考 motor.md 的环境/命令风格），集成部分用框图+脚本引用。
【固定骨架】
  · 正文按 ## → ### → #### 展开，顶级 ## 之间不加分隔线。
  · 末节固定为「## 6 本章实践：JoyArm 的 ROS2 结构与实现」，对应脚本 joyarm_code/chapt/chapt10/chapt10_ros2_demo.py。
【全局写作规范】（详见 AGENTS.md）
  · 命令/代码：ROS2 命令用 ```shell``` 围栏；节点/话题示例可用 ```python```；脚本用"脚本引用句式"。
  · 可复用核心库 joyarm_code/joyarm_core/：joyarm / control / fkine / ikine。
  · 图示：配图放 docs/images/chapt10_ros2/，节点关系图可用 mermaid ```mermaid```。
  · 跨章引用用相对链接（如 [第七章](chapt7_urdf.md) URDF、[第六章](chapt6_control.md) 控制为 moveit2 底层）。
【本章可引用的脚本/库】chapt10_ros2_demo.py（待建）、joyarm_ros2/src/joyarm_node（joyarm_node 包）、joyarm/joyarm.py、robotics/control/、robotics/fkine/、robotics/ikine/。
-->

## 1 基本概念和工作空间结构

<!-- ✍️ 本节写作要点：
  · 目标：让读者建立 ROS2 全局认知——节点/话题/服务/action、DDS、工作空间（overlay）结构。
  · 一张"ROS2 核心概念表"（概念|一句话解释|类比|本章对应），一张"工作空间目录结构"示意。
  · 给创建工作空间的 ```shell``` 命令示例（colcon build / source）。
-->

## 2 话题通讯

<!-- ✍️ 本节写作要点：
  · 目标：讲清话题通讯（pub/sub，异步、多对多）的原理与用法。
  · 给最小发布者/订阅者 ```python``` 示例；配节点关系图（mermaid：JoyArm 控制节点 ↔ 关节状态话题）。
  · 收尾 > 💡：话题适合状态量（关节角、末端位姿）的持续广播。
-->

## 3 服务通信

<!-- ✍️ 本节写作要点：
  · 目标：讲清服务/action 通讯（请求-响应、可中断的执行）。
  · 一张"话题 vs 服务 vs action 对比表"（模式|通信方向|同步性|适合场景|示例）。
  · 给一个服务调用示例（如"让机械臂运动到指定位姿"）。
-->

## 4 常用工具与生态

rviz，rqt，nav2，moveit2。

<!-- ✍️ 本节写作要点：
  · 目标：简介 ROS2 生态常用工具。
  · 原文已有一行工具名，建议整理成"工具速查表"（工具|用途|典型场景|一句话上手）。
  · rviz（可视化）/rqt（图形调试）/nav2（导航，机械臂较少用，可说明适用边界）/moveit2（运动规划，详见 §5）。
-->

## 5 moveit2 集成

<!-- ✍️ 本节写作要点：
  · 目标：讲清 moveit2 如何为机械臂做运动规划——规划组、运动学求解器（IK）、规划接口、与 [第二章](chapt2_fkine.md)~[第六章](chapt6_control.md) 的对应。
  · 给"配置→规划→执行"流程，配 moveit2 节点框图（mermaid）；说明 IK 求解器选择（衔接 [第三章](chapt3_ikine.md)）。
  · 引用 joyarm_ros2/src/joyarm_node（joyarm_node 包）（封装）与 chapt 脚本，用脚本引用句式。
-->

## 6 本章实践：JoyArm 的 ROS2 结构与实现

<!-- ✍️ 本节写作要点：
  · 目标：在 JoyArm 上搭建一个最小可运行的 ROS2 节点（话题发布关节状态 + 服务/话题接收运动指令）。
  · 建议结构：节点结构图 → 启动命令（```shell```）→ 用 rviz 观察 → 发指令执行 → 验证。
  · 主体为脚本实践，用脚本引用句式给出「对应脚本位于 `joyarm_code/chapt/chapt10/chapt10_ros2_demo.py`，使用说明见脚本头部注释。」
  · 可加 > 💡：ROS2 是后续 [应用篇](chapt11_state_viz_and_monitoring.md)（监测/安全、综合项目）的集成底座。
-->
