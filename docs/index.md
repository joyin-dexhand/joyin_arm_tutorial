# Nexis 机械臂教程

机械臂渲染图（待补充）

Nexis 是一套结合实机的协作机械臂学习教程，按 **使用、基础、进阶、应用** 四篇组织：先用起来，再讲清原理，最后完成综合实践任务。每个知识点都配可复现的实操，适合从零开始、想真正做出一台好用易用机械臂的读者。

演示动图或视频（待补充）


## 命名寓意

Nexis 取自 Nexus，意为"连结、核心、中枢"：

- **机械臂是连接体**：基座、关节、连杆、末端执行器依次相连。
- **学习与开发需要联结**：机械臂是多学科的产物，是各类硬件与工具综合而成的综合体。
- **开源项目以"教程-代码库-机械臂"为核心**：以此联接全球开发者，以及任何对机器人、机械臂和具身智能感兴趣的爱好者。

共同创造，开放共享，持续进化。


## 特点与定位

| 维度 | 主要特点 | 区别于 | 适合读者 |
|:---:|:---:|:---:|:---:|
| **理论** | 必要理论配实操，概念直观 | 纯理论教材与公式堆砌 | 想理解"为什么"的初学者 |
| **实践** | 贴近真实任务，步骤可复现 | 脱离实机的纸上项目 | 想做出能用的机械臂的开发者 |
| **体系** | 从单关节到整机，全栈贯通 | 只讲单点的碎片教程 | 想系统性掌握的读者 |


## 项目指引

CAD结构件及完整BOM表：*待补充*（就绪后见[使用篇：快速上手](quick_start.md)）

控制代码：*仓库链接*


## 篇章速览

> 全教程共 4 篇：使用篇（操作上手）、基础篇（机器人学必备）、进阶篇（专业进阶）、应用篇（实机应用）。

<table>
  <thead>
    <tr>
      <th>篇标题</th>
      <th>章标题</th>
      <th>内容概览</th>
      <th>跳转链接</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="5" align="center"><strong>使用篇</strong></td>
      <td align="center">快速上手</td>
      <td align="center">从拆箱验收、组装上电到运行实例例程的完整上手流程</td>
      <td align="center"><a href="quick_start">快速上手</a></td>
    </tr>
    <tr>
      <td align="center">程序代码库</td>
      <td align="center">代码库的特点、结构、用法与全部 API 清单</td>
      <td align="center"><a href="nexis_code">程序代码库</a></td>
    </tr>
    <tr>
      <td align="center">关节电机</td>
      <td align="center">通过 Python/C++ 程序控制单关节电机</td>
      <td align="center"><a href="motor">关节电机</a></td>
    </tr>
    <tr>
      <td align="center">机械臂整臂</td>
      <td align="center">整机硬件参数、上电标定、关节与末端控制</td>
      <td align="center"><a href="arm">机械臂整臂</a></td>
    </tr>
    <tr>
      <td align="center">末端执行器</td>
      <td align="center">各类末端执行器（以两指夹爪为主）的接线与控制</td>
      <td align="center"><a href="end">末端执行器</a></td>
    </tr>
    <tr>
      <td rowspan="7" align="center"><strong>基础篇</strong></td>
      <td align="center">第一章 机器人与机械臂初识</td>
      <td align="center">机器人发展历史、分类与核心概念速扫盲</td>
      <td align="center"><a href="chapt1_intro">第一章</a></td>
    </tr>
    <tr>
      <td align="center">第二章 空间位姿与位置正运动学</td>
      <td align="center">位姿矩阵表示、MDH 建系、正运动学求解</td>
      <td align="center"><a href="chapt2_fkine">第二章</a></td>
    </tr>
    <tr>
      <td align="center">第三章 位置逆运动学</td>
      <td align="center">逆解可解性、代数/几何/数值解法</td>
      <td align="center"><a href="chapt3_ikine">第三章</a></td>
    </tr>
    <tr>
      <td align="center">第四章 速度运动学与静力学</td>
      <td align="center">速度传递、雅可比、奇异性、静力学</td>
      <td align="center"><a href="chapt4_jacobian">第四章</a></td>
    </tr>
    <tr>
      <td align="center">第五章 轨迹生成</td>
      <td align="center">关节空间与笛卡尔空间轨迹规划</td>
      <td align="center"><a href="chapt5_trajectory">第五章</a></td>
    </tr>
    <tr>
      <td align="center">第六章 运动控制</td>
      <td align="center">单关节电机控制、整机位置/速度控制</td>
      <td align="center"><a href="chapt6_control">第六章</a></td>
    </tr>
    <tr>
      <td align="center">综合实践：抓取放置</td>
      <td align="center">用抓取放置任务串起第二至六章</td>
      <td align="center"><a href="basics_pick_and_place">综合实践</a></td>
    </tr>
    <tr>
      <td rowspan="4" align="center"><strong>进阶篇</strong></td>
      <td align="center">第七章 构型结构设计与URDF导出</td>
      <td align="center">构型设计、结构设计、电机选型、URDF 导出</td>
      <td align="center"><a href="chapt7_urdf">第七章</a></td>
    </tr>
    <tr>
      <td align="center">第八章 动力学及控制</td>
      <td align="center">牛顿欧拉递推、动力学方程、基于动力学的控制</td>
      <td align="center"><a href="chapt8_dynamics_and_control">第八章</a></td>
    </tr>
    <tr>
      <td align="center">第九章 力控制</td>
      <td align="center">纯力控、力位混合、阻抗、导纳控制</td>
      <td align="center"><a href="chapt9_force_control">第九章</a></td>
    </tr>
    <tr>
      <td align="center">第十章 ROS2</td>
      <td align="center">工作空间、话题/服务通信、moveit2 集成</td>
      <td align="center"><a href="chapt10_ros2">第十章</a></td>
    </tr>
    <tr>
      <td rowspan="5" align="center"><strong>应用篇</strong></td>
      <td align="center">第十一章 状态监测与安全软防护</td>
      <td align="center">关节层/末端层/整机层状态监测与防护</td>
      <td align="center"><a href="chapt11_state_viz_and_monitoring">第十一章</a></td>
    </tr>
    <tr>
      <td align="center">第十二章 示教和遥操作</td>
      <td align="center">同臂/主从同构/主从异构示教、VR 遥操作</td>
      <td align="center"><a href="chapt12_teleoperation">第十二章</a></td>
    </tr>
    <tr>
      <td align="center">第十三章 用户接口</td>
      <td align="center">UI、语音、视觉、NFC、UWB、体感</td>
      <td align="center"><a href="chapt13_user_interface">第十三章</a></td>
    </tr>
    <tr>
      <td align="center">第十四章 末端执行器</td>
      <td align="center">夹爪/灵巧手/吸附等各类末端原理与接口</td>
      <td align="center"><a href="chapt14_end_effector">第十四章</a></td>
    </tr>
    <tr>
      <td align="center">第十五章 Nexis 综合项目实践</td>
      <td align="center">感知/规划/控制/交互全栈综合项目</td>
      <td align="center"><a href="chapt15_comprehensive_project">第十五章</a></td>
    </tr>
  </tbody>
</table>


## 主要参考的资料和项目

### 主要参考书籍

| 名称 | 简介 | 链接 |
|:---:|:---:|:---:|
| 《机器人学导论（原书第四版）》 | John J. Craig 著，运动学、雅可比、动力学与力控制的经典教材，本教程基础篇与进阶篇的主要理论参考 | *请自行获取纸质版或正版电子版* |
| 《机器人学（第四版）》 | 蔡自兴、谢斌 编著（清华大学出版社，2022，ISBN 9787302598220），国内高校广泛使用的中文经典教材，涵盖空间描述、运动学、动力学、控制与轨迹规划 | *待补充* |

### 主要参考开源项目

| 名称 | 简介 | 链接 |
|:---:|:---:|:---:|
| reBot 机械臂 | Seeed 出品的开源六轴机械臂项目（6 DOF + 夹爪）：reBot-DevArm 提供全套软硬件图纸；reBotArm_control_py 是基于 Pinocchio 的 Python 控制库 | [DevArm](https://github.com/Seeed-Projects/reBot-DevArm) / [control_py](https://github.com/vectorBH6/reBotArm_control_py) |
| Panthera-HT_SDK | Panthera-HT 六轴机械臂官方 C++/Python SDK，支持位置/速度/力矩控制、运动学/动力学建模与主从遥操作 | https://github.com/HighTorque-Robotics/Panthera-HT_SDK |
| Dummy-Robot | 稚晖君（peng-zhihui）的超迷你六轴机械臂机器人项目，固件核心为运动学姿态解算，已完整开源 | https://github.com/peng-zhihui/Dummy-Robot |


## 开源许可证

Apache-2.0
