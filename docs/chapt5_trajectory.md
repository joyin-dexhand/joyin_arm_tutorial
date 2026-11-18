# 第五章 轨迹生成

> 📌 **概述**：本章将实现机械臂从“当前点”平稳运动至期望"目标点"的**轨迹**规划与生成（位置随时间变化的曲线，同时还可包括其速度与加速度）。首先介绍“轨迹”的概念、关节空间（各关节构成的空间）与笛卡尔空间（末端位置姿态构成的空间）两类规划入口，以及"规划 + 采样"的规划器工作方式；然后依次进行单目标点关节空间的规划、多目标点关节空间的规划、单目标点笛卡尔空间的规划以及多目标点笛卡尔空间的规划；最后本章实践案例以"心形"图案为例进行轨迹的规划和执行，体现“规划器”对更多个性化轨迹的支持能力。

## 1 轨迹与轨迹规划

[第二章](chapt2_fkine.md)和[第三章](chapt3_ikine.md)的正逆运动学都只回答了静态"在哪"，而真实任务里机械臂需要**动起来**：从当前构型平稳地运动到目标构型。本章将以机械臂当前状态和期望的目标状态作为输入，输出一条随时间平滑变化的参考曲线，然后交由[第六章](chapt6_control.md)的控制器执行，从而实现机械臂的平滑运动。

> 📌 **记号约定**：$\bm\theta\in\mathbb{R}^n$ 为关节角向量（$n$ 为关节数），$\dot{\bm\theta}$、$\ddot{\bm\theta}$ 为其对时间的导数；$t$ 为绝对时间（Unix 秒），$t_0$ 为规划起始时刻，$T$ 为该段时长，**归一化时间** $\tau=\frac{t-t_0}{T}\in[0,1]$（规划式以 $\tau$ 为自变量）；$s\in[0,1]$ 为路径参数（走到路径的百分比）；$\bm x_e$ 为末端位姿（位置规划时特指位置），$\dot{\bm x}_e$、$\ddot{\bm x}_e$ 为其对时间的导数；姿态四元数 $\bm{q}=(w,x,y,z)$；多项式系数记 $a_i$；位移增量记 $\Delta\theta=\theta_1-\theta_0$。

### 1.1 什么是轨迹

#### 1.1.1 轨迹 = 路径 + 时间规律

想象开车从 A 地前往 B 地（何时何地出发、何时途径何地、何时到何终点地）。机械臂运动同样由几何路径和时间关系共同决定：

- **路径（Path）**：纯几何概念，只描述"经过哪些点、连成什么线"，不含任何时间信息；
- **时间规律（Time Law）**：规定"何时走到路径的哪个位置"，决定运动的快慢与起停节奏。

**路径 + 时间规律 = 轨迹（Trajectory）**。同样的路径配不同的时间规律，是不同的轨迹。

| 概念 | 英文 | 回答的问题 | 数学描述 |
|:---:|:---:|:---:|:---:|
| 路径 | Path | 走哪条线？ | 几何曲线 $\bm x_e(s)$，$s\in[0,1]$ |
| 时间规律 | Time Law | 何时走到哪？ | $s(\tau)$：时刻到路径百分比的对应 |
| 轨迹 | Trajectory | 怎么动？ | $\bm x_e(t)=\bm x_e(s(\tau(t)))$ 完整规律 |

#### 1.1.2 轨迹三要素

一条完整的轨迹通常不只包括位置曲线，还包括它的一、二阶导数：

| 要素 | 曲线 | 物理意义 | 重要作用 |
|:---:|:---:|:---:|:---:|
| 位置 | $\theta(t)$ | 各时刻在哪儿 | 任务的几何目标 |
| 速度 | $\dot\theta(t)$ | 各时刻走多快 | 须在速度上限内，超速很危险 |
| 加速度 | $\ddot\theta(t)$ | 速度变化多快 | 正比于力矩，突变会造成力冲击 |

#### 1.1.3 为什么不能直接发目标角度

把目标关节角直接发给电机，这在位置曲线上是一个**阶跃**，位置瞬间从 $\theta_0$ 跳到 $\theta_1$。而位置对时间的导数是速度，跳变意味着**瞬间速度无穷大**，会使电机以最大能力猛冲，带来冲击、超调、到位振动，容易损伤机械臂和工件。

轨迹规划就是把"一步到位"的阶跃目标，改成一条位置连续、速度连续、加速度尽量连续的平滑过渡曲线。评价一条轨迹通常看如下几点：

| 标准 | 含义 | 不满足的后果 |
|:---:|:---:|:---:|
| 位置连续且过点 | 曲线无断点，精确经过起终点 | 运动不连贯、任务位置错误 |
| 速度连续 | 速度曲线无跳变 | 电机转速突变，跟踪失真 |
| 加速度尽量连续 | 力矩尽量不突变 | 启停冲击、机身振动 |
| 起终点速度可控 | 起点衔接实时速度、终点按目标给定（缺省为零） | 起步时猛冲、到位时刹不住 |
| 满足限位与限速 | 全程在关节限位、速度上限内 | 触发保护急停或运动失控 |
| 计算量小 | 计算的实时性好 | 规划或控制周期内算不完，无法在线使用 |

> 📌 本章后续方法，本质上都是在这些标准间做取舍：约束越多曲线越平滑，但表达式和计算也越复杂。

### 1.2 关节空间与笛卡尔空间

#### 1.2.1 运动描述的两个空间

- **关节空间（Joint Space）规划**：直接以各关节角为坐标规划 $\bm\theta(t)$（维度为关节数），给定期望的目标关节角，轨迹曲线在关节空间内生成；
- **笛卡尔空间（Cartesian Space）规划**：以末端位姿为坐标规划 $\bm x_e(t)$（维度为六），先让末端走出期望的几何路径，再经逆运动学逐点换算成关节参考。

两者的差异如下：

| 对比维度 | 关节空间规划 | 笛卡尔空间规划 |
|:---:|:---:|:---:|
| 规划对象 | 各关节角 $\bm\theta(t)$ | 末端位姿 $\bm x_e(t)$ |
| 末端路径形状 | **不受控**，由构型间接决定 | **可控**，可指定直线、圆弧等 |
| 是否依赖逆运动学 | 否 | 是 |
| 奇异与不可达风险 | 无 | 有 |
| 计算量 | 小 | 较大 |
| 典型场景 | 点到点搬运、快速转位 | 涂胶、擦拭等有路径形状要求的任务 |

#### 1.2.2 笛卡尔规划存在的问题

笛卡尔空间规划虽然"末端路径可控"，但也具有如下问题和风险需时刻关注：

- **无法到达点**：目标点落在工作空间（[第二章](chapt2_fkine.md)）之外或其边界上时，**逆运动学无解**，导致无法规划。规划前应先做可达性检查或无解时视为不可达；
- **奇异点关节速度过大**：轨迹穿过或靠近**奇异位形**时，末端速度需要极大的关节速度才能达到，电机急速运动且难以准确跟踪；
- **多解问题**：同一末端位姿往往对应多组关节逆解。通常取**最近解**（离当前关节角最近的一组逆解，避免大幅翻转）。

反之，关节空间内的规划则天然没有这三类风险——**关节空间规划最稳妥**。

### 1.3 单目标点与多目标点

按目标点的数量，规划问题可分为：

- **单目标点**：只有一个终点，整条轨迹是**一段**曲线，从当前状态直接运动到目标点；
- **多目标点**：有一串**路点**（Waypoint），轨迹由多段曲线**拼接**而成。

| 目标点数量 | 轨迹形态 | 关键问题 |
|:---:|:---:|:---:|
| 单目标点 | 一段曲线 | 用多少约束、什么曲线连接起点和终点 |
| 多目标点 | 多段拼接 | 除了起点终点约束，还需考虑拼接点前后的速度与加速度 |

把"单/多目标点"与"关节/笛卡尔空间"两个维度交叉，可将规划器的实现分为四类：

| 规划空间 | 目标点数 | 所在节 | 实现的规划方法 |
|:---:|:---:|:---:|:---:|
| 关节空间 | 单目标点 | 第 2 节 | 三次多项式（2.1）、五次多项式（2.2）、梯形速度（2.3） |
| 关节空间 | 多目标点 | 第 3 节 | 速度启发式三次拼接（3.1）、加速度平滑拼接（3.2）、抛物线过渡线性拼接（3.3） |
| 笛卡尔空间 | 单目标点 | 第 4 节 | 位姿 IK 三次（4.1）、位置直线（4.2）、姿态球面插值（4.3） |
| 笛卡尔空间 | 多目标点 | 第 5 节 | 位姿 IK 速度启发式拼接（5.1）、位置折线（5.2）、位置圆弧（5.3） |

### 1.4 规划器接口

核心库 `joyarm_core.robotics` 中的规划器基类 `TrajPlanner` 规定了"规划 + 采样"两个方法：

| 输入/返回 | 名称 | 说明 |
|:---:|:---:|:---:|
| 输入 | `arm` | 机械臂对象 |
| 输入 | `target` | 目标帧（`TrajFrame` 单帧或序列） |
| 返回 | `plan` | `bool`：本次是否成功规划 |
| 输入 | `sample` 的 `t` | 采样时刻（Unix 绝对秒） |
| 返回 | `sample` | 此刻的轨迹帧`TrajFrame` |

`TrajFrame` 是"关节-笛卡尔混合"的轨迹帧容器，字段与子成员如下（未使用到的字段为 `None`）：

| 字段 | 含义 | 单位/类型 |
|:---:|:---:|:---:|
| `time` | 绝对时间戳 | Unix 秒 |
| `pose` | 末端位姿 | m、`(3,)`；`(4,)` (w,x,y,z) |
| `twist` | 末端线速度/角速度 | m/s、rad/s，各 `(3,)` |
| `accel` | 末端线加速度/角加速度 | m/s²、rad/s²，各 `(3,)` |
| `wrench` | 末端力/力矩参考 | N、N·m，各 `(3,)` |
| `q`/`dq`/`ddq` | 关节位置/速度/加速度 | rad、rad/s、rad/s²，各 `(n,)` |
| `tau` | 前馈力矩 | N·m，`(n,)` |

**运行约定**：

- 规划结果**缓存于子类对象内部**，打包为单一对象、一次性**原子发布**，避免采样时读到混合状态的轨迹；
- 采样时按**绝对时间**求值，超出轨迹终点则保持末状态；
- 规划起点状态取机械臂实时状态，`plan` 时从 `arm` 读取，通常不为零。
- 轨迹终点状态由目标帧给定，速度与加速度缺省取 0（可不为零）。

## 2 单目标点关节空间规划

### 2.1 三次多项式插值

起点和终点处须满足位置与速度共 4 个约束，求能同时满足它们的最低次数多项式——**三次多项式（Cubic Polynomial）** 的系数。

取归一化时间 $\tau=\frac{t-t_0}{T}=\frac{t-t_0}{t_1-t_0}$，则**轨迹关系式**及其对 $t$ 的一、二阶导数（速度与加速度参考）为：

$$
\left\{
\begin{aligned}
\theta(\tau) &= a_0+a_1\tau+a_2\tau^2+a_3\tau^3,\qquad \tau\in[0,1] \\
\dot\theta(\tau) &= \frac{1}{T}\left(a_1+2a_2\tau+3a_3\tau^2\right) \\
\ddot\theta(\tau) &= \frac{1}{T^2}\left(2a_2+6a_3\tau\right)
\end{aligned}
\right.
$$

四个**边界约束**为：

| 边界点 | 位置约束 | 速度约束 |
|:---:|:---:|:---:|
| 起点 $\tau=0$ | $\theta(0)=\theta_0$ | $\dot\theta(0)=\dot\theta_0$ |
| 终点 $\tau=1$ | $\theta(1)=\theta_1$ | $\dot\theta(1)=\dot\theta_1$ |

代入约束，解得**系数式**：

$$
\left\{
\begin{aligned}
a_0 &= \theta_0 \\
a_1 &= T\dot\theta_0 \\
a_2 &= 3(\theta_1-\theta_0)-T(2\dot\theta_0+\dot\theta_1) \\
a_3 &= T(\dot\theta_0+\dot\theta_1)-2(\theta_1-\theta_0)
\end{aligned}
\right.
$$

> 💡 **轨迹特点**：三次多项式是"刚好够用"的最佳选择——满足了起点和终点位置与速度要求。但加速度在端点处存在突变（在中间段时是连续的）。

### 2.2 五次多项式插值

三次多项式方法在启停瞬间有加速度跳变，存在起停的冲击。若把两端的加速度也纳入约束，则多项式轨迹有 6 个约束、 6 个系数——**五次多项式（Quintic Polynomial）** 恰为满足该要求的最低次多项式。

归一化时间取法同 2.1 节，**轨迹关系式**及其对 $t$ 的一、二阶导数（速度与加速度）为：

$$
\left\{
\begin{aligned}
\theta(\tau) &= a_0+a_1\tau+a_2\tau^2+a_3\tau^3+a_4\tau^4+a_5\tau^5,\qquad \tau\in[0,1] \\
\dot\theta(\tau) &= \frac{1}{T}\left(a_1+2a_2\tau+3a_3\tau^2+4a_4\tau^3+5a_5\tau^4\right) \\
\ddot\theta(\tau) &= \frac{1}{T^2}\left(2a_2+6a_3\tau+12a_4\tau^2+20a_5\tau^3\right)
\end{aligned}
\right.
$$

六个**边界约束**为：

| 边界点 | 位置约束 | 速度约束 | 加速度约束 |
|:---:|:---:|:---:|:---:|
| 起点 $\tau=0$ | $\theta(0)=\theta_0$ | $\dot\theta(0)=\dot\theta_0$ | $\ddot\theta(0)=\ddot\theta_0$ |
| 终点 $\tau=1$ | $\theta(1)=\theta_1$ | $\dot\theta(1)=\dot\theta_1$ | $\ddot\theta(1)=\ddot\theta_1$ |

代入约束，解得**系数式**：

$$
\left\{
\begin{aligned}
a_0 &= \theta_0 \\
a_1 &= T\dot\theta_0 \\
a_2 &= \frac{T^2}{2}\ddot\theta_0 \\
a_3 &= 10(\theta_1-\theta_0)-T(6\dot\theta_0+4\dot\theta_1)+\frac{T^2}{2}(\ddot\theta_1-3\ddot\theta_0) \\
a_4 &= -15(\theta_1-\theta_0)+T(8\dot\theta_0+7\dot\theta_1)+\frac{T^2}{2}(3\ddot\theta_0-2\ddot\theta_1) \\
a_5 &= 6(\theta_1-\theta_0)-3T(\dot\theta_0+\dot\theta_1)+\frac{T^2}{2}(\ddot\theta_1-\ddot\theta_0)
\end{aligned}
\right.
$$

> 💡 **轨迹特点**：位置、速度、加速度全程连续，端点力矩无跳变、平滑爬升，是单段运动里"最平顺"的经典选择；代价是计算略繁、曲线中段的速度峰值略高。

同时，多项式的次数并非越高越好，更高次多项式会出现**龙格现象**（区间内振荡、端点附近隆起），实际应用上单段多项式很少超过五次。

### 2.3 抛物线过渡的线性插值（梯形速度）

许多场景对"极致平滑"没有严格要求，但对**速度上限**有要求。此时位置曲线可由"两段抛物线夹一段直线"拼成，即**抛物线过渡的线性插值（Linear Interpolation with Parabolic Blends）**。曲线共分为三段：速度先由 $\dot\theta_0$ 匀变速至 $V$，再以 $V$ 匀速巡航，最后匀变速到 $\dot\theta_1$。速度曲线呈**阶梯形**，起末速度为零时呈等腰梯形，故又常被称为**梯形速度（Trapezoidal Velocity）**。

在给定加速度 $a$、最大巡航速度 $V_{\max}$、关节起末位置 $\theta_0$ 、$\theta_1$ 与起末速度 $\dot\theta_0$、$\dot\theta_1$，期望总运动时长 $T$ 的前提下，记 $\tau_1$、$\tau_3$ 为首末匀变速段归一化时长、$V$ 为匀速段速度，则**轨迹关系式**为分段函数：

| 区段 | 位置 $\theta(\tau)$ | 速度 $\dot\theta(\tau)$ | 加速度 |
|:---:|:---:|:---:|:---:|
| 首匀变速段 $\tau\in[0,\tau_1]$ | $\theta_0+T\dot\theta_0\tau+\frac{1}{2}a_1T^2\tau^2$ | $\dot\theta_0+a_1T\tau$ | $a_1=a$（$V\geq\dot\theta_0$）或 $-a$（$V<\dot\theta_0$） |
| 中间巡航段 $\tau\in[\tau_1,1-\tau_3]$ | $\theta_0+T\left[\frac{\dot\theta_0+V}{2}\,\tau_1+V(\tau-\tau_1)\right]$ | $V$ | $0$ |
| 末匀变速段 $\tau\in[1-\tau_3,1]$ | $\theta_1-T\dot\theta_1(1-\tau)+\frac{1}{2}a_3T^2(1-\tau)^2$ | $\dot\theta_1-a_3T(1-\tau)$ | $a_3=a$（$\dot\theta_1\geq V$）或 $-a$（$\dot\theta_1<V$） |

由首末匀变速段的速度关系和整体位移关系可得：

$$
\left\{
\begin{aligned}
V &=\dot\theta_0 + a_1T\tau_1 \\
\dot\theta_1 &= V + a_3T\tau_3 \\
\Delta\theta &= V\,T-\frac{(V-\dot\theta_0)\,\lvert V-\dot\theta_0\rvert}{2a}-\frac{(V-\dot\theta_1)\,\lvert V-\dot\theta_1\rvert}{2a}
\end{aligned}
\right.
$$

由前两式可解出首末匀变速段的时长 $\tau_1=\dfrac{\lvert V-\dot\theta_0\rvert}{aT}$、$\tau_3=\dfrac{\lvert V-\dot\theta_1\rvert}{aT}$，其中的 $V$ 可由第三式解出——按 **$V$ 与 $\dot\theta_0$、$\dot\theta_1$ 的大小关系**分四种情形求解（记 $S=\dot\theta_0+\dot\theta_1$、$Q=\dfrac{\dot\theta_0^2+\dot\theta_1^2}{2}$）：

| 情形 | 第三式方程 | 说明 |
|:---:|:---:|:---:|
| $V$ 最大 | $V^2-(aT+S)\,V+(a\Delta\theta+Q)=0$ | 二次方程，有效解通常为**小根** |
| $V$ 最小 | $V^2+(aT-S)\,V+(Q-a\Delta\theta)=0$ | 二次方程，有效解通常为**大根** |
| $\dot\theta_0\leq V\leq\dot\theta_1$ | $V=\dfrac{2a\Delta\theta-(\dot\theta_1-\dot\theta_0)\,S}{2\left(aT-(\dot\theta_1-\dot\theta_0)\right)}$ | 相消为**一次方程**，速度全程单调升 |
| $\dot\theta_1\leq V\leq\dot\theta_0$ | $V=\dfrac{2a\Delta\theta-(\dot\theta_0-\dot\theta_1)\,S}{2\left(aT-(\dot\theta_0-\dot\theta_1)\right)}$ | 相消为**一次方程**，速度全程单调降 |

最终解取：落入上述情形区间、$\lvert V\rvert\leq V_{\max}$ 且 $\tau_1+\tau_3\leq 1$（巡航段非负）的解。

若 $T$ 过短，上述四类情形均无法求得可行解。此时只能放大 $T$ 到准许的最短时限 $T_{\min}$，然后再重解 $V$。

时限 $T_{\min}$ 时，巡航段长度为零，两个变速段首尾相接，速度图像为**三角形**。它的时间关系满足 $\tau_1+\tau_3=1$，位移等于速度曲线下的面积（以 $V^{*}\geq\max(\dot\theta_0,\dot\theta_1)$ 的情况为例），得到：

$$
\left\{
\begin{aligned}
T &= \frac{V^{*}-\dot\theta_0}{a}+\frac{V^{*}-\dot\theta_1}{a} \\
\Delta\theta &= V^{*}\,T-\frac{(V^{*}-\dot\theta_0)^2}{2a}-\frac{(V^{*}-\dot\theta_1)^2}{2a}
\end{aligned}
\right.
$$

把第一式代入第二式化简，得：

$$
\left\{
\begin{aligned}
V^{*} &= \sqrt{a\,\Delta\theta+Q} \\
T_{\min} &= \frac{2V^{*}-S}{a}
\end{aligned}
\right.
$$

$V^{*}\leq\min(\dot\theta_0,\dot\theta_1)$ 时的推导完全对称，最终求得：

| 情况类别 | 临界速度 | 最短时限 |
|:---:|:---:|:---:|
| $V^{*}\geq\max(\dot\theta_0,\dot\theta_1)$ | $V^{*}=\sqrt{a\Delta\theta+Q}$（须 $a\Delta\theta+Q\geq0$） | $T_{\min}=\dfrac{2V^{*}-S}{a}$ |
| $V^{*}\leq\min(\dot\theta_0,\dot\theta_1)$ | $V^{*}=-\sqrt{Q-a\Delta\theta}$（须 $Q-a\Delta\theta\geq0$） | $T_{\min}=\dfrac{S-2V^{*}}{a}$ |

若 $V^{*}$ 超出速度上限 $V_{\max}$，三角形剖面不再可用。此时改令 $V=\pm V_{\max}$（符号随 $V^{*}$），代入位移约束反解 $T_{\min}$。

最后将新求得的 $V^{*}$ 和 $T_{\min}$ 回代至四类情形中的 $V$ 最大和 $V$ 最小的情形便可得到最终的轨迹。

> 💡 **轨迹特点**：加速度分段恒定，在特定时刻存在力的突变，但**可指定速度上限**。

### 2.4 规划器的实现与测试

遵循 1.4 节的规划器基类接口要求，本节实现的三个规划器子类如下：

三个求解器的注册名、实现与输入输出汇总如下（完整实现均位于 `joyarm_code/joyarm_core/robotics/trajectory/`）：

| 规划方法 | 代码实现 | 类名 | 注册名 | 采样结果 |
|:---:|:---:|:---:|:---:|:---:|
| 三次多项式 | `traj_planner_single_joint_cubic.py` | `SingleJointCubicTrajPlanner` | `single_joint_cubic_traj_planner` | 关节三要素 $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$（代入三次多项式求值） |
| 五次多项式 | `traj_planner_single_joint_quintic.py` | `SingleJointQuinticTrajPlanner` | `single_joint_quintic_traj_planner` | 关节三要素 $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$（代入五次多项式求值） |
| 梯形速度 | `traj_planner_single_joint_trapezoid.py` | `SingleJointTrapezoidTrajPlanner` | `single_joint_trapezoid_traj_planner` | 关节三要素 $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$（按三区段分段求值） |

**测试验证脚本**位于 `joyarm_code/test/traj_test.py`，使用说明见脚本头部注释。

![图片占位：traj_test 运行截图（三次、五次、梯形共三张图）（结论表与轨迹曲线）]()

### 2.5 三种方法对比

| 方法 | 约束数 | 速度连续 | 加速度连续 | 适用场景 |
|:---:|:---:|:---:|:---:|:---:|
| 三次多项式 | 4（两端位置、速度） | ✔ | ✘（端点跳变、中间连续） | 单段点到点的运动 |
| 五次多项式 | 6（两端位置、速度、加速度） | ✔ | ✔ | 平稳性要求高的单段运动 |
| 梯形速度 | 加速度 $a$ + 速度上限 $V_{\max}$ + 起末点位置和速度 | ✔ | ✘（分段恒定、边界跳变） | 速度受限制的单段运动 |

> 💡 **关节空间规划天然没有奇异与不可达问题**：关节空间的规划不经过末端位姿与逆运动学计算，天然没有奇异性等笛卡尔规划存在的问题。当没有路径形状要求时，优先选关节空间规划是最稳妥的方式。

## 3 多目标点关节空间规划

多目标点关节空间规划要求机械臂轨迹在关节空间内能够依次经过路点序列 $\bm\theta_0\to\bm\theta_1\to\cdots\to\bm\theta_{N-1}$，最终到达终点 $\bm\theta_{N-1}$ 。共 $N-1$ 段轨迹。起点 $\bm\theta_0$ 连同其速度、加速度取当前实时状态（通常不为零）。

### 3.1 速度启发式三次多项式拼接

**速度启发式三次多项式拼接（Cubic Concatenation with Heuristic Velocities）** 的每个轨迹段都为 2.1 的三次多项式，两端的位置速度约束齐备后可解析求解。

用**启发式（Heuristic，按经验规则快速估算、不保证最优）** 公式直接定出路点处的速度，能够同时兼顾左右两段的位移大小与时长（哪段又长又快，路点速度就偏向哪段）。对中间路点 $k$，记左段位移 $\Delta\theta_1=\theta_k-\theta_{k-1}$、时长 $T_1$，右段位移 $\Delta\theta_2=\theta_{k+1}-\theta_k$、时长 $T_2$，则：

$$\dot\theta_k=\frac{2\,\Delta\theta_1\,\Delta\theta_2}{(\Delta\theta_1+\Delta\theta_2)(T_1+T_2)}$$

该式隐含"前后位移同向"的前提，若左右两段位移**反号**或**任一段位移为零**时，直接取 $\dot\theta_k=0$。

| 两侧位移情形 | 路点速度取值 | 直觉效果 |
|:---:|:---:|:---:|
| 左右两段位移同号 | 启发式公式给出非零值，方向与位移一致 | 顺路加速滑过 |
| 左右两段位移反号（折返点） | 置 0 | 先停稳、再折返 |
| 任一段位移为零 | 置 0 | 路点与前一点重合，停一下最稳 |

起终点的速度不由上式启发式给出：起点 $\dot\theta_0$ 取实时状态，终点 $\dot\theta_{N-1}$ 由目标帧给定。

> 💡 **轨迹特点**：每段独立，均为三次多项式，简单直接。全程速度连续、**无需求解方程组**，路点多时依旧轻快；缺点和代价是加速度在拼接点存在跳变、速度分配非最优。

### 3.2 加速度平滑多项式拼接

要使拼接点的加速度也须由左右两段轨迹相等，须**整体联立**，这正是**加速度平滑多项式拼接（Acceleration-Smooth Polynomial Concatenation）**的做法。

**多项式的次数**：中间路点贡献的是"两个位置约束 + 一个速度连续约束 + 一个加速度连续约束"共 4 个条件（连续约束视为左右两段共享，单侧为0.5），三次多项式 4 个自由系数恰好满足；而起点与终点处要求"位置、速度、加速度"三个约束，多出一个约束，故首段和末段升为具有 5 个系数的**四次多项式**。

设轨迹共 $N$ 个路点、$N-1$ 段，起点的三项约束取机械臂的实时状态（通常不为零），终点的三项约束由目标帧给定（缺省取 0），约束与未知数如下：

| 位置 | 约束内容 | 约束数 |
|:---:|:---:|:---:|
| 起点 | $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$ 给定 | 3 |
| 终点 | $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$ 给定 | 3 |
| 中间点 | 左段末端位置 = 路点、右段首端位置 = 路点、速度连续、加速度连续 | $4(N-2)$ |

清点的结果是：全部多项式待定系数共 $5+5+4(N-3)=4N-2$ 个，等式约束共 $6+4(N-2)=4N-2$ 条，两者**恰好相等**，方程组有唯一解。

求解的关键一步是确认：**每条约束都是待定系数的线性方程**。把第 $i$ 段（$i=1\cdots N-1$，连接路点 $\theta_{i-1}\to\theta_i$、时长 $T_i$）的多项式统一写为 $\theta^{(i)}(\tau)=\sum_{j=0}^{n_i}a_{i,j}\tau^j$（次数 $n_1=n_{N-1}=4$、其余段为 3）。其中 $\tau=0$ 处只有前三项系数出席——$a_{i,0}$、$a_{i,1}/T_i$、$2a_{i,2}/T_i^2$；$\tau=1$ 处是全体系数的组合。三类约束的方程通式为：

| 约束 | 约束方程式 | 条数 |
|:---:|:---:|:---:|
| 起点 | $a_{1,0}=\theta_0$，$a_{1,1}/T_1=\dot\theta_0$，$2a_{1,2}/T_1^2=\ddot\theta_0$ | 3 |
| 中间点 $k$（$k=1\cdots N-2$） | $\sum_{j=0}^{n_k}a_{k,j}=\theta_k$，$a_{k+1,0}=\theta_k$，$\frac{1}{T_k}\sum_{j=0}^{n_k}j\,a_{k,j}=\frac{a_{k+1,1}}{T_{k+1}}$，$\frac{1}{T_k^2}\sum_{j=0}^{n_k}j(j-1)\,a_{k,j}=\frac{2a_{k+1,2}}{T_{k+1}^2}$ | $4(N-2)$ |
| 终点 | $\sum_{j=0}^4a_{N-1,j}=\theta_{N-1}$，$\frac{1}{T_{N-1}}\sum_{j=0}^4j\,a_{N-1,j}=\dot\theta_{N-1}$，$\frac{1}{T_{N-1}^2}\sum_{j=0}^4j(j-1)\,a_{N-1,j}=\ddot\theta_{N-1}$ | 3 |

按"起点 → 各中间点 → 终点"的顺序把上表各行写成方程组 $\bm M\bm a=\bm c$，三个成员的表达式如下：

**未知向量 $\bm a$**：把各段系数顺次串接（首末段各 5 个、中间段各 4 个，总维度 $4N-2$）：

$$\bm a=\left(a_{1,0},\ \cdots,\ a_{1,4},\ a_{2,0},\ \cdots,\ a_{2,3},\ \cdots,\ a_{N-1,0},\ \cdots,\ a_{N-1,4}\right)^{\top}$$

**右端项 $\bm c$**：起点三项、中间点四项、终点三项：

$$\bm c=\left(\theta_0,\ \dot\theta_0,\ \ddot\theta_0,\ \theta_1,\ \theta_1,\ 0,\ 0,\ \cdots,\ \theta_{N-2},\ \theta_{N-2},\ 0,\ 0,\ \theta_{N-1},\ \dot\theta_{N-1},\ \ddot\theta_{N-1}\right)^{\top}$$

**系数矩阵 $\bm M$**：仅主对角与次对角线上有非零块：

$$\bm M=\begin{pmatrix}
\bm S_1 & & & & \\
\bm E_1 & \bm B_2 & & & \\
& \bm E_2 & \bm B_3 & & \\
& & \ddots & \ddots & \\
& & & \bm E_{N-2} & \bm B_{N-1} \\
& & & & \bm L_{N-1}
\end{pmatrix}$$

$\bm S_1$、$\bm L_{N-1}$ 为首、末段在起点、终点处的位置、速度、加速度约束的取值；$\bm E_k$、$\bm B_{k+1}$ 为中间点 $k$ 在其左侧、右侧段的部分（速度、加速度连续方程移项后右段项自带负号）：

$$\bm S_1=\begin{pmatrix}1&0&0&0&0\\0&\frac{1}{T_1}&0&0&0\\0&0&\frac{2}{T_1^2}&0&0\end{pmatrix},
\qquad
\bm L_{N-1}=\begin{pmatrix}1&1&1&1&1\\0&\frac{1}{T_{N-1}}&\frac{2}{T_{N-1}}&\frac{3}{T_{N-1}}&\frac{4}{T_{N-1}}\\0&0&\frac{2}{T_{N-1}^2}&\frac{6}{T_{N-1}^2}&\frac{12}{T_{N-1}^2}\end{pmatrix}$$

$$\bm E_k=\begin{pmatrix}1&1&1&\cdots&1\\0&0&0&\cdots&0\\0&\frac{1}{T_k}&\frac{2}{T_k}&\cdots&\frac{n_k}{T_k}\\0&0&\frac{2}{T_k^2}&\cdots&\frac{n_k(n_k-1)}{T_k^2}\end{pmatrix},
\qquad
\bm B_{k+1}=\begin{pmatrix}0&0&0&\cdots&0\\1&0&0&\cdots&0\\0&-\frac{1}{T_{k+1}}&0&\cdots&0\\0&0&-\frac{2}{T_{k+1}^2}&\cdots&0\end{pmatrix}$$

$\bm M$ 稀疏且非奇异，一次数值求解（如高斯消元）便可求得全部系数 $\bm a$。系数被确定后，各段多项式采样时独立计算，各段不再耦合。

适用范围须 $N\geq 3$。当只有两个点（$N=2$）时，需退回至五次多项式单段。

> 💡 **轨迹特点**：位置、速度、加速度全程连续；但代价是要解一个规模随路点数增长的线性方程组。

### 3.3 抛物线过渡线性拼接

加速度平滑多项式拼接方法在路点数较多时的计算开销较大。若任务允许加速度跳变，还可把 2.3 节的"抛物线 + 直线"结构推广至多段拼接形式，得到**抛物线过渡线性拼接（Linear Interpolation with Parabolic Blends）**。

该方法的每段轨迹中间段匀速运动，路点附近以加速度 $a$ 由上一段均速匀变速至下一段均速。在起点和终点处只有单侧过渡：起点侧由当前速度 $\dot\theta_0$ 匀变速进入首段巡航，终点侧匀变速到给定末速 $\dot\theta_{N-1}$（缺省取 0）停止。

| 区段类型 | 位置曲线形态 | 速度形态 | 出现位置 |
|:---:|:---:|:---:|:---:|
| 过渡区（抛物线） | 匀加速抛物线段 | 线性 | 每个路点两侧、起终点 |
| 匀速区（直线） | 线性线段 | 恒为巡航速度 | 轨迹段中间巡航过渡区 |

给定路点 $\theta_0\cdots\theta_{N-1}$、各段时长 $T_k$（路点到达时刻 $t_j$）、起点速度 $\dot\theta_0$（取实时状态，缺省 0）、终点速度 $\dot\theta_{N-1}$ 与加速度 $a$，分四步求解轨迹：

**① 算巡航速度**：中间段（$k=2\cdots N-2$）取直线斜率 $V_k=\Delta\theta_k/T_k$ 作为巡航速度。首末段只有单侧过渡，单侧匀变速段相对巡航直线少走（或多走）$\frac{(V-\dot\theta_0)\lvert V-\dot\theta_0\rvert}{2a}$，巡航速度由位移方程解出——即 2.3 节位移方程取 $\dot\theta_1=V$、$\dot\theta_0$ 为实时起点速度的形式（以首段为例）：

$$V_1T_1-\frac{(V_1-\dot\theta_0)\,\lvert V_1-\dot\theta_0\rvert}{2a}=\Delta\theta_1$$

按 $V_1$ 与 $\dot\theta_0$ 的大小关系分两个情形，取与情形一致的较小根。末段方程完全对称（以 $\dot\theta_{N-1}$ 为末速、$\Delta\theta_{N-1}$、$T_{N-1}$ 代入同一式），分别解得 $V_1$、$V_{N-1}$。

**② 求过渡时长**：速度在相邻巡航速度间线性渐变，加速度幅值恒为 $a$：

| 过渡区 | 速度变化 | 时间窗口 | 时长 |
|:---:|:---:|:---:|:---:|
| 起点过渡 | $\dot\theta_0\to V_1$ | $[t_0,\ t_0+\lambda_0]$ | $\lambda_0=\lvert V_1-\dot\theta_0\rvert/a$ |
| 中间点 $j$ 过渡 | $V_j\to V_{j+1}$ | $[t_j-\lambda_j/2,\ t_j+\lambda_j/2]$ | $\lambda_j=\lvert V_{j+1}-V_j\rvert/a$ |
| 终点过渡 | $V_{N-1}\to\dot\theta_{N-1}$ | $[t_{N-1}-\lambda_{N-1},\ t_{N-1}]$ | $\lambda_{N-1}=\lvert V_{N-1}-\dot\theta_{N-1}\rvert/a$ |

**③ 各段三子段**：段首过渡 + 匀速段 + 段尾过渡

| 类别 | 段首过渡时长 | 巡航速度 | 段尾过渡时长 | 匀速段时长 |
|:---:|:---:|:---:|:---:|:---:|
| 首段 | $\lambda_0$ | $V_1$ | $\lambda_1/2$ | $T_1-\lambda_0-\lambda_1/2$ |
| 中间段 $k$ | $\lambda_{k-1}/2$ | $V_k$ | $\lambda_k/2$ | $T_k-\dfrac{\lambda_{k-1}+\lambda_k}{2}$ |
| 末段 | $\lambda_{N-2}/2$ | $V_{N-1}$ | $\lambda_{N-1}$ | $T_{N-1}-\lambda_{N-2}/2-\lambda_{N-1}$ |

**④ 校验与求值**：③中各匀速段时长非负、①中二次方程判别式非负、$\lvert V_k\rvert\leq V_{\max}$，上述条件任一不满足时视为规划失败，回退至2.3的单段求解。各段参数全部求解完毕后，按各轨迹段的三子段表达式采样生成关节轨迹。

> 💡 **轨迹特点**：与 2.3 节同理，加速度分段恒定但端点处跳变，每段只是直线加抛物线的解析计算，**计算量小**，且速度上限可控。缺点和代价是不严格途经路点、加速度不连续。适合"路点不是停靠点"的任务。

### 3.4 规划器的实现与测试

遵循 1.4 节的规划器基类接口要求，本节实现的三个规划器子类如下（完整实现均位于 `joyarm_code/joyarm_core/robotics/trajectory/`）：

| 规划方法 | 代码实现 | 类名 | 注册名 | 采样结果 |
|:---:|:---:|:---:|:---:|:---:|
| 速度启发式三次拼接 | `traj_planner_multi_joint_cubic_heuristic.py` | `MultiJointCubicHeuristicTrajPlanner` | `multi_joint_cubic_heuristic_traj_planner` | 关节三要素 $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$（逐段代入三次多项式求值） |
| 加速度平滑拼接 | `traj_planner_multi_joint_smooth_poly.py` | `MultiJointSmoothPolyTrajPlanner` | `multi_joint_smooth_poly_traj_planner` | 关节三要素 $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$（按绝对时间定位段、段内求值） |
| 抛物线过渡线性拼接 | `traj_planner_multi_joint_trapezoid.py` | `MultiJointTrapezoidTrajPlanner` | `multi_joint_trapezoid_traj_planner` | 关节三要素 $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$（直线 + 抛物线区段分段求值） |

**测试验证脚本**位于 `joyarm_code/test/traj_test.py`，使用说明见脚本头部注释。

![图片占位：traj_test 运行截图（速度启发式拼接、加速度平滑拼接、抛物线过渡拼接共三张图）（结论表与轨迹曲线）]()

### 3.5 三种方法对比

| 方法 | 平滑性 | 精确过点 | 求解方式 | 加速度形态 | 适用场景 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 速度启发式三次拼接 | 位置、速度连续 | 精确经过 | 逐段三次闭式，免解方程组 | 拼接点跳变 | 路点多、追求简单连续的运动 |
| 加速度平滑拼接 | 位置、速度、加速度连续 | 精确经过 | 整体联立 $4N-2$ 阶线性方程组 | 全程连续 | 平稳性要求高的多路点运动（$N\geq 3$） |
| 抛物线过渡线性拼接 | 位置、速度连续 | 滑过，不途经 | 全程闭式（首末段含二次方程） | 分段恒定、边界跳变 | 速度受限（$V_{\max}$ 可控）的运动 |

## 4 单目标点笛卡尔空间规划

关节空间规划直接得到 $\bm\theta(t), \dot{\bm\theta}(t),\ddot{\bm\theta}(t)$，简单可靠且避免了奇异性等问题，但末端轨迹形状无从控制。若任务要求“末端走直线”，就得在**笛卡尔空间**里规划。

本节所有方法统一采用**路径-时间解耦（Path-Time Decoupling）**框架：**几何路径** $\bm x_e(s)$ 描述轨迹的“形状”，**时间律** $s(\tau)$ 负责运动“快慢”，两者复合得到笛卡尔轨迹 $\bm x_e(\tau)=\bm x_e(s(\tau))$。

由**链式法则**，末端速度是几何项与时间项之积：$\dot{\bm x}_e=\bm x_e\,'(s)\cdot\dot s$，其中 $\dot s=\frac{\mathrm{d}s}{\mathrm{d}t}=\frac{1}{T}\,s\,'(\tau)$。

**起点状态**：路径的起点取自实时末端位姿（由关节位置经正运动学解出）；起点的末端速度由关节速度经雅可比换算求得。固定的几何路径只容纳**沿路径切向**的速度分量，初始速度取其切向投影。

### 4.1 位姿 IK + 关节三次多项式

**位姿 IK + 关节三次多项式（Pose IK + Cubic Polynomial）** 的求解步骤：先用逆运动学把目标末端位姿求解为关节角，再在关节空间进行三次多项式规划。

| 环节 | 做法 | 备注 |
|:---:|:---:|:---:|
| 规划前 | 目标位姿 → IK → 目标关节角 | 逆解不存在或超出限位时，视为规划失败 |
| 轨迹计算 | 关节空间三次多项式 | 复用 2.1 节，起点 $(\bm\theta_0,\dot{\bm\theta}_0)$ 取自实时状态 |
| 轨迹采样 | 关节参考轨迹 | - |

> 💡 **轨迹特点**：实现最简单、计算消耗最小的笛卡尔空间规划，但末端路径形状不受控制。适合“须到达目标位姿但不要求末端轨迹形状”的任务场景。

### 4.2 位置直线

**位置直线（Line）**负责规划末端的**直线**位置路径。$\bm x_e(s)$ 可直接线性插值：

$$
\left\{
\begin{aligned}
\bm x_e(s) &= \bm x_{e,0}+s\,(\bm x_{e,1}-\bm x_{e,0}) \\
\bm x_e\,'(s) &= \frac{\mathrm{d}\bm x_e}{\mathrm{d}s}=\bm x_{e,1}-\bm x_{e,0}
\end{aligned}
\right.
$$

几何项 $\bm x_e\,'(s)$ 是常向量（沿直线方向），复合上时间律后末端速度 $\dot{\bm x}_e=(\bm x_{e,1}-\bm x_{e,0})\,\dot s$：方向恒定、大小平滑变化。

| 求解项 | 求解方式与取值 | 效果 |
|:---:|:---:|:---:|
| 几何路径 $\bm x_e(s)$ | 两点间线性插值 | 形状：一条线段 |
| 时间律 $s(\tau)$ | 三次多项式（起点位置取实时位置、速度取实时速度切向投影） | 节奏：平滑衔接与停止 |
| 合成速度 $\dot{\bm x}_e$ | $(\bm x_{e,1}-\bm x_{e,0})\,\dot s$ | 方向恒定、大小平滑 |

起点处的归一化初始速率取实时末端速度在该直线方向上的投影：

$$\dot s(0)=\frac{\dot{\bm x}_{e,0}\cdot(\bm x_{e,1}-\bm x_{e,0})}{\lVert\bm x_{e,1}-\bm x_{e,0}\rVert^{2}}$$

例如直线全长 0.5 m、起点时的机械臂实时速度 0.1 m/s 且速度方向和直线共线，则 $\dot s(0)=0.2$。

> 💡 **轨迹特点**：末端路径精确控制为两点间的直线段；速度方向恒定沿直线、大小平滑衔接与停止。方法简单、计算快，但当起始的实时速度与直线的夹角较大时速度存在明显突变，故而建议从静止状态开始走直线。

### 4.3 姿态球面插值

**末端姿态**通常表示为旋转群，不能像位置那样直接做插值。**姿态球面插值**用**四元数**表示姿态：两个单位四元数 $\bm q_0$、$\bm q_1$ 之间的“**直线**”是单位四维球面上的**高维圆弧（大圆）**，沿大圆的**球面线性插值（Spherical Linear Interpolation，SLERP）** 便是姿态的最短转动路径。

由于具体推导涉及更深的非欧几何的数学知识，此处直接给出 SLERP 式：

$$
\left\{
\begin{aligned}
\bm q(s) &= \frac{\sin\!\bigl((1-s)\,\Omega\bigr)}{\sin\Omega}\,\bm q_0+\frac{\sin(s\,\Omega)}{\sin\Omega}\,\bm q_1 \\
\Omega &= \arccos(\bm q_0\cdot\bm q_1)
\end{aligned}
\right.
$$

它仍是 $\bm q_0$、$\bm q_1$ 的线性组合，只是权重换成了两个正弦。当 $s=0$ 或 $s=1$ 时，权重分别退化为 $(1,0)$ 或 $(0,1)$，能够精确通过起点和终点处的姿态。

四元数球心角 $\Omega$ 与姿态转角是“半角”关系（四元数双覆盖：$\bm q$ 与 $-\bm q$ 表示同一姿态），故两姿态间的等效转角为 $2\Omega$；当 $\bm q_0\cdot\bm q_1<0$ 时先将 $\bm q_1$ 取负，以确保 $\Omega\leq\pi/2$ 走最短弧。SLERP 全程绕固定的等效转轴 $\hat{\bm e}$ 匀速转动，轴与角由相对旋转四元数给出（$\bm q_1\otimes\bm q_0^{-1}=(\cos\Omega,\ \sin\Omega\,\hat{\bm e})$，$\otimes$ 为四元数乘法），故角速度：

$$\bm\omega=2\,\Omega\,\dot s\,\hat{\bm e}$$

$s$ 仍采用三次多项式 $s(\tau)$，起点和终点的速率由上式解得：

$$\dot s(0)=\frac{\bm\omega_0\cdot\hat{\bm e}}{2\Omega},
\qquad
\dot s(1)=\frac{\bm\omega_1\cdot\hat{\bm e}}{2\Omega}$$

将上式和 $s(0)=0$、$s(1)=1$ 代入到 $s(\tau)$，即可解得三次时间律。

相较于直接插值的方式，三种方式对比如下：

| 插值方式 | 走的路径 | 速率 | 问题 |
|:---:|:---:|:---:|:---:|
| RPY 分量线性插值 | 分量空间直线，映射到姿态歪斜 | 各分量独立、不协调 | 万向锁 |
| 四元数线性插值 | 四维球面的弦线（穿过球内） | 不均匀 | 路径不是最短转动 |
| 球面线性插值 SLERP | 单位球面**大圆** | 角速度均匀可控 | 无（工程标准做法） |

> 💡 **轨迹特点**：姿态角速度方向恒定、大小平滑衔接与停止；计算简单，是姿态插值的工程标准做法。缺点不足是垂直于转轴的初始角速度分量被直接舍弃，此时具有一定冲击。

### 4.4 规划器的实现与测试

遵循 1.4 节的规划器基类接口要求，本节实现的**两个**规划器（完整实现均位于 `joyarm_code/joyarm_core/robotics/trajectory/`）：

| 规划方法 | 代码实现 | 类名 | 注册名 | 采样结果 |
|:---:|:---:|:---:|:---:|:---:|
| 位姿 IK + 关节三次 | `traj_planner_single_cart_ik_cubic.py` | `SingleCartIkCubicTrajPlanner` | `single_cart_ik_cubic_traj_planner` | 关节三要素 $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$ |
| 位置直线 + 姿态球面插值 | `traj_planner_single_cart_line_slerp.py` | `SingleCartLineSlerpTrajPlanner` | `single_cart_line_slerp_traj_planner` | 位姿、速度角速度 |

**测试验证脚本**位于 `joyarm_code/test/traj_test.py`，使用说明见脚本头部注释。

![图片占位：traj_test 运行截图（位姿 IK 三次、位置直线 + 姿态插值共两张图）（结论表与轨迹曲线）]()

## 5 多目标点笛卡尔空间规划

多目标点的笛卡尔任务需要依次经过一系列路点，相邻两点连成一条轨迹段并依次前后衔接。此时，拼接点处的速度具有两种可选策略：

| 策略 | 拼接点速度 | 轨迹特点 |
|:---:|:---:|:---:|
| 停 | 置 0（先停再走） | 每段起停平稳、精确、独立，实现简单、最稳妥 |
| 连续 | 两轨迹段共享非零速度 | 整体流畅不停顿，但可能须多段联立求解，计算较复杂 |

### 5.1 位姿 IK + 速度启发式拼接

**位姿 IK + 速度启发式拼接（Pose IK + Heuristic Cubic Concatenation）** 先用逆运动学把每个位姿路点换算成关节角得到关节序列，再用 3.1 节的速度启发式三次多项式拼接方法得到最终的轨迹（关节空间内）。若某路点 IK 无解（不可达），则剔除该路点并用其余路点继续拼接。

| 环节 | 做法 | 备注 |
|:---:|:---:|:---:|
| 规划前 | 逐路点 IK → 关节路点序列 | 每路点一次，取距离上个路点最近的解；无解则剔除并跳过该点 |
| 轨迹计算 | 速度启发式三次拼接 | 3.1节方法，全程关节速度连续、免解方程组 |
| 轨迹采样 | 关节 $\bm\theta, \bm{\dot\theta}, \bm{\ddot\theta} $ | 仅关节轨迹参考，不含末端参考 |

其中，首段起点的 $(\bm\theta_0,\dot{\bm\theta}_0)$ 获取自机械臂实时状态、终点 $\dot{\bm\theta}_{N-1}$ 由目标帧给定。

> 💡 **轨迹特点**：全程关节速度连续、逐段解析求解；代价是加速度在拼接点跳变、段间的轨迹形状不受控。它是笛卡尔空间多路点任务里最接近关节空间规划、简单可靠的方法。

### 5.2 位置折线

**位置折线（Polyline）** 先把实时末端位姿与各路点依次串成首尾相接的序列，再对每段复用 4.2 节的 $\bm x_e(s)=\bm x_{e,k}+s(\bm x_{e,k+1}-\bm x_{e,k})$ 与三次时间律，逐段得到最终的位置轨迹。姿态部分复用 4.3 节的球面插值，每段各规划一次 $\bm q_k\to\bm q_{k+1}$ 的 SLERP，时间律与位置的一致。整条轨迹的起点速度与角速度均获取自实时状态的投影；其余各端点处（路点与终点）的速度均为零。

| 环节 | 做法 | 备注 |
|:---:|:---:|:---:|
| 规划前 | 获取实时位姿，确定路点位姿序列 | 各轨迹段相互独立 |
| 轨迹计算 | 逐段直线 + SLERP | 4.2、4.3 节方法，各路点与终点处的速度角速度为 0 |
| 轨迹采样 | 位姿、速度与角速度 | 仅末端参考，不含关节参考 |

> 💡 **轨迹特点**：末端逐段走直线，速度角速度方向恒定、大小平滑变化；代价是“先停再走”的节奏牺牲了整体流畅性与运动速度。

### 5.3 位置圆弧

**位置圆弧（Circular Arc）** 先沿直线轨迹从当前位置 $\bm x_{e,0}$ 移动到第一个点 $\bm x_{e,1}$，再沿圆弧移动到终点 $\bm x_{e,3}$，得到最终的轨迹。$t_0\to t_1$ 直线移动到第一点，末速度为 0；$t_1\to t_3$ 走圆弧段，初速度与末速度均为 0；中间点负责确定轨迹但不参与计时。若 $t_1-t_0\le 0.1\ \mathrm{s}$（时间上已十分邻近），则跳过直线段的规划，$t \le t_1 $ 时直接采样 $\bm x_{e,1}$ 位置与零速度，$t\ge t_1 $ 时采样圆弧段轨迹。

**三点定圆弧**：记两条连线 $\bm u=\bm x_{e,2}-\bm x_{e,1}$、$\bm v=\bm x_{e,3}-\bm x_{e,1}$，法向取其叉积并归一化。圆心 $\bm c$ 为到三点等距、且落在三点平面内的点，满足如下约束关系：

$$
\left\{
\begin{aligned}
\bm u\cdot\left(\bm c-\frac{\bm x_{e,1}+\bm x_{e,2}}{2}\right) &= 0 \\
\bm v\cdot\left(\bm c-\frac{\bm x_{e,1}+\bm x_{e,3}}{2}\right) &= 0 \\
\hat{\bm n}\cdot(\bm c-\bm x_{e,1}) &= 0
\end{aligned}
\right.
$$

求出圆心 $\bm c$ 后，记矢径 $\bm r_i=\bm x_{e,i}-\bm c$，则半径 $r=\lVert\bm r_1\rVert$。圆心角**分两段进行有向角的求和**（和为负时加 $2\pi$），轨迹关系式为：

$$
\left\{
\begin{aligned}
\hat{\bm n} &= \frac{\bm u\times\bm v}{\lVert\bm u\times\bm v\rVert} \\
\gamma &= \operatorname{atan2}\bigl(\hat{\bm n}\cdot(\bm r_1\times\bm r_2),\ \bm r_1\cdot\bm r_2\bigr)+\operatorname{atan2}\bigl(\hat{\bm n}\cdot(\bm r_2\times\bm r_3),\ \bm r_2\cdot\bm r_3\bigr) \\
\bm x_e(s) &= \bm c+\bm{R}(\hat{\bm n},\,\gamma s)\,\bm r_1 \\
\frac{\mathrm{d}\bm x_e}{\mathrm{d}s} &= \gamma\,\hat{\bm n}\times\bigl(\bm x_e(s)-\bm c\bigr)
\end{aligned}
\right.
$$

其中 $\bm{R}(\hat{\bm n},\alpha)$ 为绕轴 $\hat{\bm n}$ 转 $\alpha$ 的旋转矩阵（罗德里格斯公式），$s$ 从 0 到 1，圆心角同步从 0 转到 $\gamma$。直线段复用 4.2 节的规律，圆弧段时间律 $s(\tau)=3\tau^2-2\tau^3$（由 $s(0)=0$、$s(1)=1$、$\dot s(0)=\dot s(1)=0$ 代入 2.1 节系数式求得），复合后末端速度 $\dot{\bm x}_e=\gamma\,\dot s\,\hat{\bm n}\times\bigl(\bm x_e(s)-\bm c\bigr)$的方向沿切向、模长 $\gamma r\,\dot s$ 平滑变化。

姿态部分则在直线段与圆弧段各进行一次 SLERP 规划，前者从实时姿态 $\bm q_0$ 运动到姿态 $\bm q_1$，后者从 $\bm q_1$ 运动到姿态 $\bm q_3$，时间律为三次多项式。若跳过了直线段的规划，则 $t\le t_1$ 时直接采样为 $\bm q_1$ 姿态与零角速度，$t\ge t_1$ 时走圆弧段的 SLERP。

| 环节 | 做法 | 备注 |
|:---:|:---:|:---:|
| 规划前 | 三点定圆 | 定出法向 $\hat{\bm n}$、圆心 $\bm c$、半径 $r$ 与圆心角 $\gamma$ |
| 轨迹计算 | 位置：直线过渡段（4.2 节方法，起点速度取实时状态的速度切向投影）+ 圆弧段；姿态：直线段与圆弧段各一次 SLERP（4.3 节方法） | 位置与姿态均在 $\bm x_{e,1}$ 处停稳后再走圆弧段 |
| 轨迹采样 | 位姿、速度与角速度 | 仅末端参考，不含关节参考 |

其中，直线过渡段起点的位姿与速度获取自机械臂实时状态——线速度按 4.2 节投影到直线方向、角速度按 4.3 节投影到直线段转轴；第一个轨迹点处的线速度与角速度以及圆弧段终点的线速度均取为 0。

> ⚠️ 三点近乎共线或重合时，$\bm u\times\bm v$ 模长趋零，法向与圆心都对数值误差敏感；完全共线时圆不存在，此时可让圆弧退化为直线、直接移动到终点。

> 💡 **轨迹特点**：末端路径精确控制为圆弧、姿态平滑转动，速度方向沿切向、大小平滑变化；三个位置点即可确定圆弧、无需额外配置，计算量较小。

### 5.4 规划器的实现与测试

遵循 1.4 节的规划器基类接口要求，本节的**三个**规划器如下（完整实现均位于 `joyarm_code/joyarm_core/robotics/trajectory/`）：

| 规划方法 | 代码实现 | 类名 | 注册名 | 采样结果 |
|:---:|:---:|:---:|:---:|:---:|
| 位姿 IK + 速度启发式拼接 | `traj_planner_multi_cart_ik_heuristic.py` | `MultiCartIkHeuristicTrajPlanner` | `multi_cart_ik_heuristic_traj_planner` | 关节三要素 $\bm\theta$、$\dot{\bm\theta}$、$\ddot{\bm\theta}$（3.1 节方法，不含末端参考） |
| 位置折线 + 姿态球面插值 | `traj_planner_multi_cart_polyline.py` | `MultiCartPolylineTrajPlanner` | `multi_cart_polyline_traj_planner` | 位姿、速度与角速度（逐段直线与 SLERP；不含关节参考） |
| 位置圆弧 + 姿态球面插值 | `traj_planner_multi_cart_arc_slerp.py` | `MultiCartArcSlerpTrajPlanner` | `multi_cart_arc_slerp_traj_planner` | 位姿、速度与角速度（三点定圆+直线过渡；姿态 SLERP；不含关节参考） |

**测试验证脚本**位于 `joyarm_code/test/traj_test.py`，使用说明见脚本头部注释。

![图片占位：traj_test 运行截图（位姿 IK 速度启发式拼接、位置折线 + 姿态插值、位置圆弧 + 姿态插值共三张图）（结论表与轨迹曲线）]()

### 5.5 三种方法对比

| 方法 | 位置路径 | 姿态路径 | 拼接点衔接 | 轨迹采样 | 适用场景 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 位姿 IK + 速度启发式拼接 | 不受控（关节空间插值） | 不受控 | 关节速度连续（启发式） | 关节位置速度加速度 | 多路点、追求简单连续到达 |
| 位置折线 + 姿态球面插值 | 逐段直线 | 逐段 SLERP | 速度角速度均为 0 | 位姿、速度角速度 | 空间折线轮廓 |
| 位置圆弧 + 姿态球面插值 | 三点定圆弧（先直线过渡到第一点） | 两段 SLERP（直线段 + 圆弧段） | 第一点处速度角速度均为 0 | 位姿、速度角速度 | 圆弧轮廓、转角须贴合的轨迹 |

> 💡 三个方法的主要区别：5.1 先IK再在关节空间规划和拼接、5.2 规划末端走折线轨迹（或称直线段轨迹）、5.3 通过三位置点规划末端走圆弧轨迹。

## 6 四类规划器的注册、调用与横向对比

### 6.1 注册与配置

子类实现完成后，在 `robotics/trajectory/__init__.py` 的注册表 `REGISTRY` 中显式登记（**注册名 = 类名小写 + 下划线**）：

```python
REGISTRY = {
    "single_joint_direct_traj_planner": SingleJointDirectTrajPlanner,        # 关节直传
    "single_joint_cubic_traj_planner": SingleJointCubicTrajPlanner,          # 2.1 三次多项式
    "single_joint_quintic_traj_planner": SingleJointQuinticTrajPlanner,      # 2.2 五次多项式
    "single_joint_trapezoid_traj_planner": SingleJointTrapezoidTrajPlanner,  # 2.3 梯形速度
    "multi_joint_cubic_heuristic_traj_planner": MultiJointCubicHeuristicTrajPlanner,  # 3.1 速度启发式拼接
    "multi_joint_smooth_poly_traj_planner": MultiJointSmoothPolyTrajPlanner,          # 3.2 加速度平滑拼接
    "multi_joint_trapezoid_traj_planner": MultiJointTrapezoidTrajPlanner,             # 3.3 抛物线过渡拼接
    "single_cart_ik_cubic_traj_planner": SingleCartIkCubicTrajPlanner,       # 4.1 位姿 IK 三次
    "single_cart_line_slerp_traj_planner": SingleCartLineSlerpTrajPlanner,   # 4.2 直线 + 4.3 姿态插值
    "multi_cart_ik_heuristic_traj_planner": MultiCartIkHeuristicTrajPlanner, # 5.1 位姿 IK 速度启发式拼接
    "multi_cart_polyline_traj_planner": MultiCartPolylineTrajPlanner,        # 5.2 折线 + 4.3 姿态插值
    "multi_cart_arc_slerp_traj_planner": MultiCartArcSlerpTrajPlanner,       # 5.3 圆弧 + 4.3 姿态插值
}
```

登记后在机械臂型号的 config 文件中的 `robotics:` 段按名选配、运行时切换：

```yaml
robotics:
  trajectory:
    - { name: single_joint_direct_traj_planner, plan_hz: 10.0 }  # 首个默认激活
    - { name: single_joint_cubic_traj_planner, plan_hz: 10.0 }   # 三次多项式，可运行时切换
    # ……其余适配的规划器同样按「注册名 + plan_hz + 其他配置参数」逐行选配（此处省略）
```

> 📌 `plan_hz` 为启动运动状态机后的规划频率（典型值 10 Hz）；适用条件有限的实现建议不排在首位，首位留给通用类的规划器。

### 6.2 调用方式

创建对象时的初始化过程自动按 config 配置文件加载全部已配置的规划器。机械臂运动状态机 MOTION 状态时，规划与采样分别由规划线程和控制线程按频率自动进行（规划线程负责生产轨迹，控制线程负责采样和消费）。示例代码如下：

```python
import time
from joyarm_core import joyArm, TrajFrame, MotionState

arm = joyArm("rebot_arm_b601_dm")        # 创建机械臂对象（按 config 自动加载规划器）
arm.connect_arm()                        # 连接 arm 电机总线
print(arm.get_traj_solvers())            # 打印已加载的全部规划器
arm.set_traj_solver("single_joint_cubic_traj_planner")  # 切换规划器
print(arm.get_activated_traj_solver())   # 打印当前被激活的规划器

arm.start_motion_fsm()                   # 启动运动状态机（自动回 home 再迁入 MOTION）
arm.wait_for_motion_state(MotionState.MOTION, timeout=10.0)  # 阻塞等待进入 MOTION

t1 = time.time() + 3.0                   # 目标到达时刻

# 1.写关节目标单帧
arm.set_target_joint(t1, arm.home_arm)   # arm.set_target_trajframe() 的便捷封装

# # 2.写笛卡尔目标单帧
# arm.set_target_cart(t1, pose_goal)     # arm.set_target_trajframe() 的便捷封装

# # 3.通用方式写单帧或帧序列
# frames = [TrajFrame(time=t1, q=q_mid),                        # 多路点帧序列，帧 time 严格递增
#           TrajFrame(time=t1 + 4.0, q=arm.home_arm)]
# arm.set_target_trajframe(frames)

print(arm.get_target_trajframe())        # 读回当前目标帧（深拷贝）
arm.stop_motion_fsm()                    # 状态机收尾（回零失能）
arm.close()                              # 停机，断开连接
```

完整的可运行示例见配套脚本 `joyarm_code/chapt/chapt5/chapt5_traj_planner_demo.py`——直传与全部 12 个规划器逐个演示：输出关节参考的 9 个经状态机真机执行，输出末端参考的 3 个（4.2/4.3、5.2、5.3）离线采样展示规划结果，含安全确认与自动收尾。运行方式：

```
cd <仓库路径>/joyarm_code && uv sync
uv run python chapt/chapt5/chapt5_traj_planner_demo.py <型号>   # 如：rebot_arm_b601_dm
```

写目标帧共三种入口：`set_target_joint` 与 `set_target_cart` 为**单帧**便捷封装（关节与笛卡尔各一，内部组帧后走同一条通用通道），不支持多帧——`t` 为标量、每次调用组一帧；多帧目标（帧序列，即多路点）统一由通用方式 `set_target_trajframe` 写入，各帧 `time` 须为绝对到达时刻且严格递增；目标通道每次整体替换、后写覆盖先写。规划器与目标帧类型须匹配（关节目标配第 2、3 节规划器，位姿目标配第 4、5 节规划器），规划器的输出亦须与控制器的输入匹配——输出**关节参考**的规划器配关节位置控制器即可实机执行，输出末端参考的规划器须配消费位姿参考的控制器。状态机六状态、安全事件与安全监控等更多实机流程见`快速上手`。

### 6.3 四类方法的全部对比

12 个方法按四类分组横向对比如下（关节空间各方法为标量公式、逐关节同构并行，笛卡尔空间各方法为向量式；$\tau\in[0,1]$ 为归一化时间、$s\in[0,1]$ 为路径参数）：

| 方法类别 | 方法名称 | 方法表达式 | 求解式 | 方法特点 | 适用场景 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 单目标点·关节 | 三次多项式 | $\theta(\tau)=a_0+a_1\tau+a_2\tau^2+a_3\tau^3$ | $a_0=\theta_0$，$a_1=T\dot\theta_0$，$a_2=3(\theta_1-\theta_0)-T(2\dot\theta_0+\dot\theta_1)$，$a_3=T(\dot\theta_0+\dot\theta_1)-2(\theta_1-\theta_0)$ | 速度连续、加速度端点跳变、解析求解 | 单段点到点、带初速接续 |
| 单目标点·关节 | 五次多项式 | $\theta(\tau)=\sum_{i=0}^{5}a_i\tau^i$ | 两端位置、速度、加速度六约束代入的通用闭式（2.2 节） | 加速度连续（$C^2$）、起停最平顺 | 平稳性要求高的单段运动 |
| 单目标点·关节 | 梯形速度 | 抛物线 + 直线 + 抛物线分段（起末速度可任取） | 方程组按四情形解 $V$（取满足 $\lvert V\rvert\leq V_{\max}$ 且 $\tau_1+\tau_3\leq 1$ 的解）；$\tau_{1,3}=\frac{\lvert V-\dot\theta_{0,1}\rvert}{aT}$；$T\leftarrow\max(T,T_{\min})$ | 速度上限可控、加速度分段恒定、计算最简 | 限速运动、示教回放 |
| 多目标点·关节 | 速度启发式三次拼接 | 逐段三次多项式串接 | 中间路点 $\dot\theta_k=\frac{2\Delta\theta_1\Delta\theta_2}{(\Delta\theta_1+\Delta\theta_2)(T_1+T_2)}$（反号或零位移置 0）；起终点速度可非零给定（起点取实时状态、终点取目标帧，缺省 0） | $C^1$ 连续、免解方程组、非最优 | 路点多的简单连续运动 |
| 多目标点·关节 | 加速度平滑拼接 | 首末段四次、中间段三次 | 未知数 = 约束 = $4N-2$，线性方程组唯一解 | $C^2$ 连续、拼接无冲击（$N\geq 3$） | 平稳性要求高的多路点 |
| 多目标点·关节 | 抛物线过渡线性拼接 | 路点间直线 + 路点附近抛物线过渡 | 过渡段匀变速抛物线，直线段斜率即巡航速度（首末段按含端速度的补偿方程解出） | 计算最简、加速度跳变、平滑滑过路点 | 导引式路点回放 |
| 单目标点·笛卡尔 | 位姿 IK + 关节三次多项式 | 目标先 IK，关节空间三次 | 同三次多项式（起点取实时状态） | 实现最简单、计算量最小、末端路径不受控 | 只管到达不管走线 |
| 单目标点·笛卡尔 | 位置直线 | $\bm x_e(s)=\bm x_{e,0}+s(\bm x_{e,1}-\bm x_{e,0})$ | 三次时间律 $s(\tau)$（起点速率取实时切向投影） | 末端走直线、速度方向恒定、大小平滑（初速斜入时起点突变） | 插入、贴合、涂胶 |
| 单目标点·笛卡尔 | 姿态球面插值 | $\bm q(s)=\frac{\sin\!\bigl((1-s)\,\Omega\bigr)}{\sin\Omega}\,\bm q_0+\frac{\sin(s\,\Omega)}{\sin\Omega}\,\bm q_1$ | $\Omega=\arccos(\bm q_0\cdot\bm q_1)$，三次时间律（起终点速率取角速度的转轴投影） | 走最短大圆、角速度两端平滑衔接（垂直转轴的初角速度被舍弃） | 工具换向、姿态对正 |
| 多目标点·笛卡尔 | 位姿 IK + 速度启发式拼接 | 各路点先 IK 成关节序列再拼接 | 同速度启发式三次拼接（起点取实时状态；IK 无解路点剔除并跳过） | 关节速度连续、路径不受控 | 多路点、追求简单连续到达 |
| 多目标点·笛卡尔 | 位置折线 + 姿态球面插值 | 逐段直线 + 逐段 SLERP，路点与终点速度、角速度 0 | 首段起点衔接实时速度投影，其余零端速三次时间律 + 段间停-走 | 逐段走直线与最短大圆、停-走节奏 | 空间折线轮廓 |
| 多目标点·笛卡尔 | 位置圆弧 + 姿态球面插值 | $\bm x_e(s)=\bm c+\bm{R}(\hat{\bm n},\gamma s)\,\bm r_1$ | 目标三帧三点定圆（先直线过渡到第一点，起点速度衔接实时投影），圆心角分段求和；姿态直线段与圆弧段各一次 SLERP（起点衔接实时角速度投影，第一点与终点处为 0） | 末端走圆弧、姿态两段最短大圆 | 圆弧轮廓作业 |

> 💡 **选用顺序建议**：先问"末端路径形状有没有要求"——没有，直接走关节空间（第 2、3 节最稳妥；目标本身是位姿时，单点取 4.1、多点取 5.1）；有，再问"什么形状"——直线、圆弧、姿态各取对应方法，多点作业取折线或圆弧；最后问"平稳还是限速"——平稳取五次与加速度平滑拼接，限速取梯形族。

## 7 本章实践："心形"轨迹规划

前六节的方法与实现，最后落到一个有趣又完整的任务上：让机械臂末端在空中**画一颗心**。它用一条整体的参数曲线同时管住形状与节奏：先用直线过渡把末端送到心形起点（切入），再用循环采样逐圈画下去（跟踪），对应官方子类 `CartHeartTrajPlanner` 与演示脚本 `chapt5_heart_demo.py`。

### 7.1 简介与原理

心形轨迹由三件事构成：**参数曲线（Parametric Curve）**定形状，**位姿映射（Pose Mapping）**定空间摆放，**循环相位（Cyclic Phase）**定跟踪节奏。

形状由经典参数方程给出——相位 $\varphi$ 从 $0$ 转到 $2\pi$ 扫出整颗心：

$$
\left\{
\begin{aligned}
u &= 16\sin^3\varphi \\
v &= 13\cos\varphi-5\cos 2\varphi-2\cos 3\varphi-\cos 4\varphi
\end{aligned}
\right.
$$

$(u,v)$ 先放在与机械臂基座系平行的 **yz 平面**内（点为 $(0,u,v)$，心形正对 $\hat{\bm x}$ 方向）。原始曲线的坐标范围数值不整（横向半宽 16、纵向从 $-17$ 到约 11.9），直接使用会让"宽高"失去直观含义，故先归一化再缩放：

| 坐标 | 原始范围 | 归一化 |
|:---:|:---:|:---:|
| $u$ | $[-16,\ 16]$ | 线性归一到 $[-1,\ 1]$ |
| $v$ | $[-17,\ 11.9]$ | 线性归一到 $[-1,\ 1]$ |

归一化后分别乘宽度的一半与高度的一半，整颗心即缩放为指定的总宽度与总高度。

接着把平面心形摆到空间中期望的位置与朝向：先绕 $\hat{\bm x}$ 轴俯仰（上下倾斜）、再绕 $\hat{\bm z}$ 轴偏航（左右转向）、最后平移到中心 $\bm c$：

$$\bm x_e(\varphi)=\bm c+\bm{R}_Z(\alpha_{\mathrm{yaw}})\,\bm{R}_X(\beta_{\mathrm{pitch}})\begin{bmatrix}0\\u\\v\end{bmatrix}$$

俯仰角与偏航角都取零时，心形竖直立在中心 $\bm c$ 处、正对基座系 $\hat{\bm x}$ 方向。

节奏上，心形是闭合曲线，适合**周期性循环跟踪**——相位随时间均匀推进、按周期 $T$ 取小数部分循环：

$$\varphi(t)=2\pi\cdot\mathrm{frac}\!\left(\frac{t-t_0}{T}\right)$$

$t_0$ 为规划起始时刻，$\mathrm{frac}(\cdot)$ 取小数部分——每过 $T$ 秒回到心形起点，无缝进入下一圈。曲线首尾相接、相位连续推进，中途没有停顿，正好与第 5 节的"停-走"形成对照；不过速度在心形顶部凹点（每圈接缝处）与底部尖端会瞬时为零——这是参数曲线的固有性质，相位照常推进、不停留，与第 5 节策略表里"两段共享非零速度"的"连续"含义略有差异。

从参数方程到末端轨迹，完整的数据流为：

| 步骤 | 操作 | 得到 |
|:---:|:---:|:---:|
| 1 | 相位 $\varphi(t)$ 按周期循环推进 | 当前相位 |
| 2 | 代入参数方程得 $(u,v)$ | 平面心形点 |
| 3 | 归一化 + 按宽度高度缩放 | 标准尺寸心形点 |
| 4 | 俯仰、偏航旋转后平移到中心 | 基座系末端位置 $\bm x_e$ |
| 5 | 逐点 IK（[第三章](chapt3_ikine.md)） | 关节参考角 |

![图片占位：心形参数曲线与位姿映射示意（yz 平面、俯仰偏航、中心位置）]()

> 📌 **解耦思想的运用**：心形 = 几何路径 $\bm x_e(\varphi)$（第 4 节的 $\bm x_e(s)$ 换成参数 $\varphi$）+ 时间规律 $\varphi(t)$（匀相位推进）。形状由参数方程定、节奏由周期定——同一条心形换个周期就是另一档快慢，与第 4 节开篇的解耦框架完全一致。

> 💡 **轨迹特点**：末端路径为闭合心形，宽度、高度与摆放（中心、俯仰、偏航）均可配置；形状与节奏由参数方程直接给出，规划时无需求解方程组；相位匀速推进、逐圈无缝衔接，速度在顶部凹点与底部尖端瞬时为零。整颗心形须落在工作空间内并远离奇异位形。

### 7.2 规划器的实现与测试

遵循 1.4 节的规划器基类接口要求，本节实现核心库的官方子类 `CartHeartTrajPlanner`——参数曲线式笛卡尔规划器：把 7.1 节的归一化、缩放与映射固化在类内，循环相位随采样时刻自动推进：

| 环节 | 做法 | 备注 |
|:---:|:---:|:---:|
| 规划前 | 构造时读 config 的心形参数（中心、俯仰、偏航、宽、高、周期） | 归一化、缩放与映射条件 |
| 轨迹计算 | `plan` 记录起始时刻 $t_0$（周期 $T$ 已由 config 给出） | 相位基准 |
| 轨迹采样 | `sample` 按 $\varphi(t)$ 取曲线点、映射到空间位置并逐点 IK | 位置 + 关节角的轨迹帧 |

完整实现位于 `joyarm_code/joyarm_core/robotics/trajectory/traj_planner_cart_heart.py`，实现后同样在 `robotics/trajectory/__init__.py` 的注册表 `REGISTRY` 中登记 `"cart_heart_traj_planner": CartHeartTrajPlanner`（同 6.1 节）。

六个参数（中心、俯仰、偏航、宽、高、循环周期）不写死在代码里，经型号 config 的 `robotics:` 段传入构造函数：

```yaml
robotics:
  trajectory:
    # ……其余规划器逐行选配（此处省略）
    - name: cart_heart_traj_planner   # 心形规划器：六参数经 yaml 配置
      plan_hz: 10.0
      center: [0.40, 0.00, 0.30]      # 心形中心位置（m）
      pitch: 0.0                      # 上下俯仰角（绕 x 轴，rad）
      yaw: 0.0                        # 左右偏航角（绕 z 轴，rad）
      width: 0.20                     # 心形总宽度（m）
      height: 0.24                    # 心形总高度（m）
      period: 12.0                    # 循环周期（s）
```

**测试验证脚本**仍为 `joyarm_code/test/traj_test.py`，无需另写：`cart_heart_traj_planner` 一经注册，脚本遍历全部注册名时即自动把它纳入测试（按上述 yaml 选配过的成员用条目参数构造，未选配的用缺省值），通用契约与数学性质检查随全量一起执行，使用说明见脚本头部注释。

![图片占位：traj_test 运行截图（心形共一张图）（结论表与轨迹曲线）]()

### 7.3 演示与运行

演示脚本把心形的切入与跟踪串成一次完整的实机演示，流程为"先切换、再切入、后跟踪、最后可视化"：

| 步骤 | 操作 | 说明 |
|:---:|:---:|:---:|
| ① | 创建机械臂对象并切换激活规划器 | 切至 4.2 节直线 + 4.3 节姿态插值的规划器：`set_traj_solver("single_cart_line_slerp_traj_planner")` |
| ② | 用 4.2 节的位置直线过渡到心形起点 | 起点速率取实时速度的切向投影、末速为 0，停稳在心形起点再进入循环跟踪 |
| ③ | 切换到心形规划器循环跟踪 | `set_traj_solver("cart_heart_traj_planner")`；循环相位持续输出，逐圈画心 |
| ④ | 可视化末端轨迹与关节曲线 | 末端轨迹画心形 + 关节三要素随时间曲线 |

脚本顶部的可调常量如下（型号经命令行参数传入，不写死）：

| 常量 | 含义 | 单位 |
|:---:|:---:|:---:|
| `CENTER` | 心形中心位置 | m |
| `PITCH` | 上下俯仰角 | rad |
| `YAW` | 左右偏航角 | rad |
| `WIDTH` | 心形总宽度 | m |
| `HEIGHT` | 心形总高度 | m |
| `PERIOD` | 循环周期 | s |

这些常量不直接传给规划器：脚本在创建机械臂对象之前，先把它们覆写进型号 config 的 `cart_heart_traj_planner` 条目（效果等同手改 yaml，调参不必动配置文件），再按 6.1 节的选配机制生效。

运行时须指定型号，如：

```bash
uv run python chapt/chapt5/chapt5_heart_demo.py rebot_arm_b601_dm
```

对应脚本位于 `joyarm_code/chapt/chapt5/chapt5_heart_demo.py`，使用说明（新建环境、激活环境、安装依赖、切换目录、运行命令）见脚本头部注释。

![图片占位：chapt5_heart_demo 运行画面（末端心形轨迹 + 关节曲线）]()

> 💡 **工程习惯**：实际工程常"**复杂轨迹 + 简单过渡**"混合使用——用参数曲线等复杂规划保证作业段的路径形状，用直线、关节空间等简单规划做切入、切出的平滑衔接（本实践步骤 ② 就是这个套路），兼顾直观与稳妥。
