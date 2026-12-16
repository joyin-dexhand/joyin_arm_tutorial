# 项目说明（Agent 项目记忆）

本仓库是 **JoyArm 机械臂教程的文档站点源码**：用 MkDocs + Material for MkDocs 主题，把"使用 / 基础 / 进阶 / 应用"四篇教程编译成静态网站，经 GitHub Pages 发布。正文（`docs/*.md`）为教程核心产出；`joyarm_code/` 为配套代码（可复用核心库 + 章节演示脚本 + 快速上手例程）。

> ⚠️ **两类内容**：`docs/` 下是面向读者的教程正文（会渲染上网）；`AGENTS.md` 等内部文档不进站点。
> **文档层级**（自上而下只概述 + 链接，不重复展开）：根 `AGENTS.md`（教程站点）→ [`joyarm_code/AGENTS.md`](./joyarm_code/AGENTS.md)（代码库，agent/开发者向）→ [`joyarm_code/README.md`](./joyarm_code/README.md)（使用者向）。子库 AGENTS 依赖其 README 并在其上**补充**维护信息，不重复；README 给人看、AGENTS 给 agent 看。
> **职责分离**：本文件只维护**教程站点**部分；代码库 `joyarm_code/` 的架构、命名约定、API 与维护规则由子库自含的 [`joyarm_code/AGENTS.md`](./joyarm_code/AGENTS.md) 负责，代码库用户向介绍见 [`joyarm_code/README.md`](./joyarm_code/README.md)。本文件提及代码库时只**概述 + 链接**，不展开细节。

## 跨会话项目记忆

项目事实与长期约束以仓库文件为准，不依赖某个 Codex 账号或历史对话：

- 本文件与 [`joyarm_code/AGENTS.md`](./joyarm_code/AGENTS.md)：长期规则、架构约束和维护边界；
- Git 历史与当前工作树：代码和文档的实际状态，优先级高于聊天摘要。

开始新任务或更换账号后，先读取以上文件和 `git status`；发现记录与仓库事实冲突时，以可验证的当前文件为准，并同步修正记录。

## 仓库结构

```
joyin_arm_tutorial/
├── docs/                 # ★ 教程正文源（MkDocs 文档根）——核心产出
│   ├── index.md          #   站点首页
│   ├── *.md              #   各章正文（命名规则见下）
│   ├── images/           #   章内配图（按正文文件同名子目录，如 images/chapt1_intro/）
│   ├── stylesheets/      #   extra.css（表格居中等）、mermaid.css
│   └── javascripts/      #   image-viewer.js、mathjax.js
├── joyarm_code/          # ★ 配套代码库（用户向见其 README.md；架构/约定/维护规则见其 AGENTS.md）
├── mkdocs.yml            # ★ 站点配置（主题、扩展、nav 目录树）
├── .github/workflows/    # deploy.yml：推 main 自动构建发布到 gh-pages
├── AGENTS.md             # 本文件：教程站点部分的项目记忆
└── site/                 # 构建产物（gitignore，勿提交、勿手改）
```

带 `★` 的为日常维护最常接触的目录/文件。

### 四篇各章教程与文件命名

教程按"先用起来 → 基础原理 → 进阶 → 应用"的顺序组织。**使用篇与无章号页面用主题式命名，其余各章用 `chapt<全局章号>_<主题>.md`**（全局章号 = 侧边栏"第N章"，跨篇连续累加）：

| 篇 | 文件命名 | 章范围 | 定位 |
|:---:|:---:|:---:|:---:|
| **使用篇** | 主题式：`quick_start` / `joyarm_code` / `motor` / `arm` / `end` | 无章号 | 面向"想立刻用起来"，无需理论，按操作让机械臂动起来；`joyarm_code` 为代码库导览（特点、结构、用法、全部 API 清单） |
| **基础篇** | `chapt1~6_<主题>.md`，末尾另有 `basics_pick_and_place.md` | 第 1~6 章 | 机器人学必备知识（位姿、运动学、轨迹、控制）；末尾的无章号综合实践章以抓取放置任务串起第二至六章 |
| **进阶篇** | `chapt7~10_<主题>.md` | 第 7~10 章 | 构型设计/动力学/力控制/ROS2 等专业进阶 |
| **应用篇** | `chapt11~15_<主题>.md` | 第 11~15 章 | 状态监测、示教遥操作、用户接口、末端执行器、综合项目 |

- 例：`chapt2_fkine.md` = 第二章 空间位姿与位置正运动学。完整映射见 `mkdocs.yml` 的 `nav` 段；无章号页面共两个：使用篇的 `joyarm_code.md`（程序代码库，排在"快速上手"之后）和基础篇的 `basics_pick_and_place.md`（综合实践章，排在第六章之后、基础篇末尾）。
- 跨章引用一律用相对链接（如 `[第三章](chapt3_ikine.md)`），勿用绝对路径。

## 构建与部署

- **本地预览**：`python3 -m mkdocs serve`（默认 `http://127.0.0.1:8000`），改 `docs/` 或 `mkdocs.yml` 自动刷新。
- **自动部署**：`.github/workflows/deploy.yml` 监听 `main` 分支 push → `mkdocs gh-deploy --force` → 构建产物推 `gh-pages` 分支 → GitHub Pages。
- **线上地址**：https://joyin-dexhand.github.io/joyin_arm_tutorial/
- `site/` 为构建产物（已 `.gitignore`），**不要提交、不要手改**。

## `docs/chapt*.md`写作规范

### 表格

- **所有表格的单元格默认居中**（水平 + 垂直）
- Markdown 表格统一用 `:---:` 对齐符（每列都写）
- 新建/修改表格时无需再向用户确认是否居中，默认居中

### 标题编号

- H1（章标题）：使用篇与无章号页面不加序号，其余篇格式为“第N章”，N为汉字，如:`第一章`
- H2：阿拉伯数字 `1, 2, 3`（每章内从 1 重新编号）
- H3：`父H2.序号`，如 `2.1`
- H4+：依次类推 `2.1.1`
- `mkdocs.yml` 侧边栏的章序号用中文数字（第一章、第二章…），使用篇与无章号页面无章号

### 文档风格

- 教程文档务必遵循**结构化、清晰化、表达简洁、指代无歧义、总分结构**的原则，**避免语句啰嗦和指代歧义**
- 教程内容与代码、文档均要求**结构化有条理**，**不允许思维跳跃**，需对**新手友好**
- 面向教程受众时统一称“读者”；操作步骤优先省略称呼，直接说明动作。除专业术语外，不用“学生”“学习者”或“用户”泛指读者
- 每章（对应一个独立 md 文件）不设"本章小结"，用**概要**总结全章（类似论文摘要）：概要不设标题等级，直接紧随章标题后（第二行），用 `> 📌 **概述**：……` 引用块形式；正文按 H2 → H3 → H4 展开，最后一节通常为"本章实践"（对应程序脚本位于 `joyarm_code/chapt/` ）
- 站点首页 `index.md` 豁免"概要块 + H2 编号"规范（非教程章）
- 第一章（机器人与机械臂初识）无"本章实践"节，属允许的特例
- 基础篇综合实践章（`basics_pick_and_place.md`）按「任务分析 → 程序实现思路与步骤 → 代码实现与执行 → 结果评估」四段组织：原理讲解跟着对应步骤的代码走，运行方法在第三节，不另设"本章实践"节
- **任务收尾自动精简**：每次任务结束前，对本次改动的教程正文自动做一轮精简、去除啰嗦与废话（保持面向初学者的结构化可读性），无需用户另行指示；代码与注释的对应硬性规则见 [`joyarm_code/AGENTS.md`](./joyarm_code/AGENTS.md) §0 约束14

### 配图

- 配图目录与正文文件同名：`docs/images/<正文文件名>/`
- 图片文件名用小写英文蛇形命名

### 教程各章对应的脚本文件

- 各章脚本按章存放于嵌套目录 `joyarm_code/chapt/chapt<N>/<章序_功能>.py`（如 `joyarm_code/chapt/chapt2/chapt2_T_demo.py`）；无章号页面的脚本以页面文件名为目录名和文件名前缀（如 `joyarm_code/chapt/basics_pick_and_place/basics_pick_and_place.py`）；脚本自包含，用到的辅助函数直接写在各自脚本里，不设跨章共用模块；仅作一次性教学示例，**优先调用**核心库 `joyarm_code/joyarm_core/` 的功能，单向依赖（`chapt` 依赖 `joyarm_core`）。
- 脚本文件头部前几行必须添加使用说明段落注释：功能概要，以及新建/激活环境、安装 Python 与依赖、切换目录、运行脚本等步骤。
- 环境与运行步骤按步骤分块（一步一行标题加命令行），相邻步骤之间空一行。
- 代码规范（命名 / 注释 / 结构）与代码库维护规则见 [`joyarm_code/AGENTS.md`](./joyarm_code/AGENTS.md)，本文件不展开。

## 常见陷阱（需避免的情况）

- ❌ 在本文件详细展开代码库内容 → ✅ 只概述并链接 [`joyarm_code/AGENTS.md`](./joyarm_code/AGENTS.md)。
- ❌ 在 `docs/` 写"本章小结" → ✅ 改为章标题第二行的概要块，每章、每节均遵循“总-分”的文章结构。
- ❌ 手改或提交 `site/` → ✅ 它是构建产物，忽略并 `gitignore`。
- ❌ 跨章链接用绝对路径 → ✅ 用相对链接。
- ❌ 章号写成阿拉伯数字"第2章" → ✅ H1 与 nav 均用汉字，如："第二章"。
