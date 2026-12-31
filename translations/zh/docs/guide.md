---
title: Mission Control
nav_order: 3
permalink: /guide.html
description: The pages, controls and shortcuts of the desktop app.
---

# 使用 Mission Control

Mission Control是桌面应用程序. 本页面描述其页面和控件. 为了了解真正的任务过程,请读作[A project from start to finish](project.md).

[Install orbitopt](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#installation),然后在目录中运行 `orbitopt`,在您想要结果的地方运行.

## 研究,主页

该应用程序在**研究**开启. 选择 **帮助"教导" 第一次去火星...**为 [guided example](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#first-tour-in-the-app), 或从 **帮助教学** 中选择其它的走过. 每个教程检查当前页面上的真实控制,而不开始工作,也不改变关闭时的条目. 在左边的树上选择一个项目,以查看其右边的细节。

<figure> <a href="assets/research-route.png"><img src="assets/research-route.png" alt="Earth to Mars after eight searches, with the independent flight check and planet position check below the route" /></a> </figure>

| 树的一部分 | 它所持有的 |
|---|---|
| **Resources** | 火箭、发射场和随轨道而来的任务。 |
| **Missions** | 你的出行和发射进入轨道。 一场破解的巡回演唱会走进它的台阶. |
| **Method runs** | 运行的[improve the search method](improve-method.md). |
| **Output** | 飞行,优化,坚固的对子和研究,每类一个文件夹. |

节点旁的文字是其结果或状态. 在树上方的过滤器中键入名称、步骤或状态。 按 Esc 来清除它并恢复以前的折叠.

### 看发生了什么

The line at the bottom of the page shows the newest message and the work under way.
Click **Messages** to see them all, the newest first. Routes, launches, ascents,
reliability, arrivals and method runs report here when they start, finish or stop, and
a problem says why. An action that could not be done stays in the list too.

单击信件进入其工作或步骤。 在您打开应用程序后,该列表还包含了最后一天在关闭时发生的事情. 来自其他网页的工作,如飞行和研究,未列入清单。

### 从任何一页中查找任务

在上行点击 **任务** 查看运行中的工作,然后是中断的任务,检查失败并保存结果 。 工作运行时,按钮显示计数. 按名称、状态、类型或文件夹过滤。 试试`finished tour`. 使用QQ和QQ选择一行并 Enter 打开,或双击. Esc关闭名单.

[![Tasks showing the finished method demo and the direct Mars tour](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/research-tasks.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/research-tasks.png)

运行优化,环境和多机构工作在其工作空间中打开。 在 Research 中保存了打开的记录 。 使用记录上的按钮打开原始的工作空间. 如果结果缺失, 请检查 **文件夹QQ 再次显示所有文件夹** 。

### 开始新的事情

点击 **新设** 并选择其中之一. 每个都打开一个表单,在按下其按钮前没有开始.

| 条目 | 它会做什么 |
|---|---|
| **Solve a tour** | Finds a route between planets. It takes minutes and asks no model. |
| **Launch to orbit** | Flies a rocket [into an Earth orbit](https://github.com/zangjiucheng/orbitopt/blob/main/docs/mission-configs.md#launch-into-an-earth-orbit). It takes minutes and asks no model. |
| **Improve the method** | 运行 [search for a better method](improve-method.md). 它需要几个小时,并可能使用模型. |
| **Set up by chat** | Writes any of the three with you, [in a chat](https://github.com/zangjiucheng/orbitopt/blob/main/docs/guide.md#set-up-work-by-chat). |

您也可以从资源开始 。 选择火箭或发射场,并点击**发射到轨道上...**. 表格随填表而打开。

### 通过聊天设置工作

**新建时间 通过聊天设置** 显示新任务为脚本, **通过聊天更改** 以某种形式与所持形式相同.

<figure>
  <a href="assets/research-chat.png"><img src="assets/research-chat.png" alt="A proposed Earth to Mars script with the changed lines marked beside the chat."></a>
  <figcaption>A scripted example reply. Check the proposed dates and effort before reviewing the form.</figcaption>
</figure>

1. Say what you want, for example "Improve the method with 100 programs in at most 6
   时间"或"用2031发射去木星的路线".
2. 模型回答并更改了剧本. 所变行被标. 聊天列表
   数字和日期 你没有给出, 所以检查这些。
   在脚本下,页会警告当一个方法运行的盖子太低时
   程序。
3. 点击 **审查并开始**. 剧本进入了任务的形式. 表格显示
   盖子,它的按钮开始工作。

聊天不能启动任何东西。 使用 模型 的方法运行,仍然在开始前询问您.

点击 **连接...**选择与 [Optimize](agent/studio.md)共享的 模型. 在你保留选择之前 研究会使用[environment variables](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/providers.md#configuration-from-the-environment) 应用 **离线模拟** 禁用实时研究聊天 。 每条活口信都会花出一些符号. 它发送脚本,聊天, 以及名称,分数和状态 你最新的五个任务和方法运行。 没有模型,您仍然可以手工编辑剧本.

一个脚本有一个任务:`method`,`tour`或`orbit`.

```yaml
script: orbitopt.research/1

method:
  suite: gravity-assist
  programs: 100
  runs: 10
  seed: 0
  max_evaluations: 45000000
  max_minutes: 360
  model:
    max_calls: 80
    max_tokens: 500000
```

`model: null` asks no model and costs nothing. A run without a `name` gets one from the
suite and the time. Use **Save as…** or **Save changes…** to write the YAML file.
**Review and start** alone does not save it. When replacing an edited script or
closing the app, choose **Save**, **Discard** or **Cancel**. Cancel keeps your draft.

打开不同的任务或文件,或更改连接,可以清除聊天和任何未发送的消息. 回到同一个任务 保持对话。

### 任务工作

已解决的巡演在树上有六步:**路线**,**发射**,**上升段**,**3 D视图**,**可靠性**和**抵达**. 选择一个步骤来查看结果或计算结果。 **3 D视图**出演任务,**回到任务卡**从那里返回. **改变问题**将问题复制入表格.

发射到轨道显示搜索有多远,然后检查飞行. **Watch in 3D**播放,而**换一下**将发射复制到形式.

一个方法运行显示最佳程序的得分对第一个,到目前为止的成本,以及程序本身.

### 查看输出

选择一个飞行并点击 **在 3 D 打开** 重放它与它的遥测, 或者 **比较...** 把它放在另一个边上. 其他输出有一个按钮,在制作它的页面上打开.

### 选择文件夹

树覆盖了 `./runs`, `~/orbitopt`以及您在其他页面选择的文件夹. **文件夹**有**添加文件夹...**,它也保留在下个开始,而**只显示一个文件夹...**. 新工作保存在按钮下的文件夹中 。 `orbitopt runs`在终端中打印出相同的列表.

## 高级页面

**高级**菜单有特殊题材的页面:

| 页次 | 用它来 |
|---|---|
| **Missions** | 在3 D播放内置任务和你自己的场景. |
| **Optimize** | 从描述中解出一个 [mathematical problem](agent/studio.md). 其**不确定性**节点加上了[uncertain parameters](https://github.com/zangjiucheng/orbitopt/blob/main/docs/optimization/uncertainty.md#solve-with-uncertainty-in-optimize). |
| **Environment** | 在一个轨道上比较两个[force models](space-environment.md). |
| **Multi-body** | 研究[three-body orbits](multibody.md). |

**Command/Ctrl+1**到**Command/Ctrl+4**按菜单顺序打开这些页面. **Command/Ctrl+0**回作研究. **指挥/Ctrl+K**搜索任务,任务,飞行,车辆,页面,教程和偏好. `tutorial` 类型列出每一次交互行走 。

## 申请辅导

所有交互式的教程都生活在 **帮助教学** 和命令调色板(**指挥/Ctrl+K**,类型为 `tutorial`)下. 他们运行在直播界面上,对照真实的控制来验证每个步骤,从不提交计算任务,也不为您花费模型符号.

| 教学 | 封面 |
|---|---|
| **First Tour to Mars** | 直通地球至火星航道搜索,发射窗口,快手和航道检查. |
| **3D View, Timeline & Camera** | 选择身体,跟踪和相机预设,时间表洗涤,去时间和时间扭曲. |
| **Launch, Ascent & Arrival** | 比较发射场和火箭,飞行上升段,可靠性储备和目标到来. |
| **Optimize from Plain Language** | 捆绑下线实例,编译为数学 IR,编辑出问题,四个验证状态并重放. |
| **Chat & Model Configuration** | 研究YAML脚本,共享首选Q›Connection,模型预算并审查和启动. |
| **Environment Comparison** | 两种力-模型堆栈,空间-天气假想,RIC相差并比特重放. |
| **Multi-body (CR3BP) Studies** | 系统预设,犬形相声状态,即时相声/惯性相框切换和轨道相声家族. |

## 3 D窗口

代表团和航班共享这个窗口。

<figure>
<img src="assets/mission-control-starship-landing.png" alt="Mission Control showing a Starship landing scene and its timeline" />
<figcaption>Sentinel-2 cloudless 2024 by EOX IT Services GmbH, containing modified Copernicus Sentinel data 2024 (CC BY-NC-SA 4.0).</figcaption>
</figure>

- **左边的列表 :**选择任务或飞行. **指挥/Ctrl+B**隐藏.
- **3 D视图 :**点击正文选择. **CENTER**改变留在体内的身体
  中间
- **右边的督察:**的身体,动作和被选中的候选人. 为了飞行,
  **飞行**有飞行数据. **验证**列出支票及其限额.
  `I`或**指挥/Ctrl+Shift+B**隐藏巡视员.
- **尸体剥去:**跟随一具尸体而不更换巡视员.
- **图:** 点击或拖动更改时间. 对于飞行,双击一个图
  扩大它。
- **时间线 :**出演任务并穿过.

所有部分同时显示同体. 要打开场景文件,请使用 *文件 QQ 打开场景文件...*或 `orbitopt view`. 如果一个场景是用更古老的代码制作的,标题栏提议再次计算.

## 环境和多机构研究

打开**环境**来比较同轨的两个力-模型堆. 审查模型及其有效性限制,再点击**运行比较**. 结果有**部队简介**,**差异**,**环境**和**验证**等标签. 模型的选取,出处和回放参见[Space environment](space-environment.md).

Open **Multi-body**, select a system preset and initial state, then click
**Run study**. Inspect **Trajectory**, **Hill region**, **Poincare**, **Orbit
family** and **Study**. The trajectory toolbar switches between synodic and
inertial frames. See [Multi-body astrodynamics](multibody.md) for units,
interfaces and the recorded qualification.

## Moving around in 3D

| 控制权 | 行动 |
|---|---|
| 左边的破烂 | 旋转 |
| 滚动或右擦拭 | 缩放 |
| Shift- Drag 或 中间 Drag | 泛语 |
| 单击正文 | 选择它 |
| 命令/点击第二个正文 | 测量距离 |
| 标签/ Shift+标签 | 下一个重点/前一个机构 |
| `T` / `M` / `R` | 轨迹/ 焦点/ 重置相机 |

*视图*菜单也提供固定相机角度. 选择动作跳到并设定其燃烧范围 。

## 时间和时间表

### 正在播放

`Space`出场或向前暂停;`Shift+Space`出场后退. 上个或下个事件使用 `Shift+Left/Right`, `Home` 重新启动 。

### 赛道

| 控制权 | 行动 |
|---|---|
| 在轨道上滚动/ 右擦拭 | 缩放光标/平板 |
| 拖动概览括号 | 打开可见间隔 |
| 单击或拖动标尺 | 移动时间; 拖动暂停播放 |
| 拖动播放头 | 轻轻地跳下去 |
| 移动垃圾 | 细十倍 |
| 单击/ 双击一个事件或阶段 | 跳出/ 缩放到它 |
| `=` / `-` / `0` | 缩小/缩小/适合任务 |
| 左边/ 右边 | 步骤 1% 可见间隔; `Alt`步骤 0.1% |

### 要去一个时间

点击 MET读出或按 `G`. 输入 `T+22:32:34` 、 `6m35s` 或 `1d 02:00:00` ; 使用 `+30s` 进行相对跳跃, 或用日历 历元 输入 UTC 任务日期 。 一个赤裸的号码使用时间轴的单位. 无效的输入以红色概括 。

## 时间曲速

The ladder selects a rate from 0.1× to 10,000,000×; 1× is real time.
Use `,` and `.` to step between levels, `[` and `]` to fine-tune, and `/`
to return to 1×. The clock enables auto-slow near events.

## 看飞机

### 飞行数据标签

按 `L` 切换标签. **H**为椭圆形上方高地,而**区域**为相距场景中心. **五、结 论**为惯性速度; **冲浪**是相对于120克以下自转地的速度. 标签还显示累积QQv和当前燃烧.

### 检查员

选择一个机构,策略或候选人来查看其细节. 点击策略跳到它的时间 。 验证标签列出了模型的假设,剩余和可容忍性.

### 图表

距离图跟随播放头;点击或拖动任务时间. 发射窗口图显示受支助飞行任务的候选人。

## 地球图像

*查看高地图*能使相近地上流的哨兵-2瓦. 它们在macOS上的`~/Library/Caches/orbitopt/tiles`或Linux上的`~/.cache/orbitopt/tiles`下被缓存. 设定 `ORBITOPT_TILE_CACHE` 以更改缓存位置或 `ORBITOPT_EARTH_TILES=off` 以禁用下载 。

{:.注}[注]
> Sentinel-2 cloudless 2024 by EOX IT Services GmbH contains modified
> 哥白尼哨兵数据2024并持有执照.
> [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
> 非商业用途。 显示牌时显示归属 。

## 候选人和验证

对于优化的飞行任务,选择轨迹检查其筛选弧和验证. 徽章为**VERIFIED**,**VERIFY FAILED**或**未检查**. GOES打开不受限制;用其验证标签来运行tudatpy再飞. 验证以模型和宽容为条件.

验证标签中的每张支票被标为数值一致性,模型一致性或历史数据验证;没有支票的一类证据读作**未检查**,从未通过. 见[verification](verification.md).

Starship Flight 15报告包括独立的再飞行,恢复散射,负载和时间检查. 假设的10%升降率失败了. 假设和预测与历史比较的区别见[mission examples](examples.md).

## 发射任务

Flight Lab跑也可以作为任务在主视图中打开,一个从平板到轨道的连续时间线:用它导出. `orbitopt flight to-scene
run/ -o scene.json`,或者运行 `flight-lab` 或 `two-stage-leo` 配置 `orbitopt run` ,然后用 *文件 QQ 打开场景文件...* 打开现场.

- **相位行**为整个任务打砖: 在垫地上,助推,起跑,
  后为停放轨道和轨道传播(双体显示器)
  引擎断接后的海岸,标记为显示数据,而不是验证.
- 每个**阶段交接**都有判决. 在分离状态和质地时
  各个阶段之间必须是连续的;在引擎断接时,插入是
  在目标轨道上检查 。 判决出现在事件说明中
  在时间线和验证标签中的**MISSION HANDOFFS**部分.
- 一个分叉增加了**高级**和**第一阶段**时间道.
  申报的回收阶段用所飞行的助推器碎片弧取而代之
  返回时。 [full-mission gate](https://github.com/zangjiucheng/orbitopt/blob/main/docs/verification.md#full-mission-verification-gate-e2-03-task-256)
  列表插入,轨道传播 和分别达阵判决.

大门见[Flight Lab](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#mission-pipeline).

## 你们自己的任务

```bash
orbitopt validate my_mission.yaml
orbitopt run my_mission.yaml
orbitopt view my_mission.yaml
```

见[mission configs](https://github.com/zangjiucheng/orbitopt/blob/main/docs/mission-configs.md#mission-configs). 在编辑代码后,使用标题栏**重新装入**按钮或Command/Ctrl+R重新启动计算工人并重算当前的任务.

## 键盘快捷键

按 `F1` 在应用程序中进行完整引用. 除了上述控制外,`I`还切换了督察和指挥/Ctrl+QX.

## 解决问题

- **任务需要几分钟时间:** 一个自定义或重编的场景是
  已计算;随后的负载可以使用缓存.
- **无卫星图像 :**检查视图设置,网络连接和
  `ORBITOPT_EARTH_TILES`;瓷砖只出现在地球附近.
- **黑色 3 截图中的 D 区域 :**用`scripts/capture_screenshots.py`,
  它能捕捉和复合 OpenGL 视图。
- 关于其他问题,[open an issue](https://github.com/zangjiucheng/orbitopt/issues)
  与使命和步骤复制。
