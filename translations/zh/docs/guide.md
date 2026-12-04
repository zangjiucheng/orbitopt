---
title: Mission Control
nav_order: 3
permalink: /guide.html
description: Use the 3D view, timeline and verification reports in Mission Control.
---

# 使用 Mission Control

Mission Control链接到3 D视图,时间表,图表和验证报告. [Install orbitopt](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#installation),然后运行`orbitopt`.

## 页 次

Mission Control在**页 次**打开,一个有三张牌的页面:

- **Mission Control:**直接打开任何内置任务,或输入
  **特派团**工作空间.
- **Flight Lab:**开放**运行**,**车辆**或**比较**.
- **优化工作室 :** 打开**优化**,**强壮**或优惠.

Home loads no 3D engine, so the window is ready in about a second. PyVista and
VTK load the first time you open a mission or a flight run; the badge at the
bottom right changes from **3D ENGINE · STANDBY** to **READY**. Optimize,
Robust, Vehicles and Compare never load them. Click the **ORBITOPT** mark in
the top bar, or press **Command/Ctrl+0**, to return to Home.

<figure> <img src="assets/mission-control-landing.png" alt="Mission Control's Home page with cards for Mission Control, Flight Lab and the Optimization Studio" /> </figure>

<figure>
<img src="assets/mission-control-starship-landing.png" alt="Mission Control showing a Starship landing scene and its timeline" />
<figcaption>Sentinel-2 cloudless 2024 by EOX IT Services GmbH, containing modified Copernicus Sentinel data 2024 (CC BY-NC-SA 4.0).</figcaption>
</figure>

## 安装和打开

从包装数据打开的内置场景. 标题栏提议,如果一个场景是用旧代码制作的,则重新计算;计算场景则被缓存. 以 *文件 QQ 打开场景文件...* 打开 JSON 场景,或使用 `orbitopt view <mission>` 进行单景查看.

## 窗户

- **工作空间栏 :**开关在**特派团**,**运行**,**车辆**之间,
  **比较**,**优化**,**强壮**,**环境**和**多体态**. 运行,车辆和比较是:
  [Flight Lab](flightlab.md)观点; 优化是
  [Optimization Studio](agent/studio.md). **ORBITOPT**标记返回家园.
- **背景列表 :** 选择任务,保存运行或编目车辆.
- **3 D视图 :**选择一个机构;使用**CENTER**来改变参考机构.
- **图:** 点击或拖动距离图以更改时间; 发射窗口
  图表显示有经过筛选的候选人。
- **探长:**在特派团,检查尸体,动作和选定的人员
  候选人。 运行使用**飞行**进行飞行数据. **验证**显示
  两个工作空间的检查和容忍度。
- **时间线 :**在任务中演奏,洗涤和放大.
- **地块上方有尸体:** 聚焦并跟随一个机构或站点没有
  更改督察标签 。 在 Runs 中,双击一个遥测图以扩展它;
  卷轴到缩放,右擦拭到平板 并徘徊在准确的值。

小组分享选定的机构和任务时间。 面包屑显示了当前的工作空间和选择. 使用顶栏面板按钮显示或隐藏上下文列表和检查器;`I`也切换检查器.

Press **Command/Ctrl+K** to search missions, runs, vehicles and workspaces.
**Command/Ctrl+1–8** selects the eight workspaces in order and
**Command/Ctrl+0** returns to Home;
**Command/Ctrl+B** toggles the context list and **Command/Ctrl+Shift+B** the
inspector. Vehicles and Compare hide the scene controls and inspector.
See [Vehicle view](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#vehicle-view) for profiles and flight overlays.

## 环境和多机构研究

打开**环境**比较两个力−模型堆在同一轨道上. 审查模型及其有效性限制,然后点击**运行比较**. 结果有**部队简介**,**差异**,**环境**和**验证**标签. 模型选择,出处和回放参见[Space environment](space-environment.md).

打开 **多体态**,选择一个系统预设和初始状态,然后点击 **运行学习**. 检查**轨迹**,**山区**,**保 保 护**,**轨道家族**和**学习**. 轨迹工具栏开关介于音节和惯性帧之间. 单位,接口和录制的资质,请参见[Multi-body astrodynamics](multibody.md).

## Moving around in 3D

| 控件 | 行动 |
|---|---|
| 左边的破烂 | 旋转 |
| 滚动或右擦拭 | 缩放 |
| Shift- Drag 或 中间拖曳 | 笔 |
| 单击天体 | 选择它 |
| 命令/点击第二个实体 | 测量距离 |
| 标签/ Shift+标签 | 下一个重点/前一个机构 |
| `T` / `M` / `R` | 轨迹/ 焦点/ 重置相机 |

*视图*菜单也提供固定镜头角度. 选择一个动作跳到并设定其燃烧。

## 时间和时间表

### 正在播放

`Space`演奏或暂停向前;`Shift+Space`演奏向后. 将 `Shift+Left/Right` 用于上一个或下一个事件, 并 `Home` 重新启动 。

### 赛道

| 控件 | 行动 |
|---|---|
| 在轨道上滚动/ 右擦拭 | 缩放光标/ 泛 |
| 拖动概览括号 | 打开可见间隔 |
| 单击或拖动标尺 | 移动时间; 拖曳暂停播放 |
| 拖动播放头 | 不跳不跳的摇摆 |
| 移动拖车 | 细十倍 |
| 单击/ 双击事件或阶段 | 跳动/ 放大到它 |
| `=` / `-` / `0` | 缩小/缩小/适合任务 |
| 左边/ 右边 | 步骤 1% 可见间隔; `Alt`步骤 0.1% |

### 到一个时候

点击 MET读出或按 `G`. 输入 `T+22:32:34` , `6m35s` 或 `1d 02:00:00` ; 使用 `+30s` 进行相对跳跃, 或用日历 历元 输入 UTC 日期 。 一个赤裸的号码使用时间轴的单位. 无效的输入以红色概括 。

## 时间曲速

梯形选择一个速率,从0.1×到10,000,000×;1×是实时的. 使用`,`和`.`在关卡间继位,`[`和`]`微调,`/`返回1×. 时钟可以自动缓冲近事件。

## 看飞机

### 飞行数据标签

Press `L` to toggle labels. **H** is height above the ellipsoid, or **R** is
distance from the scene center. **V** is inertial speed; **surf** is speed
relative to the rotating ground below 120 km. Labels also show cumulative Δv
and the current burn.

### 检查员

选择一个机构,策略或候选人来查看其细节. 点击策略跳转到它的时间 。 验证标签列出了模型的假设,剩余和耐受性.

### 图表

距离图跟随播放头;点击或拖动任务时间. 发射窗口图显示受支助飞行任务的候选人。

## 地球图像

*查看高分辨率地球图像*使流纹的哨兵-2瓷砖靠近地球. 它们是在macOS上的`~/Library/Caches/orbitopt/tiles`或Linux上的`~/.cache/orbitopt/tiles`的缓存. 设定 `ORBITOPT_TILE_CACHE` 以更改缓存位置或 `ORBITOPT_EARTH_TILES=off` 以禁用下载 。

{: . 注释}
> -2无云 2024 by EOX IT 服务GmbH 包含修改
> 哥白尼哨兵数据2024并持有执照.
> [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
> 非商业用途。 显示瓷砖时显示归属 。

## 候选人和验证

对于优化后的飞行任务,选择轨迹检查其筛选弧和验证. 徽章读作**VERIFIED**,**VERIFY FAILED**或**未检查**. GOES打开不受限制;使用其验证标签运行tudatpy复飞. 验证以模型和宽容为条件.

验证标签中的每张支票标注为数值一致性,模型一致性或历史数据验证;没有支票的一类证据读作**未检查**,从未通过. 见[verification](verification.md).

Starship Flight 15报告包括独立复飞,恢复散射,载荷和时间检查. 假设的10%升降率失败. 假设和预测与历史比较的区别见[mission examples](examples.md).

## 发射任务

Flight Lab运行也可以作为任务在主视图中打开,一个从垫到轨道的连续时间线:用它导出. `orbitopt flight to-scene
run/ -o scene.json`,或运行 `flight-lab` 或 `two-stage-leo` 配置 `orbitopt run` ,然后用 *文件 QQ 打开场景文件...* 打开现场.

- **阶段行**牌 整个任务: 在垫,助推,中转,
  末级燃烧,然后停车轨道和轨道传播(双体显示)
  coast after engine cutoff, labelled as display data, not verification).
- 每个**阶段交接**都有判决. 国家与大众分离时
  各个阶段之间必须是连续的;在引擎截断时,插入是
  对照目标轨道检查 。 判决出现在事件记录中
  验证标签中的**MISSION HANDOFFS**部分。
- 分离叉增加了**高级**和**第一阶段**的时间轨.
  宣布的回收阶段用飞行器取代助推器碎片弧
  返回时。 [full-mission gate](https://github.com/zangjiucheng/orbitopt/blob/main/docs/verification.md#full-mission-verification-gate-e2-03-task-256)
  列表插入,轨道传播和达阵判决分别进行.

大门见[Flight Lab](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#mission-pipeline).

## 你的任务

```bash
orbitopt validate my_mission.yaml
orbitopt run my_mission.yaml
orbitopt view my_mission.yaml
```

见[mission configs](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#mission-configs). 在编辑代码后,使用标题栏**重新装入**按钮或Command/Ctrl+R重新启动计算工人,并重算当前的任务.

## 键盘快捷键

按 `F1` 在应用程序中进行完整引用. 除了上述控制外,`I`还切换督察和指挥/Ctrl+QX退出.

## 解决问题

- **任务需要几分钟时间:** 一个自定义或重编的场景是
  计算;随后的负载可以使用缓存.
- **无卫星图像 :** 检查视图设置,网络连接和
  `ORBITOPT_EARTH_TILES`;瓷砖只在地球附近出现.
- **黑色 3 截图中的 D 区域 :**使用`scripts/capture_screenshots.py`,
  用于捕捉和复合 OpenGL 视图。
- 关于其他问题,[open an issue](https://github.com/zangjiucheng/orbitopt/issues)
  与使命和步骤复制。
