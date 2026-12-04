---
title: Multi-body astrodynamics
nav_order: 15
---

# 多体天体动力学

**多体态**工作空间研究循环限制三体问题(CR3BP). 选择一个系统预设,初始状态,轨道传播横跨和集成器,然后点击**运行学习**. 结果标签显示轨迹,希尔地区,Poincare区段,轨道家庭以及研究记录.

## 坐标和接口

各国使用单体距离和时间单位。 在转换为物理单位时使用系统宣布的天平. **框架: 符号**将轨迹显示器切换到惯性框架.

| 任务 | Python 参考 |
|---|---|
| 系统预设、单元和文物 | [Multi-body contract](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.multibody/) |
| 动量、雅各比常数和轨道传播 | [CR3BP](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.cr3bp/) |
| 符号和惯性转换 | [Frames](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.frames/) |
| 平衡和允许区域 | [Lagrange points](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.lagrange/), [Hill regions](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.hill_regions/) |
| 定期家庭和稳定 | [Periodic orbits](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.periodic_orbits/), [stability](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.stability/) |
| 剖面分析 | [Poincare sections](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.poincare/) |

## 记录在案的资格

承诺的[E17 numerical qualification](benchmarks/e17_10_multibody_qualification.md)为宣布的地球-月球系统通过**144 / 144 门排**. 它对照分析结果、独立执行的计算和缺陷标准,检查场、等离子体、轨道传播、帧、周期轨道和稳定性。

报告确定了将库与自身进行比较的趋同检查、极不稳定弧上的松散反转界限,以及使用独立的周期轨道校正器取代已公布的轨道表。 其判决适用于记录的案件和大门。
