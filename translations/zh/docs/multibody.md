---
title: Multi-body astrodynamics
nav_order: 4.8
---

# 多体天体动力学

**多体态**工作空间研究了循环限制三体问题(CR3BP. 选择一个系统预设,初始状态,轨道传播横跨和集成器,然后点击**运行学习**. 结果分页显示轨迹,山地地区,Poincare区,轨道家庭以及研究记录. 选择 **帮助 QQ 教学 QQ 多体 (CR3BP) 研究...** 在应用程序中引导行走。

## 坐标和接口

国家使用单体相距和相距时间单位。 转换为物理单位时使用系统申报的天平. **框架: 符号**将轨迹显示器切换到惯性框架.

| 任务 | Python reference |
|---|---|
| 系统预设、单位和文物 | [Multi-body contract](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.multibody/) |
| 动量、雅各比常数和轨道传播 | [CR3BP](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.cr3bp/) |
| 偶数和惯性转换 | [Frames](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.frames/) |
| 均衡和允许区域 | [Lagrange points](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.lagrange/), [Hill regions](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.hill_regions/) |
| 定期家庭和稳定 | [Periodic orbits](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.periodic_orbits/), [stability](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.stability/) |
| 剖面分析 | [Poincare sections](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.poincare/) |

## 记录在案的资格

承诺的[E17 numerical qualification](benchmarks/e17_10_multibody_qualification.md)为已宣布的地球-月球系统通过**144 / 144出入口行**. 它对照分析结果,独立实施计算和缺陷标准,检查场、等离子体、轨道传播、帧、周期轨道和稳定性。

报告确定了将库本身进行比较的趋同检查、极不稳定的弧上松动的倒转范围,以及使用独立的周期轨道校正器取而代之的已公布轨道表。 其判决适用于记录的案件和大门。

The published-orbit-table comparison is R02-03:
`orbitopt.astro.external_cr3bp` compares the in-house periodic-orbit
correctors against seven pinned Earth–Moon entries from the NASA/JPL
Three-Body Periodic Orbits API (version 1.0, retrieved 2026-12-20;
L1/L2 halo north and south, L1/L2 Lyapunov, DRO), vendored with SHA-256
digests in `src/orbitopt/data/jpl_cr3bp_reference.json`. Each orbit is
judged on independent propagation with a separately written right-hand
side and on an in-house correction at the JPL mass ratio, against
tolerances frozen in `TOLERANCES`. The per-orbit report is
`benchmarks/results/r02-03-jpl-reference/report.json` (regenerate with
`benchmarks/bench_r02_03_external_cr3bp.py`).

The DRO bounds are R02-05: `orbitopt.astro.dro_bounds` re-judges
in-house DRO candidates independently of the machinery that produced
them, against criteria frozen in `DRO_BOUNDS` (independent closure and
Jacobi recomputation, half-period symmetry, the Moon-centred annulus
`0.18..0.85` DU with `|winding| = 1`). A candidate passes only when
every independent check holds *and* its period and Jacobi constant
match the pinned JPL DRO entry; a refuted check fails it, and
everything else — a DRO-shaped orbit with no external counterpart, a
different mass ratio, a missing reported Jacobi constant — stays
`inconclusive`, never a pass. The report is
`benchmarks/results/r02-05-dro-bounds/report.json` (regenerate with
`benchmarks/bench_r02_05_dro_bounds.py`).
