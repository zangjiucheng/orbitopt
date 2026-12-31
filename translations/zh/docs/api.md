---
title: API reference
nav_order: 6
permalink: /api/
description: Python modules, command-line options and data schemas.
---

# API reference

| 接口 | 参考文献 |
|---|---|
| Python | [Modules, classes, functions and methods](https://zangjiucheng.github.io/orbitopt/api/python/) |
| 命令行 | [Commands and options](https://zangjiucheng.github.io/orbitopt/api/cli/) |
| 数据 | [Mission, scene, report and Flight Lab schemas](https://zangjiucheng.github.io/orbitopt/api/schemas/) |
| 跨环境数据 | [Plan](https://zangjiucheng.github.io/orbitopt/api/schemas/crossenv-plan-1.0/)和[sealed exchange](https://zangjiucheng.github.io/orbitopt/api/schemas/crossenv-exchange-1.0/) |

参考材料来自来源和在建站时间的包装计划。 公共名称通过命名公约列入;列入并不意味着内部执行是一种稳定的相容承诺。 私名和继承的第三方方法被省略. 如果缺少源代码字符串,则引用会说出并链接到执行中.

[A project from start to finish](project.md)按顺序显示常见命令. [engineering notes](engineering-notes.md)解释数字假设.

## 任务和资格接口

| 任务 | Python reference |
|---|---|
| 装入计划、运行阶段并验证交换 | [Cross-environment API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.crossenv/) |
| CR3BP发射装置并检查轨道系统 | [Multi-body contract](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.multibody/), [CR3BP](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.cr3bp/), [periodic orbits](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.astro.periodic_orbits/) |
| 选择扰动和对比力 - 模型堆栈 | [Environment API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment/), [selection](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.selection/) |
| 计划、级别和重播 | [Rendezvous API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.rendezvous/), [relative dynamics](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.relative/), [multi-spacecraft mission](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.mission.multispacecraft/) |
| 模拟和重放闭路导 | [GNC API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.gnc/), [run contract](gnc-contract.md) |
| 描述、解决和核实优化问题 | [Optimization API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.optimization/), [agent API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.agent/) |
| 界定、运行和记录科学实验 | [Science API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.science/), [experiment contract](science/experiment-contract.md) |
| 构建共享分离并进行分级 | [Coupled branches](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.mission.coupled_branches/) |
| 计划并重放网格平方英寸 | [Boostback and replay callbacks](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.flightlab.recovery.boostback/), [grid-fin model and guidance](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.flightlab.recovery.grid_fins/) |
| 读取所记录的 助推器 燃烧并桥接有动力的中转缺口 | [Engine status](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.flightlab.engine_status/), [powered handoff](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.mission.powered_bridge/) |
| 开展指导性JSBSim/本土比较研究 | [Guided ascent](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.flightlab.sixdof.guided_ascent/) |
| 评价校正、共同风险和配对故障计数 | [Calibration](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.flightlab.recovery.calibration/), [joint risk](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.flightlab.recovery.joint_risk/), [failure analysis](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.flightlab.recovery.failure_driven/) |
| 构建记录链报告或属性 模型差异 | [Full-chain reference](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.verify.full_chain/), [discrepancy budget](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.verify.discrepancy_budget/) |

对于可执行的例子和再播放与新鲜的轨道传播的区别,从[computed mission workflow](computed-mission.md)起.
