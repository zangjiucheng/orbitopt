---
title: Overview
nav_order: 1
permalink: /docs/
description: Guides, mission examples and engineering references for orbitopt.
---

# 轨道选择文档

搜索轨迹,模拟从垫到轨道的发射,验证结果并在Mission Control进行探索.

| 从这里开始 | |
|---|---|
| [Quickstart](quickstart.md) | 安装轨道控制器并运行任务 。 |
| [Mission Control](guide.md) | 导航浏览器,时间表和验证报告. |
| [Flight Lab](flightlab.md) | 模拟上升段及回收,对照飞行数据对车辆定义进行比较和检查. |
| [Computed missions](computed-mission.md) | 重放RTLS参考,选择正确的证据检查. |
| [Verification](verification.md) | 报告、各类证据、基准和趋同研究。 |
| [Rendezvous](rendezvous.md) | 两便士重播 验证和闭路GNC研究. |
| [Optimization](optimization/index.md) | 优化IR,它的解子和验证守护. |
| [LLM-assisted optimization](agent/index.md) | 将一个语句编译成一个问题,在经过核实的循环中解决,重放运行. |
| [Scientific experimentation](science/index.md) | 设计实验 比较替身预测 重播Mission Control记录病例. |
| [Missions and examples](missions.md) | 探索建模任务,验证和源数据. |
| [API reference](api.md) | 查查Python接口,命令和计划. |
| [Engineering](engineering.md) | 审查执行情况说明、基准和测试。 |

[repository](https://github.com/zangjiucheng/orbitopt)包含源,计和例.

关于回收结果及其证据限度,见[RTLS study index](https://github.com/zangjiucheng/orbitopt/blob/main/docs/computed-mission.md#e11-aerodynamic-rtls-closure)。
