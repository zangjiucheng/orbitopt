---
title: Space environment
nav_order: 4.9
---

# 空间环境

**环境**工作空间比较一轨道上的两个力-模型堆. 选择 模型,检查它们的可适用性和出处,并点击 **运行比较**. 结果显示力量剖面图、轨迹差异、环境条件和验证。 选择 **帮助 。 。** 在应用程序中引导行走。

## 空间-天气假设情景

每个堆栈选择 **安静**, **温和**或 **风暴**来比较活动条件. 绕过情景选择器检查其指数值. 以天气为主的拖曳模型收到情景下的F10. 7,指F10. 7,Ap和Kp指数在每个样本中. 指数大气利用了情景的密度和相距系数. 每个模型使用其中的一种机制.

**验证**标签显示每个堆栈所保存的空间-天气指数 。 使用 [`env-comparison-1.1`](https://zangjiucheng.github.io/orbitopt/api/schemas/env-comparison-1.1/) 在 `comparison.json` 中新运行封存它们,所以重放使用所记录的条件. 旧的1.0记录仍然在"空间-天气"一栏中加载并重放并显示**未记录**. 需要天气输入的 模型 如果记录省略的话,就会产生错误 。

## 选择和重放

从一个已安装的检查中,在选定的高度检查登记在册的模型和历元.

```bash
orbitopt env select --frame GCRS --altitude-km 400 --epoch-mjd2000 0 --indent 2
orbitopt env select --stack force-stack.json --indent 2
orbitopt env replay path/to/saved-comparison
```

The selection report discloses applicability, data provenance, measured cost
and validity limits. Add `--foundation` to include the Tudat/SPICE reference
third-body models when the backend and required data are installed.
The selection digest excludes measured runtime cost.

## 接口

| 任务 | Python reference |
|---|---|
| 模型元数据和有效性合同样本 | [Environment API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment/) |
| 登记和组成模型 | [Registry](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.registry/), [force stacks](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.stack/) |
| 重力和麻黄素 | [Gravity](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.gravity/), [third bodies](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.third_body/) |
| 大气和历史指数 | [Atmosphere](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.atmosphere/), [space weather](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.space_weather/) |
| 假设情况指数和比较记录 | [Weather indices](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.spaceweather/), [comparison API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.viz.envcompare.compare/) |
| 辐射压力和日食 | [SRP](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.srp/), [shadow geometry](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.shadow/) |
| 模型 选择和错误预算 | [Selection](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.selection/), [error budget](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.error_budget/) |

模型的准确性取决于宣布的有效性域,数据覆盖和参考后端. 在选择堆栈时,用比较的验证结果来审查这些披露.

The per-component error budget (acceleration budgets and 7-day divergences
for six canonical regimes, re-qualified for R02-04) is published in
[E20-08 error budget](https://zangjiucheng.github.io/orbitopt/benchmarks/e20-08_error_budget.html)
from the sealed `benchmarks/results/e20-08/error-budget.json`.
