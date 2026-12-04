---
title: Space environment
nav_order: 16
---

# 空间环境

**环境**工作空间比较两个力−模型堆在一个轨道上. 选择 模型,检查其适用性和来源,点击 **运行比较**. 结果显示力量剖面、轨迹差异、环境条件和验证。

## 选择和重播

从已安装的检查中,在选定的高度检查登记在册的模型和历元。

```bash
orbitopt env select --frame GCRS --altitude-km 400 --epoch-mjd2000 0 --indent 2
orbitopt env select --stack force-stack.json --indent 2
orbitopt env replay path/to/saved-comparison
```

选择报告披露了适用性、数据来源、计量成本和有效性限制。 安装后端和所需数据时,添加 `--foundation`,包括图达特/SPICE参考第三体 模型. 选择摘要不包括所计量的运行时间成本。

## 接口

| 任务 | Python 参考 |
|---|---|
| 模型元数据和有效性合同样本 | [Environment API](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment/) |
| 登记和组成 模型 | [Registry](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.registry/), [force stacks](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.stack/) |
| 重力和麻黄素 | [Gravity](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.gravity/), [third bodies](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.third_body/) |
| 大气层和历史指数 | [Atmosphere](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.atmosphere/), [space weather](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.space_weather/) |
| 辐射压力和日食 | [SRP](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.srp/), [shadow geometry](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.shadow/) |
| 模型 选择和错误预算 | [Selection](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.selection/), [error budget](https://zangjiucheng.github.io/orbitopt/api/python/orbitopt.environment.error_budget/) |

模型的精确度取决于宣布的有效性域,数据覆盖和参考后端. 在选择堆栈时,用比较的验证结果来审查这些披露.
