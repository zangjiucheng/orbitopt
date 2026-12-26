---
title: Quickstart
nav_order: 2
description: Install orbitopt and answer a first question.
---

# 快速启动

## 安装

你需要Git和[micromamba](https://mamba.readthedocs.io/). 这些命令用所有的解析器和桌面应用程序创建了锁定的环境:

```bash
git clone https://github.com/zangjiucheng/orbitopt.git
cd orbitopt
micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
micromamba activate orbitopt
pip install -e . --no-deps
```

如果其中之一更适合您, 请选择另一个安装 :

| 你想这样 | 这样做 |
|---|---|
| 在 Linux 或 Windows 上的 CUDA | 使用 `envs/gpu.conda-lock.yml`. |
| 窗口 | 运行 `.\scripts\setup_env.ps1`,`-Gpu`为CUDA. |
| 只打开现场文件 | `pip install -e '.[viewer]'`出柜. 它没有轨道的解析器。 |
| [Problems in plain language](agent/index.md) 没有完整的环境 | `pip install -e '.[agent]'`出柜. |

Python 3.10–3.12 is supported; the locked compute environment uses Python 3.10.
[Environment details](https://github.com/zangjiucheng/orbitopt/blob/main/envs/README.md) lists the optional parts.

## 回答第一个问题

问一个发射季从地球到火星的最廉价路线:

```bash
orbitopt solve tour --planets earth,mars \
  --launch-from 2028-10-01 --launch-to 2029-03-01 --effort quick -o runs/first
orbitopt view runs/first/scene.json
```

第一个命令需要不到一分钟。 它印出发射日期,烧伤和支票,没有使用模型语言. 第二命令打开了3 D的路由.

To do the same in the app, run `orbitopt` and click **New › Solve a tour**.

## 下一个去哪里?

- [A project from start to finish](project.md)一路接受这个问题:火箭,
  上升段,可靠性和到来.
- [Using Mission Control](guide.md)解释应用.
- [Other ways to run a mission](mission-configs.md)覆盖了地球轨道和YAML配置.
- `orbitopt --help`和`orbitopt <command> --help`列出每个选项.

## Python和平台支持

寄存器根部的`support-matrix.json`是真理的单一来源. `scripts/check_support_matrix.py` (由CI运行) 如果`pyproject.toml`,CI工作流程,`envs/`或本表从中漂出则失败. 先更改矩阵,然后更新文件的检查名.

| Python | 状态 | CI |
|---|---|---|
| 3.10 | 支持 | 已锁定的 Conda 套件, 全套测试套件 |
| 3.11 | 支持 | 没有专门的CI任务(pip/viewer;gfold turns is 3.11). |
| 3.12 | 支持 | 着陆 交叉env 页面 翻译 锁文件驱动 |
| 3.13 | 实验 | 无 CI;被 `requires-python`-没有 pykep / tudatpy为整堆配对排除. |

| 平台 | 状态 | 已锁定的内存 | CI |
|---|---|---|---|
| linux-64 | 支持 | CPU和GPU | 全套房间,B口,GPU(自办) |
| Osx-arm 64 | 支持 | 仅CPU (macOS上没有CUDA) | 完整套间 |
| 缩写 -64 | 支持 | 仅CPU (macOS上没有CUDA) | 完整套间 |
| 胜 -64 | 实验 | CPU和GPU | 没有 CI 工作;只锁文件 – 用 `scripts/setup_env.ps1` 本地验证 |

The pip-installable package (`pip install -e .`, `[viewer]`, `[solvers]`)
accepts Python 3.10–3.12. The full compute stack is only available as the
locked conda environments, which pin Python 3.10.
