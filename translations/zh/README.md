<p align="center">   <img src="docs/assets/orbitopt-icon.png" alt="orbitopt icon: a tilted orbit with a spacecraft leaving a gap in it, around a central body" width="112" height="112"> </p>

<h1 align="center">轨道opt </h1>

<div align="center">

[![CI](https://github.com/zangjiucheng/orbitopt/actions/workflows/ci.yml/badge.svg)](https://github.com/zangjiucheng/orbitopt/actions/workflows/ci.yml) [![Pages](https://github.com/zangjiucheng/orbitopt/actions/workflows/pages.yml/badge.svg)](https://github.com/zangjiucheng/orbitopt/actions/workflows/pages.yml) [![Docs](https://img.shields.io/badge/docs-orbitopt-111111)](https://zangjiucheng.github.io/orbitopt/docs/) [![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/zangjiucheng/orbitopt/blob/main/pyproject.toml) [![License: GPL v3+](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](https://github.com/zangjiucheng/orbitopt/blob/main/LICENSE)

</div>

**轨道选择**计划在你的电脑上进行太空任务. 你要求一条路线,比如2028的地到火星. 它发现一个便宜的,用第二个计算法检查它,选择了发射,飞出上升段和到达,并在3 D中显示任务. 当它的搜索方法对您的问题太弱时,它可以演化出一个更好的方法. 它建立在pykep,pygmo,tudatpy和CuPy上.

![The Earth to Mars route in Research with the flight and planet position checks](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/research-route.png)

## 快开始

从仓库取出 :

```bash
micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
micromamba activate orbitopt
pip install -e . --no-deps
orbitopt
```

该应用程序在**研究**开启. 选择 **帮助"教导" 第一次去火星...**为 [guided first tour](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#first-tour-in-the-app)(以及**帮助教学**下更多的走行道),或 **新建时间 做个巡演**选择自己的路线. [quickstart](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#installation)有GPU,Windows和没有解析器的取景器的选项.

## 一个项目,逐步

```bash
orbitopt solve tour --planets earth,mars \
  --launch-from 2028-10-01 --launch-to 2029-03-01 -o runs/mars-2028
orbitopt solve launch runs/mars-2028 --site cape-canaveral --vehicle falcon-9 --payload-kg 1500
orbitopt solve ascent runs/mars-2028
orbitopt solve reliability runs/mars-2028
orbitopt solve arrival runs/mars-2028
orbitopt view runs/mars-2028/arrival.scene.json
```

上升段需要`python scripts/fetch_opentsiolkovsky.py`下载的模拟器. [A project from start to finish](docs/project.md)解释每个步骤及其结果.

## 指南

- [A project from start to finish](docs/project.md):一个任务的整个过程.
- [Improve the search method](docs/improve-method.md):进取搜索程序并写出套房.
- [Other ways to run a mission](docs/mission-configs.md):地球轨道和YAML配置.
- [Using Mission Control](docs/guide.md):应用程序的页面,控制和快捷键.
- [Flight Lab](docs/flightlab.md):上升段和助推器详细恢复.
- [Rendezvous](docs/rendezvous.md),[multi-body orbits](docs/multibody.md)和[space environment](docs/space-environment.md).
- [Optimization problems in plain language](docs/agent/index.md).
- [All documentation](docs/docs.md)和[API reference](docs/api.md).

验证适用于已申报的模型和宽容. 关于证据界限和限制,见[verification](docs/verification.md)和[Flight Lab fidelity](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#backend-identities-and-fidelity-levels).

## 许可证

GPL-3.0-or-later · [License](https://github.com/zangjiucheng/orbitopt/blob/main/LICENSE) · [Third-party notices](https://github.com/zangjiucheng/orbitopt/blob/main/THIRD_PARTY.md).
Copyright © 2026 Jiucheng Zang.
