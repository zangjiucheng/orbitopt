<p align="center">   <img src="docs/assets/orbitopt-icon.png" alt="orbitopt icon: a tilted orbit with a spacecraft leaving a gap in it, around a central body" width="112" height="112"> </p>

<h1 align="center">轨道opt </h1>

<div align="center">

[![CI](https://github.com/zangjiucheng/orbitopt/actions/workflows/ci.yml/badge.svg)](https://github.com/zangjiucheng/orbitopt/actions/workflows/ci.yml) [![Pages](https://github.com/zangjiucheng/orbitopt/actions/workflows/pages.yml/badge.svg)](https://github.com/zangjiucheng/orbitopt/actions/workflows/pages.yml) [![Docs](https://img.shields.io/badge/docs-orbitopt-111111)](https://zangjiucheng.github.io/orbitopt/docs/) [![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/zangjiucheng/orbitopt/blob/main/pyproject.toml) [![License: GPL v3+](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](https://github.com/zangjiucheng/orbitopt/blob/main/LICENSE)

</div>

**轨道选择**是轨道力学,轨迹优化,任务设计的开源框架. **Mission Control**可视化轨迹,遥测,验证结果. **Flight Lab**模拟发射,助推器恢复,轨道会合闭路GNC. **优化工作室**将自然语言问题转化为数学配方,以进行数值优化. 由pykep,pygmo,tudatpy,CuPy搭建,轨道opt将GPU-加速计算与独立的物理验证.

![Mission Control's Home page: three cards for Mission Control, Flight Lab and the Optimization Studio over an animated orbit diagram](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/mission-control-landing.png)

## 快速启动

从仓库检出 :

```bash
micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
micromamba activate orbitopt
pip install -e . --no-deps
orbitopt
```

[installation](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#installation)表示GPU,macOS,Windows和只查看器选项. 命令使用 `orbitopt --help` 。

## 探索

- [Quickstart](docs/quickstart.md):运行YAML任务配置并检查产出.
- [Mission Control](docs/guide.md): 3D view, timeline, telemetry and verification.
- [Multi-body studies](docs/multibody.md)和[space environment](docs/space-environment.md):CR3BP轨道系和力−模型比较.
- [Flight Lab](docs/flightlab.md):上升段,恢复和运行比较;
  [Vehicle view](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#vehicle-view)显示目录和飞行覆盖.
- [Orbital rendezvous](docs/rendezvous-quickstart.md):打开预先计算的目标与追逐者重播,或从密封计划中建造一个.
- [Closed-loop rendezvous](https://github.com/zangjiucheng/orbitopt/blob/main/docs/rendezvous.md#closed-loop-guidance-e13):参见导航,反馈和安全监督结果.
- [Optimization Studio](docs/agent/studio.md):构建和解决问题,[replay science cases](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/studio.md#replay-a-science-case),或[compare robust designs](https://github.com/zangjiucheng/orbitopt/blob/main/docs/optimization/uncertainty.md#the-robust-optimization-studio).
- [Computed mission](docs/computed-mission.md):重播上升段与恢复,
  然后传播到tudatpy和G-FOLD环境;
  [Kourou/Starbase designs](docs/e5-08-new-vehicle-report.md)报告仍存在资格差距.
- [API reference](docs/api.md):Python接口,CLI命令和计划.

验证适用于已申报的模型和容忍度. 证据界限和限制见[verification](docs/verification.md)和[Flight Lab fidelity](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#backend-identities-and-fidelity-levels).

## 许可证

GPL-3.0-or-later · [License](https://github.com/zangjiucheng/orbitopt/blob/main/LICENSE) · [Third-party notices](https://github.com/zangjiucheng/orbitopt/blob/main/THIRD_PARTY.md).
Copyright © 2026 Jiucheng Zang.
