---
title: Other ways to run a mission
nav_order: 2.6
description: Launch into an Earth orbit, run a YAML mission config or compute a launch window.
---

# 管理特派团的其他方式

[A project](project.md)覆盖了行星间的出行. 本页面涵盖不从此路径开始的工作 。

## 发射入地轨道

你选择火箭,发射场,轨道和载荷. 轨道Opt搜索方向盘,飞行方向盘,检查方向盘并显示在3 D. 这需要`python scripts/fetch_opentsiolkovsky.py`的火箭模拟器。

在应用程序中,请点击"研究"页面的**发射到轨道**,填写表格并点击"**发射**". 页面显示搜索有多远,可以停止. 结果是检查和按钮打开3 D的航班.

`solve orbit`在终端也这样做:

```bash
orbitopt solve orbit --site cape-canaveral --vehicle falcon-9 \
  --orbit 200x200@51.6 --date 2028-11-14 --payload-kg 5000 -o runs/leo
orbitopt view runs/leo/scene.json
```

`--orbit` takes the lowest and highest altitude in km and the inclination in degrees.
Without `--payload-kg` it runs three searches for the heaviest payload, which takes
about three times as long. The result says **WORKS** or **DOES NOT WORK**, with the
checks that failed.

两枚火箭有一个短名:

| `--vehicle` | 飞行什么 |
|---|---|
| `falcon-9` | A rocket like Falcon 9. |
| `starship` | 像第一艘星舰一样的火箭 助推器为回程保留了推进剂,但回程没有被飞行. |

两者都是由公众估计而来,不是SpaceX数据. 他们的有效载荷显示模型能做什么,而不是真正的火箭能做什么. `--vehicle`还取了被包装的[Flight Lab](flightlab.md)车名或车辆档案.

```bash
orbitopt solve orbit --site starbase --vehicle starship \
  --orbit 200x200@26.5 --date 2028-11-14 --payload-kg 20000 -o runs/starship
```

上级会燃烧一次,因此高圆形轨道可能无法到达. 同一枚火箭没有用这种有效载荷达到400;400公里.

## 任务配置

一个任务配置是描述一个任务的YAML文件. 检查,运行并打开结果:

```bash
orbitopt validate examples/mars2020_replay.yaml
orbitopt run examples/mars2020_replay.yaml
orbitopt view examples/mars2020_replay.yaml
```

`validate`检查文件并计算无. `run`计算现场及其报告. `view`打开缓存结果,或先进行计算.

| 仁爱 | 特派团 |
|---|---|
| `mars-transfer` | 火星发射窗口、巡航和轨道插入。 |
| `geo-raising` | 将轨道转移至地球静止轨道。 |
| `lunar-free-return` | 环绕月球飞来飞去,然后不着火地返回. |
| `flight-lab` | An ascent in [Flight Lab](flightlab.md), such as [`mission_leo_two_stage.yaml`](https://github.com/zangjiucheng/orbitopt/blob/main/src/orbitopt/data/flightlab/mission_leo_two_stage.yaml). |
| `two-stage-leo` | [reference mission](https://github.com/zangjiucheng/orbitopt/blob/main/docs/mission-configs.md#two-stage-reference-mission)从发射场到停放轨道. |

每种方法都有[`src/orbitopt/schemas/`](https://github.com/zangjiucheng/orbitopt/tree/main/src/orbitopt/schemas/)和[`examples/`](https://github.com/zangjiucheng/orbitopt/tree/main/examples/)的例子. 一个可选的字段,如果您不加入,则获得其默认值。

## 两级参考访问

这次任务将整个链条分为一份报告:发射场、中转、轨道插入和停放轨道。

```bash
orbitopt run src/orbitopt/data/mission_two_stage_leo.yaml
```

[Flight Lab](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#mission-pipeline)描述各段及其之间的检查.

## 发射窗口

要发现一个站点在您需要的轨道下经过时,请指定站点和出发方向:

```bash
orbitopt launch-window ksc --rla 9.6 --dla 23.4 --epoch 2020-07-30
```

## 内设特派团

```bash
orbitopt missions
orbitopt view mars
orbitopt export mars -o mars.json
```

`missions`列出编号. [Examples and validation](examples.md)说每架模型是什么,它与真正的飞行相比如何.

## 记录 上升段和 助推器返回

返回发射场计算出的上升段有自己的脚本。 他们需要[landing environment](https://github.com/zangjiucheng/orbitopt/blob/main/envs/README.md).

```bash
python scripts/e505_reference.py verify
python scripts/e505_reference.py run --out runs/e505
python scripts/e505_reference.py compare runs/e505
```

他们重放录制的上升段并飞回助推器. [computed mission workflow](computed-mission.md)解释结果及其限度.
