---
title: A project from start to finish
nav_order: 2.2
description: Take one mission from a question to a checked flight, from launch site to orbit around Mars.
---

# 从头到尾的项目

在这个教程中,你计划一个飞船的火星之行。 你从一个问题开始,“在2028的冬天,最便宜的去火星的方法是什么?” ,最后从卡纳维拉尔角飞入环绕火星的轨道,你可以在3 D中演奏.

轨道opt中的项目是一个目录. 每一步都读出以前的台阶所留下的,并加上自己的结果.

| 步骤 | 问它答案 | 本项目的结果 | 时间 |
|---|---|---|---|
| [1. Route](https://github.com/zangjiucheng/orbitopt/blob/main/docs/project.md#1-ask-for-the-route) | 什么时候离开,多少三角洲V? | 4,046 m/s, 302天 | 17 s |
| [2. Launch](https://github.com/zangjiucheng/orbitopt/blob/main/docs/project.md#2-choose-a-launch) | 哪一个火箭和地点可以启动它? | 卡纳维拉尔角的猎鹰9 | 6 s |
| [3. Ascent](https://github.com/zangjiucheng/orbitopt/blob/main/docs/project.md#3-fly-the-ascent) | 火箭会到达停放轨道吗? | 183 by 185 km | 4分 |
| [4. Reliability](https://github.com/zangjiucheng/orbitopt/blob/main/docs/project.md#4-add-errors) | 如果什么也没有完全按计划进行呢? | 99.9% stay on course | 4 s |
| [5. Arrival](https://github.com/zangjiucheng/orbitopt/blob/main/docs/project.md#5-fly-the-arrival) | 真正的燃烧在轨道上结束吗? | 400 by 44,500 km | 10 s |
| [6. 3D view](https://github.com/zangjiucheng/orbitopt/blob/main/docs/project.md#6-watch-the-mission) | 它看起来像什么? | 升入火星轨道 | |

时间来自苹果电脑。 没有步骤要求语言模型或花钱.

## 在你开始之前

1. [Install orbitopt](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#installation) 有锁上的环境.
2. 下载3需要的火箭模拟器. 剧本检查它的SHA-256
   消化剂

   ```bash
   python scripts/fetch_opentsiolkovsky.py
   ```

Every step works in the app and on the command line. Both write the same files, so
you can change between them at any point. To follow along in the app, run `orbitopt`
in the directory where you want your results. It opens on the **Research** page; after
solving the route, choose **Help › Tutorials › Launch, Ascent & Arrival…** for an
in-app walkthrough of steps 2–5.

## 1. 询问路径

In the app, click **New › Solve a tour**. Set **Launch from** to Earth. If the preview
shows intermediate planets, click **Remove flybys**. Set **Go to** to Mars and
**Launch between** to 2028-10-01 and 2029-03-01. Select **Normal, 32 searches** and
click **Solve**. The [first tour tutorial](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#first-tour-in-the-app)
uses the same route with **Quick**, which runs eight searches.

在命令行上 :

```bash
orbitopt solve tour --planets earth,mars \
  --launch-from 2028-10-01 --launch-to 2029-03-01 -o runs/mars-2028
```

```text
Earth → Mars
  total delta-v  4,045.6 m/s
  flight time    302 days (0.8 years)

  2028-11-25  launch  Earth      3,010.1 m/s
  2029-09-23  arrival Mars       1,035.5 m/s  into an orbit of 400 by 44,500 km altitude

  searches   32 of 32 searches ended within 1% of the lowest cost found. ...
  re-flight  PASSED: every leg and burn computed again by other means
  planets    PASSED: positions compared with INPOP19a, read through TudatPy
```

读三行后再继续:

- **搜索**表示多少独立搜索同意. 少几个就便宜一点
  路径可能存在。 以 `--effort thorough`再次询问, 运行 192 搜索 。
- **飞行**表示,单独计算是否给出了相同的路线.
- **行星**将行星位置与精确的麻黄素作比较.

搜查之间的协议并不能证明这条路线是最便宜的.

使用 **增加飞行** 在目的地之前插入一个行星 。 **恢复飞行**带回你刚取消的停车站 在命令行上,列出顺序排列的行星,如`--planets earth,venus,earth,earth,jupiter`.

<figure>
  <a href="assets/research-answer.png"><img src="assets/research-answer.png" alt="The Research page with the Earth to Mars answer. In the tree on the left, the mission unfolds into Route, Launch, Ascent, 3D view, Reliability and Arrival, each with its result."></a>
  <figcaption>The finished project on the Research page. The tree shows each step and its result.</figcaption>
</figure>

## 2. 选择发射

路线从航天器从地球逃出后所留下的速度开始. 这个步骤找到了能提供火箭的火箭和场地.

In the app, open the **Launch** step, choose the site, the rocket and a mass of
1,500 kg, and click **Plan the launch**. On the command line, you can first compare all
sites and rockets:

```bash
orbitopt solve launch runs/mars-2028 --payload-kg 2500
```

该表显示每枚火箭在这个路线上能够发送的最大有效载荷. 卡纳维拉尔角的猎鹰9可以发送3,982克由公众估计. 留下一个比分,因为步骤3使用更小心的模型. 计划使用1,500千克的航天器发射:

```bash
orbitopt solve launch runs/mars-2028 \
  --site cape-canaveral --vehicle falcon-9 --payload-kg 1500
```

```text
Falcon 9 Block 5 (expendable) from Cape Canaveral / Kennedy Space Center with 1,500 kg
  WORKS: the launch and the route agree

  liftoff        2028-11-25 11:59:36 UTC, heading 81.0 deg
  parking orbit  185 km, 50 min until the escape burn (the stage can wait 360)
  escape burn    2028-11-25 12:59:53 UTC, 3,628.9 m/s from the parking orbit, by the rocket
```

如果发射不成功,输出会说明原因. 选择更强大的火箭,更轻的航天器或其他地点,再运行命令.

## 3. 飞去上升段

2将登上轨道视为简单的弧. 这个步骤寻找一个方向程序,用它来飞行火箭,然后从飞行所到达的轨道再次开始航道.

在应用中,打开**上升段**步并点击**飞去上升段**. 在命令行上 :

```bash
orbitopt solve ascent runs/mars-2028
```

```text
  WORKS: the ascent was flown and checked, and the route follows from its orbit

                                  simple arc                 flown
  Liftoff, UTC           2028-11-25 11:59:36   2028-11-25 11:45:06
  Time to orbit                      600.0 s               462.0 s
  Lowest altitude                   185.0 km              183.2 km
  Escape burn                    3,628.9 m/s           3,629.4 m/s
  ...
  most payload to this C3: about 2,476 kg by this model, 3,982 kg by the public table
```

所飞火箭能携带的比公共桌子上说的要少. 这就是为什么2留下了比分。

Falcon 9 is the only rocket with an ascent model. With any other rocket, skip this
step. The later steps then use the simple arc.

## 4. 添加错误

到目前为止,每个烧伤都是准确的。 这个步骤使任务1,000乘以发射,燃烧和导航出错. 该航天器保留了100米/秒用于校正.

在应用中,打开**可靠性**步并点击**飞走他们**. 在命令行上 :

```bash
orbitopt solve reliability runs/mars-2028
```

```text
999 of 1,000 flights stay on course with 100 m/s for corrections: 99.9%, between 99.4% and 100.0% with 95% confidence.

  reserve that is enough for
     50% of flights  26 m/s (24 to 27)
     90% of flights  54 m/s (50 to 58)
     99% of flights  82 m/s (77 to 90)
```

使用表格选择保留区,然后用 `--reserve 80`来尝试. 百分比是留在飞行器中的机会。 它不包括火箭或发动机的故障.

## 5. 飞来飞去

路线将火星的燃烧算作即时燃烧. 真正的引擎需要几分钟 这一步飞向了接近和燃烧,最后检查了轨道。

在应用中,打开**抵达**步并点击**飞来飞去**. 在命令行上 :

```bash
orbitopt solve arrival runs/mars-2028
```

```text
The spacecraft reaches its orbit at Mars: 400 by 44,500 km, inclination 30.9 degrees, once around in 35.0 hours.
  Braking burn                    1,069 m/s in 23 min
  The same burn in an instant     1,035 m/s
  Mass in the final orbit         1,066 kg, 432 kg burned
```

燃烧成本越长的35 m/s超过所计算的路线,同时纠正了方法. 如果引擎太弱,输出会这么说. 试试`--thrust 2000`.

## 6. 看好任务

在应用程序中,请点击**看着整个任务** 在**抵达**台阶上. 在命令行上 :

```bash
orbitopt view runs/mars-2028/arrival.scene.json
```

按 `Space`来玩. 时间线有从升空到火星轨道的所有事件. [Using Mission Control](https://github.com/zangjiucheng/orbitopt/blob/main/docs/guide.md#moving-around-in-3d)列出控制.

<figure>
  <a href="assets/research-arrival.png"><img src="assets/research-arrival.png" alt="The Arrival step of the project, with the burn, the final orbit and its checks."></a>
  <figcaption>The Arrival step in the app.</figcaption>
</figure>

<figure>
  <a href="assets/project-3d.png"><img src="assets/project-3d.png" alt="The mission in the 3D window at liftoff, with the maneuvers on the right and the timeline below."></a>
  <figcaption>The mission in 3D at liftoff.</figcaption>
</figure>

## 回到项目上来

目录保存了一切,因此可以随时关闭应用程序.

- **Find it.** The **Research** page lists all work on this computer.
  `orbitopt runs`印出同名列表.
- **Continue it.** Run the same `solve tour` command again. An interrupted search goes
  ,然后再次显示完成的。
- **换一换.** 在应用程序中点击**改变问题**. 在命令行上, 名称
  旧目录和要替换的字段。 新答案获得自己的目录 :

  ```bash
  orbitopt solve tour runs/mars-2028 --launch-to 2028-12-31 -o runs/mars-2028-early
  ```

- **Share it.** Copy the directory. It has the question, the answer, the checks and the
  搜索程序。

| `runs/mars-2028`中的文件 | 内容 |
|---|---|
| `question.json`, `answer.json` | 你要求的,还有路线 |
| `check.json` | 路线的两个检查。 |
| `solver.py`, `seeds/` | 搜索程序,以及每次搜索的结果. |
| `launches/` | 每一次计划发射的上升段. |
| `reliability.json` | 飞行有错误。 |
| `arrival.json` | 飞行到达。 |
| `scene.json`, `arrival.scene.json` | The 3D views. |

如果你计划再次发射,可靠性和到来结果就不再适合它. 应用程序显示 **特派团自**。 再跑两步

## 知道结果是什么

每个步骤以一个名为**未模拟**的列表结尾. 在使用数字前读取. 结果是检查了初步设计。 火箭数据是公开估计,在行星之间只有"太阳"拉出航天器. [Verification](verification.md)解释通过什么检查封面.

## 今后的步骤

- When searches disagree or take too long, [improve the search method](improve-method.md).
- 将一颗卫星发射到地球周围的轨道上
  [Launch into an Earth orbit](https://github.com/zangjiucheng/orbitopt/blob/main/docs/mission-configs.md#launch-into-an-earth-orbit).
- 详细检查上升段,见[Flight Lab](flightlab.md).
