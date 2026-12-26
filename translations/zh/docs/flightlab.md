# Flight Lab

Flight Lab模拟上升段和助推器从代码或CLI中恢复. Mission Control在其[Research page](https://github.com/zangjiucheng/orbitopt/blob/main/docs/guide.md#research-the-home-page)的树上列出被保存的航班和车辆定义,并同时放出两架飞机. [rendezvous workflow](rendezvous.md)为同名取景者生成被保存的目标和追逐者轨迹.

<figure>
  <a href="assets/flightlab-runs-starbase.png"><img src="assets/flightlab-runs-starbase.png" alt="Starbase RTLS replay with a coastal map, synchronized chart crosshairs and continuous timeline lanes"></a>
  <figcaption>Sentinel-2 cloudless 2024 by EOX IT Services GmbH, containing modified Copernicus Sentinel data 2024 (CC BY-NC-SA 4.0).</figcaption>
</figure>

## 快开始

安装 [compute environment](https://github.com/zangjiucheng/orbitopt/blob/main/docs/quickstart.md#installation),获取被绑定的二进制,然后运行被包的点质量示例 :

```bash
python scripts/fetch_opentsiolkovsky.py
orbitopt flight validate src/orbitopt/data/flightlab/scenarios/leo_two_stage.yaml
orbitopt flight simulate src/orbitopt/data/flightlab/scenarios/leo_two_stage.yaml \
  --vehicle src/orbitopt/data/flightlab/vehicles/synthetic_two_stage.yaml -o runs/leo/
orbitopt
```

选择 **研究** 页面上的运行打开它 。 要导出一个独立的场景, 请使用 `orbitopt flight to-scene runs/leo/ -o scene.json` 。 [command reference](https://zangjiucheng.github.io/orbitopt/api/cli/flight/)列出所有选项.

## 查看运行于 Mission Control

- **运行列表 :**扫描 `./runs`, `ORBITOPT_FLIGHT_RUNS` (平面路径分隔符)
  并记得**添加文件夹...**位置. **刷新**找到新的跑道;
  `orbitopt solve orbit -o DIR`生产列出的`DIR/ascent`跑.
- **共享视图 :** 选择运行加载 3 D 场景,时间表,飞行和
  验证分页. 返回**特派团**恢复了之前的任务.
- **飞行标签 :**发射投入,瞄准并到达了轨道,以及可寻求的事件.
  **恢复**列出每个助推器燃烧,其油门范围,所使用推进剂.
  并记录了发动机的启动情况。 **发动机**跟随回放时钟和
  显示运行中的阶段。 计数来源于车辆定义
  或记录的遥测。 发动机布局为图型.
- **面板:** 选择显示和使用**扩展细节**的哪个细节标签
  为了更多的空间。 观众记得标签的能见度, 并显示 **GNC**
  当选中的运行包含该数据时, **约会** 。
- **验证:** 显示运行时保存的检查,包括轨道
  现时再飞. 一次无评估判决的跑跑显示**未检查**.
- **遥测:**点击图表寻找时间线. **比较...** 在一旁
  飞机在研究页面上把它放在另一个旁边。

**机构**条会停留在地块上方:点击地球,一个舞台,助推器或一个站点来集中并跟踪. 阶段按钮在其记录的寿命期间启用。 当有匹配的目标定义时,发射/回收标记会固定在自转地上;RTLS使用一个共享标记. 未解决的离岸目标不取而代之.

**点燃发动机**使用被记录的引擎计数. 标有`(est.)`的喉管是相对于赛道峰值燃烧率的质量流量. 标有`(est.)`的推进剂使用轨迹质量减干重和任何相接的上相,取自车辆文件与跑道文摘相匹配. 未知的干燥质量仍然缺失。

在 **跑-遥测** 中,在图表上徘徊,以读取插值同时横跨所有图表. 滚动到缩放和右擦拭或Shift-drag来平整共享的时间范围. 单击或拖曳查找,然后在图表有焦点时使用 **← / →** 。 时间表显示每条车道有一条连续行,沿途标有相位分界线.

**双击图表**开更宽阔的视野,沿袭任务时钟. 使用 **重置视图** 恢复全时范围 。

在 **跑-遥测** 中,在标签旁打开 **绘图**,以选择要显示的图表 。 Mission Control记得您所选择的横跑并重启. 选择 **显示全部图** 以恢复全网格 。

**网格鳍**地块是指绝对鳍偏转,攻击角度和银行角度. **发动机**标签说明了鳍布局和气流. 两者都使用有记录的鳍遥测. 在没有它的情况下,**网格鳍( 无数据)**是被禁用.

使用 **下载此图** 按钮来保存 PNG,或在有数据时保存 CSV. 遥测 CSVs 旗估计序列. 引擎和网格-fin插图导出为图像.

在 **机构** 上方的分割符上拖取中心抓取来调整地块的大小 。 在短窗口中,使用遥测滚动条或**移动 + 滚动**来到达下地块.

在 **距离** 中,垂直滚动到缩放,再横向或右擦拭以移动时间. 左键单击或拖曳以查找 。 双击以适应全时范围.

分离工具提示显示速度差异和适用的极限. 被录制的任务重放在运行和输入文摘匹配时使用其任务配置. 其他运行使用独立的中转检查.

[![Expanded propellant chart with a crosshair and interpolated upper-stage and booster estimates](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/flightlab-telemetry-detail.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/flightlab-telemetry-detail.png)

YAML或通过Python设计师API来编辑目标和车辆;桌面模式使运行而非配置或飞行.

## 车辆视图

在研究页面上,在**资源**下打开**火箭**并选择一辆车. 这个只读的页面显示了它的舞台简介,质量,推力,理想的QQv,恢复储备和申报的推力/stage调度. 配置文件可用时使用已申报的几何;否则则标注为**图表,不作缩放**. 来源、日期和说明的不确定性。

[![Vehicle view showing the illustrative RTLS stack, declared thrust schedule and recorded E5-05a flight comparison](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/flightlab-vehicle.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/flightlab-vehicle.png)

要比较定义和飞行,请点击 **比起飞行**. 这需要最新上市航班 使用这个车辆文件。 时刻表增加了飞行事件标记;**宣布对飞行**列出了时间和质量差异. 车头说明运行是否使用了准确的车辆文件或其摘要不同. 缺失的值为`—`;差异本身并不是验证判决.

截图使用说明`synthetic_two_stage_rtls`车和所收录的[E5-05a ascent](computed-mission.md). 理想的QQv排除了重力,拖取和引导损失. 编辑车辆YAML来改变设计. 3 D取景和遥测,在**产出**下选择飞行并点击**在 3 D 打开**.

## 特派团管道

`flight-lab`通过统一管线运行上升段. `two-stage-leo`也分级站台顺序,起跑,质量,轨道插入和可选轨道传播/回收:

```bash
orbitopt run src/orbitopt/data/flightlab/mission_leo_two_stage.yaml -o run/scene.json
orbitopt run src/orbitopt/data/mission_two_stage_leo.yaml
```

分离后,上相道和助推器道有分出的时间线道和边界检查. 中央重力+J2海岸桥接通缺口;后插入的**显示海岸**不是验证. `ascent.mode: run_dir`重放所记录的输入,而不是优化上升段.

The packaged `src/orbitopt/data/mission_two_stage_leo_recovery.yaml` is the
**E2-04 frozen integration fixture**: two-sample, illustrative ascent arcs
with a prescribed 400 km insertion and 35 t of booster propellant at
separation. Its recovery is simulated, but ascent is not re-flown and parking
propagation is explicitly out of scope. It is not evidence of one physically
propagated launch-to-orbit-and-return trajectory. See
[regression procedure](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab-regression-ci.md#e2-04-the-frozen-dual-branch-reference-mission-task-257)
and the [acceptance results](acceptance-e1-e4.md). For the
recorded **computed-ascent RTLS mission**, use the
[E5-05 workflow](computed-mission.md): it has a fixed-program OT ascent,
one shared separation handoff and optional cross-environment parking
propagation.

<span id="fidelity-levels"></span>

## 后端身份和忠诚程度

验证输入和`scene.flightRun.backend`:

| 后端 | 范围 | 边界 |
|---|---|---|
| `opentsiolkovsky` | 所限定的出分点-质量上升段,Cd(Mach),GCRS输出. | 默认 上升段/优化分系;没有姿态动态或TVC. |
| `native-pointmass` | 原生US76 / J2 / 旋转-地双子有动能姿态. | 原生比较植物,区别于OpenTsiolkovsky. |
| `native-rigidbody` | 原生硬体,系数表空气和后差/速率受限TVC跟踪. | 说明性参考厂;无完整卷自动驾驶. |
| `jsbsim` | JSBSim僵硬的身体有活的质量/CG/inertia并被打出TVC,ECEF输出. | Base spike aircraft are zero-aero; `spike_stage_aero` is the generated aero-bearing reference. Opt-in, outside ascent optimization. |

`flight simulate --backend opentsiolkovsky|jsbsim`为前者取YAML,后者取**JSBSim 情景 YAML**. 含空气的参考文献(需要`orbitopt[sixdof]`):

```bash
orbitopt flight simulate src/orbitopt/data/flightlab/scenarios/leo_two_stage.yaml \
  --backend jsbsim --vehicle src/orbitopt/data/flightlab/sixdof/e104_aero_ascent.yaml \
  --no-refly -o runs/e104/
```

这种持有的垂直上升段进行机体活化;400公里轨道-目标检查预计会失败. `--no-refly`离开独立物理 验证未评估. `flight mission --backend native-pointmass|native-rigidbody|BOTH`运行本地比较. 后遗症`3DOF` / `6DOF`别名在原入点内解析;它们不是犬类输出身份.

### 相符合的实际情况(E1-01)

The [parity document](https://github.com/zangjiucheng/orbitopt/blob/main/src/orbitopt/data/flightlab/parity/spike_stage_parity.yaml)
drives native stage construction and checks packaged JSBSim mass, inertia,
propellant, mounting and aero geometry. Since E6-01 the engines share the
propulsion law too: a choked `T_vac/(Isp_vac*g0)` = 599.083 kg/s flow through
the same physical 2 m^2 exit, so both sides pay the same ambient back-pressure
debit and agree on 1.6774 MN of pad thrust. The generated production airframe
adds the aero tables and cancels the fixed-AERORP/live-CG force couple. See
[ADR 0009](adr/flightlab-0009-engine-and-mass-flow-parity.md) for the aligned
residuals, [ADR 0007](adr/flightlab-0007-production-jsbsim-aero-path.md) for
the aero path, [ADR 0001](adr/flightlab-0001-jsbsim-6dof.md) for the base spike.

回收仍是一个单独的地球固定3-DOF链与J2,自转,大气层和发动机/活动模型. 选择 6- DOF- 上升段- Z不会使恢复六维.

## 验证判决

| 运行字段 | 含义 |
|---|---|
| `backend_self_check` | 生产后端的自己的支票。 |
| `physics_verified` | 使用 tudatpy 进行独立插入/海岸再飞行; JSBSim ECEF 输出先通向 GCRS. |
| `optimizer_converged` | 乐观的判决,当在场。 |
| `mission_constraints_passed` | 宣布飞行目标受限. |

`null`表示未分摊. 这些领域是独立的;自我检查不是独立的再飞行。 见[ADR 0004](adr/flightlab-0004-independent-physics-verification.md). 任务卷起后保留了这面旗帜作为独立-模型的证据. 假旗出故障轨道注射和全任务门;无效仍未评估. 见[acceptance results](acceptance-e1-e4.md).

<span id="native-aero-model-and-the-reference-plant-f-02"></span> <span id="tvc-actuator-and-attitude-tracking-f-04"></span> <span id="6-dof-vs-3-dof-gravity-turn-ascent-f-05"></span> <span id="two-stage-separation-and-upper-stage-ignition-f-06"></span> <span id="mission-outputs-selectable-backends-reports-and-mission-control-f-07"></span>

## 6-DOF研究.

记录包括引擎等同,采样控制和原生/JSBSim指导矩阵. 这些是申报的学习车辆和管制员,而不是任何合格的生产车辆:

| 学习 | 记录结果 | 范围/来源 |
|---|---|---|
| F-05 / E1-02 | 动力姿态错误 4.77 °峰值,α 14.42 °,最大-71.2 kPa. | 动力和海岸口不同;后期的62.6°α峰位于近真空海岸. [Record](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/fl605_gravity_turn_ascent.json). |
| F-07 / E1-03 | 原生点质量:225.3 / 228.5 km peri/apo;硬体:220.5 / 226.5 km,在± 25 km以内. | 共享关于已披露的 1 t干 / 7 t 推进剂上级与 3 ° gimbal的反馈定律;不是原 F-06平等. [Record](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/fl607_mission_outputs.json). |
| E6-02 | 引导JSBSim 中程:有动力出错 0.44 °峰值,α 11.7 °;上动力姿态出错 6.13 °峰值/5.32 ° RMS . | Illustrative 70 t stack; upper-stage bounds differ from booster bounds. [ADR 0010](adr/flightlab-0010-guided-jsbsim-ascent.md), [record](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e6_02_guided_ascent.json). |
| E6-03 / E10-08 | 12 of 17 points insert on both native backends (6 before E10-08), with no unexpected verdict; 180-300 km at every declared inclination. | The terminal-radius radial channel converts the guidance-class misses. The 400 km, heavy-stage, F-06 and A3-servo cells stay misses with named vehicle/actuator causes. [ADR 0011](adr/flightlab-0011-guidance-generalisation-envelope.md), [matrix](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e6_03_guidance_matrix.json). |
| E6-05 / E10-08 | JSBSim和本土判决同意16/17细胞,所有130对等检查合格; 12.0/3.1千米. | 共享被冻结的分离状态. 只有A3伺服器边界单元格不同,并按预期宣布差异(JSBSim插入); 推进剂同意在共同插入的细胞上使用0.11%. [Record](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e6_05_jsbsim_matrix.json). |
| E6-04 | 每一步抽取一次国家指导/控制样本,并在RK4阶段进行。 | The study justifies `dt_s = dt_c_s = 0.02`; this is not a universal backend step. [Sampled-control ADR](adr/flightlab-0008-sampled-data-control-and-rk4-plant.md), [sweep](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e604_step_convergence.json). |

运行本地双后端任务并打开其所保存的产出 :

```bash
orbitopt flight mission --backend BOTH -o runs/f07-mission
orbitopt
```

For the guided JSBSim study (requires the six-DOF dependency):

```bash
PYTHONPATH=src python benchmarks/bench_e6_02_guided_ascent.py -o runs/e602.json
```

指导矩阵(原生)及其JSBSim的可适用性双胞胎从其基准中再生出;两者都独立地飞出每个细胞,因此`--jobs`比例表有核心(每个细胞需要几分钟):

```bash
PYTHONPATH=src python benchmarks/bench_e6_03_guidance_matrix.py --jobs 4 -o docs/benchmarks/e6_03_guidance_matrix.json
PYTHONPATH=src python benchmarks/bench_e6_05_jsbsim_matrix.py --jobs 4 -o docs/benchmarks/e6_05_jsbsim_matrix.json
```

研究撰写了测量JSON,而不是Flight Lab运行目录. [API reference](https://github.com/zangjiucheng/orbitopt/blob/main/docs/api.md#mission-and-qualification-interfaces)涵盖其情景,跑道和比较功能.

## 硬门

轨道和触地得分检查适用申报的速度、位置、轨道、载荷和推进剂限制。 报告记录帧,时代,单位,出处和故障原因代码. 通行证仅到达模型检查和限制;[full-mission phase verdicts](https://github.com/zangjiucheng/orbitopt/blob/main/docs/verification.md#full-mission-verification-gate-e2-03-task-256)显示没有证据或分支失败的地方.

## 什么不是模拟

默认 上升段为点质量. 模型省略了CFD-级空气,结构载荷,slosh,相相相撞,相流和射程安全. 恢复可能使用一种稳定的分散风向;其再规划不是机载计算机模拟。

## 车辆数据、出处和不确定性

[vehicle catalog](https://github.com/zangjiucheng/orbitopt/tree/main/src/orbitopt/data/flightlab/vehicles/)包含一款说明性合成飞行器和一款Falcon -9-级公共估计,而非官方SpaceX性能数据. Fields记录出出自/日期/证明;不确定波段可以提供蒙特卡洛默认.

## 恢复的不确定性(R-04)

```bash
orbitopt flight montecarlo src/orbitopt/data/flightlab/scenarios/leo_two_stage.yaml \
  --vehicle src/orbitopt/data/flightlab/vehicles/synthetic_two_stage.yaml \
  -n 32 --seed 7 --capture-tracks 240 -o montecarlo.json
```

通过 `--uncertainty unc.yaml` 独立配置源 :

```yaml
uncertainty:
  thrust: {enabled: true, distribution: uniform_pct, half_width_pct: 5.0}
  wind: {enabled: true, distribution: normal, sigma_east_m_s: 4.0,
         sigma_north_m_s: 3.0, sigma_up_m_s: 0.5}
```

风会影响接受再飞行,而不是助推器优化推出. 采样是固定种子定型,独立于`--jobs`.

## 蒙特卡洛统计(R-06)

Reports include failure classes, Wilson success-rate intervals and per-source
sensitivity. Joint-dispersion associations are not isolated causal effects.
`--solo-sensitivity` adds one sample pass per active source; `--capture-tracks N`
retains at most N ENU samples per trajectory without changing random draws.

## 名义/分散比较(R-07)

[32-sample evidence](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/r07_nominal_dispersed.json)记录了14在每个臂部的起落. 基线假设无限制TVC带宽;堆叠会飞出20 °/s相撞并加上0.2的后退与补偿. 它们不是一种比喻。 堆栈的标称触地得分是从地垫起的0.03;位置故障从4升至7. 见[ADR 0006](adr/flightlab-0006-rate-limited-landing-guidance.md)和[ADR 0003](adr/flightlab-0003-landing-aware-boostback-objective.md).

## 联合机会限制规划(E3-02)

`plan_boostback_entry(joint_chance=...)` replaces the R-01 soft objective
terms with joint fuel, divert/scatter and landing-probability constraints,
solved as a **penalized optimization** (worst-violation exact penalty on the
Nelder–Mead search — not a constrained solver). Since E7-01 the constraint
verdict is enforced, not implied by the penalty: a plan whose worst
normalized violation exceeds `JointChanceSpec.violation_tolerance` comes
back `feasible=False` with reason code `JOINT_CHANCE_VIOLATED`. The recorded
32-sample joint arm lands 17; see
[ADR 0005](adr/flightlab-0005-joint-recovery-chance-constraints.md)
and [paired results](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e3_02_joint_recovery.json) for assumptions.
Its planning probability is a surrogate, not a guaranteed flight success rate.

## 强力蒙特卡洛资格(E3-03).

[four-seed study](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e3_03_robust_montecarlo.json)使用168配对的样品与相匹配的图纸并被宣布为20 °/s / 0.2活体物理:

| 武装 | 着陆/168 | 95% 威尔逊间隔 |
|---|---|---|
| FL-305基线 | 45 | 20.7–33.9% |
| E3-01赔偿 | 49 | 22.8–36.4% |
| R-01目标 | 55 | 26.1–40.2% |
| E3-02 联合机会 | 56 | 26.6–40.8% |

根据基线,McNemar p-值分别为0.125,0.0309和0.0192. 这些是**未调整配对**测试,而不是家庭意义索赔. E3-02与R-01仍未解决(两对一不相通的着陆);配对的只着陆散射试验拒绝任何东西. [benchmark script](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/bench_e3_03_robust_montecarlo.py)记录了所有样本行,故障类和敏感性. 在本次验收审查中,从这些行重新计算出统计数字;672航班没有重新运行。

**The E3-02 row predates E7-01.** It measures the old penalty-only mode.
With feasibility enforced, E7-04 re-flies the same draws and lands **35/168**;
99 plans are rejected as `JOINT_CHANCE_VIOLATED`. The baseline comparison has
McNemar p = 0.110. The old p = 0.0192 does not describe today's enforced mode.

## Probability calibration of p_land (E7-02)

The [calibration report](benchmarks/e7_02_probability_calibration.md)
reuses 168 recorded paired samples. The 0.5–0.8 bin predicts 0.656 but lands
0.076; the 0–0.5 bin lands 0/42. Above 0.8, mean predictions fall within the
observed Wilson intervals, whose small high-bin samples leave wide uncertainty.
This supports only that recorded scenario/dispersion set, not a guaranteed
success probability. API: `orbitopt.flightlab.recovery.calibration`.

## 联合风险模型(E7-03)

The [joint-risk report](benchmarks/e7_03_joint_risk.md) rejects independent
fuel/divert failure channels (Fisher p = 0.010). A Gaussian copula fitted on
three other arms uses ρ = −0.273; on the held-out joint arm, Brier score
improves 0.222 → 0.214. The mid-band remains overconfident. The shipped
`JointChanceSpec.landing_dependence_rho` default is **0.0** (the product);
the fitted constant is opt-in. API: `orbitopt.flightlab.recovery.joint_risk`.

## 失败驱动优化( E7-04)

The [paired re-fly report](benchmarks/e7_04_failure_driven.md) compares the
same 168 dispersion draws with TVC lag compensation and an optional lateral
cutoff gate. Lateral-speed failures fall 24 → 18 and landings rise 45 → 49;
this is **not significant after Holm correction** (raw category p = 0.0703,
adjusted 0.3516). The gate alone reproduces baseline verdicts; compensation
carries the measured change. The enforced joint arm stays 35/168 with or
without the fix. Default cutoff and corridor-aim knobs remain off; see
`orbitopt.flightlab.recovery.failure_driven` for the paired analysis.

## 样本外可靠性(E7-05)

The [reliability report](benchmarks/e7_05_out_of_sample_reliability.md)
diagnoses E7-04's 99/168 `JOINT_CHANCE_VIOLATED`: reconstructing the three
normalized violations from each recorded verdict (identity checked on all
99 rows) shows **51 bind on the divert budget, 48 on the fuel quantile, 0 on
the landing-probability term** -- and under the shipped spec the probability
term provably cannot bind alone (the sweep test in
`tests/test_flightlab_recovery_reliability.py`). The rejections are physical
(51/99 deep: the dispersion band itself misses the spec), with 20 of 99
rejected worlds landing anyway under FL-305 grading. Re-analysing the E7-03
headline per-seed instead of pooled: Mantel-Haenszel p = 0.017 and a
cluster-bootstrap CI of [-0.185, -0.058] survive, but seed 1 sits at phi = 0,
Fisher-combined p = 0.154 and no per-arm Holm p reaches 0.05. Hold-out flights
on disjoint seeds reproduce the pattern (39/168 landed, Brier skill -0.62,
overconfident mid-bins, 0 probability-bound rejections); widened bands (x1.5)
collapse to 2/84 and an independent ~180 t-class RTLS vehicle to 0/48, all
deep fuel-bound. The probability model generalizes only in shape, not level:
it stays unskilled out of sample. No success-rate improvement is claimed.
API: `orbitopt.flightlab.recovery.reliability`.

## 分级录取(E10-06).

The [chance-constraint redesign report](benchmarks/e10_06_chance_constraint_redesign.md)
replaces the E7-01 binary gate with a graded rule over the same reconstructed
violations: reject only deep violations (worst > 0.5), a second binding
channel (> 0.15), or a calibrated landing probability below the recorded
joint-arm climatology (0.208). The probability is a logistic refit on
fuel-quantile z and divert violation -- monotone by fit, and the only fit
that stays short of severe overconfidence when the dispersion bands shift
x1.5 (skill -0.09, ECE 0.03, against -9.38 / 0.43 for the raw surrogate).
Regrading the recorded grid row-for-row: 99 -> 84 rejections, false
rejections (joint-rejected, FL-305 landed) 20 -> 10, all 51 deep violations
kept, nothing previously accepted re-rejected; on the E7-05 hold-out the
calibrated model scores Brier skill +0.565 (raw: -0.62) with no
high-probability bin significantly below its own prediction. Wired into
FL-302 as `plan_boostback_entry(..., joint_admission=...)`; the search
objective is unchanged and no success-rate improvement is claimed.
API: `orbitopt.flightlab.recovery.redesign`.

## 网格-fin规划和回放(E11-01).

车辆可宣布`booster.grid_fins`区块在[vehicle schema](https://zangjiucheng.github.io/orbitopt/api/schemas/flight-vehicle-1.0/)区. 使用`plan_boostback_entry(entry_burns=0, entry_aero=...)`来规划有鳍的无动力输入. 将降空高度中的出入口列表为 `(altitude_m, bank_deg[, alpha_deg])`. 双值门采用导出攻击的默认角度. 三值门自出.

To re-fly the plan with `propagate`, pass `mission_command` as `thrust_cmd`
and `mission_aero_command` as `aero_cmd`. Build both callbacks from the
same plan, separation state and booster model. See the
[grid-fin study](benchmarks/e11_01_grid_fin_authority.md) for the model
assumptions and DC8 results.

## 反事实录取鉴定(E11-04).

The graded policy landed 24 of 32 newly admitted cases (75%, Wilson 95%
interval 58–87%). Paired re-flights found 19 gains and zero losses
(exact McNemar p = 3.8 × 10⁻⁶). The older training grid landed 8 of 15
cases and showed guidance-era drift. The
[benchmark report](benchmarks/e11_04_counterfactual_admission.md) separates
these results from the earlier FL-305 estimates.
