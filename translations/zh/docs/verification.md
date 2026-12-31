# 验证和基准

报告记录检查、容忍度、强制模型和数字设置。 通行证适用于这些假设,并不确立飞行安全。 Mission Control显示为**VERIFIED**,**VERIFY FAILED**或**未检查**. 关于所审查的E1-E4整合及其修补,见[2026-11-15 acceptance report](acceptance-e1-e4.md).

## 报告的内容

The `verification-report-1.0` document contains residuals, omitted effects,
integrator settings, provenance and a canonical SHA-256 digest. Reports are
written beside mission scenes and by Flight Lab, `orbitopt solve orbit` and the
reference-scenario chain. Inspect both the overall result and its evidence.

## 三种证据

检查类别说明其目的:

| 类别 | 目的 |
|---|---|
| `numerical_consistency` | 模型范围内的会合或保护. |
| `model_agreement` | 同意另一个预测,模型或约束. |
| `historical_validation` | 与公布的现实世界数据达成一致。 |

一个没有检查的类别是**未检查**.

## Five evidence types (task #263)

证据类型表示检查所用的参考:

| 类型 | 参考文献 | 通行证的范围 |
|---|---|---|
| `analytical` | 同/简化的模型的封闭形式. | 同意这一解决办法。 |
| `independent_model` | 单独配制的宣传机或模型. | Cross-model agreement over the checked phase. |
| `historical_telemetry` | 公布飞行观察,不是模型输入. | 同意这些意见。 |
| `design_input` | 目标轨道,瞄准点或宣布的信封. | 解决办法满足了设计方面的限制。 |
| `numerical_consistency` | 独立/收紧数字下的同名模型. | 数字错误或保存检查通过。 |

`status.check_evidence`地图检查类型;`status.evidence`卷起. `status.independent_validation`只包括`independent_model`和`historical_telemetry`. 其`not_checked`结果意味着没有包含独立证据,即使报告的总体结果为绿色. 独立 - 模型一致性仍然不能确定现实世界的有效性.

### 设计投入比较及其必须贴上标签的原因

Hitting the orbit or corridor the optimizer targeted is `design_input`, not
historical validation. Producers must supply that evidence override rather
than inheriting the `model_agreement` default of `independent_model`.
Missing references or skipped checks must remain visibly unassessed.

### 三个参考基准

| 基准 | 证据 |
|---|---|
| 开普勒双体 | `analytical`;能量漂移为`numerical_consistency`. |
| J2 世俗漂移 | `analytical`. |
| Starship Flight 15 booster catch | `historical_telemetry`对照已公布的时间表. |

渔获量有助于进行两项独立验证检查;其他五项基准检查是分析的或数字的。 这是范围很广的证据,而不是每个任务阶段都得到验证的说法。

## Full mission verification gate (E2-03, task #256)

`inputs.full_mission` 分三个阶段:

| 阶段 | 检查/适用性 |
|---|---|
| `orbit_injection` | 上升段判决,站点命令,起跑,质量和预期轨道;始终适用. |
| `parking_propagation` | M-05 propagation; out of scope only when `expected.propagation_result: not_checked` is declared (refused when `full_mission` is declared). |
| `recovery_touchdown` | 回收/手接/触地限;在`recovery:`被宣布时适用(在`full_mission`被宣布时总是适用). |

Among applicable phases, **failed** takes precedence over **not_checked**,
which takes precedence over **passed**. An applicable phase with no checks
is `not_checked`. On a run that does not declare `scenario.full_mission`, a
declared out-of-scope phase does not block the verdict. The chain's
diagnostic `status` and the pipeline's `full_mission_verdict` are separate
fields; inspect the phase document when a run is only partially successful.

### Verification coverage gate (E8-03, task #283)

一个情景可能宣布`scenario.full_mission: true`:跑出*实值*是完全的物理任务,所以以上所有三个阶段都变成**所需物理阶段**,不能通过声明而脱离范围:

- `expected.propagation_result: not_checked`为**拒绝**-相.
  (a) 继续适用,不记录任何证据并读作`not_checked`;
- 失踪的`recovery:`区块同样会离开`recovery_touchdown`.
  `not_checked`;
- 要求的相位封顶
  `not_checked`,所以范围外的路线无法再产生.
  从未传播到其停放轨道的特派团的总体通行证
  or never brought the booster home.

Newly generated gate documents carry the coverage of required phases —
`inputs.full_mission.coverage` lists a per-phase status
(`checked`, `failed` counts as checked, `not_checked`,
`declared_out_of_scope`, `not_declared`) and a `summary` like `2/3`, which
the pipeline verify stage records (`full_mission_coverage`) and echoes in
its note — and a
`inputs.full_mission.qualification` block. The report's overall description
may claim **independently verified** only when `qualification.independently_verified`
is `true`: the run declared `full_mission`, the gate verdict is `passed`
with complete `3/3` coverage, and the run's independent-evidence rollup
(`independent_validation`) passed. A partial run (e.g. an expendable
mission) never qualifies, however green its applicable phases — its
coverage summary says exactly how far the run reaches.

The chain preserves `ascent.physics_verified` as independent-model evidence:
`true` passes the check; `false` fails orbit injection and the full-mission
gate. `null` remains explicitly unassessed and contributes no independent
validation. A green design-constraint rollup with a null flag does not prove
independent verification. See the [acceptance report](acceptance-e1-e4.md).

### Full physical mission gate (E5-04, task #271)

这种范围外的豁免恰恰是*计算*任务不能躲在后面(E2-04宣布停放轨道传播已超出范围,至今仍未通过). `inputs.full_mission.physical`与**five required physical checks**同级链检查——无可适用逃生舱:

| 需要检查 | 证据(链子的现有检查) |
|---|---|
| `orbit_insertion` | 上升段判决,预期轨道协议 |
| `parking_propagation` | M-05 propagation (a `not_checked` *declaration* is not evidence) |
| `landing` | 复原达地/保留地/手接地——`not_checked`的未流第一级封顶 |
| `mass_conservation` | 测量的每个质量门(`mass.*`,边界`*.mass_conservation`) |
| `epoch_frame_continuity` | 边界连续门(`handoff.*`,`parking.*`:历元,框架身份,组合共享源) . |

Each check carries its own tri-state verdict and its own reason codes (a
missing check reports `<check>_not_evidenced` with a reason read from the
scenario/mission notes). The overall verdict is the same conjunction as the
phase gate — failed beats not_checked beats passed — so **any required check
that is `failed` or merely `not_checked` keeps the physical gate from
passing**; only all-five-passed yields `passed`. The pipeline records it as
`physical_mission_verdict`; the E2-03 phase verdict is reported alongside and
unchanged, so a frozen mission like E2-04 still reads `passed` per phase while
the physical gate honestly says `not_checked`.

### The reproducible reference mission (E5-05, task #272)

现参照`tests/data/mission/reference/e5-05-reference-mission/`(记录承诺`64f64a6`). 它采用RTLS车型重新设计,一个固定程序计算出OT 上升段并取自克能分出接发的回放. 记录的轨道为**265.5 × 278.1 km at 51.0°**;早先被封锁的400公里记录提案被取而代之.

The sealed single-environment report passes its applicable phase checks but
has **physical verdict `not_checked`**, with parking propagation not
assessed. It predates the E8-03 coverage/qualification fields. A current
cross-environment run must supply the missing TudatPy propagation evidence
and satisfy the physical gate; a stored green report alone does not do so.
See [running and viewing the reference](computed-mission.md) and the
[regression procedure](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab-regression-ci.md#e5-05-the-reproducible-full-physical-reference-mission-task-272).
E2-04 remains the synthetic integration fixture.

## Full-chain reference validation (E8-01, task #281)

E5-05 commits the full-physical reference mission; E8-01 grades that
*recorded chain* — MECO, separation, fairing jettison, SECO/insertion, the
RTLS boostback/entry coast and the landing — against the independent
references committed with it, in one `full-chain-reference` report
(`python -m orbitopt.verify.full_chain`, gated by
`tests/test_e801_full_chain.py`). Every band and its derivation are listed
in the [reference tolerance audit](https://github.com/zangjiucheng/orbitopt/blob/main/docs/reference-tolerance-audit.md#full-chain-reference-bands-e8-01-task-281);
the PROVENANCE digest check re-runs on every build, so the report can never
be graded off edited data. No simulation runs: all compared numbers are the
committed reference files.

E4-03的证据分裂是诚实的,

* `independent_model`-共享无动力弹道窗口:生入.
  OpenTsiolkovsky相继-1相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相相相接相接相接相接相接相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相
  分离和助推点火——两个独立配制的模型
  the same physical arc. Since E8-05 (task #294) this is the only
  independent-model check in this report: the ascent event times and the
  插入元素比对 OpenTsiolkovsky's *自有原始输出*
  将链条与计算 上升段 的程序相比较,所以它们都是
  标记为 `numerical_consistency` (活动从原始状态提取)
  和`analytical`(Kepler身份高于记录状态),以及
  are not counted as independent-model evidence.
* `analytical`-相对于所记录的SECO状态的活性/克普勒身份,
  the Tsiolkovsky ideal-Δv bound on the stage-2 burn, and exact two-body
  轨道传播起动后海岸到入站界面.
* `numerical_consistency`-SECO- 国家序列化/桥回行;
  着陆和触地得分事件 针对密封的助推器州
  历史
* `design_input`-触地得分门,与飞行目标分级.
  自我限制。 合成车辆的起降没有独立性或
  遥测参考文献,无检查要求
  (`historical_telemetry: not_checked`).

由于上升段被计算出*以* OpenTsiolkovsky,事件检查验证了链条对外部记录的取出,设定和报告,而不是两个独立的上升段模拟器;回收段是两个独立地拼出模型(3-DOF回收模型与被绑定的外部二进制)真正交叉的地方. 报导的`inputs.honesty_notes`重复了这一点,所以只读JSON的读者不能错过.

## Independent dynamics validation (E8-05, task #294)

E5-07物理资格参考是一款星舰级任务,上升段由OpenTsiolkovsky计算出,因此——按照接受规则,OpenTsiolkovsky-与- OpenTsiolkovsky对比不独立-模型证据——E8-05与模型重算为独立的*计划*并分出所申报波段内的差异(`python -m orbitopt.verify.independent_dynamics`,由`tests/test_e805_independent_dynamics.py`入门,报告型为`independent-dynamics`):

* **Ascent and stage-1 debris: a native point-mass twin.** The repo's own
  3-DOF厂 (`propagate_point_mass`),由作者所驱动 *打开*.
  姿态程序和节流调度(无事件驱动反馈),来自
  MECO; 海岸至分离; 船舶至SECO; 已耗用的相机再入
  通过一个单独写的RK4集成器,与动力的CA极.
  MECO/separation/SECO event states, mass, max-Q, the SECO orbit and the
  将碎片撞击点与密封的原始状态历史和
  有记录的撞击事件。 将E8-02-风格分成一个
  被测量的引擎- Isp 线(在录制的 Isp 329.26 s 上重新运行), a
  测量出空气/大气线(密度1.03),一个测量出的数字线
  (dt/2),是一条已宣布为零帧/时线(同为历元和ECI).
  常规,平板匹配 < 1 mi),一个已声明为零的控制线(同名)
  authored program), and a *reported, gated residual* that absorbs the
  互动和跟踪-执行术语——从未被零化。
* **Powered landing: two independent re-flights of one plan.** No landing is
  在E5-07 (`RECOVERY_GAP.md`) 中飞行,所以燃烧被验证在一个申报上
  站台的设计走廊(插入状态和3-引擎着陆)
  配置是`design_input`; 车辆文件本身记录
  13 - 引擎集不能在重量下节流: gfold SOCP 弧为再流
  由 FL-301 传播者 和一个新撰写的独立编组者
  (本国大地测量学,IGF-80重力,US76表,物理-推力指令回放).
  触地得分位置、垂直/边速、末端燃烧状态和剩余
  在重新飞行之间比较了推进剂;FL-301设计门是:
  分级为`design_input`.

乐队及其衍生作品位于[reference tolerance audit](https://github.com/zangjiucheng/orbitopt/blob/main/docs/reference-tolerance-audit.md#independent-dynamics-bands-e8-05-task-294). 本报告没有使用`historical_telemetry`证据进行检查:参考车是公众估计,不是飞行硬件.

## Full recovery independent re-flight (E10-07, task #304)

E8-05的起落证据从*已声明*设计走廊开始,所以它从不重新显示实际回收轨迹;它并不是完整的RTLS链中独立的物理验证(E5-08报告现在将走廊启动检查记录为`design_input`). E10-07将这一差距收尾(`orbitopt.verify.full_recovery_reflight`,基准为`benchmarks/bench_e10_07_full_recovery_reflight.py`,由`tests/test_e10_07_full_recovery_reflight.py`取出,报告为`full-recovery-reflight`,承诺在`benchmarks/e10_07_full_recovery_reflight.json`得到结果:

* 启动状态是*实际数* DC8 热相接相接相接
  fresh from the OpenTsiolkovsky OT plant — separation at t = 125.0 s, mass
  900 172 kg, 1 569.8 m/s — pinned by a SHA-256 handoff digest that the
  快速测试从记录状态重算. 没有宣布的走廊
  用作起始条件。
* 独立书写的双胞胎将整个链条重飞——回升到
  截取,E10-01无动力气动进入走廊读取,
  以及撞击的终极下降——拥有自己的RK4集成器,拥有自己的.
  WGS-84大地测量学,拥有J2+ECEF旋转动力学,教科书US76
  (geopotential) tables and a physical-thrust replay of the *identical*
  编写任务脚本. 实际跨走廊的起落阶段
  交接(1 067 m/s)是用`fly_landing_burn`进行探测的,并且是诚实的.
  报告不可行(`LANDING_INFEASIBLE`),而不是作为通行证入门。
* Nine acceptance quantities (cutoff time/position/speed, entry peak-q and
  将峰值-克、撞击时间/位置/速度、剩余推进剂)与
  the main FL-301 model inside measured bands, and every discrepancy is
  拆分为错误预算行: 已声明的零帧行和控制行,
  被测量到的数值行(dt/2),被测量到的重力行(双取而无.
  J2)和被测量的大气线——主模型上双重跑.
  密度简介。 大气的*表单*线占了整个
  输入-高峰-q和撞击-速度差异(剩余0.0),所以这些检查
  由两个密度剖面构成,而不是由两个传播器构成。
* The verdict stays honest: the main model itself reports
  `CORRIDOR_MISSED`+`ENTRY_Q_LIMIT_EXCEEDED`在此交接(E10-01's).
  NOT-CLOSED状态,而报告也这么说;独立再飞行
  协议在这里证明*链式物理*,而不是封闭设计.
  All checks carry `independent_model` evidence under the `CHECK_MODEL`
  主体——比起走廊起动检查更明显,更严格的类别.

见[E10-07 full recovery re-flight report](e10-07-full-recovery-reflight.md).

The [E5-08 variants](e5-08-new-vehicle-report.md) apply these checks to new
designs. E10-04 closed both open discrepancies without touching a band: the DC7
SECO semi-major-axis fail (27.7 km against 15 km) was an interpolation artifact
in the comparison itself and now measures 5.85 km; the Starbase debris impact
speed (12.80% against 12%) was evidenced by identical-state replay to be a
genuine power-off drag-model difference between the independent models and is
recorded as still failing. See
[E10-04](https://github.com/zangjiucheng/orbitopt/blob/main/docs/e5-08-new-vehicle-report.md#e10-04-closing-the-two-open-discrepancies-task-301).
Their nominal joint physical passes do not clear the remaining
independent-model failure.

## Final schemes in cross-environment CI (E10-09, task #306)

E10-09 promotes the two sealed E5-08 variants -- **DC7** and **Starbase** --
to a dedicated cross-environment CI regression: the `cross-env` job now flies
each scheme's own frozen plan (`crossenv_e508_dc7_plan.yaml`,
`crossenv_e508_starbase_plan.yaml`) across the tudatpy/gfold boundary and
re-grades the joined run with `scripts/e1009_starbase_dc7.py crossenv-check`:
all five physical checks passed with every evidence source pinned to an
envelope digest that re-hashes, `physical_mission_verdict` passed, the
qualification block matching a re-grade (its `independently_verified` verdict
and reason recorded as-is -- False with the one admissible blocker, the
mission chain carrying no validation-grade independent check), the recovery
leg driven from the sealed separation handoff under the sealed
Earth-orientation snapshot, and the flown touchdown inside the frozen
tolerances. The original E5-08 record stays in the same job as the
**expected-fail negative regression**: its run must keep grading a clean joint
fail and the check keeps accepting exactly the sealed gap shape. The reference
outputs are frozen by `tests/data/mission/reference/e10-09-ci/tolerance-audit.json`
(digests of both tolerance files and crossenv plans plus the full audit trail,
including E10-04's finding that no band was ever relaxed); the G5 pair
`verify` + `tag-check` refuses any tolerance or plan change that carries no
new audit entry in the same diff. The epic's aspirational two-ignition
hot-staging gate remains classified out of vehicle capability (E10-01,
E10-03, E10-07), so these three-ignition records are graded exactly as the
final schemes they are.

## 参照公众参考的基准

```bash
orbitopt benchmarks
orbitopt benchmarks --json
```

如果有任何基准失败, 命令退出 1 。 参考资料和假设载于[engineering notes](https://github.com/zangjiucheng/orbitopt/blob/main/docs/engineering-notes.md#benchmark-scenarios-with-public-references--analytic-solutions-task-245).

## Cross-model comparison

比较一个常见的上升段/相邻的3-DOF,JSBSim,tudatpy与分析后端:

```bash
python -m orbitopt.verify.cross_model --backends three_dof,six_dof,tudatpy
python -m orbitopt.verify.cross_model --threshold ascent.position_m=1000 -o cross_model.json
```

`three_dof_vs_two_body_analytic`对为`analytical`;其他后端对为`independent_model`. 这些带子名称与Flight Lab's [canonical run backend identities](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#backend-identities-and-fidelity-levels)相区别.

## 集成器趋同

LEO / GTO 海岸,再入和有动力-上升段 研究扫射能耐度,在被支持的地方有步长. 他们的支票是`numerical_consistency`:

```bash
python -m orbitopt.verify.integrator_convergence --plot
```

## 跨后端接受矩阵

`src/orbitopt/data/acceptance_matrix.yaml` 声明每后端对相和公尺的限值,及其理由和故障原因类. 结果使用标准报告/门机制。 无法使用的后端是`not_checked`有原因,而不是默默通过. 附加条件或明确加挂的行被记录;`--threshold key=none`禁用行口.

```bash
python -m orbitopt.verify.acceptance_matrix
python -m orbitopt.verify.acceptance_matrix --matrix my.yaml \
  --threshold three_dof_vs_two_body_analytic.coast.position_m=0.005
```

对一对可用的通行证不包括其余的矩阵。 当前接受运行的是真实的数字/分析对对,而不是每个后端对.

## Model discrepancy budget (E8-02, task #282)

一个有门的总数说*是否为*,而不是*什麽*. `orbitopt.verify.discrepancy_budget`再利用接受矩阵(相同的吊带运行,相同的解相容度),并将所测量的每对相差分为五个源行——帧/时,数字集成,发动机,空气,控制器——记录组件和总数之间的剩余. 剩余部分是未分配的植物成型剩余部分(刚体与点-质量,FCS/活性动力),说明,而不是零加成. 线路是用下列方式获得的:

- **框架/时间**-历元一座共用桥:0被应用了,并配有 the.
  IERS 0.9 s desync sensitivity recorded as the budget;
- **数字整合**-耐受-放行探测器 (3-DOF参考文献).
  在rtol/atol × 1000;固定步边是已公布的E6-04绑;
- **引擎**-实测E6-01平分余用推力-平分.
  探测器( 拒绝失败的校正, 没有编入预算); 质量通道
  (一) 带有已披露的`mdot·dt`一帧记账约束;
- **飞机**-0以声明(`parity-jsbsim-aero-zero`),同:
  (一) 已记录的*潜力*生产-机体,未汇总;
- **controller** — a loop-stiffening probe share (2× PID gains).

不飞出`not_measured`线的对等符与矩阵本身的因子代码——从不假零. `--no-probes`记录结构,剩余部分为全部总数. 只有矩阵行投票:报告状态与矩阵判决相仿.

```bash
python -m orbitopt.verify.discrepancy_budget            # all installed backends
python -m orbitopt.verify.discrepancy_budget --no-probes --json
```

## 模型 覆盖范围和宣布的公约

任务结果记录了每个阶段的模型和局限性. `orbitopt.physics_io`检查框架,历元,时间尺度和物理边界的单位常规. 边界的连续性确立了一贯的交接方式;它没有证明记录的上升段被动态地传播。

## 进一步阅读

[Flight Lab](flightlab.md) · [Regression CI](flightlab-regression-ci.md) · [Examples and validation](examples.md) · [Acceptance findings](acceptance-e1-e4.md)
