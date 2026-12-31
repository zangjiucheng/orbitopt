---
title: Computed mission workflow
parent: Flight Lab
nav_order: 0
description: Replay the recorded LEO and RTLS mission, add propagation across environments, and inspect evidence.
---

# 计算任务工作流程

按其车辆、飞行目标和证据范围选择参考。 名义上着陆,联合物理通过,独立-模型一致性和分散可靠性是分别的结果.

| 工作流程 | 运行中 | 证据边界 |
|---|---|---|
| E2-04 | 合成上升段端点+模拟回收. | 快速集成固定;没有计算 上升段或停车 轨道传播. |
| E5-05回放 | 记录计算 上升段 + 新的模拟回收。 | 一个峡谷隔离状态;停车轨道传播仍为`not_checked`. |
| E5-05 跨环境 | 收录上升段+tudatpy停放轨道传播+克倍恢复. | 联合运行必须证明所有五个物理检查。 |
| E5-07回放 | 有记录的星舰级计算 上升段 没有恢复阶段 | 物理资格证明;报告恢复差距(`RECOVERY_GAP.md`),`full_mission`没有申报. |
| E5-07 跨环境 | 记录上升段+tudatpy任务段与停车轨道传播. | 轨道传播被证明在外环境;联合出入口NOT-DECLARED被设计出. |
| E5-08设计变体 | Powered-entry RTLS at Kourou and Starbase. | DC7和Starbase通过名义上的联合物理门. 最初的差距仍然是消极的倒退。 [Results](e5-08-new-vehicle-report.md). |
| E8-01 证明人查询 | 比较已封存的记录与原始后端输出和已封存的窗体. | 没有新的飞行;验证提取、连续性和说明的参考比较。 |
| E12会合 | 计划并重播LEO的靶子和追逐者. | 名义上的、独立的再飞行和散射结果涵盖了所宣布的参考情景。 [Replay and evidence](https://github.com/zangjiucheng/orbitopt/blob/main/docs/computed-mission.md#e12-orbital-rendezvous). |

## E12轨道会合

[Rendezvous](rendezvous.md)部分携带了快起子,相对运动理论,任务配置和完整的验证报告.

**LEO-RDV-001**任务工作室重放的被打包在`examples/runs/leo-rdv-001`下预先计算. 在不计算堆栈的情况下打开场景 :

```bash
orbitopt view examples/runs/leo-rdv-001-scene.json
```

或使用**文件夹QQ 添加文件夹...**在Mission Control的研究页面上用`examples/runs/leo-rdv-001`来打开3 D. 跟踪目标与追逐者,检查**飞行 = 交接**的动作和安全检查,并在**遥测-绘图**中选择射程,相对速度或射线,沿道和跨道组件. [quickstart](https://github.com/zangjiucheng/orbitopt/blob/main/docs/rendezvous-quickstart.md#replay-it-in-flight-lab)演示如何从密封计划中重建跑道并附上相匹配的tudatpy报告.

[verification report](rendezvous-verification-report.md)为每项结果提供耐受性,计划消化和散射间隔.

| 证据 | LEO-RDV-001结果 |
|---|---|
| 名义计划 | **10.345分/秒**共计VΔv. 抵达,QΔv预算及整个轨迹安全检查通行证. [Safety constraints](adr/rendezvous-0002-safety-constraints-whole-trajectory.md). |
| 独立再飞行 | tudatpy通过封存计划的名义支票. 抵达地点在距离目标相距1000米的Hold Point;整个轨迹最接近的接近点是**913.03 m**(到达距离内的转移海岸). [Re-flight report](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e12_05_independent_refly.json). |
| 驱散运动 | **14 of 264**被搁置的案例在宣布的压力下通过(5.3%). [Campaign design](adr/rendezvous-0005-dispersion-campaign-not-a-safety-factor.md). |
| 独立稳健性 | **13 of 264**在包括被动应急检查时通过搁置案件(4.9%). tudatpy同意所有**23**选取的每例判决. [Re-flight report](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e12_10_independent_reflight.json). |

对于tudatpy环境下的独立再飞行,使用`orbitopt crossenv run --plan src/orbitopt/data/crossenv_e12_05_plan.yaml`. [independent verification design](adr/rendezvous-0003-independent-refly-tudatpy.md)和[CW validity study](benchmarks/e12_02_cw_validity.md)为模型的限制.

## 重放和观看 RTLS任务

Use the [landing environment](https://github.com/zangjiucheng/orbitopt/blob/main/envs/README.md), with gfold **0.3.2**, from
the repository root:

```bash
python scripts/e505_reference.py verify
python scripts/e505_reference.py run --out runs/e505
python scripts/e505_reference.py compare runs/e505
orbitopt flight to-scene runs/e505/recovery/run -o runs/e505/scene.json
orbitopt view runs/e505/scene.json
```

最后的命令需要本地查看器. 计算可能运行在另一台机器上:将输出目录复制回,再在当地打开它的场景. 对于遥测,在研究页面上加上`runs/e505/recovery/run`与**文件夹QQ 添加文件夹...**. 现场为综合飞行跑道;统一任务报告为`runs/e505/mission.verification.json`.

The reference was recorded in `64f64a6`, using code `74f30c8`. Its
`synthetic_two_stage_rtls` vehicle flew a fixed-program OpenTsiolkovsky
ascent from Kourou and reached **265.5 × 278.1 km at 51.0°**. This replaces
the old blocked 400 km/CMA-ES recording proposal. `update` re-flies that
computed ascent and the fixed recovery recipe; routine replay does not
re-optimize or re-fly ascent. See the
[vehicle decision](adr/flightlab-0008-rtls-capable-vehicle-redesign.md) and
[recording procedure](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab-regression-ci.md#e5-05-the-reproducible-full-physical-reference-mission-task-272).

承诺的单一环境报告通过适用阶段检查,但其实际大门为**`not_checked`**,因为停放轨道传播没有运行. 读一下那扇门 而不是把绿色报告当做完成实际任务的证据

## 在环境中添加停车轨道传播

Install the checkout in the locked TudatPy Python 3.10 environment and a
separate Python 3.12 landing environment. Supply their interpreter paths:

```bash
orbitopt crossenv run --plan src/orbitopt/data/crossenv_e505_plan.yaml \
  --env tudat=/path/to/orbitopt/bin/python \
  --env gfold=/path/to/landing/bin/python -o runs/crossenv-e505
python scripts/e505_reference.py crossenv-check runs/crossenv-e505
```

每个舞台用SHA-256文摘和解释/工具链出处的版本交换来封存其文物. 消费者在使用前进行核查;回收阶段必须报告同样的分离手递身份。 参考计划还选择了两个口译员中记录的以地球为取向的快照;各阶段报告记录其摘要,`crossenv-check`核查. 联合报告必须实际通过轨道传播,着陆,插入,质量和连续性检查;单是配置这个计划并不能证明通过了. 自E5-06起,联合报告载有`joint_qualification`文件:`crossenv-check`从两个密封的信封上重新分级,要求通过所有五个物理检查,每个报告都命名环境并取出其证据。 计划宣布`full_mission: true`,所以一个缺失的轨道传播或起降腿级`not_checked`从不默默地绿出.

## 物理资格参考(E5-07)

上面的E5-05是**软件集成参考**:一款装有ADR-的合成车记录了松动,证明了连锁——从不工程级的验证. **物理资格**飞出公用`starship_class_public_estimate`车对`leo_starship_class.yaml`(Max-55 kPa公用;3.0克ASSUMPTION从不放松;2.89克的飞行高峰达到**232.5 × 292.1 km at 51.98°**:

```bash
python scripts/e507_reference.py verify
python scripts/e507_reference.py run --out runs/e507
python scripts/e507_reference.py compare runs/e507
orbitopt crossenv run --plan src/orbitopt/data/crossenv_e507_plan.yaml \
  --env tudat=/path/to/tudatpy/bin/python -o runs/crossenv-e5-07
python scripts/e507_reference.py crossenv-check runs/crossenv-e5-07
```

The booster RTLS leg is **reported, not flown**: the vehicle's restart-2
aerodynamic-entry architecture has no representation in the FL-302 planner
(see `tests/data/mission/reference/e5-07-physics-qualification/RECOVERY_GAP.md`
for the verbatim planner rejections), so the mission declares no recovery,
the physical gate caps at `not_checked`, and the plan does not declare
`full_mission` -- the joint gate reports NOT-DECLARED instead of a relaxed
pass. Details in the
[recording procedure](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab-regression-ci.md#e5-07-the-physics-qualification-reference-starship-class-task-291).

## 检查记录的链条而不重飞

```bash
python -m orbitopt.verify.full_chain --out runs/e505/full-chain.verification.json
```

请检查22参考比较. 其独立的-模型证据涵盖链取出生于OT 上升段的数据和助推器共享的无动力窗口. 触地得分的限度是**设计投入**;不主张历史遥测或独立验证的着陆. 见[verification](https://github.com/zangjiucheng/orbitopt/blob/main/docs/verification.md#full-chain-reference-validation-e8-01-task-281).

## E10恢复和指导研究

| 学习 | 记录结果 |
|---|---|
| E10-01 / E10-02 | 恢复计划员支持无动力进入,模型航班代表了热中转. [hot-staging benchmark](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e10_02_hot_staging.json)比较时间. |
| E10-03 | In the paired 168-case hold-out, DC7 landed in 44 cases and Starbase in 11. The DC8 arms landed in zero cases. [Closure study](benchmarks/e10_03_robust_rtls_closure.md). |
| E10-04 | DC7的独立检查通过校正事件状态提取后. Starbase的碎片相撞速度相差仍然位于它的波段外. [Discrepancy audit](https://github.com/zangjiucheng/orbitopt/blob/main/docs/e5-08-new-vehicle-report.md#e10-04-closing-the-two-open-discrepancies-task-301). |
| E10-05 / E10-06 | 比较[recovery planning strategies](benchmarks/e10_05_recovery_planner_robust.md)和[graded admission](benchmarks/e10_06_chance_constraint_redesign.md). |
| E10-07 | 一个独立的模型从实际的DC8分离接力中再飞回并复制了走廊故障. [Re-flight report](e10-07-full-recovery-reflight.md). |
| E10-08 | 12 of 17 scenarios insert on both native backends, up from six. [Guidance matrix](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#6-dof-studies). |
| E10-09 | 跨环境CI分出被冻结的DC7和Starbase计划并检查原E5-08再现其预期失败. [CI evidence rules](https://github.com/zangjiucheng/orbitopt/blob/main/docs/verification.md#final-schemes-in-cross-environment-ci-e10-09-task-306). |

## E11 空气动力学 RTLS 关闭

| 学习 | 记录结果 |
|---|---|
| E11-01 | Grid fins降低了DC8峰值动态压力,将最佳到来速度从1,068降低到362 m/s. 双燃设计仍然错过了350出行速度和15出行倾斜极限. [Grid-fin authority](benchmarks/e11_01_grid_fin_authority.md). |
| E11-02 | 分离状态屏幕在672记录的搁置案件上做了零个虚假拒绝. [Feasibility envelope](benchmarks/e11_02_recovery_feasibility_envelope.md). |
| E11-03 | 联合设计降落在0,168对接被搁置的案件,而44对DC7和11对星基地. [Recovery co-design](benchmarks/e11_03_robust_recovery_co_design.md). |
| E11-04 | 32新入院病例24出场反事实再飞. [Admission validation](benchmarks/e11_04_counterfactual_admission.md). |
| E11-05 | Starbase’s independent debris impact-speed discrepancy remained +12.70% against a 12% tolerance. [Aero qualification](benchmarks/e11_05_starbase_aero_qualification.md). |
| E11-06 | 实验"星之基地"重播记录了两起助推器点火,一起用于回升,一起用于连续入场和着陆. 它节省了着陆和轨道再飞行检查通行证. [Inspect the run](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#viewing-runs-in-mission-control). [Gate record: missions, re-flights, FL-304 rates with CIs](https://github.com/zangjiucheng/orbitopt/blob/main/docs/computed-mission.md#e11-06-gate-record-task-390). |
| E11R-01 | Training-ranked candidates landed in **35–36 of 36** hold-out cases per search seed. First-feasible candidates landed in **6–33 of 36**. The gain over the sealed 33/36 champion was statistically inconclusive. All five seeds reuse the same hold-out cases. [Campaign report](https://github.com/zangjiucheng/orbitopt/blob/main/tests/data/mission/reference/e11r-01-robust-candidate-selection/campaign.md). |
| E11R-02 | 双子的18.2%入站峰-q差距是密度可视形式,在主模型的单子0 – 25 km表段;12%波段不变. [Peak-q error budget](benchmarks/e11r_02_peak_q_error_budget.md). |

将存档的`tests/data/mission/reference/e11-06-starbase-continuous-burn/mission-hs/recovery/run`文件夹与**文件夹QQ 添加文件夹...**一起添加到研究页面上,以检查热-静烧序列和鳍遥测.

在热中转时,任务链可以利用观测到的加速度和质量流动,同时母体仍在发火,来弥补被取样的轨道之间的差距。 交接报告记录了桥梁方法和容能. 电源极限在一星基分离上进行了校正. 断接后分离使用已存在的海岸桥. E11-06 fin drag使用假设校正,所保存的回放显示为名义模拟.

### E11-06 gate record (task #390)

Both archived mission chains pass all 71 listed checks. The separate SECO
orbit re-flights also pass. With the selected design, FL-304 recorded 33/36
landings on each ascent with a pinned script and 36/36 with per-sample
re-planning on the sealed ascent. The independent twin's peak dynamic
pressure differs by **18.2%** against a **12%**
band. E11R-02 attributed that gap to the density-profile form inside the main
model's single 0–25 km table segment, without moving the band: [peak-q error
budget](benchmarks/e11r_02_peak_q_error_budget.md). The
[gate archive](https://github.com/zangjiucheng/orbitopt/blob/main/tests/data/mission/reference/e11-06-starbase-continuous-burn-reports/README.md)
includes the intervals, fin drag assumption and search sensitivity.

## 早期研究

| 学习 | 阅读或复制 |
|---|---|
| E6:引擎等同,引导JSBSim中转,引导信封和控制步骤集成 | [6-DOF studies](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#6-dof-studies) and ADRs 0008–0011. |
| E7:强制联合制约,概率校准,相加风险和配对故障分析 | [Recovery studies](https://github.com/zangjiucheng/orbitopt/blob/main/docs/flightlab.md#joint-chance-constrained-planning-e3-02). |
| E8:所需阶段资格、差异归属和参考可移植性 | [Verification](verification.md)和[tolerance audit](reference-tolerance-audit.md). |

研究脚本导出测量 JSON;它们不一定产生Flight Lab运行目录. 记录的结果描述了他们申报的车辆,控制器和散射,而不是一般的飞行资格.
