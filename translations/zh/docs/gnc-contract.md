# GNC模拟合同 (E13).

闭路制导,导航和控制在轨道opt交换中运行 完全有五种记录,在一个时钟上,每个运行封接到一个文摘. 这页里写着每张记录所说的话 以及绳索的保证;`src/orbitopt/schemas/gnc-contracts-1.0.json`是规范的策略。 设计原理载于ADR gnc -0001.

## The five records

| 类型( `kind` 字段) | 说 | 卡莉丝 |
| --- | --- | --- |
| `orbitopt.gnc.truth-1.0` | 工厂其实是什么 | 嵌入式 `relative-state-1.0` 文档,动态勾选 |
| `orbitopt.gnc.observation-1.0` | 检测到的传感器 | 状态估计 + 对角位置/速度共变,传感器 id,样本 勾选,到达时间,来源 勾选 |
| `orbitopt.gnc.estimate-1.0` | 过滤器相信什么 | 状态估计 + 完整 6 x 6 共变 源观测 IDs |
| `orbitopt.gnc.command-1.0` | 要求提供什么指导 | 命令的三角地平线V、起动器 id、起火时间、请求起动时间、来源估计 id |
| `orbitopt.gnc.control_event-1.0` | 实际执行的内容 | 已实现 delta-v( `executed` 为假时为零), 源指令 id |

An unexecuted `ControlEvent` must carry a zero realized delta-v: a misfire is recorded as a
non-execution, never as a silent burn. Truth flows only into the run log — see the isolation
guarantee below.

## 一个钟

`ClockSpec` (in `orbitopt.gnc`) declares the run epoch (a `TT`/`TDB` `Epoch`), the dynamics step,
one `SensorSpec` per sensor (period, phase, latency, `dropped_ticks`), the estimator cadence and
the controller cadence. Every instant is a pure function of the tick index: `t0 + phase + n*period`.
A dropped frame deletes that measurement and never shifts the next one; declared latencies are
enforced by the run log on append.

## 运行和重放

    from orbitopt.gnc import ClockSpec, SensorSpec, EstimatorSpec, ControllerSpec, \
        SensorNoise, ProportionalLaw, simulate, write_run_log, read_run_log

    log = simulate(run_id="rdv-01", clock=clk, frame="GCRS", target_id="tgt", chaser_id="chaser",
                   chief_r_m=..., chief_v_m_s=..., deputy_r_m=..., deputy_v_m_s=...,
                   laws={"chaser": ProportionalLaw(1e-2, 0.2)},
                   noise={"navcam": SensorNoise(1.0, 0.02, 7)}, t_end_s=80.0)
    write_run_log(log, "rdv-01.json")     # seals run_digest
    log = read_run_log("rdv-01.json")     # re-validates every record and the digest

`read_run_log`拒绝一个其记录被编辑(digest mission)的日志,其测量数据声称其样本或到达之前,其估计值在到达之前,其活度超过要求的时间,或者其任务名册历元不同意时钟——验收墙在`tests/test_e13_01_*`试验为负第一.

## 隔离保障

`run_guidance_step(law, feed, ...)` is the only way guidance sees the loop; the law receives a
`GuidanceInput` exposing exactly one `Estimate` (`__slots__ = ("_latest",)`). Feeding a
`TruthSample` (or any non-estimate) raises `TypeError`, and `orbitopt.gnc.feed` contains no truth or
plant identifier — an AST test in `tests/test_e13_01_truth_isolation.py` fails the suite if one is
ever added, so the guidance side of the package cannot even name plant state.

## 模型 (E13-03).

`orbitopt.gnc.sensors` declares *where observations come from and how they lie*. A
`RelativeSensorModel` is built from a task-configuration document
(`orbitopt/schemas/gnc-sensor-config-1.0.json`; `reference_task_config()` ships a
documentation-quality pair) and declares per channel: white-noise sigma (strictly positive — a
zero-variance claim is refused), constant bias, and a mandatory `source` provenance string on
every error parameter (a citation or `DESIGN ASSUMPTION: …`). Implemented profiles:
`polar_range_angle` (range + LOS azimuth/elevation, optional Doppler range-rate) and
`cartesian_relnav` (differenced relative position, optional velocity); new channels or profiles
are new rows in `CHANNELS` / `SENSOR_KINDS`, not new classes.

四个错误机制以及谁拥有它们:

| 错误 | 模型 | 墙 |
| --- | --- | --- |
| 白噪声 | 高斯人,在`(seed, tick)`上被播种,就像每个轨道平面图一样 | sigma 必须 > 0; 切换配置的瞬间 |
| 偏见 | 每跑一次, 在噪音前添加 | `bias_covariance_mode`: `none` (filter models it; NIS inflates by `Σ bias²/σ²` — demonstrated) or `bounded` (declared variance + = bias²) |
| 延迟 | 时钟的恒定,从不随机 | `t_available == t_sample + latency`执行E13-01;`measure()`拒绝不同意的勾选 |
| 数据损失 | per-tick Bernoulli + 几何相突起(平均值为 ≥- 1- Z) + 明确情景勾选 | 以 `dropout_schedule(n_ticks)` 生成,由 `(seed, n_ticks)` 合并为 `sensor_spec()` → 时钟保持单一的计时权限 . |

A dropped frame is the *absence* of an Observation (`observe()` returns `None`; the
`SensorFix` layer carries the explicit `valid` flag and reason for plant-side bookkeeping).
Observation output maps the diagonal measurement covariance through the channel Jacobians
(polar position: `(Jᵀ W J)⁻¹`; range-rate-only velocity: rank-1 `σ² r̂ r̂ᵀ`, honestly along-LOS);
a sensor with no velocity channel ships no velocity covariance rather than an invented one.
The polar reconstruction refuses the ±Z boresight singularity (`1e-6·|r|` of azimuth).
`measurement_nis(fix, truth)` is the shared measurement-consistency statistic (E13-02 consumes it).

Consistency evidence: `tests/test_e13_03_*` (per-error moments, NIS gates) and
`benchmarks/bench_e13_03_sensor_consistency.py` (sealed at
`docs/benchmarks/e13_03_sensor_consistency.json`: chi-square moments z-scored < 4, polar
covariance coverage 0.9985, bias inflation predicted). Filter-level NEES was deferred to the
merge of E13-02 (#419) — no Estimate stream existed on that branch — and the reason was asserted
in `tests/test_e13_03_nis_consistency.py` so the deferral failed loudly when #419 landed. #419
has landed: the deferral is discharged there by #419's sealed 6-DoF NEES gate
(`docs/benchmarks/e13_02_relative_nav_ekf.json`).

## 独立闭路验证 (E13-07)

`orbitopt.verify.gnc_closed_loop`分出有四个SEPARATE差错类的密封跑道日志,从未被混入一面旗;每行有自有的证据类型和自有的`cannot_prove`限制:

| 类 | 提问 | 证据类型 |
| --- | --- | --- |
| `numerical_error` | 重新整合所记录的命令是否与所记录的真理(步骤-精细扫描+容忍门)汇合? | `numerical_consistency` |
| `model_error` | 一个INDEPENDENT宣传员(tudatpy,多角对所记录的事件)是否转载了真相? 缺席后端:`not_checked`,从未估算出. | `independent_model` |
| `navigation_inconsistency` | 观察和估计在统计学上是否与它们的DECLARED同化(NIS /NEES 对照真相参考)一致? | `analytical` |
| `optimizer_control_nonconvergence` | 每个命令是否都在其宣布的限度内执行,生产者的趋同论(如果有的话)是否同意记录? | `analytical` |

    from orbitopt.gnc import read_run_log
    from orbitopt.verify.gnc_closed_loop import verify_gnc_closed_loop, verify_evidence_binding

    report = verify_gnc_closed_loop(read_run_log("rdv-01.json"), out_path="rdv-01-gnc.json")
    verify_evidence_binding(report, "rdv-01.json")   # digests re-match, or ValueError

The replay splits segments at actuation instants and carries the PRE-impulse truth sample at each
(evidenced against the reference sim's event priority); a truth stream shorter than two samples is
recorded `not_checked`, not scored; and the verification digest binds this verdict to this exact run
— flipping any check, or pointing the same report at another run, raises. Acceptance tests:
`tests/test_e13_07_independent_closed_loop_verification.py`.

## 任务工作室在Flight Lab(E13-08)重放.

`orbitopt.gnc.studio` replays a sealed run log as a Flight Lab run directory (`manifest.json` +
trajectories + a `gnc-studio-1.0` sidecar in `gnc.json`), so a closed-loop mission can be watched
on the timeline instead of only read from a report:

```console
orbitopt gnc studio --leo-rdv-001 -o runs/gnc-studio        # fly, verify, replay the reference sample
orbitopt gnc studio --run-log rdv-01.json --report rdv-01-gnc.json -o runs/gnc-studio
orbitopt view runs/gnc-studio                               # or `orbitopt flight to-scene`
```

重播显示真相与斯估计轨迹(`chaser_est`轨迹将记录的相对状态锁定在真相首席上——显示出;可审计估计保留记录),相变椭圆作为半透明场景体,测量-帧下降,燃烧事件和监督状态变化作为关键事件,报告曲线作为遥测通道. 估计音轨的`gnc_est_pos_err_m`,`gnc_est_vel_err_m_s`,`gnc_nees_per_dof`,`gnc_cov_pos_trace_m2`和`gnc_cov_1sigma_rho_m`等栏是验证报告逐字记录的`navigation_consistency`行,在得分估计时间表上——没有再插入,因此曲线和报告同意了位.

运动日志记录了真核植物使用的重力常数并拖出模型. 校验者使用燃烧前的真言进行观察,并对估计之前或之后是否发射出同一种Tick冲动进行说明. 重新生成旧的竞选记录 没有记录的模型进行这些检查。

两条证据线在侧车和GNC标签中保持相隔:`local_replay`携带跑行日志摘要并用文字表示回放是NOT独立;`independent_verification`携带E13-07报告摘要和四个错误等级的判断,每分(一个`not_checked`分类显示其原因,例如`REFLIGHT_BACKEND_MISSING`). 一份不按日志重算的报告被否决(`verify_evidence_binding`. 没有被消耗的报告意味着标签显示一个诚实的缺口,从不显示绿色. 验收:`tests/test_e13_08_gnc_mission_studio.py`.
