# Rendezvous verification report

LEO-RDV-001携带了五行证据. 他们都是**单独标签**-名义上传球既不是独立传球,也不是强劲的成功-每个都取名它分数的文摘.

The sealed plan: canonical planner `plan_rendezvous_safe` on
`leo_rdv_001.yaml` (normalized config SHA-256 `7915deab…bb0549`),
**plan_digest `11cb8cd24bd8c96391576703000cf14b42cde2de5978d4b0d8631ea4a34e9bfb`**
(maneuvers sha256 `d10771e1…8b9e5d`), full text in the file
`examples/runs/leo-rdv-001-sealed-plan.json`.
It spends **10.345 m/s** of a 25 m/s budget (Δv margin 14.65 m/s), time of
flight 3416.7 s, arrival 3977.3 s after the shared epoch.

Four digests, four questions (E13-00). `plan_digest` (8 significant digits,
rounding intentional): is this the same plan in the numerical sense?
`artifact_sha256` (raw file bytes): was the stored artifact modified?
`verification_digest`: do the recorded verdict and safety record belong to
this plan and model version? `environment_digest`: on which compute
environment and dependency set was it produced? `verify_seal()` recomputes
all of these and rejects a stored verdict that does not follow from the
checks.

## 1. 名义上验证(同名模型-非独立).

验收宣传员重新运行了被封存的计划,并对配置的检查进行分级:

| 检查 | 结果 |
|---|---|
| 到达位置错误 | 4.7×10⁻⁷ m (tolerance 50 m) |
| 到达相对速度 | 5.2×10⁻¹⁰ m/s (tolerance 0.2 m/s) |
| 共计v | 10.3454 m/s (预算25 m/s) |
| 门/飞行时间窗口 | 通过 |
| Overall `verify_plan` | **passed** |

Whole-trajectory safety on the dense grid also passes with margins: keep-out
min range 1000.0 m against a 500 m sphere (margin 413.0 m to surface),
cross-track margin 79.9 m, terminal-cone margin 20.0°, approach-speed margin
2.54 m/s, and 3 passive-contingency releases checked clear. Raw records:
`examples/runs/leo-rdv-001/rendezvous.json` and `verification.json`.

## 2. Mission Studio replay——本地,不独立

`orbitopt rendezvous studio`用同样的`propagate_pair` 模型在容器内([ADR rendezvous-0004](adr/rendezvous-0004-mission-studio-flightlab-replay.md). 它的存在是为了检查和分享飞行,而不是验证物理. 它的侧车记录了所消耗的`plan_digest`;`examples/runs/leo-rdv-001`的预计算运行与密封计划文摘完全吻合.

## 3. 独立再飞(tudatpy-不同物理堆).

A TudatPy two-spacecraft nonlinear re-flight in a separate environment is
the independent line
([ADR rendezvous-0003](adr/rendezvous-0003-independent-refly-tudatpy.md),
[report](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e12_05_independent_refly.json)). The recorded run
**passed** its declared checks. The two distances to keep apart: the arrival
gate is the Hold Point at **1000 m** from the target, while the closest
approach over the WHOLE trajectory is **913.03 m** — the transfer coasts
inside the arrival distance before the final insertion, so the safety check
grades the live chaser-to-centre distance, never the Hold Point figure.

文摘纪律(未关闭,E13-00):再飞行的分级是相对于整个密封计划,而不只是策略. 物理判断重新计算报告自己的摘要,然后要求报告嵌入式密封计划身份(config,初始状态,动作和计划摘要)与被分级的计划相匹配,非空工`environment_digest`——来自不同配置,初始状态,计划或未记录环境的证据被否决. 所记录的证据载有Sha 256 `d10771e1…8b9e5d`——密封计划(10.3454 m/s)——的动作,因此用`--refly-report`报告`physics_verified: true`所建的演播室运行,源于该配对. 其文摘不符或完全没有报告的证据给予`physics_verified: null`(**未评估**,不是失败). 复飞覆盖了*名义*被密封的计划;§5被扰动的样本. 与`orbitopt crossenv run --plan src/orbitopt/data/crossenv_e12_05_plan.yaml`重跑. 使用[full report](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e12-05-refly-run/rendezvous-refly-report.json)作`--refly-report`. 基准摘要列出了比较和容忍度。

## 4. 强力散射(蒙特卡洛-压力价格,不是名义上的结果)

E12-07运动([ADR rendezvous-0005](adr/rendezvous-0005-dispersion-campaign-not-a-safety-factor.md),[data](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e12_07_rendezvous_robustness.json))评价在所申报的压力下进行参考转移,进行集群采样并进行列车/停运分拆. 存档的E12-07 JSON记录了转会时间和Δv. E12-10明确记录了密封计划文摘.

| 终止原因 | 数值 |
|---|---|
| 坚持成功 | **14 / 264 = 5.3 %** |
| 威尔逊 95 % CI | 3.2 – 8.7 % |
| 组装靴子 CI | 2.7 – 8.0 % |
| 失败类别 | 181到达精度,69安全,0规划/燃料. |

这个数字是**稳健**, 与应力武器相对; §1中的名义通行证是**名义**, 报告一个作为另一个,文件是错的。

## 5. 独立坚固性再飞行(E12-10-同密封计划,扰动)

The E12-10 benchmark
([ADR rendezvous-0006](adr/rendezvous-0006-independent-robustness-reflight.md),
[data](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e12_10_independent_reflight.json)) re-grades the E12-07 hold-out with the passive contingency
releases (no-burn at t0, gate abort at t1, hold-point coast) counted in success, and re-flies a declared selection
of 23 samples in TudatPy, each with its own perturbation. Its ground plan is the sealed plan above (same
`plan_digest`).

| 终止原因 | 数值 |
|---|---|
| 坚持成功、被动意外情况 | **13 / 264 = 4.9 %** |
| 集群靴子 95% CI | 2.7 – 7.6 % |
| 失败类别 | 164到达精度,87安全(持点海岸为主). |
| tudatpy 每例协议 | 23 of 23 verdicts agree, 0 flips, every residual inside its band |

The classification is **Independently Verified Robustness Characterization**: it says the *evidence* is
independent, not that the design is robust. The design succeeds on about one hold-out sample in twenty.

## 文摘稳定性

在两台机器上解开的计划在其烧伤的最后几位(这里大约为3e-12相接)有差异,因此消化散列会被四舍五入到8显著的位数(`DIGEST_SIGNIFICANT_DIGITS`). 在那之前,一个配置 给了不同的`plan_digest` 每一个尝试的机器。 四舍五入仍能分出两个横跨一边界的值(大约为3e-4每个数),因此在实际操作中跨机器的平等是稳定的,不能保证;不匹配应被理解为"重算并比较动作",而不是作为不同计划的证据. `tests/test_e12_08_canonical_plan.py`对照文摘本代码计算,检查承诺的密封计划,运行和基准.

## 数字所在的地方

| 证据 | 艺术 |
|---|---|
| 名义+安全 | `examples/runs/leo-rdv-001/{rendezvous,verification}.json` |
| CW 信封 | `docs/benchmarks/e12_02_cw_validity.{md,json}` |
| 独立再飞行 | `docs/benchmarks/e12-05-refly-run/` + `e12_05_independent_refly.json` |
| 有力运动 | `docs/benchmarks/e12_07_rendezvous_robustness.json` |
| 独立稳健性 | `docs/benchmarks/e12_10_independent_reflight.json` |
