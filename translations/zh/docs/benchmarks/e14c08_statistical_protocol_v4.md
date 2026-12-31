# E14C-08-基准统计协议 v 4(已预先登记,已冻结)

**Status: pre-registered and frozen. Digest `sha256:97125546b855f3a903d4a2dfd42a654744f7ac02f321b0fad242d9839c1c8655`.**
The digest is the canonical hash of `PROTOCOL_V4` in [`benchmarks/e14_stats_v4.py`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/e14_stats_v4.py);
the freeze artifact is [`benchmarks/results/e14-v4/statistics-v4.freeze.json`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14-v4/statistics-v4.freeze.json)
and `python benchmarks/e14_stats_v4.py verify` re-checks the module against it. This document was written before the
retrospective re-analysis was run, and v4 changes nothing about the frozen v1/v2/v3 campaigns or their reports:
v4 governs **future** campaign analyses (campaign v4, E14C-09). The retrospective section below is explicitly a
post-hoc check, not a qualification result.

## 1. Why a v4

Campaign v3 carried one protocol flaw that changed a headline. The cost endpoints paired a Wilcoxon test over
**all 29 scoring instances** (`inf` differences where an arm never solved) with an ERT ratio CI over **only the
instances both arms solved**. The significance and the effect size therefore came from different samples. For
E-LLM vs E-rule the p (raw 0.013) came from the 10 instances where E-LLM never succeeded — ranked infinitely
worse — while the CI (0.819 [0.788, 0.863]) came from the 19 where E-LLM was cheaper, and the frozen verdict rule
printed "superior" against its own test ([v3 report §6.2](e14_qualification_report_v3.md)). v3 kept its frozen
protocol and annotated the anomaly, which was the correct handling. v4 removes the mismatch instead of annotating
it again.

## 2. 规则

> **One statistic = one declared sample set. An effect size, its confidence interval and its test must be computed
> 在相同情况下,必须报告样本的大小,任何判决词都不得连带统计
> from different sample sets.**

每一个报告的比较都包括`sample_set`,`n_cells`,`n_instances`(对于被审查的被审查的细胞数量,以及有条件的费用,联合-成功覆盖`n/total`). 报告将每个家庭作为自己的表格;在诉4案的产出中,在任何地方都故意没有综合判决领域。

## 3. 举报家庭

所有计算都以种子方式进行(`resamples = 10 000`,`seed = 1410`,家庭阶层中的实例组合靴子,α = 0.05,95% CI),并在竞选代码摘要外由`benchmarks/e14_stats_v4.py`执行.

| 家属 | 样本集 | 统计 | 判决词? |
|---|---|---|---|
| **Probability of solving** | 范围中的所有单元格 | 每臂解析率+ 组装靴子 CI; 成对的组装符号-飞走p + 组装靴子 CI; 精确的McNemar 在种子0上作为检查 | 是的,唯一获准提出*成功*索赔的家庭 |
| **附带费用**(评价,墙钟) | **和** 控制每个方法解决 1种子的情况 | per-instance `ln(ERT_t/ERT_c)`; exact paired Wilcoxon **on exactly those instances**; cluster bootstrap CI of the mean negative log-ratio **on the same instances**; coverage `n_joint/n_scope` printed | 是, 标注为 `… (conditional on both arms solving, n/N instances)`; 从未读作无条件的费用索赔 |
| **经审查的时间与目标**(评价,墙钟) | 所有单元格; 右侧检查单元格自己的预算失败, 时间缩放为预算分数 | Kaplan-Meier 预注册预算违规网格上的解析曲线; KM 中位数或"未达到"; 分组标志- flip p 以总和的每进门曼特尔-考克(log- 排名)贡献 | **没有**-描述性佐证证据;报告为标志-flippp,但这个家族没有优等词. |
| **Performance / data profiles** | 所有单元格 | per-arm profile on the fixed τ-grid `(1, 1.5, 2, 3, 5, 10, 20, 50, 100)` of the best-arm cell cost, and on the budget-fraction grid `(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1)` | 无——说明性 |

v 3异常无法在结构上再现:有条件成本的CI及其测试共享一个实例列表,被审查的家庭在样本中保留了失败作为审查,而不是将它们变成`inf`效果或丢弃.

**Claim bookkeeping.** Holm is applied per scope and per family over the primary comparisons × the three claim
statistics (`pos`, `conditional_cost.evaluations`, `conditional_cost.wall_clock`) — the same family size as v3's
primary Holm family; the E-LLM vs E-rule pair stays exploratory with its own family, as in v3. Success claims
come only from PoS; cost claims carry the conditional wording and its coverage. Scopes: `overall`, the v3 analysis
groups (`algebraic`, `continuous_nonconvex`, `black_box`, `multi_objective`), and the three partition categories
below; a scope with fewer than `metrics.MIN_CLUSTERS_FOR_CLAIM` informative units is reported "not testable".
The v3 scorer alarm rule (a gap below −tolerance − slack is no success) applies before any family.

## 4. E14C-06 三相结构分块(被冻为v 4).

分块被冻结,作为`PROTOCOL_V4`(即文摘所内)内部的显式表,所以这个协议是自成一体的. 它来自光谱本身的元数据:

- `symbolically_disclosed`-`well_known`是真实的:实例或最优是在公共文献中,所以模型可能
  recite it (12 instances: rosenbrock-d5/d20/disk-d2, rastrigin-d5/d20, ackley-d5/d20, lp-wyndor-d2,
  knapsack-p01-n10, knapsack-p07-n15, mo-zdt1-d5, mo-zdt2-d5).
- `structure_hidden`-不是`well_known`-,在无黑匣子的情况下引出参考文献:解码器必须
  识别语句未命名的可开发结构( 9 例: 三 `*-d10-shifted`)
  问题,四个`cqp-*`,`knapsack-p01-lp-relaxation`,`mo-two-centres-d2`.
- `novel_composed`-不是`well_known`而由黑匣子或蛮横力量参考:由由:
  基准,无任何公众可回顾(8实例:六个`integ-*`四分位问题,
  `knapsack-correlated-n20`, `knapsack-2d-n12`).

E14C-06(分析结构识别)可能精细映射;对表格的更改会改变协议摘要,因此需要一个新的协议版本,从不编辑这个被冻结的版本.

## 5. 回想对竞选v 3(后临时).

`python benchmarks/e14_stats_v4.py retrospective` re-analyses v3's frozen
`benchmarks/results/e14-v3/cells.csv` under this protocol and writes
[`retrospective-v3.json`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14-v4/retrospective-v3.json) and
[`retrospective-v3.md`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14-v4/retrospective-v3.md), both labelled
**post hoc**: v4 was frozen after v3 ran, so these numbers re-read v3's data, they do not re-score it, and the v3
report stands unchanged. The check asks one question: does v4 speak consistently about the comparison v3
mislabelled?

E-LLM vs E-rule, overall, as v4 reports it: PoS **inferior** (Holm p 0.0039); conditional cost on evaluations
**not shown different** (18/29 instances joint-solved, Holm p 0.46); censored time-to-target p 0.90 with both KM
medians reached. No family claims cost superiority; the "superior" artifact of v3 simply does not appear. The
same reading holds for the pre-registered E-pairs: E-LLM vs D is "superior" in PoS alone (conditional cost not
shown different, 12/29; TTT p 0.88), and E-LLM vs B is "not shown different" in every claim family (its raw
conditional-cost p 0.013 does not survive Holm, so no cost word is issued — exactly the discipline v4 exists to
enforce).

## 6. 4(E14C-09)必须做什么?

与`e14_stats_v4.analyze_v4`(CLI在`bench_e14_end_to_end.py`中会称为" it")分析,分别公布每个家庭的表格,永远不打印一个不属于有条件成本家庭自身覆盖的单词的成本判断. `e14_stats_v4.check_freeze()`拒绝在从本摘要中漂移出的一个模块下进行分析.

## 7. 议定书本身的验证

单位测试以手工计算的期望值(有名的Kaplan-Meier产品、手接曼特尔-考克斯的贡献、精确的双币符号-活页计数、剖面计算在已构建的成本矩阵上,以及对照Spec元数据核对的分区表)设在`tests/test_e14c_08_statistical_protocol_v4.py`;本文件引用的冻结和摘要也在那里得到证实。
