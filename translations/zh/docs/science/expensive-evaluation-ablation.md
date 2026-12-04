# 费用高昂的评价消减运动

E15问题最尖锐地问道:**当一个科学模拟花费远超过LLM呼叫时,LLM-协助优化是否减少了真正的模拟评价的数量?**任务E15-10在回答这个问题时,根据一个写作,冷冻和消化(报告中的`sha256`)的协议,用基准和减速来回答它. *在此之前*任意运行的手臂——E14C-08 v 4统计协议:每个申报的样本集一个精确的测试,没有集合,负数保存.

软件包需要`numpy`和`scipy`(`orbitopt[solvers]`额外);LLM臂还需要配置的提供者(见[LLM providers](../agent/providers.md)).

## 政权

One case carries all six arms: `e15.heat-1d-phase`, a 1-D steady heat problem
with a sinusoidal source, solved on 16 / 64 / 512 cells (`fdm-coarse` 136,
`fdm-mid` 520, `fdm-fine` 4104 flop_estimate per evaluation — the top rung is
~30× the coarsest and is the *real* evaluation). The truth is the closed-form
analytic solution, so regret is measured, never estimated. The LLM alternative
at the pinned deepseek-flash list prices costs well under one US cent per call:
the ratio the research question is about is roughly 10⁴ simulations-dollars per
simulation against 10⁻³ dollars per LLM call.

## 手臂和伤口

| 武装 | 这是什么 | 隔离 |
|---|---|---|
| `fixed-doe` | 在顶端评估共享主机 LHS, 保存最佳 | 不适应的地板 |
| `pure-bo` | 教科书 EI 仅位于顶端( E15-06 单忠) | 改进驱动BO |
| `mf-bo` | 跨梯子搭配,最轻重的废柴 | **multi-fidelity** |
| `al` | 自动循环评分只有 `sqrt(EIG)/cost^0.5`——没有客观信用 | 纯主动学习 |
| `llm-al` | `al` + 被拖住的LLM 求婚者 | **LLM assistance** |
| `al-physics` | `al` 以注册的物理地貌集作为GP的坐标 | **physics features** |

All arms face one shared master LHS per (budget, seed) — leading prefixes, so
every arm's initial rows are the fixed design's rows — and one budget of E top-rung
flop equivalents at E ∈ {10, 15, 30}, ten seeds. The proposed point of an LLM
call joins the candidate pool and may only win by the same ledger score; the
adaptive hook (the E14C-03 semantics) fires only after a stall, at most four
calls per cell. Physics features for the case decompose the closed-form
reference exactly: the uniform-source parabola plus one `sin(phi)` modulation
sum to the analytic `T_mid` to 6e-14, so the featurized GP sees only the
scheme's discretisation left.

## LLM成本门

The acceptance names it: **the LLM group runs only after the user confirms a
cost ceiling.** Until then the campaign runs every non-LLM arm and records
`llm-al` as `not_run`, carrying a measured pre-approval estimate: a shadow AL
run with a recording hook captures the exact state of every call the hook would
have scheduled; each state is rebuilt into its real provider request and priced
under the ledger's reservation rule (worst-case prompt tokens at the cache-miss
price, `max_tokens` at the output price). The proposed ceiling is 130 calls /
1.5 USD. Running with `--llm-live` additionally requires
`LLM_CAMPAIGN_MAX_CALLS` / `LLM_CAMPAIGN_MAX_USD` in the environment — the
Ledger refuses any call that would cross them and the run resumes from its
cassettes.

```
# non-LLM arms + the estimate, no provider spend:
PYTHONPATH=src python benchmarks/bench_e15_10_campaign.py \
    -o benchmarks/results/e15/e15_10_campaign.json

# after the user confirms the ceiling:
LLM_KIND=deepseek LLM_MODEL=deepseek-flash \
LLM_CAMPAIGN_MAX_CALLS=130 LLM_CAMPAIGN_MAX_USD=1.5 \
PYTHONPATH=src python benchmarks/bench_e15_10_campaign.py --llm-live \
    -o benchmarks/results/e15/e15_10_campaign.json
```

## 阅读结果

[the campaign report](../benchmarks/e15_10_benchmark_ablation.md)报告全冷冻-protocol运行情况:预算臂表(真实评价、遗憾、与Clopper-Pearson间隔的命中率、flops、墙壁、LLM呼叫和USD),预先登记的比较表(每个比较预算计量的单侧Wilcoxon准确、Holm调整、配对的靴子夹中位差CIS),以及预算关于主要终点的判断。 虽然LLM门站关闭,但`llm-al vs al`行读作*未测试*——预先注册的无效不为估计数所取代.

## 学到了什么?

The first frozen-protocol run (180 cells: 149 run, 30 `llm-al` gated, 1 recorded
cell error) says the following. **The research question itself is not yet
answered**: `llm-al` did not run, so H1 reads *not tested* at every budget, and
the pre-registration forbids reading the shadow estimate as a verdict. The
estimate is on file for the gate: 82 scheduled calls, worst-case reservation
0.062 USD at the pinned prices — about 24 times under the 1.5 USD
proposed ceiling.

*已经*的回答是,

- **Adaptivity beats a fixed design on regret, not on evaluations.** `pure-bo`
  vs `fixed-doe` rejects on regret at all three budgets (Holm p 0.035 / 0.012 /
  0.006; 中间遗憾增益1.06 / 0.83 / 0.42 K),从未在实际评价上出现过.
  ——两军都花满预算,BO的胜负是每次评价的精度,
  不减少评价。
- **Multi-fidelity shifts cost down the ladder without buying regret.** The
  联合克里格用16顶级(中间)评价`pure-bo`的30.
  E = 30 –中位数 flops 100,896 vs 123,120 – 但最后遗憾是 0.059 K
  *更惨*,所以预先注册的警卫("一个真正的评价测试从不记分a
  ”)得分,
  多信仰购买了更便宜的评价,而不是更好的评价。
- **Pure active learning is the wrong prior when the goal is optimisation.**
  由于客观信用被禁,`al`提前停止(中间18 of 30).
  - 0.86 K vs `pure-bo` at E = 30
  (CI [−0.99, −0.35]), 0 wins against 8 hit-losses. This is the baseline
  `llm-al`必须击败,它将这个假说刻画得非常尖锐:一个只有LLM
  向未探索区域注入信息可帮助准确了解信息得分
  伤害。
- **The physics-feature ablation is a kept negative result.** Even though the
  两个特征重建了分析`T_mid`到6e-14, 主角GP是
  更糟糕的是每个预算(意为遗憾2.1 – 2.5 K, — 1.1 – 1.5 K vs plain `al` ):
  吸收已知的物理 使代孕者对光碟化视而不见
  剩余选择器实际需要。 一个有特色的牢房也拒绝了GP
  适合(`al-physics`,E = 15,种子8) – 没有重启到有限边际.
  12点上的可能性). 这次运行记录为`cell_error`,并放弃了它.
  从配对测试(n = 9),不隐藏;失败的回收层
  动机现在替换正则化的 GP 并完成单元格,所以重运行
  而不是输掉

这里的每一个中度遗憾都取决于一个单元格提出建议,这就是为什么报告会打印旁边的完成数,并打印一个受罚的字,这意味着每个试图但不完整的单元格都会受到该预算所见最糟糕的遗憾:一个臂无法通过在最难的种子上失败来改善自身状况(E15C-04 )。

乐器——冻结协议JSON,摊位提议者,阴影运行估计,E14C-08 v 4统计表——均在`benchmarks/bench_e15_10_campaign.py`和`benchmarks/e15_10_llm.py`中;重新运行剧本恢复完成的单元格,并重建来自同一种子的每个数字,所以一旦成本上限得到确认,就可以增加现场`llm-al`组.

## 昂贵的后续:`e15c.heat-2d-steady`(E15C-03)

The regime E15-10 could not test — a top rung with real wall-clock cost — is now
the suite `e15c.heat-2d-steady`: steady 2-D conduction, heterogeneous
conductivity, conservative five-point FDM with a fresh sparse LU per evaluation
on a 16 / 64 / 128 ladder, closed-form manufactured reference, and **billed
wall-clock milliseconds** as the one currency every arm spends. Measured cost
separation (billed ms per evaluation, `measure_ladder`): 2.5 / 34.9 / 208.1 —
13.7x and 6.0x between adjacent rungs, 82x across the ladder, so budgets
E in {20, 40, 80} are equal *total simulation cost* in the strict sense.

The campaign (six seeds; harness `benchmarks/bench_e15c_03_expensive_suite.py`,
artifact `benchmarks/results/e15c/e15c_03_expensive_suite.md`) answers the
question with a measured negative under this ladder:

- 在平等计费计算下,`mf-bo`或`llm-al`均不胜`pure-bo`;没有
  宣布测试拒绝。 `pure-bo` vs `fixed-doe`为0.0156原生(不是在之后).
  如E15-10方向所预计,
- 原因可见于成本细目,
  refits put `mf-bo` at 173–368 s of surrogate time per cell against 3–6 s of
  计费模拟,所以它的墙钟损失到`pure-bo`是~296到~350 s
  (all p_holm 1.000). The ladder *does* buy cheap evaluations (median 13.7 top
  evals at E = 80对`pure-bo`的75)——但在这个维度上,GP.
  上面会淹没储蓄 匹配 E15-10 的“ 便宜, 不更好” 的发现
  现在用毫秒解释
- `llm-al`运行的阴影就和这里一样:相同的AL路径,价格
  pre-approval only (36 calls, worst case 0.028 USD), regret identical to `al`.

上面一节的成本上限规则没有改变:这个套房让比较的模拟方面诚实,它不允许支付LLM的电话费.

## 采购后续行动(E15C-05)

以上两项损失是计量的,但不能归结:E15-10表表示`al`和`al-physics`输,不是为什么. 后续的减速([acquisition ablation report](../benchmarks/e15c_05_acquisition_ablation.md))用16臂重置冷冻协议,一次一个因数不同——收购目标,代位设置坐标空间,停机规则——在同一三个预算和十个种子上,将每个臂与`pure-bo`进行对比,精确对齐的Wilcoxon,Holm调整和0.05 K等值比. 四事从中出.

- **It is not prediction.** The physics GP is the *more* accurate model
  (外加RMSE 0.004 K对0.281 K生,95覆盖率% 1.000对)
  0.917). What it is bad at is ranking candidates: median EIG separation over a
  从1.6e-5 K生到9.9e-14 K在物理坐标上的新鲜池崩塌, a
  10 ^ 8)的系数,因此信息术语已没有什么可选择的了.
- **The stop rule is a separate leak.** Removing the two early-stop criteria and
  保持所有其它的固定移动 `al` 从 1.214 K 到 0.784 K 意味着遗憾
  和`al-physics`从2.514 K到2.070 K at E = 30 ——两者都还不足纯度.
  BO's 0.449 K,所以过度自信解释了*早点*出口,而不是整个缺口.
- **No physics-informed acquisition matches Pure BO at any budget.** The four
  (`ei-raw`、`kg-raw`、`hyb-const`、`hyb-anneal`)
  raw-coordinate improvements over the same GP, and none of them beats it: their
  最佳中位数对比为0.000 K,从未出现正差.
- **The physics arms are numerically chaotic.** The same build on a second
  machine rerouted 30 of 474 shared cells, 29 of them in physics-fitted arms
  (最大缺口2.89 K) 原始改良武器完全没有移动. 一个手臂
  其下一点取决于 BLAS 内核 不是一个决定性选择。

该报告还载有一个坐标空间诊断(每个预算和种子一个探测器:双倍误差、校准、EIG和EI扩散,以及每个标准的选取距离已知的最佳位置有多远)和对冻僵的E15-10文物的复制控制:119共享细胞,最大的遗憾缺口0.0 K.

```bash
PYTHONPATH=src python benchmarks/bench_e15c_05_acquisition_ablation.py \
    -o benchmarks/results/e15c/e15c_05_acquisition_ablation.json \
    --markdown docs/benchmarks/e15c_05_acquisition_ablation.md --jobs 4 \
    --cross-check benchmarks/results/e15c/e15c_05_acquisition_ablation_xhost.json
```
