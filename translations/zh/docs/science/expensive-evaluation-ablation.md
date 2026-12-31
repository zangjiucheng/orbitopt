# B. 费用高昂的评价减少运动

The E15 question, asked its sharpest way: **when one science simulation costs
far more than an LLM call, does LLM-assisted optimisation reduce the number of
real simulation evaluations?** Task E15-10 answers it with a benchmark and an
ablation, under a protocol that was written, frozen and digested
(`sha256` in the report) *before* any arm ran — the E14C-08 v4 statistical
protocol: one exact test per declared sample set, no pooling, negatives kept.

软件包需要`numpy`和`scipy`(`orbitopt[solvers]`外加);LLM臂需要额外配置的提供者(见[LLM providers](../agent/providers.md).

## 政权

One case carries all six arms: `e15.heat-1d-phase`, a 1-D steady heat problem
with a sinusoidal source, solved on 16 / 64 / 512 cells (`fdm-coarse` 136,
`fdm-mid` 520, `fdm-fine` 4104 flop_estimate per evaluation — the top rung is
~30× the coarsest and is the *real* evaluation). The truth is the closed-form
analytic solution, so regret is measured, never estimated. The LLM alternative
at the pinned deepseek-flash list prices costs well under one US cent per call:
the ratio the research question is about is roughly 10⁴ simulations-dollars per
simulation against 10⁻³ dollars per LLM call.

## 武器及其燃烧

| 武装 | 这是什么 | 隔离 |
|---|---|---|
| `fixed-doe` | 评估顶端的共享主机 LHS, 保存最好的 | 无适应性地板 |
| `pure-bo` | 教科书 EI 仅位于上行(E15-06 单行道) | 由改进驱动的 BO |
| `mf-bo` | 跨出梯子,最轻重的废柴 | **multi-fidelity** |
| `al` | 自动循环评分只有`sqrt(EIG)/cost^0.5`——没有客观信用 | 纯主动学习 |
| `llm-al` | `al`外加被拖住的LLM求婚者. | **LLM assistance** |
| `al-physics` | `al`以已注册的物理地貌设定为GP的坐标. | **physics features** |

双臂每(预算,种子)面对一个共享的主人公LHS(预算,种子)——领先前缀,因此每只手臂的起首行是固定设计一行——在E∈{{{10,15,30}的E上隆起等同花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花花 LLM调用的建议点会加入候选池,可能只能通过相同的分类账分数来取胜;适应钩(E14C-03语义学)只有在一个站后才起火,每个单元格最多有四次调用. 病例的物理特征将封闭式参考完全分解: 统一源抛物线外加一`sin(phi)`调制和到解析器`T_mid`到6e-14,所以被突出化的GP只看到这个方案的光碟还剩.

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

[the campaign report](../benchmarks/e15_10_benchmark_ablation.md)报告全冷冻-protocol运行情况:预算臂表(真实评价、遗憾、与克洛珀-皮尔森间隔的命中率、浮点、墙、LLM呼叫和USD),预先登记的比较表(每个比较预算计量的单侧Wilcoxon准确、Holm调整、配对靴子中位差CIS),以及预算对主终点的判断。 LLM出入口被关闭,`llm-al vs al`出行改为*未测试*出行——预先注册的作废没有被估计所取代.

## 学到了什么

The first frozen-protocol run (180 cells: 149 run, 30 `llm-al` gated, 1 recorded
cell error) says the following. **The research question itself is not yet
answered**: `llm-al` did not run, so H1 reads *not tested* at every budget, and
the pre-registration forbids reading the shadow estimate as a verdict. The
estimate is on file for the gate: 82 scheduled calls, worst-case reservation
0.062 USD at the pinned prices — about 24 times under the 1.5 USD
proposed ceiling.

*已经*的答案是:

- **Adaptivity beats a fixed design on regret, not on evaluations.** `pure-bo`
  vs `fixed-doe` rejects on regret at all three budgets (Holm p 0.035 / 0.012 /
  0.006;中间遗憾增益1.06 /0.83 /0.42 K),从不进行实际评价.
  双臂都花光了全部预算,BO的得分是每次评估的精确度,
  不减少评价。
- **Multi-fidelity shifts cost down the ladder without buying regret.** The
  co-kriger spent 16 top-rung evaluations (median) against `pure-bo`'s 30 at
  E = 30 — median flops 100,896 vs 123,120 — but its final regret was 0.059 K
  *更惨*,所以预先注册的后卫("一个真实的评价测试从不记入一个
  ”)得分,
  多信仰购买了更便宜的评价,而不是更好的评价。
- **Pure active learning is the wrong prior when the goal is optimisation.**
  由于客观信用被禁,`al`提前停放(中间18为30).
  - 0.86 K对`pure-bo` at E = 30
  (CI [−0.99, −0.35]), 0 wins against 8 hit-losses. This is the baseline
  `llm-al`必须被击败,它将假说刻出:一个LLM只被击倒.
  将未探索的区域注入信息得分的准确位置
  伤害。
- **The physics-feature ablation is a kept negative result.** Even though the
  two features reconstruct the analytic `T_mid` to 6e-14, the featurized GP was
  更糟糕的是每个预算(意为遗憾:2.1-2.5 K;-1.1至-1.5 K对平原:`al`):
  吸收已知的物理 使代孕者对光碟化视而不见
  余下选择器实际需要。 一个有特色的牢房也拒绝了GP
  适合(`al-physics`,E = 15,种子8) – 没有重启达到有限边际.
  12点上的可能性. 这个记录是`cell_error`,然后就放弃了
  从配对测试(n = 9),不隐藏;失败的回收层
  动机现在替换一个正则化的 GP 并完成单元格,所以重新运行
  而不是输掉

Every mean regret here is conditional on a cell reaching a recommendation, which
is why the report prints the completion count beside it, and prints a penalized
mean that charges each attempted-but-incomplete cell the worst regret seen at that
budget: an arm cannot improve its standing by failing on its hardest seeds
(E15C-04).

乐器——被冻结的协议JSON,摊位提议者,影子运行估计,E14C-08 v 4统计表——为`benchmarks/bench_e15_10_campaign.py`和`benchmarks/e15_10_llm.py`;再运行剧本恢复已完成的细胞并从同种种子中重建出每个数字,所以一旦成本上限得到确认,现场`llm-al`组就可以被添加.

## 昂贵的后续:`e15c.heat-2d-steady` (E15C-03)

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

- 根据等价计费计算,`mf-bo`和`llm-al`均不胜`pure-bo`;没有
  宣布测试拒绝。 `pure-bo`对`fixed-doe`为0.0156生(不是后.
  如E15-10方向所预期,
- 原因可见于成本细目,
  改用`mf-bo`为173-368为每间囚室的代孕时间与3-6为对.
  记帐模拟,所以它的墙钟损失到`pure-bo`为- 296到-350 s.
  (all p_holm 1.000). The ladder *does* buy cheap evaluations (median 13.7 top
  在E = 80对`pure-bo`'s 75)——但在这个维度上GP.
  上层会淹没储蓄, 匹配 E15-10 的"便宜, 不更好" 查找
  现在用毫秒解释
- `llm-al` 运行的阴影 与这里完全一样: 相同的 AL 路径,价格
  pre-approval only (36 calls, worst case 0.028 USD), regret identical to `al`.

上面一节的成本上限规则没有改变:这个套房让比较的模拟方面诚实,它不允许支付LLM的电话费.

## 采购后续行动(E15C-05)

以上两项损失是衡量的,但没有归结:E15-10表说`al`和`al-physics`输了,不是为什么. 后继通化([acquisition ablation report](../benchmarks/e15c_05_acquisition_ablation.md))用16臂重跑被冻结的协议,一次一个因子不同——收购目标,代位的坐标空间被安装,停站规则——在相同的三个预算和十个种子上,将每个臂与`pure-bo`进行对比,精确对齐的Wilcoxon,Holm调整和0.05等值比. 四事从中出.

- **It is not prediction.** The physics GP is the *more* accurate model
  (out-of-fold RMSE 0.004 K against 0.281 K raw, 95% coverage 1.000 against
  0.917). What it is bad at is ranking candidates: median EIG separation over a
  在物理座标中,从1.6e-5 K生到9.9e-14 K的新池倒塌,a
  10 ^ 8等因子,因此信息术语已无所偏好.
- **The stop rule is a separate leak.** Removing the two early-stop criteria and
  保持所有其它的固定移动 `al` 从 1.214 K到 0.784 K 意味着后悔
  和`al-physics` 从2.514 K到2.070 K 在 E = 30——两者都还相去甚远.
  BO's 0.449 K,所以过度自信解释*早点*出局,而不是整个缺口.
- **No physics-informed acquisition matches Pure BO at any budget.** The four
  (`ei-raw`;`kg-raw`;`hyb-const`;`hyb-anneal`;)
  raw-coordinate improvements over the same GP, and none of them beats it: their
  最佳中位对比为0.000 K,从未出现正差.
- **The physics arms are numerically chaotic.** The same build on a second
  机器将474的30 共享细胞,其中29 在物理相配的臂上
  (最大缺口2.89 K) 原始改良武器完全没有移动. 一个手臂
  他的下个点取决于BLAS内核 不是一个决定性选择。

该报告还载有坐标空间诊断(每个预算和种子一个探测器:出错、校正、EIG和EI扩散,以及每个标准的取出距离已知最佳)和对被冻结的E15-10文物的复制控制:119共享细胞,最大遗憾缺口0.0 K.

```bash
PYTHONPATH=src python benchmarks/bench_e15c_05_acquisition_ablation.py \
    -o benchmarks/results/e15c/e15c_05_acquisition_ablation.json \
    --markdown docs/benchmarks/e15c_05_acquisition_ablation.md --jobs 4 \
    --cross-check benchmarks/results/e15c/e15c_05_acquisition_ablation_xhost.json
```
