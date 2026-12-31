# E15-10基准和活化运动:LLM是否有助于保存真实的模拟?.

Protocol `e15-10/v1` (`sha256:3fca4ed9a6f2228f`, frozen 2026-11-29T00:00:00Z). Case `e15.heat-1d-phase`, output `T_mid`, ladder `fdm-coarse`, `fdm-mid`, `fdm-fine`; the top rung costs 4104 flop_estimate per evaluation, about 30x the coarsest rung — the expensive-evaluation regime of the question. Regret target 0.5 K; analytic optimum 331.2050 K.

Arms: `fixed-doe`, `pure-bo`, `mf-bo`, `al`, `llm-al`, `al-physics`. Budgets are equal real-evaluation equivalents [10, 15, 30] on one shared master LHS per (budget, seed); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Statistics are E14C-08 v4: one exact one-sided Wilcoxon per (comparison, budget, metric) over the declared seeds, Holm within (budget, metric), paired-bootstrap median difference CI (10000 resamples, seed 1410), Clopper-Pearson hit rates, no pooling across budgets, alpha 0.05. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt git 8f69615, total 0 s.

## LLM成本门

**LIVE — the LLM arm ran under the user-confirmed ceiling.**

illm-al臂在Ledger硬站(Ledger: basics/e 14 _ llm.py Ledger)下进行现场提供者呼叫;表格带有已定用量,不是估计.

## 内容摘要

*中间遗憾* 平均只表示达到推荐的单元格,所以总是随*完成*一栏一起行走,条件是;*被处罚的平均值*向每个尝试但不完整的单元格收取该预算所看到的最糟糕的遗憾,即一臂因最难种子的倒闭而不能改善的数目. 一个有大门的团体不是企图。 *适合选择。*计数符合回收层必须取而代之(E15C-04.

### Budget 10 top-rung evaluations

| 手臂 | 完成 | 实值中值 | 表示遗憾( K) | 受罚平均值(K) | 最坏情况(K) | hit rate [95% CP] | 中值浮点数 | 中值墙壁 | 意思是LLM电话 | LLM USD | 适合选择。 |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 10.0 | 1.011 | 1.011 | 2.505 | 10% [0.00, 0.45] | 41040 | 1.20 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 10.0 | 2.289 | 2.289 | 4.064 | 0% [0.00, 0.31] | 41040 | 1.57 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (100%) | 10.0 | 1.697 | 1.697 | 2.663 | 10% [0.00, 0.45] | 41040 | 0.02 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 10.0 | 0.992 | 0.992 | 2.505 | 20% [0.03, 0.56] | 41040 | 65.18 | 1.4 | — | 0 |
| `mf-bo` | 10/10 (100%) | 6.0 | 0.805 | 0.805 | 1.153 | 0% [0.00, 0.31] | 40984 | 23.98 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 10.0 | 0.769 | 0.769 | 0.980 | 0% [0.00, 0.31] | 41040 | 0.99 | 0.0 | — | 0 |

### Budget 15 top-rung evaluations

| 手臂 | 完成 | 实值中值 | 表示遗憾( K) | 受罚平均值(K) | 最坏情况(K) | hit rate [95% CP] | 中值浮点数 | 中值墙壁 | 意思是LLM电话 | LLM USD | 适合选择。 |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 15.0 | 0.966 | 0.966 | 1.904 | 20% [0.03, 0.56] | 61560 | 1.24 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 12.0 | 2.117 | 2.117 | 3.325 | 10% [0.00, 0.45] | 49248 | 1.54 | 0.0 | — | 1 |
| `fixed-doe` | 10/10 (100%) | 15.0 | 1.478 | 1.478 | 2.387 | 10% [0.00, 0.45] | 61560 | 0.02 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 15.0 | 0.910 | 0.910 | 1.904 | 30% [0.07, 0.65] | 61560 | 115.81 | 3.2 | — | 0 |
| `mf-bo` | 10/10 (100%) | 10.0 | 0.579 | 0.579 | 0.753 | 40% [0.12, 0.74] | 61496 | 22.06 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 15.0 | 0.574 | 0.574 | 0.809 | 50% [0.19, 0.81] | 61560 | 1.26 | 0.0 | — | 0 |

### Budget 30 top-rung evaluations

| 手臂 | 完成 | 实值中值 | 表示遗憾( K) | 受罚平均值(K) | 最坏情况(K) | hit rate [95% CP] | 中值浮点数 | 中值墙壁 | 意思是LLM电话 | LLM USD | 适合选择。 |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 18.0 | 1.214 | 1.214 | 2.238 | 0% [0.00, 0.31] | 73872 | 1.02 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 12.0 | 2.514 | 2.514 | 4.122 | 0% [0.00, 0.31] | 49248 | 1.19 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (100%) | 30.0 | 1.021 | 1.021 | 1.829 | 10% [0.00, 0.45] | 123120 | 0.03 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 18.0 | 1.214 | 1.214 | 2.238 | 0% [0.00, 0.31] | 73872 | 135.96 | 3.6 | — | 0 |
| `mf-bo` | 10/10 (100%) | 16.0 | 0.524 | 0.524 | 0.723 | 50% [0.19, 0.81] | 100896 | 39.59 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 30.0 | 0.449 | 0.449 | 0.622 | 80% [0.44, 0.97] | 123120 | 2.62 | 0.0 | — | 0 |

## 预先登记的比较

正面的中位数差异有利于治疗(低度真实评价/更低的遗憾,而真实评价测试从不计入更糟糕的治疗)。 `hit ±`是准确的对接标志计数(处理-只-仅以基线为标准命中). 在每个(预算、计量)家庭中调整的p。 这些测试是成对的,所以一对没有完成的细胞被扔到下面计算;手臂摘要被惩罚的悔恨是保持每一个尝试细胞的对应.

| 预算 | 计量 | 比较 | 捐款 | 无 | 中位数 diff | 95% CI | 击出 ± | p (霍尔姆语) | 拒绝 |
| --: | --- | --- | --- | --: | --: | --: | --: | --: | :--: |
| 10 | real_evaluations | 物理对他人 | 物理特征 | 10 | 0.000 | [0.000, 0.000] | 0-1 | 1.0000 | 没有 |
| 10 | real_evaluations | LLM -AL对 al | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 没有 |
| 10 | real_evaluations | mf-bo对纯波 | 多真实性 | 10 | 4.000 | [-4.000, 4.000] | 0-0 | 1.0000 | 没有 |
| 10 | real_evaluations | 纯波 | 积极学习与改进驱动BO | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 没有 |
| 10 | real_evaluations | llm-al vs 纯波 | LLM-协助AL与最强的非LLM Opimiser | 10 | 0.000 | [0.000, 0.000] | 2-0 | 1.0000 | 没有 |
| 10 | real_evaluations | 纯博对定行 | Bayesian 对固定设计的优化 | 10 | 0.000 | [0.000, 0.000] | 0-1 | 1.0000 | 没有 |
| 10 | 对不起 | 物理对他人 | 物理特征 | 10 | -1.512 | [-2.133, -0.548] | 0-1 | 1.0000 | 没有 |
| 10 | 对不起 | LLM -AL对 al | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 没有 |
| 10 | 对不起 | mf-bo对纯波 | 多真实性 | 10 | 0.023 | [-0.337, 0.171] | 0-0 | 1.0000 | 没有 |
| 10 | 对不起 | 纯波 | 积极学习与改进驱动BO | 10 | -0.043 | [-0.226, 0.019] | 1-0 | 1.0000 | 没有 |
| 10 | 对不起 | llm-al vs 纯波 | LLM-协助AL与最强的非LLM Opimiser | 10 | -0.043 | [-0.226, 0.060] | 2-0 | 1.0000 | 没有 |
| 10 | 对不起 | 纯博对定行 | Bayesian 对固定设计的优化 | 10 | 1.059 | [0.299, 1.585] | 0-1 | 0.0352 | 对 |
| 15 | real_evaluations | 物理对他人 | 物理特征 | 10 | -2.500 | [-3.000, 0.000] | 0-1 | 1.0000 | 没有 |
| 15 | real_evaluations | LLM -AL对 al | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 没有 |
| 15 | real_evaluations | mf-bo对纯波 | 多真实性 | 10 | 5.000 | [-5.000, 5.000] | 1-2 | 0.9668 | 没有 |
| 15 | real_evaluations | 纯波 | 积极学习与改进驱动BO | 10 | 0.000 | [-1.500, 0.000] | 0-3 | 1.0000 | 没有 |
| 15 | real_evaluations | llm-al vs 纯波 | LLM-协助AL与最强的非LLM Opimiser | 10 | 0.000 | [-1.500, 0.000] | 1-3 | 1.0000 | 没有 |
| 15 | real_evaluations | 纯博对定行 | Bayesian 对固定设计的优化 | 10 | 0.000 | [0.000, 0.000] | 4-0 | 1.0000 | 没有 |
| 15 | 对不起 | 物理对他人 | 物理特征 | 10 | -1.321 | [-2.186, 0.000] | 0-1 | 1.0000 | 没有 |
| 15 | 对不起 | LLM -AL对 al | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 没有 |
| 15 | 对不起 | mf-bo对纯波 | 多真实性 | 10 | 0.035 | [-0.078, 0.068] | 1-2 | 1.0000 | 没有 |
| 15 | 对不起 | 纯波 | 积极学习与改进驱动BO | 10 | -0.232 | [-0.716, 0.000] | 0-3 | 1.0000 | 没有 |
| 15 | 对不起 | llm-al vs 纯波 | LLM-协助AL与最强的非LLM Opimiser | 10 | -0.089 | [-0.716, 0.000] | 1-3 | 1.0000 | 没有 |
| 15 | 对不起 | 纯博对定行 | Bayesian 对固定设计的优化 | 10 | 0.826 | [0.442, 1.323] | 4-0 | 0.0117 | 对 |
| 30 | real_evaluations | 物理对他人 | 物理特征 | 10 | -2.000 | [-6.500, 0.000] | 0-0 | 1.0000 | 没有 |
| 30 | real_evaluations | LLM -AL对 al | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 0-0 | 1.0000 | 没有 |
| 30 | real_evaluations | mf-bo对纯波 | 多真实性 | 10 | -14.000 | [-14.000, 14.000] | 0-3 | 1.0000 | 没有 |
| 30 | real_evaluations | 纯波 | 积极学习与改进驱动BO | 10 | -12.000 | [-18.000, -9.000] | 0-8 | 1.0000 | 没有 |
| 30 | real_evaluations | llm-al vs 纯波 | LLM-协助AL与最强的非LLM Opimiser | 10 | -12.000 | [-18.000, -9.000] | 0-8 | 1.0000 | 没有 |
| 30 | real_evaluations | 纯博对定行 | Bayesian 对固定设计的优化 | 10 | 0.000 | [0.000, 0.000] | 7-0 | 1.0000 | 没有 |
| 30 | 对不起 | 物理对他人 | 物理特征 | 10 | -1.277 | [-2.202, 0.000] | 0-0 | 1.0000 | 没有 |
| 30 | 对不起 | LLM -AL对 al | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 0-0 | 1.0000 | 没有 |
| 30 | 对不起 | mf-bo对纯波 | 多真实性 | 10 | -0.059 | [-0.126, 0.003] | 0-3 | 1.0000 | 没有 |
| 30 | 对不起 | 纯波 | 积极学习与改进驱动BO | 10 | -0.859 | [-0.993, -0.350] | 0-8 | 1.0000 | 没有 |
| 30 | 对不起 | llm-al vs 纯波 | LLM-协助AL与最强的非LLM Opimiser | 10 | -0.859 | [-0.993, -0.350] | 0-8 | 1.0000 | 没有 |
| 30 | 对不起 | 纯博对定行 | Bayesian 对固定设计的优化 | 10 | 0.420 | [0.247, 1.002] | 7-0 | 0.0059 | 对 |

## 关于研究问题的裁决

At budget 10: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. At budget 15: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. At budget 30: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. Per the pre-registered decision rule the research question is answered by this llm-al vs al row on the primary endpoint per budget; the null (H0) stands wherever a test fails to reject. Ablation rows: al-physics vs al isolates the physics features, mf-bo vs pure-bo isolates multi-fidelity.

## 绕行

- the task's multi-fidelity arm is realised as the E15-06 co-kriging arm (run_bo multi_fidelity=True) rather than an MF variant of the AL arm, so the MF ablation is a clean single-factor swap against pure-bo
- 物理特征在运动级别上作为安装的代用坐标(feturized GP在同一回圈)输入,这是运动可以消耗它们的地方;E15-04适配质量比较仍然是精细的仪器.
- E14C-03适应性引用被实现为被拖动的钩子(循环被卡住时呼叫,每个单元格被封住),E15-08页描述为要添加的钩子相同的语义.
- one case, not several: the ladder case with an independent analytic truth and a registered feature set is the only contract that supports all six arms; per-protocol a single case is a single sample set and its verdicts stay local to it
- RUN DEVIATION: the live provider is 'qwen3.8-flash-next' (kind openai_compat), not the protocol-pinned 'deepseek-flash' — the execution environment carries no credentials for the pinned provider; the ledger's 130-call and $1.50 hard stops bind the substitute all the same, and the self-hosted endpoint bills no per-token API price, so settled USD is the truth at zero
- RUN DEVIATION: live per-reply budget 6000 tokens (protocol 400) and per-cell token budget 144000 — the live provider is a reasoning model whose thinking span alone exceeds the protocol's budget, which was pinned for a non-reasoning model; every protocol cap that binds what the arm buys (calls per cell, proposals per call) is unchanged

## LLM会计

The live arm scheduled **82 hook calls** and settled **100 provider completions** on the ledger (`benchmarks/results/e15/llm_ledger.jsonl`; 18 were schema-repair retries, each capped by the cell meter and the campaign ledger alike) against the approved ceiling of 130 calls / 1.50 USD — 63% of the call ceiling. Structured-output failures counted at the state: 34; proposals accepted after clamping: 192; of those adopted as improvements: 2.

Tokens:70,309 in,466,758出局-替代模型是一个推理模型,其思维跨度被记为产出,在6000符号被记录为偏差的每个复制人增加的预算下. LLM墙上时间2940横跨竞选,29.4平均每个供应商完成. 每个电话都可以从`benchmarks/results/e15/cassettes`的磁带中重播。

解决了**0.0000 USD**与1.50 USD的上限:替代提供商的价格行为零,所以分类账以"零"来结算真理——而且其保留地也为零,定价相同,所以美元上限从未有任何可拒绝的;呼叫天花板看到了82钩(100分类账结算)130,协议的每个细胞钩盖先结束每个单元格. 如果被绑定的提供者(`deepseek-flash`)按被绑定的价格回了同样的提示,则上限——作为缓存误记的每一个输入符号记账——将是**0.5812 USD**,远远在核准的上限之内;这个数字是假设的,而不是花.
