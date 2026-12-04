# E15-10基准与放大运动:LLM是否有助于保存真实的模拟?.

Protocol `e15-10/v1` (`sha256:3fca4ed9a6f2228f`, frozen 2026-11-29T00:00:00Z). Case `e15.heat-1d-phase`, output `T_mid`, ladder `fdm-coarse`, `fdm-mid`, `fdm-fine`; the top rung costs 4104 flop_estimate per evaluation, about 30x the coarsest rung — the expensive-evaluation regime of the question. Regret target 0.5 K; analytic optimum 331.2050 K.

Arms: `fixed-doe`, `pure-bo`, `mf-bo`, `al`, `llm-al`, `al-physics`. Budgets are equal real-evaluation equivalents [10, 15, 30] on one shared master LHS per (budget, seed); seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Statistics are E14C-08 v4: one exact one-sided Wilcoxon per (comparison, budget, metric) over the declared seeds, Holm within (budget, metric), paired-bootstrap median difference CI (10000 resamples, seed 1410), Clopper-Pearson hit rates, no pooling across budgets, alpha 0.05. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt git 8f69615, total 0 s.

## LLM成本门

**LIVE — the LLM arm ran under the user-confirmed ceiling.**

llm-al臂在Ledger硬车站(Ledger:basics/e 14 _ llm.py Ledger)下进行现场提供者呼叫;表格载有固定使用量,而不是估计.

## 内容摘要

*中间遗憾* 平均只表示提出推荐的单元格,所以它总是与它所附带条件的*完成* 列一起旅行;*被处罚的平均值* 向每一个试图但不完整的单元格收取该预算所看到的最糟糕的遗憾,这是一只手臂由于在最难的种子上失败而无法改进的数. 一个有大门的团体不是企图。 *适合转弯。*计数符合回收层必须替换(E15C-04).

### Budget 10 top-rung evaluations

| 手臂 | 已完成 | 实值中值 | 表示遗憾( K) | 受罚平均值(K) | 最坏情况(K) | hit rate [95% CP] | 中间浮点数 | 中值墙壁(s) | 表示 LLM电话 | LLM USD | 适合转弯。 |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 10.0 | 1.011 | 1.011 | 2.505 | 10% [0.00, 0.45] | 41040 | 1.20 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 10.0 | 2.289 | 2.289 | 4.064 | 0% [0.00, 0.31] | 41040 | 1.57 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (100%) | 10.0 | 1.697 | 1.697 | 2.663 | 10% [0.00, 0.45] | 41040 | 0.02 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 10.0 | 0.992 | 0.992 | 2.505 | 20% [0.03, 0.56] | 41040 | 65.18 | 1.4 | — | 0 |
| `mf-bo` | 10/10 (100%) | 6.0 | 0.805 | 0.805 | 1.153 | 0% [0.00, 0.31] | 40984 | 23.98 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 10.0 | 0.769 | 0.769 | 0.980 | 0% [0.00, 0.31] | 41040 | 0.99 | 0.0 | — | 0 |

### Budget 15 top-rung evaluations

| 手臂 | 已完成 | 实值中值 | 表示遗憾( K) | 受罚平均值(K) | 最坏情况(K) | hit rate [95% CP] | 中间浮点数 | 中值墙壁(s) | 表示 LLM电话 | LLM USD | 适合转弯。 |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 15.0 | 0.966 | 0.966 | 1.904 | 20% [0.03, 0.56] | 61560 | 1.24 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 12.0 | 2.117 | 2.117 | 3.325 | 10% [0.00, 0.45] | 49248 | 1.54 | 0.0 | — | 1 |
| `fixed-doe` | 10/10 (100%) | 15.0 | 1.478 | 1.478 | 2.387 | 10% [0.00, 0.45] | 61560 | 0.02 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 15.0 | 0.910 | 0.910 | 1.904 | 30% [0.07, 0.65] | 61560 | 115.81 | 3.2 | — | 0 |
| `mf-bo` | 10/10 (100%) | 10.0 | 0.579 | 0.579 | 0.753 | 40% [0.12, 0.74] | 61496 | 22.06 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 15.0 | 0.574 | 0.574 | 0.809 | 50% [0.19, 0.81] | 61560 | 1.26 | 0.0 | — | 0 |

### Budget 30 top-rung evaluations

| 手臂 | 已完成 | 实值中值 | 表示遗憾( K) | 受罚平均值(K) | 最坏情况(K) | hit rate [95% CP] | 中间浮点数 | 中值墙壁(s) | 表示 LLM电话 | LLM USD | 适合转弯。 |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `al` | 10/10 (100%) | 18.0 | 1.214 | 1.214 | 2.238 | 0% [0.00, 0.31] | 73872 | 1.02 | 0.0 | — | 0 |
| `al-physics` | 10/10 (100%) | 12.0 | 2.514 | 2.514 | 4.122 | 0% [0.00, 0.31] | 49248 | 1.19 | 0.0 | — | 0 |
| `fixed-doe` | 10/10 (100%) | 30.0 | 1.021 | 1.021 | 1.829 | 10% [0.00, 0.45] | 123120 | 0.03 | 0.0 | — | 0 |
| `llm-al` | 10/10 (100%) | 18.0 | 1.214 | 1.214 | 2.238 | 0% [0.00, 0.31] | 73872 | 135.96 | 3.6 | — | 0 |
| `mf-bo` | 10/10 (100%) | 16.0 | 0.524 | 0.524 | 0.723 | 50% [0.19, 0.81] | 100896 | 39.59 | 0.0 | — | 0 |
| `pure-bo` | 10/10 (100%) | 30.0 | 0.449 | 0.449 | 0.622 | 80% [0.44, 0.97] | 123120 | 2.62 | 0.0 | — | 0 |

## 预先登记的比较

正面的中位数差异有利于治疗(负面真实评价/较低的遗憾,而真实评价测试从不计入更糟糕的治疗)。 `hit ±`是准确的配对标志计数(只处理 - 仅基线命中). 在每个(预算、计量)家庭内调整的p。 这些测试是成对的,所以一对没有完成的细胞被扔到下面并被计算;手臂摘要被惩罚的悔恨是保持每一个尝试细胞的对应.

| 预算 | 计量 | 比较 | 捐款 | 无 | 中位数 diff | 95% CI | 击出 ± | p (霍尔姆语) | 拒绝 |
| --: | --- | --- | --- | --: | --: | --: | --: | --: | :--: |
| 10 | real_evaluations | 物理对他人 | 物理特征 | 10 | 0.000 | [0.000, 0.000] | 0-1 | 1.0000 | 无 |
| 10 | real_evaluations | LLM-AL vs al (英语). | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 无 |
| 10 | real_evaluations | mf-bo对纯波 | 多真实性 | 10 | 4.000 | [-4.000, 4.000] | 0-0 | 1.0000 | 无 |
| 10 | real_evaluations | 纯波 | 积极学习与改进驱动BO | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 无 |
| 10 | real_evaluations | llm-al对纯波 | LLM-协助AL对最强非LLM Opimiser. | 10 | 0.000 | [0.000, 0.000] | 2-0 | 1.0000 | 无 |
| 10 | real_evaluations | 纯博对固定行为 | 贝叶西亚优化于固定设计 | 10 | 0.000 | [0.000, 0.000] | 0-1 | 1.0000 | 无 |
| 10 | 遗憾 | 物理对他人 | 物理特征 | 10 | -1.512 | [-2.133, -0.548] | 0-1 | 1.0000 | 无 |
| 10 | 遗憾 | LLM-AL vs al (英语). | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 无 |
| 10 | 遗憾 | mf-bo对纯波 | 多真实性 | 10 | 0.023 | [-0.337, 0.171] | 0-0 | 1.0000 | 无 |
| 10 | 遗憾 | 纯波 | 积极学习与改进驱动BO | 10 | -0.043 | [-0.226, 0.019] | 1-0 | 1.0000 | 无 |
| 10 | 遗憾 | llm-al对纯波 | LLM-协助AL对最强非LLM Opimiser. | 10 | -0.043 | [-0.226, 0.060] | 2-0 | 1.0000 | 无 |
| 10 | 遗憾 | 纯博对固定行为 | 贝叶西亚优化于固定设计 | 10 | 1.059 | [0.299, 1.585] | 0-1 | 0.0352 | 对 |
| 15 | real_evaluations | 物理对他人 | 物理特征 | 10 | -2.500 | [-3.000, 0.000] | 0-1 | 1.0000 | 无 |
| 15 | real_evaluations | LLM-AL vs al (英语). | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 无 |
| 15 | real_evaluations | mf-bo对纯波 | 多真实性 | 10 | 5.000 | [-5.000, 5.000] | 1-2 | 0.9668 | 无 |
| 15 | real_evaluations | 纯波 | 积极学习与改进驱动BO | 10 | 0.000 | [-1.500, 0.000] | 0-3 | 1.0000 | 无 |
| 15 | real_evaluations | llm-al对纯波 | LLM-协助AL对最强非LLM Opimiser. | 10 | 0.000 | [-1.500, 0.000] | 1-3 | 1.0000 | 无 |
| 15 | real_evaluations | 纯博对固定行为 | 贝叶西亚优化于固定设计 | 10 | 0.000 | [0.000, 0.000] | 4-0 | 1.0000 | 无 |
| 15 | 遗憾 | 物理对他人 | 物理特征 | 10 | -1.321 | [-2.186, 0.000] | 0-1 | 1.0000 | 无 |
| 15 | 遗憾 | LLM-AL vs al (英语). | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 1-0 | 1.0000 | 无 |
| 15 | 遗憾 | mf-bo对纯波 | 多真实性 | 10 | 0.035 | [-0.078, 0.068] | 1-2 | 1.0000 | 无 |
| 15 | 遗憾 | 纯波 | 积极学习与改进驱动BO | 10 | -0.232 | [-0.716, 0.000] | 0-3 | 1.0000 | 无 |
| 15 | 遗憾 | llm-al对纯波 | LLM-协助AL对最强非LLM Opimiser. | 10 | -0.089 | [-0.716, 0.000] | 1-3 | 1.0000 | 无 |
| 15 | 遗憾 | 纯博对固定行为 | 贝叶西亚优化于固定设计 | 10 | 0.826 | [0.442, 1.323] | 4-0 | 0.0117 | 对 |
| 30 | real_evaluations | 物理对他人 | 物理特征 | 10 | -2.000 | [-6.500, 0.000] | 0-0 | 1.0000 | 无 |
| 30 | real_evaluations | LLM-AL vs al (英语). | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 0-0 | 1.0000 | 无 |
| 30 | real_evaluations | mf-bo对纯波 | 多真实性 | 10 | -14.000 | [-14.000, 14.000] | 0-3 | 1.0000 | 无 |
| 30 | real_evaluations | 纯波 | 积极学习与改进驱动BO | 10 | -12.000 | [-18.000, -9.000] | 0-8 | 1.0000 | 无 |
| 30 | real_evaluations | llm-al对纯波 | LLM-协助AL对最强非LLM Opimiser. | 10 | -12.000 | [-18.000, -9.000] | 0-8 | 1.0000 | 无 |
| 30 | real_evaluations | 纯博对固定行为 | 贝叶西亚优化于固定设计 | 10 | 0.000 | [0.000, 0.000] | 7-0 | 1.0000 | 无 |
| 30 | 遗憾 | 物理对他人 | 物理特征 | 10 | -1.277 | [-2.202, 0.000] | 0-0 | 1.0000 | 无 |
| 30 | 遗憾 | LLM-AL vs al (英语). | LLM援助 | 10 | 0.000 | [0.000, 0.000] | 0-0 | 1.0000 | 无 |
| 30 | 遗憾 | mf-bo对纯波 | 多真实性 | 10 | -0.059 | [-0.126, 0.003] | 0-3 | 1.0000 | 无 |
| 30 | 遗憾 | 纯波 | 积极学习与改进驱动BO | 10 | -0.859 | [-0.993, -0.350] | 0-8 | 1.0000 | 无 |
| 30 | 遗憾 | llm-al对纯波 | LLM-协助AL对最强非LLM Opimiser. | 10 | -0.859 | [-0.993, -0.350] | 0-8 | 1.0000 | 无 |
| 30 | 遗憾 | 纯博对固定行为 | 贝叶西亚优化于固定设计 | 10 | 0.420 | [0.247, 1.002] | 7-0 | 0.0059 | 对 |

## 关于研究问题的裁决

At budget 10: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. At budget 15: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. At budget 30: llm-al vs al does not reject (Holm p 1.0000) — a **tie reported in full**, exactly the negative result the protocol promises to keep. Per the pre-registered decision rule the research question is answered by this llm-al vs al row on the primary endpoint per budget; the null (H0) stands wherever a test fails to reject. Ablation rows: al-physics vs al isolates the physics features, mf-bo vs pure-bo isolates multi-fidelity.

## 绕行

- the task's multi-fidelity arm is realised as the E15-06 co-kriging arm (run_bo multi_fidelity=True) rather than an MF variant of the AL arm, so the MF ablation is a clean single-factor swap against pure-bo
- 物理特征在运动级别上输入为安装的代位坐标(feturized GP在同一环中),这是运动可以消耗它们的地方;E15-04适配质量比较仍然是精细的仪器.
- E14C-03适应性引用实现为悬钩子(循环卡住时呼叫,每个单元格封盖),E15-08页描述为要添加的钩子的同一种语义.
- one case, not several: the ladder case with an independent analytic truth and a registered feature set is the only contract that supports all six arms; per-protocol a single case is a single sample set and its verdicts stay local to it
- RUN DEVIATION: the live provider is 'qwen3.8-flash-next' (kind openai_compat), not the protocol-pinned 'deepseek-flash' — the execution environment carries no credentials for the pinned provider; the ledger's 130-call and $1.50 hard stops bind the substitute all the same, and the self-hosted endpoint bills no per-token API price, so settled USD is the truth at zero
- RUN DEVIATION: live per-reply budget 6000 tokens (protocol 400) and per-cell token budget 144000 — the live provider is a reasoning model whose thinking span alone exceeds the protocol's budget, which was pinned for a non-reasoning model; every protocol cap that binds what the arm buys (calls per cell, proposals per call) is unchanged

## LLM会计

活臂预定**82钩呼叫**并在分类账上结算**100 供应商完成**(`benchmarks/results/e15/llm_ledger.jsonl`;18是计划维修的复机,每个复机都由细胞计数器和运动分类账封顶),而核定的上限为130调用/1.50 USD-63调用上限的%. 结构化输出失败在州内计算:34;夹击后接受的建议:192;通过改进的建议:2.

Tokens:70,309 in,466,758 out——替代模型是一个推理模型,其思维跨度被记为产出,在6000符号记录为偏差的每个复制预算下. LLM墙时间2940横跨竞选,29.4平均每个供应商完成. 每个电话都可以从`benchmarks/results/e15/cassettes`的磁带中重播。

和解用**0.0000 USD**与1.50 USD的上限:替代提供者的价格行为零,所以分类账以零结算真相——并且它的预订也为零,定价相同,所以美元上限从未有任何拒绝;呼叫上限看到82钩(100分类账结算)130,协议的每个细胞钩盖先结束每个单元格. 如果被绑定的提供者(`deepseek-flash`)按被绑定的价格回答同样的提示,则上限——作为缓存错记记的每一个输入符号——将是**0.5812 USD**,远远在核准的上限之内;这个数字是假设的,而不是花费的.
