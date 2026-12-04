# 实验的设计

优化运动将其预算用在它开始的几个点上:一个安装在笨拙设计上的代用设备在它重要之处是错误的,一个填充空间的设计废物评价却一无所获。 E15-02涵盖这一第一步骤——抽样战略、对其判断的标准以及支付费用的预算。 计划设计与运行设计不同:设计是*计划、充电、储存*,

`orbitopt.science.design` plans designs, `orbitopt.science.sampling` draws the
points and scores them, and every design is a schema-checked artifact
(`scientific-design-1.0.json`). Like the rest of `orbitopt.science`, both are
standard library plus `jsonschema`.

## 样本

每个采样器都是`f(n, dims, seed) -> tuple[Point, ...]`在单位立方体`[0, 1) ** dims`,所以一个设计可以跨模型,范围不同. 五者皆为定种.

| 名称 | 规则 | 它的保证 |
|---|---|---|
| `uniform` | 独立制服画. | 没什么——这是其他人必须打破的基线。 |
| `lhs` | Latin hypercube: one point per level of every one-dimensional grid. | 仅在每个输入中进行分层;不在一个维度中进行分组。 |
| `stratified` | `k ** dims` strata with one point per stratum (Latin hypercube for the remainder). | 设计尺寸套装的分辨率统一覆盖。 |
| `sobol` | Sobol' 低离散序列,由种子数位转移. | 安乔里德网覆盖:第一个`2 ** m`点数在每一个一维的`2 ** m`网格的每个盒子中都给出了准确的一分. |
| `adaptive` | 从集合中心开始 贪得无厌 | 游泳池允许的最大最小分离量进行点数。 |

`SAMPLERS`和`SPACE_FILLING_SAMPLERS`命名它们;`validate_sampler`在绘制设计前拒绝其他任何内容,所以一个打字失败而不是默默地规划不同的实验. Sobol' 被列表到 8 维度,其位数通过 2048 - 点上限(`MAX_POINTS`),每个采样者都分享这个上限,因为差异在 `n` 中是四极的.

## 两项标准

`space_filling_metrics` scores a design with `min_distance` (the closest pair —
larger is better, zero for two coincident points) and `discrepancy`, the anchored
L2 star discrepancy (smaller is better). The discrepancy is evaluated in closed
form; the tests re-derive it two ways: exact piecewise integration of the
defining integral, and a comparison against
`scipy.stats.qmc.discrepancy(..., method="L2-star")`, which agrees to about
`1e-15`. Sobol' is likewise cross-checked against `scipy.stats.qmc.Sobol` and
matches point for point for 1–8 dimensions.

Averaged over four seeds (`D*` = discrepancy; mean of seeds 1–4):

| 形状 | 标准 | `uniform` | `lhs` | `stratified` | `sobol` | `adaptive` |
|---|---|---|---|---|---|---|
| 16 × 1 | 分钟距离 | 0.0016 | 0.0200 | 0.0200 | 0.0625 | 0.0625 |
| 16 × 1 | `D*` | 0.0888 | 0.0263 | 0.0263 | 0.0361 | 0.0354 |
| 32 × 3 | 分钟距离 | 0.0504 | 0.0842 | 0.1024 | 0.1036 | 0.3228 |
| 32 × 3 | `D*` | 0.0480 | 0.0311 | 0.0326 | 0.0315 | 0.0518 |
| 32 × 5 | 分钟距离 | 0.2178 | 0.2131 | 0.2428 | 0.3604 | 0.6466 |
| 32 × 5 | `D*` | 0.0332 | 0.0239 | 0.0271 | 0.0201 | 0.0362 |

二事数明说. 一个拉丁超立方体控制一维的预测,而不是点之间的距离:它的最小分离在1和3维度中随机跳动,在5中失去. 而贪婪的max-min设计则以不一致的价格购买其分离——当代孕者的错误被最大的空隙设定时,它是正确的工具,当量覆盖时,则是错误的工具.

## 预算是第一

设计参照`SamplingBudget`:最大评价次数和已经花费多少. `plan_initial_design`叫`reserve` *在此之前*,它叫采样机,所以不符合`SamplingBudgetExceededError`的设计被拒绝,一无所获——没有部分设计,也没有信用抽样. 预算不是通过询问而变异的.

`SamplingBudget.from_meter`取任何E14C-05评价表,即耦合点:在运行时间内拒绝评价的同一计数器也大小于初始设计,设计记录了它所抽取的预算. `evaluate_design`然后每点收取一个计数器的评分,在达到津贴时用`EvaluationBudgetExceeded`停止,留下标注合同本身拒绝——外出输入,忠诚不匹配,参差不一——未收费,并在`refused`中报告.

## 设计记录

`plan_initial_design(case, sampler, n=..., seed=..., budget=...)`返回`InitialDesign`. 它的`points`既携带单元-立方座标,也携带它们所映射的契约输入:每个坐标跨过字段申报的界限,一个`integer`字段取其中最近的整数,数值记录在字段自己的单位和SI中,与运行记录完全一致. 域名检查在设计时运行,因此一个映射错误会失败计划,而不是在评估者内部表面.

```python
import orbitopt.science as sci
from orbitopt.agent.experiments import ArtifactStore

store = ArtifactStore("runs")
budget = sci.SamplingBudget(64)
design = sci.plan_initial_design("e15.heat-1d-steady", "sobol", seed=7, budget=budget)
design.metrics.min_distance, design.metrics.discrepancy      # 0.2237, 0.0173
stored = sci.store_design(design, store)                     # writes the artifact
sweep = sci.evaluate_design(stored, store)                   # 40 runs, 40 evaluations
```

`store_design`拒绝破坏其计划或命名未知采样机的设计. 其`design_id`为店内内容地址;`digest()`为设计*内容*的罐装文摘,原产地被移除,所以两项计划同一设计的运动,即使计划时间相隔一毫秒,也同意这个数字. `load_design`在返程途中重新验证.

## 录音设计

`benchmarks/bench_e15_02_initial_designs.py`计划,存储和扫码每E15-01案例一个设计,并将结果记录在`benchmarks/results/e15/`之下,四个设计文物在`designs/`. 与`python benchmarks/bench_e15_02_initial_designs.py`重播;录制种子为7.

| 大小写 | 样本 | `n` | 分钟距离 | `D*` | 充电 | 拒绝 |
|---|---|---|---|---|---|---|
| `e15.heat-1d-steady` | `sobol` | 40 | 0.2237 | 0.0173 | 40 | 0 |
| `e15.poisson-unit-square` | `lhs` | 16 | 0.0183 | 0.0245 | 16 | 0 |
| `e15.quadrature-sine` | `stratified` | 24 | 0.0980 | 0.0423 | 24 | 0 |
| `e15.surrogate-hohmann-dv` | `adaptive` | 16 | 0.2490 | 0.0829 | 16 | 9 |

The surrogate case is the interesting one: its contract declares a fitted range
that the input box does not encode, so nine of the sixteen points are refused by
the contract and not charged — the budget records seven evaluations for a
sixteen-point design. E15-03 onward picks up from these designs.
