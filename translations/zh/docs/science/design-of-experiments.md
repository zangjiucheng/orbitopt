# 实验的设计

优化运动将其预算用在它开始的几个点上:一个安装在发光设计上的代用设备在它重要之处是错误的,一个填充空间的设计废物评价却一无所获。 E15-02涵盖这一第一行——抽样战略、判断标准以及支付费用的预算。 计划设计与运行设计不同:设计为*计划、充电、储存*,

`orbitopt.science.design` plans designs, `orbitopt.science.sampling` draws the
points and scores them, and every design is a schema-checked artifact
(`scientific-design-1.0.json`). Like the rest of `orbitopt.science`, both are
standard library plus `jsonschema`.

## 样本

每个采样器都是`f(n, dims, seed) -> tuple[Point, ...]` 在单位立方体中`[0, 1) ** dims`,所以一个设计是可移植的,跨越模型,射程不同. 所有五个都对某一个种子具有决定性意义。

| 名称 | 规则 | 它的保证 |
|---|---|---|
| `uniform` | 独立制服画. | 没什么——这是其他人必须打破的基线。 |
| `lhs` | 拉丁超立方体:每个一维网格每平方位取一分. | 仅在每个投入中进行分层;不在一个维度中进行分组。 |
| `stratified` | `k ** dims`平面,每层取一分(其余为拉丁超立方体). | 设计大小套装的分辨率统一覆盖。 |
| `sobol` | Sobol'低分辨序列,由种子数位相移. | Anchored-net覆盖:第一个`2 ** m`点数在每一个一维`2 ** m`网格的每个盒子中都精确地放出一分. |
| `adaptive` | 贪得无厌 从集合中心开始 | 池子允许的最大最小分出值进行点数. |

`SAMPLERS`和`SPACE_FILLING_SAMPLERS`取出名字;`validate_sampler`在绘制出设计前拒绝其他任何内容,所以一个打字失败而不是默默地规划出不同的实验. Sobol' 被列表为 8 维度, 其位数通过 2048- 点上限( `MAX_POINTS` ) , 每个采样者共享这个上限, 因为差异在 `n` 中为四相。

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

数字上说两句话 一个拉丁超立方体控制了一维的预测,而不是点之间的距离:其最小的分离在1和3维度中随机击出并失去在5. 而贪婪的Max-min设计则以相差价购买其分离——当被取而代之的错误被最大的空隙所设定时,它是正确的工具,而当量覆盖被设定时,它是错误的工具.

## 预算第一

以 `SamplingBudget` 设计:最大评价次数和已经花费多少。 `plan_initial_design`叫`reserve` *在此之前*,它叫采样机,所以不符合`SamplingBudgetExceededError`的设计被拒绝而一无所用——没有部分设计,也没有信用抽样. 预算不是因问而变.

`SamplingBudget.from_meter`取出任何E14C-05评价计分器,即相接点:在运行时间内拒绝评价的同个计分器也大小于初始设计,并有设计记录它被比对的预算. `evaluate_design`再向每分一分的测量计费,在达到津贴时用`EvaluationBudgetExceeded`停止,并留点合同本身拒绝——一种外出输入,一种忠诚不匹配,一种不一致的引用——未收费,并在`refused`中报告.

## 设计记录

`plan_initial_design(case, sampler, n=..., seed=..., budget=...)`返回了`InitialDesign`. 其`points`既携带单元-立方座标,也携带所映射的合同输入:每个坐标都伸展到所申报的字段界限上,一个`integer`字段取出其中最接近的整数,其值记录在所记录的字段所属单位和SI中,与运行记录完全一致. 域名检查在设计时运行,所以一个映射错误会失败计划,而不是在评估者内部出场.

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

`store_design`拒绝打破其计划或命名未知采样器的设计. 其`design_id`为店内内容地址;`digest()`为设计*内容*被取出原地的克能文文文摘取出,因此两项计划同一设计的运动即使计划了相隔一毫秒的编号也同意了. `load_design`在回程途中重新验证.

## 录音设计

`benchmarks/bench_e15_02_initial_designs.py`计划,存储并扫描每E15-01病例一款设计,并将结果记录在`benchmarks/results/e15/`下,四款设计文物在`designs/`. 与`python benchmarks/bench_e15_02_initial_designs.py`重跑;收录的种子为7.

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
