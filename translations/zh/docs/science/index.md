# 科学实验

`orbitopt.science`将模拟模型置于合同之下,然后与其进行任何实验:与单位申报投入和产出,订定忠诚阶梯,一次评价的预期成本,以及独立的参考解决方案. 每个评价都成为[experiment store](../agent/experiments.md)的出处记录,所以一场运动不仅可以问"解决了什么最好",还可以问"每个评价的成本是什么"——问题E15在于:评价昂贵时,LLM指导是否赢得了它的保持?

| 页次 | |
|---|---|
| [Experiment contract](experiment-contract.md) | 模型和记录计划,单位,忠诚,成本和证明人调查. |
| [Design of experiments](design-of-experiments.md) | 抽样战略、空间填充标准以及支付初步设计费用的预算。 |
| [Surrogate models](surrogates.md) | 元器件登记:与独立的测试集相对应/预测有不确定性、交叉验证和校准。 |
| [Physics-informed features](physics-features.md) | 工程设计坐标和物理限制 模型不得与同一行的原始输入相矛盾,得分。 |
| [Multi-fidelity optimisation](multi-fidelity.md) | 跨越忠诚的阶梯和成本意识的贝叶斯优化,与单一的忠诚BO在一项共同预算中相对应. |
| [Uncertainty quantification](uncertainty.md) | 通过一个案例宣传输入分布,从参数差异中分割代位,测量覆盖,交叉检查Sobol. |
| [Autonomous experiment selection](autonomous-experiment-selection.md) | 通过收益,信息和成本来选择下一个实验的运动,根据自己的标准而停止,记录每一个决定. |
| [Expensive-evaluation ablation](expensive-evaluation-ablation.md) | 预先登记的E15的六臂膨胀问题本身——以及LLM臂在天花板确定之前所持有的费用门. |
| [Experiment Artifact Standard](experiment-artifact-standard.md) | 严格的RFC 8259文物,`null`与状态配对,执行它的序列器,CI检查. |

## 重演和基准结果

Open **Optimize → Library → Science studies** from a repository checkout to
replay the four starter cases against the recorded surrogate benchmark. Follow the
[desktop walkthrough](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/studio.md#replay-a-science-case).

The [expensive-evaluation ablation](../benchmarks/e15_10_benchmark_ablation.md)
compares five measured methods on the three-mesh conduction case. The
LLM-assisted arm is recorded as `not_run`, so its effect on evaluation
cost remains unmeasured. Its follow-up, the
[acquisition ablation](../benchmarks/e15c_05_acquisition_ablation.md), traces
why the information-driven arms lost: the physics features improved prediction
and destroyed the ranking signal, and the early-stop rule was a second,
independent leak.

[E15C generalization benchmark](../benchmarks/e15c_06_generalization.md)比较了窗内、全域和转移样本上的渗漏审计特征集。 其E15C-11后续,[surrogate cost and generalization benchmark](../benchmarks/e15c_11_surrogate_cost_generalization.md),在封闭式无线面板上开具全端对端成本(模拟,代装,购置),并保持比较渗漏.

## 从Python

```python
import orbitopt.science as sci
from orbitopt.agent.experiments import ArtifactStore

store = ArtifactStore("runs")
heat = sci.case("e15.heat-1d-steady")
run = sci.run_experiment(heat, store)             # canonical inputs, lowest fidelity
run.cost.wall_time_s                              # measured, not estimated
run.reference_check.passed                        # checked against the closed form
```

`orbitopt.science` needs only the base install: the contracts, records and the
four starter cases are standard library plus `jsonschema`. The surrogate registry in
`orbitopt.science.surrogates` and the feature layer in
`orbitopt.science.physics_features` need `numpy` and `scipy`
(`orbitopt[solvers]`) and are re-exported lazily from the package.
