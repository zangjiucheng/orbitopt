# 科学实验

`orbitopt.science`将模拟模型置于一项合同之下,然后与其进行实验:与单位申报投入和产出、订购的忠诚梯子、一项评价的预期成本以及独立的参考解决方案。 每个评价都成为[experiment store](../agent/experiments.md)的出处记录,所以一场运动不仅可以问出"什么解决得最好",还可以问出"每个评价的成本是什么"——问题E15在于:评价昂贵时,LLM指导是否赢得了它的保持?

| 页次 | |
|---|---|
| [Experiment contract](experiment-contract.md) | 模型和记录计划,单位,忠诚,成本和证明人查询. |
| [Design of experiments](design-of-experiments.md) | 抽样战略、空间填充标准和支付初步设计费用的预算。 |
| [Surrogate models](surrogates.md) | 元器件登记:与一个独立的测试集相匹配/预测,具有不确定性,交叉验证和校准. |
| [Physics-informed features](physics-features.md) | 工程设计坐标和物理限制 模型不得相矛盾,得分与同行的原始输入相矛盾. |
| [Multi-fidelity optimisation](multi-fidelity.md) | 跨越忠贞的阶梯和成本意识的贝叶斯优化,与单一忠贞BO在一个共享预算下相抗衡. |
| [Multi-fidelity orbital promotion](orbital-promotion.md) | a J2-在开普勒忠诚度传播了轨道病例,将最佳候选人提升到RK4+J2,由每个阶段的预算固定下来. |
| [Qualification on holdouts](qualification.md) | 预先登记的准确性和成本门,域外拒绝,并公布升级实验的负结果. |
| [Uncertainty quantification](uncertainty.md) | 通过一个大小写来宣传输入分布,从参数差异中分出代词,测量覆盖度,交叉检查Sobol. |
| [Autonomous experiment selection](autonomous-experiment-selection.md) | 通过收益,信息和成本来选择下个实验的运动,根据自己的标准而停止,并记录每一个决定. |
| [Bounded scientific investigation](bounded-investigation.md) | 根据用户核准的预算和预先登记的停止规则,编制合格的阶段,并记录每次选择和停止理由。 |
| [Expensive-evaluation ablation](expensive-evaluation-ablation.md) | 预先登记的E15的六臂膨胀问题本身——以及LLM臂在上限得到确认之前所持有的成本门. |
| [Experiment Artifact Standard](experiment-artifact-standard.md) | 严格的RFC 8259文物,`null`与状态配对,执行它的序列器,CI检查. |

## 重放和基准结果

从寄存器检出时打开 **优化图书馆和科学研究**, 以对照已录取的代理基准重放四个启动例 。 跟着[desktop walkthrough](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/studio.md#replay-a-science-case).

The [expensive-evaluation ablation](../benchmarks/e15_10_benchmark_ablation.md)
compares five measured methods on the three-mesh conduction case. The
LLM-assisted arm is recorded as `not_run`, so its effect on evaluation
cost remains unmeasured. Its follow-up, the
[acquisition ablation](../benchmarks/e15c_05_acquisition_ablation.md), traces
why the information-driven arms lost: the physics features improved prediction
and destroyed the ranking signal, and the early-stop rule was a second,
independent leak.

[E15C generalization benchmark](../benchmarks/e15c_06_generalization.md)比较了窗内、全域和转移样品上被审计的外溢特征集。 其E15C-11后续,[surrogate cost and generalization benchmark](../benchmarks/e15c_11_surrogate_cost_generalization.md),将全部端到端成本(模拟,代装,购置)开到封闭式无线面板上,并保持比较出漏.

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

`orbitopt.science`只需要安装基数:合同,记录和四个起步器案例是标准库外加`jsonschema`. `orbitopt.science.surrogates`的代理注册和`orbitopt.science.physics_features`的特征层需要`numpy`和`scipy` (`orbitopt[solvers]`),并且从包被再出口.
