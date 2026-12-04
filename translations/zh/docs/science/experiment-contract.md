# 实验合同

A *simulation model contract* says everything an experimenter needs before
spending an evaluation, and a *run record* says everything needed afterwards.
Use the [model schema](https://zangjiucheng.github.io/orbitopt/api/schemas/scientific-model-1.0/)
and [run schema](https://zangjiucheng.github.io/orbitopt/api/schemas/scientific-run-1.0/) for the
JSON fields. In Python, `parse_model` and `SimulationRun.from_dict` validate
input dictionaries and return `SimulationModel` and `SimulationRun` records.

## 模型合同

| 外地 | 含义 |
|---|---|
| `model_id`, `title`, `description` | 模型是什么;IDs 匹配`^e15\.[a-z0-9][a-z0-9.-]*$`. |
| `fidelities` | 忠诚的梯子,命令低到高。 评标名称为一级;合同未申报的级别为`FidelityMismatchError`,绝不是无声退缩. |
| `reference_fidelity` | 参考答案的忠诚度是在——梯子之外是正常的(`"analytical"`)。 |
| `checkable` | 梯级可以与参考文献对照检查。 模型可能运行于忠诚的状态,其结果不能被提及. |
| `inputs`, `outputs` | `unit`(优化IR的单位语法),`kind`(`continuous` / `integer` )和SI-缩放域域边界的字段. |
| `cost` | `CostEstimate`:预计每场评价的时钟秒和`ComputeMeasure`. |
| `reference` | Canonical `inputs`, expected `values`, a `Tolerance` and a `reproduce` note that says how a stranger recomputes the reference without importing this package. |

`contract.digest`是合同的[canonical digest](../optimization/ir.md),每张唱片都存储着它——一张唱片总是可以追溯到它所对应的准确的合同版本.

### 单位

一个给定的值可能包含任何对字段维度进行解析的单位:一个在`m`中声明的字段接受`{"value": 1000, "unit": "mm"}`,并且记录存储了给出的和SI的值. 场面不接受(`K`为`L: m`)的值,在模型被评价之前,会产生`UnitMismatchError`——没有无声的胁迫,也没有无量的回落.

### 贞操

The ladder only orders; it never converts. `run_experiment` evaluates at
exactly the named level, defaulting to the lowest. Checking against the
reference additionally requires the level to be in `checkable`, so
`"analytical"`-as-run can never "verify" itself:

```python
sci.run_experiment(poisson, store, fidelity="analytical")   # FidelityMismatchError
```

### 成本是一个一流的领域

每一记录用`time.perf_counter`环绕单一评价的`wall_time_s`,评价者必须报告其作为无维度的`ComputeMeasure`(`flop_estimate`,`function_evaluations`,`iterations`或`grid_points`)花费的. 合同的`CostEstimate`是支出前的许诺;记录让一场运动比较每次评价的许诺和真相——检验LLM-指导搜索是否在评价昂贵时得到回报的原材料.

## 运行记录

A record is one evaluation: model id and contract digest, fidelity, seed, the
inputs as given plus their SI values, the outputs in their declared units, the
measured `cost`, provenance (orbitopt/python/platform/UTC timestamp) and a
`reference_check` or `null`. `run_experiment` stores it through the E14
`ArtifactStore`, so the run id is the digest of the record's bytes and a
tampered record fails its read-back.

参考查询将记录的产出与合同的参考值进行比较,但只有在投入仍然是参考方舟时(`ReferenceDisagreementError`否则——参考答案正好是一个问题). 每个产出的协议是

```
|model − reference| ≤ absolute + relative · max(|reference|, 1)
```

无法容忍并非例外:它被记录为`passed=False`. 支票的存在是为了让记录诚实,而不是让运行失败.

## 复制参考文献

每一个登记在案的个案都带有`compute_reference()`,一个可调号,按照`reproduce`注中所述方法重算其`ReferenceSolution`. `case.verify_reference()`重新运行它,并与合同存储的参考文献相比,通过犬科摘要:注册案例永远不能携带其自己的方法不同意的参考文献. 所有四个起步器案例都是标准的库和纯算术;它们的引用都是闭式的(cubic production solution,反堕罪,制造的sinusoid,相对-viva),因此独立的复制完全不需要轨道opt.

## 启动案件

| Model id | 模型 | 参考 | 证明人忠诚度检查 |
|---|---|---|---|
| `e15.heat-1d-steady` | 65-node FDM of `k T'' + q = 0` | 闭式立方体 | 精确的节点, 紧密的容忍度 |
| `e15.quadrature-sine` | `[a, b]` / 辛普森综合图集 | `cos a − cos b` | 大小为 trapezoid 错误的容忍度 |
| `e15.poisson-unit-square` | 五分拉普拉西安,直达DST,n=31 | `u = sin(πx) sin(πy)`, u_center = 1 | tolerance carries the O(h²) error |
| `e15.surrogate-hohmann-dv` | 霍赫曼的-5元模 | 精确相对于viva, 3.8926公里/秒 | 记录代孕者真正的适配错误 |
| `e15.fin-radiative` | 对流-辐射鳍的保守FVM,n=120/480 | 在同一个DOP853边界问题上射击ODE,尖端0.22661,基流3.85385. | 大小为粗网光碟化错误的容积 |

`e15.fin-radiative`被E15C-06加为套房的第一个案例**无**是一个封闭式的答案——它的参考检查点恰恰是唯一独立的验证是同一个边界值问题的不同的盘式,而不是公式.
