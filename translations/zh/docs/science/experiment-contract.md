# 实验合同

一个*模型合同*说实验者在花费评估前需要的一切,一个*运行记录*说之后需要的一切. [model schema](https://zangjiucheng.github.io/orbitopt/api/schemas/scientific-model-1.0/)和[run schema](https://zangjiucheng.github.io/orbitopt/api/schemas/scientific-run-1.0/)用于JSON字段. Python中,`parse_model`和`SimulationRun.from_dict`验证输入词典并返回`SimulationModel`和`SimulationRun`记录.

## 模型合同

| 外地 | 含义 |
|---|---|
| `model_id`, `title`, `description` | 模型是什么;ids与`^e15\.[a-z0-9][a-z0-9.-]*$`相匹配. |
| `fidelities` | 忠诚的梯子, 命令低到高。 评分名称为一等; 合同未申报的等级为 `FidelityMismatchError`, |
| `reference_fidelity` | 参考答案的忠实性是在——梯子外是正常的(`"analytical"`.). |
| `checkable` | 允许对照参考文献检查梯级级别 。 模型可能运行在忠诚的状态下,其结果不能被提及. |
| `inputs`, `outputs` | 与 `unit` (优化 IR的单位语法), `kind` (`continuous` / `integer`) 和 SI- 缩放域名边界相接. |
| `cost` | `CostEstimate`: expected wall-clock seconds and a `ComputeMeasure` per evaluation. |
| `reference` | Canonical `inputs`, expected `values`, a `Tolerance` and a `reproduce` note that says how a stranger recomputes the reference without importing this package. |

`contract.digest`是合同的[canonical digest](../optimization/ir.md),每张唱片都存储着它——一张唱片总是可以追溯到它所对应的准确的合同版本.

### 单位

一个给定的值可能包含任意一个对字段维度进行解析的单位:一个在`m`中被宣告的字段接受`{"value": 1000, "unit": "mm"}`,而记录同时存储着所给出的和SI值. 域不接受(`K`入为`L: m`)的值,在模型被评价之前会提高`UnitMismatchError`--没有无声的强制和无相回落.

### 忠诚

The ladder only orders; it never converts. `run_experiment` evaluates at
exactly the named level, defaulting to the lowest. Checking against the
reference additionally requires the level to be in `checkable`, so
`"analytical"`-as-run can never "verify" itself:

```python
sci.run_experiment(poisson, store, fidelity="analytical")   # FidelityMismatchError
```

### 成本是头等舱的

每一记录用`time.perf_counter`环绕单一评价来计量`wall_time_s`,评价者必须报告其作为无维度的`ComputeMeasure`(`flop_estimate`,`function_evaluations`,`iterations`或`grid_points`)所花. 合同的`CostEstimate`是支出前的承诺;记录让一场运动比较每次评价的许诺和真相——检验LLM-指导搜索是否在评价费用昂贵时得到回报的原材料.

## 运行记录

A record is one evaluation: model id and contract digest, fidelity, seed, the
inputs as given plus their SI values, the outputs in their declared units, the
measured `cost`, provenance (orbitopt/python/platform/UTC timestamp) and a
`reference_check` or `null`. `run_experiment` stores it through the E14
`ArtifactStore`, so the run id is the digest of the record's bytes and a
tampered record fails its read-back.

参考查询将记录的输出与合同的参考值进行比较,但只有在输入仍然是参考的虚构输入时(`ReferenceDisagreementError`否则——参考答案正好是一个问题). 每个产出的协议是

```
|model − reference| ≤ absolute + relative · max(|reference|, 1)
```

无法容忍并非例外:它被记录为`passed=False`. 支票的存在是为了让记录诚实,而不是让运行失败.

## 复制参考文献

Every registered case carries `compute_reference()`, a callable that
recomputes its `ReferenceSolution` from the method stated in its `reproduce`
note. `case.verify_reference()` reruns it and compares against the contract's
stored reference by canonical digest: a registered case can never carry a
reference its own method disagrees with. All four starter cases are standard
library and pure arithmetic; their references are closed-form (cubic conduction
solution, antiderivative of sin, manufactured sinusoid, vis-viva), so
independent reproduction needs no orbitopt at all.

## 启动案件

| 模型 id | 模型 | 参考文献 | 证明人忠诚度检查 |
|---|---|---|---|
| `e15.heat-1d-steady` | 65-node FDM of `k T'' + q = 0` | 闭式立方体 | 精确的节点, 紧密的容忍度 |
| `e15.quadrature-sine` | `[a, b]`上合成相机/辛普森相机 | `cos a − cos b` | 大小为 trapezoid 错误的容积 |
| `e15.poisson-unit-square` | 五分拉普拉西安,直取DST,n=31 | `u = sin(πx) sin(πy)`, u_center = 1 | tolerance carries the O(h²) error |
| `e15.surrogate-hohmann-dv` | 霍克曼的-5元模 | 准确的紫外线, 3.8926公里/秒 | 记录代孕者的真实适配错误 |
| `e15.fin-radiative` | 对流-辐射鳍的保守FVM,n=120/480 | 射击DOP853同为ODE边界问题,尖口0.22661,基通量3.85385 | 宽到粗网光碟化错误的可容性 |

`e15.fin-radiative`被E15C-06所加入为套接字的第一个案例**无**是一个封闭式的答案——它的参考调查点恰恰是唯一独立的验证是同一个边界值问题的不同盘式,而不是公式.
