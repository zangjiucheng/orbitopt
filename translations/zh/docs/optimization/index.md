# 优化

`orbitopt.optimization`曾描述过一个优化问题,作为有稳定文摘的打入数据,在没有LLM的情况下解决并分级. [LLM-assisted workflow](../agent/index.md)以它为基础:编译器写出这个IR,代理运行时间用这些解析器和这个守护器解决.

| 页次 | |
|---|---|
| [Optimization IR](ir.md) | 问题和结果文件、表达式、单位、容忍度和摘要。 |
| [Uncertainty-aware IR](uncertainty.md) | 不确定的参数,不确定性和模糊性集,风险操作员,以及哪一个解码器可以取取. |
| [Solve with uncertainty](https://github.com/zangjiucheng/orbitopt/blob/main/docs/optimization/uncertainty.md#solve-with-uncertainty-in-optimize) | 运行捆绑的采样示例,并比较共享样本上的名义和稳健的设计. |
| [Solvers](solvers.md) | 登记,`classify`所决定的,每个解决者的能力和选择,每个适配者保存的合同. |
| [Verification guard](verification.md) | 四个状态, 设置它们的证据, 密封运行和断层矩阵。 |
| [Independent statistical verification](statistical-verification.md) | 对不确定问题的解决方案进行外部抽样审计:对抗性弄虚作假,信心约束和严格的-JSON文物. |
| [ADR optimization-0001](../adr/optimization-0001-optimization-ir.md) | Why the IR has this shape, and what IR 1.1 changed. |
| [ADR optimization-0002](../adr/optimization-0002-uncertainty-aware-ir.md) | 为什么不确定性会包罗着决定性的问题,而不是将其延伸。 |

## 安装

The IR, the classifier and the guard need only the base install. The
solvers need numpy, scipy and, for CMA-ES, `cma`:

```bash
pip install -e '.[solvers]'
```

NSGA-II needs pygmo, which comes from conda. The locked conda environment
(`envs/cpu.conda-lock.yml`) has numpy, scipy and pygmo but not `cma`.

## 从Python

```python
import json
from orbitopt.optimization import default_registry, parse_problem, verify_result

problem = parse_problem(json.load(open("problem.json")))
solver = default_registry().compatible(problem)[0]
result = solver.solve(problem, seed=1)
report = verify_result(problem, result)   # no evidence yet: independently_verified is not_assessed
report.verdict, {name: s.outcome.value for name, s in report.statuses.items()}
```

包根再导出分类器,解析器注册和后卫懒惰,所以`import orbitopt.optimization`只装入了IR.

## 从命令行

```bash
orbitopt optimization validate problem.json    # errors, or digest, class and solvers
orbitopt optimization verify runs/exp-001      # re-grade a saved run; exit 0 only when verified
```

`validate`用它的JSON指针打印出每一个错误并出出1,或者打印摘要,结构类和可以接取问题的已安装的解析器. `verify`取代理运行目录(`orbitopt agent solve -o`)或赤封运行(`seal_run`). 对于一个代理运行它检查每个文件的字节和追踪,然后与最终的验证的替代解析器再次对被封存的最佳结果进行分级. 它印出判决 和四个状态 他们的理由。 都带`--json`
