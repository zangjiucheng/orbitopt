# 优化 IR

`orbitopt.optimization`将一个优化问题描述为被打出,被冻结的数据. 同样的描述服务于自然语言前端,解析器,科学工具,代理运行时间和验证后卫. 每个问题都有一个JSON(schema `optimization-problem-1.1.json`)表和一份摘要,在每个机器上都出同出. 其形状背后的决定以[ADR optimization-0001](../adr/optimization-0001-optimization-ir.md)为单位,其IR 1.1的增编记录了与1.0的改变.

## 有什么问题

| 编 | 含义 |
|---|---|
| `variables` | `continuous`和`integer`取`lower`/`upper`(`null`从那一边开出),`binary`为{ 0,1},`discrete`取`choices`中的一个. 每个都有一个`unit`和一个可选的`initial`猜想. |
| `parameters` | 有单位的固定命名常数. |
| `objectives` | 一个或多个 每一个都有一个表达式,一个`sense`(`minimize`或`maximize`)和一个`unit`. |
| `constraints` | Hard constraints `expression <sense> rhs` with `sense` one of `<=`, `>=`, `==`. The `unit` covers both sides. |
| `budget` | 可选限制:`max_evaluations`和`max_wall_s`,每个解码器都执行;`max_iterations`(代理循环迭代)和`max_tokens`(LLM符),只有代理运行时间读取. 没有预算字段设置后端自身的迭代限制. |
| `verification` | 哪些结果要求接受,以及后面的门槛。 |

## 表达式

一个表达式要么是一个安全计算字符串来覆盖已声明的名称,例如`"x**2 + y**2"`,要么是一个工具引用. 字符串可能使用数字、名称、 `+ - * / **`、 unary 减和函数 `abs sqrt exp log log10 sin cos
tan asin acos atan atan2 sinh cosh tanh min max`。在运行前,任何其它信息都会被拒绝:属性、字符串、比较、羊肉、关键词参数、以 `_`开头的名字,以及 100 的字面说明。

两种形式在不写的情况下表示长和:

- `x[k]`读取已声明的scalar `x<k>`,所以`x[3]`是可变的`x3`.
- `sum(<term> for i in range(a, b))` adds `<term>` for each integer `i` from
  `a`到`b - 1`. `range(n)`从0. 苏姆斯巢 和作为
  值是该数字。

指数或范围约束是整数算术(`+ - *`)大于整数正文并附和指数. 20-维度 Rosenbrock 函数是一个表达式:

```text
sum(100*(x[i+1] - x[i]**2)**2 + (1 - x[i])**2 for i in range(19))
```

一个剖析法将每个总和和索引扩展为平方语法并用相同的白单来检查结果,因此评价,单位和`classify`从来没有看到一个总和. 两个限制都保持工作界限,两个限制都计算Python语法树的每个节点,操作符和名称上下文包括:

| 限制 | 数值 | 这很重要 |
|---|---|---|
| `MAX_NODES` | 500 | 出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出 它的巢穴深度最多为200. |
| `MAX_EXPANDED_NODES` | 20000 | 每个总和和指数之后的树被扩展. 扩张是建立在极限的,因此`range(10**9)`成本不超过极限. |

`sum`和`range`被保留:任何变量或参数都不得取任一名称. `Expression.tree`返回扩展树,用于读取表达式结构的代码.

`{"tool_id", "args", "constants", "output"}`是一个工具参考:

| 外地 | 含义 |
|---|---|
| `tool_id` | 注册工具,如 `numerics.quadrature_cost.v1`. |
| `args` | 工具输入到表达式源,以SI单位评价. |
| `constants` | 工具输入到 JSON 常数中:字符串、布尔、有限数字或数组。 它与`args`没有密钥,是文摘的一部分. |
| `output` | 输出字段从返回对象的工具读取。 `null` 用于返回数字的工具。 |

一个工具内部或周围的每一次故障都会以`ToolCallError`为调用者,`EvaluationError`的子类,以工具本身的例外作为原因.

单位按尺寸检查. 长度与时间之和被否定,其`unit`为时间时其表达为长度的制约也一样. 数值在评价前被转换为SI,因此`x [km] + y [m]`评价正确.

## 宽容

A constraint holds when its violation is at most
`constraint_tol * tolerance_scale(rhs)`. The scale is `abs(rhs)`, or 1 when
`rhs` is 0. Bounds and discrete choices use the same rule, and an integer
must lie within `constraint_tol` of an integer. With the default
`constraint_tol = 1e-6`, `error <= 1e-10` accepts errors up to
`1e-10 * (1 + 1e-6)`, and `g <= 0` accepts `g` up to `1e-6`.
`Constraint.allowance(tol)` and `Variable.domain_violations(value, tol)` state
the rule once. `domain_violations` returns why a value is outside a domain:
`below_lower`, `above_upper`, `not_integer` or `not_a_choice`.

## 来源和指纹

每个目标和限制都记录其`origin`:`user`,`compiler`或`agent`. 用户限制默认为`locked`. `hard_constraint_fingerprint()`在用户目标,锁定约束,可变域或参数变化时都会有变化,因此守护者可以捕捉到削弱用户要求的代理.

## 工作实例

Minimise x² + y² subject to x + y ≥ 1 and x, y ≥ 0. The optimum is 0.5, at
x = y = 0.5.

```json
{
  "schemaVersion": "1.1",
  "id": "doc-quadratic-halfplane",
  "title": "Closest point to the origin on x + y >= 1",
  "variables": [
    {"name": "x", "lower": 0},
    {"name": "y", "lower": 0}
  ],
  "objectives": [
    {"name": "distance_sq", "expression": "x**2 + y**2"}
  ],
  "constraints": [
    {"name": "halfplane", "expression": "x + y", "sense": ">=", "rhs": 1}
  ]
}
```

```python
import json
from orbitopt.optimization import parse_problem

problem = parse_problem(json.load(open("problem.json")))   # raises InvalidProblemError with every error
point = {"x": 0.5, "y": 0.5}
ev = problem.evaluate(point)
ev.objectives                                     # {'distance_sq': 0.5}
ev.residuals                                      # {'halfplane': 0.0}  (g = rhs - lhs <= 0 holds)
problem.constraints_satisfied(point, ev.residuals)  # True
problem.digest()                                  # identical on every machine
```

`validate_problem(problem)` 返回错误列表而不提高. 每个错误都有一个`ErrorCode`,一个JSON-指针`path`和一个消息.

## 结果

一个解答者报告答案为`OptimizationResult`. 这个结果带有问题的文摘和四个独立的状态布尔:`solver_converged`,`constraints_satisfied`,`independently_verified`和`optimality_certified`. 四者起入虚相. 它还认为:

| 外地 | 含义 |
|---|---|
| `termination` | `converged`;`max_iterations`;`max_evaluations`;`timeout`;`infeasible`;`error`;`cancelled`;`unbounded`(后端报告目标改善而无约束)或`stalled`(后端在收缩测试通过前已停止进展). |
| `front` | 多目标解决方案的非主导性可行点,每个`ParetoPoint(x, objective_values)`. 否则就空了 |
| `provenance` | `Provenance(cache_key)`:问题消化一个缓存存储结果在下方,或`None`为新鲜解. 它是结果的一部分, 所以结果消化 把它固定。 |
| `wall_time_s` | 万分钟的解题 其挥发性很强,因此结果的消化会将其抛出(`VOLATILE_KEYS`. |
| `evidence` | 每个项目都有一个`kind`,一个`summary`,一个`data`,它的`producer`(一个解析器id,工具id或方法),以及它所制作的`problem_digest`. |

## 版本和摘要

`to_dict`写作`schemaVersion` `"1.1"`. `parse_problem`对照其`schemaVersion`名字(`PROBLEM_SCHEMAS`)检查出一个文件,所以1.0文件仍然被描述. 它缺乏的每个 1.1 字段都需要它的默认:没有工具常数,没有输出,没有空前缀和缓存密钥. 效果方面通过`RESULT_SCHEMAS`同样工作. 1.0文档命名可变的`sum`或`range`不再验证.

两种1.1规则改变一个不变的1.0文件的意思:

- 对`0 < abs(rhs) < 1`的限制和界限进行更严格的分级,
  因为容忍的尺度是`abs(rhs)`而不再是`max(1, abs(rhs))`.
- 消化器将1.1形式,包括`schemaVersion`. 一个问题
  1.1文摘因此与同一份文件的文摘不同。
  1.0,而测试套房将1.1值标出. 文摘仍然环绕着每个数字
  to 12 significant digits, so they agree across machines.

## 不确定性

一个意识到不确定性的问题就是这个文件在一个`problem`键下,加上一个部分,说明其中哪些不同,以及每个目标和限制如何在它下打分. 决定性文件、其文摘和被封存的文物不变:见[Uncertainty-aware IR](uncertainty.md)和ADR优化-0002.
