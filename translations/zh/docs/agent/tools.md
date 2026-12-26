# 科学工具登记册

`orbitopt.agent.tools` holds the scientific functions that an agent, or an
IR `ToolCall` objective or constraint, may call. Each tool declares its
schemas, units, assumptions, validity domain, cost and the tests that verify
it. A caller reaches a tool only through an allowlisted view. Every call
lands in a hash-chained log, and `replay` re-executes that log on a fresh
registry. Importing the package loads `jsonschema` and the optimization IR.
It loads numpy and scipy only when a tool that needs them runs.

## 调用工具

```python
from orbitopt.agent.tools import CallBudget, Caller, builtin_registry, replay

registry = builtin_registry()
view = registry.view(["math.erf.v1", "numerics.quadrature_cost.v1"])
agent = Caller("planner", CallBudget(max_calls=100, max_evaluations=10_000))

view.call("math.erf.v1", {"x": 0.5}, caller=agent)        # {'value': 0.5204998778130465}
view.call("numerics.quadrature_cost.v1",
	{"integrand": "exp(-t**2)", "a": 0, "b": 1, "rule": "gauss_legendre", "n": 7},
	caller=agent)                                          # value, abs_error, reference, ...

text = view.log.to_json()                                  # one JSON document
assert replay(view.log, builtin_registry()).ok             # same outcomes, bit for bit
```

Give an agent a `ToolView`, never the `ToolRegistry`. A view has no call
path that skips the log. `view.list()` returns the specs the agent may use,
and `ToolSpec.to_dict()` gives their JSON form for a prompt.

`ToolView.call(tool_id, args, *, caller)` runs these steps in order. The
call is logged whatever the outcome, and a failure raises `ToolError`.

1. 拒绝许可名单外的ID,拒绝使用所有`max_calls`的呼叫者.
2. Check that the arguments are JSON with no NaN or infinity, then validate them against `input_schema`.
3. 将 `integer` 字段中的完整浮点数转换为 `int` , 因为 IR 表达式总是对浮点数进行评价.
4. 在工具运行前拒绝在已声明的 `domain` 外的值 。
5. Refuse the call when its declared evaluations would take the caller past `max_evaluations`.
6. 运行工具。
7. 校验结果对照 `output_schema`. NaN, 无限值或非 JSON值, 是一个错误, 永远不会返回 。
8. 如果通话经过`max_wall_s_per_call`,则放弃结果.

## 错误代码

打电话者在`ToolError.code`,一个`ToolErrorCode`.

| 代码 | 升为 | 日志中的结果 |
|---|---|---|
| `invalid_spec` | `register`:光谱打破了`spec_errors`检查的合同. | 不是电话 |
| `duplicate_tool` | `register`:ID已经注册. | 不是电话 |
| `signature_mismatch` | `register`:可调用参数与输入schema的属性不同,或其默认值与schema的可选字段不同 | 不是电话 |
| `unknown_tool` | `call`:没有工具有此ID | `refused` |
| `not_allowed` | `call`:工具存在但视图不允许 | `refused` |
| `invalid_args` | `call`:参数失败输入计划或不是有限度的JSON | `error` |
| `out_of_domain` | `call`:一个输入在`domain`外,或者工具所起`DomainError`. | `error` |
| `tool_failed` | `call`:工具提出任何其他例外 | `error` |
| `invalid_output` | `call`:结果失败输出计划或不是有限度的JSON | `error` |
| `budget_exceeded` | `call`:电话会经过`max_calls`或`max_evaluations`. | `refused` |
| `timeout` | `call`:通话时间长于`max_wall_s_per_call`. | `refused` |
| `unit_mismatch` | `bind_problem`:一个维度不同 | 不是电话 |

`error`结果只取决于工具及其参数,因此重放后重放并期望同样的代码. `refused`的结果取决于会话的许可列表和预算,所以重放会跳过.

## 什么Spec申报

| 外地 | 含义 |
|---|---|
| `tool_id` | Dotted lower-case names that end in a version, such as `math.erf.v1`. A changed tool gets a new id. Every valid id is also a valid IR `ToolCall.tool_id`. |
| `input_schema`, `output_schema` | JSON Schema 对象. 输入方案必须设置 `additionalProperties: false` 。 |
| `input_units`, `output_units` | 每个数字字段有一个SI-相干单位字符串,无维度的`""`. 数组的单位适用于每个元素。 1以外的一个单位,如`km`被否决. |
| `assumptions` | 模型假设为正文. |
| `domain` | 每个数字输入一个已关闭的 `Interval`. 测试核实这些范围内的工具。 一个工具将`DomainError`提出一个不能表示间隔的前提条件,例如不稳定的显性时间步骤. |
| `cost` | `CostModel(cost_class, evaluations)`. `cost_class`是`trivial`,`cheap`,`moderate`或`expensive`. `evaluations`是用IR来表示需要的平面输入,如`"3*n"`,是收取到`CallBudget.max_evaluations`的金额. |
| `deterministic` | `False`标记了有花样的工具. 一个有花样的工具必须使用所需的整数`seed`. |
| `replay_tolerance` | 重放的相对耐受性允许,平面为1. `0`表示犬科结果必须平等. |
| `tested_by` | 对照独立引用验证工具的测试标识 。 |

## 呼叫日志

Each `CallRecord` stores `seq`, `tool_id`, `caller`, the canonical `args`,
the `result` or the `error` (`{"code", "message"}`), the `evaluations`
charged, `wall_s`, `prev_digest` and `digest`. The digest is
`canonical_digest` of every other field, which includes the previous
record's digest. `CallLog.verify()` therefore reports any record that was
edited, dropped or moved. `canonical_digest` rounds numbers to 12
significant digits, the rule the IR digest uses. Last-bit noise from another
machine does not change a digest. A change in the 12th digit does.

原木储存了论据和结果。 JSON以双位键来回移动文字,因此在所录入的输入上重放.

`replay(log, registry)`返回了`ReplayReport`. 它的`integrity`字段列出了`verify()`发现的问题. 每个记录中还有一个`ReplayEntry`,每个条目都有一个这样的状态.

| 状态 | 含义 |
|---|---|
| `exact` | 结果是比特表示所记录的结果,或者相同的错误代码重复出现. |
| `quantised` | The results agree at 12 significant digits, which is what another machine's libm or LAPACK gives. |
| `within_tolerance` | 结果在工具的`replay_tolerance`中达成一致. |
| `not_executed` | 电话被拒绝,所以重播跳过. |
| `mismatch` | 任何别的事 `detail`命名了第一个不同字段. |

`report.ok` is true when `integrity` is empty and no entry is a `mismatch`.
A forger who rewrites a result and then recomputes every digest passes
`verify()`. The forger still fails replay, because replay re-executes the
call.

## 优化问题中的工具

`bind_problem(problem, view, caller)` returns the `tools=` mapping that
`OptimizationProblem.evaluate` takes. Before anything runs, it checks each
`ToolCall` objective and constraint.

- 工具必须在视图中。
- 呼叫的`args`和`constants`必须将所需要输入的每个输入都绑在一起,没有未知输入.
- `args`的表达式必须输入一个分数输入,其维度必须等于输入所申报的单位.
- 一个常数未变地到达工具,在工具自己的SI单位中,输入计数在调用运行时进行检查. 字符串图案、 规则名称或数组到这里 。
- `output`必须指定一个需要的分级数输出,其维度必须等于`unit`,问题为这个目标或限制声明.

检查失败后, `ToolError` 和 `unit_mismatch` 或 `invalid_args` 升起. 每个解析器返回工具的整个输出对象,而IR读取了`output`所取名的字段. `ToolError`在`evaluate`内部发出一通电话,如`out_of_domain`拒绝,以IR's `ToolCallError`为呼叫者,以`EvaluationError`为子级,以`ToolError`为事业. 因此,解决者将这一点视为不可行的,并继续下去。 本检查涵盖[ADR optimization-0001](../adr/optimization-0001-optimization-ir.md)的开口. IR信任在`ToolCall`上申报的单位,因此通过`validate_problem`的一个问题仍然可以将`W`声明为返回kelvin的工具. 评估者在调用前将参数转换为SI,因此一个分分钟的变量以秒数到达工具. 每通电话都要通过`view.call`,因此解答者的评价被记录并编入预算.

```python
problem = OptimizationProblem(
	id="bessel-j0-minimum", variables=(Variable("x", lower=2.0, upper=5.0),),
	objectives=(Objective("j0", ToolCall("math.bessel_j0.v1", {"x": "x"}, output="value")),))
tools = bind_problem(problem, view, agent)
minimize_scalar(lambda x: problem.evaluate({"x": x}, tools=tools).objectives["j0"],
	bounds=(2.0, 5.0), method="bounded")                    # x = 3.8317..., the first zero of J1
```

## 内建工具

`builtin_registry()`在本表中注册了工具. 命令 `pytest tests/test_e14_04_tool_registry.py` 对照表格名称的引用检查每个工具. 该参考文献没有与该工具共享代码。

| 工具 | 计算 | 测试中的参考文献 |
|---|---|---|
| `math.erf.v1`, `math.erfc.v1`, `math.gamma.v1`, `math.lgamma.v1`, `math.log1p.v1`, `math.expm1.v1` | 一个真实参数的功能, 通过 Python's `math` 模块 | 20 - 数字 mpmath 值, 最多为 1e-13 的相对错误 |
| `math.bessel_j0.v1`, `math.bessel_j1.v1` | J0(x)和J1(x),通过`scipy.special`. | 20 - 数字 mpmath 值, 最多为 1e-13 的相对错误 |
| `numerics.gauss_legendre.v1` | N分高斯-列根德尔规则,有错误估计 \|Q_n - Q_2n\| | 2 n - 1 的多名精确度,以及 0.1 内部对 e^t 真实错误的估算% |
| `numerics.adaptive_simpson.v1` | 在评价上限内使辛普森适应绝对容忍 | 1e-6和1e-10 |
| `numerics.quadrature_cost.v1` | E14融合家族的一条规则,有准确的n评价,以及它相对于QUADPACK引用的绝对错误. | All seven E14 integration instances: the scan returns the verified minimum N and rule, and each reference matches its closed form to 1e-13 |
| `heat.layered_wall.v1` | 平稳的热通量连续地穿过地层,两面有对流,面和相接温度 | 一个手计算, 和同样的通量 通过每一个胶片和层 |
| `heat.transient_slab.v1` | 对于面部被固定温度所持有的板块,Theta-scheme 有限差异 | Fourier系列解决方案,其测量到的趋同顺序为空间的2和时间的1(隐形)或2(克兰克-尼科尔森). |

每个 spec 列出其 模型 假设和有效性域,因此 `view.get(tool_id).to_dict()` 描述了该工具. 内置工具是标准教科书模型.

## 添加工具

1. 写入一个纯函数,该函数取出关键词参数并返回 JSON 对象。
2. 用新版本的代号写出 `ToolSpec`. 将 `tested_by` 设定为将函数与独立引用进行比较的测试 。
3. Add the `Tool` to the `TOOLS` tuple of a module in `orbitopt.agent.tools.builtin`. For a new module, add its `TOOLS` to `BUILTIN_TOOLS` in `builtin/__init__.py`.

`test_every_builtin_is_sound_and_names_tests_that_exist`失败时,当一个光谱中断合同,或者`tested_by`命名一个不存在的测试.
