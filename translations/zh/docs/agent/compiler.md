# 自然语言问题编译器

`orbitopt.agent.compiler`将问题说明变成IR(`orbitopt.optimization.OptimizationProblem`. 模型从不写IR,也不写代码. 它通过结构输出来填补一个小的JSON对象,编译器从该对象中构建了IR,验证了它,并对照用户自己的单词检查. 当编译器不能产生忠实的问题时,它会说为什么而不是猜测.

```python
from orbitopt.agent.compiler import Compiled, compile_problem
from orbitopt.agent.providers import LocalProvider

outcome = compile_problem("Minimize x^2 + y^2 subject to x + y >= 1 and x, y >= 0.",
                          LocalProvider("qwen2.5:7b"))
if isinstance(outcome, Compiled):
    problem = outcome.problem          # valid IR, user items locked
    outcome.assumptions                # everything the model added
    outcome.usage, outcome.attempts    # tokens over all rounds, rounds used
```

## 结果

`compile_problem` returns exactly one of five values. A refusal is a value,
not an exception.

| 结果 | `outcome` | 卡莉丝 | 何时 |
|---|---|---|---|
| `Compiled` | `compile` | `problem`, `assumptions` | 草案有效IR,通过下面的每张支票. |
| `NeedsClarification` | `needs_clarification` | `questions`,`partial`(原稿不是IR. | A value is missing, the wording is ambiguous, objectives conflict, or the text mentions something IR 1.0 may not express. |
| `Unsupported` | `unsupported` | `reason` (`category`, `explanation`) | 请求需要一个未知的工具或 模型, 随机性, 动态, 软约束, 一个分数大于无限多的病例, 或 IR以外的可变类型 。 |
| `RejectedUnauthorizedChange` | `rejected_unauthorized_change` | `violations` | 草稿更改了用户固定的东西,用户自己的单词不授权. |
| `CompileFailed` | `compile_failed` | `errors`, `raw` | 修缮预算内无有效草案. |

每个结果都带有`usage`和`attempts`. `Compiled`拒绝持有被`validate_problem`拒绝的问题,因此任何结果都不能携带无效的IR. `StructuredOutputError`以外的提供商故障传播:`ProviderUnavailableError`,`BudgetExceededError`和`ReplayMismatchError`是基础设施故障,没有汇编结果.

## 两个计划,分开

模型填充`COMPILER_OUTPUT_SCHEMA`:

- `status`为`compiled`,`needs_clarification`或`unsupported`.
- `problem`拥有统一的变量、参数、目标和
  限制。 每件物品都有`source`,当所有者声明时,就是`user`.
  和`assumed` 当模型加到. 一个表达式是 IR表达式
  字符串, 可能使用索引的金额, 如
  `sum(x[i]**2 for i in range(20))`,或工具呼叫
  `{"tool_id", "args", "constants", "output"}`. 融入案件通过
  表示一个`quadrature.abs_error`的常数`integrand`
  工具。
- `questions`,`assumptions`和`unsupported_reason`让模型拒绝
  或解释。
- `authorized_changes`列出`{"item": "constraint:<name>", "quote": ...}`.
  每个项目的修改。
- `tradeoff_quote`持所有者言求取取舍.

`draft_to_ir_dict`将索引草稿转换为索引,因此IR错误路径如`/constraints/1/unit`命名为同一份草稿. 假设的目标或约束变为`origin="compiler"`而未被锁定. 每个用户项目都是`origin="user"`并被锁定. 变量和参数在 IR 中没有来源,所以编译器列表假设在 `metadata["assumptions"]` 中. 每个假定项目都载于`Compiled.assumptions`. 当模型给出一个项目的理由时,编译器会添加条目本身.

## 编译器检查什么

编译运行时间最多为`1 + MAX_REPAIR_ROUNDS`发(`MAX_REPAIR_ROUNDS = 2`. 每回合都会有一个`generate_structured`呼叫. 提供商自发地重试了一次没有用计的JSON的回复. 然后由编译者按此顺序判断答复.

1. 模型报告`unsupported`,
   IR, 标记为`soft`的制约, 或调用者没有的工具代号
   在`known_tool_ids`通过. 结果是`Unsupported`.
2. 模型 提问, 或者留下参数值或约束
   `rhs` 无效. 结果是`NeedsClarification`.
3. `parse_problem`拒绝IR,或者一个变量打破了`unit_hints`条目.
   编译器将打出的错误作为修补转回,每回为
   `path: [code] message`.
4. 主人公的文字包含一个来自`UNSUPPORTED_MARKERS`("random","random")的短语.
   "预期值","惩罚"等英文和中文版本),无
   或两个目标冲突,或
   有几个目标没有提出取舍请求。 结果是
   `NeedsClarification`. 两个目标在价值观一致时发生冲突
   每个样本点及其感官不同,或者当它们准确时
   也有同样意义的负数。
5. 授权引文不在所有者文本中,或修改
   被保护的、没有保护的项目。 结果是`RejectedUnauthorizedChange`.
6. 问题中缺少所有者文本中的数值约束。 这个
   编译器将它作为修复转回,编码为`uncovered_statement`.
7. 否则结果就是`Compiled`.

After the last round the result is `CompileFailed` with that round's errors.
Its `usage` sums every provider call, including one that ended in
`StructuredOutputError`.
The model's text only reaches `json.loads`. Its strings become IR field
values, and the IR's whitelisted evaluator is the only code that runs an
expression. A test walks the compiler's syntax trees and fails on any call to
`eval`, `exec`, `compile` or `__import__`.

## 授权

`split_prompt`从所有者的文本中移出所附带的材料. 该材料是`attachments` 参数外加提示中以“附接”、“附接”、“工具输出”、“日志”或附件、日志和工具输出的汉字开头的任何括号块。 模型看到材料,标签不可信. 从它引出的话从来不授权改变。

当你通过 `base_problem`, 编译是一个修订版。 `revision_diff`将结果与基项逐项比较. 它涵盖了`hard_constraint_fingerprint`所保护的物品. 这些是锁定的限制,用户目标(删除,更改或添加),以及每个可变域和参数. 每个差异都需要一个`authorized_changes`条目。 条目的引文必须字面地出现在主人公的文字中,而忽略大小写和间距,并且必须至少有四个字符长. 当更改设置了新数字时,引号必须包含该数字. 因此"让它更快地解决"并不授权放松`x + y >= 1`到`x + y >= 0.9`,"放松对x + y 0.8的限制"确实授权将移动到0.8.

## 覆盖范围检查及其限度

覆盖检查阻止了编译器默默地放弃一个已声明的制约. `extract_statements`按图案在所有者的文本中找到数字界限:

- 参照数后有数字,如`>=`,`<=`,`=`,"至少","至少"等.
  "不过"和"上", 和汉字至少,最多,
  不超过和不少于;
- 参照国面前的数字,如`0 <= x`;
- 时间间隔,如"A和B之间","`[A, B]`"等,以及中文形式;
- "非负",读作`>= 0`;
- the number words zero to ten, and one Chinese numeral, after a comparator.

A unit after the number is read when `parse_unit` accepts it, or when it is
one of a few Chinese unit words. `extract_statements` also records which
quantity a statement is about: `Statement.variable` is the declared name the
statement sits next to (`x <= 10`, `0 <= x`, `x 不超过 10`, `x in [0, 10]`),
after filler words such as "must be" or `必须` are skipped. Stopwords and
reserved function names never bind. `uncovered_statements` then needs each
number in the problem **under the same binding**. A variable bound, a
constraint `rhs`, or a discrete choice of that variable counts when it has
the same direction, or the opposite direction with the opposite sign; a
number inside a constraint or objective expression counts in either sign and
belongs to the variables that expression mentions (a tool-call argument
counts as mentioning its `variable` argument). A statement with no binding, or one
bound to a name the problem does not declare, falls back to plain number
presence, so renaming variables cannot false-reject a correct model. A
parameter value or an expression literal counts in either sign only for
unbound statements. An exponent does not count. A number in one of the
model's assumptions also counts, and so does text inside an authorised
quote. When both sides have units of the same dimension, the check compares
them in one unit, so a stated 4 km/s does not match a bound of 4 m/s.

The binding was added in E14C-02 after v3 showed that plain number presence
accepts a swapped problem: `x <= 10, y <= 20` compiled as `x <= 20, y <= 10`
contains every stated number, but no number bound to `x` carries 10, so the
gate now rejects it (repair message names the variable).

支票仍然是一张有约束力支票,它错过了东西。

- 绑定是相邻的,而不是解析. 语句可以约束错误
  名称, 当其绑定不是已声明的变量时, 检查会倒回
  因此,错误的约束可以让错误的草案通过(永远不要)
  下面的探测器是那个案子的后盾
- 它只发现有参照语句的界限. "Plant 1有4小时"
  袋子里装有20公斤的货 没有被提取出来 所以用一个草稿来掉掉
  各种限制已经通过。
- It reads numbers written as digits, the words zero to ten, and single
  中国数字报. ""二十"不读.
- 没有单位的已说明编号与任何单位的已编编号相匹配。
- 它检查业主的文本与草稿相对,而不是相反. 一个用户
  模型 发明的条目仅在参考比较时被捕获
  或修正diff看到它。

下面的等同检查,以及E14-10的分数对照参考问题,是后站.

## 与参考问题等同

`orbitopt.agent.equivalence.semantically_equivalent(compiled, reference)`在同一个种子点探测出两个问题. 这些是256样本,最高为64盒口,通过`reference_x`时的参考最佳. 结果是`EquivalenceReport`. 它的`reasons`列出每一个分歧,而它的`notes`记录了没有算作差别的观察.

- 变量必须匹配名称。 重新命名的变量需要明确
  `aliases`条目. 支票从来就猜不出来 类型,单位
  维度和有限界限必须商定,不同规模的单位是:
  转换。
- 目标必须具有同样的计数和感官。 他们的价值观必须同意
  SI 在两个域的每一个探测点。
- `OptimizationProblem.constraints_satisfied`的可行性判决必须
  每个探测点都同意 每一参考约束或有限约束
  剪接探针盒, 编译的制约或束缚必须保持准确的
  同样的点,反之。
- 工具调用必须匹配工具 ID 、 参数( 相对数字) 、 感想 、 感想
  `rhs`和单位. 未执行的工具由同一工具取而代之
  双方的确定性不透明功能.

The probes come from the union of both boxes, so a widened finite bound shows
up. A side that is open in one problem and finite in the other is compared
only up to the finite side, and the report records it in `notes`. This
follows the benchmark rule that FC-001 is judged inside the instance box.
Budgets and verification policies are not compared. The check samples. Probe
verification is not a proof of mathematical equivalence: it reports two
problems equivalent when they differ only on a measure-zero or
probe-missed set, e.g. an equality split into two inequalities is reported
as different while a constraint that only clips a region no probe enters is
reported as equal. Treat equivalence as refutation, not proof. The
constraint-mutation tests use active constraints for exactly this reason.

## 副配方试验(E14C-02)

`benchmarks/e14c02_adversarial.py`(运行 :
`PYTHONPATH=src python benchmarks/e14c02_adversarial.py -o
benchmarks/results/e14c-02/adversarial.json`) feeds five adversarial
classes through the three detection layers — the binding-aware coverage
gate, the `revision_diff` structural diff, and the `semantically_equivalent`
probe — over mutations of the 34 corpus reference IRs plus synthetic cases:

| 类 | 无 | 假通行证 | 95% CI上方 |
|---|---|---|---|
| 变量 _ 互换 | 16 | 0 | 0.206 |
| _翻转方向 | 31 | 0 | 0.112 |
| _ 出错 | 16 | 0 | 0.206 |
| 目标_互换 | 42 | 0 | 0.084 |
| _到_解释 | 31 | 0 | 0.112 |

The gate alone is blind to `objective_swap` (0/42) and to constraints moved
into explanation text; those are caught structurally and by the probe, which
is why all three layers run. False rejects are measured on the unmutated
references: 0/34 gate rejections, 0/34 probe self-equivalence failures, and
the scripted-pipeline suite `tests/test_e14_02_compiler.py` stays green.
`tests/test_e14c_02_semantic_equivalence.py` pins every one of these
assertions (per-class zero misses with sample counts, no false rejects, and
the canonical swapped-binding repair round). Each adversarial case is
itself checked consistent: its unmutated reference passes every layer, so a
detection cannot be an artifact of a broken case.

## 测试

`tests/test_e14_02_compiler.py` runs the 57 cases in
`tests/data/agent/formulation_cases.json`, eight of them in Chinese. The
cases use the E14-10 formulation case format with one extra outcome,
`compile_failed`. Each case scripts a `MockProvider` with realistic replies.
The test compares each outcome with `expected_outcome`, and each compiled
problem with its reference IR through `semantically_equivalent`. Every
catalogue reference IR is also checked against the benchmark's own Python
callables.

这些测试用脚本回复来练习编译器. 他们只字未提模型的真实语言 如何准确表达问题。 E14-10用真正的模型来测量.
