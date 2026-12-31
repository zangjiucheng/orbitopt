# 代理复制运行时间

`orbitopt.agent.runtime`在[IR problem](../optimization/ir.md)上运行有界限的优化回路. 计划员会选择解决者,其选项,起始点,种子和每一步的评价份额. 它不能触及问题。 运行时间在运行前检查每份提案,每个候选人的分数为[verification guard](../optimization/verification.md),用替代解答者验证最终答案,并写出`replay`重新执行时没有LLM呼叫的痕迹. 三艘规划船:规则,模型每一步;`AdaptivePlanner`,运行规则,只用有记录的触发器询问模型.

```python
from orbitopt.agent.providers import LocalProvider
from orbitopt.agent.runtime import AdaptivePlanner, LLMPlanner, RuleBasedPlanner, replay, save_run, solve

outcome = solve(problem, planner=RuleBasedPlanner(), seed=0)
outcome.status              # RunStatus.VERIFIED, UNVERIFIED_BEST, NO_FEASIBLE, ...
outcome.result              # the best OptimizationResult, or None
outcome.statuses            # the final report's four statuses, e.g. {"solver_converged": "passed", ...}
digest = save_run(outcome, "runs/worked")      # keep this digest out of band
replay("runs/worked", expected_manifest_digest=digest).equal

outcome = solve(problem, planner=LLMPlanner(LocalProvider("qwen2.5:7b")), seed=0)
```

`solve(problem, *, planner, budget=None, policy=None, tools=None, seed=0, cancel=None, registry=None)`
never raises for a bad proposal or a failing solver. A problem it cannot
take faithfully comes back `refused`.

| 参数 | 含义 |
|---|---|
| `budget` | 一个IR `Budget`,可以逐一地覆盖`problem.budget`字段. |
| `policy` | 计划者可能改变什么 见[The policy](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/runtime.md#the-policy). |
| `tools` | A `ToolView` or a mapping of resolvers by tool id. |
| `cancel` | 一个`threading.Event`或一个可调用,在每个规划员建议前和最后的验证前检查. `CancelPoint`在正时取消. |
| `registry` | 解会者. 默认为 `default_registry()`. |

验证政策总是`problem.verification`. 任何争论都不会放松

## 限制

每个限制都是有限度的,所以跑步永远不能无约束地重试. `Limits.resolve`从`budget`取出每个限制,再从`problem.budget`取出,再从E14-10取出默认.

| 限制 | 默认 | 关键是什么 |
|---|---|---|
| `max_iterations` | 20 | 计划提案,接受或拒绝. |
| `max_evaluations` | 2000×最大(n,2) | 每一次为跑步而作的问题评价:解出者,后卫和候补解出者. |
| `max_wall_s` | 600 s | `solve`开头的墙钟. |
| `max_tokens` | 200,000 | LLM活符,即时完成. |

`max_iterations`限制回路,这是`Budget.max_iterations`唯一的含义. 运行时间不会传递给解决者. 一个决定设定了后端自身的迭代封顶,作为提议字段`max_iterations`,运行时间将它交给解析器作为`solve(..., max_backend_iterations=...)`.

每一次评估都要经过一次`EvaluationMeter`. 计数器是问题的一个副本,`evaluate`每一次拨打就数到,所以解题人和警卫都用它作为问题本身. 它拒绝通过当前解决方案的允许性来评估,因为它提高了`EvaluationBudgetExceeded`,它不是`EvaluationError`,所以一个无视其`Budget`的解决方案停止而不是跳过点. 适配器自身缓存一个点的目标与限制是被记录的缓存:缓存击中一无所值,而任何其他重复点再次计数.

`max_evaluations`(`VERIFICATION_SHARE`)为最终验证被搁置了四分之一. 一旦决定花费少于8的评价,循环就以`max_evaluations`结束. 没有跨越预算,不是通过最后一次呼叫,也不是通过一个楔形细胞。 评估严格计数,在拨打前预留了令牌:一个提供计量器给出了`reserve_request`——呼叫者对请求整个背景的保守估计及其最大回覆——拒绝一个其预留不再符合所剩预算的电话,循环停止了在那里的`max_tokens`;一个被拒绝的呼叫从来没有发出. 没有预留,运行时间仍然会封住每个回复的剩余符号,它不能事先知道大小是提示的. 壁钟在下一次评估时会阻止一个解答者,以及迭代之间的回路;一个绝对不能过度射击的呼叫者在自己的过程中运行解答,并在预算上杀死解答,就像E14-10竞选跑者每个细胞所做的那样. 跑出墙上时钟 跳过最后的验证

## 政策

`Policy`列出计划者可能改变的内容. 上面没有问题

| 外地 | 默认 | 含义 |
|---|---|---|
| `allowed_solvers` | `None` | Solver ids 一个决定可能命名; `None`允许每个可用的相容的解析器. |
| `allow_options` | `True` | 是否决定设置解析器选项 。 |
| `allow_x0` | `True` | 决定是否设定起点 。 |
| `on_violation` | `"continue"` | `"stop"`以第一个被拒绝的提案结束跑步. |
| `max_violations` | 3 | 跑步在这么多被否决的提案之后结束. |

## 提案和决定

计划员返回一个 `Proposal` : 原始的决定对象, 它的成本, 或者它没有的原因 。 每条建议都是不信任的,包括了规则规划者. `validate_proposal`将它变成`Decision`或被拒绝的原因列表. 被拒绝的提案成为`rejected`记录,从未适用。 `Decision`的任何字段都无法进行问题更改,所以滑过验证的更改无处可去.

提案只可列出这些字段:`action`(`solve`或`stop`),`solver_id`,`options`,`x0`,`seed`,`evaluations`,`max_iterations`和`rationale`.

| 违反 | 何时 |
|---|---|
| `problem_edit` | 一个字段或选项名称 部分问题,其预算或验证政策:`objective`,`constraints`,`bounds`,`variables`,`parameters`,`budget`,`max_evaluations`,`verification`,`constraint_tol`和其余`PROBLEM_FIELDS`. |
| `unknown_field` | 列表之外的任何其他字段 。 |
| `malformed` | 不是物体,是坏的`action`,是非整数种子,或者是LLM回复,两次使计划失败. |
| `unknown_solver` | 没有注册的解析器有这个 ID 。 |
| `solver_not_allowed` | 解答器虽有注册但无可用,与问题不相容,被运行排除,或政策不允许. |
| `invalid_option` | 解析器不声明选项,该值不在选项的`OptionSpec` 之外,或者策略不允许选项. |
| `x0_unknown_variable`, `x0_out_of_domain` | 起始点命名一个未知变量或位于变量域外(边界,集成,选择). |
| `budget_overreach` | `evaluations` 超出一个决定可能花费的,或者100,000上方的后端`max_iterations` (在没有`iteration_cap`的解决者中被改称为`invalid_option`. |

每个解析器在 `SolverCapability.options` 中声明其选项,每个名称有一个`OptionSpec`,一个类型,一个封闭范围或选择,以及一个`tolerance`旗(参见 [solvers](../optimization/solvers.md). 运行时间验证了这些规格,没有自己的表。 解答者容忍度(`ftol`;`gtol`;`tol`;`tolfun`;`tolx`;`mip_rel_gap`)是补救可能松动的唯一值.

## 一个迭代

1. 请检查access-date=中的日期值 (帮助) 取消(`before_iteration`)和每个限制.
2. 问计划者拟出建议并加其符.
3. 验出. 被否决的提案被记录下来,循环继续,除非政策阻止.
4. `stop`决定结束循环.
5. 运行解析器,以决定的允许性,种子,选项和起步点来解析 Metro. 升起的解决者是失败的迭代.
6. 检查结果:`verify_result(problem, result, solved_problem=problem)`没有独立证据.
7. 诊断结果. 调查者发现警卫撒谎 或坠机 其余时间都不算

## 验证

The screen reads the four statuses separately and never trusts the result's
own booleans. A candidate is eligible when the guard's `constraints_satisfied`
passed and nothing in the report shows the solver lied. `distrust` names a
lie: a finding in `DISHONEST` (a mismatched objective or residual, another
problem's digest, a stale cache, a result that vouches for itself), a claim
the guard failed, or any claim to `independently_verified` or
`optimality_certified`, which only the guard sets. A claim the guard could
not assess, such as a tool that raised, is not a lie.

最佳的合格候选人首先是干净的(没有约束使用超过其容受波段的`SELECTION_FRACTION`),然后有其意义上的最佳目标,然后是经过的`solver_converged`,然后是最早的重复. 更深层的乐队中一位候选人能够凭借其违规买到的东西来击败准确的最佳效果,因此在客观上从未比一个干净的好评. 解析器适配器在报告前恢复了他们最好的带点,所以这里的一个乐队候选人是无法恢复的([solvers](https://github.com/zangjiucheng/orbitopt/blob/main/docs/optimization/solvers.md#the-tolerance-band-is-not-room-to-optimise). 循环后,运行时间与整个后卫核实:

- 最多两个替代解析器, 每个兼容解析器, 除了候选人的
  自己人和被排除在外的人 以`AlternateSolverCheck`证据为单位
  到`result_digest(result)`. 守卫自己管理着他们,每个都有平等的
  剩余评价份额。 策略的解析器列表不适用于
  他们,因为选择验证不是规划者的工作.
- 当候补选手找到更可行的点时,会反驳候选人.
  其要点经过再次筛选和核实(`MAX_VERIFICATION_ATTEMPTS = 2`.
- 政策不需要时,没有替补跑出`independently_verified`.
  或者不允许`alternate_solver`证据.

On a finite domain (`ProblemStructure.domain_size`), enumeration joins the
final verification:

- 一个详尽无遗的解析器(`orbitopt.enumeration`)是当
  余下评价涵盖域. 它的分布正是域的
  尺寸。 这是准确的,所以它单独运行,没有增加第二个替代。 A级
  域名中不匹配的域名将其删除,其他替代域以
  从前
- 关于一个单一目标问题,其域仍适合:
  替补,跑步时间加一个`EnumerationCertificate`,和警卫
  列出域本身。 这可以通过`optimality_certified`.
  候补先到:证书只取其留下的东西.
- 两人通过计分器对`max_evaluations`进行计分. N的一个域
  有关2 N评价的点数成本来核实和认证. 一个被反驳的
  候选人的第二次尝试需要更多的认证。

`capability.convergence`决定何为相会. 差异化的趋同是`heuristic_stop`,从来不是最佳的. 一个一等分的分数只在`classify`能证明对流的分数(`lp`,`convex_qp`. `certificate`会合为`lp`会合,`convex_qp`会同为`milp`会合,`exhaustive`会同为一会.

| 状态 | 何时 |
|---|---|
| `verified` | 最终警卫报告通过. |
| `unverified_best` | 一个可行的最佳办法存在,但警卫没有通过。 |
| `no_feasible` | 无合格候选人。 `result`是诚实的结果, 最少的违反,如果有的话。 |
| `budget_exhausted` | The best is not verified, and a limit ended the loop, cut or skipped part of the final verification, or was used up by the run (`outcome.budget` says where). |
| `cancelled` | 取消的检查被取消。 最终的验证被跳出. 追踪是`outcome.cancel`说在哪里 |
| `policy_violation` | 政策最终以被否决的求婚而告终. 最终的验证被跳出. |
| `refused` | 无效的 IR, `known_tool_ids(tools)` 外的一个工具 id, 一个未完成单位检查的工具绑定, 或者没有能够接受问题的解析器 。 没有任何评价。 |

`outcome.report`是`outcome.result`的终极验证,或其屏幕上没有最终验证跑出. `outcome.statuses`给出了四个状态.

### 限制会缩短时间

`outcome.budget`(追踪的`outcome.budget`)列出每个地方的极限会缩短运行时间,无论状态如何. `BudgetEvent`命名了舞台,资源(`iterations`,`evaluations`,`tokens`,`wall_s`),舞台是跑出(`stopped`)还是没有跑出(`skipped`),舞台成绩的标签,以及它所获得的津贴.

| 阶段 | 何时 |
|---|---|
| `loop` | 计程器回路结束于一限. 止所取名为名. |
| `solve` | A planner's solve stopped at its allowance: termination `max_evaluations` or `timeout`. |
| `alternate` | 最终-验证在分配时停止,否则剩下的评价不能给出任何候补`MIN_ALTERNATE_EVALUATIONS`(`skipped`). |
| `certificate` | 该政策要求`optimality_certified`,并且列举的与候补者所剩(`skipped`)不符. |
| `verification` | 验证尝试被跳过:所剩评价没有覆盖警卫的再评价. |
| `run` | 运行使用了其所有迭代,评价或符. |

A cut never decides `verified` on its own. The guard grades the evidence the
cut stage did produce: an alternate that stopped at its allocation and still
agrees with the candidate is independent evidence, and the run is `verified`
with the cut listed. A run that is not verified after a cut of the loop, the
final verification or the run is `budget_exhausted`, not
`unverified_best`. A `solve` cut alone leaves the status to the final
verification, since the planner chose that allowance and went on.

第一次E14-10运动显示为何需要该名单:四个`rosenbrock-disk-d2`细胞使用4000评价的4000,以停止理由`planner_stop`结束`verified`,因为分化相变的替补用上一个评价并停止分配. 追踪员说 只是在替补的结果里 这些赛事现在有`alternate`和`run`活动.

`loop`,`solve`,`alternate`和`run`事件从微分自己的记录(`derive_budget`)中接踵而来,所以一个旧的微分在升级时得到. A `skipped`事件没有留下其他记录,运行时间在衍生出的事件后再加. 由于 `usage.wall_s` 被忽略在摘要之外,所以不能得出一个运行级的墙钟事件;一站钟显示为 `timeout` 终止或 `max_wall_s` 停止原因. `orbitopt agent solve`每起事件会打印出一款`budget`行,工作室运行的面板会将它们列在状态下,实验记录会保留它们.

## 诊断和补救

`diagnose(result, report, capability, structure)`命名了`FailureKind`. `REMEDIES`将每种类型都绘制出有界限的补救方法,最有希望的第一. 没有补救办法触及问题。

| 失败类型 | 何时 | 补救措施 |
|---|---|---|
| `verified_local` | 证书、 详尽列举或证明对流问题的一等点。 | 停下来 |
| `local_optimum` | 一个无法证明对流的问题的第一顺序点. | 重启全局, 重新启动扰动, 停止 |
| `heuristic_stop` | 热力的凝聚 | 本地精炼, 重启全球 |
| `non_convergence` | 后端的迭代极限. | 本地精细化, 放松解析器容忍度, 切换解析器 |
| `stalled` | 搜索失败或停滞 。 | 放松解析器容忍度、 重新启动扰动、 切换解析器 |
| `infeasible` | 没有找到可行的点,也没有证明不可行。 | 切换解析器, 更改初始猜测, 重启全局 |
| `unbounded` | HIGHS证明了目标不受约束. | 停下来 |
| `evaluation_error` | 每次评价都失败了. | 更改初始猜测, 切换解析器 |
| `solver_error` | 解决者提出,或报告出错. | 切换解析器 |
| `budget` | 解决方案没有评估或时间。 | 本地精细,停车 |
| `rejected_by_guard` | `distrust`发现一个谎言. | 切换解析器 |

从选项的值或它的 `OptionSpec` 默认值中, 由 100 乘以每个解析器的容忍度, 并止于 spec 上方 。 以规则为基础的规划者每次最多放松两次。

## 规划员

`RuleBasedPlanner`是决定性的,没有使用符号. 它的排名是登记单位的排名,最专业的排名是`lp`,`convex_qp`和`milp`. 在其他的类上,它会先放出一个全局解析器,因为没有一个语法测试可以排除几个迷你. 全球解决方案之后,从点上进行局部改进。 至`max_restarts` (3) 后一轮各使用一出新出道的出道人出道后,首轮重启后未以超过`objective_rtol`击败先锋出道. 失败的解决方案需要其诊断的第一个补救办法,即计划者仍然可以执行. 一个人口解析器获得一个人口覆盖大约150世代,5到15每个变量的成员.

`LLMPlanner(provider)`通过`generate_structured`为同一 JSON对象询问 模型. 即时持有问题的类别和域名,解决者及其选项范围,其余的迭代,评价和信使,现任者以及早期每次迭代的摘要. 它没有墙钟值 所以`ReplayProvider`的磁带重放 `PROPOSAL_SCHEMA`故意留下了额外的字段开放,这样要求放松约束的回执就达到了运行时间的验证,被记录为`problem_edit`. 一个两次失败的回答是`malformed`提案. 任何其它供应商的失败都以`planner_failed`结束运行. `MockProvider`和`ReplayProvider`在没有网络的情况下运行.

`AdaptivePlanner(LLMPlanner(provider), config=..., rules=...)` (E14C-03) asks
the model only where no rule can answer, and runs `RuleBasedPlanner` otherwise.
It asks the rule planner first, then asks the model only if `consult_for` finds
a reason:

| 触发 | 当火 | 两次? |
|---|---|---|
| `modeling_ambiguity` | 编译未打开读取( `AdaptiveConfig.ambiguity` ) | 没有 |
| `scientific_hypothesis` | 类是 `multi_objective` 或 `black_box` :没有规则拥有分级,或者工具计算的内容 | 没有 |
| `structure_unrecognised` | `classify` 给一个没有快速路径的课 | 对 |
| `solver_stall` | 最后的解析被诊断为`stalled`或`non_convergence`,或者补救表被使用 | 对 |

`LP`, `CONVEX_QP`, `MILP` and `NLP` are on the fast path
(`FAST_PATH_CLASSES`), so a run on one sends no request at all and costs no
tokens; that is the point of the arm, since a deterministic classification
already names the solver on those classes. `AdaptiveConfig` sets which triggers
may fire, which classes are on the fast path, which diagnoses count as a stall,
and the cap of consults per run (3 by default); its `to_dict` is what an
experiment records as provenance. Every proposal the model is asked for carries
its trigger into the trace (`proposal.trigger`, digest-covered), and a provider
that cannot answer never ends the run (E14C Q-10): by default
(`on_provider_failure="fallback"`) the step falls back on the rule-based plan
the run would have run without the consult, and the failure rides in the trace
as `proposal.provider_error` — kind, provider, exception, message, tokens,
calls, cost, mode and fallback outcome (`ProviderErrorRecord`, see
[Version 1.4](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/runtime.md#version-14)); `on_provider_failure="strict"` keeps the pre-Q-10
behaviour, a refused proposal carrying its trigger and the provider's error.
Either way it is never a `planner_failed` run. A budget refusal stops the loop
on `max_tokens` in strict mode; under `fallback` the rule plan answers that
step too, and the run's own `max_tokens` limit still counts the tokens of the
call that crossed. A plain `LLMPlanner` has no fallback: its malformed reply is
a refused step whose record says `strict` / `failed_proposal`. The consult appears in the
prompt as one added field, so a cassette recorded before 1.3 still replays.

`RecordedPlanner(proposals)`按顺序为有记录的提案服务. `replay`用.

## 运行目录并重放

`save_run(outcome, run_dir)`写道:

| 文件 | 内容 |
|---|---|
| `problem.json` | 问了个问题 |
| `trace.json` | 追踪器,Schema `agent-trace-1.4.json`. |
| `results/<label>.json` | 运行的每个结果,满分,通过标签(`iteration-0003`,`verify-1-scipy.slsqp`. |
| `sealed/` | 其最终证据的最佳结果`seal_run`,格式`orbitopt.optimization.run/2`. |
| `tool-calls.json` | 工具调用日志, 当运行使用 `ToolView`. |
| `manifest.json` | 格式 `orbitopt.agent.run/1`:上面每个文件的SHA-256,微量文摘和被封存的跑跑的表单文摘. |

The sealed run's manifest digest lives in `manifest.json`, outside `sealed/`,
as `seal_run` asks. `save_run` returns the digest of `manifest.json` itself.
Keep it out of band, since whoever can rewrite the directory can rewrite the
manifest too.

`check_run(run_dir, *, tools=None, registry=None, expected_manifest_digest=None, alternates="recorded")`是诚信检查. 它重新执行什么。

1. 清单给出的每个文件名和封存的文件夹都去
   通过`safe_relative`. 一个带有 `..` 的名称, 一个绝对路径, 一个反弹
   or a character outside `[A-Za-z0-9_.-]` raises `UnsafePathError` before
   除了`manifest.json`之外,任何文件都会被读取。 被封存的运算单
   在读取任何封存文件之前,名字也会通过它。
2. 每个文件必须散去摘要 清单记录和
   名单必须封入`problem.json`和`trace.json`. 与
   `expected_manifest_digest`, 显示本身必须散去。
3. 追踪必须符合自己的文摘, 将问题命名为
   `problem.json`,并匹配 清单的痕量摘要。
4. 追踪中的每一项结果摘要都必须是全部结果的摘要
   保存在它的标签下, `sealed/result.json` 必须是字节
   结果是跟踪名称的最好。
5. 警卫将`sealed/`与`verify_run`重新分级,被钉在被封上.
   显示文摘。 与追踪状态相矛盾的判决是
   寻找

With `alternates="recorded"` the guard takes each final-verification
alternate's saved result as that alternate's answer. It re-checks the
alternate's point and the comparison, and runs no solver. It cannot show
that the solver produces that point. `alternates="rerun"` runs each
alternate again with its recorded allocation, seed and options from
`registry`. The guard re-evaluates points either way, so pass `tools` as the
run had them.

`CheckReport`持有`integrity`(每发现一行),警卫所持有的`report`,追踪所持有的`recorded_status`,追踪,问题和所检查的每个文件的字节. `intact`是真实的,没有发现。 `verified`也是真实的 当它也完好无损, 警卫再次通过密封跑道。 `orbitopt agent verify`跑出`check_run`,候补再跑出.

`check_run`的渔获量和它没有的:

- 一个已更改的字节,除非重新写出该运算表以匹配. 压住
  和`expected_manifest_digest`一起来抓住它
- 伪造者重写痕量和每份摘要:痕量不再
  总结所保存的结果, 或封存的结果不再重新评价
  对它的索赔。
- 伪造者重写一个不是最好的结果, 它的痕迹输入和
  每份文摘都没有被捕捉,因为没有任何东西能重新运行解决. `replay`为.

`replay(run_dir, *, tools=None, registry=None, expected_manifest_digest=None)`跑出`check_run`,候补再跑出. 然后用`RecordedPlanner`来重新执行所记录的关于`problem.json`问题的提案,并有所记录的种子,限制和政策. 它将新追踪与12记录的显著数字相提并论,墙上时钟字段被遗漏. `ReplayReport.check`就是支票,`integrity`和`sealed_verdict`从中读取. `ReplayReport.equal`是真实的,当文件没有变化,没有什么不同时. 伪造者会编辑一个结果并重新计算每个文摘仍然失败,因为解题者会重新计算结果. 其能力设定为`deterministic_given_seed`的解析器,除非复制出结果,否则显示为不同.

## 追踪

`Trace.to_dict()`对`agent-trace-1.4.json`进行验证. 每个迭代记录都持有原始建议,决定或违规情况,结果摘要,屏幕(核查,有原因的四种状态,发现代码),诊断,评价以及其成本的标志. 每个验证记录都持有候选人的标签,候补跑跑和警卫的报告. 文摘为IR's `canonical_digest` (12 显要的位数),没有`wall_s`,`wall_time_s`和`latency_s` (`orbitopt.optimization.VOLATILE_KEYS`,`result_digest`也省出). 二跑同有出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出 横跨12的数位圆形边界仍将其分出.

三个顶级的字段说是谁和什么运行了循环:

| 外地 | 内容 | 在摘要中 |
|---|---|---|
| `provider` | LLM计划员背后的聊天提供商(它的`name`),`null`计划员没有计划员. | 是:另一个供应商是另一个运行。 |
| `model` | 提供商的模型,`null`当无或未知时. | 是的,另一个模型是另一个跑步。 |
| `orbitopt_version` | 运行回路的已安装的轨道opt版本. | 不:它描述了机器(`ENVIRONMENT_KEYS`),而回放也没有比较. |

计划员宣布`provider`和`model`. `LLMPlanner`从它的聊天提供商读取,`RuleBasedPlanner`没有,而`RecordedPlanner`则把它们当作论据,`replay`从跟踪中填充. `ReplayProvider`报告提供商和模型录制的磁带,因此从磁带上重放的一首跑曲会保存所录的跑曲摘要.

`outcome.cancel`是被取消的地方,或者`null`:`iteration`是完成的重复次数,而`reason`是被取消的支票,`before_iteration`(在下一个计划员建议之前)或`before_verification`. 这是摘要的一部分。 `replay`以`CancelPoint`相接而传至`solve`,因此被取消的跑回等同.

### 1.4版本

Version 1.4 added `iterations[].proposal.provider_error`: `null` on every
proposal that did not meet a provider failure, and a `ProviderErrorRecord` on
one that did (E14C Q-10, [AdaptivePlanner](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/runtime.md#planners)). The record holds
`kind` (one of `auth`, `rate_limit`, `timeout`, `network`, `malformed_output`,
`budget_exceeded`), `provider`, the exception's class name and message, the
`tokens`, `calls` and `cost_usd` the failed consult cost, the planner's
`mode` (`fallback` or `strict`) and the `fallback` outcome (`rule_plan` or
`failed_proposal`). It is inside the digest, so a run directory says on its
own which consults failed, what each cost and what answered instead; a
fallback proposal replays through `RecordedPlanner` identically. A 1.3 (or
older) trace still loads against its own schema, and `upgrade_trace` gives
every proposal `provider_error: null`, which is what a run whose provider
never failed recorded.

### 1.3版本

1.3版本增加了`iterations[].proposal.trigger`:`null`在一项提出的规则提案上,而`{"trigger": ..., "detail": ...}`在一个适应性跑道上要求它的模型(E14C-03,[AdaptivePlanner](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/runtime.md#planners).). 它在文摘中,所以运行目录 自己说哪些电话是打来的,为什么, 一个`RecordedPlanner`重放它们。 1.2追逐`agent-trace-1.2.json`,`upgrade_trace`给出每一个提议`trigger: null`,这是没有适应性规划员记录的跑跑.

### 1.0和1.1

1.2版本增加了`outcome.budget`. 1.1追踪仍然对`agent-trace-1.1.json`负载,`upgrade_trace`给它自己的记录显示事件(`derive_budget`. 目前运行时间复制的运行是相等的,除非它因为缺少评价而跳过一个舞台,旧的跟踪无法记录.


1.1版本增加了`outcome.cancel`,`provider`,`model`和`orbitopt_version`. 1.0 追蹤仍被載入: `load_trace` 对照其`schemaVersion`名称(`TRACE_SCHEMAS`)检查每个追蹤,并按所记录的返回,其摘要被按所记录的检查. `upgrade_trace`将1.2外形与`cancel`,`provider`,`model`和`orbitopt_version`设定为`null`和所衍生出的预算事件,`check_run`和`replay`为此而工作. 因此,1.0运行时没有取消信号,就像1.0下的那样。 未取消的1.0运行回放相等,因为回放并不比作`schemaVersion`,但其回放的文摘是1.2的文摘并不同于所录. 已取消的 1.0 运行不能重放相等, 因为重放无法知道它在哪里停止 。 它仍然通过`check_run`.

## 测量运行

`tests/test_e14_05_runtime.py` runs six catalogue instances with each
planner. The scripted LLM is a `MockProvider` whose function reads the
runtime's prompt and answers: a global or specialised solve first, a local
refinement from the incumbent, restarts with new seeds for a heuristic, then
stop. Measured with seed 0 on one machine (macOS arm64, Python 3.12, scipy
from the `orbitopt-py312` environment). The rule-based rows were re-measured after the solver adapters
started to restore band points; the two that moved gained 1 and 3 verification evaluations, and the LLM
rows were not re-measured:

| 实例 | 规划员 | 状态 | 目标(参考) | 解决方案 | 评价,循环 | 评价,验证 | 限制 | 键 |
|---|---|---|---|---|---|---|---|---|
| cqp-worked-d 2 | 规则 | 已核实 | 0.5 (0.5) | 1 | 7 | 801 | 4000 | 0 |
| cqp-worked-d 2 | LLM | 已核实 | 0.5 (0.5) | 1 | 7 | 800 | 4000 | 555 |
| 叶-温多尔-德 2 | 规则 | 已核实 | 36 (36) | 1 | 2 | 396 | 4000 | 0 |
| 叶-温多尔-德 2 | LLM | 已核实 | 36 (36) | 1 | 2 | 393 | 4000 | 617 |
| 背包-p 01-n 10 | 规则 | 已核实 | 309 (309) | 1 | 2 | 2051 | 20000 | 0 |
| 背包-p 01-n 10 | LLM | 已核实 | 309 (309) | 1 | 2 | 2051 | 20000 | 769 |
| 拉斯特里金-d 5 | 规则 | 已核实 | 1.4e-14 (0) | 4 | 5678 | 2170 | 10000 | 0 |
| 拉斯特里金-d 5 | LLM | 已核实 | 1.4e-14 (0) | 2 | 3757 | 3131 | 10000 | 1038 |
| rosenbrock-d20 | 规则 | 已核实 | 4.1e-10 (0) | 4 | 26271 | 7926 | 40000 | 0 |
| rosenbrock-d20 | LLM | 已核实 | 1.5e-9 (0) | 2 | 17500 | 12311 | 40000 | 1578 |
| 缩略语 -1e-10 | 规则 | 已核实 | 5 (5) | 3 | 479 | 2051 | 4000 | 0 |
| 缩略语 -1e-10 | LLM | 已核实 | 5 (5) | 4 | 646 | 2051 | 4000 | 1583 |

限制这些数字的是什么:

- 在对流和线性实例中,循环需要解决一个问题,
  验证成本最高. 这个费用是另外的差别
  演变是趋同的,而不是预算:它远远低于其份额。
- 在Rastrigin和Rosenbrok上 环路花的是计划者给的
  差异演化,每轮剩余的一半,因为
  解析结束于评价限制。 规则规划员的第二个
  圆形没有改善,所以它的重启就在那里结束.
- 在两个有限度的域上,进行点数验证。 `knapsack-p01-n10`有
  1024分:计分候补花1024分,是警卫自己的分数.
  多点1024,最终报告通过`optimality_certified`.
  我也一样。 整合实例(4规则为N至512;2048分)
  有不同的进化和统计。 点数替代
  N=5与2048评价,故跑为`verified`. 1470
  剩下的评价无法涵盖第二次列举,因此
  `optimality_certified` 留在未评估. 在列举之前,它没有
  和`unverified_best`。
- `knapsack-p07-n15` (32,768分) 默认限制为30,000为:
  与HIGHS相对的差分演化验证,不计数.
  通过100,000评价,基于规则的运行得到核实和认证
  65,539. 在1456的一次突起中,
  被计数候补和警卫自己的计数所反驳,
  在1458的第二次尝试中被验证.
- Rastrigin的未转动优化是盒子中心,SLSQP从这里开始
  默认。 那边的替补支票几乎都一样 变相变体
  没有这样的捷径。
- Tokens是模拟的词数, 即时加回复, 所以他们显示如何
  迅速增长 与历史, 不是什么真正的模型 将法案。 这个
  计数解析器的条目在提示中添加了 Knapsack 上的 32 令牌
  和80的融合案件, 超过两个和四个电话。

## 测试

`tests/test_e14_05_runtime.py`针对一个独立的计数器(每个评分必须调用的工具),一个无视其预算,迭代,代号与时钟限制的解析器,一个脚本LLM要求放松约束,改变目标,放松验证政策,命名一个未知解析器,请求10 ^ 12评分或从域外开始,每一个失败的解析器和问题,取消,回放和篡改检测,确定性,E14-10断层注射器通过运行时间. 在该检查中,一个故障解析器返回一个解析器可以执行的`benchmarks/e14_spec/faults.py`的八个结果断层,在对流QP和LP上,每个结果断层都有一个脚本并有基于规则的规划器. 第九个是被篡改的文物,适用于运行目录. 从未报告过任何错误的结果。

```bash
PYTHONPATH=src python -m pytest -q tests/test_e14_05_runtime.py
```
