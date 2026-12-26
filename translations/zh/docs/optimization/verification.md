# Verification guard

`orbitopt.optimization.verification`分为`OptimizationResult`分来对抗它应该回答的问题. 它从来不相信结果对自己的看法。 结果的四个布尔是索赔(`solver_converged`、`constraints_satisfied`、`independently_verified`、`optimality_certified`)。 警卫是靠自己获得每个地位,不能证实的说法本身就是一个结论。 IR问题在[Optimization IR](ir.md)被描述.

## 职等结果

```python
from orbitopt.optimization.verification import ReferenceSolution, result_digest, verify_result

evidence = ReferenceSolution(id="doc", value=0.5, source="worked example",
                             problem_digest=problem.digest(), result_digest=result_digest(result))
report = verify_result(problem, result, evidence=[evidence])
report.verdict                                      # Outcome.PASSED
report.statuses["independently_verified"]           # StatusOutcome(passed, reason, evidence_ids=("doc",))
report.codes                                        # finding codes, empty here
```

`verify_result(problem, result, *, policy=None, evidence=(), artifact_digest=None, solved_problem=None, tools=None, seed=0)`从不升起. 警卫内部的错误变成了`guard_error`的发现和失败的判决.

| 参数 | 含义 |
|---|---|
| `policy` | 默认为 `problem.verification`. 它列出了所需的状况和容忍度。 |
| `evidence` | `independently_verified`的证据项目,以及下限和盘点证书. 警卫检查每个物品本身。 |
| `artifact_digest` | 文摘在存储时记录了结果. 它必须等于`result_digest(result)`. |
| `solved_problem` | 解决者实际运行的问题, 当它与分级的问题不同。 缓存命中并不是一个论据:它是`result.provenance.cache_key`,结果摘要涵盖的. |
| `tools` | `ToolCall`目标和限制的解决者,通过工具id. |
| `seed` | 检查下限证书的样本的种子 。 |

`result` may also be the dict form. The guard checks it against
the result schema its `schemaVersion` names (`optimization-result-1.1.json`,
or 1.0 for an older document) first, so a missing field gives
`malformed_result`.

## 每个状态如何产生

每个状态是`passed`,`failed`或`not_assessed`,有其理由和证据存在.

| 状态 | `passed` 当 | `failed` 当 | `not_assessed` 当 |
|---|---|---|---|
| `solver_converged` | `termination`为`converged`. | 其他任何终止。 | 从来没有。 |
| `constraints_satisfied` | 警卫通过`result.x`重新评价了`OptimizationProblem.evaluate`,而`constraint_tol`所持有的每个约束性,整体性规则,离散选择和硬约束,都必须同意. `OptimizationProblem.constraints_satisfied`. | 缺少一个值,而不是一个数字或者没有限制,或者域或约束被违反,或者问题在点上没有定义. | `ToolCall`没有解析器,或者提出工具. |
| `independently_verified` | 至少一个允许的证据项目证实了这一结果并同意重新评价的目标。 没有经过验证的项目有异议。 | 经审定的项目有异议. | 无证据项目验证. |
| `optimality_certified` | 警卫对一个有限度域的列举发现没有什么更好的,或者KKT证书通过,没有下限的证书被反驳. | 这一点是行不通的, 点数发现一个更可行的点, KKT 检查失败, 或者一个下限证书被反驳 。 | 未要求, 问题在可认证类之外, 或无法评价点 。 |

当保险单需要时,当结果声称需要时,或者当提供了低限或清点证书时,警卫会尝试`optimality_certified`.

## 判决

只有`policy.required`的每个地位通过,没有发现是致命的,判决是`passed`. 当要求的状态失败或者任何发现都是致命的时,是`failed`. 否则就是`not_assessed`. 不要求任何地位的政策永远不会通过。

这些检查给出了致命的发现,无论状况如何:

- `problem_mismatch`:`result.problem_digest`不是问题摘要.
  结果声称答案。 问题是`solved_problem`何时
  和分级的问题。
- `unauthorized_relaxation`和`formulation_mismatch`:已经解决的问题的.
  `hard_constraint_fingerprint()`与分级问题不同. 拓宽
  域名、 已丢弃或解锁的用户约束, 或 放松了的右侧
  这是放松。 对用户目标的任何其他更改,锁定约束,
  变量或参数是一个配方不匹配。 保留
  指纹,例如附加的代理约束,作为
  `revised_problem`. 然后根据最初的问题来分级。
- `stale_cache`:存储在另一个问题文摘下的一个条目被缓存击中.
- `digest_mismatch`:`artifact_digest`或被封存的文件不匹配.
- `objective_mismatch`,`residual_mismatch`和`non_finite`:索赔价值
  与警卫的重新评价不同 或者是NaN还是无限的
- `constraint_violation`和`domain_violation`:点断了束缚或
  约束,或整体性规则或独立选择。
- `claim_contradicted`:结果声称警卫没有通过.
- `forged_verification`:一个证据项来自结果自己的解析者.
- `malformed_result`, `malformed_artifact`, `missing_file`, `invalid_problem`
  和`guard_error`.

`missing_evidence`,`evidence_mismatch`,`evidence_disagrees`或`certificate_unsupported`等注释解释状态. 他们不会自己辜负判决。 当需要他们解释的状态时,他们仍然屏蔽通行证。 `FindingCode.fatal`将两种说法分开.

## 索赔 (E14C-04)

The verdict is a policy check, not a word to show a user. A single `VERIFIED`
label read as "globally optimal", which is never what the statuses said. The
guard's statuses support one of five claims, named by
`orbitopt.optimization.verification.VerificationClaim`;
`claim_from_report(report)` (and `claim_from_statuses` for a raw status mapping)
returns the strongest one the evidence supports:

| 索赔 | 何时支持 |
|---|---|
| `Global Optimality Certified` | `optimality_certified`通过:KKT在对流下,是下限的证明,或被点出. |
| `Independent Agreement` | `independently_verified`通过;`optimality_certified`不一定通过. |
| `Local Optimality Checked` | `solver_converged`通过;没有独立检查最佳人选. |
| `Feasibility Verified` | `constraints_satisfied`通过;没有检查任何优化性. |
| `Uncertified Best Known` | 记录了一点,但没有任何进展。 |

每个索赔要求通过`constraints_satisfied`,而更强的索赔包括较弱的索赔。 有致命发现的报告被封杀 `Uncertified
Best Known` 不论状况如何;将任何情况归为等级的报告都无任何主张。 协议从未达到最高要求:几个独立的非汇合优化器汇合到同一点,支持`Independent Agreement`,不再支持,因为他们的协议不是证书. 只有`optimality_certified`通过——一个有效性条件,而不是证实——才使得 `Global Optimality
Certified` 没错 `VerificationClaim.label`和`.meaning`是UIs,CLI和报告必须使用的词,所以没有表面发明自己的摘要.

## 证据

Every evidence item names `problem_digest` (`problem.digest()`) and
`result_digest` (`result_digest(result)`). An item with a missing digest, a
digest of another problem or result, or a kind that
`policy.independent_methods` does not allow never counts. Evidence inside
`result.evidence` is the solver vouching for itself. The guard ignores it and
records `self_attestation`.

| 类型 | 仁爱 | 警卫检查什么? |
|---|---|---|
| `AnalyticalOptimum` | `analytical` | 一个不空的`derivation`. `x`被授予后,警卫检查`x`是否可行并达到`value`. 然后将`value`与`objective_rtol * max(1, abs(value))`内部重新评价的目标相提并论. |
| `ReferenceSolution` | `reference_solution` | 一个不空的`source`. 容忍度是`min(tolerance, objective_rtol * max(1, abs(value)))`,因此参考可以收紧政策,但绝不放松政策. |
| `AlternateSolverCheck` | `alternate_solver` | 警卫给`solver(problem)`打电话 返回的结果必须回答分级的问题,并且来自申报的`solver_id`,它必须与分级的结果不同. 它对重新评价的观点必须是可行的。 比结果更好的目标反驳了结果. 更糟的就是没有结果。 后卫将目标比作给出的目标;溶解器适配器只在无法还原时报告一个波段点(见下文). |
| `LowerBoundCertificate` | `optimality_certificate` | 见下一节. |
| `EnumerationCertificate` | `enumeration_certificate` | 请求,不是要求。 警卫列举了域本身. 见下一节. |

`policy.independent_methods`列出`independently_verified`的方法. 它不适用于仅涉及`optimality_certified`的两种证书类型(`CERTIFICATE_KINDS`. 证书的文摘必须仍然标出这个问题和这个结果,它的`producer`不能成为结果的解决者.

`AlternateSolver`是一个协议:任何可调用`OptimizationProblem`并返回`OptimizationResult`. 守卫船没有自己的解决者。

### 容忍乐队的候补

`constraint_tol` is the verification tolerance and stays the only one the
guard uses. A feasible point that uses the band can beat the exact optimum
by its multiplier times its violation, so an alternate that presses against
the band can refute an exact result. In the first E14-10 campaign the
differential-evolution alternate on `cqp-equality-d3` found
f = 0.5454535 at violation 9.54e-7, which is f* - (12/11)(9.54e-7), and
refuted SLSQP's exact 6/11.

The guard's rule did not change. Refutation is the safe direction: it can
fail a correct result, never pass a wrong one, and telling a bought gain
from a real one needs the multiplier, which the guard would have to
estimate. The solver adapters fix the comparison at its source instead: they
rank clean points first and restore their best band point onto the
constraints before they report it
([solvers](https://github.com/zangjiucheng/orbitopt/blob/main/docs/optimization/solvers.md#the-tolerance-band-is-not-room-to-optimise)). The
restored alternate on that instance answers 0.54545454545465, within
1e-13 of 6/11, and agrees. An alternate that cannot restore its point (no
evaluations left, a failed evaluation) still refutes as before.

## 警卫能证明什么

`optimality_certified`只通过一个由警卫自己计算出来的证书:一个有限度域的点出,或者一个对流问题的KKT条件.

### 编号

An `EnumerationCertificate(id, problem_digest, result_digest, objective=None, max_points=MAX_ENUMERATION_POINTS)`要求警卫评价域名的每个点(`enumeration_certificate`. 它适用于一个单一目标问题,每个变量都使用有限的许多值:二进制、离散或有两边界限的整数(`Variable.domain_values`.)。 这些域的产物最多有`min(max_points, MAX_ENUMERATION_POINTS)`分,`MAX_ENUMERATION_POINTS`为1,048,576(2 ^ 20),无论项目要求什么. 警卫用自己的点检 包括工具 将每个可行点的目标与结果进行比较

- `passed`:没有可行的分数比结果多
  目标意义上的`objective_rtol * max(1, abs(f))`. 这是
  任何目标的证据,包括一个黑匣子,因为什么都没有了
  出来。
- `failed`:一个可行的点击倒了它. 发现点的名字
- `not_assessed`:一个变量是连续的或未绑定的,域为
  大于上限,问题有多个目标,或者某个点
  无法评估(没有解析器,或提出工具),因为这一点
  这可能是更好的一个。 警卫接着拿到KKT证书
  也不适用于个别问题。

在表达的域外的一分是不可行的,就像其他的卫兵一样. 点数每点花费一个评价,这就是为什么它只按要求运行,从不运行在平面屏幕上.

An enumeration solver's own convergence is never a certificate. Its result
counts toward `independently_verified` as an `AlternateSolverCheck`, like
any other alternate solver. Only the guard's own enumeration passes
`optimality_certified`.

### KKT条件

KKT证书(`kkt_certificate`)适用于这些属性的问题:

- 它只有一个目标,每个变量都是连续的。
- 目标是在结构上采用2或以下的多名制。
  变量。 参数和字数算作常数. 赫西安人
  目标在最小值和负值时为正半定值
  最大时半定时. 其最小的等值必须至少是
  `-1e-8`是它最大的条目.
- 每一种限制都是结构性的。
- 没有通过 `ToolCall` 来评估。

This class covers linear programs and convex quadratic programs. For them,
the KKT conditions are sufficient for global optimality. The guard computes
gradients by central differences with step `max(1, abs(x_i))`, which is exact
for quadratics up to rounding. An inequality is active when its residual is
within `10 * constraint_tol * tolerance_scale(rhs)` of zero. The multipliers come
from a least-squares solve on the active set. While an inequality multiplier
is negative, that constraint leaves the set and the solve repeats. The point
passes when the stationarity residual is at most
`optimality_gap * max(1, max abs(grad f))` and complementarity is at most
`optimality_gap * max(1, abs(f))`. Primal feasibility comes from
`constraints_satisfied`.

Every other problem is `not_assessed` by KKT: non-convex objectives
(Rosenbrock, Rastrigin, an indefinite quadratic), mixed-integer and discrete
problems, multi-objective problems and tool-evaluated problems. A discrete
problem whose domain is small enough can still be certified by enumeration.
**This guard never certifies global optimality of a continuous non-convex
problem**, even when the point is the known optimum.

`LowerBoundCertificate`表示约束及其衍生. 警卫检查结果是否在`optimality_gap`达到约束. 它还试图反驳可行套子的种子样本上的束缚:一半的样本覆盖了可变框,一半是结果点的小扰动. 被反驳的约束或未实现的约束不能达到这一地位。 采样无法证明一个束缚,所以生存的束缚不能通过状态. 在对流问题上, KKT 证书决定了 。 在任何其他问题上,状况仍为`not_assessed`. 取样也可能错过一个小盆地,就像当地最低的拉斯特里金一样. 因此,证书是一种反驳性检查,而不是证据。

## 密封跑道

`seal_run(problem, result, evidence, run_dir)`
writes four files and returns the manifest digest:

| 文件 | 内容 |
|---|---|
| `problem.json` | `problem.to_dict()` 解决器运行的问题 。 |
| `result.json` | `result.to_dict()`,其`provenance`记录有缓存命中. |
| `evidence.json` | 证相品. `AlternateSolverCheck`被存储而无需调用. `EnumerationCertificate`被保存在原地,所以`verify_run`再次列举了域. |
| `manifest.json` | 格式 `orbitopt.optimization.run/2`,每个文件的精确字节的 `sha256:`摘要, `problem.digest()`和 `result_digest(result)`. 1格式保存了`evidence.json`格式的缓存记录;一个1格式运行因格式错误被拒绝. |

每个文件都是Canonical JSON:排序的密钥,紧凑的分隔器,UTF-8,没有NaN或无限. `verify_run(run_dir, *, problem=None, policy=None, alternate_solvers=None, tools=None, expected_manifest_digest=None, seed=0)`从档案中重新整理出所有内容. 缺少的文件,被更改的字节或文摘不匹配,会给一个与发现相关的失败报告,而后卫从被修改的运行中没有任何成绩. 把`problem`分到分级 来对付被问到的问题 没有它,运行被分级到自己的`problem.json`,所以谁写目录会选择问题. 任何可以重写目录的人也可以重写表. 保留`seal_run`返回的文摘,并传出为`expected_manifest_digest`.

The manifest records the SHA-256 of exact bytes, not the 12-digit quantised
digest that the IR uses. A tamper seal must catch a change in the 13th digit
of `x`. The quantised `result_digest` identifies a result for evidence
pinning, and it is not a tamper seal. It leaves out the wall-clock keys of
`orbitopt.optimization.VOLATILE_KEYS` (`wall_s`, `wall_time_s`, `latency_s`)
at any depth, as the agent trace digest does, so two runs that found the
same answer the same way share a result digest. The byte digests still seal
`wall_time_s`.

## 错误矩阵

`tests/test_e14_06_verification_guard.py` applies all nine injectors of
`benchmarks/e14_spec/faults.py` to an honest artifact of each of the 25
catalogue instances that the IR can express. The other instances use black
boxes, have several objectives or store no optimiser. Each faulty artifact
is graded twice, once with `verify_result` and once from a sealed run with
`verify_run`. Of the 450 graded cells, none passes, and each one names the injector's reason
among its findings. Rerun the matrix with this command:

```bash
PYTHONPATH=src python -m pytest -q tests/test_e14_06_verification_guard.py -k "fault_is_never or honest_benchmark"
```

盘点证书有自己的矩阵运行. 三个目录的背包最多有4096分(`knapsack-p02-n5`分,`knapsack-p01-n10`分,`knapsack-2d-n12`分)得到每个注射器,一个`EnumerationCertificate`被钉入出错的结果并需要所有四个状态. 每一个都是在记忆和密封运行中分级的。 在54细胞中,没有通过,每个名字都是注射者的原因. 每个人的诚实最佳表现都通过证书传递所有四个状态. 伪造的证书从未通过 `optimality_certified` : 一个在不优化的可行点上失败, 一个被钉在另一个结果或问题上, 一个来自结果的解析器, 一个命名一个未知的目标, 一个其封顶不覆盖域, 一个在大于全球封顶的域上是 未评估 。

```bash
PYTHONPATH=src python -m pytest -q tests/test_e14_06_verification_guard.py -k "enumeration or finite_hosts"
```
