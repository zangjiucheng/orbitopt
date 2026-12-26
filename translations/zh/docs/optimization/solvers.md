# 解决方案

`orbitopt.optimization.solvers`把每个解码器都放在一个呼叫后面. 你将同样的[IR problem](ir.md)交给任何兼容的解析器,并总是拿回`OptimizationResult`. 每个解析器都声明它能承受什么,而`orbitopt.optimization.classify`从IR得到问题的结构,因此代理运行时间和一个基于规则的选择器可以在解析器中选择,而不运行任何东西.

```python
from orbitopt.optimization import Budget, parse_problem
from orbitopt.optimization.solvers import default_registry

registry = default_registry()
problem = parse_problem(data)
for solver in registry.compatible(problem):            # installed and capable, most specialised first
    result = solver.solve(problem, budget=Budget(max_evaluations=4000), seed=1)
    print(solver.capability.solver_id, result.termination.value, result.objective_values)

registry.solve_with(problem, "scipy.highs")            # the same call, by id
```

`solve(problem, *, budget=None, seed=0, x0=None, options=None, tools=None)`
takes `problem.budget` when `budget` is `None`. `x0` maps variable names to a
start, and `tools` maps `ToolCall` ids to callables, as
`OptimizationProblem.evaluate` takes them.

## 结构:`classify`的决定

`classify(problem)`返回一个`ProblemStructure`:每个目标一个`Form`,最一般的制约形式,以及问题是否拥有整数,二进制或离散变量,平等约束和每个变量的有限界限. `domain_size`是变量产品域的点数,当每个变量都取出有限的许多值(二元值,离散值,或有两边的整数),而`None`则不然. 此决定精确于表达式语法树. 每个表达式被扩展为具有理性系数的多诺米. 变量中不属于多名性的任何子树都保持不透明原子. 没有任何函数被采样 。

| 表单 | 含义 | 实例 |
|---|---|---|
| `LINEAR` | 扩展后最多为 1 | `x/2`, `(x+1)**2 - x**2`, `sin(x) - sin(x)` |
| `QUADRATIC` | 2 | `x*y`,`x**k` 有参数`k = 2` |
| `SMOOTH` | 高等多诺米,或仅由域内平滑函数所建原子 | `x**3`, `1/x`, `x**0.5`, `exp(x)` |
| `NONSMOOTH` | 原子对变量应用 `abs`, `min`或 `max` | `abs(x)`, `max(x, 1)` |
| `BLACK_BOX` | a `ToolCall` | |

标题`ProblemClass`遵循这个优先:`multi_objective`,`black_box`,再用`milp`或`minlp`来表示整数问题,再用`nonsmooth`,`lp`,`convex_qp`(其黑森州通过其意义上的精确合理的正-半限测试,具有线性限制),`box_smooth`(除界限外没有限制)和`nlp`.

可判定性,并被报告:线性,四相,四相目标对等,可变类型,界限,约束感和客观计数. 不可判定,而且从未声称:非线性问题是凸起式还是多式,什么是工具计算. 没有"全球"类,因此基准的"Rastrigin"和"Acley"例被归类为"`box_smooth`". 两个限制使答案保持保守,但永远不会出错。 不使用直译身份,因此`sin(x)**2 + cos(x)**2`读作`SMOOTH`. 超越`MAX_TERMS`(2000)术语的扩展会变成原子. `SMOOTH`不承诺一个参数会到达域边界的衍生物:`sqrt(x**2)`读作平滑,虽然它等于`abs(x)`.

## 内建解析器

| `solver_id` | 带 | 整数 | 制约因素 | 所需边界 | 趋同意味着 |
|---|---|---|---|---|---|
| `scipy.highs` | 线性, 一个目标 | 是( 扩展为二进制) | 是, 以等号表示 | 没有 | `certificate` |
| `scipy.slsqp` | 平滑, 一个目标 | 没有 | 是, 以等号表示 | 没有 | `first_order` |
| `scipy.lbfgsb` | 平滑, 一个目标 | 没有 | 只限 | 没有 | `first_order` |
| `scipy.differential_evolution` | 任何东西,一个目标 | 对 | 是, 以等号表示 | 对 | `heuristic` |
| `cma.cma_es` | 任何东西,一个目标 | 没有 | 只限 | 对 | `heuristic` |
| `pygmo.nsga2` | 任何目的,若干目标 | 对 | 只限 | 对 | `none` |
| `orbitopt.enumeration` | 任何东西,一个目标,每个可变的有限域,最多2 ^ 20分 | 对 | 是, 以等号表示 | 有( 有限域) | `exhaustive` |
| `orbitopt.saa` | an [uncertain problem](uncertainty.md) one expectation or mean-variance scores | 没有 | 是,平均数,持平数 | 对 | `first_order` |
| `orbitopt.risk` | an [uncertain problem](uncertainty.md) one chance, CVaR or expectation scores | 没有 | 是:高斯准确切入,CVAR和情景内限;等值平均值d | 对 | `first_order` |
| `robust-counterpart` | 一个被攻击的`UncertainProblem`是最坏的情况(从来没有一个普通的问题,所以`compatible`从不返回). | 没有 | 是, 以等号表示 | 没有 | `certificate` |
| `orbitopt.dro` | `UncertainProblem`被攻击的物品为`dro_expectation`(从来就不是一个平凡的问题,所以`compatible`从不返回). | 没有 | 是, 最坏情况, 只在分开后才相等 | 没有 | `first_order` |
| `orbitopt.robust-surrogate` | an [uncertain problem](uncertainty.md) one expectation, worst-case or CVaR operator scores | 没有 | 是,平均数,持平数 | 对 | `none` |

`SolverCapability` carries these columns plus `needs_gradients`, `is_global`,
`deterministic_given_seed`, `iteration_cap` (the backend has its own
iteration limit), `options`, `max_domain_size` (set by a solver that walks
the whole domain: it takes a problem only when `domain_size` is at most this)
and `unavailable_reason`. A solver whose backend
module cannot be found stays registered. Its `unavailable_reason` names the module, `compatible` leaves it
out, and calling it returns `Termination.ERROR` rather than raising. `cma` is
not vendored, so `cma.cma_es` is unavailable until `pip install cma`.
`rejection(structure)` says in words why a solver cannot take a problem.

**Iteration limits.** Every adapter enforces `Budget.max_evaluations` and
`Budget.max_wall_s`. `Budget.max_iterations` is the agent runtime's loop cap
and no solver reads it. A backend's own iteration limit is a separate
argument, `solve(..., max_backend_iterations=N)`: `maxiter` for SLSQP,
L-BFGS-B, differential evolution and CMA-ES, and generations for NSGA-II.
Passing it to a solver without `iteration_cap` (HiGHS) raises `ValueError`.

`options` maps each option `solve` accepts to an `OptionSpec`: its type
(`bool`, `int`, `float` or `str`), its closed range `[low, high]` or its
`choices`, and `tolerance`, which marks a convergence tolerance of the solver
(never a problem tolerance) together with the `default` the backend runs
with. `solve` raises `ValueError` for an option the solver does not declare
or a value outside its spec. The agent runtime validates a planner's options
against the same specs and loosens only the options marked `tolerance`.

| 解决方案 | 选项(用黑体表示) |
|---|---|
| `scipy.highs` | **`mip_rel_gap`** [0, 1e-4], default 1e-9; `presolve` |
| `scipy.slsqp` | **`ftol`** [1e-16, 1e-2], default 1e-10 |
| `scipy.lbfgsb` | **`ftol`** [1e-16, 1e-2], default 2.2e-9; **`gtol`** [1e-16, 1e-2], default 1e-5 |
| `scipy.differential_evolution` | `popsize` 4-100; **`tol`** [0, 0.1], default 0.01; `atol` [0, 0.1]; `mutation` [0.1, 1.9]; `recombination` [0, 1]; `polish`; `strategy`; `init` |
| `cma.cma_es` | `sigma0` [1e-12, 1e12]; `popsize` 4-100; **`tolfun`**, **`tolx`** [1e-16, 1e-2], default 1e-11 |
| `pygmo.nsga2` | `population` 8-1000 (a multiple of 4); `cr` [0, 0.99]; `eta_c` [1, 99]; `m` [0, 1]; `eta_m` [1, 99] |
| `orbitopt.enumeration` | `max_points` 1 to 2^20, an integer: a lower cap for one solve |
| `orbitopt.saa` | **`gap_target`** [1e-6, 1], default 0.02; `samples` 8-200000, default 64; `validation_samples` 8-200000, default 256; `batches` 1-32, default 4; `confidence` [0.5, 0.999], default 0.95; `method` `monte-carlo`/`latin-hypercube`/`sobol`; `antithetic`; `crn`; `inner` `slsqp`/`differential-evolution`; `adaptive`; `growth` 2-8, default 2; `max_samples` 8-1000000, default 8192 |
| `orbitopt.risk` | `samples` 8-200000, default 256; `validation_samples` 8-200000, default 2048; `confidence` [0.5, 0.999], default 0.95; `report_alpha` [0.5, 0.999], default 0.95; `method` `monte-carlo`/`latin-hypercube`/`sobol`, default `sobol`; `antithetic`; `reformulation` `auto`/`exact`/`cvar`/`scenario`, default `auto` |
| `robust-counterpart` | `max_cutting_rounds` 1-500, default 40; **`cut_tol`** [1e-12, 1e-2], default 1e-7 |
| `orbitopt.dro` | `atoms_per_axis` 2-2000, default 16; `max_atoms` 4-20000, default 256; `ground_metric` `l1`/`l2`/`linf`, default `l2`; `validation_samples` 8-200000, default 256; `confidence` [0.5, 0.999], default 0.95 |
| `orbitopt.robust-surrogate` | `n_initial` 0-4096, default 0 (auto); `pool_size` 0-1000000, default 0 (auto); `xi_samples` 8-2048, default 32; `adversarial_samples` 8-4096, default 64; `validation_samples` 32-4096, default 128; `confidence` [0.5, 0.999], default 0.95; `beta` [0, 50], default 2.0; `kernel` `rbf`/`matern32`; `restarts` 1-20, default 3; `recovery_policy` `regularized-gp`/`raise`; `max_evaluations_if_unbounded` 8-1000000, default 200 |

Three `orbitopt.dro` arguments are certification inputs instead of options:
`solve_dro(up, lipschitz={"cost": 12.0})` declares a Lipschitz constant of an
attacked item along its uncertainty axis, which is what buys a bound over the
continuum between grid atoms, `convex=("cost",)` declares the item convex along
that axis, the premise of the exact moment chord bound that atom values alone
cannot establish, and `require_continuous_support=True` refuses the
run unless every attacked item's certificate is exact over that continuum. What
a result's number is certified over is its `scope`, and the verifier re-derives
the claim: see [the DRO section of the uncertainty
guide](https://github.com/zangjiucheng/orbitopt/blob/main/docs/optimization/uncertainty.md#what-the-answer-is-certified-over).

`compatible`由`max_form`,约束,等和整数支持,`is_global`将有能力的解子从最小到最一般,不管解子是否行走整个域(它最后来),然后`solver_id`. 命令不取决于登记顺序。 无法检测出多式联运问题,因此对其中之一来说,排名第一的解决者可能是本地方法. 选择一个全球性的解答者是呼叫者的工作。

## 每个适配器都遵守合同

**One evaluation is one point.** Every point a backend asks about goes
through the adapter's `Evaluator`. It refuses the call that would exceed
`max_evaluations` or `max_wall_s` and raises before evaluating, so a budget
is never exceeded by even one evaluation. Finite-difference points count.
The objective and the constraints at the same point count once. HiGHS reads
coefficients, so it spends exactly one evaluation: the IR's evaluation of its
answer.

**Values come from the IR.** A maximised objective is negated for the
backend and reported un-negated. `objective_values`, `constraint_residuals`
and `x` are the IR's own evaluation of the reported point. For one objective
that point is the best evaluated point: clean feasible points by objective,
then the other feasible points by objective, else least violation (see
[the tolerance band](https://github.com/zangjiucheng/orbitopt/blob/main/docs/optimization/solvers.md#the-tolerance-band-is-not-room-to-optimise)). A point whose evaluation failed is never
chosen, so when every evaluation fails the result has an empty `x` and
`constraints_satisfied` is false, even on a problem with no constraints.
Otherwise `constraints_satisfied` comes only from
`OptimizationProblem.constraints_satisfied`. `independently_verified` and
`optimality_certified` stay false; the verification guard sets them.

**Termination, in order:** `error` (a backend exception, a backend that
reports failure, or every evaluation failing), then `unbounded` (HiGHS
proved the objective unbounded), then the adapter's budget
(`max_evaluations`, `timeout`), then `infeasible` (no feasible point found),
then `converged` (the backend's own flag), then the backend's own iteration
limit or `stalled` (an SLSQP or L-BFGS-B line search that failed, or a
CMA-ES stop that is neither convergence nor a limit), and otherwise `error`
with the backend's message. `solver_converged` is true exactly when the
termination is `converged`. A backend that claims success at an infeasible
point is reported `infeasible`. From HiGHS, `infeasible` is a proof. From
the other solvers it means they stopped without finding a feasible point.

**What `solver_converged` is worth** depends on `capability.convergence`.
`certificate` means HiGHS proved optimality within its gap (default
`mip_rel_gap` 1e-9). `exhaustive` means every point of the finite domain was
evaluated, so the reported point is the global optimum within the
constraint tolerance, for any objective. `first_order` means a KKT point,
which is the optimum only on a convex problem. `heuristic` means the population stagnated, so the
point can be wrong: with seed 1, differential evolution converges at 1456 on
`knapsack-p07-n15`, whose optimum is 1458. `none` means NSGA-II has no convergence test and
never reports converged.

## 忍耐乐团是无法优化的

`constraint_tol`决定哪些点是可行的. 它没有使两个可行的要点按目标进行比较。 使用乐团的一分通过它的违规购买来击败精确的受限最佳:第一顺序,约束的拉格兰奇乘以违规. 分化进化将乐队视为它的束缚(`g <= tol`,`|h| <= tol`),因此它会向乐队的边缘打压. SLSQP可以停止限制以外的有限度分辨步骤. 第一次E14-10运动分别衡量:

| 实例 | 点 | 违反 | 乘数 | 乘以x违反 | 目标 - 最佳 |
|---|---|---|---|---|---|
| `cqp-projection-d2`: min (x-2)^2+(y-1)^2, x+y <= 1, f* = 2 at (1, 0) | SLSQP, (1 + 2^-26, 0) | 1.49e-8 | 2 | 2.98e-8 | -2.98e-8 |
| `cqp-equality-d3`: x+y+z = 1, f* = 6/11 at (6, 3, 2)/11 | 差异演变 | 9.54e-7 | 12/11 | 1.04e-6 | -1.04e-6 |

两个"击败"最佳效果 完全通过乐队让他们买什么。 第二个缺口大于后卫的协议容忍度(`objective_rtol = 1e-6`乘以最大(1,6/11)),因此候补的乐队点反驳了SLSQP的准确点. 有两个规则可以阻止它,在每个适配器:

1. **Clean first.** A feasible point is clean when no constraint uses more
   比其乐队的`SELECTION_FRACTION = 1e-6`(`band_fraction`. 最好的一个
   分数按目标排列干净分数,再按目标排列带分数。 A级
   干净点最多可以买到百万分之一的乐段边缘可以:
   2.98e-14 on `cqp-projection-d2` and 1.04e-12 on `cqp-equality-d3`, both
   below the 1e-8 the spec asks of a QP.
2. **Restore, then compete.** When the best band point beats every clean
   一,适配器在报告前将它移动到它的制约上:
   `RESTORE_STEPS = 3`高斯-牛顿阶梯,每个解决`J dx = -g`
   在连续坐标上方的`dx` `g` 持有所有平等
   剩余和每一次不平等 超过干净的门槛值和`J`
   来自于前方差异,每个坐标一个评价。 A级
   协调步骤会推过一个被剪断的束缚 并被扣在那里。
   恢复的点通过相同的`Evaluator`,所以被报告.
   当它是干净的, 击败干净最好的, 和它的目标
   包括可行性成本。 在线性约束上 一步是准确的
   以圆相取.

一个解决方案保留了`restoration_reserve`的评价,`3 x (n + 1)`为`n`的连续变量,从它的后端返回恢复,并且只针对一个制约和连续变量的问题,一个目标,以及至少是储备的四倍的预算. 一个较小的预算留下了后端留下的还原. `message`表示, 整数坐标从不被移动,一个被绑不作为带: 这里的每一个后端都保留着它的分数在被绑.

10各有种子,E-规则与竞选相同(laptop,`benchmarks/bench_e14_agent_iteration.py`:

| 实例 | 之前: 已核实的提醒 | 之后: 已核实的提醒 | 超过: 最多违规 | 后面: 间隙 |
|---|---|---|---|---|
| `cqp-projection-d2` | 10, 0 | 0, 0 | 0 | 0 |
| `cqp-equality-d3` | 9, 0 | 0, 9 | 0 | 2.2e-16 |

`cqp-projection-d2`没有被验证,因为它唯一的可替代的,有差别的演化,会汇合到2.00001,这证明什么也没有. 第十支`cqp-equality-d3`种子为`budget_exhausted`:在0.54552分出时其候补已停止. 在每个案例中,4评价的恢复成本是:SLSQP解析`cqp-projection-d2`(6评价前,10后)和`cqp-equality-d3`的分化-分化替补(一步骤:从12的储备中分出三个分和分出一个分).

## 编号

`orbitopt.enumeration`通过`Evaluator`来评价一个有限度域的每个点,所以每个点都算作预算,一个`ToolCall`目标或约束被评价为任何其他解决者,最佳点由IR自己的可行性选择. Discrete坐标走选择的指数,就像每个适配器的搜索向量一样.

- 域名必须有限,最多为`MAX_ENUMERATION_POINTS`(1,048,576,
  2 ^ 20)分. 否则`rejection`说为什么 `compatible`离开
  解析器: `a variable is continuous or has an open bound`,或 `its
  domain has N points, more than the 1048576 it enumerates`.
- 大于 `budget.max_evaluations`或大于 `max_points`的域是
  第一次评估前被拒绝:终止`max_evaluations`,零
  评估,没有意义。 部分列举将证明无济于事。
- 在评估了每一点之后,报告`converged`. 没有可能
  点表示终止为`infeasible`,然后作为证明。
- 任何时刻提出的工具都无法证明:
  终止是`stalled`,而不是`converged`. 表达方式以外的一点
  域名只是无法操作。

On `knapsack-p07-n15` (15 binaries, 32,768 points) it costs 32,768
evaluations and returns 1458, the optimum. Differential evolution with seed
1 converges at 1456 under the catalogue budget of 30,000.

## 不确定情况下的取样

一个需要不确定性部分的解答者用`requires_uncertainty=True`表示,`compatible`将其排除在决定性问题的列表之外:那里没有什么可以平均的. `orbitopt.saa`是第一个这样的解析器,而`orbitopt.robust-surrogate`是第二个解析器,对于一个采样器无法负担的操作员来说. `solve`取`UncertainProblem`包装自取,验证后返回`SaaResult`,将`OptimizationResult`与统计答案相延伸:`in_sample_objective`,`expected_objective`及其信任间隔,从没有见过的验证样本中取出`lower_bound`和`upper_bound`最优,`optimality_gap`自取间隔后取出每批和每轮记录. `objective_values`和`constraint_residuals`保持基准合同:IR自己对所报点的评价,按其所宣称的意义. 登记器在任何其他解析者看到之前解析出问题,因此确定解析者未受影响. [Uncertainty-aware IR](uncertainty.md)解释包装器是什么,`classify_uncertainty`要求什么;`orbitopt.saa`是解答期望的采样器;`orbitopt.risk`是其风险敏感的兄弟会:一个`cvar`-分数目标成为同一类固定样品上的Rockafellar-Uryasev代用物;`chance`约束成为精确的高斯切口,在正常轴上残留是线性的,在正常轴上存在锥形内束缚(CVaR或假想),结果报告的结果是用精确的单面克洛珀-皮尔森端点的外照率,从不匹配约束.

**Seeds.** The same problem, seed and budget give the identical result for
every built-in solver. The deterministic ones ignore the seed.

**Malformed requests raise.** An invalid problem raises
`InvalidProblemError`, and an unknown option or `x0` name raises
`ValueError`. A well-formed request that cannot be carried out (backend
missing, structure outside the capability) returns `Termination.ERROR` with
the reason and zero evaluations.

**Multi-objective results.** NSGA-II reports the front member with the
lexicographically smallest objective vector as `x`. The whole non-dominated,
feasible front is `OptimizationResult.front`, one `ParetoPoint(x,
objective_values)` 每个成员。

**Evaluation failures.** A point where the problem is undefined, or where a
tool raised (`ToolCallError`), counts as an evaluation and is infeasible, so
the backend moves on. The solver evidence names its `producer` (the solver
id) and the `problem_digest` it solved.

## 接受书

`tests/test_e14_03_solver_registry.py`将37 E14-10目录例翻译为IR. 它在目录预算(2000评价每个维度)下运行每一个相容的可用解析器,并将答案与目录本身的可调和可容度进行分数. 译出时保留了目录的索引总和: 它内含了`n`和scalar数据并宣布了每个数据矢量`s`为参数`s0, s1, ...`. 37所有例均为有效IR,`rosenbrock-d20`为一指数总和.
