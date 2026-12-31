# 意识不明 IR

`orbitopt.optimization.uncertainty` 在优化IR文档中增加了一节:哪些参数不同,它们如何不同,以及每个目标和约束如何在这个变化下得分. 决定性问题一直停留在原地,所以一个意识到不确定性的问题就是决定性问题,加上一个强健或有花样的解决者需要知道的. 请参看[ADR optimization-0002](../adr/optimization-0002-uncertainty-aware-ir.md) 为什么它被这样分层。

```python
from orbitopt.optimization import parse_uncertain_problem

problem = parse_uncertain_problem(json.load(open("problem.json")))
problem.xi_names                       # ("rho", "cd")
problem.operator_for("objective", "q") # Operator(name='q', operator='expectation', ...)
problem.problem_digest()               # the unchanged deterministic digest
```

## 文件

包装文件包含`problem`下的确定性问题和`uncertainty`下的新章节. 一个没有`problem`密钥的文档是普通的IR 1.0或1.1文件,并且不作修改地解析,有空白的不确定性部分.

```json
{
  "schemaVersion": "1.0",
  "problem": { "schemaVersion": "1.1", "id": "entry-door", "variables": [...], "parameters": [...],
               "objectives": [...], "constraints": [...] },
  "uncertainty": {
    "parameters": [{"name": "rho", "distribution": {"kind": "uniform", "lower": 1.0, "upper": 1.4}},
                   {"name": "cd", "distribution": {"kind": "empirical", "samples": [0.30, 0.33, 0.36]}}],
    "sets": [{"name": "gust", "kind": "interval", "names": ["rho", "cd"],
              "lower": [1.0, 0.30], "upper": [1.4, 0.40]}],
    "ambiguity_sets": [{"name": "moment", "kind": "moment", "names": ["rho"], "mean": [1.2],
                        "mean_radius": 0.1}],
    "objective_operators": [{"name": "q", "operator": "expectation"},
                            {"name": "mass", "operator": "worst_case", "set": "gust"}],
    "constraint_operators": [{"name": "heat", "operator": "chance", "epsilon": 0.05}]
  }
}
```

一个不确定的参数必须是嵌入式问题的`Parameter`:这就是它的单位和其名义价值活起的地方,而决定性的IR只接受一个被宣布名字的表达式. 所以`rho`和`cd`两次出现,一次作为参数,一次在这里作为不同的量. 嵌入式问题本身是标点值的快照,这就是解题线性化的所在,以及警卫的指纹保护的所在.

## 问题类

Each objective and constraint that reads an uncertain parameter carries exactly
one operator. These are the six statements the IR can make; the first five are
the epic's target classes.

| 声明 | `operator` | 字段 | 何处 |
|---|---|---|---|
| `E_xi[f(x, xi)]` | `expectation` | | 目标、约束 |
| `max_{xi in U} f(x, xi)` | `worst_case` | `set` | 目标、约束 |
| `CVaR_alpha(f(x, xi))` | `cvar` | `alpha`, in (0, 1). | 目标、约束 |
| `E[f] + lambda Var[f]` | `mean_variance` | `risk_aversion` > 0 | 目标 |
| `Pr(g(x, xi) <= 0) >= 1 - epsilon` | `chance` | `epsilon`, in (0, 1). | 不平等制约 |
| `sup_{P in P} E_P[f(x, xi)]` | `dro_expectation` | `ambiguity` | 目标、约束 |

`identity`也被接受,意思是完全没有搭载运算符的同一件事:此项目按原样打入分. 读取不确定参数的项目可能不会使用.

所有五个采样操作者都需要每个不确定参数的分布. `worst_case`操作员需要一组代替,该集合覆盖的参数不需要任何定律.

## 参数可能如何变化

`distribution`发布法律. `lower`;`upper`;`mean`;`sd`;`median`;`samples`;在所申报的参数为单位;`rate`为倒数;`sigma_log`和`weights`为纯数.

| `kind` | 字段 | 受限支助 |
|---|---|---|
| `uniform` | `lower`, `upper` | 对 |
| `normal` | `mean`, `sd` | 没有 |
| `truncated-normal` | `lower`, `upper`, `mean`, `sd` | 对 |
| `lognormal` | `median`, `sigma_log` | 没有 |
| `exponential` | `rate` | 没有 |
| `empirical` | `samples`,可选 `weights` | 对 |

`Distribution.to_si(unit)`将定律转换为SI而`Distribution.support_si(unit)`给出了封闭支持,因此一个采样器和一个强解析器读取了相同的模型而不再分解出每个单元. `lognormal`和`exponential`需要一个无维度参数,因为它们的尺度参数是比率.

`sets`描述一个`worst_case`操作员在什么地方:

| `kind` | 字段 | 形状 |
|---|---|---|
| `interval` | `lower`;`upper`;可选`center`; | 一个框 |
| `ellipsoid` | `weights`;`radius`;可选`center`; | `{xi : sum(((xi - c) / w)^2) <= r^2}` |
| `norm-budget` | `weights`;`radius`;`norm`;可选`gamma`;`center`; | `{xi : ||(xi - c) / w|| <= r}`,最多有`gamma`坐标移动. |

`weights`和`radius`是一轴平面和无维度预算,因此一组可能跨越不同维度的轴. `norm-budget`同`norm: "l1"`和`gamma: k`是Bertsimas-Sim的预算设定.

`ambiguity_sets`描述`dro_expectation`运算符的范围:

| `kind` | 字段 | 含义 |
|---|---|---|
| `moment` | `mean`,可选 `sd`,`moments`,`mean_radius`,`cov_radius`. | 在半径范围内有特定时刻的法律 |
| `wasserstein` | `reference`;`radius`;可选`support`; | 接近经验参考的法律 |
| `total-variation` | `reference`, `radius` | `radius`范围内的法律,总变化 |

`moments` is `"first"` or `"second"` (`"second"` also bounds the covariance) and
defaults to `"first"`. A `wasserstein` radius is a distance, so an empirical
`reference` is in the parameter's unit and a `radius` of `2.0` on a `kg/m^3`
axis means 2 kg/m^3.

## 哪些验证保证

`validate_uncertain_problem`返回后键入了`ProblemError`值,并用JSON指向了包装文档,而`parse_uncertain_problem`提出一个`InvalidProblemError`来携带全部. 建筑从未验证过,所以一个半成文的建议书仍然可以被建造,并询问它有什么问题.

- 每个不确定的参数命名嵌入式问题的参数,名称是
  独有的,每个带一个模型:一个分布,或由一组或一组覆盖.
  模糊性设定为一些操作员使用的 。
- 凡读取不确定参数和得分的
  非 `identity` 运算符; 读取无字的项目上的运算符被拒绝。
- 一组或模棱两可的一组没有拒绝操作员的使用,因为它将查看
  就像一个要求,没有什么是强制的。
- `chance`操作者处于不平等的制约下,`cvar`和`chance`.
  参数在范围中,`mean_variance`只具有正数
  `risk_aversion`,每类只携带自有田地.
- 定出有限度的分界线和参考点;权重、光度和光度。
  标准偏差为正数。
- 在`/problem/...`,
  其值规则仍为`validate_problem`'s,所以将对子传递给: a
  不确定性部分无法修复一个无效的决定性问题。

`validate_uncertain_problem(problem)`和`validate_problem(problem.problem)`一起是完整的支票,这是`orbitopt optimization validate`读取包装文件后会做的.

## 能力路由

`classify_uncertainty`从一个模型获得一个解子必须支持的东西,而不验证它,而`UncertaintyCapability`则表示一个后端做什么. `compatible_capabilities` 返回可以处理问题的后端,按照给出的顺序.

```python
from orbitopt.optimization import UncertaintyCapability, UncertaintyClass
from orbitopt.optimization import classify_uncertainty, compatible_capabilities

caps = (UncertaintyCapability("saa", classes=(UncertaintyClass.EXPECTATION, UncertaintyClass.CVAR,
                                             UncertaintyClass.MEAN_VARIANCE, UncertaintyClass.CHANCE),
                              max_axes=8),
        UncertaintyCapability("robust-mip", classes=(UncertaintyClass.WORST_CASE,), max_axes=4,
                              bounded_support_required=True))
structure = classify_uncertainty(problem)
structure.requires()          # 'expectation+worst_case+chance over 2 uncertain parameter(s)'
[c.id for c in compatible_capabilities(caps, structure)]     # []
caps[1].rejection(structure)  # 'robust-mip implements no chance and expectation'
```

A backend has to implement every class the problem states, so the example above
routes to neither of these two: `saa` does not do `worst_case` and `robust-mip`
does not do `expectation` or `chance`. That is the point of `requires` and
`rejection` naming the gap instead of returning an empty list. A `worst_case`
problem over a set whose axes carry no law has `bounded_support=True`, since a
set is bounded by construction. `max_axes` and `bounded_support_required` are
the two limits a robust or sampling solver usually has, and `rejection` names the
one that binds, which is what an agent fixes next. A problem with no uncertainty
in it asks nothing of a backend, so every capability accepts it and a
deterministic document routes through the same call.

IDs现在叫真正的后台 `orbitopt.saa`执行`expectation`和`mean_variance`,别无他法;下面是它对他们所做的. `orbitopt.risk`执行`expectation`,`cvar`和`chance`-尾分和违规概率-无其他. `orbitopt.robust-surrogate`执行`expectation`,`worst_case`和`cvar`在高斯进程上共同战胜了设计和不确定性,同样如下. `worst_case`或`dro_expectation`问题路线经过SAA和`orbitopt.risk`并用`rejection`来命名班级:`worst_case`在下面的强势对应方——或者在评价昂贵时在代位解析器上——`dro_expectation`在下面的DRO后端有地,因为它的范围超越了一套法律.

## 样本平均值:`orbitopt.saa`

样本平均近似值用`min_x E_xi[f(x, xi)]`的平均值取而代之的是`n`所绘制的情景,最小化了取而代之的情景,然后用自以为是的情景衡量答案。 `orbitopt.saa`是E16-02样本空间上的环:

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import SaaSolver

result = SaaSolver().solve(parse_uncertain_problem(data), seed=7,
                           options={"samples": 1024, "method": "sobol", "adaptive": True})
print(result.x, result.expected_objective, result.optimality_gap)
```

`n` scenarios are drawn per batch, `batches` (default 4) times, from one law per
uncertain parameter. `method` picks the sampler: `monte-carlo`, `latin-hypercube`
or `sobol`, each inverted through the law's own quantile, so the draw is in the
parameter's declared unit; `antithetic` mirrors each row of a Monte Carlo cube
about its centre. The batches are what makes the reported numbers honest: the
in-sample objective is the mean of the batch optima and is optimistic, every
batch is re-evaluated on its own fresh validation sample, and the mean of those
out-of-sample values is `expected_objective`, with a Student-t interval at
`confidence`. `optimality_gap` is the validation mean plus its margin minus the
in-sample mean minus its margin: the classic two-sided SAA bound, wide when the
sample is small, and shrinkable.

`adaptive`后,样本以`growth`每回合增高,直到空隙上缘低于`gap_target`倍于所限值,或达到`max_samples`. `crn`(默认)使每一回合成为上一回合的领先一行,这对蒙特卡洛和索布尔来说是准确的,对于一个分级的拉丁-超立方体来说是不可能的,因此生长停止了;`crn`每一回合画出一新立方体. 每一回合的边界土地在`rounds`.

`inner` picks the surrogate minimiser: SLSQP, or differential evolution for a
non-convex expectation. Both are seeded from the same `seed` as the cubes, so
one seed, one budget without a wall-clock limit, one answer, twice. `mean_variance`
replaces each batch's mean with `mean + risk_aversion * variance` of the same
draw; the objective's own `Operator` carries the trade-off weight.

拒绝作为结果回来,而不是例外:目标无预期分数,`chance` /`worst_case` /`cvar` /`dro_expectation` 而不是平均SAA 得到的分数,一个完全没有不确定性的问题就是每个`Termination.ERROR` 与分数同名. 在不确定的制约下确定的目标并不是拒绝——其中没有什么可平均的,所以它的外相估计是自身,间隔为宽度为零.

## 最坏情况后端: `robust-counterpart`

E16-04执行`worst_case`类为登记解析器`robust-counterpart`(`orbitopt.optimization.robust`. 受攻击的`x`和轴上的多亚芬在以上各套装置上以闭合形式双相化——间隔并编入LP行,椭圆形为二等圆锥形多面体(通过`kernel_sets`,IR本身不是模型)由LP双相化——所以`solve_robust`将精确的限定对应物最小化而不用采样. `x`中一个没有闭式双凸轮但对流最坏的项目去到外相相近的环:LP主机携带闭式行外加一线切入所访问的甲骨文,其最优,最优,最优的发现,从下到上,最强最优相接,所以所报告的缺口是证书. 每个答案都暴露出每个被攻击项目的最糟糕的实现`xi*`在其解决方案中,并在要求`independently_verified`之前仅通过`evaluate`进行对抗性地重新检查;LP路径也报告HIGHS边缘和强烈的质量差距,而接合路径验证了KKT系统.

```python
from orbitopt.optimization import solve_robust

sol = solve_robust(up)              # up attacks every item worst_case
sol.x, sol.objective_values          # the robust optimum, at declared numerics
sol.scenarios["objective/cost"]      # xi*(x*) in each axis' declared unit
sol.certified, sol.independently_verified
```


## 逃避法律制裁:`orbitopt.dro`

E16-07 implemented the `dro_expectation` class as the registry solver
`orbitopt.dro` (`orbitopt.optimization.dro`). It minimises
`sup_{P in P} E_P[f(x, xi)]` over an atom grid: each axis is discretised at the
empirical samples, or at equal-weight quantile grids of `atoms_per_axis` points
for a parametric law, and the joint grid is thinned by mass-merging to at most
`max_atoms` points. Support declared as an `interval` clips the grid. Over that
grid every ambiguity family the IR models has a tractable convex dual, solved
exactly:

- a `wasserstein`球是Kantorovich所运输的LP相对重量,
  报告其双重价值`radius * beta + E[max_a (f_a - beta * D(a, ref))]`
  在LP边;
- a `total-variation`球是受扰定律中的LP球及其正和正.
  (一) 负部分,由相同的LP双相差值证明;
- a `moment`球与`moments: "first"`是LP相较于法律重量,并
  与 `moments: "second"` 一个由 SLSQP 解决的简单x程序——一阶
  仅用`duality_gap: None`报告,而不经过认证;
- a KL或chi-平方差不在IR中,然后通过.
  `kernel_ambiguity`,一个多面体集进入坚固对应的:
  `solve_dro(up, kernel_ambiguity={"ball": FDivBall.kl(names, radius, (law,))})`
  替换运算符名称。

```python
from orbitopt.optimization import FDivBall, solve_dro

sol = solve_dro(up)                # every ambiguity set as declared
sol = solve_dro(up, kernel_ambiguity={"ball": FDivBall.kl(("d",), 0.2, (law,))})
sol.x, sol.worst_case_objective    # the minimised supremum, at declared numerics
sol.duality_gap, sol.optimality_certified
sol.items[0].divergence            # KL/TV/mean-deviation actually attained
```

两者都是`min_lambda lambda * radius + lambda * E[phi^*((f - eta)/lambda)] + eta`通过两个变数解开的-KL为封闭式,由L-BFGS为chi 2为认证.

外部问题将`x`乘以SLSQP最小化;报告的分数总是返回点最坏的分数,根据平原法,经验/平均目标分别出现. Radii必须是积极的,而`dro_expectation`平等限制被拒绝——将其分为两个不平等.

The limits are the sanity checks: at `radius` 0 the worst case is the plain
expectation, and a radius large enough to move all mass onto one atom saturates
at `max_a f_a`, the worst-case-robust answer, so DRO interpolates between SAA
and robust optimisation as the radius grows.

`concentration_radius`将一个样本转换成一 `confidence`-级别保证将覆盖——DKW为瓦瑟斯坦,Hoeffding为四分位箱,Hoeffding加一分一秒的基平面膨胀——并拒绝KL,其围绕连续真理的球没有包含有限度的样本. `cross_validate_radius`是经验的一半:在参考行的一半上,每个候选半径都重新调整并得分到另一半,`best_radius`选择最小的出镜平均值,或CVaR at `tail_level`与`criterion="tail"`.

### 答案是什么证明

Every grid value above is a supremum over atoms, and only one of the four tags
below says anything about the laws in between. Each `DROSolution` carries
`scope`, `model_certified` and `continuous_support_certified`, and the
certificate's `items[name]` repeats the tag with the assumptions it rests on
(`support`, `support_bounded`, `support_carried`, `grid_cover`, `lipschitz`,
`lipschitz_measured`, `lipschitz_verified`, `convex_on_grid`, `convex_declared`,
`continuum_bound`, `continuum_slack`); an `interval` `support` on an ambiguity set is the model's
support, so it clips the grid rather than meeting the law halfway. A result with
several items reports the weakest tag, because that is the guarantee the whole
answer has.

| `DroScope` | 报告的数字是什么 |
|---|---|
| `moment_bound_exact` | the exact supremum over every law the set admits, continuum included: a single-axis first-moment set confined to a declared support whose ends the grid carries, whose attacked function the caller declared convex along that axis (`convex=`) and the atom values do not refute, and whose value equals the closed-form chord `((b - m) f(a) + (m - a) f(b)) / (b - a)` within 1e-6 |
| `empirical_ambiguity_exact` | 精确地在被攻击的网格上:每个被攻击的法则都是经验性的,保持完整(参考`max_atoms`必须细化的是不同的法则,没有获得精确的标记),网格到达了它的支撑的尽头;在原子上没有任何主张,其中一球的半径或宣布的间隔支持仍然承认质量,所以数字是被宣布的集合上下限的. |
| `continuous_support_approximate` | 连续定律的圆盘化:数字是网格的;`continuum_bound`将连续道的分界至少是`value + factor * L * grid_cover`(当一个可计算时,如果较大,则取去和弦),其中`continuum_slack`的分界表示;`factor`为1为Wasserstein一球;2为一动相;`1 + 2 * radius`为总变相. |
| `continuous_support_unverified` | 没有权利主张:支持没有限制,宣布的支持到达原子上空,没有宣布Lipschitz常数,或测量的网格坡度否定了曾经的网格坡度,或家庭没有连续线(第二分档) |

`L` is declared per item, because it is a property of the attacked function and
its units, not something the solver may assume:
`solve_dro(up, lipschitz={"cost": 12.0})`. The constant is tested, not proven:
the largest slope over consecutive grid values on each axis is measured, and a
declared `L` below it refutes the declaration and fails closed to
`continuous_support_unverified`; a constant the grid does not refute is still
the caller's assumption between the atoms (`lipschitz_verified` means "not
refuted on the grid"). `require_continuous_support=True` refuses the
run (a `Termination.ERROR` result naming each item's gap) unless every attacked
item is `moment_bound_exact`.

`solve_dro(up, convex=("cost",))` 相接被宣告为同一种相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相 网格检查可以反驳一个声明(项目然后倒回到更弱的标签),永远不代表一个,而验证者拒绝一个`moment_bound_exact`标签,其证书没有记录`convex_declared`.

修行者不诵此相. `verify_solution`构建了每个模棱两可集的成员定律,并在每集下对设计进行分数,包括一个宣布的支持端的两点定律,该定律没有参考法的样本取而代之,也没有参考网格分数:下面的声称值被数字所反驳,而不是被意见所反驳. 它的`dro_scope`检查后再从IR和证书本身的有效性旗帜中重新划出每个已申报的标记,一个声称超过模型允许的标记——一个在未申报支持之上的精确连续,一个在参数定律上的经验边界,一个自相矛盾的证书——是`falsified`,有一个`dro_scope_overclaim`的发现. 宣布没有标记的结果是`not_run`:无证边界是证据的漏洞,而不是虚假的说法.

```python
sol = solve_dro(up, lipschitz={"cost": 12.0})
sol.scope.name                       # CONTINUOUS_SUPPORT_APPROXIMATE, say
sol.continuous_support_certified     # False: the bound is stated, not attained
sol.items[0].validity.continuum_bound            # the bound the continuum obeys
sol = solve_dro(up, require_continuous_support=True)   # refuses unless every item is exact
```

## 抗后:`orbitopt.robust-surrogate`.

每个评价都是模拟的问题,无法承受SAA每步数百个情景. `orbitopt.robust-surrogate`是同一个操作员的昂贵的模拟答案:一个高斯进程安装在`x`和`xi`的联合空间上,每一步花费一次真正的评价在后人所说的联合点上最有用,在操作员的领导下,目标宣布.

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import RobustSurrogateSolver

result = RobustSurrogateSolver().solve(parse_uncertain_problem(data), seed=7,
                                       options={"xi_samples": 32, "beta": 2.0})
print(result.x, result.worst_case_objective, result.aleatoric_std, result.epistemic_std)
```

`expectation`目标由节点后期的预期改进而得分:平均值超过`xi_samples`固定节点,与`posterior_mean_variance_si`有差异,因此节点之间的关联被记出而不是平均去掉. A `worst_case`目标运行一个迷你最大搜索: 获取是最高的上层信心约束(`mean + beta *
std`) the posterior reaches over `adversarial_samples` points of the named set —
interval corners first, ellipsoid and norm-budget points drawn uniformly on the
set — minimised over the design. The chosen design is evaluated at the set point
where that bound peaks, so each step shrinks the bound that ranked it, and the
reported design is the evaluated one whose bound is lowest. Under every operator
the report is chosen only among evaluated designs whose observed constraint
residuals, averaged over their evaluations, are within the allowance. When none
is, every design is a candidate and the run ends `INFEASIBLE`. A `cvar` objective
draws joint posterior samples over the nodes, scores the empirical tail average
of each draw, and subtracts `beta` times their spread, so the exploration bonus
sits on the risk measure.

预算像其他的解决者一样计算真实的评价:初始设计,每个获取步骤一个,以及报告答案的`validation_samples`独立行都是收费的,所以`max_evaluations`精确地将运行限制. 这种对等性使得与同一上限上的确定性双胞胎相比,是一种类似的情况。

两个不确定因素 分开 真正的目标分散在验证行上,是自取其利的——问题本身的,报告为`aleatoric_std`,风险估计的间隔;`expected_objective`,`worst_case_objective`和`cvar_objective`所携带的三种观点,模型给出一个定律或一组来查看它们. 所报统计数据的后缀的宽度是感知性的——模型's(报告为`epistemic_std`'s),来自修正后缀:`expectation`下节点-平均值;后缀CVaR在`cvar`下提取的分布;`worst_case`下对峙节点的潜在标准偏差. 预算翻一番会收缩感官, 并留下症结所在,

Fits通过`fit_with_recovery`(E15C-04):默认的`recovery_policy`规范了被拒绝的发配并记录了`recovery_events`的事件;`raise`让被拒绝的发跑结束为`Termination.ERROR`. 拒绝包装作为结果回来 命名差距:一个目标得分由`mean_variance`,`chance`或`dro_expectation`,一个无后盾的`worst_case`套,一个无法可循的`expectation`或`cvar`,任何宣布的模棱两可的套,或者一个约束得分超过解者所取的平均值.

## 反面和机会:`orbitopt.risk`

`min_x CVaR_alpha(f)`和`Pr(g(x, xi) <= 0) >= 1 - epsilon`要求分数,没有平均计算. `orbitopt.risk`符合Rockafellar-Uryasev代用`eta + E[max(0, f - eta)] / (1 - alpha)`-在决定中与辅助`eta`-与搜索向量的解子附件相并用——在一个固定的E16-02样本上重写了每个`chance`的制约,然后测量所有在验证样本上关系重大的东西,这是没有发现的:

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import RiskSolver

result = RiskSolver().solve(parse_uncertain_problem(data), seed=7,
                            options={"samples": 1024, "reformulation": "auto"})
print(result.x, result.cvar, result.constraints[0].empirical_violation)
```

`cvar`-分数目标,每个`chance`约束样本不能准确处理,在操作员的尾分得到相同的代用处理(`alpha`为`cvar`;`epsilon`为其内相所分出的机会约束);所装配的代用是一对锥形上方被绑在方块上方,因此执行是保守的. `in_sample_values`和证据中安装的`eta`让呼叫者重新计算代用值本身.

在正常定律下的不确定参数中,`chance`约束线性线性不需要代用:`Pr(a(x)·xi <= b(x)) >= 1 - epsilon`是被宣布的手段和共性之上的第二位-顺序-cone切出`a(x)·mu + Phi^-1(1 - epsilon) * ||Lambda^(1/2) a(x)|| <= b(x)`,`reformulation: "auto"`在存在的地方将其取入;测试套房对照最优的闭合形式进行检查. `reformulation`强迫一条路径取而代之:`"exact"`拒绝(作为命名定律或阻碍定律的非线性的错误结果),在没有高斯切克的情况下,`"cvar"`总是使用辅助-`eta`内接,而`"scenario"`执行所绘制的每一个情景.

反之则是经验性的真相,而不是装订的束缚:每个风险约束在`confidence`进行其出镜的违反率和克洛普-皮尔森间隔,`var`/`cvar`报告`report_alpha`验证样本的客观尾巴,并被签入所宣称的意义. 拒绝结果与名为`worst_case`,`dro_expectation`,关于平等的`cvar`,以及一个决定性的问题.

## 解决优化中的不确定性

Mission Control,打开**高级QQ优化**并点击**示例:两个供应商,价格不确定**. **不确定性**节点随两种价格,它们的幅度和标准**期望**而开启. 点击 **确认和解决**.

工作台两次解决问题. 确定性计划采用报价并购买了6 t和4 t. 强力计划以全程计价,购买了2 t和8 t. 两个计划随后在同一样本上定价,其中坚固的样本平均成本较低,95%CVaR较低.

[![The Optimize workbench with the cost distributions and tail metrics of the two supplier plans](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/robust-studio-sourcing.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/robust-studio-sourcing.png)

对于你自己的问题:

1. 描述,用手写,或者用**装入问题...**打开文件. 文档可能持有
   问题本身或不确定的IR 1.0文档.
2. 在树上选择 **+ 添加不确定性**并点击 **添加不确定性**. 问题需要
   至少一个参数。
3. Tick the uncertain parameters. Give each a law and its numbers, for example `lower` and
   `upper`为一统一法,或`mean`和`sd`为一正常法.
4. Pick the criterion. **Level (alpha)** shows for CVaR and chance constraints, **Risk
   aversion** for Mean-variance.
5. 点击 **确认和解决**. 当窗体无法运行时, 按钮和窗体会关闭
   说为什么

在不确定的情况下,该序列的阶段**溶解( robust 配对)**取代了代理解析,**校验**之后的阶段**统计审计**. 审计抽取了新的样本,并对照自己的不确定性检查强有力的计划模型. 它的标志是它找到的。 对于期望、平均变量和CVaR,它读作**未评估**, 因为这些解答者没有声称它可以检查。 **删除不确定性**将普通序列带回.

运行在**RUNS**下及其分布,名义上与CVaR Pareto的情节,最坏的情况,敏感,验证,审计和重放. 每个运行在项目中都有自己的文件夹. **导出...**复制了这个文件夹. **打开运行...**再次打开一个,它的问题和它的不确定性随时会改变,并且从它的字节中分级.

UI提供的一切都是同为Python:`config.wrapped_document`将UI的光谱折入IR 1.0包装器(并拒绝IR会拒绝的东西),`studio.run_experiment`会写一个实验目录(`robust.json`加上两个被封存的跑取文件夹和`validation.json`),`studio.replay_experiment`会把两边重新解决并比较到存储的答案;`studio.export_experiment`/`import_experiment`/`import_sealed_run`移动实验或将机器之间的光封跑进行分级,将每一次导入都通过写它的同一位护卫进行分级. Tampering a secret file surversion 翻转它的判决,一个没有趋同的跑道,或者其设计打破了没有不确定参数到达的制约,从未读取过.

`config.solver_choice` picks the robust solver from the registry: it asks
every solver that publishes an uncertainty capability whether it takes the
wrapper (its own `uncertainty_rejection`), strongest convergence claim first,
then the fewest uncertainty classes. Expectation and mean-variance go to
`orbitopt.saa`, CVaR and chance constraints to `orbitopt.risk`, worst case to
`robust-counterpart`, and DRO to `orbitopt.dro` over a first-moment set around
the laws' means. A problem no solver takes refuses with every solver's reason
before anything is written. A chance criterion bounds every constraint that
reads an uncertain parameter at reliability alpha (`epsilon = 1 - alpha`), and
refuses a problem with no such constraint.

The example is `src/orbitopt/data/robust/two-supplier-sourcing.json`, a wrapped IR 1.0
document. It buys at least 10 t from a spot supplier quoted at 3.0 per t whose price runs
from 2.5 to 4.5, and a contract supplier quoted at 3.2 whose price runs from 2.8 to 3.6.
**Expectation**, **Worst case**, **Mean-variance**, **CVaR** and **Distributionally robust**
all give the robust plan above. **Chance constraints** cannot run on it: its one constraint
reads no price. A run takes about a second. The solver budget is 200000 model evaluations,
and a sampling solver spends one per sample.

The [E16 qualification report](../benchmarks/e16_10_robust_qualification.md)
compares solver outcomes under nominal and shifted distributions using the
[independent statistical verifier](statistical-verification.md).
