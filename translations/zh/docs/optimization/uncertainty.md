# 意识不明 IR

`orbitopt.optimization.uncertainty`在优化IR文档中增加了一节:哪些参数不同,它们如何变化,以及每个目标和约束如何在这个变化下得分. 决定性问题一直停留在原地,所以一个意识到不确定性的问题就是决定性问题,加上一个强健的或有条理的解决者需要知道的问题。 请参看[ADR optimization-0002](../adr/optimization-0002-uncertainty-aware-ir.md) 为什么它被这样分层。

```python
from orbitopt.optimization import parse_uncertain_problem

problem = parse_uncertain_problem(json.load(open("problem.json")))
problem.xi_names                       # ("rho", "cd")
problem.operator_for("objective", "q") # Operator(name='q', operator='expectation', ...)
problem.problem_digest()               # the unchanged deterministic digest
```

## 文件

包装文件包含`problem`的确定性问题,`uncertainty`的新部分. 一个没有 `problem` 密钥的文档是普通的 IR 1.0 或 1.1 文档,并且解析不动,其中空的不确定性部分.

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

一个不确定的参数必须是嵌入式问题的`Parameter`:这就是它的单位和其名义值存在的地方,而决定式的IR只接受一个被宣布名字的表达式. `rho`和`cd`两次出现,一次作为参数,一次在这里作为变化的量. 嵌入式问题本身就是标点值的快照,这就是解题线性化的所在,以及警卫的指纹保护的所在.

## 问题类

读取不确定参数的每个目标和限制都包含一个操作员。 这些是IR能做的六个语句;前五个是史诗的目标课.

| 声明 | `operator` | 字段 | 何处 |
|---|---|---|---|
| `E_xi[f(x, xi)]` | `expectation` | | 目标、制约因素 |
| `max_{xi in U} f(x, xi)` | `worst_case` | `set` | 目标、制约因素 |
| `CVaR_alpha(f(x, xi))` | `cvar` | `alpha`, in (0, 1). | 目标、制约因素 |
| `E[f] + lambda Var[f]` | `mean_variance` | `risk_aversion` > 0 | 目标 |
| `Pr(g(x, xi) <= 0) >= 1 - epsilon` | `chance` | `epsilon`, in (0, 1). | 不平等制约 |
| `sup_{P in P} E_P[f(x, xi)]` | `dro_expectation` | `ambiguity` | 目标、制约因素 |

`identity`也被接受,意思是完全没有搭载运算符的同一件事: 此项目按原样打分. 读取不确定参数的项目可能不会使用.

所有五个采样操作者都需要每个不确定参数的分布. `worst_case`操作员需要一个集代替,该集覆盖的参数不需要任何定律.

## 参数可能如何变化

`distribution`发布法律. `lower`,`upper`,`mean`,`sd`,`median`和`samples`在单位中被宣告为参数,`rate`为反数,`sigma_log`和`weights`为纯数.

| `kind` | 字段 | 受限支持 |
|---|---|---|
| `uniform` | `lower`, `upper` | 对 |
| `normal` | `mean`, `sd` | 无 |
| `truncated-normal` | `lower`, `upper`, `mean`, `sd` | 对 |
| `lognormal` | `median`, `sigma_log` | 无 |
| `exponential` | `rate` | 无 |
| `empirical` | `samples`,可选 `weights` | 对 |

`Distribution.to_si(unit)`将定律转换为SI,`Distribution.support_si(unit)`给予其闭塞支持,所以一个采样器和一个强固的解析器会读出相同的模型,而无需再分析每个单元. `lognormal`和`exponential`需要一个无量参数,因为它们的尺度参数是比率.

`sets`描述一个`worst_case`操作员在什么地方:

| `kind` | 字段 | 形状 |
|---|---|---|
| `interval` | `lower`,`upper`,可选 `center` | 一个框 |
| `ellipsoid` | `weights`,`radius`,可选 `center` | `{xi : sum(((xi - c) / w)^2) <= r^2}` |
| `norm-budget` | `weights`,`radius`,`norm`,可选`gamma`,`center`. | `{xi : ||(xi - c) / w|| <= r}`,最多为`gamma`坐标移动. |

`weights`和`radius`是每轴的尺度和无维度的预算,所以一个集可能跨越不同维度的轴. `norm-budget`与`norm: "l1"`和`gamma: k`是Bertsimas-Sim的预算设定.

`ambiguity_sets`描述一个`dro_expectation`操作员的范围:

| `kind` | 字段 | 含义 |
|---|---|---|
| `moment` | `mean`,可选 `sd`,`moments`,`mean_radius`,`cov_radius`. | 在半径范围内有特定时刻的法律 |
| `wasserstein` | `reference`,`radius`,可选 `support` | 接近经验参考的法律 |
| `total-variation` | `reference`, `radius` | `radius`范围内的法律,变化总数 |

`moments` is `"first"` or `"second"` (`"second"` also bounds the covariance) and
defaults to `"first"`. A `wasserstein` radius is a distance, so an empirical
`reference` is in the parameter's unit and a `radius` of `2.0` on a `kg/m^3`
axis means 2 kg/m^3.

## 什么验证保证

`validate_uncertain_problem`返回时键入`ProblemError`值,在包装文档中用JSON指针,`parse_uncertain_problem`提出一个`InvalidProblemError`,全部携带. 建筑从未验证过,所以一个半写的建议仍然可以建造,并询问它有什么问题.

- 每一个不确定的参数命名嵌入式问题的参数,名称是
  独有的,每个带一个模型:一个分布,或由一组或一组覆盖.
  模糊性设定为某些操作员使用的 。
- 凡读取不确定参数和得分的
  非 `identity` 运算符;一个不读字项的运算符被拒绝。
- 一组或模棱两可的一组没有拒绝操作员使用,因为它将查看
  像要求一样,没有强制力。
- `chance`操作者处于不平等的制约下,`cvar`和`chance`.
  参数在范围中,`mean_variance`只具有正数
  `risk_aversion`,每一种只携带自己的田地.
- 定有界点和参考点;重量、弧度和
  标准偏差为正数。
- 在`/problem/...`,
  其值规则仍为`validate_problem`'s,所以将双对传递给: a
  不确定性部分无法修复无效的决定性问题。

`validate_uncertain_problem(problem)`和`validate_problem(problem.problem)`是完整的支票,这是`orbitopt optimization validate`读完包装文件后会做的.

## 能力路由

`classify_uncertainty`从一个模型获得一个解析器必须支持的东西,而不验证它,`UncertaintyCapability`表示一个后端做什么. `compatible_capabilities`返回后端,后端可以按给出的顺序处理问题.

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

IDs现在叫真正的后台 `orbitopt.saa`执行`expectation`和`mean_variance`,别无他法;下面是它对他们所做的. `orbitopt.risk`执行`expectation`,`cvar`和`chance`——尾分和违规概率,别无其他. `orbitopt.robust-surrogate`执行`expectation`,`worst_case`和`cvar`在高斯工艺上共同战胜设计和不确定性,同样如下. `worst_case`或`dro_expectation`问题路线经过SAA和`orbitopt.risk`,`rejection`命名该类:`worst_case`在下面的强势对应方——或在评价昂贵时在代位解析器上——以及`dro_expectation`在下面的DRO后端,因为其范围超越了一套法律.

## 样本平均值:`orbitopt.saa`

样本平均近似值用`min_x E_xi[f(x, xi)]`的平均值取代`n`绘制的情景,最小化了该代词,然后测量了当时从未见过的情景的答案. `orbitopt.saa`是一个E16-02样本空间上的环:

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import SaaSolver

result = SaaSolver().solve(parse_uncertain_problem(data), seed=7,
                           options={"samples": 1024, "method": "sobol", "adaptive": True})
print(result.x, result.expected_objective, result.optimality_gap)
```

`n`假想是从每个不确定参数一个定律中抽取的,每批`batches`(默认4)乘. `method`选择采样器:`monte-carlo`,`latin-hypercube`或`sobol`,每个采样器通过法律本身的量子反转,所以绘图在参数的申报单位中;`antithetic`反射每行的蒙特卡洛立方体关于其中心. 批次是让报告的数字诚实的: 抽样目标是批次Ottima的平均值和乐观的, 每个批次都是在自己的新鲜验证样本上重新评价的, 这些样本值的平均值是`expected_objective`, 学生-t间隔为`confidence`. `optimality_gap`是验证的表示值加上它的比值减去无样本的表示值减去它的比值:经典的双侧SAA绑定,当样品很小时宽,并且可以缩小.

随着`adaptive`,样本每回合增加`growth`,直到空隙的上缘下降到`gap_target`比定值的两倍以下,或者达到`max_samples`. `crn`(默认)使每一回合成为最后一回合的领先一行,这对蒙特卡洛和索布尔来说是准确的,对一个分层的拉丁-超立方体来说是不可能的,因此生长停止了;`crn`每回合画一个新鲜的立方体. 每个回合的疆域在`rounds`

`inner`选取代词最小值:SLSQP,或异化演化为非凸缘期望. 两者的种子均来自与立方体相同的`seed`,因此一个种子,一个预算没有墙钟限制,一个答案,两次. `mean_variance`用相同图中的`mean + risk_aversion * variance`取代每批的平均值;目标自己的`Operator`带有权衡权重.

拒绝作为结果回来,而不是例外:一个目标无预期分数,一个由`chance` / `worst_case` / `cvar` / `dro_expectation` 而不是平均SAA 得到的限制分数,一个完全没有不确定性的问题是每个`Termination.ERROR` 与该类同名. 在一个不确定的制约下确定的目标并不是拒绝——它里面没有什么可以平均的,所以它的外部样本估计是自身,间隔宽度为零.

## 最坏情况后端: `robust-counterpart`

E16-04执行`worst_case`类作为登记解析器`robust-counterpart`(`orbitopt.optimization.robust`). `x`中的攻击物品和轴上的多亚ffine在上述各套装置上以封闭形式将双倍化——间隔并编入LP行,椭圆形改为二阶圆锥形,多面体(通过`kernel_sets`,IR本身不是模型)由LP双倍化——所以`solve_robust`将精确的限定对应物最小化,而不是采样. `x`中一个没有闭式双凸轮但顶端凸轮的最坏项目会进入一个外向近似循环:LP主机携带闭式列外加每个外观所访问的甲骨文一个线性剪切,其最优,最优,最优的发现,从下到上,最强的优化,因此所报告的缺口是证书. 每一个答案都暴露出每个被攻击物品在解决方案中最糟糕的实现`xi*`,并在声称`independently_verified`之前仅通过`evaluate`进行对抗性重新检查;LP路径也报告HIGHS边缘和强烈质量差距,而汇合路径则证明KKT系统.

```python
from orbitopt.optimization import solve_robust

sol = solve_robust(up)              # up attacks every item worst_case
sol.x, sol.objective_values          # the robust optimum, at declared numerics
sol.scenarios["objective/cost"]      # xi*(x*) in each axis' declared unit
sol.certified, sol.independently_verified
```


## 执法:`orbitopt.dro`

E16-07 implemented the `dro_expectation` class as the registry solver
`orbitopt.dro` (`orbitopt.optimization.dro`). It minimises
`sup_{P in P} E_P[f(x, xi)]` over an atom grid: each axis is discretised at the
empirical samples, or at equal-weight quantile grids of `atoms_per_axis` points
for a parametric law, and the joint grid is thinned by mass-merging to at most
`max_atoms` points. Support declared as an `interval` clips the grid. Over that
grid every ambiguity family the IR models has a tractable convex dual, solved
exactly:

- a `wasserstein`球是Kantorovich运输LP在对重上,
  报告其双重价值`radius * beta + E[max_a (f_a - beta * D(a, ref))]`
  在LP边缘旁边;
- a `total-variation`球在扰动定律中是LP球及其正和正.
  negative parts, certified by the same LP duality gap;
- a `moment`球与`moments: "first"`是LP在法律的重量之上,
  与 `moments: "second"` 一个由 SLSQP 解决的简单x程序——一阶
  只用`duality_gap: None`报告,而从未认证;
- a KL 或 chi-平方差不在 IR,然后通过
  `kernel_ambiguity`,一个多面体集进入强对应物的方式:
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

两者都是`min_lambda lambda * radius + lambda * E[phi^*((f - eta)/lambda)] + eta`在其两个变数上解开的双元——KL的闭合形式,L-BFGS的闭合形式,2的闭合形式——和认证.

外部问题将`x`比SLSQP最小化;所报告的得分始终是返回点的最坏情况值,而平原法下的经验/平均目标又分别出现. Radii必须是积极的,而`dro_expectation`平等限制被拒绝——将其分为两个不平等.

The limits are the sanity checks: at `radius` 0 the worst case is the plain
expectation, and a radius large enough to move all mass onto one atom saturates
at `max_a f_a`, the worst-case-robust answer, so DRO interpolates between SAA
and robust optimisation as the radius grows.

`concentration_radius`将一个样本转换成一个 -`confidence` - 级别保证将涵盖——DKW为瓦瑟斯坦,Hoffding为夸式垃圾箱,Hoffding加一瞬间分布的基方膨胀——并拒绝KL,其围绕连续真理的球没有有限的样本. `cross_validate_radius`是经验的一半:在参考行的一半上,它在每个候选半径上重新配对,在另一半上得分,`best_radius`选择最小的外标平均值,或CVaR at `tail_level`与`criterion="tail"`.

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
| `empirical_ambiguity_exact` | 精确地在被攻击的网格上:每一个被攻击的法则都是经验性的,保持完整(参考`max_atoms`必须细化是一种不同的法则,没有获得精确的标记),网格到达其支持的尽头;原子上没有任何东西声称,其中一个球的半径或一个宣布的间隔支持仍然承认质量,因此数字是被宣布的集的顶点上的下限. |
| `continuous_support_approximate` | 连续定律的圆盘化:数字是网格的,`continuum_bound`将连续线的长度至少限定为`value + factor * L * grid_cover`(当一个人可以计算时,如果更大,则取其和弦),差距为`continuum_slack`;`factor`为Wasserstein球的1;2为第一动数集;`1 + 2 * radius`为总变数. |
| `continuous_support_unverified` | 没有权利主张:支持没有约束,宣布的支持到达原子上空,没有宣布Lipschitz常数,也没有测量到的网格坡度否定原电网坡度,或者家庭没有连续线(第二时刻) |

`L`是每个物品申报的,因为它是被攻击函数及其单位的财产,而不是解答者可能假设的:`solve_dro(up, lipschitz={"cost": 12.0})`. 常数经过测试,没有被证明:测量每个轴上连续网格值的最大坡度,下面申报的`L`反驳了申报,没有关闭到`continuous_support_unverified`;电网不反驳的常数仍然是调用者在原子之间的假设(`lipschitz_verified`表示"在网格上没有反驳"). `require_continuous_support=True`拒绝运行(一个`Termination.ERROR`结果命名每个项目的差距),除非每个被攻击的项目是`moment_bound_exact`.

连结性被宣告为相同的方式,`solve_dro(up, convex=("cost",))`,因为和弦只是整个支持上的一个函数凸起的顶部,原子上的值不能显示:两个原子总是凸起凸起,一个函数可以在通过检查的原子之间凸起. 网格检查可以反驳一个声明(项目随后倒回到一个较弱的标记),永远不代表一个,而验证者拒绝一个`moment_bound_exact`标记,其证书没有记录`convex_declared`.

修证者不读此经皆如实. `verify_solution`构建每个模棱两可集的成员定律,并在每集下对设计进行评分,包括宣布的支持端的两点定律,该定律没有参考法的样本绘制,也没有参考网格分数:以下的声称值被数字而不是意见反驳. 它的`dro_scope`检查后再从IR和证书自己的有效旗帜中重新划出每个已申报的标记,一个声称超过模型允许的标记——在未申报的支援上精确的连续,在参数定律上的经验边界,自相矛盾的证书——是`falsified`,有一个`dro_scope_overclaim`的发现. `not_run`是宣布没有标记的结果:无证边界是证据的漏洞,而不是虚假的说法.

```python
sol = solve_dro(up, lipschitz={"cost": 12.0})
sol.scope.name                       # CONTINUOUS_SUPPORT_APPROXIMATE, say
sol.continuous_support_certified     # False: the bound is stated, not attained
sol.items[0].validity.continuum_bound            # the bound the continuum obeys
sol = solve_dro(up, require_continuous_support=True)   # refuses unless every item is exact
```

## 后卫:`orbitopt.robust-surrogate`

每一个评价都是模拟的问题,是SAA每步都承受不起数百种情景. `orbitopt.robust-surrogate`是同一个操作员的昂贵的模拟答案:一个高斯进程安装在`x`和`xi`的联合空间上,每一步花费一次真正的评价在后人所说的联合点上最有用,在操作员下的目标申报.

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import RobustSurrogateSolver

result = RobustSurrogateSolver().solve(parse_uncertain_problem(data), seed=7,
                                       options={"xi_samples": 32, "beta": 2.0})
print(result.x, result.worst_case_objective, result.aleatoric_std, result.epistemic_std)
```

`expectation`目标被预期的节点-mede-mean-后节点的改善所打分:`xi_samples`的平均值超过固定节点,与`posterior_mean_variance_si`的差异,因此节点之间的关联被记账而不是平均去掉. A `worst_case`目标运行一个迷你最大搜索:获取是最高的上层信心约束(`mean + beta *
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

预算像其他的解析器一样计算真实的评价:初始设计,每个获取步骤一个,以及报告答案的`validation_samples`独立行全部收费,所以`max_evaluations`精确地限定运行. 这种对等性使得与同一上限上的确定性双胞胎相比,是一个相似的对等性。

两个不确定因素,分开。 真正的目标分散在验证行上,是空心的——问题本身的,报告为`aleatoric_std`,风险估计的间隔;`expected_objective`,`worst_case_objective`和`cvar_objective`都携带着模型给定的定律或一组来查看的三种观点. 报告统计数据中安装的后缀的宽度是缩略语——模型's,报告为`epistemic_std`'s,来源于更正后的后缀:`expectation`下的节点-平均值,`cvar`下的CVaR画的分布,`worst_case`下的对峙节点的潜在标准偏差. 将预算翻一番会收缩感知者, 并留下症结所在,

Fits通过`fit_with_recovery`(E15C-04):默认的`recovery_policy`将一个被拒绝的fit规范化,并将事件记录在`recovery_events`;`raise`让拒绝结束运行成为`Termination.ERROR`. 对包装器的拒绝作为命名差距的结果再次出现:`mean_variance`,`chance`或`dro_expectation`的目标得分,无后盾的`worst_case`套,无法可循的`expectation`或`cvar`,任何已宣布的模棱两可的套,或超过解题者所持平均值的约束.

## 反面和机会:`orbitopt.risk`

`min_x CVaR_alpha(f)` and `Pr(g(x, xi) <= 0) >= 1 - epsilon` ask for quantiles,
which no average computes. `orbitopt.risk` fits the Rockafellar-Uryasev
surrogate `eta + E[max(0, f - eta)] / (1 - alpha)` — convex in the decision
jointly with the auxiliary `eta` the solver appends to the search vector — over
a fixed E16-02 sample, reformulates each `chance` constraint, and then measures
everything that matters on a validation sample the fit never saw:

```python
from orbitopt.optimization import parse_uncertain_problem
from orbitopt.optimization.solvers import RiskSolver

result = RiskSolver().solve(parse_uncertain_problem(data), seed=7,
                            options={"samples": 1024, "reformulation": "auto"})
print(result.x, result.cvar, result.constraints[0].empirical_violation)
```

`cvar` - 记分目标,每个`chance` 约束样本不能准确处理,在操作员的尾部分得到相同的代位处理(`alpha`为`cvar`,`epsilon`为其内侧近似值得分的机会约束);装配的代位是四分位上方的对流,因此执行是保守的. `in_sample_values`和证据中装配的`eta`让呼叫者重新计算代位值本身.

在正常定律下的不确定参数中,`chance`约束线性线性不需要代位:`Pr(a(x)·xi <= b(x)) >= 1 - epsilon`是二序切`a(x)·mu + Phi^-1(1 - epsilon) * ||Lambda^(1/2) a(x)|| <= b(x)`在申报手段和共性之上,`reformulation: "auto"`在存在的地方都采用;测试套件对照闭式优化进行检查. `reformulation`强迫一条路径:`"exact"`拒绝(作为命名定律或阻挡定律的非线性的错误结果),在没有高斯切的情况下,`"cvar"`总是使用辅助-`eta`内束缚,`"scenario"`执行所有绘制的情景.

反之则是经验真相,而不是装订的束缚:每个风险约束在`confidence`执行其外标违约率和Clopper-Pearson间距,`var`/`cvar`报告`report_alpha`验证样本上的客观尾巴,并按宣告的意义签名. 拒绝结果与名为`worst_case`,`dro_expectation`,关于平等的`cvar`,以及一个决定性的问题.

## 强力优化工作室

打开 **强壮** in Mission Control. 点击 **装入示例**,在 **期望**上留下标准,点击 **运行对**. 捆绑的两供应商的例子比较了名义上购买的6 t 和合同上购买的4 t,而强力购买的2 t和合同上购买的8 t. **期望**和**最坏情况**都给予强力计划较低的平均成本和95%的共享验证样本CVaR.

[![Robust Studio comparing the cost distributions and tail metrics of the two supplier plans](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/robust-studio-sourcing.png)](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/robust-studio-sourcing.png)

使用 **装入问题(.json)...** 解决自己的问题,并在运行前审查不确定的参数,法律,界限和标准. **显示高级**打开样本计数,解析器预算,种子和实验文件夹. 结果显示分布、名义对CVAR Pareto图案、最坏的样本、灵敏度和验证。 来源的例子支持**期望**和**最坏情况**.

UI提供的一切都是相同的Python:`config.wrapped_document`将一个UI的光谱折叠到IR 1.0的包装器上(并拒绝IR拒绝的东西),`studio.run_experiment`写了一个实验目录(`robust.json`加上两个密封的运行文件夹和`validation.json`),`studio.replay_experiment`重新解决两边的问题,并将其与存储的答案进行比较,`studio.export_experiment`/`import_experiment`/`import_sealed_run`移动实验或者在机器之间裸封的运行,将每一次导入都通过写它的同一护卫进行分级. Tampering a secret file 翻转了它的判断,一个没有趋同的运行,或者其设计打破了一个没有不确定参数到达的制约,从来没有读过.

`config.solver_choice`从登记册中选择稳健的解析器:它询问每个发布不确定能力的解析器是否取走包裹(它自己的`uncertainty_rejection`),最强的趋同主张首先,然后是最少的不确定类. 期望和平均变化是`orbitopt.saa`, CVAR和机会限制是`orbitopt.risk`, 最糟糕的情况是`robust-counterpart`, DRO到`orbitopt.dro`, 解决者在写出任何内容之前 拒绝每个解决者的理由的问题 概率标准约束了在可靠性α(`epsilon = 1 - alpha`)读取一个不确定参数的每个约束,并且拒绝一个没有这种约束的问题.

To try it, click **Load example** in the page's Problem section, then **Run the
pair**. The example (`src/orbitopt/data/robust/two-supplier-sourcing.json`, a
wrapped IR 1.0 document) buys at least 10 t from a spot supplier quoted at 3.0
per t whose price runs from 2.5 to 4.5, and a contract supplier quoted at 3.2
whose price runs from 2.8 to 3.6. On the quotes the deterministic plan buys 6 t
spot and 4 t on contract. Under **Expectation**, **Worst case**,
**Mean-variance**, **CVaR** or **Distributionally robust** the robust plan buys
2 t spot and 8 t on contract, with a lower mean cost and a lower 95% CVaR on the
shared validation samples. **Chance constraints** refuse it: its one constraint
reads no price. Each run takes about a second. **Level (alpha)** is enabled for
CVaR and chance constraints, and **Risk aversion** shows for Mean-variance only.
Validation samples, solver budget (200000 model evaluations; a sampling solver
spends one per sample), seed and the experiment folder sit under **Show
advanced**.

[E16 qualification report](../benchmarks/e16_10_robust_qualification.md)在名义下比较解析器结果,并使用[independent statistical verifier](statistical-verification.md)进行转换分配.
