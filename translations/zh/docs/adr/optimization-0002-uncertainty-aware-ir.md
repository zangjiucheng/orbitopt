# ADR优化-0002:优化IR(E16-01)上的不确定性-意识地层.

- **Status:** Accepted.
- **Date:** 2026-11-30
- **Deciders:** E16 robust and uncertainty-aware optimization, E16-01
- **Code:** `src/orbitopt/optimization/uncertainty.py`, `src/orbitopt/schemas/uncertain-optimization-problem-1.0.json`
- **Evidence:** `tests/test_e16_01_uncertainty_ir.py`, `docs/optimization/uncertainty.md`
- **Consumers:** E16-02 robust and stochastic solvers, E14-03 solver registry, E14-05 agent runtime,
  E14-06 verification guard, `orbitopt.science.uq` Monte Carlo

## A. 背景和问题

Every robust and stochastic capability the epic wants has to say the same four
things in four different places today. A chance constraint in the flightlab
recovery model names its samples, its threshold and its inequality in Python. A
`orbitopt.science.uq` campaign names its parameters, its laws and its seed in a
run recipe. The Monte Carlo that scores a dispersion tells each caller its own
count and quantile. And the Optimization IR says none of it: it is deterministic,
so a robust problem is described *around* it, in whatever a solver happens to
accept.

接下来有四件事,这就是ADR解决的问题。

不能将问题交给解决者。 `classify`和注册路由 一个*决定性*问题到一个解决器. 没有任何东西表明这个目标是Alpha 0.95的CVaR,在这两个不确定参数之上,所以一个解析器适配器必须告诉,每个呼叫,它被要求优化什么. 两个同样的物理问题的适配器可以悄悄地解决不同的问题.

封存的跑步不能重级 。 警卫通过摘要重新阅读问题文档. 如果不确定性模型活在解答器的克瓦克中,则文摘并不覆盖它,被封入`CVaR_0.95`的跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑逃跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑跑逃错错错错错错逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃逃

同样的不确定数量需要两个模型. 分布是采样者或机会制约消耗的;不确定性集是强力解析者消耗的. 一个有风洞散射的设计者通常有两者,希望盒子与法律互相对照,而不是保存在两个文件中.

And the unit question recurs. A robust radius on a `kg/m^3` axis is not the same
number as a robust radius on a `deg` axis, and an `sd` in `km` is not an `sd` in
`m`. The deterministic IR already solved this once, by declaring a unit per
quantity and converting at the boundary.

## 决定

**Wrap the deterministic problem; do not touch it.** An uncertainty-aware problem
is a document with the IR 1.1 document under `problem` and a new section under
`uncertainty`. Nothing in `OptimizationProblem`, its schema, its digest or its
sealed artifacts changes. Every artifact already hashed, sealed and replayed
still means what it meant, and a deterministic document still parses through
`parse_uncertain_problem` with an empty uncertainty section.

**The embedded problem owns the names, the units and the nominal value.** Each
uncertain parameter xi is a `Parameter` of the embedded problem, named by
`uncertainty/parameters/i/name`. The deterministic IR only accepts an expression
whose names are declared, so this is the only place a quantity that an expression
reads can declare its unit. It also fixes the nominal value, which is what the
snapshot is and what a solver linearises at. Two consequences are load-bearing:
the embedded document is a valid deterministic problem on its own, and
`problem_digest()` is the unchanged deterministic digest, so adding an
uncertainty section moves nothing that is already sealed.

**Operators are declared per objective and constraint, and are the whole
contract.** `objective_operators` and `constraint_operators` map an item name to
one of `identity`, `expectation`, `worst_case`, `cvar`, `mean_variance`, `chance`
or `dro_expectation`, with the one or two parameters that statement needs
(`alpha`, `epsilon`, `risk_aversion`, `set`, `ambiguity`). Nothing is a callback:
a document says which functional is being optimized, so a solver, a grader and a
cost model all read the same answer. The validator's central rule is that
whatever reads an uncertain parameter must carry a non-`identity` operator, and
that an operator on an item that reads none is rejected. Half a robust problem is
not a robust problem, and the failure mode of an LLM-written one is an objective
that quietly reverted to the nominal value.

**套接字,定律和模棱两可的套接字是单独声明,由名称加入.** A `Distribution`是采样操作员所消耗的;`UncertaintySet`(箱,椭圆形,已编入预算的规范球)是`worst_case`所覆盖的;`AmbiguitySet`(瞬间,瓦瑟斯坦,总变相)是`dro_expectation`所覆盖的. 集覆盖的参数不需要定律,仅由集覆盖的参数上的取样操作员会被否决,因为它必须发明出一出定律. 一套或模棱两可的套装没有任何用途被否决:它看起来像是一项要求,没有强制要求。

**Units convert at the same boundary as everywhere else.** Distribution
quantities are in the parameter's declared unit and `to_si` / `support_si` do the
conversion, so a sampler never parses a unit string. Set `weights` are per-axis
scales in the axis's unit and `radius` is a dimensionless budget, which is what
lets one set span `kg/m^3` and `deg` axes. `lognormal` and `exponential` require
a dimensionless parameter, because a ratio is the only thing their shape
parameters can be.

**`classify_uncertainty` and `UncertaintyCapability` decide who can solve it.**
The structure is derived, never declared: the operator classes present, the axis
count, and whether every law has bounded support. A capability declares its own
classes, `max_axes` and `bounded_support_required`, and `rejection` names the
limit that binds. This is metadata for routing, not a solver: E16-02 gives these
ids real backends. A structure with no uncertainty in it asks nothing of a
backend, so every capability accepts it and deterministic problems keep routing
through the same call.

**Schema for structure, `validate_uncertain_problem` for meaning.** Same split as
ADR optimization-0001. The schema checks types, required fields and enumerations;
what fields a given kind carries, and every ordering, range, coverage and unit
rule, live in the validator, which returns `ProblemError(code, path, message)`
with pointers into the wrapper document. The embedded problem is checked against
its own schema, with each finding re-rooted at `/problem/...`; its value rules stay `validate_problem`'s, so
passing the pair to both is the full check. Construction never validates, so a
malformed proposal can still be built and asked what is wrong with it.

## 后果

- Deterministic IR 1.0 and 1.1 documents are uncertainty-aware IR documents with
  空节。 一条边界都读了 CLI可以继续取平地
  文档,直到它学会打印不确定性摘要。
- 该图层仅导入标准库、 IR 自己的模块和
  jsonschema, 就像IR本身。 它没有NumPy 没有采样器 也没有解析器
  `orbitopt.optimization`仍然没有导入后端.
- 两份摘要回答两个问题,并故意分开:`digest()`
  包括整个合同,包括不确定性部分,以及
  `problem_digest()`是决定性文摘,永远不动. 运行封存
  对一个CVAR, 运行封口 同一问题的平均值有:
  同样的`problem_digest`和不同的`digest`.
- 参数不同但不允许读取,集可能跨度
  不同维度的轴. 两者看起来都很奇特,两者都是真实的: 一个未使用
  敏感性是报告的工作,而不是验证员的工作,每个轴的尺度是
  何以让一个盒子同时覆盖`deg`和`kg/m^3`.
- 这里什么也没有计算 没有采样机,没有情景生成器,没有强力
  重塑和无机会约束的近似生活在这一层;
  操作员说要计算什么,E16-02计算.
- 不确定部分没有`metadata`字段,标题和注释是
  在两个文摘之外,所以一个措辞变化 永远不会重新封存一个跑。
