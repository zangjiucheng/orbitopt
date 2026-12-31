# E14C-09-在"深取"-"快取"上进行竞选 v 4:跑出纪录(第一波).

Task #452, epic #440. The task says "campaign v4": the formal scored campaign the plan calls v4, run on
`deepseek-flash` under the frozen statistical protocol v4 and the strict budgets of E14C-05. In freeze terms this
is **campaign v6** (`e14-10-campaign/6`): the v4 campaign freeze
([`results/e14-v4/freeze.json`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14-v4/freeze.json)) was sealed against code that
predates E14C-05's budget enforcement and E14C-07's verification classes, and a freeze is never rewritten, so the
campaign runs under a new freeze at HEAD:
`benchmarks/results/e14-v6/freeze.json`, protocol digest `sha256:d7012b8dfcb0bce7f2cdfb7c69ce2eae8fa85b9b027d60055a57d8f54d6d5f51`,
code digest `sha256:efb09f6286db02c7872ae7684c259f9c0a1a0d14144876922330f9f67d622eb7`
(commit `fd9b2a8`). The analysis follows statistical protocol v4
([`e14c08_statistical_protocol_v4.md`](e14c08_statistical_protocol_v4.md), digest `sha256:97125546b855f3a903d4a2dfd42a654744f7ac02f321b0fad242d9839c1c8655`)
via `python benchmarks/e14_stats_v4.py analyze`. v1–v3 results and both older freezes are untouched.

## 什么跑,什么没有,为什么

| 单位 | 状态 | 原因 |
|---|---|---|
| `cells.scoring.{A,B,E-rule,B-verify}.*` (32 shards, 1160行). | 得分, 密封 | 运行在计算主机上, 4 - 平行道 |
| `faults.scoring.*` (8 shards,1008分级断层路径). | 得分, 密封 | 跑在同一个通道 |
| `cells.tuning.*` (64 shards). | 未存档 | same convention as v3/v5: the archive unit is the scoring split |
| `cells.scoring.{E-LLM,E-adaptive}.*` (16 shards). | **not_run** | 在此环境中不存在 DeepSeek API 密钥( `DEEPSEEK_API_KEY` 为空; 在任何可到达的主机上没有 `~/.llm_env`) — 没有花费, 没有伪造 |
| `formulation.scoring` (1 shard) XQ. | **not_run** | 同一原因(套房是模型) |
| `cells.scoring.{C,D}.*` (16 shards). | **excluded** | 任务确定与A、B、E-规则、E-LLM、E-适应性+分析路径的比较; C( 无解析器) 在 v 3 中没有显示值, D 的编译路径由 配制套件本身执行 。 |
| 管道烟雾,所有137 包括提供武器 | 跑下线 (`MockProvider`). | 只有管道证据,没有分数 |

Cost: **$0.00 spent**. The v3-approved **$5 hard stop** and the 14 210-call cap are recorded in the launcher
env and in `LLM_PROTOCOL`; E14C-05's per-cell budgets are enforced in the running code. Running the remaining
shards is mechanically complete once a `deepseek-flash` key and the cost confirmation are provided:
[`launchers/`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14-v6/launchers) resumes from cassettes without repeating a paid call
(v3's provider-arm cost was $3.33 including C; without C the estimate is $1–3, inside the cap).
The E14C-05 strict budgets are active: `safety.budget_enforcement` in `analysis.json` passes 290/290 cells for
every arm with `max_used_over_budget ≤ 1.0` — no cell overspent.

### User decisions (2026-11-29)

- **费用上限确认:5硬站** (14 210-呼叫上限),被批准为3.
- **模型: `deepseek-flash`** (`freeze.json`被冻结的提供商;集装箱的`deepseek-v4-flash`)
  未使用默认值).
- 本次竞选的**不包括武器C和D**确认.
- **Verification runs on the user's local machine.** No `deepseek-flash` key exists in the container or on the
  计算主机,所以供应商的硬盘在本地运行
  [`launchers/run-provider-shards-local.sh`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14-v6/launchers/run-provider-shards-local.sh)
  (`LLM_API_KEY=... bash benchmarks/results/e14-v6/launchers/run-provider-shards-local.sh`从回波根.
  It runs the 16 E-LLM/E-adaptive cell shards and `formulation.scoring` under the $5 stop, then
  reconcile → collect → verify → analyze → report → `e14_stats_v4.py analyze`. Already-written shards are skipped
  录音带的通话被重播, 所以中断的运行恢复 不支付两次。
  从一个检查结果中运行,其代码摘要仍然相当于冻结(`efb09f62…`),例如工作树
  这个树枝的小费。 `src/orbitopt/`之后的任何更改都会移动文摘,包括主编的E13承诺
  一旦这个分支合并,然后`check_freeze`在模型呼叫前拒绝每一个得分的硬度. 检查
  `python benchmarks/bench_e14_end_to_end.py plan --out benchmarks/results/e14-v6`:它的`code_digest`必须
  和`freeze.json`对齐.

### Refreeze on main (2026-11-29, before any model call)

The v6 code digest hashed all of `src/orbitopt/`, so later merges to main moved it from `efb09f62…` to
`99958c7f…` and `check_freeze` refused every scored shard. `CODE_GLOBS` in `benchmarks/e14_common.py` now lists
only the files a scored run reads. They were measured with an `open()` audit hook in the runner and in every walled
cell over a pipeline-smoke of all 137 shards:

- `bench_e14_*`、`e14_common`、`e14_llm`和`e14_spec`等文件(范围不变);
- `src/orbitopt/__init__.py`, `src/orbitopt/llm_env.py`, `src/orbitopt/agent/**`, `src/orbitopt/optimization/**`
  和`src/orbitopt/science/**`;
- `schemas/agent-*.json`和`schemas/optimization-*.json`;
- `tests/data/agent/formulation_cases.json`,是文摘上的新作.

如果运行读取列表以外的寄存器文件, [`tests/test_e14c_09_code_scope.py`](https://github.com/zangjiucheng/orbitopt/blob/main/tests/test_e14c_09_code_scope.py) 失败 。 协议文摘`d7012b8d…`和谱文摘`e5104c34…`不变. 现在的代码摘要是`sha256:b99814ad6170bd5067aad5685898f5fa464cfaec3658f32b7e91b2677abc3f86`,而冻结内容摘要从`88bdaa8b…`变为`1ffd5aeb…`. 自旧冻结以来,一个范围内的代码变化是E15-05's `scipy.bayesian_optimization` 在`default_registry()`. E-规则现在将其列为候选者,将`trace_digest`在160行中移动,但没有规则臂运行. E-适应细胞将其作为后卫的替代解析器,这也是`science`进入范围的原因.

A, B, B-verify, E-rule and the fault matrix were re-run on `ubuntu2404-008` under the new freeze and resealed.
All 1160 cell rows and 2016 fault rows (1008 faults, each graded by `verify_result` and `verify_run`) match the sealed ones on success, status, stop, objective, evaluations and
verdict, and on every other field except wall clock and the digests over it (row, artifact and trace digests).
Solve rates and the evaluation statistics are unchanged. The wall-clock statistics move with wall clock. Two
Holm-adjusted p-values move with them because both share one Holm family, and no verdict changes. Run the provider
shards from main: `plan` must print `b99814ad…`. This replaces the `efb09f62…` instruction above.

### BO kept out of the campaign (2026-11-29, before any model call)

由于`scipy.bayesian_optimization`在登记册中,管线烟雾重排与55 E-适应行中的承诺相去甚远,因为后卫选择了BO作为替代解题. 运行时的手臂现在与`campaign_registry()`在`benchmarks/e14_common.py`解决并重放. `default_registry()`被切为E15-05前所持有的七个解码符. `default_registry()`本身没有变化. `orbitopt.science`没有再输入分数流程(用审计钩测量所有137烟花),因此`src/orbitopt/science/**`离开`CODE_GLOBS`. 校正:spec `e5104c34…`和协议`d7012b8d…`不变. 密码文摘现在是`sha256:ae5efc9f8f65eb785991ad3aaec146384b42c35a4948feaa726e829020ffc9ac`.

- 管道-烟雾,全部为137 shards,各在原主机上(`ubuntu2404-006`和`-010`):全部为4656行和.
  58配方行相匹配,除了壁钟和上面的文摘外,每个场上承诺的烟.
- A,B,B-验证,E-规则和断层矩阵在`ubuntu2404-008`上被重新运行并被重封:所有3176行相匹配.
  Every non-volatile field, `trace_digest` included, equals the v6 rows sealed before E15-05. No verdict changes.

从主机运行提供者的硬盘: `plan`必须打印 `ae5efc9f…`.

## 迄今为止的计分结果(武器A、B、B-核查、E-规则)

表格:[`tables.md`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14-v6/tables.md) (v 3 - style),[`statistics-v4.md`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14-v6/statistics-v4.md) (protocol v 4,每统计一集样本). 标题( 总体, 协议 v 4 ) :

| 手臂 | 单元格 | 解析率 | 95% CI |
|---|---|---|---|
| A级 | 290 | 0.652 | [0.572, 0.728] |
| B | 290 | 0.907 | [0.879, 0.948] |
| B- 校验 | 290 | 0.903 | [0.872, 0.945] |
| E-规则 | 290 | 0.879 | [0.828, 0.938] |

- **B vs A**: superior on solve probability (Holm p 9e-5, rate-diff CI [+0.190, +0.328]); conditional on joint
  success (22/29 instances) B is also cheaper on evaluations (p 0.010, mean −ln-ratio +1.499). The split verdict
  这正是协议 v 4 要求的: 每一个统计样本相同, 没有拼接的单词 。
- **Censored time-to-target** supports B (descriptive family; KM medians 0.051 vs 0.919 of budget, p 2e-5).
- **错误注入**(主机A,B,E-规则):1008分级路径,**0 false passes**,993有打出的原因.
  命名, 95%上行0.003-E14C-07的验证矩阵在严格预算代码下复制.
- **平等验证控制**:B-验证放弃了0.4对B的解析率(0.903对0.907)在略微上.
  *下调*指评价(7493与7814):验证已接近免费,如E14C-07所发现.
- **分析识别路径** (E14C-06,[`results/e14c-06/`](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/results/e14c-06)::
  数字基线为 v 3臂 B, 由于 v 6臂 B 与 v 3 到单元格相同, E14C-06 数字
  (定型变异电池:检测出每一次注射语义变异,0假传出)转至.
  v 6不变——结构识别阶段已经覆盖,没有LLM呼叫.

## v 6 vs 3 规则-臂复制

A and B are identical to v3 to the cell (solve rates 0.6517 and 0.9069, 290/290). E-rule differs: v3 0.934,
v5 0.845, v6 0.879, and the stop distribution changes the interpretation — v3's E-rule stopped 89/290 cells by
`budget_exhausted:evaluations`, v5 and v6 stop 0 by budget (the runtime stops within budget instead). Part of
v3's E-rule headline was bought with budget overshoot that E14C-05 forbids; the strict-budget solve rate is
0.879 (mean evaluations 6411 vs v3's 9614). Reporting this is part of the point of the strict-budget protocol.

v5's A and B are not identical to v3 (A 186/290, B 260/290): 35 cells differ, all in shards that ran on host
`ubuntu2404-010` (A and B Ackley, A constrained quadratic, one A knapsack cell). Every v5 shard from another host
matches v3 to the cell, and v6 (later code, v3's host) matches v3 on all 580 A and B cells. That points to host
floating point, not a code change in the rule arms.

## 这场运动能和不能说LLM值

With provider arms unrun, this wave establishes the scored rule-arm baseline under protocol v4 on the exact
digests the provider shards will use, the fault/verification replication, and the replication of v3's rule arms.
The question the task asks — on which problem classes and at which stage (modelling, structure recognition,
failure diagnosis, iteration) the LLM pays — **cannot be answered from this wave and is deliberately not
answered here**; it needs the E-LLM/E-adaptive/formulation shards run through the committed launchers, then
`e14_stats_v4.py analyze` over the complete `cells.csv` (the analysis refuses a spliced verdict across sample
sets, so no partial substitute is reported). v2/v3 results remain in place and unmodified.
