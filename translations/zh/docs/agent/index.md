# LLM- 协助优化

`orbitopt.agent` turns a problem statement into an
[optimization IR](../optimization/ir.md) problem, solves it in a bounded loop
whose every candidate the [verification guard](../optimization/verification.md)
grades, and saves a run that replays without any LLM call. A language model
may write the problem and choose solvers. It never grades an answer: only the
guard does, from evidence.

| 页次 | |
|---|---|
| [Providers](providers.md) | 与 OpenAI 兼容、本地化、模拟并重放 模型 的一个接口;磁带。 |
| [Compiler](compiler.md) | 声明,一个经过验证的IR问题或声明拒绝退出. |
| [Tools](tools.md) | 科学工具注册的IR `ToolCall`可以到达,登录和重放. |
| [Runtime](runtime.md) | 被限制的循环:限制,政策,规划者,诊断,运行目录和回放. |
| [Optimize workspace](studio.md) | Mission Control's page:单词在,IR作为可编辑的数学,被监视运行,四个状态,重放. |
| [Scored provider campaign](../benchmarks/e14_qualification_report_v3.md) | 深度搜索结果用于点建议,汇编和LLM规划. |
| [Qualification follow-up](../benchmarks/e14c09_campaign_v4_report.md) | 统计规程下的结果 v 4, 严格评价预算并输入 验证. |

The v3 campaign scored `deepseek-flash`. It found no LLM advantage in the
pre-registered comparisons. The qualification follow-up archives scored
rule-based and analytical baselines and records its provider arms as
`not_run`.

## 安装

```bash
pip install -e '.[agent]'
```

The provider layer uses only the standard library and `jsonschema`, so no
LLM SDK is installed. `[agent]` is `[solvers]` (numpy, scipy, `cma`), which
the runtime and the built-in tools need. The base install still imports and
runs everything else, and `orbitopt --help` loads none of this.

## 五个命令

下面的会话像测试一样使用带有有记录的编译器回复的模拟提供者. 将 `--provider mock --mock-replies replies.json`替换为真实的提供者(下一节),以使用 模型.

```text
$ cat prompt.txt
A plant makes two products with profit 3 and 5 per batch. Plant 1 has 4 hours
(product 1 uses 1 hour), plant 2 has 12 hours (product 2 uses 2 hours), plant 3
has 18 hours (product 1 uses 3, product 2 uses 2). Batches are continuous and
nonnegative. Maximize profit.

$ orbitopt agent compile --prompt-file prompt.txt -o problem.json \
      --provider mock --mock-replies replies.json --cassette compile.jsonl
COMPILE after 1 round(s), 624 tokens
  problem      problem.json  (338cb4c5222376bcc428220cb56e7725d7b0249f7f3658e8e5f02440d3b4a92a)
  report       problem.compile.json

$ orbitopt optimization validate problem.json
VALID nl-74a320afd4c5 (IR 1.1)
  digest       338cb4c5222376bcc428220cb56e7725d7b0249f7f3658e8e5f02440d3b4a92a
  structure    lp (linear): 2 variable(s), 1 objective(s), 3 constraint(s)
  solvers      scipy.highs, scipy.slsqp

$ orbitopt agent solve problem.json --max-iterations 20 --max-evaluations 4000 \
      -o runs/experiment-001
VERIFIED (planner_stop) after 2 iteration(s), 14 evaluations, 0 tokens
  best         scipy.highs: {'profit': 36.0} at {'product_1': 2.0, 'product_2': 6.0}
  solver_converged         passed
  constraints_satisfied    passed
  independently_verified   passed
  optimality_certified     not_assessed
  run          runs/experiment-001
  manifest     sha256:7534331142fbac893c49fa69452193b59bc9c4b6ffe8044157876efa04b01dd0  (keep it; ...)

$ orbitopt optimization verify runs/experiment-001
VERIFIED runs/experiment-001 (agent run, recorded status verified)
  verdict      passed  (required: solver_converged, constraints_satisfied, independently_verified)
  solver_converged         passed        the solver reports termination 'converged'
  constraints_satisfied    passed        every domain and hard constraint holds on re-evaluation
  independently_verified   passed        independent evidence agrees with the re-evaluated result
  optimality_certified     not_assessed  not requested by the policy, claimed or evidenced

$ orbitopt agent replay runs/experiment-001
EQUAL runs/experiment-001 (sealed verdict: passed)
  trace        recorded 7bdc6c28..., replayed 7bdc6c28...
```

| 命令 | 对 | 0 当 |
|---|---|---|
| `agent compile --prompt-file P -o problem.json` | Runs the [compiler](compiler.md). Writes the problem only when the compile is accepted, and always writes the report (`problem.compile.json`, or `--report`) with the assumptions, missing parameters, ambiguities, other questions, refusal reason, unauthorised changes or errors, and the tokens spent. `--allow-draft` writes the model's raw draft to `-o` on a refusal, marked `"draft": true`; it is not IR and `validate` rejects it. | 编译被接受 |
| `optimization validate problem.json` | 打印每个错误,或者摘要,结构类和已安装的相容解析器. | 问题是合法的 |
| `agent solve problem.json --max-iterations N --max-evaluations N -o DIR` | 运行 [runtime](runtime.md) 循环并保存运行目录. `--max-seconds`,`--max-tokens`和`--seed`是可选的;`--planner rule`(默认)不问模型,`--planner llm`每一步都问`--provider`,而`--planner adaptive`只问起扳机([runtime](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/runtime.md#planners);`--llm-triggers`,`--fast-path`,`--max-llm-consults`,`--modeling-ambiguity`和`--llm-failure`(`fallback`或`strict`))设定了这一政策,摘要列出了发射起火的扳机和每个咨询提供者无法回答(`llm_provider_errors`:其类型和规则计划是否响应). 拒绝已经持有运行的目录 。 | 答案被验证 |
| `optimization verify DIR` | 检查每个字节和跟踪,然后与后卫和最终验证的替代解析器重新分级封存的最佳答案. 还要一丝不挂 | 又被验证了 |
| `agent replay DIR` | 重新执行记录的建议书,没有规划者或模型,并对痕迹进行比较. | 没有区别 |

1 表示命令运行,答案为否; ext 2表示请求本身是错误的(缺少文件,使用过的运行目录,无法到达或没有密钥的提供者). 每个命令都用`--json`. `verify`和`replay`取`--expect-digest`并用"表单文摘"`solve`打印出:将"表单"从乐队中保留出,因为谁可以重写运行的目录,也可以重写其"表单".

## 命令行上的提供者

`compile`和`solve --planner llm`采用相同的提供商选项.

| `--provider` | 需求 | Notes |
|---|---|---|
| `env` | `LLM_*`变量 | 提供方环境配置 ([providers](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/providers.md#configuration-from-the-environment); `orbitopt --env-file .env agent ...`) 从文件中加载它们 。 |
| `openai-compatible` | `--base-url`, `--model` | 从环境变量 `--api-key-env`名称(默认 `LLM_API_KEY`)中读取 API 密钥,在呼叫时间. |
| `local` | `--model` | 默认的 Ollama; `--base-url` 对于 lama.cpp 或 vLLM. 没有钥匙。 |
| `mock` | `--mock-replies FILE` | JSON 回复列表,每个字符串或 JSON 对象作为 JSON 文本发送. |
| `replay` | `--cassette FILE` | 播放录相带; 任何没有录相的请求都是错误 。 |

No option takes a key, so a key never lands in shell history, a cassette, a
report or the output. `--cassette FILE` with any other provider records every
model call there, and `--provider replay --cassette FILE` serves the same
calls back later:

```bash
export LLM_API_KEY=...           # set in the environment, never on the command line
orbitopt agent compile --prompt-file prompt.txt -o problem.json \
    --provider openai-compatible --base-url https://api.openai.com/v1 --model gpt-4o-mini \
    --cassette compile.jsonl
orbitopt agent compile --prompt-file prompt.txt -o problem.json \
    --provider replay --cassette compile.jsonl          # same outcome, no model call
```

`agent replay` needs no cassette at all: the trace holds every proposal, so
an LLM-planned run re-executes without the model.

## 从Python

The package root re-exports each part's entry points lazily, so
`import orbitopt.agent` loads nothing:

```python
from orbitopt.agent import LocalProvider, RuleBasedPlanner, compile_problem, replay, save_run, solve

outcome = compile_problem(statement, LocalProvider("qwen2.5:7b"))
run = solve(outcome.problem, planner=RuleBasedPlanner(), seed=0)
digest = save_run(run, "runs/experiment-001")
replay("runs/experiment-001", expected_manifest_digest=digest).equal
```

两部分定义的名称(`ToolSpec`;`ToolCall`;`Violation`;工具日志所定义的`replay`)不再出出;从它们的部分导入. `orbitopt.agent.commands`拥有每个命令的计算,作为带有路径和摘要的函数.
