# 模块优化工作空间( 设计)

- **状态 :** M0到M4已建成,M6的统计审计. 强壮的一页不见了:不确定因素转了
  将工程的顺序切入坚固的对子,调色板条目*强壮*打开其编辑器。 从M3起
  整个应用遵循相同的模型: 研究页面有资源树,任务和输出,和运行,
  车辆和比较离开工作空间栏。 以下案文为原提案。
- **Base:** `e16-robust-false-pass` at `da2f4a5`.
- **范围:** 优化和稳健的工作空间Mission Control 及其后面的优化堆栈
  (`orbitopt.optimization`,`orbitopt.agent`,`orbitopt.science`. 任务、运行、车辆和比较保存
  他们的当前页面。

## 目标与建议

目标:按照NASA GMAT的精神,用一个模块化的工作空间来取代分页优化UI. 一个用户用资源构建一个**项目**,运行一个订购的**顺序**相上,并读取了**产出**. 每个节点都保存下来,可以重放并被同一名后卫分级.

建议:

1. 将 **优化** 和 **强壮** 工作空间和 **科学** 标签合并为一个 **优化**工作空间
   建在一个工程树上。 强力和统计检查成为了阶段变体,而不是页面.
2. 添加一个新文档, `project.json` (格式 `orbitopt.project/1`), 指向文物的代码
   已经写了 。 不添加新运行格式 。
3. 为工程树使用窗口已存在的左面板并添加下方输出对接. 不要窝
   中心内部还有一页三栏
4. 分八个小阶段(M0至M7. 每个舞台都关闭屏幕,使应用程序可用。

第一阶段,M0是一个减法. 它修复了Robust页面的硬码解析器路由,并将提供者设置移出最优化页面. 即使没有这种设计,这两个变化也是值得的。

## 1. 今天的逻辑地图

### 管道的存在

```text
   words (prompt)                       problem.json (hand-written or loaded)
        |                                        |
        v                                        |
 [Compile]  agent.compiler.compile_problem        |       provider: LLM_* env  or  QSettings optimize/connection
        |   -> Compiled | NeedsClarification | Unsupported | RejectedUnauthorizedChange | CompileFailed
        |   -> compile.cassette.jsonl
        v                                        v
 [Edit + Confirm]  viz/optimize/session.py   OptimizationProblem (optimization-problem-1.1, digest)
        |          (GUI only, CLI has none)       |
        |                                         +--------------------------+
        v                                                                    v
 [Solve: agent loop]  agent.runtime.solve                     [Wrap]  viz/robust/config.wrapped_document
   admit -> iterate(propose, validate,                           UncertainProblem (uncertain-1.0)
   solve, screen, diagnose) -> verify_best                                   |
   planners: rule | llm | adaptive (CLI only)                                v
        |                                                   [Solve: robust pair]  studio.run_experiment
        v                                                     deterministic/ + robust/ + validation.json
 run/  orbitopt.agent.run/1                                                  |
   problem.json, trace.json (agent-trace-1.3),                               |
   results/, sealed/ (orbitopt.optimization.run/2), manifest.json            |
        |                                                                    |
        v                                                                    v
 [Verify]  optimization.verification.guard.verify_result      [Verify]  verify_run (deterministic/)
   solver_converged, constraints_satisfied,                            verify_robust_artifact (robust/)
   independently_verified, optimality_certified
        |                                                                    |
        v                                                                    v
 [Replay]  backend.replay_work: cassette -> edits -> runtime.replay   [Replay]  studio.replay_experiment
        |
        v
 [Remember]  agent.experiments.ExperimentDB (index.sqlite + sha256 store)        <- Python API only

 Not connected to any of the above:
   science/* (surrogates, MF, active learning, UQ)  <- Science tab replays a committed record
   statistical_verification.verify_solution         <- Python API only
   missions, flightlab, rendezvous                  <- own pygmo stack, no orbitopt.optimization
```

### 阶段、合同和页数

| 阶段 | 数据合同 | 艺术熄灭 | 制作人 | 消费者 | 今天的UI |
|---|---|---|---|---|---|
| 编译 | 提示文本, 提供者 | `OptimizationProblem`草稿,`compile.cassette.jsonl`. | `compile_problem` (`agent/compiler/compiler.py`) | 编辑 | 优化 > 实验,左栏 |
| 编辑和确认 | IR草案 | 已确认摘要, 编辑 `studio.json` 列表 | `StudioSession` (`viz/optimize/session.py`) | 解决 | 优化 > 实验,中心栏 |
| 解决(代理) | `OptimizationProblem`,`Limits`,`Policy`,规划师. | `run/` (`orbitopt.agent.run/1`) | `runtime.solve` (`agent/runtime/loop.py:173`) | 校验、重放、实验数据库 | 优化 > 实验,右栏 |
| 环绕不确定性 | 问题文件, 强光谱 | `UncertainProblem` | `config.wrapped_document` (`viz/robust/config.py:140`) | 有力解决 | 强力, 左栏 |
| 溶解( robust 配对) | `UncertainProblem` | `orbitopt.studio.robust/1`文件夹 | `studio.run_experiment` (`viz/robust/studio.py:50`) | 坚固的面板 | 强力, 左列运行 |
| 校验 | 结果,证据 | `VerificationReport`(四个状况,判决) | `verify_result` (`optimization/verification/guard.py:50`) | 徽章, 报表导出 | 优化右列, 强势 验证 标签 |
| 统计审计 | `UncertainProblem`,解决方案 | `statistical-verification-1.0` | `verify_solution` (`optimization/statistical_verification.py:654`) | 无 | 无 |
| 重播 | 实验文件夹 | EQUAL或DIVERGED每阶段 | `backend.replay_work`, `studio.replay_experiment` | 徽标 | 优化重放, 强力重放 |
| 记住 | 运行文件夹 | `agent-experiment-1.0`记录 | `record_run` (`agent/experiments`) | 查询、比较、恢复 | 无 |
| 科学重放 | `docs/benchmarks/e15_03_surrogate_registry.json` | 重放摘要 | `viz/optimize/science.py:replay` | 科学标签 | 优化 > 科学 |

### 代码中的漏洞

- **G1. One problem, two homes.** The Optimize page compiles a deterministic problem. The Robust page loads a
  JSON文件的问题 (`RobustWorkspace._load_problem`). 从一个接一个到一个接一个
  其它部分。 `viz/optimize/`从未提及强健.
- **G2. 三存根相会.** 优化保存到 `$ORBITOPT_OPTIMIZATION_RUNS`或 `./runs/optimization`
  (与当前目录相接,`backend.default_root`. 强力保存到QSettings 密钥 `robust/root`
  或`~/orbitopt/robust-experiments`. `ExperimentDB`没有UI根. 优化保存显示摘要
  QSettings,运行文件夹外.
- **G3. Four run layouts and three replay paths.** `orbitopt.optimization.run/2`, `orbitopt.agent.run/1`,
  `orbitopt.studio.experiment/1`和`orbitopt.studio.robust/1`各包裹一个密封跑道. 四个都没有
  a JSON schema in `src/orbitopt/schemas/`.
- **G4. Science is a viewer, not a stage.** The Science tab replays a committed benchmark report. It works only
  从寄存器检出时从不触及用户的问题。 它只是优化下的一个分页,因为它
  需要一个家。
- **G5. Features reachable only outside the GUI.**
  - 仅来自CLI:`adaptive`规划器和`orbitopt agent solve`的预算覆被.
    (`--max-iterations`, `--max-evaluations`, `--max-seconds`, `--max-tokens`).
  - Python只出自:`Policy` (分布式解析器),`ExperimentDB`查询,比较并恢复,
    `verify_solution`, the DRO radius tools, and every science campaign.
  - 仅从GUI:强相对. 没有`orbitopt robust`命令.
- **G6. Settings are coupled to one page.** The provider lives in `LLM_*` variables and in the QSettings key
  `optimize/connection`. 设置对话框属于 `OptimizationWorkspace`, 因此调色板条目
  *优化设置*必须先打开最优化页面(`app.py:_palette_optimize_settings`. 强壮的一页
  不需要供应商,但不能说。
- **G7. 强力解析器通路为硬码.** `config.solver_choice` (`viz/robust/config.py:155`) 返回
  `"dro"`,但注册编号为`orbitopt.dro`(`optimization/dro.py:76`). 它把`cvar`和`chance`送去.
  `orbitopt.saa`,它拒绝它们(`solvers/saa.py:404`),而`orbitopt.risk`则存在. "等待着:
  E16-05"的标签为" s"(`RISK_CRITERIA`)被作废. 登记处已经回答了这个问题:
  `SolverRegistry.compatible(UncertainProblem)`. 对真DRO跑的影响是推断出而非跑.
- **G8. Tabs three deep.** The workspace bar picks Optimize, Optimize has Experiment and Science tabs, and the
  IR编辑器每节有一分页. 优化和强力隐藏窗口的侧边栏和右面板并构建
  中心内部的柱子(`app.py:_show_optimize`,`_show_robust`.).
- **G9. Missions do not reach the IR.** No module in `mission/`, `rendezvous/`, `relative/` or `flightlab/`
  imports `orbitopt.optimization`. A mission parameter is never an IR variable. The modular project covers
  只有优化。 任务保持自己的工作空间.

## 2. 模块化 模型

### 我们从GMAT那里得到什么,我们离开什么

GMAT的主窗口有一棵**资源**树(航天器,宣传器,解析器,订阅者),一棵**特派团**树(有命令序列,有`Target`和`Optimize`块筑巢于`Vary`和`Achieve`),一棵**产出**树(报告和地块). 双击节点打开它的编辑器 。 一个工具栏运行执行序列,一个消息窗口记录进度. 资料来源:GMAT用户指南 "Tour of GMAT" (R 2018 a).

我们有三个想法:

- **Objects are separate from the order they run in.** A problem, an uncertainty model and a solver setup are
  资源。 序列中提到了他们.
- **One tree, one editor.** Selecting a node opens one editor in the centre.
- **One Run.** The run executes the sequence and writes outputs that appear as nodes.

我们留下三个想法:

- **没有用户创建的控制流 。** GMAT用户用手筑起`Vary`和`Achieve`. 在轨道上,运行时间拥有
  循环,而规划者提议在内部限制用户集. 序列是一份简短的线性列表,其中包含
  阶段。
- **No second script language.** GMAT syncs a script and the GUI both ways. Here `project.json` and the
  它的名字是剧本 编辑直接写出. (然后脚本节点显示)
  资源作为 YAML 文本并应用修改。 它的田地是两个IR的田地,所以还是没有
  第二语言;见[the guide](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/studio.md#the-project-as-a-script).
- **No floating windows.** Outputs open in the centre or in the bottom dock.

### 资源

每个资源都是树上的一个节点. 其数据存在于项目文件夹的一个文件或`project.json`的一个密钥中. 资源从未持有证书。

| 资源 | 档案和合同 | 编辑器重复使用 | Notes |
|---|---|---|---|
| 问题 | `problem.json`, `optimization-problem-1.1` | `OptimizationWorkspace._build_ir_column` (磁卡, 区表, 文摘) | 每个项目一个 |
| 声明 | `prompt.txt`+`compile.cassette.jsonl` | `_build_problem_column` (实例, 即时, 问题) | 可选的 缺席手写问题. |
| 不确定性 | `uncertainty.json`,`uncertain-optimization-problem-1.0`的`uncertainty`区. | `RobustWorkspace._build_config` (参数表, 法律, 标准, α) | 可选的 其存在会从强变体上起动. |
| 解决方案设置 | `project.json#/solver` | `SolverCapability.options` (`solvers/base.py:98`)所驱动的新形式 | 模式 (`agent`,`direct`,`robust-pair`),计划员,解析器 ids 允许,种子. |
| 限制和政策 | `project.json#/limits`, `#/policy` | 新窗体 | `agent.runtime.Limits`和`Policy`地. 关闭 CLI- 在 G5. |
| 工具 | `ToolRegistry`只读列表 | 新建只读表格 | 显示问题所用的 `ToolCall` 。 |
| 连接 | `project.json#/connection`: 类型和模型上个使用 | 已移动的 `OptimizationSettings` 部件 | 直播连接是全球性的,在应用偏好上. 见3节. |

被代理者是**没有**是第一版本中的资源. 科学堆栈在`SimulationModel`(`scientific-model-1.0`)上工作,而不是在IR问题上工作,所以还没有附加一个代孕. 承诺的科学研究转移到只读的树的**图书馆**部分(见M6. 开口问题Q4覆盖后一链接.

### 顺序

序列是顺序级列表. 每个阶段都有一种来自一个注册处的`STAGES`,所以一个新的变体是一个表行而不是新的一页:

| 阶段类型 | 需求 | 写作 | 门 | 任务包 |
|---|---|---|---|---|
| `compile` | 语句, 连接 | 问题草稿、磁带 | 无 | `backend.compile_work` |
| `confirm` | 无效的问题 | 冷冻摘要 | **人类**:运行到用户确认为止在这里停留 | `StudioSession.confirm` |
| `solve.agent` | 确认的问题, 解决方案设置, 限制 | `runs/<id>/run/` | 无 | `backend.run_work` |
| `solve.direct` | 确认的问题, 一个解析器 ID | 已封存的运行/ 2 | 无 | `SolverRegistry.solve_with`+`seal_run` (新,小) |
| `solve.robust-pair` | 问题、不确定性 | `runs/<id>/`工作室. robust/1 | 无 | `studio.run_experiment` |
| `verify.guard` | 解析输出 | `VerificationReport`视图 | 无 | `verify_run`, `verify_robust_artifact` |
| `verify.statistical` | 强劲产出 | `statistical-verification-1.0` | 无 | `verify_solution` (今天没有UI) |
| `replay` | 任何已完成的运行 | EQUAL或DIVERGED每部分 | 无 | `backend.replay_work`, `studio.replay_experiment` |

一个新项目获得默认序列`compile > confirm > solve.agent > verify.guard`. 添加一个不确定的资源提议, 将 `solve.agent` 交换为 `solve.robust-pair` 并附加 `verify.statistical` 。 用户可以禁用一个阶段,但不能将阶段重排为非法命令. `STAGES` 声明每种类型需要什么, 序列验证器拒绝一个没有较早阶段或资源输入的阶段 。

`verify.guard` stays a separate node even though `runtime.solve` already grades inside `verify_best`. The node
re-grades from bytes on load, as the Robust page already does. That keeps the global status honest for an
imported run.

每个阶段的状态为:`idle`,`ready`,`running`,`done`,`failed`,`stale`. `stale`指舞台出道后修改的输入文摘. 引出的一般是`StudioSession.TRANSITIONS`:一个表,一个`_sync()`,没有散发的布尔.

### 产出

每次运行的产出都是节点. 每一个输出都来自存储的字节, `viz/robust/analysis.py`已经这样做了.

| 产出 | 有源文物 | 部件被重用 |
|---|---|---|
| 趋同 | `trace.json` | `ConvergenceChart` |
| 迭代数 | `trace.json` | `_build_run_column`的迭代表 |
| 验证报告 | 密封跑道加护卫 | `_render_report`, `views.report_html` |
| 违反政策行为 | `trace.json` | `_render_status` |
| 分发、帕雷托、最坏病例、敏感性 | `validation.json`, `robust/` | `_HistogramChart`, `_CdfChart`, `_ParetoChart`, `data_table` |
| 统计审计 | `statistical-verification-1.0` | 新 `data_table` 视图 |
| 重播 | 重放结果 | 台阶滑块和 EQUAL或 DIVERGED徽章 |
| 日志 | 工作进展 | 新底端对接 |

### 项目文件

工程文件夹将一切联系起来 。 现有运行的文件夹在 `runs/` 下, 不变:

```text
my-project/
  project.json             orbitopt.project/1 (new, small)
  problem.json             optimization-problem-1.1
  prompt.txt               optional
  compile.cassette.jsonl   optional
  uncertainty.json         optional, the uncertainty section only
  runs/
    20261201T101500Z-agent/     orbitopt.studio.experiment/1 (studio.json, run/)
    20261201T102210Z-robust/    orbitopt.studio.robust/1 (robust.json, deterministic/, robust/, validation.json)
```

`src/orbitopt/schemas/optimization-project-1.0.json`最小图:

```json
{
	"format": "orbitopt.project/1",
	"name": "Convex QP",
	"problem": {"path": "problem.json", "digest": "sha256:..."},
	"statement": {"path": "prompt.txt", "cassette": "compile.cassette.jsonl"},
	"uncertainty": {"path": "uncertainty.json"},
	"connection": {"kind": "mock", "model": null},
	"solver": {"mode": "agent", "planner": "rule", "allowed": ["scipy.slsqp", "scipy.lbfgsb"], "seed": 0},
	"limits": {"max_iterations": 20, "max_evaluations": null, "max_wall_s": 600, "max_tokens": 200000},
	"sequence": [
		{"kind": "compile", "enabled": true},
		{"kind": "confirm", "enabled": true},
		{"kind": "solve.agent", "enabled": true},
		{"kind": "verify.guard", "enabled": true}
	],
	"runs": [
		{"dir": "runs/20261201T101500Z-agent", "format": "orbitopt.studio.experiment/1",
		 "manifest_digest": "sha256:...", "problem_digest": "sha256:...", "verdict": "verified"}
	]
}
```

规则:

- `project.json`持有参考文献和设置,从未出现结果. 结果保留在运行的文件夹中, 而其中
  已装入器已读取。
- `runs[].manifest_digest`取代了今天的QSettings文摘店(G2. 复制到另一个工程
  机器重放 有着同样的期望。
- 对一个项目的定義重放是用自己的回放器对每个列出的运行进行重放,并对照
  `manifest_digest`. 缺少的文摘写作"`unverified`",而不是"`EQUAL`".
- `connection`只指一种和模型. 密钥保留在 `LLM_API_KEY`, 如 `backend.py` 的文档 。
- `problem.digest`让应用程序在运行后问题发生变化时每跑`stale`标记.

打开的项目是一个文件夹 。 该应用程序在QSettings 中记得最近的项目文件夹. 一个从未选择文件夹的用户在一个无标题的工程中工作(位置在Q3).

## 3. 窗口布局

### 区域

优化工作空间重用 `MissionControlWindow` 的三个插槽,而不是隐藏它们:

- **左侧槽** (`left_stack`):项目树. 区划为:**资源**,**顺序**,**运行**和.
  **图书馆**. 每个节点都有一个状态标记:完成,警告,失败,不运行.
- **中间** (`center_stack`):所选节点的编辑器,上方为**舞台条**. 条子
  将序列显示为芯片,例如 `Compile > Confirm > Solve > Verify` 。 单击芯片选择
  舞台的节点。
- **底层码头**:输出码头取代`chart_panel`而优化开通. 它的页面是**日志**,
  **趋同**和**验证**. 它跟着跑而不偷中心。
- **右侧槽** (`right_stack`):倒塌于优化. 编辑器已经显示节点的属性 。
- **标题栏**:面包屑(`OPTIMIZE > CONVEX QP > PROBLEM`),**验证芯片**,和一.
  初级行动。

验证芯片为全球状态. 它读取最新消息的判决和四个状况,例如`VERIFIED 4/4`,`UNVERIFIED BEST 3/4 (optimality not certified)`或`NOT RUN`. 当问题消化不匹配时 它就会变成琥珀 点击它打开运行的 验证 报告节点 。

主要行动遵循单主按钮规则(`ui_kit.mark_next_step`. 它的标签名称是:**编译**,**确认和解决**,**解决**,**重播**. 运行执行序列直到下一个人门. 其他一切(New, Open, Export, Cances)是普通按钮或调色板命令.

### 其他工作空间去的地方

工作空间栏保持**特派团**,**运行**,**车辆**和**比较**不变(G9.). **优化**成为了项目工作空间. **强壮**出栏:其页面成为了不确定编辑器和`solve.robust-pair`舞台. `Ctrl+1`至`Ctrl+5`保持它们的秩序,`Ctrl+6`以所选择的不确定节点打开了优化,因此肌肉记忆仍然落在了旧页附近.

### 设置和提供者

连接是一个应用程序设置,而不是优化设置(G6. ). `OptimizationSettings`会移动到一个**首选项**对话框(menu **Mission Control > 设置**,`Ctrl+,`.),并有一个**连接**的页面. 工程树显示一个**连接**节点,显示活性类型和模型并打开该页. 强力阶段显示"没有模型需要"在同一节点上. QSettings 密钥 `optimize/connection` 保留了它的值,所以没有用户丢失一个已保存的连接.

### 键盘和调色板

| 键 | 行动 |
|---|---|
| `Ctrl+Return` | 首要行动(跑到下个大门). `F5`为同名异名. |
| `Ctrl+.` | 取消运行舞台 。 |
| `Ctrl+N`, `Ctrl+O`, `Ctrl+S` | 新建,打开并保存项目(仅在优化打开时). |
| `Ctrl+K` | 调色板。 新的种类:**节点**(任何树节点的名称),**阶段**,**运行**,**示例**. |
| `Ctrl+,` | 首选项,包括连接。 |
| `Ctrl+J` | 显示或隐藏输出端口 。 |

`Ctrl+R` 仍"用已编辑的代码重新装入任务". 调色板条目 *优化设置*变为 *连接*.

### 线框 A: 空工程

```text
+------------------------------------------------------------------------------------------------------+
| ORBITOPT  Missions  Runs  Vehicles  Compare  [Optimize]                                  Ctrl+K  [<][>]|
+-------------------------+----------------------------------------------------------------------------+
| UNTITLED PROJECT        | OPTIMIZE > UNTITLED                              [ NOT RUN ]   [Compile] off |
|                         +----------------------------------------------------------------------------+
| RESOURCES               |   Compile  >  Confirm  >  Solve  >  Verify                                 |
|   o Statement      empty+----------------------------------------------------------------------------+
|   o Problem        empty|                                                                            |
|   + Add uncertainty     |   Start a project                                                          |
|   o Solver setup  agent |                                                                            |
|   o Connection     mock |   [ Example: Convex QP, bounded (verifies)      ]  runs offline            |
| SEQUENCE                |   [ Example: Missing parameter (asks first)     ]  runs offline            |
|   o Compile             |   [ Example: Two suppliers, uncertain prices    ]  robust pair, offline    |
|   o Confirm             |                                                                            |
|   o Solve (agent)       |   or  Describe your problem  |  Write by hand  |  Open project...          |
|   o Verify              |                                                                            |
| RUNS                    |                                                                            |
|   (none)                |                                                                            |
| LIBRARY                 +----------------------------------------------------------------------------+
|   Science studies (4)   | LOG | Convergence | Verification                                         [v] |
|                         | Connection: Offline mock. Planner: rule-based. No model is called.         |
+-------------------------+----------------------------------------------------------------------------+
```

### B线:问题编译,等待确认

```text
+------------------------------------------------------------------------------------------------------+
| ORBITOPT  Missions  Runs  Vehicles  Compare  [Optimize]                                  Ctrl+K  [<][>]|
+-------------------------+----------------------------------------------------------------------------+
| CONVEX QP               | OPTIMIZE > CONVEX QP > PROBLEM                  [ NOT RUN ]  ( Confirm and  |
|                         |                                                                  solve )   |
| RESOURCES               +----------------------------------------------------------------------------+
|   * Statement    1 round|   Compile [done]  >  ( Confirm )  >  Solve  >  Verify                       |
| > * Problem   valid 3a9f|----------------------------------------------------------------------------+
|   + Add uncertainty     |  minimise   x^2 + y^2                                                      |
|   o Solver setup  agent |  subject to sum:  x + y >= 1              [user, locked]                   |
|   o Connection     mock |             0 <= x <= 10, 0 <= y <= 10                                     |
| SEQUENCE                |  class: convex QP   digest 3a9f...c21   reference: 0.5 at x = y = 0.5      |
|   * Compile        done |                                                                            |
|   ! Confirm      needed |  Variables | Parameters | Objectives | Constraints     (section editor)    |
|   o Solve (agent)       |  name   kind        lower   upper   origin                                 |
|   o Verify              |  x      continuous  0       10      user                                   |
| RUNS                    |  y      continuous  0       10      user                                   |
|   (none)                |  [+ Add]  [- Remove selected]       Validator: no errors                   |
|                         +----------------------------------------------------------------------------+
|                         | LOG | Convergence | Verification                                         [v] |
|                         | 10:15:02 compile: COMPILED after 1 round (offline mock)                    |
+-------------------------+----------------------------------------------------------------------------+
```

### 线帧 C: 用 验证 完成运行

```text
+------------------------------------------------------------------------------------------------------+
| ORBITOPT  Missions  Runs  Vehicles  Compare  [Optimize]                                  Ctrl+K  [<][>]|
+-------------------------+----------------------------------------------------------------------------+
| CONVEX QP               | OPTIMIZE > CONVEX QP > RUN 10:15 > VERIFICATION     [ VERIFIED 4/4 ] (Replay)|
|                         +----------------------------------------------------------------------------+
| RESOURCES               |   Compile [done] > Confirm [done] > Solve [done] > Verify [done]           |
|   * Statement           +----------------------------------------------------------------------------+
|   * Problem   valid 3a9f|  Verdict: VERIFIED          source: final verification                     |
|   o Solver setup  agent |                                                                            |
|   o Connection     mock |  solver_converged          passed   SLSQP reported success                 |
| SEQUENCE                |  constraints_satisfied     passed   max violation 0                        |
|   * all stages     done |  independently_verified    passed   alternate solver agrees                |
| RUNS                    |  optimality_certified      passed   KKT certificate                        |
| v * 10:15  agent   VER  |                                                                            |
|     Convergence         |  Policy violations: none        Budget: 2 of 20 iterations, 41 evaluations |
|     Iterations          |  [ Export report... ]                                                      |
|   > Verification        |                                                                            |
|     Replay              +----------------------------------------------------------------------------+
|                         | Log | CONVERGENCE | Verification                                         [v] |
|                         |  obj |*                                                                    |
|                         |      | `*---*======== verified best 0.5                                    |
|                         |      +---------------------------------- evaluations                       |
+-------------------------+----------------------------------------------------------------------------+
```

电线框中的数字是说明性的,取自`viz/optimize/backend.py`被捆绑的`halfplane`的例子. 哪个解析器和哪个证书在真正的运行中通过是这里的未检查. 在线框A中,主作风格坐落在例子上,因为Compile还没有声明. 树中的标记: `*`已完成, `!`需要用户, `o`未运行, `x`已失败. 真部件使用 `StatusBadge` 颜色,而非字符 。

### First run in at most five clicks

假设应用程序在任何工作空间上打开, 并且没有设置 `LLM_*` 变量 。

1. Click **Optimize** in the workspace bar. Wireframe A shows.
2. 点击 **示例: Convex QP , 定界( 验证)**. 声明和脚本模拟答复装入.
   主要行动为**编译**.
3. 点击 **编译**. 问题编译为下行并打开为数学. B线框显示,和主
   动作为 **确认和解决**.
4. 点击 **确认和解决**. 问题被冻结,代理解决了,而后由警卫评分.
   C线框在标题栏中以`VERIFIED 4/4`显示.

这是四下。 第五次点击,**重播**,证明运行复制没有模型呼叫. 强力的例子有相同的四下:步骤2也增加了`solve.robust-pair`中的不确定资源和互换.

## 4. 测绘和迁移

### 从今天的页面到节点和面板

| 现在 | 成为 |
|---|---|
| **优化**和**强壮**工作空间栏 | 一个**优化**条目. 强壮出栏. |
| 优化 **实验** 标签,左栏(例,即时,问题) | **声明**编辑. 实例移动到空项目页面 |
| 优化中心列( 磁卡、 区表、 确认) | **问题**编辑. 确认移动到主动作和**确认**阶段 |
| 优化右列、 运行、 取消、 重放 | 初级动作, `Ctrl+.`, **重播**输出节点 |
| 优化右栏、仪表、曲线、迭代、报告 | 运行输出节点和下端对接点 |
| 优化 **打开运行...**, **新设** | **打开工程...** (接受裸跑文件夹并包装), **新项目** |
| 优化连接条上的 **设置...** 对话框 | **首选项 > 连接**和**连接**节点 |
| 优化 **科学** 标签 | **图书馆 > 科学研究** (只读) |
| 强力左栏(问题,不确定参数,风险,高级) | **不确定性**编辑器和**解决方案设置**编辑器 |
| 强力**运行对** | 与 `solve.robust-pair` 一起进行主动作 |
| 强大的历史列表, 重新装入, 导入, 导出 | **运行** 树段. 在调色板和上下文菜单中导入和导出 |
| 稳健的分布,帕雷托,最坏的病例,敏感度,验证标签 | 强跑下的输出节点 |
| 强力**实验文件夹** | 项目文件夹 |
| *(none)* `Policy`, CLI-only limits and `adaptive` planner | **解决方案设置**和**限制和政策**编辑器. |
| *(none)* `verify_solution` | `verify.statistical`阶段 |

### 重新使用最近 UI的工作

- `ui_kit.ElidedLabel`为树标签和面包屑,`data_table`和`fill_table`为每次输出.
  表格中,`StatusBadge`表示树印和验证芯片,`mark_next_step`表示一个初级
  行动。
- `theme.WORKSPACE_QSS`作为每个编辑器的样式表. 没有编辑器得到自己的调色板.
- `OptimizationSettings`不变,在新首选项对话框中托管.
- The `_sync()` pattern of `RobustWorkspace._sync`: every enabled and empty state derived from a few facts
  在一个方法。 工作台有一个`_sync()`,读取了模型的项目和舞台状态.
- `StudioSession`及其`TRANSITIONS`表保留声明,问题和代理解决的介绍者.
  工作台驱动它而不是三个柱子。
- `viz/robust/studio.py`,`config.py`和`analysis.py`是自由的,除了M0外,保持原样.
- The `_JobWorker` and `_Worker` QThread pattern for every stage job.

### 阶段

Each stage is one PR. Each leaves the app working and runs its tests with `QT_QPA_PLATFORM=offscreen` in the
`orbitopt-py312` environment. Sizes are estimates (guess), counted as changed lines including tests.

| 阶段 | 变动 | 检查 | 大小 |
|---|---|---|---|
| **M0. Subtract** | `config.solver_choice`经`SolverRegistry.compatible(UncertainProblem)`并去掉`RISK_CRITERIA`(G7. 将 `OptimizationSettings` 移动到由 `Ctrl+,` 和调色板 (G6 )所打开的 `PreferencesDialog` (`viz/preferences.py` ). | A new test runs a CVaR wrapper through `solver_choice` and gets `orbitopt.risk`. The settings test (`test_settings_open_from_the_connection_strip_not_a_tab`) opens Preferences from the palette. | S, ~ 200行, 0.5日 |
| **M1. Project model** | Qt-free `viz/workbench/project.py`:`Project`负载,保存,添加跑道,标记 stale. Schema `optimization-project-1.0.json`. `wrap_run(dir)`将一个裸露的工作室. experiment/1或工作室. robust/1文件夹变成一个项目. | 单元测试:进行回程测试,进行计划验证,在消化变换上进行分解,包装两种运行格式. 没有Qt. | M,~450线,1日 |
| **M2. Stage registry** | Qt-free `viz/workbench/sequence.py`:`STAGES`表,序列验证器,每个阶段的状态衍生,工作工厂称为`backend`和`studio`. | 单位测试在捆绑的示例和强实例上运行默认序列,就像`test_e14_09_studio.py`所做的那样. | M, ~ 500行, 1.5日 |
| **M3. Shell** | `viz/workbench/page.py`:`WorkbenchPage` 有树于`left_stack`,编辑堆栈,舞台条,输出码头,标题栏芯片和主动作. 编辑器是今天的专栏建设者,从`OptimizationWorkspace`移入`viz/workbench/editors.py`. 实验制表符在同一 PR被删除. | 外屏:线框A、B和C 五击路径通过模拟到达了`VERIFIED`. `test_e14_09_studio_widgets.py`的每一个实验测试都是被移植,而不是跳过. | L,~1200行,3行日 |
| **M4. Robust as a variant** | Uncertainty editor and robust outputs from `RobustWorkspace` move into `editors.py`. `solve.robust-pair` becomes live. The Robust bar entry is deleted and `Ctrl+6` remaps. `robust/root` folders open as projects. | `test_e16_09_robust_studio_workspace.py`港开工务站. 假证(`test_e16_09_robust_false_pass.py`)不变. | L,~900行,2行日 |
| **M5. Solver setup and limits** | `SolverCapability.options`,"极限与政策"表,`adaptive`规划者选择,`solve.direct`. | 外屏:排除唯一兼容的解析器的`allowed`列表在解析前拒绝,有登记处的理由. | M, ~ 500行, 1.5日 |
| **M6. Library and statistical audit** | 科学标签变成**图书馆 > 科学研究**. `verify.statistical`相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相接相相接相接相接相接相接相接相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相 | `test_e15_09_science_workspace.py` ported. A statistical audit of the robust example writes a schema-valid `statistical-verification-1.0`. | M, ~ 450行, 1.5日 |
| **M7. History** | **运行**部分读作`ExperimentDB`,用于跨项目查询和比较. | 外屏:两个有记录的运行 一个问题出现 与他们的判决和比较视图。 | M,~400线,1日 |

M3 and M4 are large because they move code: most of their diff is moved lines. If M3 is too big to review,
split it into M3a (the shell beside the old tab, behind the palette command *Open project workspace*) and
M3b (delete the tab), and ship both in one release. Each PR runs its targeted tests locally. Full-suite runs
go to the remote build host.

## 5. 风险和未决问题

### 风险

- **Layout churn for current users.** People who know the Robust page lose its bar entry. Mitigation: the
  `Ctrl+6`再映射,调色板条目*强壮*,和空项目页面上有力的例子.
- **Moved code hides behaviour changes.** M3 and M4 move widgets between classes. Mitigation: port the
  已有部件测试, 然后移动代码, 所以每次测试都是红色的, 而它的部件是中移动 。
- **The project file drifts from the runs.** A user can edit `problem.json` by hand. Mitigation: digests in
  `project.json`,和`stale`从负载得到,从未被存储.
- **The bottom dock competes with the 3D charts.** `chart_panel` belongs to the scene workspaces. The dock
  必须与工作空间互换,就像中心堆栈今天所做的那样。 直到M3运行前不确定.

### 未决问题

每个问题都有这个设计假设的默认值.

- **Q1. Is a project a folder or a single file?**
  默认: 带有 `project.json` 的文件夹, 因为运行格式已经是文件夹并保持不变 。
- **Q2. Does Robust keep a workspace bar entry?**
  默认:编号:`Ctrl+6`和调色板条目:*强壮* 在不确定节点上打开优化.
- **Q3. Where do untitled projects live?**
  默认:`$ORBITOPT_OPTIMIZATION_RUNS/untitled-<stamp>`,再作`~/orbitopt/projects/untitled-<stamp>`.
  这取代了今天的`./runs/optimization`,它取决于当前目录. 旧文件夹尚存
  打开通过 **打开工程...**.
- **Q4. Should a surrogate become a resource now?**
  默认:没有. 科学堆在`SimulationModel`,而不是IR. 重访 IR `ToolCall`能时
  给一个装配的代孕
- **Q5. Should missions feed the project (a mission parameter as an IR variable)?**
  默认:不在本计划中(G9. 轨迹优化器使用自有的pygmo堆. 桥梁需要自己来
  设计。
- **Q6. Should the CLI gain `orbitopt project run|replay` and `orbitopt robust`?**
  默认:是的,在M2后. 舞台注册为Qt-免费,因此运行一个项目的CLI是薄薄的包装. 这个
  也为G5的坚固一对关闭了GUI-.
