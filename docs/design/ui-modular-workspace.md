# Modular optimization workspace (design)

- **Status:** M0 to M4 are built, and the statistical audit of M6. The Robust page is gone: an uncertainty turns
  the sequence of a project into the robust pair, and the palette entry *Robust* opens its editor. Since M3 the
  whole app follows the same model: the Research page has the tree of resources, missions and output, and Runs,
  Vehicles and Compare left the workspace bar. The text below is the original proposal.
- **Base:** `e16-robust-false-pass` at `da2f4a5`.
- **Scope:** the Optimize and Robust workspaces of Mission Control and the optimization stack behind them
  (`orbitopt.optimization`, `orbitopt.agent`, `orbitopt.science`). Missions, Runs, Vehicles and Compare keep
  their current pages.

## Goal and recommendation

Goal: replace the tab-per-feature optimization UI with one modular workspace in the spirit of NASA GMAT.
A user builds a **project** from resources, runs an ordered **sequence** of stages over them, and reads the
**outputs**. Every node is saved, replayable and graded by the same guard.

Recommendation:

1. Merge the **Optimize** and **Robust** workspaces, and the **Science** tab, into one **Optimize** workspace
   built on a project tree. Robust and statistical checks become stage variants, not pages.
2. Add one new document, `project.json` (format `orbitopt.project/1`), that points at the artifacts the code
   already writes. Add no new run format.
3. Use the window's existing left panel for the project tree and add a bottom output dock. Do not nest
   another three-column page inside the centre.
4. Ship it in eight small stages (M0 to M7). Each stage runs offscreen and leaves the app usable.

The first stage, M0, is a subtraction. It fixes the Robust page's hard-coded solver routing and moves the
provider settings out of the Optimize page. Both changes are worth doing even without this design.

## 1. Today's logic map

### Pipeline as it exists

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

### Stages, contracts and pages

| Stage | Data contract in | Artifact out | Producer | Consumer | UI today |
|---|---|---|---|---|---|
| Compile | prompt text, provider | `OptimizationProblem` draft, `compile.cassette.jsonl` | `compile_problem` (`agent/compiler/compiler.py`) | Edit | Optimize > Experiment, left column |
| Edit and confirm | IR draft | confirmed digest, edit list in `studio.json` | `StudioSession` (`viz/optimize/session.py`) | Solve | Optimize > Experiment, centre column |
| Solve (agent) | `OptimizationProblem`, `Limits`, `Policy`, planner | `run/` (`orbitopt.agent.run/1`) | `runtime.solve` (`agent/runtime/loop.py:173`) | Verify, Replay, ExperimentDB | Optimize > Experiment, right column |
| Wrap uncertainty | problem doc, robust spec | `UncertainProblem` | `config.wrapped_document` (`viz/robust/config.py:140`) | Robust solve | Robust, left column |
| Solve (robust pair) | `UncertainProblem` | `orbitopt.studio.robust/1` folder | `studio.run_experiment` (`viz/robust/studio.py:50`) | Robust panels | Robust, left column Run |
| Verify | result, evidence | `VerificationReport` (four statuses, verdict) | `verify_result` (`optimization/verification/guard.py:50`) | badges, report export | Optimize right column, Robust Verification tab |
| Statistical audit | `UncertainProblem`, solution | `statistical-verification-1.0` | `verify_solution` (`optimization/statistical_verification.py:654`) | none | none |
| Replay | experiment folder | EQUAL or DIVERGED per stage | `backend.replay_work`, `studio.replay_experiment` | badges | Optimize Replay, Robust Replay |
| Remember | run folder | `agent-experiment-1.0` record | `record_run` (`agent/experiments`) | query, compare, resume | none |
| Science replay | `docs/benchmarks/e15_03_surrogate_registry.json` | replay digest | `viz/optimize/science.py:replay` | Science tab | Optimize > Science |

### Gaps found in the code

- **G1. One problem, two homes.** The Optimize page compiles a deterministic problem. The Robust page loads a
  problem from a JSON file (`RobustWorkspace._load_problem`). Nothing hands a confirmed problem from one to the
  other. `viz/optimize/` never mentions robust.
- **G2. Three storage roots.** Optimize saves to `$ORBITOPT_OPTIMIZATION_RUNS` or `./runs/optimization`
  (relative to the current directory, `backend.default_root`). Robust saves to the QSettings key `robust/root`
  or `~/orbitopt/robust-experiments`. `ExperimentDB` has no UI root. Optimize keeps manifest digests in
  QSettings, outside the run folder.
- **G3. Four run layouts and three replay paths.** `orbitopt.optimization.run/2`, `orbitopt.agent.run/1`,
  `orbitopt.studio.experiment/1` and `orbitopt.studio.robust/1` each wrap a sealed run. None of the four has
  a JSON schema in `src/orbitopt/schemas/`.
- **G4. Science is a viewer, not a stage.** The Science tab replays a committed benchmark report. It works only
  from a repository checkout and never touches the user's problem. It is a tab under Optimize only because it
  needed a home.
- **G5. Features reachable only outside the GUI.**
  - From the CLI only: the `adaptive` planner and the budget overrides of `orbitopt agent solve`
    (`--max-iterations`, `--max-evaluations`, `--max-seconds`, `--max-tokens`).
  - From Python only: `Policy` (allowed solvers), `ExperimentDB` query, compare and resume,
    `verify_solution`, the DRO radius tools, and every science campaign.
  - From the GUI only: the robust pair. There is no `orbitopt robust` command.
- **G6. Settings are coupled to one page.** The provider lives in `LLM_*` variables and in the QSettings key
  `optimize/connection`. The Settings dialog belongs to `OptimizationWorkspace`, so the palette entry
  *Optimize settings* must open the Optimize page first (`app.py:_palette_optimize_settings`). The Robust page
  needs no provider but cannot say so.
- **G7. Robust solver routing is hard-coded.** `config.solver_choice` (`viz/robust/config.py:155`) returns
  `"dro"`, but the registered id is `orbitopt.dro` (`optimization/dro.py:76`). It sends `cvar` and `chance` to
  `orbitopt.saa`, which rejects them (`solvers/saa.py:404`), while `orbitopt.risk` exists. The "waiting:
  E16-05" labels in `RISK_CRITERIA` are stale. The registry already answers this question:
  `SolverRegistry.compatible(UncertainProblem)`. Effect on a real DRO run is inferred, not run.
- **G8. Tabs three deep.** The workspace bar picks Optimize, Optimize has Experiment and Science tabs, and the
  IR editor has one tab per section. Optimize and Robust hide the window's sidebar and right panel and build
  their own columns inside the centre (`app.py:_show_optimize`, `_show_robust`).
- **G9. Missions do not reach the IR.** No module in `mission/`, `rendezvous/`, `relative/` or `flightlab/`
  imports `orbitopt.optimization`. A mission parameter is never an IR variable. The modular project covers
  optimization only. Missions stay their own workspace.

## 2. The modular model

### What we take from GMAT and what we leave

GMAT's main window has a **Resources** tree (spacecraft, propagators, solvers, subscribers), a **Mission**
tree (the ordered command sequence, with `Target` and `Optimize` blocks that nest `Vary` and `Achieve`), and
an **Output** tree (reports and plots). Double-clicking a node opens its editor. One toolbar Run executes the
sequence, and a message window logs progress.
Source: the GMAT User Guide, "Tour of GMAT" (R2018a).

We take three ideas:

- **Objects are separate from the order they run in.** A problem, an uncertainty model and a solver setup are
  resources. The sequence references them.
- **One tree, one editor.** Selecting a node opens one editor in the centre.
- **One Run.** The run executes the sequence and writes outputs that appear as nodes.

We leave three ideas:

- **No user-built control flow.** GMAT users nest `Vary` and `Achieve` by hand. In OrbitOpt the runtime owns
  the loop, and the planner proposes inside limits the user sets. The sequence is a short, linear list of
  stages.
- **No second script language.** GMAT syncs a script and the GUI both ways. Here `project.json` and the
  artifacts it names are the script. Editors write them directly. (Since then the Script node shows the
  resources as one YAML text and applies changes to it. Its fields are those of the two IRs, so there is still no
  second language; see [the guide](../agent/studio.md#the-project-as-a-script).)
- **No floating windows.** Outputs open in the centre or in the bottom dock.

### Resources

Each resource is one node in the tree. Its data lives in one file of the project folder or in one key of
`project.json`. A resource never holds a credential.

| Resource | File and contract | Editor reused from | Notes |
|---|---|---|---|
| Problem | `problem.json`, `optimization-problem-1.1` | `OptimizationWorkspace._build_ir_column` (math card, section tables, digest) | Exactly one per project. |
| Statement | `prompt.txt` plus `compile.cassette.jsonl` | `_build_problem_column` (examples, prompt, questions) | Optional. Absent for a hand-written problem. |
| Uncertainty | `uncertainty.json`, the `uncertainty` section of `uncertain-optimization-problem-1.0` | `RobustWorkspace._build_config` (parameter table, law, criterion, alpha) | Optional. Its presence turns on the robust variants. |
| Solver setup | `project.json#/solver` | new form driven by `SolverCapability.options` (`solvers/base.py:98`) | Mode (`agent`, `direct`, `robust-pair`), planner, solver ids allowed, seed. |
| Limits and policy | `project.json#/limits`, `#/policy` | new form | `agent.runtime.Limits` and `Policy` fields. Closes the CLI-only gap in G5. |
| Tools | read-only list from `ToolRegistry` | new read-only table | Shows which `ToolCall` ids the problem uses. |
| Connection | `project.json#/connection`: kind and model last used | the existing `OptimizationSettings` widget, moved | The live connection is global, in app preferences. See section 3. |

Surrogates are **not** a resource in the first version. The science stack works on `SimulationModel`
(`scientific-model-1.0`), not on an IR problem, so there is nothing yet to attach a surrogate to. The
committed science studies move to a read-only **Library** section of the tree (see M6). Open question Q4
covers a later link.

### Sequence

The sequence is an ordered list of stages. Each stage has a kind from one registry, `STAGES`, so a new variant
is a table row and not a new page:

| Stage kind | Needs | Writes | Gate | Job wraps |
|---|---|---|---|---|
| `compile` | Statement, Connection | Problem draft, cassette | none | `backend.compile_work` |
| `confirm` | valid Problem | frozen digest | **human**: the run stops here until the user confirms | `StudioSession.confirm` |
| `solve.agent` | confirmed Problem, Solver setup, Limits | `runs/<id>/run/` | none | `backend.run_work` |
| `solve.direct` | confirmed Problem, one solver id | sealed run/2 | none | `SolverRegistry.solve_with` plus `seal_run` (new, small) |
| `solve.robust-pair` | confirmed Problem, Uncertainty | `runs/<id>/` studio.robust/1 | none | `studio.run_experiment` |
| `verify.guard` | a solve output | `VerificationReport` view | none | `verify_run`, `verify_robust_artifact` |
| `verify.statistical` | robust output | `statistical-verification-1.0` | none | `verify_solution` (no UI today) |
| `replay` | any finished run | EQUAL or DIVERGED per part | none | `backend.replay_work`, `studio.replay_experiment` |

A new project gets the default sequence `compile > confirm > solve.agent > verify.guard`. Adding an
Uncertainty resource offers to swap `solve.agent` for `solve.robust-pair` and to append `verify.statistical`.
The user can disable a stage, but cannot reorder stages into an illegal order. `STAGES` declares what each
kind needs, and the sequence validator rejects a stage whose inputs no earlier stage or resource provides.

`verify.guard` stays a separate node even though `runtime.solve` already grades inside `verify_best`. The node
re-grades from bytes on load, as the Robust page already does. That keeps the global status honest for an
imported run.

State per stage is `idle`, `ready`, `running`, `done`, `failed`, `stale`. `stale` means an input digest
changed after the stage ran. The derivation generalises `StudioSession.TRANSITIONS`: one table, one
`_sync()`, no scattered booleans.

### Outputs

Outputs are nodes under each run. Every output renders from stored bytes, as `viz/robust/analysis.py`
already does.

| Output | Source artifact | Widget reused |
|---|---|---|
| Convergence | `trace.json` | `ConvergenceChart` |
| Iterations | `trace.json` | iteration table in `_build_run_column` |
| Verification report | sealed run plus guard | `_render_report`, `views.report_html` |
| Policy violations | `trace.json` | `_render_status` |
| Distributions, Pareto, Worst cases, Sensitivity | `validation.json`, `robust/` | `_HistogramChart`, `_CdfChart`, `_ParetoChart`, `data_table` |
| Statistical audit | `statistical-verification-1.0` | new `data_table` view |
| Replay | replay result | step slider and EQUAL or DIVERGED badge |
| Log | job progress | new bottom dock |

### The project document

The project folder ties everything together. Existing run folders go under `runs/` unchanged:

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

Minimal schema sketch for `src/orbitopt/schemas/optimization-project-1.0.json`:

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

Rules:

- `project.json` holds references and settings, never results. Results stay in the run folders, which the
  existing loaders read.
- `runs[].manifest_digest` replaces the QSettings digest store of today (G2). A project copied to another
  machine replays with the same expectation.
- Deterministic replay of a project is a replay of each listed run with its own replayer, checked against
  `manifest_digest`. A missing digest reads as `unverified`, not as `EQUAL`.
- `connection` names a kind and a model only. The key stays in `LLM_API_KEY`, as `backend.py` documents.
- `problem.digest` lets the app mark every run `stale` when the problem changes after the run.

An open project is a folder. The app remembers recent project folders in QSettings. A user who never picks a
folder works in an untitled project (location in Q3).

## 3. Window layout

### Regions

The Optimize workspace reuses `MissionControlWindow`'s three slots instead of hiding them:

- **Left slot** (`left_stack`): the project tree. Sections are **Resources**, **Sequence**, **Runs** and
  **Library**. Each node carries a status mark: done, warning, failed, not run.
- **Centre** (`center_stack`): the editor of the selected node, with the **stage strip** above it. The strip
  shows the sequence as chips, for example `Compile > Confirm > Solve > Verify`. Clicking a chip selects that
  stage's node.
- **Bottom dock**: the output dock replaces `chart_panel` while Optimize is open. Its pages are **Log**,
  **Convergence** and **Verification**. It follows the run without stealing the centre.
- **Right slot** (`right_stack`): collapsed in Optimize. The editor already shows the node's properties.
- **Title bar**: breadcrumb (`OPTIMIZE > CONVEX QP > PROBLEM`), the **verification chip**, and the one
  primary action.

The verification chip is the global status. It reads the latest run's verdict and the four statuses, for
example `VERIFIED 4/4`, `UNVERIFIED BEST 3/4 (optimality not certified)` or `NOT RUN`. It turns amber when the
problem digest no longer matches the run's. Clicking it opens that run's Verification report node.

The primary action follows the single-primary-button rule (`ui_kit.mark_next_step`). Its label names what
it will do next: **Compile**, **Confirm and solve**, **Solve**, **Replay**. Run executes the sequence up to
the next human gate. Everything else (New, Open, Export, Cancel) is a plain button or a palette command.

### Where the other workspaces go

The workspace bar keeps **Missions**, **Runs**, **Vehicles** and **Compare** unchanged (G9). **Optimize**
becomes the project workspace. **Robust** leaves the bar: its page becomes the Uncertainty editor and the
`solve.robust-pair` stage. `Ctrl+1` to `Ctrl+5` keep their order, and `Ctrl+6` opens Optimize with an
Uncertainty node selected, so muscle memory still lands near the old page.

### Settings and providers

The connection is an app setting, not an Optimize setting (G6). `OptimizationSettings` moves into a
**Preferences** dialog (menu **Mission Control > Settings**, `Ctrl+,`) with a **Connections** page. The
project tree shows a **Connection** node that displays the active kind and model and opens that page. The
Robust stages show "no model needed" on the same node. The QSettings key `optimize/connection` keeps its
value, so no user loses a saved connection.

### Keyboard and palette

| Key | Action |
|---|---|
| `Ctrl+Return` | The primary action (run to the next gate). `F5` is an alias. |
| `Ctrl+.` | Cancel the running stage. |
| `Ctrl+N`, `Ctrl+O`, `Ctrl+S` | New, open and save project (only while Optimize is open). |
| `Ctrl+K` | Palette. New kinds: **Node** (any tree node by name), **Stage**, **Run**, **Example**. |
| `Ctrl+,` | Preferences, including Connections. |
| `Ctrl+J` | Show or hide the output dock. |

`Ctrl+R` stays "reload mission with edited code". The palette entry *Optimize settings* becomes *Connections*.

### Wireframe A: empty project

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

### Wireframe B: problem compiled, waiting for confirmation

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

### Wireframe C: finished run with verification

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

The numbers in the wireframes are illustrative, taken from the bundled `halfplane` example in
`viz/optimize/backend.py`. Which solver and which certificate pass in a real run is not checked here.
In wireframe A the primary style sits on the examples, since Compile has no statement yet.
Marks in the tree: `*` done, `!` needs the user, `o` not run, `x` failed. The real widget uses the
`StatusBadge` colours, not characters.

### First run in at most five clicks

Assume the app is open on any workspace and no `LLM_*` variable is set.

1. Click **Optimize** in the workspace bar. Wireframe A shows.
2. Click **Example: Convex QP, bounded (verifies)**. The Statement and the scripted mock replies load.
   The primary action reads **Compile**.
3. Click **Compile**. The problem compiles offline and opens as math. Wireframe B shows, and the primary
   action reads **Confirm and solve**.
4. Click **Confirm and solve**. The problem freezes, the agent solves it, and the guard grades it.
   Wireframe C shows with `VERIFIED 4/4` in the title bar.

That is four clicks. The fifth click, **Replay**, proves the run reproduces with no model call. The robust
example takes the same four clicks: step 2 also adds the Uncertainty resource and swaps in
`solve.robust-pair`.

## 4. Mapping and migration

### From today's pages to nodes and panels

| Today | Becomes |
|---|---|
| Workspace bar **Optimize** and **Robust** | One **Optimize** entry. Robust leaves the bar. |
| Optimize **Experiment** tab, left column (examples, prompt, questions) | **Statement** editor. Examples move to the empty-project page |
| Optimize centre column (math card, section tables, Confirm) | **Problem** editor. Confirm moves to the primary action and the **Confirm** stage |
| Optimize right column, Run, Cancel, Replay | primary action, `Ctrl+.`, **Replay** output node |
| Optimize right column, meters, curve, iterations, report | run output nodes and the bottom dock |
| Optimize **Open run...**, **New** | **Open project...** (accepts a bare run folder and wraps it), **New project** |
| Optimize **Settings...** dialog on the connection strip | **Preferences > Connections** and the **Connection** node |
| Optimize **Science** tab | **Library > Science studies** (read-only) |
| Robust left column (problem, uncertain parameters, risk, advanced) | **Uncertainty** editor and **Solver setup** editor |
| Robust **Run the pair** | primary action with `solve.robust-pair` in the sequence |
| Robust history list, Reload, Import, Export | **Runs** section of the tree. Import and Export in the palette and the run's context menu |
| Robust Distributions, Pareto, Worst cases, Sensitivity, Verification tabs | output nodes under a robust run |
| Robust **Experiment folder** | the project folder |
| *(none)* `Policy`, CLI-only limits and `adaptive` planner | **Solver setup** and **Limits and policy** editors |
| *(none)* `verify_solution` | `verify.statistical` stage |

### Reuse from the recent UI work

- `ui_kit.ElidedLabel` for tree labels and the breadcrumb, `data_table` and `fill_table` for every output
  table, `StatusBadge` for the tree marks and the verification chip, `mark_next_step` for the one primary
  action.
- `theme.WORKSPACE_QSS` as the stylesheet of every editor. No editor gets its own palette.
- `OptimizationSettings` unchanged, hosted in a new Preferences dialog.
- The `_sync()` pattern of `RobustWorkspace._sync`: every enabled and empty state derived from a few facts
  in one method. The workbench has one `_sync()` that reads the project model and the stage states.
- `StudioSession` and its `TRANSITIONS` table stay the presenter for Statement, Problem and the agent solve.
  The workbench drives it instead of three columns.
- `viz/robust/studio.py`, `config.py` and `analysis.py` are Qt-free and stay as they are, apart from M0.
- The `_JobWorker` and `_Worker` QThread pattern for every stage job.

### Stages

Each stage is one PR. Each leaves the app working and runs its tests with `QT_QPA_PLATFORM=offscreen` in the
`orbitopt-py312` environment. Sizes are estimates (guess), counted as changed lines including tests.

| Stage | Change | Check | Size |
|---|---|---|---|
| **M0. Subtract** | Route `config.solver_choice` through `SolverRegistry.compatible(UncertainProblem)` and drop the stale labels in `RISK_CRITERIA` (G7). Move `OptimizationSettings` into a `PreferencesDialog` (`viz/preferences.py`) opened by `Ctrl+,` and the palette (G6). | A new test runs a CVaR wrapper through `solver_choice` and gets `orbitopt.risk`. The settings test (`test_settings_open_from_the_connection_strip_not_a_tab`) opens Preferences from the palette. | S, ~200 lines, 0.5 day |
| **M1. Project model** | Qt-free `viz/workbench/project.py`: `Project` load, save, add run, mark stale. Schema `optimization-project-1.0.json`. `wrap_run(dir)` turns a bare studio.experiment/1 or studio.robust/1 folder into a project. | Unit tests: round trip, schema validation, stale on digest change, wrapping both run formats. No Qt. | M, ~450 lines, 1 day |
| **M2. Stage registry** | Qt-free `viz/workbench/sequence.py`: `STAGES` table, sequence validator, per-stage state derivation, job factories that call `backend` and `studio`. | Unit tests run the default sequence inline on the bundled example and the robust example, as `test_e14_09_studio.py` does. | M, ~500 lines, 1.5 days |
| **M3. Shell** | `viz/workbench/page.py`: `WorkbenchPage` with the tree in `left_stack`, editor stack, stage strip, output dock, title-bar chip and primary action. Editors are today's column builders, moved from `OptimizationWorkspace` into `viz/workbench/editors.py`. The Experiment tab is deleted in the same PR. | Offscreen: wireframes A, B and C render. The five-click path reaches `VERIFIED` with the mock. Every Experiment test in `test_e14_09_studio_widgets.py` is ported, not skipped. | L, ~1200 lines, 3 days |
| **M4. Robust as a variant** | Uncertainty editor and robust outputs from `RobustWorkspace` move into `editors.py`. `solve.robust-pair` becomes live. The Robust bar entry is deleted and `Ctrl+6` remaps. `robust/root` folders open as projects. | Port `test_e16_09_robust_studio_workspace.py` to drive the workbench. The false-pass test (`test_e16_09_robust_false_pass.py`) stays green unchanged. | L, ~900 lines, 2 days |
| **M5. Solver setup and limits** | Solver setup form from `SolverCapability.options`, Limits and Policy form, `adaptive` planner choice, `solve.direct`. | Offscreen: an `allowed` list that excludes the only compatible solver refuses before solving, with the registry's reason. | M, ~500 lines, 1.5 days |
| **M6. Library and statistical audit** | Science tab becomes **Library > Science studies**. `verify.statistical` stage over a robust run. | `test_e15_09_science_workspace.py` ported. A statistical audit of the robust example writes a schema-valid `statistical-verification-1.0`. | M, ~450 lines, 1.5 days |
| **M7. History** | **Runs** section reads `ExperimentDB` for cross-project query and compare. | Offscreen: two recorded runs of one problem appear with their verdicts and a compare view. | M, ~400 lines, 1 day |

M3 and M4 are large because they move code: most of their diff is moved lines. If M3 is too big to review,
split it into M3a (the shell beside the old tab, behind the palette command *Open project workspace*) and
M3b (delete the tab), and ship both in one release. Each PR runs its targeted tests locally. Full-suite runs
go to the remote build host.

## 5. Risks and open questions

### Risks

- **Layout churn for current users.** People who know the Robust page lose its bar entry. Mitigation: the
  `Ctrl+6` remap, the palette entry *Robust*, and the robust example on the empty-project page.
- **Moved code hides behaviour changes.** M3 and M4 move widgets between classes. Mitigation: port the
  existing widget tests first, then move code, so each test is red only while its widget is mid-move.
- **The project file drifts from the runs.** A user can edit `problem.json` by hand. Mitigation: digests in
  `project.json`, and `stale` derived on load, never stored.
- **The bottom dock competes with the 3D charts.** `chart_panel` belongs to the scene workspaces. The dock
  must swap in and out with the workspace, as the centre stack does today. Uncertain until M3 runs.

### Open questions

Each question has the default this design assumes.

- **Q1. Is a project a folder or a single file?**
  Default: a folder with `project.json`, because the run formats are already folders and stay unchanged.
- **Q2. Does Robust keep a workspace bar entry?**
  Default: no. `Ctrl+6` and the palette entry *Robust* open Optimize on the Uncertainty node.
- **Q3. Where do untitled projects live?**
  Default: `$ORBITOPT_OPTIMIZATION_RUNS/untitled-<stamp>`, else `~/orbitopt/projects/untitled-<stamp>`.
  This replaces today's `./runs/optimization`, which depends on the current directory. Old folders still
  open through **Open project...**.
- **Q4. Should a surrogate become a resource now?**
  Default: no. The science stack works on `SimulationModel`, not on the IR. Revisit when an IR `ToolCall` can
  name a fitted surrogate.
- **Q5. Should missions feed the project (a mission parameter as an IR variable)?**
  Default: not in this plan (G9). The trajectory optimizers use their own pygmo stack. A bridge needs its own
  design.
- **Q6. Should the CLI gain `orbitopt project run|replay` and `orbitopt robust`?**
  Default: yes, after M2. The stage registry is Qt-free, so a CLI that runs a project is a thin wrapper. It
  also closes the GUI-only gap for the robust pair in G5.
