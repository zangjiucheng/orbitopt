# Optimize workspace

Mission Control's **Optimize** workspace runs the whole E14 chain in one
window. You describe a problem in words, the [compiler](compiler.md) turns it
into an [IR](../optimization/ir.md) problem, and you check and edit that
problem as math. You then confirm it and run the bounded
[runtime](runtime.md). The workspace shows each iteration, the convergence
curve and the [verification guard](../optimization/verification.md)'s four
statuses one by one. A saved run replays without any model call.

Open it from the **Advanced** menu (**Optimize**, or Ctrl/Cmd+2) or from the
command palette (**Optimize** or **Open project workspace**). The page is a
project workbench. The tree on the left lists the project's resources
(**Statement**, **Problem**), its stages (**Compile**, **Confirm**,
**Solve**, **Verify**), its runs and the **Library**. The centre shows the
editor of the selected node, with the stage strip above it and an output dock
below it (**Log**, **Convergence**, **Verification**). One primary button at
the top right names the next step: **Compile**, **Answer and compile**,
**Confirm and solve** or **Replay**. The chip beside it shows the latest
run's verification.

A first run takes five clicks: **Optimize**, an example on the start page,
**Compile**, **Confirm and solve** (which solves and verifies), and
**Replay**. Choose **Help › Tutorials › Optimize from Plain Language…** for
an interactive walkthrough in the app.

[![The Optimize workspace after a verified run of the bounded convex QP example](../assets/optimization-studio-finished-verified.png)](../assets/optimization-studio-finished-verified.png)

## Install and providers

The workspace runs the solvers, so it needs the agent extras:

```bash
pip install -e '.[agent]'
```

Without them Mission Control still starts. The Optimize page then shows only
the install hint and the missing modules.

Open **Preferences** with Ctrl+, (Cmd+, on macOS), from the command palette
(Ctrl/Cmd+K), or with the gear at the right of the stage strip. Its
**Connection** section selects a provider shared by Optimize and Research.
The solver planner applies only to Optimize. You can also get here from
**Connections…** in Research chat or the method form.
**Offline mock** compiles bundled examples or a JSON replies file loaded with
**Load replies…** in the Statement editor. **Environment (LLM_*)** uses the same
[variables as the CLI](providers.md#configuration-from-the-environment).
Start with `orbitopt --env-file .env app` to load them from a file.

For **Local server**, **OpenAI-compatible** or **DeepSeek**, enter the model
ID and any required API base URL. You can also set a per-request timeout.
Keyed providers read `LLM_API_KEY` at call time. **Apply settings** saves the
connection details and planner locally without saving credentials. Changing the
connection clears the Research conversation and leaves the script and model budgets intact.

The **Rule-based** planner selects solvers without model calls. Choose
**LLM** to use the selected provider for that step too. The stage strip
shows the active model and planner.

[![The Connection section of Preferences with local server fields and the solver planner](../assets/optimization-studio-settings.png)](../assets/optimization-studio-settings.png)

## Replay a science case

From a repository checkout, open **Optimize**, then **Library → Science
studies** in the tree. The selected case
replays automatically. Click **Replay** to run it again. Choose an input and
model to inspect the simulator curve, held-out evaluations, prediction
interval and acquisition scores. The tables show recorded benchmark scores.
Surrogate fits can vary across numerical library builds. If the badge shows
**Record differs**, hover over the digest line to see which values changed.
See [Scientific experimentation](../science/index.md) for the case and
model references.

[![Science replay showing the conduction case, surrogate predictions and acquisition scores](../assets/optimization-studio-science.png)](../assets/optimization-studio-science.png)

## Compile

Pick one of the bundled examples on the start page, or choose **Describe your
problem** and type a statement, then press **Compile**. The Statement editor
shows the outcome with its rounds, tokens and time.

| Outcome | What you see | Next |
|---|---|---|
| Accepted | The problem opens in the editor, with the compiler's assumptions listed. | Check it, edit it, confirm it. |
| Needs clarification | Each question with an answer field. The compiler's draft opens in the editor, and a missing value shows as a red `?` and a validation error. | Answer and compile again, or finish the draft by hand. |
| Unsupported | The category and the explanation. | Rephrase, or write the problem by hand. |
| Rejected: unauthorised change | The authorisation findings. Your problem is kept as it was. | Say the change in your own words, or keep your version. |
| Compile failed, provider error | The errors. | Compile again, or edit by hand. |

[![The clarification state: the compiler asks for the missing unit cost c](../assets/optimization-studio-clarification.png)](../assets/optimization-studio-clarification.png)

An answer is appended to the prompt under `Answers:`, so it becomes the
owner's own words. A later compile can quote it to authorise a change.
**Write by hand** skips the compiler and starts from a one-variable template.

## Edit and confirm

The Problem editor renders the problem as math: objectives, constraints with
their names, bounds, parameters and units. It also shows the problem class
from `classify` and, for a bundled example, the known reference answer. Each
objective and constraint carries its origin, `user` or `compiler`, and a
constraint shows whether it is locked. There is no math library. The
renderer turns the IR expression into rich text (superscripts, `·`, `Σ`), and
it falls back to the expression text when the expression does not parse.

The tabs under it edit variables, parameters, objectives and constraints
cell by cell. Kinds and senses are picked from a list. Every edit runs the IR
validator, `parse_problem`. Its errors are listed with their JSON-pointer
paths, and the offending cell is tinted with the message as its tooltip. The
digest shows only while the problem is valid.

[![An upper bound typed as text: the validator's error and no digest](../assets/optimization-studio-editing-error.png)](../assets/optimization-studio-editing-error.png)

An edit to an objective or a constraint makes the item yours: its origin
becomes `user`, and a constraint becomes locked. The column lists your
changes to protected items, computed with the compiler's own `revision_diff`.
A change to the statement after that marks **Compile** stale, and the primary
button reads **Compile** again. That compile is a revision. It sends your
current problem as the base, and the compiler rejects any change to a locked
item that your text does not authorise. Your version then stays as it was.

**Confirm and solve** freezes the problem, shows its digest and starts the
run. Only a confirmed problem can run, and **Edit** unfreezes it. An edit
after a run marks that run and the chip **stale** until you solve again.

## Run, watch and cancel

The solve runs on a background thread, then the **Verify** stage re-grades
the run from its stored bytes. Select the run, or **Solve** in the tree, to
watch it. The run editor and the dock update after every planner proposal:

- **Meters** show iterations, evaluations and tokens against the run's
  limits. Tokens include the compile's tokens.
- **The convergence curve**, in the dock's **Convergence** tab, plots the objective against cumulative
  evaluations, with the best-so-far line over feasible points only. A filled
  dot is a point the guard found feasible. A red cross is infeasible, a
  hollow circle is a point the guard could not grade, and a diamond is an
  alternate solver's point from the final verification. The best point gets
  a green ring and **verified best** only when the run is verified.
  Otherwise its ring is dashed amber and reads **best, unverified**.
- **The iteration table** lists each proposal: its kind, solver,
  evaluations, objective, the screen's feasibility, the diagnosis and a
  note. A refused proposal is a red `rejected` row.

[![A run in flight: iteration 1 done, the planner thinking about iteration 2](../assets/optimization-studio-running.png)](../assets/optimization-studio-running.png)

**Cancel** (or Ctrl+.) sets the runtime's cooperative cancel flag. The runtime checks it
before each iteration, so the run stops after the step in flight. The run is
saved like any other with status `cancelled`, and its best point so far is
shown as unverified.

[![A cancelled run: two iterations recorded, the best point unverified](../assets/optimization-studio-cancelled.png)](../assets/optimization-studio-cancelled.png)

## The project as a script

The **Script** node shows the whole project as one text: the problem, its uncertainty and
the solver setup. It follows the other editors. You can also change the text itself.

[![The Script editor with a change from the chat that is not applied yet](../assets/optimize-script.png)](../assets/optimize-script.png)

1. Select **Script** in the tree and change the text.
2. The main button becomes **Apply script**. The other editors are locked until you apply
   the text or click **Discard changes**.
3. When the text has an error, the button is off, the line is marked and the reason is
   under the text. Nothing is applied until the whole script is valid.

A script is YAML:

```yaml
script: orbitopt.optimize/1

problem:
  id: suppliers
  title: Two suppliers
  variables:
  - {name: x1, lower: 0, upper: 6}
  - {name: x2, lower: 0, upper: 8}
  parameters:
  - {name: p1, value: 3.0}
  - {name: p2, value: 3.2}
  objectives:
  - {name: cost, expression: p1*x1 + p2*x2}
  constraints:
  - {name: need, expression: x1 + x2, sense: '>=', rhs: 10}

uncertainty:
  criterion: cvar
  alpha: 0.9
  parameters:
  - name: p1
    distribution: {kind: uniform, lower: 2.5, upper: 4.5}

solver:
  samples: 384
  budget: 200000
  seed: 0
```

| Section | Content |
|---|---|
| `script` | The format. Every script needs this line. |
| `problem` | The fields of the [optimization IR](../optimization/ir.md). A field at its default may be left out. |
| `statement` | A description to compile, in place of `problem`. A script holds one of the two. |
| `uncertainty` | Optional. `criterion` is `expectation`, `worst-case`, `mean-variance`, `cvar`, `chance` or `dro`. `alpha` belongs to `cvar` and `chance`, `risk_aversion` to `mean-variance`. The distributions are those of the [uncertainty IR](../optimization/uncertainty.md). |
| `solver` | With an uncertainty: `samples`, `budget` and `seed`. Without one: `planner` (`rule` or `llm`) and `seed`. |

The model connection and its key are app settings and never part of a script. Write
`'>='` with quotes, because YAML reads a bare `>` as the start of a text block.

### Change it by chat

The chat is on the right of the script. It needs a [connected model](#install-and-providers); with the
offline mock it is off. On the start page, **Set up by chat** opens it for an empty project.

1. Type what you want, for example "Buy at least 12 tonnes, and protect against the worst
   10% of the prices". Press Enter.
2. The model answers, and its changed script appears on the left. The changed lines are
   marked.
3. Check them. Click **Apply script** to take them over, or **Discard changes**.

The model cannot apply a script or start a run. A script with errors goes back to it once.
If it still has errors, it is dropped and the chat says why. When a number is missing, the
model is told to ask for it. It does not always do so. The chat therefore lists the numbers
that neither you nor the earlier script named, so you can check them.

Each message sends the script, the result of the last run and the conversation to the model
you connected, and spends its tokens. The log shows how many. **New** clears the chat.

### Files and records

Your comments stay in the text until another editor changes the project. **Save as…**
writes the text to a file with them. **Open…**, or **Load problem…** on the start page,
starts a new project from such a file.

A script change to a compiled problem is recorded as edits, as a change in the tables is, so
the run still replays from its compile record.

## The verification report

Under **Verification report**, each of the four statuses has its own row,
outcome and reason: solver converged, constraints satisfied, independently
verified and optimality certified. Before any candidate is graded, all four
read `not run`, never `passed`. The line above the rows names the source: the
final verification, or the incumbent's screen while the run is live or when
no final verification ran. The run status badge is green only for
`verified`. An `unverified_best` run is amber and reads
"a feasible point the guard did not pass".

[![Unverified best: feasible, converged, but nothing independent could check it](../assets/optimization-studio-finished-unverified.png)](../assets/optimization-studio-finished-unverified.png)

The planner can never change the problem. The runtime refuses such a
proposal and never applies it. The workspace lists each refused proposal
with its violation code and path. It also compares the run's
hard-constraint fingerprint with the confirmed problem's.

[![A scripted planner asks to drop a constraint and loosen a tolerance; both are refused](../assets/optimization-studio-policy-violation.png)](../assets/optimization-studio-policy-violation.png)

**Export report…** writes the report as JSON and as a readable HTML page with
the same four statuses, the violations, the budget and the iterations.

## Experiments and replay

A run saves an experiment directory under the project folder's `runs/`. An
untitled project lives in `$ORBITOPT_OPTIMIZATION_RUNS/untitled-<stamp>`, or in
`~/orbitopt/projects/untitled-<stamp>` when that variable is not set. The
folder is written on the first run:

| Path | Content |
|---|---|
| `studio.json` | Format `orbitopt.studio.experiment/1`: every compile round (prompt, base problem, outcome, result digest), the problem you started editing from, your edits as operations, the provider kind and model, the planner, the seed and the digests. It holds no credential. |
| `compile.cassette.jsonl` | Every compiler call, recorded. A hand-written problem has none. |
| `run/` | The runtime's run directory, as `save_run` writes it. |

The project's `project.json` records each run with its manifest digest,
outside the run directory, so whoever edits the run cannot also edit its pin.
A run that the Optimize tabs of earlier versions made keeps the digest they
stored in Mission Control's settings.

A problem with an [uncertainty](../optimization/uncertainty.md#solve-with-uncertainty-in-optimize)
saves a robust pair instead. The steps below are for the other runs.

**Replay** (this run) and **Open run…** (any experiment or bare run directory,
including one from `./runs/optimization`) replay without a model:

1. **compile**: every round runs again from the cassette with a
   `ReplayProvider` and must give the same outcome and result digest.
2. **edits**: the recorded edits run again on the recorded starting problem,
   and the result must match both the confirmed digest and
   `run/problem.json`.
3. **run**: the runtime's `replay` checks every byte and re-executes the
   recorded proposals.

The badge reads **EQUAL** only when no stage diverged and the run matched a
pinned digest. A run that no project pins was checked only against its own
manifest, so it reads **UNVERIFIED**. A changed result, a forged edit list or
an edited cassette reads **DIVERGED** and names the stage. The slider steps through the recorded iterations, and the curve, the
table and the statuses follow it.

[![Replay: EQUAL across compile, edits and run, stepped to iteration 1 of 2](../assets/optimization-studio-replay.png)](../assets/optimization-studio-replay.png)

A cancelled run records where the cancel fired (trace 1.1), so `replay`
re-executes it up to that point and reads EQUAL. A cancelled 1.0 trace has no
recorded position and reads DIVERGED, as it does in the runtime.

## Measured latency

Measured offscreen on one machine (macOS arm64, Python 3.12, the
`orbitopt-py312` environment), from the click to the phase change, through
the real background thread. Each value is the median of five repeats, with
the range.

| Action | Median | Range | What limits it |
|---|---|---|---|
| Compile an example (mock) | 55 ms | 54 to 188 ms | The compiler's checks and the cassette write. A real model adds its own latency, which this does not measure. The slow first repeat loads the tool registry. |
| Run the bounded QP to `verified` | 100 ms | 98 to 509 ms | The alternate solvers of the final verification. The slow first repeat imports scipy. |
| Replay that experiment | 141 ms | 139 to 149 ms | Re-running the solvers and the alternate solvers. |
| Run a 10-D Rastrigin (rule planner) | 1.02 s | 1.02 to 1.03 s | Differential evolution's evaluations of the IR expression. |
| Cancel while that run's first solve is in flight | 132 ms | 89 to 199 ms | The rest of the solve in flight (361 ms in all). The runtime checks cancellation only between iterations. |

While a solve runs, a 10 ms UI timer fired with a median gap of 10.4 ms,
a 95th percentile of 24 ms and a worst gap of 142 ms. The solver shares the
Python interpreter lock with the UI thread.

## Tests and screenshots

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python -m pytest -q tests/test_e14_09_studio.py tests/test_e14_09_studio_widgets.py
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python scripts/capture_optimization_studio.py --out docs/assets
```

`test_e14_09_studio.py` covers the presenter without a window. It checks
legal and illegal transitions, the editor and its validation, locked-item
protection, the clarification flow, and a run to `verified` and to
`unverified_best`. It also checks cancel and replay, replay with no model
call, three kinds of tampering, a malicious scripted planner, and that
providers carry no key. `test_e14_09_studio_widgets.py` drives every state
above through the workbench's primary action and its threads, with the same
drivers the screenshot script uses.
