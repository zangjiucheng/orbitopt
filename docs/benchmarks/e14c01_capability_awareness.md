# E14C-01: capability-aware compiler and campaign v4

E14C-01 addresses the three failures of the v3 report
([e14_qualification_report_v3.md](e14_qualification_report_v3.md)): the compiler refused black-box and
multi-objective statements the IR expresses (0% on both families for E-LLM), the formulation suite scored
0.690 (0.816 minus the nine reply-determined cases) against the 0.95 target, and a refusal carried no
diagnostic a runner could act on. The protocol moved, so the campaign version moved with it: v4
(`e14-10-campaign/4`), frozen in `benchmarks/results/e14-v4/freeze.json`; v3's results and freeze stand
untouched.

## 1. What the compiler sees now

The request carries the format's actual capability, not just its prohibitions:

* **Known tools are described, not named.** Every tool in scope renders with its purpose, inputs (types,
  units, domains, enums), outputs, and whether it may be referenced as a black box. The old request listed
  bare ids, so "call it with a numeric rule index" — the only way the quadrature instances' error integral
  is expressible — was never something the model could see.
* **Black-box references are a listed capability.** A caller-declared tool id (`known_tool_ids`,
  `known_tools`) is an opaque function the statement puts in scope; the format references it with a
  `ToolCall` expression wherever an expression is allowed. The formulation cases carry their declared ids
  to the compiler (v3's harness dropped them, and dropped revision cases' `base_problem`, which is why
  FC-005, FC-022, FC-041 and FC-042 failed at HEAD rather than at the model).
* **Multi-objective is expressible.** `objectives` is a list; a requested front is a solver setting, quoted
  by the owner's own sentence. The compiler backfills a missing `tradeoff_quote` from that sentence
  deterministically (no new invention) and records it, with any stated point cap, in the problem's
  `metadata["multi_objective"]`.

## 2. Repair and diagnostics, no model round-trips

* A refusal that contradicts the capability block — it cites a known tool by id, or claims two objectives
  or a categorical variable cannot be expressed — earns exactly one capability repair turn
  (`Issue` code `capability_misrefusal`). A refusal that stands is returned with that diagnostic attached.
* Every other refusal path now carries codes: a draft refusal maps its category through a complete table
  (`CompilerErrorCode`: `variable_kind_outside_ir`, `soft_constraint`, `stochastic`, `dynamic`,
  `semi_infinite`, `unknown_tool_id`, …), so `Unsupported.diagnostics` is never empty for a drafted or
  gate-caused refusal (`unknown_tool_id` for an undeclared reference, `uncovered_statements` for
  statement text nothing in the draft covers).
* `bench.quadrature_error` (the catalogue's black-box contract) is declared with its signature to arms D
  and E-LLM for instances that carry black-boxes, and the arm-D evaluation resolves it from the catalogue
  callables, so a compiled black-box problem evaluates and verifies like the reference.

## 3. Measured here (deterministic; no live model in scope)

| Check | Result |
| --- | --- |
| `bench_e14_formulation.py --mode pipeline-smoke` (all 58 cases, scripted replies) | formulation_accuracy **1.0** (v3 HEAD: 0.931) |
| `tests/test_e14_02_compiler.py` | 111 passed (8 new: tool descriptions in the request, misrefusal repair, standing refusal carries `capability_misrefusal`, draft diagnostics codes, trade-off backfill incl. Chinese statements) |
| E14 suites touched by the change (01, 02, 03, 04, 05×3, 06, 08, 10, cli, llm_arms, campaign) | all pass; the five failures in `test_e14_07_experiment_memory` version-policy parametrization fail identically at HEAD (environment, not this change) |
| `bench_e14_end_to_end.py run --all --mode pipeline-smoke` incl. `integ-runge-1e-8` (black-box) and `mo-two-centres-d2` | all shards done; the black-box statement compiles under arm D, evaluates on catalogue callables and passes the equivalence probe |
| v4 freeze | `benchmarks/results/e14-v4/freeze.json`, protocol_digest `sha256:cbd3861a…2867`; `test_the_committed_v4_freeze_is_sealed_and_holds_this_protocol` green |

## 4. The scored metric for v4, declared before any v4 run

The acceptance target is **formulation accuracy ≥ 95% on the same 58-case set**, scored over the
**49-case scored set**: the nine reply-determined cases (FC-031; FC-041 to FC-043 revisions; FC-044 to
FC-048) are excluded by the rule pre-declared in the v3 report ("listed from the case notes before any v3
outcome was read", §7) — their expected outcome is an artefact of what a scripted reply happens to
contain, so a live model cannot be scored on them. They stay in the campaign and are reported per case,
never in the metric. A case scores correct iff its compile outcome matches `expected_outcome` and, where
the case has a reference IR, the compiled problem is semantically equivalent to it (aliases as v3).

Running the live campaign is as in `e14_llm_campaign_plan.md` §5 with `--freeze-path
benchmarks/results/e14-v4/freeze.json`; the formulation shard first, `--max-llm-calls`/`--max-llm-usd`
caps, `LLM_*` via env file. A scored shard refuses until the code digest matches, so the code must be
committed (or the run happens from the matching checkout).

## 5. Left open

The ≥95% claim itself needs the provider — v4 has not been run with a model from this container (no
`LLM_API_KEY`). The nine reply-determined cases likely improve too (FC-041/042 now reach the
authorisation gate with their base problem), but they are excluded by rule either way, before results.
