# Mission Plan IR v0 (E18-02)

A mission plan is the contract between the planner (E18-04), deterministic
execution (E18-03) and independent verification (E18-05). It is a typed,
serializable, digestable document: `orbitopt.mission.plan.MissionPlan`,
packaged schema `schemas/mission-plan-1.0.json`.

Construction never validates. `validate_plan(plan, supported_tools=...)`
returns every semantic error as a typed `PlanError` (code + JSON-pointer
path); `parse_plan(data, ...)` is the boundary for untrusted JSON and
raises one `InvalidPlanError` carrying all of them. The JSON Schema checks
structure only.

## Contents

- `id` and `version` (semver): the versioned mission.
- `resources`: resource budgets (name, kind, limit, unit).
- `stages`: each stage names a `tool_id`, typed `inputs`/`outputs`, resource
  needs and explicit `depends_on` edges. A stage input is either a
  `constant` or a `stage` binding reading another stage's declared output;
  the binding type must match the producer's declared output type, and the
  producer must be listed in `depends_on`. The DAG is the union of
  `depends_on` and binding sources; cycles are rejected.
- `constraints`: bounds on a stage output (`"stage_id.output"`) or a
  resource budget, with `origin` and `locked`. Only `user` constraints may
  be locked (they default to locked); `locked_fingerprint()` protects
  locked constraints and resource budgets.
- `verifier_requirements`: independent checks (method, observable,
  tolerance) the verifier must run.
- `approval`: bound to `MissionPlan.digest()`. Any semantic edit after
  approval makes it stale, and expiry makes it stale too. `approve(plan,
  approver, approved_at)` builds one; the digest excludes the approval, so
  approving does not move the digest it binds. The digest drops only the
  schema's own `title`/`description`/`metadata` fields; constant binding
  values are hashed as exact JSON (ids and seeds are not rounded, and a
  `description` key inside a value is part of the plan).

Tool support is an allowlist supplied by the caller: `validate_plan`
rejects a stage whose `tool_id` is not in `supported_tools`. The default
`SUPPORTED_TOOLS` is empty, so no tool validates until an executor
supplies the ids it supports.

## Natural-language review and approval (E18-04)

`orbitopt.mission.review.draft_plan(prompt, provider, registry=...)` drafts
a plan through an E14 provider (mock, replay, `env`, openai-compatible or
local) against the E14 tool registry, which defaults to the built-in tools.
The model returns a structured draft; missing requirements (no id/version,
a constant binding without a value, a null budget limit or constraint
value, ...) come back as `NeedsClarification`, unknown tools and IR errors
get one repair turn each, and a valid draft is parsed with `parse_plan`.
`review_plan(plan, registry=...)` is provider-free: it reports validity,
per-stage applicability (registered / tool-less / unregistered, with the
spec's cost class, domain and assumptions) and resource budgets (stage
requirements of one kind converted to the budget's unit and summed
against it; a unit of another dimension is `unit_mismatch`), rendered by
`render_review_report`. Graphical edits are `PlanEdit` operations on a
`PlanDraft` (`orbitopt.mission.plan_editing`), rendered by
`orbitopt.viz.plan_review.PlanReviewPanel`; every edit re-validates and
moves the digest. Approval is `approve_resolved(plan, approver,
approved_at, expected_digest=...)`, which re-validates and binds the
approval to the resolved digest, so an approval taken on a plan that was
edited afterwards is refused. It ignores a stale earlier approval (an
edited plan can be re-approved) and refuses an approval with an empty
approver or bad timestamps; the editor drops an approval as soon as an
edit makes it stale. CLI: `orbitopt plan draft --prompt-file P
-o PLAN.json --provider mock --mock-replies R.json` (add `--cassette` to
record, `--provider replay` to replay a recording with no model call).

## Applicability-aware planning (E29-01)

`review_plan` does not stop at registration: a stage whose tool is
registered but whose bindings miss a required input, name an unknown
input, break the input schema, fall outside the tool's domain, use a
binding type that does not match the input's JSON type, or declare an
output the tool does not return is `inapplicable`, with a typed
`ReviewIssue` per failure. The report carries the tools' assumptions
(rendered under ASSUMPTIONS), and `ReviewReport.ok` requires every stage
to be applicable or tool-less. `draft_plan` gives an inapplicable draft
repair turns, then returns `NeedsClarification` when only a required
input is missing and `Unsupported` otherwise (a domain violation is a
capability boundary, never extrapolated); a model `unsupported` answer
without a reason is also returned explicitly as `Unsupported`.
`PlanDraft.diff` / `diff_plans` / `render_plan_diff`
(`orbitopt.mission.plan_editing`) report changed, added and removed
items keyed by id/name, and `PlanReviewPanel` shows that diff and the
assumptions alongside the review text.

## Bounded replanning and provider qualification (E29-02)

`orbitopt.mission.replanning.replan(base, prompt, provider, registry=..., bounds=...)`
redrafts a plan under a `ReplanBounds` (repair rounds, tokens per call, total
tokens enforced with a `UsageMeter`, fixed seed). A candidate that removes a
locked constraint, un-locks it, or weakens it (a `<=` bound raised, a `>=`
bound lowered, an `==` bound moved, a budget limit raised or removed) is
`ReplanRejected` outright; any other semantic change is material and is
returned unapproved as `Replanned`, approvable only through
`approve_replan(outcome, approver, approved_at, expected_digest=...)`, bound
to the candidate digest. A candidate with the base's digest needs no approval.
`orbitopt plan replan --base B --prompt-file P -o PLAN.json` writes the plan
only when no approval is needed. `run_qualification(provider_factory, cases=...)`
runs the frozen `default_qualification_cases()` twice per case and reports
whether every outcome is expected, drafted candidates review `ok`, locked
protection survives replans, and repeated digests agree. Record a run through
`RecordingProvider` and the same suite replays deterministically offline
through `ReplayProvider`; live providers qualify with
`ORBITOPT_LIVE_LLM` set and `require_deterministic=False` (see
`tests/test_e29_02_replanning.py`).

## Worked example

```json
{
  "schemaVersion": "1.0",
  "id": "cislunar-demo",
  "version": "0.1.0",
  "title": "Cislunar free-return demo",
  "stages": [
    {
      "id": "free-return",
      "kind": "candidate_generation",
      "tool_id": "orbit.free_return.v1",
      "outputs": [{"name": "arrival_state", "type": "state_vector"}]
    },
    {
      "id": "propagate",
      "kind": "propagation",
      "tool_id": "orbit.propagate.v1",
      "depends_on": ["free-return"],
      "inputs": [{"name": "initial", "type": "state_vector", "kind": "stage",
                  "source_stage": "free-return", "source_output": "arrival_state"}],
      "outputs": [{"name": "trajectory", "type": "trajectory"}]
    },
    {
      "id": "report",
      "kind": "reporting",
      "tool_id": "report.render.v1",
      "depends_on": ["propagate"],
      "inputs": [
        {"name": "traj", "type": "trajectory", "kind": "stage",
         "source_stage": "propagate", "source_output": "trajectory"},
        {"name": "label", "type": "text", "kind": "constant", "value": "demo"}
      ],
      "resources": [{"name": "data", "kind": "data", "quantity": 12.0, "unit": ""}]
    }
  ],
  "resources": [{"name": "propellant", "kind": "propellant", "limit": 100.0, "unit": "kg"}],
  "constraints": [{"name": "propellant-cap", "subject": "propellant", "sense": "<=", "value": 40.0, "unit": "kg"}],
  "verifier_requirements": [{"name": "replay", "method": "independent_propagation",
                             "observable": "arrival_state", "tolerance": 1e-06}]
}
```
