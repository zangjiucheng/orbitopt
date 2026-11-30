# Autonomous experiment selection

E15-05 chooses where to evaluate; E15-06 chooses on which rung. Neither decides
for itself when to stop. `orbitopt.science.surrogates.active` closes that loop:
a campaign that each step scores every candidate at every affordable rung by
the three things the problem actually trades — what it might gain, what it would
learn, what it costs — buys the winner, writes a decision record saying why, and
stops when one of three explicit criteria fires. The package needs `numpy` and
`scipy` (the `orbitopt[solvers]` extra).

## The pieces

| Object | Role |
|---|---|
| `expected_information_gain` | The expected reduction of the posterior variance, integrated over a seeded probe grid, per candidate: `mean_p c(p, x)² / var(x)` under the fitted GP, in the objective's squared units. Exact given the fitted hyperparameters; refitting them afterwards is what it leaves out. |
| `StopPolicy` | The three stop criteria and a step cap: budget, convergence (`patience` top-rung purchases without a `tolerance × data-scale` improvement), uncertainty (max latent posterior std under `uncertainty_threshold × data scale`). |
| `DecisionRecord` | One auto-selected experiment: the point, the rung, EI, EIG, the score and its terms, the incumbent and posterior state after the purchase, and one sentence of rationale. |
| `run_autonomous` | The loop: fit, score `(EI + info_weight × sqrt(EIG)) / cost^cost_power`, buy, record, and ask the policy whether to continue. Returns an `AutonomousCampaign` — the full decision trail, the stop that ended it, and a top-rung observation as recommendation. |
| `selection_study` | The acceptance table: fixed DoE, pure BO and the campaign per seed at one shared top-rung evaluation count and flop budget, scored by regret against the case's truth. |
| `AutonomousCampaign.surrogate_events` | One `SurrogateFitEvent` per fit that refused, each naming the step, what was asked for, how conditioned its data was, and what was fitted instead. Empty whenever the surrogate behaved. |

## How a decision is made

The information term is the reason this is active learning rather than BO with
extra steps: EI alone stops caring about a region once the posterior mean there
is uninteresting, even while the model is still guessing about it, and an
expensive rung scores well on EI only where it already looks good. EIG is the
variance the next observation would remove, so a coarse point in an unvisited
corner competes with a fine point in a promising one on what it teaches, not on
what it costs. On a ladder the credit decomposes through the fitted co-kriging
latents: a purchase at rung `l` sharpens the top-rung posterior through each
latent it loads, weighted by `a[t, top]²`, so a cheap rung earns information
credit only through its measured coupling to the reference — never by the flat
"coarse is under-sampled" argument.

The improvement term is credited **only to the top rung**. A coarse purchase
sharpens the fine posterior but can never move the recommendation, and E15-06
measured what happens when acquisition credit is priced against a per-rung cost
anyway: the sampler bought nothing but the cheapest rung and the incumbent never
moved. Here the rung and the point are chosen together, by the same score, and
each decision record says so. `cost_power` 0.5 is the default, as in
`run_bo`; `info_weight` 1.0 is the neutral default (EI and sqrt(EIG) are both in
kelvin here), and the ablation below is what that weight is worth on this case.

Stopping is decided before the purchase that would break a criterion, and the
first criterion checked is the budget, because it is the only one the campaign
does not own. Among its own two, uncertainty is checked before convergence: "the
posterior has nothing left to sharpen" explains "nothing improved" rather than
being contradicted by it. `tolerance` and `uncertainty_threshold` are fractions
of the campaign's initial top-rung data scale, so the same policy means the same
thing on a 300 K problem and a dimensionless one. The recommendation is the best
*observation* at the top rung, as in every other E15 campaign.

LLM assistance (hypotheses, fidelity choice, stall diagnosis through the E14C-03
adaptive hook under the E14C-05 budget) is deliberately not wired in here: the
measured value of that hook is E15-08's open question, not its premise, and the
scorer above is what a proposal would have to beat — the decision records are the
baseline an LLM suggestion gets compared against, so a follow-up can add the hook
without rewriting the accounting.

## When a fit refuses

A GP fit can fail: on a design whose points cluster, the RBF marginal likelihood
has no finite optimum and `fit` raises `SurrogateFitError`. A campaign that stops
there has lost a recommendation it could still have made, and — worse for a
benchmark — a campaign that stops there and is dropped from the averages makes the
arm look better for the seeds it failed on. So `run_autonomous` takes
`fit_recovery`: `RECOVERY_RAISE` propagates the error to the caller, and the
default `RECOVERY_FALLBACK` fits the regularized GP described in
[Surrogates](surrogates.md) in its place and carries on. The substitution is
never silent: it lands in `campaign.surrogate_events`, in `to_dict()`, and in the
rendered campaign. Recovery is per fit, not sticky — the campaign asks the primary
surrogate again at the next acquisition, which is why the record counts refusals
rather than declaring a model changed — and the acquisition scores the fallback by
its own uncertainty, which is wide away from the data. E15-10 runs with the default
and reports, per arm and budget, how many cells completed, what the regret was
conditional on completing, and how many of those fits had to be substituted.

## The equal-real-evaluation comparison

The [benchmark report](../benchmarks/e15_08_autonomous_experiment_selection.md)
runs three arms of `selection_study` on `e15.heat-1d-phase` at 8, 15 and 30
top-rung evaluations per arm over four seeds — the same seeded master LHS, the
same flop budget — with the campaign starting from 10/6/4 nested rows and the
default policy. The verdict, honestly:

| real evaluations | fixed DoE | pure BO | autonomous | autonomous actually spent |
|---|---|---|---|---|
| 8 | 1.9335 | 0.8763 | 0.9414 | 6 fine, 32 786 flops, 12–15 decisions |
| 15 | 1.7158 | 0.5176 | 0.5677 | 12.75 fine, 59 046 flops, 11–22 decisions |
| 30 | 0.8802 | 0.4597 | 0.4770 | 20.25 fine, 88 514 flops, 11–27 decisions |

The campaign beats the fixed design by a wide margin at every budget (regret
2–4× smaller) and matches pure BO within 0.05 K mean regret at 15 and 30
evaluations — while buying 25–35% fewer *real* evaluations, because its policy
stopped it: all four 30-evaluation runs ended "converged" (eight fine purchases
with no 2–4 mK improvement), as did half the 15-evaluation runs. At the tightest
budget the campaign trades fine points for cheap ones and lands just behind
(0.94 against 0.88) having spent the same flops — with 12–15 decisions against
BO's 4, which is the price of paying attention to what it learns.

The information term's own contribution was ablated at the 30-evaluation budget,
four seeds: `info_weight` 0, 1 and 3 give the same mean regret (0.4770) and
nearly the same spend (20.75 / 20.25 / 20.00 fine evaluations), so on this case
EI already points where information points; at 10× the term dominates, the
campaign buys 16 fine evaluations and regret degrades to 0.6057. The weight is a
tiebreaker here, not a driver — worth reporting because the tempting default
("uncertainty matters, weight it high") measurably hurts.

Two caveats the report encodes: four seeds on one 4-D case is the smallest
honest sweep, and per-seed regret swings with the initial draw; and every
"converged" verdict is only as strict as the policy that produced it — patience
8 at `tolerance` 1e-3 means "eight top-rung purchases without a 0.1% move",
which on a problem this smooth is a plateau, not a proof.

## From Python

```python
import orbitopt.science as sci
from orbitopt.science.cases import heat_phase
from orbitopt.science.surrogates import StopPolicy, design_window, run_autonomous

case = sci.case("e15.heat-1d-phase")
campaign = run_autonomous(case, design_window(case, 0.25),
                          {"fdm-coarse": 10, "fdm-mid": 6, "fdm-fine": 4},
                          budget=30 * 4104.0,
                          level_cost={"fdm-coarse": 136.0, "fdm-mid": 520.0, "fdm-fine": 4104.0},
                          stop=StopPolicy(patience=8, uncertainty_threshold=0.02), seed=0)
print(campaign.markdown())          # the decision table, the stop, the recommendation
campaign.decisions[0].to_dict()     # point, rung, EI, EIG, score, rationale, spend
```
