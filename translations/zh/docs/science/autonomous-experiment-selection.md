# 自主实验选择

E15-05选择评价地点;E15-06选择哪个rung. 也没有决定何时停止。 `orbitopt.science.surrogates.active`关闭了这个圈子:一个运动,每个台阶对每个候选人按每个负担得起的跑道进行评分,这个问题实际交易的有三个东西——它可能得到什么,它会学到什么,它会花费什么——购买赢家,写下一个决定记录来说明原因,当三个明确标准点火之一时停止. 该套装需要`numpy`和`scipy`(`orbitopt[solvers]`外加).

## 碎片

| 对象 | 作用 |
|---|---|
| `expected_information_gain` | The expected reduction of the posterior variance, integrated over a seeded probe grid, per candidate: `mean_p c(p, x)² / var(x)` under the fitted GP, in the objective's squared units. Exact given the fitted hyperparameters; refitting them afterwards is what it leaves out. |
| `StopPolicy` | 三站标准和一阶上限:预算、汇合(`patience`上吊购买,但没有`tolerance × data-scale`改进),不确定性(`uncertainty_threshold × data scale`下最大的潜在后缀)。 |
| `DecisionRecord` | One auto-selected experiment: the point, the rung, EI, EIG, the score and its terms, the incumbent and posterior state after the purchase, and one sentence of rationale. |
| `run_autonomous` | 循环:合适,得分`(EI + info_weight × sqrt(EIG)) / cost^cost_power`,购买,记录,并询问政策是否继续. 返回 `AutonomousCampaign` —— 完整的决定线索,结束它的站点,以及作为推荐的顶级观察. |
| `selection_study` | 验收表:固定的DoE,纯BO和每个种子在一个共享的顶级评分计分和下调预算的评分,以对案件事实的遗憾得分. |
| `AutonomousCampaign.surrogate_events` | 一个`SurrogateFitEvent`每合体拒绝,每个步骤命名,要求什么,数据如何条件化,以及装了什么。 代孕者行为时空出. |

## 如何作出决定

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

LLM援助(假说,忠诚的选择,通过E14C-05预算下的E14C-03适应钩诊断的停滞)在此被刻意地不接通:该钩被测出的价值是E15-08的开口问题,而不是它的前提,上面的分数者是必须击败的建议——决定记录是LLM建议被比对的基准,所以后续可以不重写核算而添加钩.

## 当病态拒绝时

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

## 平等实际评价比较

The [benchmark report](../benchmarks/e15_08_autonomous_experiment_selection.md)
runs three arms of `selection_study` on `e15.heat-1d-phase` at 8, 15 and 30
top-rung evaluations per arm over four seeds — the same seeded master LHS, the
same flop budget — with the campaign starting from 10/6/4 nested rows and the
default policy. The verdict, honestly:

| 实际评价 | 定点执行 | 纯 BO | 自主 | 实际使用的自动 |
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

该信息术语本身的贡献在30-评价预算上被淡出,有四个种子:`info_weight` 0,1和3给出了同样的平分遗憾(0.4770)和几乎相同的支出(20.75/20.25/20.00的精细评价),因此在这个案例中,EI已经指向了信息点;在10×这个名词占据了主导地位,竞选购买了16的精细评价并遗憾地降为0.6057. 重量是这里的打结器,而不是一个驱动器——值得报告,因为诱人的默认("不确定事项,重量高")可以衡量伤害.

Two caveats the report encodes: four seeds on one 4-D case is the smallest
honest sweep, and per-seed regret swings with the initial draw; and every
"converged" verdict is only as strict as the policy that produced it — patience
8 at `tolerance` 1e-3 means "eight top-rung purchases without a 0.1% move",
which on a problem this smooth is a plateau, not a proof.

## 从Python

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
