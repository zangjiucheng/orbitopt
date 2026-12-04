# 自主实验选择

E15-05选择评价地点;E15-06选择哪个rung. 也没有决定何时停止。 `orbitopt.science.surrogates.active`关闭了这个圈子:一个运动,每个台阶给每个候选人按每个付得起的路程打分,问题实际交易的三件事——它可能得到什么,它会学到什么,它会花费什么——买下赢家,写下决定记录,说明原因,当三个明确标准点火之一时停止. 该套装需要`numpy`和`scipy`(`orbitopt[solvers]`外加).

## 碎片

| 对象 | 作用 |
|---|---|
| `expected_information_gain` | 每个候选者在种子探测网上结合的后方差异预期会减少:`mean_p c(p, x)² / var(x)`在装配的GP在目标平方单位下. 精确地说,安装的超参数;之后的调整是它所遗漏的。 |
| `StopPolicy` | 三站标准和一个阶梯上限:预算、汇合(`patience`上吊采购,但没有`tolerance × data-scale`改进),不确定性(`uncertainty_threshold × data scale`下最大的潜在后缀)。 |
| `DecisionRecord` | 一个自动选择的实验:点, rung, EI, EIG, 得分及其条件, 购买后的现任和后任状态, 以及一句理由. |
| `run_autonomous` | 循环:适合,得分`(EI + info_weight × sqrt(EIG)) / cost^cost_power`,购买,记录,并询问政策是否继续. 返回 `AutonomousCampaign` – 完整的决定线索,结束它的止站,以及作为推荐的顶级观察. |
| `selection_study` | 验收表:固定的DoE,纯BO和每个种子在一个共享的顶级评分计分和flop预算的评分,以对案件事实的遗憾得分. |
| `AutonomousCampaign.surrogate_events` | One `SurrogateFitEvent` per fit that refused, each naming the step, what was asked for, how conditioned its data was, and what was fitted instead. Empty whenever the surrogate behaved. |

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

LLM援助(假说,忠心选择,通过E14C-05预算下的E14C-03适应性悬钩诊断)在此被刻意不接线:该悬钩的测量值是E15-08的开放性问题,而不是它的前提,上面的计分员是需要击败的建议——决定记录是LLM建议比较的基线,所以后续可以不重写核算而添加悬钩.

## 当病态拒绝时

GP适配可能失败:在一个点组的设计上,RBF的边角概率没有有限的最佳效果,`fit`提出`SurrogateFitError`. 停止的运动失去了它本来还可以提出的建议,更糟糕的是,停止了一次运动,从平均值上下降,使手臂更适合它失败的种子。 `run_autonomous`取`fit_recovery`:`RECOVERY_RAISE`向呼叫者传播错误,默认的`RECOVERY_FALLBACK`符合[Surrogates](surrogates.md)描述的正统GP代替并延续. 在`campaign.surrogate_events`、`to_dict()`, 恢复是符合的,而不是粘滞的——竞选活动在下一次收购时再次询问初级代购人,这就是为什么记录算作拒绝,而不是宣布模型改变的原因——收购以其自身的不确定性来评分,这与数据相去甚远. E15-10 运行时有默认和报告,每个臂膀和预算,完成多少个单元格,哪些遗憾取决于完成,以及其中多少个适合需要替换。

## 平等实际评价比较

The [benchmark report](../benchmarks/e15_08_autonomous_experiment_selection.md)
runs three arms of `selection_study` on `e15.heat-1d-phase` at 8, 15 and 30
top-rung evaluations per arm over four seeds — the same seeded master LHS, the
same flop budget — with the campaign starting from 10/6/4 nested rows and the
default policy. The verdict, honestly:

| 实际评价 | 定点 | 纯 BO | 自动 | 实际使用的自动 |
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

该信息术语本身的贡献在30-评价预算上被淡化,有四个种子:`info_weight` 0,1和3给出了同样的恶悔(0.4770)和几乎相同的支出(20.75/20.25/20.00的精细评价),因此在这个案例中,EI已经指向信息点;在10×这个术语占主导地位时,竞选买下16精细评价,遗憾降为0.6057. 重量是这里的断线器,而不是驱动器——值得报告,因为诱人的默认("不确定事项,重量高")可以衡量伤害.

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
