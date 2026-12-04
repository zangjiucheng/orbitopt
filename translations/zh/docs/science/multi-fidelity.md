# 多功能优化

A fidelity ladder says the same question can be asked cheaply and imprecisely
or dearly and precisely; the multi-fidelity question is whether the cheap
answers can be spent in place of dear ones. `orbitopt.science.surrogates.mf`
answers it end to end on one case: `e15.heat-1d-phase`, one heat-conduction
boundary-value problem solved on 16, 64 and 512 cells. The three rungs share a
design (a 16-cell mesh is the 512-cell mesh read every 32nd node), so
co-kriging can treat the rungs as one correlated process, and the ladder is
wide enough to matter: 30× the cost separates the cheapest rung from the
dearest, and the errors against the closed form are 0.019, 0.0012 and
1.8e-05 K at the canonical inputs — an O(h²) slope the case's reference check
enforces per rung.

套件需要`numpy`和`scipy`(`orbitopt[solvers]`外加).

## 碎片

| 对象 | 作用 |
|---|---|
| `sample_ladder` | One seeded master LHS; each rung evaluates a leading prefix, so every mid row is also a coarse row. Returns a `MultiFidelityDataset` of one `SurrogateDataset` per rung. |
| `CoKriging` | Linear model of coregionalisation: a GP on the base rung, each further rung a GP on its AR(1) difference, the slopes fitted by regression through the origin on the chained mean of the rung below. `predict` conditions all rungs jointly and returns a `MultiPrediction` — one `Prediction` per rung. |
| `expected_improvement`, `acquisition_score` | 最小化EI在rung的后座,EI以成本除以动力. |
| `run_bo` | Spend a flop budget over the ladder: each step buys one evaluation at the rung whose spending lags its cost-weighted share most, scoring a fresh LHS pool by top-rung EI. Stops when no rung is affordable. |
| `measure_ladder` | 每项评估的验收行:每条评估量的浮标和墙壁,合同本身的参考判断,以及所提供事实的误差。 |
| `multifidelity_study` | 验收表:一个测量的梯子,然后按照一个共享的预算,每只种子都有双臂,在顶级赛事中遗憾得分. |

## 预算如何使用

`run_bo` treats the budget as money and each rung's declared compute as its
price; nothing is bought that the budget cannot cover. Which rung to buy next
is the multi-fidelity sampling question. The rule shipped here is a weighted
spending schedule: buy the affordable rung minimising *cumulative spend at the
rung / price^p*, with `cost_power` 0.5 by default — square-root-cost shares,
which keep every rung's spending proportional to its price to the ½ and so
hold a usable supply of cheap candidates alive all campaign while still
drifting money upward. Candidates are scored by EI on the **top-rung joint
posterior** (co-kriging is what makes a coarse point informative about the
fine response), not by a per-rung gain priced against its cost: the first
study run scored that way and it only ever bought coarse points, freezing the
incumbent — a cost-aware acquisition must still state its gain in top-rung
units. The multi-fidelity arm of `multifidelity_study` additionally subtracts
`exploit_penalty` × the top-rung latent std from the score, because a joint
posterior inflated by unvisited fine regions otherwise keeps promising the
same corner. The recommendation is always the best *observation* at the top
rung, never a surrogate mean — the acceptance's "final result validated at the
highest fidelity" is then true by construction, and the study's regret scores
that observation against the analytic truth.

研究的两臂都面临一个预算和一个共享的主设计(`design_points` = 最大初始运行),因此多功能的双臂开始精确的单性臂精细的排位加上更便宜的排位.

## 计量成本和误差

[benchmark report](../benchmarks/e15_06_multifidelity.md) – 512 – 细胞窗口分数 0.25 – 所测量的数字 `measure_ladder` – 案件参考查询通过每笔记录:

| 运行 | 浮点/ val | 错误 vs 关闭窗体 (K) |
|---|---|---|
| `fdm-coarse` | 136 | 0.0185 |
| `fdm-mid` | 520 | 0.0012 |
| `fdm-fine` | 4104 | 1.79e-05 |

## 同等预算比较

The [benchmark report](../benchmarks/e15_06_multifidelity.md) runs both arms at
8 and 15 top-rung evaluations' worth of budget over four seeds each; see it
for the per-seed table. The honest verdict: single-fidelity BO won at every
budget measured here (mean regret 0.88 against 1.12 at the tight budget, 0.59
against 0.65 at the roomier one), and nothing in the configuration tried so
far turns that — per-rung EI/cost, square-root or equal-count spending
schedules, and latent-std penalties from 0 to 1 all leave the arms within
noise of each other or behind. The mechanism is visible in the evaluation
counts: at budget 15 the multi-fidelity arm reaches the campaign with 10 fine
observations against the single-fidelity arm's 15, and in four dimensions an
extra five direct samples of the response beat everything the cheap rungs
taught the co-kriging posterior. The multi-fidelity arm does its structural
job — it never overspends, it buys every rung, and its posterior's *predicted*
minimum at the campaign's end is lower — but predicted is not recommended, and
recommendations are observations at the top rung by construction. Two caveats
the report encodes: at larger budgets the spending schedule buys proportionally
more cheap rungs, so the step cap must scale with the budget or the
multi-fidelity arm stops early (a 30-rung budget under a 96-step cap spends
67% of its money and must not be compared as equal); and regret at a fixed
seed swings with the initial draw, so a real verdict needs more seeds than the
smallest honest sweep carries.

要求的接受是衡量而不是断言的:平均成本和差错(上文,`measure_ladder` - 以证明人查询的通过来衡量),在同一个总计算值(报告)中与单真BO作比较,在最高忠诚度下验证最终结果(每条建议都是`fdm-fine`模拟输出,得分与封闭的表单).

## 从Python

```python
import orbitopt.science as sci
from orbitopt.science.cases import heat_phase
from orbitopt.science.surrogates import design_window, multifidelity_study, run_bo

study = multifidelity_study(sci.case("e15.heat-1d-phase"), budget=15 * 4104.0, seeds=(0, 1, 2, 3),
                            initial={"fdm-coarse": 10, "fdm-mid": 6, "fdm-fine": 4},
                            truth=heat_phase.analytic,
                            optimum=heat_phase.analytic({"k": 12.5, "q0": 750.0, "a": 0.625,
                                                         "phi": 0.75})["T_mid"])
print(study.markdown())
print(study.mean_regret(True), study.mean_regret(False))
```
