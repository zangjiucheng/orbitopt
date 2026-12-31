# 科学调查

E15一次选择一次试验,E28在被拒时有资格达到忠诚阶段. `orbitopt.science.investigation`(E30-01)将合格阶段组成了一次调查,其开支是事先批准的用户,其停止规则是在第一次评估之前拟定的。 这是纯粹的会计和选择:阶段提出候选人并评价他们,作曲者决定购买什么,记录原因.

| 对象 | 作用 |
|---|---|
| `EvaluationBudget` | 用户批准的开支:一个计算种类和限制,一个最大评价计数,一个可选的墙钟上限. 估计费用不合格的候选人不购买;拒绝超标的实际费用。 |
| `PreregisteredStoppingRules` | 一组被冻结的停止规则(趋同,低于阈值的不确定性,达到的目标,最大步骤,最大连续失败). 审批后再编辑规则,分期办理审批. |
| `InvestigationPlan` / `approve_investigation` | 目标、预算、规则和阶段顺序,由指定的核准人核准。 批准对计划摘要具有约束力;任何后来对计划的编辑都会被拒绝. |
| `InvestigationStage` / `CallableStage` | 一个合格的阶段:`propose(state)`和`evaluate(candidate)`. 在进行任何评价之前,拒绝不合格的阶段。 |
| `run_investigation` | 每一步购买得分最高的可负担候选人,记录其实际成本,以固定优先(硬预算上限,然后是目标、不确定性、趋同、步入上限、失败)为第一个预先登记的理由而停止。 |
| `InvestigationRecord` | 批准 冻结计划摘要 每一个选择 包括失败 和`StopRecord` 与使它绊倒的测量。 通过JSON进行回转. |

停止优先是固定的 因此,两条规则 射击一步有一个答案。 趋同是成功的评价,现行改进不超过`tolerance * scale`(规则的尺度,否则就是迄今成功价值的传播)。 步入上限也算作已失败的步入, 并在连续失败后被检查 。

## 确定性基线(E30-02)

`orbitopt.science.baselines` runs dull, deterministic policies over the same
approved plan, budget, stopping rules, candidate pools and evaluator, so a
guided investigation can be compared against doing something predictable
under identical bounds. Each pool entry is tried at most once per policy.
Policies: `pool_order` (listed order, stage by stage), `cheapest_first`,
`expensive_first`, and `round_robin` (one candidate per stage, cycling).
Every policy skips entries the remaining budget can no longer buy, so an
unaffordable head of its order does not end the run while cheaper entries
still fit; it stops on `budget_exhausted` only when nothing remaining fits.

`compare_with_baselines`报告,按照政策,任职者,比第一次成功评价,计算单位产量,评价,失败,支出超过核定限额,停止原因. 没有放弃任何策略:上升的运行记录为`failed`有出错,结束的运行没有成功评价的运行记录为`inconclusive`. `BaselineComparison`通过JSON来回转会,按内容进行文摘,并作同平分.
