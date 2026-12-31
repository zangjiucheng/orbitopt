# E14C-01: capability-aware compiler and campaign v4

E14C-01 addresses the three failures of the v3 report
([e14_qualification_report_v3.md](e14_qualification_report_v3.md)): the compiler refused black-box and
multi-objective statements the IR expresses (0% on both families for E-LLM), the formulation suite scored
0.690 (0.816 minus the nine reply-determined cases) against the 0.95 target, and a refusal carried no
diagnostic a runner could act on. The protocol moved, so the campaign version moved with it: v4
(`e14-10-campaign/4`), frozen in `benchmarks/results/e14-v4/freeze.json`; v3's results and freeze stand
untouched.

## 1. 编译器现在看到的

该请求具有格式的实际能力,而不仅仅是禁止:

* **Known tools are described, not named.** Every tool in scope renders with its purpose, inputs (types,
  单位、域、enums),输出,以及是否可作为黑框引用。 列出的旧请求
  brown ids,所以“用数字规则索引调用它”——这是四极实例错误不可分割的唯一方法
  is expressible — was never something the model could see.
* **Black-box references are a listed capability.** A caller-declared tool id (`known_tool_ids`,
  `known_tools`)是一个不透明函数,该语句放入了范围;格式以一个
  `ToolCall`表达式,只要允许表达. 制剂病例携带其申报的ID
  to the compiler (v3's harness dropped them, and dropped revision cases' `base_problem`, which is why
  FC-005, FC-022, FC-041 and FC-042 failed at HEAD rather than at the model).
* **多目标是显而易见的。** `objectives`为列表;所请求的前方是一个解析器设置,引用
  由主人自己的判决。 编译器从句子中回填缺失的 `tradeoff_quote`
  确定性(无新发明),并用任何说明的点上限记录在问题中
  `metadata["multi_objective"]`.

## 2. 修理和诊断,无模型回程

* 与能力障碍相矛盾的拒绝——它引用了id的已知工具,或声称有两个目标
  或者一个绝对的变量无法表示 —— 收入完全是一个能力修复回合
  (`Issue`代码为`capability_misrefusal`. 拒绝是随诊断结果退回的。
* 现在,所有其他拒绝路径都带有代码: 拒绝草稿通过完整的表格绘制其类别
  (`CompilerErrorCode`: `variable_kind_outside_ir`, `soft_constraint`, `stochastic`, `dynamic`,
  `semi_infinite`,`unknown_tool_id`,.),故`Unsupported.diagnostics`从来为被起草或被起草而来.
  因门而拒绝(未申报的参考文献为`unknown_tool_id`;未申报的参考文献为`uncovered_statements`;
  声明案文未包括在草案中)。
* `bench.quadrature_error`(目录的黑盒合同)在D军火上签字后宣布
  和 E-LLM 对于带黑匣子的情况,臂-D评价从目录中解决
  调用,所以一个编译的黑盒问题像参考文献一样评估和验证.

## 3. 测量到这里(决定;范围没有活的模型)

| 检查 | 结果 |
| --- | --- |
| `bench_e14_formulation.py --mode pipeline-smoke`(所有58案件,脚本答复) | formulation_accuracy **1.0** (v3 HEAD: 0.931) |
| `tests/test_e14_02_compiler.py` | 111通过(8新:请求中的工具描述,错误地修复,站着拒绝携带`capability_misrefusal`,诊断码草案,取舍回填入. 中国发言). |
| E14套房被变化所触动(01,02,03,04,05×3,06,08,10,Cli,llm _武器,运动). | all pass; the five failures in `test_e14_07_experiment_memory` version-policy parametrization fail identically at HEAD (environment, not this change) |
| `bench_e14_end_to_end.py run --all --mode pipeline-smoke`,包括`integ-runge-1e-8`(黑盒)和`mo-two-centres-d2`. | 所有已完成的硬块; 黑框语句在臂 D 下编译, 在目录中评价可调值, 并通过等效探测器 |
| v 4 冻结 | `benchmarks/results/e14-v4/freeze.json`, protocol_digest `sha256:cbd3861a…2867`; `test_the_committed_v4_freeze_is_sealed_and_holds_this_protocol` green |

## 4. 在任何 v 4 运行前宣布的 v 4 的分数度量衡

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

## 5. 左开

The ≥95% claim itself needs the provider — v4 has not been run with a model from this container (no
`LLM_API_KEY`). The nine reply-determined cases likely improve too (FC-041/042 now reach the
authorisation gate with their base problem), but they are excluded by rule either way, before results.
