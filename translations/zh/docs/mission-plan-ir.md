# 任务计划IR v 0 (E18-02)

任务计划是规划者(E18-04),决定处决(E18-03)与独立验证(E18-05)之间的合同. 它是一个被打出,可序列,可消化的文档:`orbitopt.mission.plan.MissionPlan`,被打包的chema `schemas/mission-plan-1.0.json`.

建筑从不验证. `validate_plan(plan, supported_tools=...)`以`PlanError`(代码+JSON-指针路径)来返回每一个语义错误;`parse_plan(data, ...)`是无人信任的JSON的边界并举起一个`InvalidPlanError`来携带全部. JSON Schema检查结构仅限.

## 目录

- `id`和`version` (semver):版本任务.
- `resources`:资源预算(名称,种类,限制,单位).
- `stages`:每个艺名为`tool_id`,打出`inputs`/`outputs`,资源.
  需要和明确的`depends_on`边缘. 阶段输入是
  `constant` or a `stage` binding reading another stage's declared output;
  绑定型号必须与制作人宣布的输出型相匹配,
  制片人必须在`depends_on`上市. DAG是
  `depends_on`和约束源;循环被否决.
- `constraints`:相位输出(`"stage_id.output"`)或相位的边框.
  资源预算,包括`origin`和`locked`. 只有`user`的限制
  被锁定( 它们默认锁定) ; `locked_fingerprint()` 保护
  限制和资源预算。
- `verifier_requirements`:独立检查(方法、可观察、
  容忍) 核查员必须跑.
- `approval`:被捆绑到`MissionPlan.digest()`. 后任何语义编辑
  批准令其僵化,过期令其僵化。 `approve(plan,
  approver, approved_at)` 构建一个;摘要排除批准,所以批准不会移动它约束的摘要. 文摘只减少Schema自有的`title` / `description` / `metadata`字段;恒定绑定值为精确的JSON(ids和种子没有四舍五入,一个值内的`description`键是计划的一部分).

工具支持是由调用者提供的许可列表: `validate_plan`拒绝一个其`tool_id`不在`supported_tools`的舞台. 默认的 `SUPPORTED_TOOLS` 是空的, 所以在执行器提供它所支持的 ID 之前没有工具验证 。

## 自然语言审查和批准(E18-04.

`orbitopt.mission.review.draft_plan(prompt, provider, registry=...)`通过E14提供商(mock, replay,`env`,openai-兼容或本地)与E14工具注册局起草计划,后者默认为内置工具. 模型返回一个结构化的草稿;缺少要求(没有id/版本,一个没有值的恒定约束,一个无效的预算限制或约束值,.)作为`NeedsClarification`返回,未知的工具和IR错误各得到一个修复转折,一个有效的草稿被与`parse_plan`解析. `review_plan(plan, registry=...)`是无提供者的:它报告有效性,每个阶段的适用性(注册/无工具/未注册,包含 spec的成本类别,域和假设)和资源预算(一种阶段需求转换为预算单位并相加;另一个维度的单位为`unit_mismatch`),由`render_review_report`提供. 图形编辑是`PlanEdit`操作于`PlanDraft`(`orbitopt.mission.plan_editing`)上,由`orbitopt.viz.plan_review.PlanReviewPanel`提供;每次编辑都会重新验证并移动文摘. 核准为: `approve_resolved(plan, approver,
approved_at, expected_digest=...)`,它重新验证批准,并将批准与已解决的文摘相约束,因此,对一个后来经过编辑的计划进行的批准被拒绝. 它忽略了过时的批准(编辑后的计划可以重新批准),并用空置的批准者或糟糕的时间戳拒绝批准;编辑一经编辑后就放弃批准. CLI: `orbitopt plan draft --prompt-file P
-o PLAN.json --provider mock --mock-replies R.json` (加上`--cassette`来收录,`--provider replay`回放一回收录,没有模型呼叫).

## 适应规划(E29-01)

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

## 严格的重新规划和供应商资格(E29-02)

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

## 工作实例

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
