# E13C-02 — independent GNC benchmark: TudatPy re-flight of the E13-04 closed-loop campaign (task #454)

Epic #441. E13-04 characterized the closed loop (258/264 passes) but the
campaign had no independent-dynamics archive at the scale of E12-10's
re-flight, so the closed-loop results could not yet be called
*independently verified*. This benchmark re-flies the recorded closed-loop
samples in TudatPy — an independent multi-arc propagator that never ran in
the campaign — re-grades them, and records the agreement. The
machine reading is
[`e13_07_gnc_independent_reflight.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_07_gnc_independent_reflight.json);
reproduce with

```console
PYTHONPATH=src /path/to/env-with-tudatpy/bin/python \
  benchmarks/bench_e13_07_gnc_independent_reflight.py --jobs 16 --require-checked \
  -o docs/benchmarks/e13_07_gnc_independent_reflight.json
```

(10 min wall at 16;仅CPU. 没有tudatpy后端,跑道记录`not_checked`+`REFLIGHT_BACKEND_MISSING`和`--require-checked`出道4-从不算出出出道. .

## 样本选择规则

Selection is made **only from the frozen E13-04 artifact** before anything
flies, and the chosen roles are recorded per sample:

1. **每个失败的样本**(走入8/一等一等一等多)-.
   6 / 6 `safety_violation`样本;没有其他类别有故障.
2. **从冻结的理由中解读出成功边界**:最差出入口.
   success (max `position_error_m`), smallest positive safety margin, and
   燃料预算界限。
3. **步步相继成功** 过排序(分组,指数),封顶为16.
4. 总计上限32. 此运行选中的 **24** 样本( 6 失败, 18)
   成功 = 16 stride + 2 附加边界样本.

## 方法

* **Identity guard.** Each selected sample is first re-run through the
  冻结的竞选电话(`fly_closed_loop_sample`),同一任务/活动
  YAMLs,有记录). 如果重新运行与被冻结的行不一致
  结果或失败类的运行中止(退出 2); 0漂移.
* **Evidence binding.** Every sample carries the E13-07 replay's
  运行/验证摘要(`verify_evidence_binding`重新检查),
  archive binds the E13-04 artifact sha256, both mission YAML digests and
  密封的地面计划文摘。
* **Independent verdict.** The recorded Control Events (impulses from the
  运行日志,加上被动发布)在 tudatpy重放
  (`propagate_multi_arc`,J2+drag,结果时间网上密集状态).
  和**不变**任务分级器(`robustness.grade_flight`,可容忍性)
  成功/失败,包括期间的保持幅度
  被动的应急海岸。 一个**判决翻转**是
  独立失败班 冻结失败班
* **带**(关于接受数量的协议,前面写道):
  arrival position error ≤ 100 m, relative speed at gate ≤ 0.05 m/s,
  min-range difference ≤ 100 m, passive keep-out margin difference ≤ 400 m,
  realized Δv ≤ 1e-6 m/s. The E13-07 `model_error` line (state re-flight,
  100 m/0.05 m/s)每个样本被跟踪.

## 数字怎么说的

* **24/24 samples independently checked. 0 verdict flips. 0 band
  violations.** All 6 recorded failures reproduce as failures (all
  `safety_violation`,同为一等;每一次回流的成功都保持了成功.
* **最大残留值** (独立- 记录): 到达位置出错
  **0.156 m** (波段为100),相较快于出入口为**1.4毫米/秒** (波段为0.05),
  中程 **0.052 m** (波段 100),被动保持边距 **58.3 m**
  (波段为:400),实现:XΔv **1.8e-15分/秒**. 封闭的回路已经实现
  跨传播者在米级的行为转移;被动-海岸
  margin difference is dominated by J2/drag phase drift over the 5400 s
  应急,在宣布的乐队内
* **错误类别** (E13-07回放每个运行日志):`model_error`,
  `numerical_error`,`optimizer_control_nonconvergence`通过所有24.
  `navigation_inconsistency` **fails** on all: the observation NIS is
  consistent (mean ≈ 1.0), but the estimate-NEES gate violates on every
  sample (mean NEES/dof ≈ 14). E13-04's EKF under-claims its own
  估计共性。 此记录为 ** 制作方的错误类
  记录**;它与独立的模型一致性无关,但它是
  诚实的警告,任何 依赖过滤器的共性。
* **分类**:获得的标签-** 独立验证的闭环
  指导字符化 ** (检查后+全故障覆盖+0翻接+)
  0 侵犯乐队). 措辞要求独立证据,而不是设计
  坚固或安全.

## 老实说,报道

24/264 closed-loop samples re-flown: **failures 6/6 (all)**, successes
**18/258 (sampled** — stride cap 16 plus 2 boundary additions; **NOT every
success was re-flown**, unlike E12-10, because this campaign holds 258
successes). The verdict agreement is therefore demonstrated on the full
failure population and on a rule-selected success stratum, not on every
success. The campaign remains a *characterization* under its declared
stress conditions.
