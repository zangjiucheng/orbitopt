# E13C-02 — independent GNC benchmark: TudatPy re-flight of the E13-04 closed-loop campaign (task #454)

Epic # 441. E13-04描述闭环(258 / 264通过),但该运动没有E12-10的复飞规模的独立动力学档案,因此闭环结果尚不能称为*独立核查*. 这个基准在tudatpy——一个从未在竞选中跑过的独立多弧传播器——中重新公布所记录的闭路采样,并记录协议. 机器读数是[`e13_07_gnc_independent_reflight.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_07_gnc_independent_reflight.json); 复制与

```console
PYTHONPATH=src /path/to/env-with-tudatpy/bin/python \
  benchmarks/bench_e13_07_gnc_independent_reflight.py --jobs 16 --require-checked \
  -o docs/benchmarks/e13_07_gnc_independent_reflight.json
```

(10 min wall at 16 工作;CPU 仅限. 没有tudatpy后端,运行记录`not_checked`+`REFLIGHT_BACKEND_MISSING`和`--require-checked`出口4——它从来不算一个通过. )

## 样本选择规则

选择是**只有E13-04文物**,

1. **每个失败的样本**(向8/班,如果一个班有更多)——
   6 / 6 `safety_violation`样本;没有其他类别出现故障.
2. **从冻结的理由中解读出成功边界**:最差的到达门
   成功(最大`position_error_m`),最小的安全系数,以及
   燃料预算界限。
3. **步调成功** 过排序(组,指数),封顶为16.
4. 总限额32. 此运行选中的 **24** 样本( 6 失败, 18)
   成功 = 16 stride + 2 附加边界样本).

## 方法

* **Identity guard.** Each selected sample is first re-run through the
  冻结的竞选电话(`fly_closed_loop_sample`),同一个任务/活动
  YAMLs,有记录). 如果重新运行时对冰冻的行有异议
  结果或失败类的运行中止(退出 2); 0漂移。
* **Evidence binding.** Every sample carries the E13-07 replay's
  运行/验证摘要(`verify_evidence_binding`重新检查),
  archive binds the E13-04 artifact sha256, both mission YAML digests and
  密封的地面计划文摘。
* **Independent verdict.** The recorded Control Events (impulses from the
  运行日志,加上被动发布)在tudatpy重播
  (`propagate_multi_arc`,J2 +drag,结果时间网上的密集状态).
  和**不变**任务分级仪(`robustness.grade_flight`,耐用性)
  成功/失败的复数,包括
  被动的应急海岸。 一个**判决翻转**是
  独立失败班 冻结失败班
* **带**(关于接受数量的协议,前面注明):
  到达位置错误 ≤ 100 m, 相对速度在 ≤ 0.05 m/s,
  半径差 → 100 m, 被动保持边距差 → 400 m,
  realized Δv ≤ 1e-6 m/s. The E13-07 `model_error` line (state re-flight,
  100 m/0.05 m/s)每个样本都有追踪.

## 数字怎么说的?

* **24/24 samples independently checked. 0 verdict flips. 0 band
  violations.** All 6 recorded failures reproduce as failures (all
  `safety_violation`,同班;每一次复出成功都保持成功.
* **最大残留量**( 独立 - 记录): 到达位置错误
  **0.156 Zmm**(波段100),在Gate **1.4毫米/秒**(波段0.05)的相对速度,
  **0.052 Zmm**(波段100),被动保持边距**58.3 Zmm**
  (波段400),实现 v **1.8e-15 m/s**. 关闭的循环已经实现
  跨传播者在米级的行为转移;被动海岸
  margin difference is dominated by J2/drag phase drift over the 5400 s
  紧急情况,在宣布的乐队内部
* **错误类别**(E13-07重播每个运行日志):`model_error`,
  `numerical_error`,`optimizer_control_nonconvergence` 传递所有24.
  `navigation_inconsistency` **fails** on all: the observation NIS is
  consistent (mean ≈ 1.0), but the estimate-NEES gate violates on every
  sample (mean NEES/dof ≈ 14). E13-04's EKF under-claims its own
  估计共性。 此记录为 ** 生产商的错误类
  记录**;它与独立的模型一致性无关,但它是
  任何依赖过滤器共振的语句的诚实警告。
* **分类**:获得的标签——** 独立验证的闭环
  指导字符化 **(已检查+全故障覆盖+0翻转+)
  0乐队违规). 措词要求独立证据,而不是设计
  坚固或安全。

## 老实说,报道

24 / 264 闭路采样回流:**失败 6 / 6(全部)**,成功**18 / 258 (样本)** – 梯帽16 + 2 边界增加;**NOT 每一次成功都重现** 与E12-10 不同,因为这场运动持有258 成功. 因此,判决协议是针对完全失败的人口和按规则选定的成功阶层,而不是针对每一项成功。 这场运动在其宣布的压力条件下仍然是*定性*.
