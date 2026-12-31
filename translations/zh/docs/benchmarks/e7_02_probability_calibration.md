# E7-02 — Probability calibration of the predicted p_land (task #278)

**Evidence:** [e7_02_probability_calibration.json](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e7_02_probability_calibration.json) · **Diagram:** ![reliability diagram](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/e7_02_reliability.png) · **Script:** [bench_e7_02_probability_calibration.py](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/bench_e7_02_probability_calibration.py) · **Reader:** [`orbitopt.flightlab.recovery.calibration`](https://github.com/zangjiucheng/orbitopt/blob/main/src/orbitopt/flightlab/recovery/calibration.py)

## 问题和数据

The E3-02 joint chance planner forecasts a landing probability (`p_land`,
ADR flightlab-0005 — declared there as *a surrogate, not a guaranteed flight
success rate*). The E3-02 pilot reading (seed 1, n=32) averaged a predicted
**0.705** against an actual success rate of **0.531**, with the low bins
reading as overconfident — but 32 samples cannot say which bins are wrong.
E7-02 grades the forecast on the **E3-03 pooled, multi-seed sample** instead:
the recorded paired rows of
[e3_03_robust_montecarlo.json](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e3_03_robust_montecarlo.json), joint-chance
arm, **seeds 1–4, n = 168** (the acceptance floor the script enforces, along
with the multi-seed requirement — the calibration is refused, not quoted, on
less). The benchmark re-runs no physics; the reading is pure post-processing
of recorded evidence and reproduces from the JSON byte-for-byte.

方法:标准分级器校正——按预测概率分解,观测到的有条件起降速率为95%**威尔逊得分间隔**(同小-抽样-诚实间隔为R-06引出),判决为*一致*/*过度自信*/*信心不够*从本站是否为**预言就在那个间隔之内**;加上**布莱尔分数**与气候学参照(以集合率为常数预测)和**ECE / MCE**作为大小加权平均/最大每站空档.

## 结果

**56/168 = 0.333**; Brier **0.2222**与气候学参考的**0.2222**-技能**+0.00006**:目前每例预测比一次引用人口比率多出*无*. **ECE = 0.313**,**MCE = 0.581**.

| 预测的_土地 | 无 | 着陆 | 观察 | 95 % Wilson | 预值 | 判决 |
|---|---|---|---|---|---|---|
| [0.0, 0.5) | 42 | 0 | 0.000 | [0.000, 0.084] | 0.268 | **overconfident** |
| [0.5, 0.8) | 66 | 5 | 0.076 | [0.033, 0.165] | 0.656 | **overconfident** |
| [0.8, 0.9) | 32 | 25 | 0.781 | [0.612, 0.890] | 0.854 | 一致 |
| [0.9, 0.95) | 12 | 11 | 0.917 | [0.646, 0.985] | 0.931 | 一致 |
| [0.95, 1.0] | 16 | 15 | 0.938 | [0.717, 0.989] | 0.970 | 一致 |

The E3-02 pilot pattern is confirmed and quantified: its one pooled number
(0.705 predicted vs 0.531 landed) was the *high-pool* samples of seed 1
carrying the average; the pooled four-seed reading shows the forecast is
**wrong in exactly one direction** — optimistic below 0.8.

## 结论——模型可信赖的地方

* **p ≥ 0.8: trustworthy.** All three high bins read *consistent* — the mean
  预测位于观测到的威尔逊间隔内(温和的悲观,
  大约2 – 7分,是12 – 32样本可以分辨的范围. A级
  因此,`min_landing_probability = 0.8` - 风格约束要求
  代孕物,它可以证明, 它追溯
  支持 E3-02 / E3-03 接受联合模式.
* **p < 0.8: not trustworthy, correct before use.** The 0.5–0.8 bin predicts
  0.656与地0.076 (MCE bin,相差-0.58;0-0.5 bin预测0.268).
  和0 / 42 (维尔森上部将0.084 置于其中的每一个预测之下).
  代位子的*命令*是正确的(宾为单音:0.00 < 0.076 >
  0.781 < 0.917 < 0.938"),因此预测带入了信息,但其信息.
  0.8楼下方的*比额表*被大约4-9×所膨胀.

Implications carried to the epic: (a) low-p samples must never be *traded*
on their forecast (a "0.6" plan is empirically a ~0.08 plan — the pilot's
fear of overconfident low bins is now measured); (b) any recalibration
should be monotone with a knot at the 0.8 floor where the model is already
honest (a Platt/isotonic fit on these 168 pooled rows maps the 0.5–0.8 bin
to ≈0.08 and the 0–0.5 bin to ≈0.00, leaving the high bands untouched); (c)
the Brier skill of zero says the *decision-relevant* content of p_land
today is only the threshold comparison at the trustworthy floor, not the
number itself.

Caveats: one mission profile (textbook RTLS ascent) and one dispersion set —
the calibration is for the joint-chance arm's surrogate under the declared
E3-03 uncertainty model, not a general claim about the vehicle; the
n=42–66 low-p Wilson intervals are already tight, but the n=12–16 high-p
intervals are ±14–27 points wide, so "trustworthy" above 0.8 means
"consistent with honest, ±15 points", not "accurate to the third decimal".

## 重现

```sh
PYTHONPATH=src python benchmarks/bench_e7_02_probability_calibration.py \
    -o docs/benchmarks/e7_02_probability_calibration.json \
    --plot docs/assets/e7_02_reliability.png
```
