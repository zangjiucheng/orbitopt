# E13-04 — closed-loop guidance framework: paired closed- vs open-loop holdout (task #421)

Epic #416. This task wires the E13-0x GNC parts into a campaign-grade closed
loop (`orbitopt.rendezvous.gnc_campaign`): Truth → Sensor → Navigation →
Guidance → Command → actuation error → Truth, on the E13-01 contract seam and
frozen on the closed-loop mission `leo_rdv_001`. The guidance law always
decides on the *time-stamped* estimate, compensated to the actuation epoch —
never on "now". The machine reading is [`e13_04_closed_loop_guidance.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e13_04_closed_loop_guidance.json);
reproduce with `PYTHONPATH=src python
benchmarks/bench_e13_04_closed_loop_guidance.py --jobs 16 -o …` (25 min wall at 16 jobs, CPU;开阔的起跑臂作为配对后护卫双起并中止跑跑,如果它不同意被冻结的E12-10 文物的话).

## 实验

Both arms fly the **same** E12-10 holdout: 22 clusters × 12 samples, seed base
20000000, identical perturbation definitions (thruster misalignment/bias/
impulsive draws, sensor noise and dropouts, J2 + drag residuals), identical
ground plan (tof 3416.67 s, planned 10.345 m/s), identical tolerances (50 m /
0.2 m/s) and the unchanged 25 m/s fuel budget. The machine-readable guard block
records sha256 of the frozen E12-10 artifact and of both YAML configs; nothing
was re-tuned to raise the success rate.

The closed-loop arm replaces the two planned burns-only profile with feedback:
departure and arrival keep their paired Δv draws, and between them the
mid-course law (`CwMidCourseLaw` on a compensated estimate) flies the chaser
toward a CW-re-aimed intercept, re-planned at each 60 s controller tick:

* **Schedule.** One maneuver per tick, decided at the estimate's timestamp
  (一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自"一出自
  delay. Three feedback slots: mid-course at half the transfer (t₁ + 0.5·tof ≈
  1709 s, `midcourse_fraction = 0.5`), terminal trim at t_f − 40 s, and the
  到达时在_ f-22 s燃烧,所以最后的活化地在7 s之前
  到达历元.
* **Compensation.** `RelativeNavEKF.compensate_to` propagates the filtered
  在法律评估前,历元状态(及其共性)
  E13-02的独立实验显示166 m stale 偏差
  shrinking to −3.7 m through this path.
* **Re-aim.** `solve_cw_intercept` with a weighted least-squares velocity
  名词取代仅CW解法,在J2下为后缀.
  占优势的到来源。

失败归属(在被冻结的E12-10类之上):导航在跟踪RMSE > 20 m(由引导增益分级)时会收取失败费用;当被指挥的Δv本身突破预算时会得到指导;当被指挥的配置适合但实现Δv时会执行;安全_限制否则.

## 数字怎么说的

* **打开式身份控件**:13/264 (4.92%),故障类{87安全,
  164到来 与被冻结的文物完全相同 所以两只手臂
  以相同的图纸比较。
* **闭路:258/264=97.7%**(维尔森95.1-99.0%). 每一个
  264样本'EKF会合;对接的相差为**+92.8 pp**.
  whole-cluster bootstrap CI [+89.4, +95.8] pp.
* **Paired McNemar (exact, Holm-corrected across the four endpoints):**
  成功 b=245 /c=0,到达 _精度 164 /0,安全 _违反 82 /1 – 第一部.
  霍姆后为0;燃料_比_预算为0/0(p=1. 成功幅度接近
  准确(258 → 13 = 245 → 0 ):** → ** 零闭舱样本从a regress回落.
  frozen success to any failure.** The safety table's lone `c=1` cell is a
  已失败的开关样本上的失败类移位 — 组群 16
  索引 2,其开关到站误差(969.4 m)成为了闭关出站.
  被动放出流产——不是成功回归.
* **Fuel: the budget was never binding.** Realized Δv median 11.38 m/s, p90
  12.05,最大12.82-舒适地在25 m/s;`over_budget_samples = 0`.
  反馈烧伤了自己,因为Re-aim会汇合.
* **Arrival:** position error median 42.1 m (p90 44.7), relative speed median
  0.064 m/s-所有258在容忍度内的成功;唯一 > 50 m行为一.
  of the six aborted ones below.
* **剩下的六起故障都是安全_限制**, 所有六是
  *被动释放*规则在被扣点海岸起火(保持距离)
  − 106至-478 m),即在任何指导决定存在之前:这些图是:
  说明初始状态已经侵犯走廊的情况。 无
  them is a regression from a frozen success: five failed the same rule
  open-loop (cluster 7 index 6 at −158.9 m), and the sixth (cluster 16, index
  2) 是一个打开的到来失败, 重新归属于它早先的中止 。 这个
  最糟的六(组号:7;指数:6;)在- 478米时中止了闭路.
  在终端修剪发射前缩短运行时间(运行的单个修剪)
  并离开82.0米到达。 没有导航、导航或执行
  归属于任何被拒的地方。

## 值得说明的限度

* 追踪RMSE(~79 m) 以EKF为首的出行滴为主.
  仍然通过初始瞬态运行,而引导则从
  975 hold suit;在本基准中记录,不设门.
* 这六起安全故障是无法缓解的 在这场运动的冻结下
  被动释放几何——固定它们意味着触摸压力定义,
  which the task charter forbids. They bound closed-loop success at 97.7 % for
  任务/女装配对
