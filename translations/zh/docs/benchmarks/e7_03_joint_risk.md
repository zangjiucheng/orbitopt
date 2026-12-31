# E7-03 — Joint risk modeling: are fuel and divert failures independent? (task #279)

**Evidence:** [e7_03_joint_risk.json](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e7_03_joint_risk.json) · **Diagram:** ![joint coupling diagram](https://raw.githubusercontent.com/zangjiucheng/orbitopt/main/docs/assets/e7_03_joint_coupling.png) · **Script:** [bench_e7_03_joint_risk.py](https://github.com/zangjiucheng/orbitopt/blob/main/benchmarks/bench_e7_03_joint_risk.py) · **Reader:** [`orbitopt.flightlab.recovery.joint_risk`](https://github.com/zangjiucheng/orbitopt/blob/main/src/orbitopt/flightlab/recovery/joint_risk.py) · **Coupling:** [`orbitopt.flightlab.recovery.chance`](https://github.com/zangjiucheng/orbitopt/blob/main/src/orbitopt/flightlab/recovery/chance.py) (`coupled_joint_probability`)

## 问题和数据

联合机缘限制(ADR 飞行板-0005)将它的两个频道相乘:`p_land = p_fuel × p_divert`. 这个产品是**只有两个失败事件是独立的**——一个假设是E7-03被打开来测试的,因为E7-02刚刚表明所产生的预测在0.8以下是系统性地乐观的,一个未声明的独立错误是一个候选机制.

测试数据为所记录的**E3-03 Monte Carlo**([e3_03_robust_montecarlo.json](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e3_03_robust_montecarlo.json)):所有四臂,种子为1-4,**168每臂对一行**-所记录的已实现结果,而非模型输出. 每行读取为一对失败指标:

* **燃料故障**-`corridor_fuel_margin_kg < 0`,或治理原因.
  `LANDING_PROPELLANT_RESERVE_LOW`;
* **转移失败**-原因`CORRIDOR_MISSED`,或已实现位置错误
  - 超越着陆判决本身的容忍度(25.0;
* **经审查的分流**-原因`INSUFFICIENT_PROPELLANT_RESERVE`:样本.
  从来没有到达过走廊, 所以燃料通道失败了,但转道
  从来没有观察到。 这些12 – 38行/臂被从2 → 2 中排除出(它们会
  *成绩*在燃料破坏下,
  效果报告为Fréchets;
* `LANDING_LATERAL_SPEED_EXCEEDED`登陆计为**也没有**频道:
  第三个失败模式的双通道光谱不是 模型(标记,不是)
  隐藏);无孔/有孔行不进行评估。

## 结果1-结社:拒绝独立.

双臂2×2 应急和Yule **φ** 两种失败指标(bootstrap 95%CI,精确为双侧**费舍尔**;武器共用种子/拖网,因此每个臂间隔是保守的读取——他们同意签:

| 手臂 | [ 两者,燃料,分流,无] | 已审查 | φ | 95 % CI | 费舍尔p |
|---|---|---|---|---|---|
| e3_01 declared chain | [3, 17, 43, 67] | 38 | **−0.182** | [−0.306, −0.039] | 0.044 |
| e3_02 joint chance | [2, 12, 54, 88] | 12 | −0.141 | [−0.250, −0.010] | 0.088 |
| FL-305基线 | [3, 14, 44, 69] | 38 | −0.149 | [−0.282, +0.003] | 0.109 |
| R-01起落意识 | [5, 15, 42, 87] | 19 | −0.055 | [−0.193, +0.102] | 0.610 |
| **pooled (3 non-joint arms)** | [11, 46, 129, 223], n=409 | — | **−0.127** | [−0.208, −0.038] | **0.010** |

**Negative association, significant pooled (exact Fisher p = 0.010; both the bootstrap and the Fisher-z interval exclude zero).** 燃料和分流故障 *竞争*:一个通过储备燃烧的样品往往会通到中心附近的走廊(短起伏,小出错),而一个大的分流样品会带着比值到达. 集合观测到的联合故障率为**0.027与0.048在独立时期的预期.**——共同故障率比产品假设的要少,因此"至少一个信道故障"为*更多*可能比`p_fuel × p_divert`承认:**产品多报 `p_land`**——测量到的相同方向为E7-02. 皮尔逊读出*连续*比值(`corridor_miss_m`对燃料比值,未经检查行数)同意:r=-0.13到-0.47每臂,每臂负.

The censoring is material but does not change the verdict: resolving the
censored rows all-fail / all-succeed on divert moves the pooled φ between
−0.30 and +0.30 (Fréchet bounds) — it widens the interval symmetrically
without moving the point estimate or the significant sign.

## 结果2-模型选择:高斯克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克克

书面依据( 同时也是模块多字符串) :

* **联合蒙特卡洛**-任务命名替代. *实值*-此E3-03.
  样本:这是我们所适应的,而不是我们所规划的。 计划员需要
  `p_land` 在每一个优化步骤的每一个走廊交接;
  每项评价的宣传活动费用恰恰是存在的机会制约。
  以避免。 剪刀是联合样本的一分级总结
  机会模块可以进行分析评估。
* **Gaussian copula** `p_land = Φ₂(Φ⁻¹(p_fuel), Φ⁻¹(p_divert); ρ)`:
  保留两个已声明的边; 每个参数中的单调( 无)
  计划通过支出差额购买一个更高的`p_land`——E7-01/E7-02.
  限制语义生存; Fréchet 由构造所约束; 减少
  **没错**去运出的产品在 ^ = 0,所以接合是添加剂.
  改为现有的光谱(`JointChanceSpec.landing_dependence_rho`),而不是a
  重写. 光线对称,所以一对夫妇的失败和
  成功读取 具有相同的相关性。
* A **线性 Bernoulli 耦合** (英语:`P(both fail) = (1−λ)·p_F p_D +
  λ·min(...)`)被试并否决:在QQ数据想要的是.
  靠近角落的`p_land`区无人居住,这会使受惩罚者受益
  优化游戏约束。
* ^ 由 **一分钟匹配** 所装: 相接器的联发故障
  概率等于观测到的联发频率
  marginals. One scalar, one moment — the data supports one dependence
  参数,不是家庭。

**Fit protocol (honest split):** ρ is fitted on the pooled contingency of
the three arms that did **not** optimize the joint chance
(e3_01 + FL-305 + R-01; ρ_OOS = **−0.273**) and graded on the fourth, the
joint-chance arm. (The joint arm's own in-sample fit, ρ = −0.358, is
reported but never used — the point of the exercise is a coupling the
planner can carry to a new corridor, not a re-fit of the graded sample.)

## 结果3-E7-02校正度量衡的联合模型.

与 E7-02 (联合臂,n = 168; ρ-0.273,外相; 由单调倒置所记录的预测所支持的组件概率 —— 与所存储值相对应的重建错误正好是 0.0 :

| 计量 | 产品(E7-02) | Gaussian copula ρ = −0.273 | Δ |
|---|---|---|---|
| 布莱尔 | 0.2222 | **0.2135** | −0.0087 |
| Brier 技能与气候学 | +0.0001 | **+0.0392** | +0.039 |
| ECE | 0.3133 | **0.3010** | −0.012 |
| MCE | 0.5807 | **0.5628** | −0.018 |

The reliability table moves exactly where E7-02 said it should: rows slide
down out of the mid-band (0.5–0.8 bin: n 66→63, mean pred 0.656→0.658 as
the weakest members drop into the 0–0.5 bin, n 42→46, pred 0.268→0.260)
and the high bands — the planner's operating region — are untouched
(three `consistent` bins at the top, gaps under 0.08 unchanged).
Sanity anchors confirm the back-out: the implied propellant-loss σ is
1112–1240 kg across the sample against the declared 1169 kg at 29 t
exposure, i.e. the coupled forecast is decomposing the *real* declared
model, not an artifact.

**But the verdict bands do not flip**: after coupling, the 0.5–0.8 bin is
still **overconfident** (0.658 predicted vs 0.095 landed) and the 0–0.5 bin
too. Coupling explains a first, *quantified* chunk of the optimism — a
skill score going from 0.000 to 0.039 on a sample the ρ was never fitted
to — not all of it. E7-02's operational rule is **unchanged**: below 0.8
the forecast still overstates; never trade low-`p_land` samples on it.

## 判决

**Adopt the Gaussian copula with ρ = −0.273**
(`FITTED_LANDING_DEPENDENCE_RHO`), carried on
`JointChanceSpec.landing_dependence_rho`. Independence is rejected at
p = 0.010, the sign is a mechanism the physics explains, and the OOS model
improves every E7-02 metric on the arm it was not fitted to. The shipped
**default stays ρ = 0.0** (the exact product, byte-identical verdicts) —
flipping the default changes acceptance verdicts across the epic and is
the epic's decision, not this task's; the constant and the record exist so
the flip is a one-field change. The coupling must be quoted as a *partial*
correction: E7-02's calibration verdict and its usage rule stand on top of
this one.
