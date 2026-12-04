# 物理知识特征

在选择坐标时安装了代用设备,合同的原始投入只是其中之一。 `orbitopt.science.physics_features`记录了每个案例更好的选择——一个无尺寸组,一个保存的平衡,一个对称,一个已知的对称极限——以及该案例的任何模型的物理语句不得相矛盾,然后在同一行中相互测量两个坐标系统. 每一个特征都带有这一论点,以及这一论点来自何处,因为没有这些论点,一个经过重新设计的栏目报告表就毫无意义。

该套件需要`numpy`和`scipy`(`orbitopt[solvers]`额外),从`orbitopt.science`再出口.

## 接口

| 对象 | 作用 |
|---|---|
| `PhysicsFeature` | 一个工程专栏:`apply(inputs_si)`,加上`kind`,`expression`,`dimension`,`rationale`,`provenance`,和`target_knowledge`,它申报自己的渗漏. |
| `ResponseTransform` | 模型的装配,作为合同产出的每行`scale`/`offset`. `mode="ratio"`或`"difference"`. |
| `PhysicsFeatureSet` | 一项合同产出的特性、反应方式的转变和限制,以及窗口分数的产生。 |
| `feature_set`, `list_feature_sets`, `register_feature_set`, `FEATURE_SETS` | 注册, 由 模型 id 键入; `UnknownFeatureSetError` 名称存在 。 |
| `featurize`, `feature_window` | 同一行的特征坐标, 和盒子这些柱子住。 |
| `PhysicalConstraint`, `ConstraintProbe`, `ConstraintCheck` | 一项索赔,它要求的对设计点,以及一个装有模型的判决书。 |
| `check_constraint`, `check_constraints` | 运行限制 以`predict(rows_si) -> Prediction`。 |
| `feature_study`, `FeatureStudy` | 下文所述的对等比较。 |
| `PhysicsFeature.target_knowledge` | 申报的渗漏水平:`"none"`,`"affine-encoding"`或`"analytical-target"`. |
| `audit_feature_set`, `generalization_feature_set`, `affine_residual_relative` | E15C-06渗漏门:对照机械外膜余量测定申报水平. |
| `extrapolation_study`, `GeneralizationStudy` | 适合在注册窗口内,在留下它的各种制度之间得分——只用于无渗漏装置。 |
| `grouped_paired_test`, `GroupedPaired`, `holm_adjust` (in `orbitopt.science.stats`) | 组合式假说测试其独立的单位是配对运行,而不是其折叠和积分. |

特征与其它输入一样,都安装在普通设计坐标上,`featurize`没有其他变化:相同的行,相同的主索引,相同的评价计数和墙钟. 因此,在相同样本规模的比较之下进行比较。

## 登记的内容

Five sets — one per E15-01 case, plus the E15C-06 fin — deliberately five
different kinds of argument.

=== e15.heat-1d-steady · `flux_left` (W/m²) =====================

| 特性 | 温柔 | 表达式 | 论点 |
|---|---|---|---|
| `conduction_flux` | 养护 | `k * (T0 - T1) / L` | 稳定的一维平衡的导词 |
| `generation_flux` | 养护 | `q * L` | 每个单元壁区产生的热量,平衡通过两个面孔发出 |

The contract's exact answer is `conduction_flux − generation_flux / 2`, so the
response is exactly linear in these two columns while it is not linear in the
five raw inputs — which is why this set is registered against `flux_left` rather
than the contract's first output `T_mid`. Constraints: `wall-balance` (the flux at
a design and at the same design with `T0`/`T1` interchanged sum to `-q·L`) and
`flux-falls-with-generation` (`d flux_left/dq = -L/2`, so a 5 % step in `q` must
move the flux down by at least 9.38 W/m² here).

e 15 .quadrature-sine ^ `integral`(无双色) →

| 特性 | 温柔 | 表达式 | 论点 |
|---|---|---|---|
| `exact_integral` | 不对称 | `cos(a) - cos(b)` | `n → ∞` 限制面板计数 |
| `maclaurin_correction` | 不对称 | `(cos(a) - cos(b)) * (b - a)^2 / n^2` | Euler - Maclaurin 的主要错误术语, 这是剩下的 |

两列载着整个响应第一顺序,所以装配的表面几乎是飞机. 限制:`sine-amplitude-bound`,`integral-grows-with-upper-limit`(限制在`b <= pi`,其中整形仍为正形——窗口横跨`pi`,以及忽略了会报告虚假侵权的束缚)和`converges-to-exact-integral`,由16步入`n`,要求预测走向封闭形式.

e 15 .poisson-unit-square ^ `u_center`(无二元) →

| 特性 | 温柔 | 表达式 | 论点 |
|---|---|---|---|
| `node_value` | 对称 | `1` 如果`n`奇,否则`cos(pi / (2*(n+1)))^2`奇 | 离散溶液的精确中心值, 当一个节点坐落在中心线上时为 1 |
| `h_squared` | 不对称 | `(1 / (n + 1))^2` | 光碟化错误为 `O(h²)`,在此测量为 `0.82·h²` |

The raw response is a sawtooth in `n`: no polynomial of the raw input is honest
about it, while these two columns make it a straight line with a small residual.
Constraints: `discrete-maximum-principle` (`0 < u_center <= 1.002`) and
`converges-to-one`, which steps `n` by two because one node changes which node is
sampled and that, not the discretisation, dominates the difference.

=== e15.surrogate-hohmann-dv · `dv_total` (km/s) ===================

| 特性 | 温柔 | 表达式 | 论点 |
|---|---|---|---|
| `log_ratio` | 无尺寸组 | `log10(r2 / r1)` | 两个弧度和一个引力参数没有其他长度,所以转录只取决于比例 |

The response transform `dv_over_circular_speed` divides `dv_total` by
`sqrt(mu / r1)`, in the output's own unit, which strips the problem's only
remaining velocity scale; the dimensionless answer is invariant to a 10 % uniform
scaling of both radii to 4.3e-16 on the contract's own fidelity. Constraints:
`self-similar-scaling` (`f^-1/2`) and `dv-grows-with-target-radius`, whose domain
stops at `r2 = 11.5·r1` because the Hohmann cost peaks near a ratio of 11.94 and a
monotonicity claim past the peak would be false.

=== e15.fin-radiative · `tip_temperature` (dimensionless) ==============

| 特性 | 温柔 | 表达式 | 论点 |
|---|---|---|---|
| `effective_m` | 缩放 | `sqrt(M² (1 + R))` | 带损失法的鳍波数在基温下冻结 |
| `radiation_share` | 无尺寸组 | `R / (1 + R)` | 辐射期引起的基温损失份额 |
| `film_m` | 缩放 | `sqrt(M² (1 + 0.5 R) / (1 + 0.5 β))` | the same wavenumber linearised at the film temperature — the gap to `effective_m` is the nonlinearity |

**不存在封闭窗体**:由保守的有限量计划解决的导线和辐射耦合的鳍,在峡谷点有独立的射击-DOP853参考. 其特征被宣布为`target_knowledge="none"`,因为没有编码的目标,机械审计在措施之下而不是相信这一点. 限制:离散最大原则(`0 < tip ≤ 1`)和`tip-falls-with-fin-parameter`.

## 知道一个特征知道什么

每个功能都宣布`target_knowledge`级:`"analytical-target"`当表达式为*这是*的闭合形式(四元的`exact_integral`,Poisson的`node_value`,热相曲线),`"affine-encoding"`当它仍然是物理的,但反应在其中是完全线性的(热通量平衡),`"none"`否则. 一个设定的级别是其特征中最糟糕的,一个概括评价拒绝任何超过`"none"`的设定.

The declaration is checked, not trusted: `audit_feature_set` fits a least-squares
affine map from a set's design matrix to its fitted target and reports the residual
as a share of the target's spread. If the columns encode the answer, the residual is
near zero. Measured on 96 designs per set (the E15C-06 audit table): heat-1d-phase
2.6e-14, heat-1d-steady 5.6e-14, quadrature 1.5e-8, Poisson 2.4e-4 — all refused
under a ceiling of 0.02 — against Hohmann 0.122 and the fin 0.080, admitted. A set
that *declares* `"none"` but affines to its target is caught by the same gate (there
is a test for exactly that fixture). `generalization_feature_set` returns a set only
when the gate admits it; `extrapolation_study` refuses anything else before fitting
a single model.

## 如何要求限制模型

每个制约因素都从原始设计行(`mirror`,列步,缩放,网格完善)中构建自己的探测器,向`predict`询问它需要的行,并返回输出单位的剩余部分加容度(`tolerance_absolute + tolerance_relative × the constraint's own yardstick`). 一个单调探测器记录了它的柱子移动的方式, 因为同样的签名差异 满足了一步的提升 并违反了它的镜像。

违者则分两法,分法即是理.

* **侵犯**——其残留超过耐力的探测器;
* **无法解释** — 模型自己的95%间隔没有跨度.

A model that says it is unsure where the physics is broken is a different failure
from one that asserts it, and a report that counts only the first cannot tell them
apart. The registered constraints are claims about the case, not devices to
punish surrogates: `test_the_simulator_itself_breaks_none_of_the_registered_constraints`
runs the case's own simulator through the same checks and requires zero violations.

## 组合比较

`feature_study(experiment, ...)`从注册中读取窗口分数,而不是把它当作一个论据——在犬形点周围一个25%的盒子上争论的特征在别的地方没有争论——然后,每个种子:

1. 样本 `n`在原始窗口中点数并分一次(默认 75 / 25) ;
2. 将两只手臂放在同一个训练排上 合同投入中的原始手臂
   和挂在柱子上的物理臂,装有目标反转
   回到合同申报的单位 之前,任何事情的得分;
3. 在同一折叠块内进行交叉验证,在相同的块上进行评分
   试行无动于衷,并询问两者的所有限制;
4. 记录每倍RMSE差异和每倍点外值
   绝对偏差,总是`physics − raw`,所以负中位数
   偏爱物理臂.

`aggregate()`将模型之间的这些差异汇集在一起,种子和报告每只手臂的违规计数加上两套测试. 由于Schema 1.1,**标题**被归为:`fold_delta_grouped`和`pointwise_delta_grouped`,每*前一次运行*(一个模型,一个种子——独立单位,在文物中拼写为`unit_of_independence`)的中间差数,并测试用双侧的标志-滑轮,并带有靴子间隔,因为一个运行内部的折叠和点数共用一个吻合,不是独立的观察. 集合的威尔科克森被保留在旁边,没有改变,正如描述性和连续性统计;其报告线现在这样说。 无法安装在一个臂上的一个模型保持其排行的原因,因为如果在原始坐标中失败而成功使用地物坐标本身就是一个答案。

## 它买的

From [`docs/benchmarks/e15_04_physics_features.md`](../benchmarks/e15_04_physics_features.md)
([JSON](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e15_04_physics_features.json)): 40 points per case per seed,
3 seeds, 5 folds, the default five-model roster, both arms on the same rows.

| 大小写 | median CV RMSE Δ | 威尔科森p | 中间值 \|错误| Δ (450 pts) | p | 探测器/臂 | violations raw → physics | 原生 → 物理学 |
|---|---|---|---|---|---|---|---|
| 热量 | −57.94 W/m² | 5.3e-14 | −38.18 | 4.7e-75 | 670 | 145 → 4 | 29 → 0 |
| 四进制 | −0.1064 | 5.3e-14 | −0.0475 | 5.5e-75 | 925 | 133 → 0 | 0 → 0 |
| 鲍森 | −8.73e-4 | 2.7e-11 | −5.93e-4 | 5.3e-34 | 830 | 43 → 0 | 0 → 0 |
| 霍曼( 霍曼 ) | - 5.23e-4公里/秒 | 0.168 | −1.26e-4 | 1.9e-4 | 820 | 9 → 0 | 0 → 0 |

Read the two Wilcoxon p-values as the two powers of the same question: the per-fold
test is the conservative one (75 pairs), the per-point one the sensitive one (450
pairs) — but they pool correlated observations, so the grouped tests are the
defensible headline. Grouped (15 runs each): heat −72.7 W/m² [−83.0, −62.6], p =
1.0e-4 (the permutation floor at B = 20000); quadrature −0.115 [−0.155, −0.075],
p = 1.0e-4; Poisson −8.8e-4 [−1.2e-3, −5.8e-4], p = 6.0e-4 — all reject, all favour
the physics arm; Hohmann +0.009 [−0.001, 0.019], p = 0.247 — no difference at this
sample size, and the honest read (the per-fold pooled test also fails to reject) is
that the feature changed the error without winning.
On three cases both reject and the physics arm is better at every fold of every
model on heat and quadrature (15 of 15 model-seeds each), and on Poisson 12 of 15
improved with none worse. On Hohmann the per-fold test does
not reject: the raw inputs there are two radii that a degree-5 polynomial in
`log10(r2/r1)` already fits well, so the honest statement is that the feature
changed the error by −5.2e-4 km/s median and 12 of 15 model-seeds improved, not that
it won.

The constraint columns say the other half. The raw arm breaks the registered
physics; the feature arm does not, and where it still does — 4 heat probes, all of
them the `wall-balance` claim at one design near the window's edge, worst residual
31 W/m² on a rough Matérn kernel — the model's own interval covered every one. The
raw arm's 29 unexplained heat violations are the failure mode this task is about:
confident predictions that contradict the balance.

## 概论与推算(E15C-06).

`extrapolation_study(experiment, ...)` answers the question cross-validation inside
the derivation window cannot: fit inside the registered window, then score on regimes
that leave it — the training window itself (interpolation baseline), the full declared
box, and one shifted window per input touching that input's declared bound. Both arms
see the same rows; error is in the contract's unit, and both arms' predictions are
asked the registered constraints *on the regime rows*, where an extrapolating model
fails first. The unit of independence here is one regime scored by one model.

[`docs/benchmarks/e15c_06_generalization.md`](../benchmarks/e15c_06_generalization.md)([JSON](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e15c_06_generalization.json)),默认名册,64训练设计,48每个政权,2种子:

| (平均在模型和种子上方,探测器在种子上总和) | 生 RMSE | 物理学 RMSE | 物理/绘图 | 原始侵犯行为 | 物理侵犯 |
|---|---|---|---|---|---|
| 鳍,火车窗口 | 0.0033 | 0.0033 | 1.00 | 0/960 | 0/960 |
| 鳍,全盒 | 3.53 | 1.41 | 0.40 | 442/960 | 388/960 |
| 鳍,一轴转向架(6). | 0.0048–0.060 | 0.0042–0.043 | 0.43–1.75 | 0–74/960 | 0–6/960 |
| 霍曼,火车窗口 | 0.0065 | 0.017 | 2.56 | 9/885 | 0/885 |
| Hohmann,可调整班次(2) | 0.037–0.078 | 0.033–0.034 | 0.44–0.88 | 201–343 | 0–11 |

Three readings. The fin set ties the raw arm in distribution (ratio 1.00 — a
bijection of the three raw inputs cannot beat the columns by much, and the point of
the feature set there is the constraints, not the interpolation) and is **two and a
half times better out of the box**, with a quarter of the bound violations there.
The Hohmann physics arm turns the raw arm's 201–343 extrapolation violations into
0–11 at matching error, and its in-window cost (a worse RMSE against the raw arm's
0.0065, both tiny) is visible rather than hidden. And the study records when the
*case* refuses a regime — the Hohmann surrogate is fitted for r2/r1 ∈ [2, 20]
inside a box that admits ratio 37 — as `failure`, never as a pass.

## 限制

* A feature set is argued over the window fraction it registers. `feature_window`
  从盒子上的网格中获取装配的界限,从而拓宽设计
  取消特性而不是默默地拓宽, `feature_study`
  拒绝从另一个分数生成窗口。
* 在窗口允许的探测器中询问制约因素; 离开盒子的探测器或
  限制声明域被跳过,不计为满足,并且 a
  没有任何探测器的束缚就是这么说的
* 对不对称限制的相对耐受性是影响程度的一小部分。
  answer still has to travel, so `converges-to-exact-integral` also carries an
  0.005:一旦模型在封闭式的5e-4之内,
  * 没有任何改进方向可供发现,并标出报告
  宽容而不是物理 生手的残留最差
  探测器是0.12,所以地板花费 检查它没有什么用。
* 特性值是完全封闭的表单;这里没有它的数据
  继续 如果封闭形式是近似值(`maclaurin_correction`),
  `node_value`),其错误在注册地的出处——以及登记地点——说明.
  目标本身没有封闭形式(鳍),特征也不能,这就是:
  以此设定概括基准。
* 组合的 Wilcoxon p 值来自 schema 1.1 计数折叠和一个合适的点数前
  它们是独立的;它们留在文物中,以保持连续性;
  它们应该与旁边的组合测试对齐。
* The grouped permutation floor is 1/(B+1) with B = 20000 replicates: a perfect
  signal reports p ≈ 1.0e-4, not zero.

## 从Python

```python
import orbitopt.science as sci
from orbitopt.science import feature_study

study = feature_study(sci.case("e15.quadrature-sine"), n=40, folds=5, seeds=(0, 1))
study.aggregate()["fold_delta"]["median"]        # physics - raw, in the output's unit
study.aggregate()["constraint_violations"]       # {'raw': ..., 'physics': ...}
print(study.markdown())                          # the physics, then the tables
```

重述报告:

```
PYTHONPATH=src python benchmarks/bench_e15_04_physics_features.py \
    -o docs/benchmarks/e15_04_physics_features.json
PYTHONPATH=src python benchmarks/bench_e15c_06_generalization.py \
    -o docs/benchmarks/e15c_06_generalization.json
```

## 终到终成本和分配外一般化(E15C-11 )

Everything above so far ran on cases whose truth is cheap. The E15C-11 benchmark
([report](../benchmarks/e15c_11_surrogate_cost_generalization.md),
JSON `benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json`) moves to
`e15c.panel-nonlinear` — patterned non-linear conduction on the unit square, where
the truth exists only as a Newton-converged FVM solve on a three-mesh ladder and the
leakage gate is the mechanical one: affine residual 0.0331 against the 0.02 floor,
so the physics arm carries no closed form by construction. Three arms (a fixed
DOE, single-fidelity GP-BO, multi-fidelity co-kriging BO) run on budgets billed in
fine-rung milliseconds, and every cell reports its cost split.

| 手臂 @ 16 / 32 等效精细 | 中间遗憾(K) | hit ≤ 0.5 K | 缩略语s | 适应 s | 决定S |
|---|---|---|---|---|---|
| 固定 DOE @ 16 | +0.748 | 1/4 | 2.7 | 0.0 | 0.0 |
| 固定 DOE @ 32 | +0.504 | 2/4 | 5.6 | 0.0 | 0.0 |
| 单真BO @16 | +0.107 | 4/4 | 3.2 | 0.6 | 0.0 |
| 单真BO @32 | +0.059 | 4/4 | 6.3 | 1.7 | 0.1 |
| 多功能 BO @ 16 | +0.171 | 4/4 | 3.2 | 10.2 | 0.4 |
| 多功能 BO @ 32 | +0.141 | 4/4 | 4.8 | 18.3 | 0.8 |

将高可信度评价数数起来, 多信仰运动花费的墙壁时间是模拟的三倍到六倍,其适应性法案随着预算的增长而增长;单信仰GP只支付其模拟成本的四分之一左右的适应性,赢得了两个预算的遗憾一栏. 分组的配对测试(Holm over the six-compararis family)没有按照每个细胞四个种子将手臂分开. 遗憾的基线调整为跑道中任何地方最精细的观测——BO双臂击败192-row LHS+图案搜索,将最佳搜索从13.445 K移动到13.273 K.

Out of distribution the result is mixed. Across three extrapolation studies
(three seeds, 64 training designs, nine extrapolation regimes plus the in-window
baseline, 48 scored designs each, 21,600 constraint probes per arm) the physics
arm cuts pooled violations from 397 to 351. Over the 27 extrapolation groups it
lowers regime RMSE by a grouped mean of −0.20 K (p 0.023, the one significant
test in the run), but it is better in only 13 groups and worse in 14. The mean
is carried by the large-error regimes: the A shifts (physics/raw RMSE 0.50 to
0.81) and the full box (0.81 to 1.00). Physics is worse on both B shifts in every
seed (RMSE ×1.5 to ×3.5) and on most gamma shifts. Its violations drop most on
the stiffening shifts (28→6, 36→25, 14→6) and rise on the low-A shift (31→77,
32→37, 27→61).

重现它( 区块拆分后, CPU- 时间限制仍然可以完成) :

```
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part campaign
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part generalization
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part assemble
```
