# 物理知识特征

在选择坐标时安装了代用设备,合同的原始投入只是其中之一。 `orbitopt.science.physics_features`记录了每个案例更好的选择——一个无维度组,一个被保存的平衡,一个对称,一个已知的对称极限——以及该案例的任何模型的物理语句不得相矛盾,然后在同一行对两个坐标系统进行相对的测量. 每个特征都带有这一论点,以及这一论点来自何方,因为没有这些论点,一个设计专栏的报告表就毫无意义。

该套件需要`numpy`和`scipy`(`orbitopt[solvers]`外加),由`orbitopt.science`再出口.

## 接口

| 对象 | 作用 |
|---|---|
| `PhysicsFeature` | 一个工程专栏:`apply(inputs_si)`,外加`kind`,`expression`,`dimension`,`rationale`,`provenance`,而`target_knowledge`则宣称自己有泄漏. |
| `ResponseTransform` | 模型为每行`scale`/`offset`所装. `mode="ratio"`或`"difference"`. |
| `PhysicsFeatureSet` | 一项合同产出的特征、反应方式的转变和限制,以及窗口的分数。 |
| `feature_set`, `list_feature_sets`, `register_feature_set`, `FEATURE_SETS` | 由 模型 id; `UnknownFeatureSetError` 键入的注册名称 。 |
| `featurize`, `feature_window` | 同一行的地物坐标, 和盒子这些柱子住。 |
| `PhysicalConstraint`, `ConstraintProbe`, `ConstraintCheck` | 一项索赔,它要求的对设计点,以及一个装有模型的判决书。 |
| `check_constraint`, `check_constraints` | 运行限制对 `predict(rows_si) -> Prediction`。 |
| `feature_study`, `FeatureStudy` | 下文所述的对等比较。 |
| `PhysicsFeature.target_knowledge` | 申报的渗出水平:`"none"`,`"affine-encoding"`或`"analytical-target"`. |
| `audit_feature_set`, `generalization_feature_set`, `affine_residual_relative` | E15C-06出漏口:对照机械尾料余量来检查已申报水平. |
| `extrapolation_study`, `GeneralizationStudy` | 适合在已注册窗口内,在离开该窗口的制度中得分——仅用于无渗出装置。 |
| `grouped_paired_test`,`GroupedPaired`,`holm_adjust`(以`orbitopt.science.stats`). | 组合式假说测试,其独立的单位是配对跑道,而不是它的折叠和分数. |

特色像其他输入一样被安装在正版设计坐标上,`featurize`没有其他变化:同行,同主指数,同评价计数和墙钟. 这就是比较低于相同样本大小的比较的原因。

## 注册内容

Five sets — one per E15-01 case, plus the E15C-06 fin — deliberately five
different kinds of argument.

=== e15.heat-1d-steady · `flux_left` (W/m²) =====================

| 特性 | 仁爱 | 表达式 | 论点 |
|---|---|---|---|
| `conduction_flux` | 养护 | `k * (T0 - T1) / L` | 稳定一维平衡的导词 |
| `generation_flux` | 养护 | `q * L` | 每个单元壁区产生的热量,平衡通过两个面体发出 |

The contract's exact answer is `conduction_flux − generation_flux / 2`, so the
response is exactly linear in these two columns while it is not linear in the
five raw inputs — which is why this set is registered against `flux_left` rather
than the contract's first output `T_mid`. Constraints: `wall-balance` (the flux at
a design and at the same design with `T0`/`T1` interchanged sum to `-q·L`) and
`flux-falls-with-generation` (`d flux_left/dq = -L/2`, so a 5 % step in `q` must
move the flux down by at least 9.38 W/m² here).

e 15 等效-正弦-`integral` (无分量) ==============.

| 特性 | 仁爱 | 表达式 | 论点 |
|---|---|---|---|
| `exact_integral` | 不对称 | `cos(a) - cos(b)` | `n → ∞` 限制面板计数 |
| `maclaurin_correction` | 不对称 | `(cos(a) - cos(b)) * (b - a)^2 / n^2` | Euler - Maclaurin 的主要错误名词, 剩下的是 |

Two columns carry the whole response to first order, so the fitted surface is
nearly a plane. Constraints: `sine-amplitude-bound`, `integral-grows-with-upper-limit`
(restricted to `b <= pi`, where the integrand is still positive — the window straddles
`pi`, and a constraint that ignored that would report false violations) and
`converges-to-exact-integral`, which steps `n` by 16 and asks the prediction to move
towards the closed form.

=== e15.poisson-unit-square · `u_center` (dimensionless) ===========

| 特性 | 仁爱 | 表达式 | 论点 |
|---|---|---|---|
| `node_value` | 对称 | `1` 如果`n`奇,否则`cos(pi / (2*(n+1)))^2`. | 离散溶液的精确中心值, 当一个节点坐落在中心线上时为 1 |
| `h_squared` | 不对称 | `(1 / (n + 1))^2` | 光碟化错误为 `O(h²)`,在此测量为 `0.82·h²` |

The raw response is a sawtooth in `n`: no polynomial of the raw input is honest
about it, while these two columns make it a straight line with a small residual.
Constraints: `discrete-maximum-principle` (`0 < u_center <= 1.002`) and
`converges-to-one`, which steps `n` by two because one node changes which node is
sampled and that, not the discretisation, dominates the difference.

e 15. surgente-hohmann-dv. `dv_total` (公里/秒) ===================.

| 特性 | 仁爱 | 表达式 | 论点 |
|---|---|---|---|
| `log_ratio` | 无尺寸组 | `log10(r2 / r1)` | 两个弧度和一个引力参数没有其他长度,所以转接只取决于比例 |

反应将`dv_over_circular_speed`将`dv_total`除以`sqrt(mu / r1)`,在输出自己的单位中剥去问题所剩唯一的速度尺度;无维度的答案在合同本身的忠诚上不变为10%统一缩放两个光度为4.3e-16. 限制:`self-similar-scaling` (`f^-1/2`)和`dv-grows-with-target-radius`,其域名止于`r2 = 11.5·r1`,因为霍赫曼成本峰值接近11.94,而单调索赔过峰将是错误的.

e 15 .有线辐射性 `tip_temperature` (无线) ==============.

| 特性 | 仁爱 | 表达式 | 论点 |
|---|---|---|---|
| `effective_m` | 缩放 | `sqrt(M² (1 + R))` | 带损失法的鳍波数在基温下被冻结 |
| `radiation_share` | 无尺寸组 | `R / (1 + R)` | 辐射引起的基温损失份额 |
| `film_m` | 缩放 | `sqrt(M² (1 + 0.5 R) / (1 + 0.5 β))` | 在胶片温度下同波数线性化——差值为`effective_m`是非线性 |

**不存在封闭窗体**:由保守的有限体积计划解决的导能和辐射相接的鳍,在犬形点上独立地取出射击-DOP853. 它的特征被宣布为`target_knowledge="none"`,因为没有编码的目标,机械审计在措施下而不是相信这一点. 限制:离散最大原则(`0 < tip ≤ 1`)和`tip-falls-with-fin-parameter`.

## 知道一个特征知道什么

Every feature declares a `target_knowledge` level: `"analytical-target"` when the
expression *is* the closed form (the quadrature's `exact_integral`, the Poisson's
`node_value`, the heat phase curve), `"affine-encoding"` when it is still physical
but the response is exactly linear in it (the heat flux balances), `"none"`
otherwise. A set's level is the worst among its features, and a generalization
evaluation refuses any set that declares more than `"none"`.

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

## 如何要求强制使用 模型

每个约束从生设计行(`mirror`,一列一步,一缩放,一格精细)中建立自己的探测器,向`predict`询问它需要的行,并返回输出单位中剩余的一个并加一个容能(`tolerance_absolute + tolerance_relative × the constraint's own yardstick`). 单调探测器记录了它的柱子移动的方式, 因为同样的签名差异 满足了一步并违反了它的镜像。

违者被分出两道道来,分出道来是关键:

* **违反情况**-其残留超过耐受性的探测器;
* **无法解释**-模型自有的95%间隔没有跨出.

A model that says it is unsure where the physics is broken is a different failure
from one that asserts it, and a report that counts only the first cannot tell them
apart. The registered constraints are claims about the case, not devices to
punish surrogates: `test_the_simulator_itself_breaks_none_of_the_registered_constraints`
runs the case's own simulator through the same checks and requires zero violations.

## 配对比较

`feature_study(experiment, ...)`读取了注册的窗口分数,而不是把它当作一个论据——在犬形点周围一个25%的盒子上争论的特征没有在别的地方争论——然后,每个种子:

1. 样品 `n` 在生窗口中点出并分出一次(默认 75 / 25) ;
2. 同一行训练线上的两只臂都合用 合同投入中的活臂
   以及挂起的柱子上的物理臂,装有目标倒转
   回到合同宣布的单位 任何东西都得分之前;
3. 在同一折叠块内进行交叉验证,在相同的块上进行评分
   试行未出,并问 两者的一切限制;
4. 记录每倍RMSE差异和每倍出点数
   绝对偏差,总是`physics − raw`,所以负中位数
   偏爱物理臂.

`aggregate()` pools those differences across models and seeds and reports violation
counts per arm plus two sets of tests. Since schema 1.1 the **headline** is grouped:
`fold_delta_grouped` and `pointwise_delta_grouped` take the mean difference per
*prior run* (one model, one seed — the unit of independence, stated verbatim in the
artifact as `unit_of_independence`) and test that with a two-sided sign-flip
permutation with a bootstrap interval over runs, because the folds and points inside
one run share a single fit and are not independent observations. The pooled Wilcoxon
is kept beside it, unchanged, as the descriptive and continuity statistic; its
report line now says so. A model that cannot be fitted on one arm
keeps its row with the reason, because failing in raw coordinates while succeeding
in feature coordinates is itself an answer.

## 买的

From [`docs/benchmarks/e15_04_physics_features.md`](../benchmarks/e15_04_physics_features.md)
([JSON](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e15_04_physics_features.json)): 40 points per case per seed,
3 seeds, 5 folds, the default five-model roster, both arms on the same rows.

| 大小写 | 中位数 CV RMSEΔ. | 威尔克逊p | 中间值\|错误| Δ (450 pts) | p | 探测器/臂 | violations raw → physics | 原生 · 物理学 |
|---|---|---|---|---|---|---|---|
| 热量 | −57.94 W/m² | 5.3e-14 | −38.18 | 4.7e-75 | 670 | 145 → 4 | 29 → 0 |
| 四进制 | −0.1064 | 5.3e-14 | −0.0475 | 5.5e-75 | 925 | 133 → 0 | 0 → 0 |
| 鲍森 | −8.73e-4 | 2.7e-11 | −5.93e-4 | 5.3e-34 | 830 | 43 → 0 | 0 → 0 |
| 霍克曼(英语:Hohmann) | - 5.23e-4公里/秒 | 0.168 | −1.26e-4 | 1.9e-4 | 820 | 9 → 0 | 0 → 0 |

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

## 概论与外推 (E15C-06.

`extrapolation_study(experiment, ...)`解答了衍生窗口内部的交叉验证问题不能: 适合注册窗口内,然后对留下它的制度得分——训练窗口本身(插入基线),完整的申报框,每个触动该输入被宣布约束的输入一个转出窗口. 两只手臂都见同一行;错误出现在合同的单位中,两只手臂的预测被问到注册限制*在政权行上*,其中推算出模型首先失败. 这里的独立单位是 一个政权得分模型。

[`docs/benchmarks/e15c_06_generalization.md`](../benchmarks/e15c_06_generalization.md)([JSON](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e15c_06_generalization.json)),默认名册,64训练设计,48每个政权,2种子:

| (平均在模型和种子上,探测器在种子上相加) | 生 RMSE | 物理学 RMSE | 物理/绘图 | 原始侵犯行为 | 物理侵犯 |
|---|---|---|---|---|---|
| 鳍,火车窗口 | 0.0033 | 0.0033 | 1.00 | 0/960 | 0/960 |
| 鳍,全盒 | 3.53 | 1.41 | 0.40 | 442/960 | 388/960 |
| 鳍,一轴转向架 (6) | 0.0048–0.060 | 0.0042–0.043 | 0.43–1.75 | 0–74/960 | 0–6/960 |
| 霍克曼,火车窗口 | 0.0065 | 0.017 | 2.56 | 9/885 | 0/885 |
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
  从盒子上的网格里取出装有的界限,从而扩大设计
  取消特性而不是默默地拓宽, `feature_study`
  拒绝以另一个分数生成窗口。
* 在窗口允许的探测器中询问限制因素; 离开盒子的探测器或
  限制声明域被跳过,没有算作满足,a
  任何探测器都无法探测
* 对不对称限制的相对耐受性是远远不够的。
  答案仍然必须旅行,所以`converges-to-exact-integral`也携带了.
  0.005:一旦模型在封闭式的5e-4之内,
  没有任何改进方向可供探测,而且标出它就是报告
  宽容而不是物理 生手的残骸最重
  探测器是0.12,所以地板花费 检查它没有什么用。
* 特征值是精确的封闭形式;这里没有匹配它的数据
  继续 如果封闭的形式是近似值(`maclaurin_correction`),
  `node_value`),其错误在注册地的出处中被说明——以及地点.
  目标本身没有封闭形式(鳍),特征也不能,这就是:
  以此设定通用基准。
* 组合的 Wilcoxon p 值来自 schema 1.1 计数折叠和一个合适的点数之前
  它们是独立的,在文物中保持连续性,
  它们应该与旁边的组合测试对齐。
* 组合式地平线为1 / (B +1),由B = 20000复制:一个完美的.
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

## 终到终成本和分配外一般化(E15C-11.

Everything above so far ran on cases whose truth is cheap. The E15C-11 benchmark
([report](../benchmarks/e15c_11_surrogate_cost_generalization.md),
JSON `benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json`) moves to
`e15c.panel-nonlinear` — patterned non-linear conduction on the unit square, where
the truth exists only as a Newton-converged FVM solve on a three-mesh ladder and the
leakage gate is the mechanical one: affine residual 0.0331 against the 0.02 floor,
so the physics arm carries no closed form by construction. Three arms (a fixed
DOE, single-fidelity GP-BO, multi-fidelity co-kriging BO) run on budgets billed in
fine-rung milliseconds, and every cell reports its cost split.

| @ 16 / 32 等量罚款 | 中间遗憾(K) | hit ≤ 0.5 K | 图像s | 适应 s | 决定S |
|---|---|---|---|---|---|
| 固定 DOE @ 16 | +0.748 | 1/4 | 2.7 | 0.0 | 0.0 |
| 固定 DOE @ 32 | +0.504 | 2/4 | 5.6 | 0.0 | 0.0 |
| BO @16 | +0.107 | 4/4 | 3.2 | 0.6 | 0.0 |
| BO @32 | +0.059 | 4/4 | 6.3 | 1.7 | 0.1 |
| 多功能 BO @ 16 | +0.171 | 4/4 | 3.2 | 10.2 | 0.4 |
| 多功能 BO @ 32 | +0.141 | 4/4 | 4.8 | 18.3 | 0.8 |

What the split says: counting high-fidelity evaluations would hide the dominant
line. The multi-fidelity campaign spends three to six times as much wall time
refitting the co-kriging chain as simulating, and its fit bill grows with the
budget; the single-fidelity GP pays only about a quarter of its simulation cost in
fitting, and wins the regret column at both budgets. The grouped paired tests
(Holm over the six-comparison family) do not separate the arms at four seeds per
cell. The regret baseline rebases to the best fine-rung observation anywhere in the
run — both BO arms beat the 192-row LHS plus pattern search, which moves the
optimum from 13.445 K to 13.273 K.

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

重现它( 区块拆分后, CPU- 时间限制仍可完成 ):

```
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part campaign
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part generalization
PYTHONPATH=src python benchmarks/bench_e15c_11_surrogate_cost_generalization.py \
    -o benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json --part assemble
```
