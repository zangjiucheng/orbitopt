# E15-04 物理知情特性:与原始输入对齐

40 Latin-hypercube points per case per seed in the window each feature set was derived over (fraction 0.25 of the distance from each contract's canonical inputs to its declared bounds), split 75%/25% into a training pool and an untouched test set, 5-fold cross-validation inside the pool only, 3 seeds per case. Both arms are the same rows: the raw arm is fitted in the contract's own inputs, the physics arm in the features registered for that output in `orbitopt.science.physics_features`, its target inverted back to the contract's unit before scoring. The 5 models are the default roster of `orbitopt.science.surrogates.default_models()`.

Every difference is `physics - raw`, so a negative median means the physics arm was better. The headline test is grouped (E15C-06): the mean difference per prior run — one model, one seed, one shared master sample — sign-flip tested with a bootstrap interval over runs, stated per case below. The Wilcoxon p-values are the older pooled statistic, two-sided signed-rank tests over the pooled paired differences of all 5 models: per-fold for the cross-validated RMSE, per held-out point for the out-of-fold absolute error; folds and points of one fit are correlated, so they are reported as descriptive only. *Violations* counts the probes across every model and seed whose residual exceeded the constraint's tolerance, and *unexplained* the subset the model's own 95 % interval did not span — a model that admits it is unsure where the physics is broken is a different failure from one that asserts it. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git 0217128, seed base 20261129, total 384 s.

## The four cases at a glance

| 大小写 | 产出(单位) | 特性 | 折叠对 | median CV RMSE Δ | 威尔科森p | 判决 | 超倍点 | 中间值 \|错误| Δ | OOF p | 原始侵犯行为 | 违反物理学 | 无法解释的原始 | 无法解释的物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `e15.heat-1d-steady` | `flux_left` (W/m^ 2 ). | `conduction_flux`, `generation_flux` | 75 | -57.94 | 5.28e-14 | 好点了 | 450 | -38.18 | 4.65e-75 | 145 | 4 | 29 | 0 |
| `e15.quadrature-sine` | `integral` (1) | `exact_integral`, `maclaurin_correction` | 75 | -0.1064 | 5.28e-14 | 好点了 | 450 | -0.04747 | 5.53e-75 | 133 | 0 | 0 | 0 |
| `e15.poisson-unit-square` | `u_center` (1) | `node_value`, `h_squared` | 75 | -0.0008729 | 2.7e-11 | 好点了 | 450 | -0.0005929 | 5.3e-34 | 43 | 0 | 0 | 0 |
| `e15.surrogate-hohmann-dv` | `dv_total`(公里/秒) | `log_ratio` | 75 | -0.000523 | 0.168 | 此样本大小没有差异 | 450 | -0.0001265 | 0.000189 | 9 | 0 | 0 | 0 |

每项研究都遵循:其特点和每项研究的论据、配对的准确性表、每项限制要求以及要求来自何处。

### 稳住1 -D导线,统一源,65-节点FDM-`e15.heat-1d-steady`

Fidelity `fdm-2nd`, output `flux_left` (W/m^2), 40 shared design points per seed inside a window of fraction 0.25 around the reference's canonical inputs, seeds 20261129, 20261130, 20261131, 5-fold cross-validation inside a training pool held out from a 25% test set.

两只手臂都安装在*相同行数*上:物理臂是以下特征中重新表达的原始样本,从来没有第二次样本,所以下面的每一个差异都是相同样本大小的差异. 折叠也是共享的,折叠换折叠.

#### 特点

| 特性 | 类型 | 表达式 | 维度 | 为什么 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `conduction_flux` | 养护 | `k * (T0 - T1) / L` | W/m^ 2 | 平稳的一维平衡的导电部分:当两个面孔在T0和T1被握住时,墙壁所携带的通量,并且里面没有产生任何东西. | 稳定热量方程d/dx(k dT/dx)=-q两次集成并叠加; 与合同的fdm -2在窗口角落对1e-9 W/m^ 2的忠诚度相对应 |
| `generation_flux` | 养护 | `q * L` | W/m^ 2 | 每个单元壁区产生的总热量,稳定平衡通过两个面孔发出的热量比例仅取决于面部温度;当面孔相等时,通量正好是其一半 | 相同平衡的整体形式: 通量 _左 +通量 _右 + q ** L = 0; 每个四面体温度剖面都精确复制. |

目标安装为`y`(所申报的差幅:合同的输出为观察到的,既不缩放也不转动);在计算以下任何错误之前,将预测反转至W/m^2。

本集的注解:仿照左壁通量,而不是合同的第一个产出T _中位值,因为通量在这两列中完全呈线性,而飞机中温则不是; 这两个特征是一个平衡的术语,所以违反平衡表现为它们之间的分歧

#### 精确度, 成对

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -72.66 W/m^2 [-82.95, -62.63] (bootstrap over runs), sign-flip p = 1.000e-04 → better. Per-point version over the same runs: mean -56.63 W/m^2 [-64.45, -49.13], p = 1.000e-04 → better.

与 E15-04 的连续性:在 75 折叠对上的集合 中位差(物理 - 原始)是 -57.94 W/m^ 2, Wilcoxon p = 5.280e-14;在 450 外角上的集合 中位绝对差是 -38.18 W/m^ 2, p = 4.650e-75. 这些集合的p值将每个折叠和点视为独立,仅作为描述性报告——上面的分组测试是引用的. 物理臂赢得75,75折叠对RMSE.

| 模型 | 种子 | CV RMSE 生 | CV RMSE physics | 折叠QQ | 折叠 p | OOF \|错误| Δ | OOF p | 测试 RMSE 生 | test RMSE physics | 适生(s) | 适应物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(内核=rbf,重启=3,全部安装). | 20261129 | 84.92 | 0.08497 | -96.65 | 0.0625 | -40.08 | 1.863e-09 | 21.53 | 9.596e-04 | 9.325 | 5.035 |
| gp(内核=matern 32,重启=3,全部安装). | 20261129 | 121.6 | 16.21 | -60.17 | 0.0625 | -19.48 | 4.657e-08 | 33.49 | 0.5828 | 5.881 | 6.051 |
| 多醇(度=2) | 20261129 | 90.14 | 4.055e-11 | -100.3 | 0.0625 | -39.71 | 1.863e-09 | 56.26 | 2.878e-11 | 0.05913 | 0.02742 |
| 多边山脊(度=3,脊=0.001). | 20261129 | 100.1 | 6.3 | -53.69 | 0.0625 | -48.7 | 1.863e-09 | 75.05 | 1.893 | 0.04159 | 0.007837 |
| 多元拉索(度=3,拉索=0.01) | 20261129 | 61.95 | 0.01754 | -62.01 | 0.0625 | -43.27 | 1.863e-09 | 50.39 | 0.009059 | 16.95 | 0.5073 |
| gp(内核=rbf,重启=3,全部安装). | 20261130 | 58.15 | 0.01814 | -50.83 | 0.0625 | -26.96 | 1.863e-09 | 22.51 | 0.01868 | 15.73 | 9.12 |
| gp(内核=matern 32,重启=3,全部安装). | 20261130 | 91.9 | 7.496 | -55.53 | 0.0625 | -52.78 | 1.863e-09 | 34.27 | 2.114 | 13.39 | 7.294 |
| 多醇(度=2) | 20261130 | 117.6 | 4.444e-11 | -113.2 | 0.0625 | -64.66 | 1.863e-09 | 26.92 | 3.025e-11 | 0.1029 | 0.03337 |
| 多边山脊(度=3,脊=0.001). | 20261130 | 116.9 | 5.151 | -87.04 | 0.0625 | -36.77 | 3.725e-09 | 38.04 | 6.187 | 0.1292 | 0.03746 |
| 多元拉索(度=3,拉索=0.01) | 20261130 | 60.15 | 0.01474 | -57.94 | 0.0625 | -40.54 | 1.863e-09 | 21.31 | 0.01347 | 15.88 | 0.1104 |
| gp(内核=rbf,重启=3,全部安装). | 20261131 | 42.97 | 0.2356 | -23 | 0.0625 | -18.97 | 1.863e-09 | 34.85 | 9.891e-04 | 8.107 | 4.469 |
| gp(内核=matern 32,重启=3,全部安装). | 20261131 | 98 | 22.74 | -62.45 | 0.0625 | -26.23 | 5.588e-09 | 32.57 | 0.492 | 18.2 | 8.824 |
| 多醇(度=2) | 20261131 | 48.18 | 4.511e-11 | -48.24 | 0.0625 | -37.24 | 1.863e-09 | 73.82 | 6.142e-11 | 0.08936 | 0.02635 |
| 多边山脊(度=3,脊=0.001). | 20261131 | 108.7 | 13.3 | -96.55 | 0.0625 | -52.91 | 3.539e-08 | 88.74 | 2.283 | 0.05334 | 0.02075 |
| 多元拉索(度=3,拉索=0.01) | 20261131 | 51.92 | 0.01542 | -52.78 | 0.0625 | -35.05 | 1.863e-09 | 66.06 | 0.01218 | 26.7 | 0.2293 |

#### 预测的物理一致性

每个约束都由同一个探测器行——训练设计——要求,并在输出单位中得分. *解释*是模型自己的95%间隔的侵犯子集:一个模型表示这里的物理断裂位置不确定不是故障模式.

| 约束 | 类型 | 探测器 | 原始侵犯行为 | 原始解释 | 物理侵犯 | 物理解释 | 最差的剩余未加工 | 最坏的残余物理学 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 墙面平衡 | 养护 | 440 | 134 | 105 | 4 | 4 | 259.7 | 31.03 |
| 流落与生成 | 单曲 | 900 | 11 | 11 | 0 | 0 | 17.15 | 0 |

每项限制所声称的是什么,以及该要求来自何处:

| 约束 | 类型 | 语句 | 来源 | 宽容 |
| --- | --- | --- | --- | --- |
| 墙面平衡 | 养护 | 在一个设计上和同一个设计上,T0和T1互换,两个左壁通量和-q ** L(W/m^2),因为留下一个左面的是进入另一个右面的东西,一代必须离开某个地方. | 墙上稳定平衡的组成部分;用合同本身在窗口角落的模拟器测量,剩余1.4e-10 W/m^ 2 | 1e-06绝对数+0.01相对数 |
| 流落与生成 | 单曲 | 固定 L 时提高体积源 q 降低左壁通量: 壁叶通过右面产生更多的热量, 因此通量 _ 左向下移动 | d flux_left / d q = -L/2 exactly; the window's smallest L is 0.75 m and a 5% step in q is 25 W/m^3, so the physics guarantees a drop of at least 9.38 W/m^2, and the 2.5 W/m^2 tolerance below is a quarter of that guarantee | 2.5绝对数+0相对数 |

Across the study: the raw arm violated 145 of 670 probes (29 not covered by its own interval), the physics arm 4 of 670 (0 unexplained).



### 对确切组成部分的罪恶的综合四分法——`e15.quadrature-sine`

Fidelity `trapezoid`,输出`integral`(1),40在参考方舟输入量周围的分数0.25的窗口内共享每个种子的设计点,种子20261132,20261133,20261134,5——在从25%的测试集中举行的训练池内进行翻倍的交叉验证.

两只手臂都安装在*相同行数*上:物理臂是以下特征中重新表达的原始样本,从来没有第二次样本,所以下面的每一个差异都是相同样本大小的差异. 折叠也是共享的,折叠换折叠.

#### 特点

| 特性 | 类型 | 表达式 | 维度 | 为什么 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `exact_integral` | 不对称 | `cos(a) - cos(b)` | 1 | n - > 复合tapezoid规则的无限限值,适配的响应必须随着n的增大而接近;每一次小组计数响应都是对其的扰动 | antiderivative of sin over [a, b]; the contract's own analytical reference is the same expression at its canonical inputs |
| `maclaurin_correction` | 不对称 | `(cos(a) - cos(b)) * (b - a)^2 / n^2` | 1 | the leading discretisation error of the trapezoid rule is h^2/12 * (f'(b) - f'(a)), and for f = sin that is exactly -1/12 times this column, so the fitted response is the exact integral less this column over twelve plus O(n^-4) | Euler-Maclaurin 汇总公式,第一个校正期限;合同的tapezoid忠贞度的剩余值为1.2e-7,大于窗口中的40随机设计值 |

目标安装为`y`(按申报的差数:观察合同的输出,既不缩放也不转动);在计算以下任何错误之前,将预测反转至1。

本集的注解: 窗口的 b 范围横跨 pi, 所以组件不是整个框的 b 中的单调; 单调限制 是这样说的, 并把自己限制在 b = pi 而不是报告虚假的违反

#### 精确度, 成对

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -0.1146 1 [-0.1547, -0.07474] (bootstrap over runs), sign-flip p = 1.000e-04 → better. Per-point version over the same runs: mean -0.08718 1 [-0.117, -0.05687], p = 1.000e-04 → better.

与 E15-04 的连续性:在 75 折叠对上的集合 中位差(物理 - 原始)为 -0.1064 1 , Wilcoxon p = 5.280e-14 ;在 450 外点上的集合 中位绝对差为 -0.04747 1 , p = 5.529e-75 。 这些集合的p值将每个折叠和点视为独立,仅作为描述性报告——上面的分组测试是引用的. 物理臂赢得75,75折叠对RMSE.

| 模型 | 种子 | CV RMSE 生 | CV RMSE physics | 折叠QQ | 折叠 p | OOF \|错误| Δ | OOF p | 测试 RMSE 生 | test RMSE physics | 适生(s) | 适应物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(内核=rbf,重启=3,全部安装). | 20261132 | 0.01894 | 1.803e-05 | -0.005365 | 0.0625 | -0.004836 | 1.863e-09 | 0.008034 | 1.779e-06 | 3.563 | 4.756 |
| gp(内核=matern 32,重启=3,全部安装). | 20261132 | 0.06967 | 0.00424 | -0.02315 | 0.0625 | -0.0183 | 1.863e-08 | 0.08236 | 0.003123 | 13.96 | 7.479 |
| 多醇(度=2) | 20261132 | 0.1181 | 4.287e-09 | -0.1044 | 0.0625 | -0.05906 | 1.863e-09 | 0.1526 | 3.471e-09 | 0.007096 | 0.008058 |
| 多边山脊(度=3,脊=0.001). | 20261132 | 0.2566 | 0.006022 | -0.1711 | 0.0625 | -0.09969 | 1.863e-09 | 0.2216 | 0.01119 | 0.007492 | 0.007024 |
| 多元拉索(度=3,拉索=0.01) | 20261132 | 0.1619 | 0.01136 | -0.1372 | 0.0625 | -0.1098 | 5.588e-09 | 0.1792 | 0.01233 | 0.1323 | 0.009896 |
| gp(内核=rbf,重启=3,全部安装). | 20261133 | 0.006864 | 6.530e-05 | -0.003612 | 0.0625 | -0.002942 | 1.863e-09 | 0.002175 | 2.351e-06 | 5.448 | 4.543 |
| gp(内核=matern 32,重启=3,全部安装). | 20261133 | 0.04139 | 0.00501 | -0.03893 | 0.0625 | -0.01925 | 3.725e-09 | 0.03891 | 4.909e-04 | 7.185 | 6.754 |
| 多醇(度=2) | 20261133 | 0.1347 | 2.860e-09 | -0.121 | 0.0625 | -0.08858 | 1.863e-09 | 0.1582 | 4.977e-09 | 0.007098 | 0.007735 |
| 多边山脊(度=3,脊=0.001). | 20261133 | 0.241 | 0.006942 | -0.2334 | 0.0625 | -0.07764 | 1.863e-09 | 0.2584 | 0.002988 | 0.007794 | 0.007504 |
| 多元拉索(度=3,拉索=0.01) | 20261133 | 0.1779 | 0.01067 | -0.1408 | 0.0625 | -0.141 | 1.863e-09 | 0.1862 | 0.009664 | 0.3774 | 0.008868 |
| gp(内核=rbf,重启=3,全部安装). | 20261134 | 0.01709 | 3.484e-05 | -0.01714 | 0.0625 | -0.004222 | 3.725e-09 | 0.003473 | 1.012e-05 | 6.848 | 5.02 |
| gp(内核=matern 32,重启=3,全部安装). | 20261134 | 0.05844 | 0.001418 | -0.04771 | 0.0625 | -0.01657 | 1.863e-09 | 0.04241 | 0.00155 | 8.835 | 8.582 |
| 多醇(度=2) | 20261134 | 0.1226 | 1.895e-09 | -0.1104 | 0.0625 | -0.06117 | 1.863e-09 | 0.09339 | 7.414e-09 | 0.009671 | 0.009795 |
| 多边山脊(度=3,脊=0.001). | 20261134 | 0.2582 | 0.005498 | -0.1697 | 0.0625 | -0.091 | 3.725e-09 | 0.1341 | 0.004337 | 0.01136 | 0.0125 |
| 多元拉索(度=3,拉索=0.01) | 20261134 | 0.2234 | 0.01033 | -0.201 | 0.0625 | -0.1518 | 1.863e-09 | 0.1628 | 0.01193 | 0.5255 | 0.01206 |

#### 预测的物理一致性

每个约束都由同一个探测器行——训练设计——要求,并在输出单位中得分. *解释*是模型自己的95%间隔的侵犯子集:一个模型表示这里的物理断裂位置不确定不是故障模式.

| 约束 | 类型 | 探测器 | 原始侵犯行为 | 原始解释 | 物理侵犯 | 物理解释 | 最差的剩余未加工 | 最坏的残余物理学 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 正弦标线 | 绑定 | 900 | 3 | 3 | 0 | 0 | 0.09903 | 0 |
| 整体增长和上限 | 单曲 | 470 | 0 | 0 | 0 | 0 | 0.00512 | 0 |
| 组合到正 | 不对称 | 480 | 130 | 130 | 0 | 0 | 0.3104 | 0.002383 |

每项限制所声称的是什么,以及该要求来自何处:

| 约束 | 类型 | 语句 | 来源 | 宽容 |
| --- | --- | --- | --- | --- |
| 正弦标线 | 绑定 | |构成部分| <= |b - a 职等|: trappezoid sum 以正面板宽度加权节点值,总和小于 |b - a 职等|,以及 |罪恶| 永远不能超过一个 | |罪恶| <= 1 and the trapezoid weights h*(1, 2, ..., 2, 1)/2 with h = (b - a)/n | 0绝对数+0相对数 |
| 整体增长和上限 | 单曲 | 在a被固定时提高上限 b 提高元件, 对于 b 至 pi , 当整数仍然为正数; 过去 pi , 累积区域反转, 所以不询问交叉 pi 的探测器 | d/da.db 的精确元件是 -cos(b),它至少是 +0.707 超过窗口的 b 范围;一个 5 % b 的步数是 0.0785 rad,所以保证至少是 0.055 的上升,容忍度是它的四分之一. | 0.015绝对数+0相对数 |
| 组合到正 | 不对称 | 使用 a 和 b , 使用 16 的面板必须比以前更接近 cos(a) - cos(b) 的预测, 因为 trapezoid 错误是 O(n^ -2 ) , 它的标志被端点衍生物固定在这个窗口上 | composite trapezoid error -h^2/12 * (f'(b) - f'(a)) with O(h^4) remainder; the step is a sixteenth of the window's n range so the pair spans a real refinement. The absolute floor is 0.25% of the canonical integral: the relative tolerance alone is a fraction of how far the coarser prediction still sits from the limit, so it shrinks to nothing as a model gets accurate, and a residual of 5e-4 would be called a violation of a claim that is true to within rounding. Raw-arm residuals here run to 0.12, twenty times the floor | 0.005绝对数+0.05相对数 |

Across the study: the raw arm violated 133 of 925 probes (0 not covered by its own interval), the physics arm 0 of 925 (0 unexplained).



### 单位方形上制造的Poisson解码器,直接DST —`e15.poisson-unit-square`

Fidelity `dst-direct`,输出`u_center`(1),40在参考方舟输入量周围的分数0.25的窗口内共享每个种子的设计点,种子20261135,20261136,20261137,5——在从25%的测试集中举行的训练池内进行翻倍的交叉验证.

两只手臂都安装在*相同行数*上:物理臂是以下特征中重新表达的原始样本,从来没有第二次样本,所以下面的每一个差异都是相同样本大小的差异. 折叠也是共享的,折叠换折叠.

#### 特点

| 特性 | 类型 | 表达式 | 维度 | 为什么 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `node_value` | 对称 | `1 if n is odd else cos(pi / (2 * (n + 1)))^2` | 1 | what the exact solution sin(pi*x) sin(pi*y) is worth at the node the output samples. With an odd n the grid is reflection-symmetric about the centre and has a node exactly on the peak, so that node is worth 1; with an even n the nearest nodes straddle the peak and are worth cos^2(pi*h/2) each. The output's sawtooth in n is this symmetry change, and this column carries it | 合同本身的参考解决方案在采样节点 x = y = 0.5(odd n)或 x = y = 0.5 - + h/ 2(even n),其中h = 1 / (n + 1) |
| `h_squared` | 不对称 | `(1 / (n + 1))^2` | 1 | 第二顺序的光碟化本身的小参数:离散溶液与制造的溶液不同,这时是一个有界限的系数,因此,节点_值将固定在节点所在位置。 | the measured defect is 0.82 * h^2 across the whole window to two significant figures, at both parities: the coefficient is the discrete eigenvalue's own O(h^2) error |

目标安装为`y`(按申报的差数:观察合同的输出,既不缩放也不转动);在计算以下任何错误之前,将预测反转至1。

本集的注解: 原始响应是n中的锯齿, 且不包含其多名性是诚实的; n的等价是网格的对称属性, 这就是为什么节点_值被登记为对称特性, 以及两个的趋同约束步骤

#### 精确度, 成对

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -8.840e-04 1 [-0.001197, -5.813e-04] (bootstrap over runs), sign-flip p = 6.000e-04 → better. Per-point version over the same runs: mean -7.362e-04 1 [-0.001055, -4.376e-04], p = 6.000e-04 → better.

与 E15-04 的连续性:在 75 折叠对上的集合 中位差(物理 - 原始)为 -8.729e-04 1 , Wilcoxon p = 2.697e-11 ;在 450 外点上的集合 中位绝对差为 -5.929e-04 1 , p = 5.302e-34 。 这些集合的p值将每个折叠和点视为独立,仅作为描述性报告——上面的分组测试是引用的. 物理臂赢得56,75折叠对RMSE.

| 模型 | 种子 | CV RMSE 生 | CV RMSE physics | 折叠QQ | 折叠 p | OOF \|错误| Δ | OOF p | 测试 RMSE 生 | test RMSE physics | 适生(s) | 适应物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(内核=rbf,重启=3,全部安装). | 20261135 | 4.621e-04 | 2.876e-08 | -3.947e-04 | 0.125 | 5.370e-09 | 0.05708 | 6.238e-04 | 2.823e-09 | 3.905 | 2.856 |
| gp(内核=matern 32,重启=3,全部安装). | 20261135 | 4.749e-04 | 2.045e-06 | -3.998e-04 | 0.125 | 5.317e-11 | 0.1204 | 6.490e-04 | 3.649e-10 | 4.748 | 2.87 |
| 多醇(度=2) | 20261135 | 0.001502 | 2.142e-10 | -0.001536 | 0.0625 | -0.001299 | 1.729e-06 | 0.001303 | 3.867e-10 | 0.005486 | 0.009384 |
| 多边山脊(度=3,脊=0.001). | 20261135 | 0.001463 | 8.632e-07 | -0.001526 | 0.0625 | -0.001237 | 1.729e-06 | 0.001318 | 7.046e-07 | 0.005573 | 0.007871 |
| 多元拉索(度=3,拉索=0.01) | 20261135 | 0.001465 | 0.001465 | 0 | — | 0 | — | 0.001159 | 0.001159 | 0.004805 | 0.008325 |
| gp(内核=rbf,重启=3,全部安装). | 20261136 | 7.626e-04 | 1.108e-07 | -6.039e-04 | 0.125 | 4.045e-09 | 0.3709 | 3.887e-04 | 5.108e-09 | 3.178 | 3.865 |
| gp(内核=matern 32,重启=3,全部安装). | 20261136 | 7.888e-04 | 7.483e-06 | -6.239e-04 | 0.125 | 2.971e-11 | 0.3933 | 4.068e-04 | 1.023e-06 | 3.706 | 3.686 |
| 多醇(度=2) | 20261136 | 0.001535 | 2.397e-10 | -0.001496 | 0.0625 | -0.001448 | 1.729e-06 | 0.001294 | 6.197e-11 | 0.005749 | 0.008757 |
| 多边山脊(度=3,脊=0.001). | 20261136 | 0.001586 | 1.307e-06 | -0.001472 | 0.0625 | -0.001466 | 1.729e-06 | 0.001322 | 8.254e-07 | 0.004796 | 0.01378 |
| 多元拉索(度=3,拉索=0.01) | 20261136 | 0.001385 | 0.001385 | 0 | — | 0 | — | 0.001229 | 0.001229 | 0.01035 | 0.01914 |
| gp(内核=rbf,重启=3,全部安装). | 20261137 | 9.533e-04 | 1.153e-07 | -8.729e-04 | 0.0625 | 2.073e-09 | 0.102 | 9.114e-12 | 1.523e-08 | 4.961 | 2.873 |
| gp(内核=matern 32,重启=3,全部安装). | 20261137 | 9.829e-04 | 2.646e-05 | -8.912e-04 | 0.0625 | 7.194e-14 | 0.08586 | 8.094e-12 | 9.812e-11 | 4.137 | 5.181 |
| 多醇(度=2) | 20261137 | 0.00171 | 2.373e-10 | -0.001387 | 0.0625 | -0.00122 | 1.730e-06 | 0.001352 | 1.609e-10 | 0.01445 | 0.0373 |
| 多边山脊(度=3,脊=0.001). | 20261137 | 0.001756 | 2.037e-06 | -0.00139 | 0.0625 | -0.001277 | 1.730e-06 | 0.001371 | 7.765e-07 | 0.008615 | 0.008377 |
| 多元拉索(度=3,拉索=0.01) | 20261137 | 0.001382 | 0.001382 | 0 | — | 0 | — | 0.001359 | 0.001359 | 0.004797 | 0.02665 |

测试栏上的记号:每个种子最多10测试栏坐落在一个设计点上,这个设计点也位于训练池中——鲜明的行,同点,一个整数输入抽样到很少的级别. 两只手臂都膨胀得如此之多,所以上面的差别是存在的,而绝对测试数字却是乐观的.

#### 预测的物理一致性

每个约束都由同一个探测器行——训练设计——要求,并在输出单位中得分. *解释*是模型自己的95%间隔的侵犯子集:一个模型表示这里的物理断裂位置不确定不是故障模式.

| 约束 | 类型 | 探测器 | 原始侵犯行为 | 原始解释 | 物理侵犯 | 物理解释 | 最差的剩余未加工 | 最坏的残余物理学 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 离散最大原则 | 绑定 | 900 | 0 | 0 | 0 | 0 | 0 | 0 |
| 组合对一 | 不对称 | 760 | 43 | 43 | 0 | 0 | 2.432e-04 | 0 |

每项限制所声称的是什么,以及该要求来自何处:

| 约束 | 类型 | 语句 | 来源 | 宽容 |
| --- | --- | --- | --- | --- |
| 离散最大原则 | 绑定 | 0 < u _ 中心<=1.002 : 强迫是无阳性的,零 Dirichlet 数据,因此离散溶液通过最大原理是正的,它所取样的节点不能超过光碟化本身的基值缺陷超过1的连续最大值. | M-矩阵的离散最大原理;比值是测量的,而不是猜测的 - 模拟器自己在窗口上最差的值是1.00122在最短的奇格格,对1.002的束缚 | 0绝对数+0相对数 |
| 组合对一 | 不对称 | 添加两个节点后,中心值必须比它更接近1. 步骤是两个,而不是一个,因为一个节点改变 节点被采样,而是一个不同的实验;随着持平 方法是二阶和单调 | 在窗口网格水平上的模拟器上测量: |u _中心 - 1| falls monotonically within each parity class, from 1.22e-3 at n = 25 to 5.14e-4 at n = 39 on the odd branch and from 2.63e-3 at n = 24 to 1.08e-3 at n = 38 on the even branch | 0绝对数+0.25相对数 |

Across the study: the raw arm violated 43 of 830 probes (0 not covered by its own interval), the physics arm 0 of 830 (0 unexplained).



### 霍赫曼三角洲五号的-5元模,精确参考——`e15.surrogate-hohmann-dv`

Fidelity `polyfit-5`,输出`dv_total`(公里/秒),40在参考方舟输入的零分0.25的窗口内共享每个种子的设计点数,种子20261138,20261139,20261140,5-在25%的测试集中进行双倍交叉验证.

两只手臂都安装在*相同行数*上:物理臂是以下特征中重新表达的原始样本,从来没有第二次样本,所以下面的每一个差异都是相同样本大小的差异. 折叠也是共享的,折叠换折叠.

#### 特点

| 特性 | 类型 | 表达式 | 维度 | 为什么 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `log_ratio` | 无尺寸组 | `log10(r2 / r1)` | 1 | the transfer is a function of the two radii only through their ratio once the speed scale is taken out, so the ratio - in log, because the physics is a power law in it and the window spans a factor two - is the whole design space | the contract's metamodel is itself a degree-5 polynomial in log10(r2/r1), and the Hohmann formula it stands in for is homogeneous of degree -1/2 in length |

目标装配为`dv_total / sqrt(mu / r1)`(dimension 1 :将三角洲-v的总速度除以初始半径的圆形速度,将问题唯一的剩余速度尺度剥离,留下一个仅取决于比例的数字;装配原始,相同的响应仍然带有一个sqrt(1 /r 1 ),设计矩阵无法表示);在计算以下任何错误之前,将预测反转至公里/秒.

本集的注释: 一个特性和一个响应缩放,取自问题的同质性: 元模型在循环速度被分割后, 仅是一个比例函数, 所以任何第二个输入列只会是差异

#### 精确度, 成对

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is 0.008627 km/s [-0.001416, 0.01903] (bootstrap over runs), sign-flip p = 0.2467 → no difference at this sample size. Per-point version over the same runs: mean 0.007757 km/s [-0.001166, 0.01703], p = 0.2467 → no difference at this sample size.

与 E15-04 的连续性:在 75 折叠对上的集合 中位差(物理 - 原始)为 -5.230e-04 km/s, Wilcoxon p = 0.1681;在 450 的外点上的集合 绝对差为 -1.265e-04 km/s, p = 1.891e-04. 这些集合的p值将每个折叠和点视为独立,仅作为描述性报告——上面的分组测试是引用的. 物理臂赢得56,75折叠对RMSE.

| 模型 | 种子 | CV RMSE 生 | CV RMSE physics | 折叠QQ | 折叠 p | OOF \|错误| Δ | OOF p | 测试 RMSE 生 | test RMSE physics | 适生(s) | 适应物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp(内核=rbf,重启=3,全部安装). | 20261138 | 8.222e-05 | 1.652e-05 | -4.386e-05 | 0.0625 | -1.653e-05 | 1.863e-08 | 4.148e-05 | 5.542e-07 | 7.317 | 3.42 |
| gp(内核=matern 32,重启=3,全部安装). | 20261138 | 0.005143 | 0.003982 | -0.001427 | 0.0625 | -6.458e-04 | 1.863e-09 | 0.004235 | 4.437e-04 | 9.564 | 4.913 |
| 多醇(度=2) | 20261138 | 0.004042 | 0.00169 | -0.00181 | 0.0625 | -0.00147 | 2.552e-07 | 0.004141 | 9.634e-04 | 0.0154 | 0.01137 |
| 多边山脊(度=3,脊=0.001). | 20261138 | 0.006438 | 0.005901 | -0.002923 | 0.3125 | -0.002235 | 5.055e-04 | 0.009449 | 0.002851 | 0.01552 | 0.01413 |
| 多元拉索(度=3,拉索=0.01) | 20261138 | 0.02544 | 0.07756 | 0.04512 | 0.0625 | 0.04379 | 8.009e-08 | 0.03515 | 0.09202 | 0.02986 | 0.0145 |
| gp(内核=rbf,重启=3,全部安装). | 20261139 | 1.203e-04 | 4.317e-06 | -1.006e-04 | 0.0625 | -1.957e-05 | 1.863e-09 | 2.302e-05 | 9.987e-07 | 4.375 | 3.086 |
| gp(内核=matern 32,重启=3,全部安装). | 20261139 | 0.004046 | 0.001337 | -0.002368 | 0.0625 | -2.961e-04 | 1.863e-09 | 5.181e-04 | 7.126e-06 | 5.129 | 3.757 |
| 多醇(度=2) | 20261139 | 0.00299 | 0.001204 | -0.001348 | 0.0625 | -0.001181 | 4.422e-06 | 0.003033 | 7.530e-04 | 0.02331 | 0.006896 |
| 多边山脊(度=3,脊=0.001). | 20261139 | 0.00438 | 0.003738 | -0.002347 | 0.625 | -4.205e-04 | 0.1772 | 0.00404 | 0.001685 | 0.005701 | 0.007079 |
| 多元拉索(度=3,拉索=0.01) | 20261139 | 0.02854 | 0.07756 | 0.04422 | 0.0625 | 0.03898 | 5.974e-06 | 0.01643 | 0.075 | 0.007977 | 0.006865 |
| gp(内核=rbf,重启=3,全部安装). | 20261140 | 9.409e-05 | 3.355e-06 | -3.571e-05 | 0.0625 | -1.980e-05 | 9.313e-09 | 4.928e-05 | 2.984e-06 | 7.111 | 3.317 |
| gp(内核=matern 32,重启=3,全部安装). | 20261140 | 0.004171 | 7.085e-04 | -8.886e-04 | 0.0625 | -4.450e-04 | 8.009e-08 | 0.001697 | 8.466e-05 | 6.496 | 5.014 |
| 多醇(度=2) | 20261140 | 0.003373 | 0.001011 | -0.001673 | 0.0625 | -0.001824 | 3.856e-07 | 0.002933 | 7.564e-04 | 0.00691 | 0.007796 |
| 多边山脊(度=3,脊=0.001). | 20261140 | 0.006674 | 0.003599 | -0.002493 | 0.1875 | -0.001835 | 0.01205 | 0.005666 | 0.002608 | 0.009402 | 0.009245 |
| 多元拉索(度=3,拉索=0.01) | 20261140 | 0.0254 | 0.07802 | 0.05888 | 0.0625 | 0.04279 | 1.639e-07 | 0.02595 | 0.07589 | 0.01117 | 0.009704 |

#### 预测的物理一致性

每个约束都由同一个探测器行——训练设计——要求,并在输出单位中得分. *解释*是模型自己的95%间隔的侵犯子集:一个模型表示这里的物理断裂位置不确定不是故障模式.

| 约束 | 类型 | 探测器 | 原始侵犯行为 | 原始解释 | 物理侵犯 | 物理解释 | 最差的剩余未加工 | 最坏的残余物理学 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 自我缩放 | 对称 | 740 | 9 | 9 | 0 | 0 | 0.0589 | 5.840e-08 |
| dv-grows- with-target-radius (英语). | 单曲 | 900 | 0 | 0 | 0 | 0 | 0 | 0 |

每项限制所声称的是什么,以及该要求来自何处:

| 约束 | 类型 | 语句 | 来源 | 宽容 |
| --- | --- | --- | --- | --- |
| 自我缩放 | 对称 | 以 f 乘以 f^ -1 / 2 来缩放两种光度, 因为重力加两个光度本身没有长度尺度 | 霍赫曼公式的均匀性;模拟器本身的无维数答案对4.3e-16相对无变,所以模型的任何漂移报告都是模型的,而不是问题所在. | 0绝对数+0.01相对数 |
| dv-grows- with-target-radius (英语). | 单曲 | 提高目标半径 r 2 在固定 r 1 提高总三角洲-v, 最高 r 2 /r 1 = 11.5 : 霍赫曼成本峰值接近 11.94, 此窗口只达到 7.89, 但探测器也检查了这个比例,所以索赔从未经过峰值测试. | d dv_total / d r2 > 0 for r2/r1 below the maximum; a 5% step in r2 is 1054 km and the guaranteed rise over the window is 9.14e-3 km/s, of which the tolerance is a quarter | 0.0025绝对数+0相对数 |

Across the study: the raw arm violated 9 of 820 probes (0 not covered by its own interval), the physics arm 0 of 820 (0 unexplained).
