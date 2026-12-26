# E15-04物理通晓特性:与原始输入对接

40 Latin-hypercube points per case per seed in the window each feature set was derived over (fraction 0.25 of the distance from each contract's canonical inputs to its declared bounds), split 75%/25% into a training pool and an untouched test set, 5-fold cross-validation inside the pool only, 3 seeds per case. Both arms are the same rows: the raw arm is fitted in the contract's own inputs, the physics arm in the features registered for that output in `orbitopt.science.physics_features`, its target inverted back to the contract's unit before scoring. The 5 models are the default roster of `orbitopt.science.surrogates.default_models()`.

Every difference is `physics - raw`, so a negative median means the physics arm was better. The headline test is grouped (E15C-06): the mean difference per prior run — one model, one seed, one shared master sample — sign-flip tested with a bootstrap interval over runs, stated per case below. The Wilcoxon p-values are the older pooled statistic, two-sided signed-rank tests over the pooled paired differences of all 5 models: per-fold for the cross-validated RMSE, per held-out point for the out-of-fold absolute error; folds and points of one fit are correlated, so they are reported as descriptive only. *Violations* counts the probes across every model and seed whose residual exceeded the constraint's tolerance, and *unexplained* the subset the model's own 95 % interval did not span — a model that admits it is unsure where the physics is broken is a different failure from one that asserts it. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git 0217128, seed base 20261129, total 384 s.

## 四个案件一目了然

| 大小写 | 产出(单位) | 特性 | 折叠对 | 中位数 CV RMSEΔ. | 威尔克逊p | 判决 | 除数点 | 中间值\|错误| Δ | OOF p | 未经证实的侵犯行为 | 违反物理学 | 未解释的原始 | 无法解释的物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `e15.heat-1d-steady` | `flux_left` (W/m^ 2). | `conduction_flux`, `generation_flux` | 75 | -57.94 | 5.28e-14 | 比较好 | 450 | -38.18 | 4.65e-75 | 145 | 4 | 29 | 0 |
| `e15.quadrature-sine` | `integral` (1) | `exact_integral`, `maclaurin_correction` | 75 | -0.1064 | 5.28e-14 | 比较好 | 450 | -0.04747 | 5.53e-75 | 133 | 0 | 0 | 0 |
| `e15.poisson-unit-square` | `u_center` (1) | `node_value`, `h_squared` | 75 | -0.0008729 | 2.7e-11 | 比较好 | 450 | -0.0005929 | 5.3e-34 | 43 | 0 | 0 | 0 |
| `e15.surrogate-hohmann-dv` | `dv_total` (公里/秒) | `log_ratio` | 75 | -0.000523 | 0.168 | 样本大小没有差别 | 450 | -0.0001265 | 0.000189 | 9 | 0 | 0 | 0 |

每项研究如下:其特点和每项研究的论据、配对准确性表、每项限制要求以及要求来自何处。

### 稳住1 -D导出,统一源,65-节点FDM-`e15.heat-1d-steady`

Fidelity `fdm-2nd`,出品`flux_left` (W/m^ 2),40 在参考方的罐头输入的分数0.25的窗口内每个种子共享设计分数,种子20261129,20261130,20261131,5-从25%的测试集中取出一个训练池内的双倍交叉验证.

两只手臂都装入了*相同行数*:物理臂是以下特征中重新表达的原始样本,从不出现第二次样本,所以下方的每一个差异都是相同样本大小的差异. 折叠也是共享的,折叠表示折叠.

#### 特点

| 特性 | 类型 | 表达式 | 维度 | 为什么 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `conduction_flux` | 养护 | `k * (T0 - T1) / L` | W/m^ 2 | 平稳一维平衡的导电部分:当两面相持于T0和T1时,墙上所携带的通量,并且里面没有产生出任何东西. | steady heat equation d/dx(k dT/dx) = -q integrated twice and superposed; verified against the contract's fdm-2nd fidelity to 1e-9 W/m^2 at the window's corners |
| `generation_flux` | 养护 | `q * L` | W/m^ 2 | 每个单元壁区产生的总热量,稳定平衡通过两个面相发出,其比例仅取决于面相温度;当面相相等时,通量正好是一半 | integral form of the same balance: flux_left + flux_right + q*L = 0; exact for every quadratic temperature profile the discretisation reproduces |

目标被安装为`y`(所申报的差分:合同的输出如所观察到,既不缩放也不转动);在计算出以下任何错误之前,预测值被倒转至W/m^2.

本集的注解: 以左壁通量为模型,而不是合同的第一个输出 T _中位,因为通量在这两列中完全是线性的而飞机中温则不是; 两个特征是一个平衡的条件,所以违反平衡显示为它们之间的分歧

#### 精确度, 成对

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -72.66 W/m^2 [-82.95, -62.63] (bootstrap over runs), sign-flip p = 1.000e-04 → better. Per-point version over the same runs: mean -56.63 W/m^2 [-64.45, -49.13], p = 1.000e-04 → better.

E15-04:75相叠对相接的连续性,中位差(物理-生)为-57.94 W/m^ 2;Wilcoxon p=5.280e-14; 450出出分数 中位绝对差为-38.18 W/m^2,p=4.650e-75. 这些集合的p-值将每个折叠和点视为独立,仅作为描述性报告——上面的分组测试是引用的. 物理臂赢得了75,75折叠对RMSE.

| 模型 | 种子 | CV RMSE生地 | CV RMSE physics | 折叠 | 折叠 p | OOF \|错误| Δ | OOF p | 测试 RMSE生 | RMSE物理 | 装入生(s) | 适应物理(s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261129 | 84.92 | 0.08497 | -96.65 | 0.0625 | -40.08 | 1.863e-09 | 21.53 | 9.596e-04 | 9.325 | 5.035 |
| gp(内核=matern 32,重启=3,全部安装). | 20261129 | 121.6 | 16.21 | -60.17 | 0.0625 | -19.48 | 4.657e-08 | 33.49 | 0.5828 | 5.881 | 6.051 |
| 多醇(度=2) | 20261129 | 90.14 | 4.055e-11 | -100.3 | 0.0625 | -39.71 | 1.863e-09 | 56.26 | 2.878e-11 | 0.05913 | 0.02742 |
| 多边山脊(度=3;脊=0.001; | 20261129 | 100.1 | 6.3 | -53.69 | 0.0625 | -48.7 | 1.863e-09 | 75.05 | 1.893 | 0.04159 | 0.007837 |
| 多元拉索(度=3,拉索=0.01) | 20261129 | 61.95 | 0.01754 | -62.01 | 0.0625 | -43.27 | 1.863e-09 | 50.39 | 0.009059 | 16.95 | 0.5073 |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261130 | 58.15 | 0.01814 | -50.83 | 0.0625 | -26.96 | 1.863e-09 | 22.51 | 0.01868 | 15.73 | 9.12 |
| gp(内核=matern 32,重启=3,全部安装). | 20261130 | 91.9 | 7.496 | -55.53 | 0.0625 | -52.78 | 1.863e-09 | 34.27 | 2.114 | 13.39 | 7.294 |
| 多醇(度=2) | 20261130 | 117.6 | 4.444e-11 | -113.2 | 0.0625 | -64.66 | 1.863e-09 | 26.92 | 3.025e-11 | 0.1029 | 0.03337 |
| 多边山脊(度=3;脊=0.001; | 20261130 | 116.9 | 5.151 | -87.04 | 0.0625 | -36.77 | 3.725e-09 | 38.04 | 6.187 | 0.1292 | 0.03746 |
| 多元拉索(度=3,拉索=0.01) | 20261130 | 60.15 | 0.01474 | -57.94 | 0.0625 | -40.54 | 1.863e-09 | 21.31 | 0.01347 | 15.88 | 0.1104 |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261131 | 42.97 | 0.2356 | -23 | 0.0625 | -18.97 | 1.863e-09 | 34.85 | 9.891e-04 | 8.107 | 4.469 |
| gp(内核=matern 32,重启=3,全部安装). | 20261131 | 98 | 22.74 | -62.45 | 0.0625 | -26.23 | 5.588e-09 | 32.57 | 0.492 | 18.2 | 8.824 |
| 多醇(度=2) | 20261131 | 48.18 | 4.511e-11 | -48.24 | 0.0625 | -37.24 | 1.863e-09 | 73.82 | 6.142e-11 | 0.08936 | 0.02635 |
| 多边山脊(度=3;脊=0.001; | 20261131 | 108.7 | 13.3 | -96.55 | 0.0625 | -52.91 | 3.539e-08 | 88.74 | 2.283 | 0.05334 | 0.02075 |
| 多元拉索(度=3,拉索=0.01) | 20261131 | 51.92 | 0.01542 | -52.78 | 0.0625 | -35.05 | 1.863e-09 | 66.06 | 0.01218 | 26.7 | 0.2293 |

#### 预测的物理一致性

每种约束都由同一组探测行——训练设计——要求,并在输出单位中得分. *解释*是模型自己的95%间隔的侵犯子集:一个模型表示这里的物理断裂位置不确定不是故障模式.

| 约束 | 类型 | 探测器 | 原始侵犯行为 | 原始解释 | 物理侵犯 | 物理解释 | 最差的残废未加工 | 最恶劣的残余物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 墙壁平衡 | 养护 | 440 | 134 | 105 | 4 | 4 | 259.7 | 31.03 |
| 与生成的通量相撞 | 单态 | 900 | 11 | 11 | 0 | 0 | 17.15 | 0 |

每项限制要求,以及该要求来自以下各点:

| 约束 | 类型 | 语句 | 来源 | 宽容 |
| --- | --- | --- | --- | --- |
| 墙壁平衡 | 养护 | 在一种设计上和T0和T1的同一种设计相接,两个左壁通量和-q ** L(W/m^2)相接而来,因为留下的左相是进入另一相间的右相,而一代必须离开某地. | 墙上平稳平衡的组成部分; 由合同本身在窗口角落的模拟器测量,剩余1.4e-10 W/m^2 | 1e-06绝对数+0.01相对数 |
| 与生成的通量相撞 | 单态 | 在固定 L 时将体积源 q 提高 降低左壁通量: 壁内产生的热量通过右面增加, 因此通量 _ 左向下移动 | d flux_left / d q = -L/2 exactly; the window's smallest L is 0.75 m and a 5% step in q is 25 W/m^3, so the physics guarantees a drop of at least 9.38 W/m^2, and the 2.5 W/m^2 tolerance below is a quarter of that guarantee | 2.5绝对数+0相对数 |

Across the study: the raw arm violated 145 of 670 probes (29 not covered by its own interval), the physics arm 4 of 670 (0 unexplained).



### 对确切组成部分的罪恶的综合四分法——`e15.quadrature-sine`

Fidelity `trapezoid`, output `integral` (1), 40 shared design points per seed inside a window of fraction 0.25 around the reference's canonical inputs, seeds 20261132, 20261133, 20261134, 5-fold cross-validation inside a training pool held out from a 25% test set.

两只手臂都装入了*相同行数*:物理臂是以下特征中重新表达的原始样本,从不出现第二次样本,所以下方的每一个差异都是相同样本大小的差异. 折叠也是共享的,折叠表示折叠.

#### 特点

| 特性 | 类型 | 表达式 | 维度 | 为什么 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `exact_integral` | 不对称 | `cos(a) - cos(b)` | 1 | n - > 复合tapezoid规则的无限限值,适配反应必须随着n的增大而接近;每一次面板计数反应都是对它的扰动 | antiderivative of sin over [a, b]; the contract's own analytical reference is the same expression at its canonical inputs |
| `maclaurin_correction` | 不对称 | `(cos(a) - cos(b)) * (b - a)^2 / n^2` | 1 | the leading discretisation error of the trapezoid rule is h^2/12 * (f'(b) - f'(a)), and for f = sin that is exactly -1/12 times this column, so the fitted response is the exact integral less this column over twelve plus O(n^-4) | Euler-Maclaurin汇总公式,第一个校正术语; 合同中Terpezoid忠贞的剩余值为1.2e-7,而不是窗口中的40随机设计. |

目标被安装为`y`(所申报的差分:所观察到的合同产出,既不缩放也不转移);在计算出以下任何出错之前,预测值被倒转至1。

本集的注释: 窗口的 b 范围横跨 pi , 所以组件不是全框的 b 中的单调; 单调限制 是这样说的, 并把自己限制在 b = pi 而不是报告虚假的违反

#### 精确度, 成对

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -0.1146 1 [-0.1547, -0.07474] (bootstrap over runs), sign-flip p = 1.000e-04 → better. Per-point version over the same runs: mean -0.08718 1 [-0.117, -0.05687], p = 1.000e-04 → better.

For continuity with E15-04: pooled over 75 fold pairs the median difference (physics − raw) is -0.1064 1, Wilcoxon p = 5.280e-14; pooled over 450 out-of-fold points the median absolute-error difference is -0.04747 1, p = 5.529e-75. These pooled p-values treat every fold and point as independent and are reported as descriptive only — the grouped test above is the one to quote. The physics arm won 75 of 75 fold pairs on RMSE.

| 模型 | 种子 | CV RMSE生地 | CV RMSE physics | 折叠 | 折叠 p | OOF \|错误| Δ | OOF p | 测试 RMSE生 | RMSE物理 | 装入生(s) | 适应物理(s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261132 | 0.01894 | 1.803e-05 | -0.005365 | 0.0625 | -0.004836 | 1.863e-09 | 0.008034 | 1.779e-06 | 3.563 | 4.756 |
| gp(内核=matern 32,重启=3,全部安装). | 20261132 | 0.06967 | 0.00424 | -0.02315 | 0.0625 | -0.0183 | 1.863e-08 | 0.08236 | 0.003123 | 13.96 | 7.479 |
| 多醇(度=2) | 20261132 | 0.1181 | 4.287e-09 | -0.1044 | 0.0625 | -0.05906 | 1.863e-09 | 0.1526 | 3.471e-09 | 0.007096 | 0.008058 |
| 多边山脊(度=3;脊=0.001; | 20261132 | 0.2566 | 0.006022 | -0.1711 | 0.0625 | -0.09969 | 1.863e-09 | 0.2216 | 0.01119 | 0.007492 | 0.007024 |
| 多元拉索(度=3,拉索=0.01) | 20261132 | 0.1619 | 0.01136 | -0.1372 | 0.0625 | -0.1098 | 5.588e-09 | 0.1792 | 0.01233 | 0.1323 | 0.009896 |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261133 | 0.006864 | 6.530e-05 | -0.003612 | 0.0625 | -0.002942 | 1.863e-09 | 0.002175 | 2.351e-06 | 5.448 | 4.543 |
| gp(内核=matern 32,重启=3,全部安装). | 20261133 | 0.04139 | 0.00501 | -0.03893 | 0.0625 | -0.01925 | 3.725e-09 | 0.03891 | 4.909e-04 | 7.185 | 6.754 |
| 多醇(度=2) | 20261133 | 0.1347 | 2.860e-09 | -0.121 | 0.0625 | -0.08858 | 1.863e-09 | 0.1582 | 4.977e-09 | 0.007098 | 0.007735 |
| 多边山脊(度=3;脊=0.001; | 20261133 | 0.241 | 0.006942 | -0.2334 | 0.0625 | -0.07764 | 1.863e-09 | 0.2584 | 0.002988 | 0.007794 | 0.007504 |
| 多元拉索(度=3,拉索=0.01) | 20261133 | 0.1779 | 0.01067 | -0.1408 | 0.0625 | -0.141 | 1.863e-09 | 0.1862 | 0.009664 | 0.3774 | 0.008868 |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261134 | 0.01709 | 3.484e-05 | -0.01714 | 0.0625 | -0.004222 | 3.725e-09 | 0.003473 | 1.012e-05 | 6.848 | 5.02 |
| gp(内核=matern 32,重启=3,全部安装). | 20261134 | 0.05844 | 0.001418 | -0.04771 | 0.0625 | -0.01657 | 1.863e-09 | 0.04241 | 0.00155 | 8.835 | 8.582 |
| 多醇(度=2) | 20261134 | 0.1226 | 1.895e-09 | -0.1104 | 0.0625 | -0.06117 | 1.863e-09 | 0.09339 | 7.414e-09 | 0.009671 | 0.009795 |
| 多边山脊(度=3;脊=0.001; | 20261134 | 0.2582 | 0.005498 | -0.1697 | 0.0625 | -0.091 | 3.725e-09 | 0.1341 | 0.004337 | 0.01136 | 0.0125 |
| 多元拉索(度=3,拉索=0.01) | 20261134 | 0.2234 | 0.01033 | -0.201 | 0.0625 | -0.1518 | 1.863e-09 | 0.1628 | 0.01193 | 0.5255 | 0.01206 |

#### 预测的物理一致性

每种约束都由同一组探测行——训练设计——要求,并在输出单位中得分. *解释*是模型自己的95%间隔的侵犯子集:一个模型表示这里的物理断裂位置不确定不是故障模式.

| 约束 | 类型 | 探测器 | 原始侵犯行为 | 原始解释 | 物理侵犯 | 物理解释 | 最差的残废未加工 | 最恶劣的残余物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 正弦标线 | 绑定 | 900 | 3 | 3 | 0 | 0 | 0.09903 | 0 |
| 整体增长和上限 | 单态 | 470 | 0 | 0 | 0 | 0 | 0.00512 | 0 |
| 趋同到精确的组合 | 不对称 | 480 | 130 | 130 | 0 | 0 | 0.3104 | 0.002383 |

每项限制要求,以及该要求来自以下各点:

| 约束 | 类型 | 语句 | 来源 | 宽容 |
| --- | --- | --- | --- | --- |
| 正弦标线 | 绑定 | |整体| <= |(单位:千美元)|: tappelezoid sum 以正面板宽度加权节点值,总和小于 |(单位:千美元)|,以及 |罪恶| 从未超过一个 | |罪恶| <= 1 and the trapezoid weights h*(1, 2, ..., 2, 1)/2 with h = (b - a)/n | 0绝对数+0相对数 |
| 整体增长和上限 | 单态 | 当a被固定时,提高上限b, 提高元件, 对于 b 至 pi , 当整数仍为正数; 过去 pi , 累积区域回转, 所以不问 过 pi 的探测器 | d/da.db 的正元是-cos(b),它至少是+0.707 超过窗口的b范围;一个5 在b中%的步是0.0785 rad,所以保证是至少0.055的上升,容忍度是它的四分之一. | 0.015绝对数+0相对数 |
| 趋同到精确的组合 | 不对称 | 使用 a 和 b 时, 使用 16 的面板必须比它更接近 cos (a) - cos (b) 的预测值, 因为 trapezoid 错误是 O(n^ -2 ) , 其标志由端点衍生物固定在这个窗口上 。 | composite trapezoid error -h^2/12 * (f'(b) - f'(a)) with O(h^4) remainder; the step is a sixteenth of the window's n range so the pair spans a real refinement. The absolute floor is 0.25% of the canonical integral: the relative tolerance alone is a fraction of how far the coarser prediction still sits from the limit, so it shrinks to nothing as a model gets accurate, and a residual of 5e-4 would be called a violation of a claim that is true to within rounding. Raw-arm residuals here run to 0.12, twenty times the floor | 0.005绝对数+0.05相对数 |

Across the study: the raw arm violated 133 of 925 probes (0 not covered by its own interval), the physics arm 0 of 925 (0 unexplained).



### 单位正方形上由人造Poisson解析,直取DST-`e15.poisson-unit-square`.

Fidelity `dst-direct`, output `u_center` (1), 40 shared design points per seed inside a window of fraction 0.25 around the reference's canonical inputs, seeds 20261135, 20261136, 20261137, 5-fold cross-validation inside a training pool held out from a 25% test set.

两只手臂都装入了*相同行数*:物理臂是以下特征中重新表达的原始样本,从不出现第二次样本,所以下方的每一个差异都是相同样本大小的差异. 折叠也是共享的,折叠表示折叠.

#### 特点

| 特性 | 类型 | 表达式 | 维度 | 为什么 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `node_value` | 对称 | `1 if n is odd else cos(pi / (2 * (n + 1)))^2` | 1 | what the exact solution sin(pi*x) sin(pi*y) is worth at the node the output samples. With an odd n the grid is reflection-symmetric about the centre and has a node exactly on the peak, so that node is worth 1; with an even n the nearest nodes straddle the peak and are worth cos^2(pi*h/2) each. The output's sawtooth in n is this symmetry change, and this column carries it | the contract's own reference solution evaluated at the sampled node x = y = 0.5 (odd n) or x = y = 0.5 -+ h/2 (even n), with h = 1 / (n + 1) |
| `h_squared` | 不对称 | `(1 / (n + 1))^2` | 1 | 第二顺序的光碟化本身的小参数:离散溶液与制造溶液的相异,此时是一个有界限的系数,因此在节点坐落于此列的地方,有节点_值固定 | the measured defect is 0.82 * h^2 across the whole window to two significant figures, at both parities: the coefficient is the discrete eigenvalue's own O(h^2) error |

目标被安装为`y`(所申报的差分:所观察到的合同产出,既不缩放也不转移);在计算出以下任何出错之前,预测值被倒转至1。

本集的注释: 原始响应是n中的锯齿, 并且它没有多名化是诚实的; n的等同是网格的对称属性, 这就是为什么节点_值被登记为对称特征, 以及两个的趋同约束步骤

#### 精确度, 成对

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is -8.840e-04 1 [-0.001197, -5.813e-04] (bootstrap over runs), sign-flip p = 6.000e-04 → better. Per-point version over the same runs: mean -7.362e-04 1 [-0.001055, -4.376e-04], p = 6.000e-04 → better.

For continuity with E15-04: pooled over 75 fold pairs the median difference (physics − raw) is -8.729e-04 1, Wilcoxon p = 2.697e-11; pooled over 450 out-of-fold points the median absolute-error difference is -5.929e-04 1, p = 5.302e-34. These pooled p-values treat every fold and point as independent and are reported as descriptive only — the grouped test above is the one to quote. The physics arm won 56 of 75 fold pairs on RMSE.

| 模型 | 种子 | CV RMSE生地 | CV RMSE physics | 折叠 | 折叠 p | OOF \|错误| Δ | OOF p | 测试 RMSE生 | RMSE物理 | 装入生(s) | 适应物理(s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261135 | 4.621e-04 | 2.876e-08 | -3.947e-04 | 0.125 | 5.370e-09 | 0.05708 | 6.238e-04 | 2.823e-09 | 3.905 | 2.856 |
| gp(内核=matern 32,重启=3,全部安装). | 20261135 | 4.749e-04 | 2.045e-06 | -3.998e-04 | 0.125 | 5.317e-11 | 0.1204 | 6.490e-04 | 3.649e-10 | 4.748 | 2.87 |
| 多醇(度=2) | 20261135 | 0.001502 | 2.142e-10 | -0.001536 | 0.0625 | -0.001299 | 1.729e-06 | 0.001303 | 3.867e-10 | 0.005486 | 0.009384 |
| 多边山脊(度=3;脊=0.001; | 20261135 | 0.001463 | 8.632e-07 | -0.001526 | 0.0625 | -0.001237 | 1.729e-06 | 0.001318 | 7.046e-07 | 0.005573 | 0.007871 |
| 多元拉索(度=3,拉索=0.01) | 20261135 | 0.001465 | 0.001465 | 0 | — | 0 | — | 0.001159 | 0.001159 | 0.004805 | 0.008325 |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261136 | 7.626e-04 | 1.108e-07 | -6.039e-04 | 0.125 | 4.045e-09 | 0.3709 | 3.887e-04 | 5.108e-09 | 3.178 | 3.865 |
| gp(内核=matern 32,重启=3,全部安装). | 20261136 | 7.888e-04 | 7.483e-06 | -6.239e-04 | 0.125 | 2.971e-11 | 0.3933 | 4.068e-04 | 1.023e-06 | 3.706 | 3.686 |
| 多醇(度=2) | 20261136 | 0.001535 | 2.397e-10 | -0.001496 | 0.0625 | -0.001448 | 1.729e-06 | 0.001294 | 6.197e-11 | 0.005749 | 0.008757 |
| 多边山脊(度=3;脊=0.001; | 20261136 | 0.001586 | 1.307e-06 | -0.001472 | 0.0625 | -0.001466 | 1.729e-06 | 0.001322 | 8.254e-07 | 0.004796 | 0.01378 |
| 多元拉索(度=3,拉索=0.01) | 20261136 | 0.001385 | 0.001385 | 0 | — | 0 | — | 0.001229 | 0.001229 | 0.01035 | 0.01914 |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261137 | 9.533e-04 | 1.153e-07 | -8.729e-04 | 0.0625 | 2.073e-09 | 0.102 | 9.114e-12 | 1.523e-08 | 4.961 | 2.873 |
| gp(内核=matern 32,重启=3,全部安装). | 20261137 | 9.829e-04 | 2.646e-05 | -8.912e-04 | 0.0625 | 7.194e-14 | 0.08586 | 8.094e-12 | 9.812e-11 | 4.137 | 5.181 |
| 多醇(度=2) | 20261137 | 0.00171 | 2.373e-10 | -0.001387 | 0.0625 | -0.00122 | 1.730e-06 | 0.001352 | 1.609e-10 | 0.01445 | 0.0373 |
| 多边山脊(度=3;脊=0.001; | 20261137 | 0.001756 | 2.037e-06 | -0.00139 | 0.0625 | -0.001277 | 1.730e-06 | 0.001371 | 7.765e-07 | 0.008615 | 0.008377 |
| 多元拉索(度=3,拉索=0.01) | 20261137 | 0.001382 | 0.001382 | 0 | — | 0 | — | 0.001359 | 0.001359 | 0.004797 | 0.02665 |

测试栏上的记号:每个种子最多10测试行坐落在同样位于训练池中的设计点上——分出一行,同分点,一个整数输入被抽样到很少的级别. 两只手臂都膨胀得如此之多,所以上面的区别是存在的,而绝对的测试数字是乐观的.

#### 预测的物理一致性

每种约束都由同一组探测行——训练设计——要求,并在输出单位中得分. *解释*是模型自己的95%间隔的侵犯子集:一个模型表示这里的物理断裂位置不确定不是故障模式.

| 约束 | 类型 | 探测器 | 原始侵犯行为 | 原始解释 | 物理侵犯 | 物理解释 | 最差的残废未加工 | 最恶劣的残余物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 离散最大原则 | 绑定 | 900 | 0 | 0 | 0 | 0 | 0 | 0 |
| 组合对一 | 不对称 | 760 | 43 | 43 | 0 | 0 | 2.432e-04 | 0 |

每项限制要求,以及该要求来自以下各点:

| 约束 | 类型 | 语句 | 来源 | 宽容 |
| --- | --- | --- | --- | --- |
| 离散最大原则 | 绑定 | 0 < u _中心<=1.002:以零 Dirichlet数据为活性,因此离散溶液以最大原理为正性,所取取取的节点不能超过光碟化本身的等位值缺陷来超过1的连续最大. | M-矩阵的离散最大原理;比值是测量的,而不是猜测的-模拟器自己在窗口上最差的值是1.00122最相近的奇点网格,对齐为1.002. | 0绝对数+0相对数 |
| 组合对一 | 不对称 | 添加两个节点后,中心值必须比它更接近1. 步骤是两个,而不是一个,因为一个节点会改变哪些节点是取样的,而这是不同的实验;如果持平,方法就是二等和单调 | 在窗口网格水平上的模拟器上测量: |u _中心 - 1| falls monotonically within each parity class, from 1.22e-3 at n = 25 to 5.14e-4 at n = 39 on the odd branch and from 2.63e-3 at n = 24 to 1.08e-3 at n = 38 on the even branch | 0绝对数+0.25相对数 |

Across the study: the raw arm violated 43 of 830 probes (0 not covered by its own interval), the physics arm 0 of 830 (0 unexplained).



### Degree-5 metamodel for Hohmann delta-v, exact reference — `e15.surrogate-hohmann-dv`

Fidelity `polyfit-5`, output `dv_total` (km/s), 40 shared design points per seed inside a window of fraction 0.25 around the reference's canonical inputs, seeds 20261138, 20261139, 20261140, 5-fold cross-validation inside a training pool held out from a 25% test set.

两只手臂都装入了*相同行数*:物理臂是以下特征中重新表达的原始样本,从不出现第二次样本,所以下方的每一个差异都是相同样本大小的差异. 折叠也是共享的,折叠表示折叠.

#### 特点

| 特性 | 类型 | 表达式 | 维度 | 为什么 | 来源 |
| --- | --- | --- | --- | --- | --- |
| `log_ratio` | 无尺寸组 | `log10(r2 / r1)` | 1 | 转接是两个弧度的函数,只有在速度尺度被取出后通过它们的比例,所以这个比例——在日志中,因为物理是其中的动力定律,窗口跨出一个系数二——是整个设计空间. | the contract's metamodel is itself a degree-5 polynomial in log10(r2/r1), and the Hohmann formula it stands in for is homogeneous of degree -1/2 in length |

目标被安装为`dv_total / sqrt(mu / r1)`(dimension 1:将整个三角洲-v除以初始半径的圆快取出问题所剩下的唯一速度尺度,这个尺度留下一个仅依赖于比例的数字;被安装为原始的,同样的响应仍然带有一个sqrt (1 /r 1)),设计矩阵无法表示;在计算出下方的任何错误之前,将预测反转至km/s.

本集的注释: 从问题同质性中取出的一个特性和一个响应缩放: 元模型在循环速度被分出后仅是比例的一个函数, 所以任何第二个输入列只会是差异

#### 精确度, 成对

Headline (E15C-06): over 15 paired runs — the unit of independence is one paired run: one model, one seed, one shared master sample and fold assignment — the grouped tests count runs, the pooled Wilcoxon counts their folds and points — the mean fold-RMSE difference (physics − raw) is 0.008627 km/s [-0.001416, 0.01903] (bootstrap over runs), sign-flip p = 0.2467 → no difference at this sample size. Per-point version over the same runs: mean 0.007757 km/s [-0.001166, 0.01703], p = 0.2467 → no difference at this sample size.

For continuity with E15-04: pooled over 75 fold pairs the median difference (physics − raw) is -5.230e-04 km/s, Wilcoxon p = 0.1681; pooled over 450 out-of-fold points the median absolute-error difference is -1.265e-04 km/s, p = 1.891e-04. These pooled p-values treat every fold and point as independent and are reported as descriptive only — the grouped test above is the one to quote. The physics arm won 56 of 75 fold pairs on RMSE.

| 模型 | 种子 | CV RMSE生地 | CV RMSE physics | 折叠 | 折叠 p | OOF \|错误| Δ | OOF p | 测试 RMSE生 | RMSE物理 | 装入生(s) | 适应物理(s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261138 | 8.222e-05 | 1.652e-05 | -4.386e-05 | 0.0625 | -1.653e-05 | 1.863e-08 | 4.148e-05 | 5.542e-07 | 7.317 | 3.42 |
| gp(内核=matern 32,重启=3,全部安装). | 20261138 | 0.005143 | 0.003982 | -0.001427 | 0.0625 | -6.458e-04 | 1.863e-09 | 0.004235 | 4.437e-04 | 9.564 | 4.913 |
| 多醇(度=2) | 20261138 | 0.004042 | 0.00169 | -0.00181 | 0.0625 | -0.00147 | 2.552e-07 | 0.004141 | 9.634e-04 | 0.0154 | 0.01137 |
| 多边山脊(度=3;脊=0.001; | 20261138 | 0.006438 | 0.005901 | -0.002923 | 0.3125 | -0.002235 | 5.055e-04 | 0.009449 | 0.002851 | 0.01552 | 0.01413 |
| 多元拉索(度=3,拉索=0.01) | 20261138 | 0.02544 | 0.07756 | 0.04512 | 0.0625 | 0.04379 | 8.009e-08 | 0.03515 | 0.09202 | 0.02986 | 0.0145 |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261139 | 1.203e-04 | 4.317e-06 | -1.006e-04 | 0.0625 | -1.957e-05 | 1.863e-09 | 2.302e-05 | 9.987e-07 | 4.375 | 3.086 |
| gp(内核=matern 32,重启=3,全部安装). | 20261139 | 0.004046 | 0.001337 | -0.002368 | 0.0625 | -2.961e-04 | 1.863e-09 | 5.181e-04 | 7.126e-06 | 5.129 | 3.757 |
| 多醇(度=2) | 20261139 | 0.00299 | 0.001204 | -0.001348 | 0.0625 | -0.001181 | 4.422e-06 | 0.003033 | 7.530e-04 | 0.02331 | 0.006896 |
| 多边山脊(度=3;脊=0.001; | 20261139 | 0.00438 | 0.003738 | -0.002347 | 0.625 | -4.205e-04 | 0.1772 | 0.00404 | 0.001685 | 0.005701 | 0.007079 |
| 多元拉索(度=3,拉索=0.01) | 20261139 | 0.02854 | 0.07756 | 0.04422 | 0.0625 | 0.03898 | 5.974e-06 | 0.01643 | 0.075 | 0.007977 | 0.006865 |
| gp( 内核=rbf, 重新启动=3, 全部安装) | 20261140 | 9.409e-05 | 3.355e-06 | -3.571e-05 | 0.0625 | -1.980e-05 | 9.313e-09 | 4.928e-05 | 2.984e-06 | 7.111 | 3.317 |
| gp(内核=matern 32,重启=3,全部安装). | 20261140 | 0.004171 | 7.085e-04 | -8.886e-04 | 0.0625 | -4.450e-04 | 8.009e-08 | 0.001697 | 8.466e-05 | 6.496 | 5.014 |
| 多醇(度=2) | 20261140 | 0.003373 | 0.001011 | -0.001673 | 0.0625 | -0.001824 | 3.856e-07 | 0.002933 | 7.564e-04 | 0.00691 | 0.007796 |
| 多边山脊(度=3;脊=0.001; | 20261140 | 0.006674 | 0.003599 | -0.002493 | 0.1875 | -0.001835 | 0.01205 | 0.005666 | 0.002608 | 0.009402 | 0.009245 |
| 多元拉索(度=3,拉索=0.01) | 20261140 | 0.0254 | 0.07802 | 0.05888 | 0.0625 | 0.04279 | 1.639e-07 | 0.02595 | 0.07589 | 0.01117 | 0.009704 |

#### 预测的物理一致性

每种约束都由同一组探测行——训练设计——要求,并在输出单位中得分. *解释*是模型自己的95%间隔的侵犯子集:一个模型表示这里的物理断裂位置不确定不是故障模式.

| 约束 | 类型 | 探测器 | 原始侵犯行为 | 原始解释 | 物理侵犯 | 物理解释 | 最差的残废未加工 | 最恶劣的残余物理 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 自我缩放 | 对称 | 740 | 9 | 9 | 0 | 0 | 0.0589 | 5.840e-08 |
| dv-grows- with-target-radius (日语:克-克-克-克-克-克-克-克) | 单态 | 900 | 0 | 0 | 0 | 0 | 0 | 0 |

每项限制要求,以及该要求来自以下各点:

| 约束 | 类型 | 语句 | 来源 | 宽容 |
| --- | --- | --- | --- | --- |
| 自我缩放 | 对称 | 以 f 乘以 f^ -1 / 2来缩放双弧度, 因为重力加两个弧度本身没有长度尺度 。 | 霍克曼公式的同质性;模拟器本身的无维数答案对4.3e-16相对无变化,所以模型的任何漂移报告在这里是模型',而不是问题所在. | 0绝对数+0.01相对数 |
| dv-grows- with-target-radius (日语:克-克-克-克-克-克-克-克) | 单态 | 提高目标半径 r 2 在固定 r 1 提高总三角地-v, 上至 r 2 /r 1 = 11.5: 霍赫曼成本峰值接近 11.94, 这个窗口只达到 7.89, 但探测器也检查了这个比例,所以索赔从未经过峰值测试. | d dv_total / d r2 > 0 for r2/r1 below the maximum; a 5% step in r2 is 1054 km and the guaranteed rise over the window is 9.14e-3 km/s, of which the tolerance is a quarter | 0.0025绝对数+0相对数 |

Across the study: the raw arm violated 9 of 820 probes (0 not covered by its own interval), the physics arm 0 of 820 (0 unexplained).
