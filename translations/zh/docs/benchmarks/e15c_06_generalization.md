# E15C-06 概括和外推:渗漏审计特性,在窗外得分

Every registered feature set is first audited (96 rows drawn from each set's own window, seed 17): a least-squares affine fit from the set's columns to its fitted target must leave at least 0.02 of the target's spread unexplained before the set is allowed near a generalization evaluation; the declaration in the set is checked, not trusted. The sets the gate admits are then studied: the 5-model default roster of `orbitopt.science.surrogates.default_models()` is fitted on 64 designs inside the registered window and scored on 48 fresh designs per regime — the training window itself (interpolation baseline), the full declared box, and one shifted window per input touching that input's declared bound. Error is in the contract's unit; violations count the physical-constraint probes that failed, out of the probes run. A regime the *case* cannot answer (the hohmann surrogate is fitted for a ratio range narrower than its declared box) is recorded as not scorable, never as a pass. Python 3.13.18, numpy 2.5.5, scipy 1.18.1, orbitopt from git 48920d4, total 86 s.

## 渗漏审计:每个已注册的功能集

| 特性集 | 产出 | 宣布的目标知识 | 余脉 | 上限 | 门 |
| --- | --- | --- | --- | --- | --- |
| `e15.fin-radiative` | `tip_temperature` | 无 | 0.0803 | 0.02 | 允许 |
| `e15.heat-1d-phase` | `T_mid` | 分析目标 | 0.0000 | 0.02 | 拒绝: e 15 . heat -1 d-phase 宣告目标知识'分析-目标'; 一组 |
| `e15.heat-1d-steady` | `flux_left` | 编码 | 0.0000 | 0.02 | 拒绝: e 15 . heat -1 d-stidy 宣告目标知识'affine-encoding'; a set  |
| `e15.poisson-unit-square` | `u_center` | 分析目标 | 0.0002 | 0.02 | 拒绝: e 15 .poisson-unit-quare 宣告目标知识'分析-目标'; |
| `e15.quadrature-sine` | `integral` | 分析目标 | 0.0000 | 0.02 | 拒绝: e 15 .quadrature-sine 宣告目标知识'分析-目标'; a s |
| `e15.surrogate-hohmann-dv` | `dv_total` | 无 | 0.1224 | 0.02 | 允许 |

The residual is the share of the fitted target an affine fit through the feature columns cannot explain; near zero means the columns encode the answer, which is what the quadrature, heat and Poisson sets admit in their `target_knowledge` declarations and the audit measures. The study rows below are only ever run for sets the gate admitted.

## 每一个制度,每一个研究,一览

| 大小写 | 种子 | 管理制度 | 生 RMSE | 物理学 RMSE | 物理/绘图 | 原始侵犯行为 | 物理侵犯 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `e15.fin-radiative` | 20261129 | 火车窗口 | 0.003051 | 0.003242 | 1.063 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | 装满 | 3.588 | 1.562 | 0.435 | 228 / 480 | 189 / 480 |
| `e15.fin-radiative` | 20261129 | 移动-低位 | 0.01087 | 0.004121 | 0.379 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | 高档 | 0.01071 | 0.006347 | 0.593 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | 偏移辐射低 | 0.006639 | 0.01013 | 1.525 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | 转向辐射高 | 0.00532 | 0.006261 | 1.177 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261129 | 变位法 _ 参数低 | 0.0595 | 0.04611 | 0.775 | 1 / 480 | 1 / 480 |
| `e15.fin-radiative` | 20261129 | 变位法 _参数高 | 0.01518 | 0.01092 | 0.719 | 36 / 480 | 3 / 480 |
| `e15.fin-radiative` | 20261130 | 火车窗口 | 0.003566 | 0.003372 | 0.945 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | 装满 | 3.477 | 1.264 | 0.363 | 214 / 480 | 199 / 480 |
| `e15.fin-radiative` | 20261130 | 移动-低位 | 0.008494 | 0.004289 | 0.505 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | 高档 | 0.008411 | 0.005652 | 0.672 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | 偏移辐射低 | 0.006329 | 0.01256 | 1.984 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | 转向辐射高 | 0.004344 | 0.00646 | 1.487 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | 变位法 _ 参数低 | 0.06072 | 0.04057 | 0.668 | 0 / 480 | 0 / 480 |
| `e15.fin-radiative` | 20261130 | 变位法 _参数高 | 0.01614 | 0.01026 | 0.636 | 38 / 480 | 3 / 480 |
| `e15.surrogate-hohmann-dv` | 20261131 | 火车窗口 | 0.007591 | 0.0182 | 2.398 | 4 / 445 | 0 / 445 |
| `e15.surrogate-hohmann-dv` | 20261131 | 装满 | 无 | 无 | — | 无 | 无 |
| `e15.surrogate-hohmann-dv` | 20261131 | 1 - 高 | 0.03757 | 0.03569 | 0.950 | 107 / 440 | 0 / 440 |
| `e15.surrogate-hohmann-dv` | 20261131 | 2 - 低 | 无 | 无 | — | 无 | 无 |
| `e15.surrogate-hohmann-dv` | 20261131 | 2 - 高 | 0.07584 | 0.03526 | 0.465 | 166 / 445 | 5 / 445 |
| `e15.surrogate-hohmann-dv` | 20261132 | 火车窗口 | 0.005457 | 0.01521 | 2.788 | 5 / 440 | 0 / 440 |
| `e15.surrogate-hohmann-dv` | 20261132 | 装满 | 无 | 无 | — | 无 | 无 |
| `e15.surrogate-hohmann-dv` | 20261132 | 1 - 高 | 0.03735 | 0.03052 | 0.817 | 94 / 440 | 0 / 440 |
| `e15.surrogate-hohmann-dv` | 20261132 | 2 - 低 | 无 | 无 | — | 无 | 无 |
| `e15.surrogate-hohmann-dv` | 20261132 | 2 - 高 | 0.07976 | 0.03251 | 0.408 | 177 / 440 | 6 / 440 |

每项研究都全面遵循:审计、特征和制度表。

### 直鳍具有温度依赖的导线辐射到深空——`e15.fin-radiative`

装在申报的盒子的零碎的0.25窗口内(64设计,`fvm-2nd`,种子20261129);每个系统在48新鲜设计上得分. 漏损审计:目标差值的尾部0.077,上限为0.02——可接受。

| 管理制度 | 类型 | 生 RMSE | 物理学 RMSE | 物理/绘图 | 原始侵犯行为 | 物理侵犯 |
| --- | --- | --- | --- | --- | --- | --- |
| 火车窗口 | 插值 | 0.003051 | 0.003242 | 1.063 | 0 / 480 | 0 / 480 |
| 装满 | 推断 | 3.588 | 1.562 | 0.435 | 228 / 480 | 189 / 480 |
| 移动-低位 | 推断 | 0.01087 | 0.004121 | 0.379 | 0 / 480 | 0 / 480 |
| 高档 | 推断 | 0.01071 | 0.006347 | 0.593 | 0 / 480 | 0 / 480 |
| 偏移辐射低 | 推断 | 0.006639 | 0.01013 | 1.525 | 0 / 480 | 0 / 480 |
| 转向辐射高 | 推断 | 0.00532 | 0.006261 | 1.177 | 0 / 480 | 0 / 480 |
| 变位法 _ 参数低 | 推断 | 0.0595 | 0.04611 | 0.775 | 1 / 480 | 1 / 480 |
| 变位法 _参数高 | 推断 | 0.01518 | 0.01092 | 0.719 | 36 / 480 | 3 / 480 |


### 直鳍具有温度依赖的导线辐射到深空——`e15.fin-radiative`

装在申报的盒子的零碎的0.25窗口内(64设计,`fvm-2nd`,种子20261130);每个系统在48新鲜设计上得分. 漏损审计:目标差值的尾部0.086,上限为0.02——可接受。

| 管理制度 | 类型 | 生 RMSE | 物理学 RMSE | 物理/绘图 | 原始侵犯行为 | 物理侵犯 |
| --- | --- | --- | --- | --- | --- | --- |
| 火车窗口 | 插值 | 0.003566 | 0.003372 | 0.945 | 0 / 480 | 0 / 480 |
| 装满 | 推断 | 3.477 | 1.264 | 0.363 | 214 / 480 | 199 / 480 |
| 移动-低位 | 推断 | 0.008494 | 0.004289 | 0.505 | 0 / 480 | 0 / 480 |
| 高档 | 推断 | 0.008411 | 0.005652 | 0.672 | 0 / 480 | 0 / 480 |
| 偏移辐射低 | 推断 | 0.006329 | 0.01256 | 1.984 | 0 / 480 | 0 / 480 |
| 转向辐射高 | 推断 | 0.004344 | 0.00646 | 1.487 | 0 / 480 | 0 / 480 |
| 变位法 _ 参数低 | 推断 | 0.06072 | 0.04057 | 0.668 | 0 / 480 | 0 / 480 |
| 变位法 _参数高 | 推断 | 0.01614 | 0.01026 | 0.636 | 38 / 480 | 3 / 480 |


### 霍赫曼三角洲五号的-5元模,精确参考——`e15.surrogate-hohmann-dv`

装在申报的盒子的零碎的0.25窗口内(64设计,`polyfit-5`,种子20261131);每个系统在48新鲜设计上得分. 漏损审计:目标差值的尾部0.111,上限为0.02——可接受。

| 管理制度 | 类型 | 生 RMSE | 物理学 RMSE | 物理/绘图 | 原始侵犯行为 | 物理侵犯 |
| --- | --- | --- | --- | --- | --- | --- |
| 火车窗口 | 插值 | 0.007591 | 0.0182 | 2.398 | 4 / 445 | 0 / 445 |
| 装满 | 推断 | 无 | 无 | — | 无 | 无 |
| 1 - 高 | 推断 | 0.03757 | 0.03569 | 0.950 | 107 / 440 | 0 / 440 |
| 2 - 低 | 推断 | 无 | 无 | — | 无 | 无 |
| 2 - 高 | 推断 | 0.07584 | 0.03526 | 0.465 | 166 / 445 | 5 / 445 |

Not scorable — full-box: surrogate-hohmann-dv is fitted for r2/r1 in [2.0, 20.0], got 55.82.
Not scorable — shift-r2-low: surrogate-hohmann-dv is fitted for r2/r1 in [2.0, 20.0], got 1.909.


### 霍赫曼三角洲五号的-5元模,精确参考——`e15.surrogate-hohmann-dv`

装在申报的盒子的零碎的0.25窗口内(64设计,`polyfit-5`,种子20261132);每个系统在48新鲜设计上得分. 漏损审计:目标差值的尾部0.118,上限为0.02——可接受。

| 管理制度 | 类型 | 生 RMSE | 物理学 RMSE | 物理/绘图 | 原始侵犯行为 | 物理侵犯 |
| --- | --- | --- | --- | --- | --- | --- |
| 火车窗口 | 插值 | 0.005457 | 0.01521 | 2.788 | 5 / 440 | 0 / 440 |
| 装满 | 推断 | 无 | 无 | — | 无 | 无 |
| 1 - 高 | 推断 | 0.03735 | 0.03052 | 0.817 | 94 / 440 | 0 / 440 |
| 2 - 低 | 推断 | 无 | 无 | — | 无 | 无 |
| 2 - 高 | 推断 | 0.07976 | 0.03251 | 0.408 | 177 / 440 | 6 / 440 |

Not scorable — full-box: surrogate-hohmann-dv is fitted for r2/r1 in [2.0, 20.0], got 41.1.
Not scorable — shift-r2-low: surrogate-hohmann-dv is fitted for r2/r1 in [2.0, 20.0], got 1.967.
