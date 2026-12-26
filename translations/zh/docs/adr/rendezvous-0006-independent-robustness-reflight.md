# ADR会合-0006:独立逐样稳健再飞(E12-10).

- **Status:** Accepted
- **Date:** 2026-11-26
- **Deciders:** E12C Rendezvous Qualification Closure (Epic #408), E12-10 (#412)
- **Code:** `src/orbitopt/rendezvous/robustness.py` (`passive_contingency_in_success`,
  `select_reflight_samples`, `build_reflight_spec`), `src/orbitopt/verify/rendezvous_refly.py`
  (`run_sample_reflight_in_current_environment`, `sample_reflight_comparison`,
  `verify_sample_reflight`),`src/orbitopt/verify/tudat_propagate.py` (擦去上.
  `ReusableCoastPropagator`), `src/orbitopt/crossenv/stages.py` (`rendezvous_refly_samples`)
- **Evidence:** `docs/benchmarks/e12_10_independent_reflight.json`,
  `benchmarks/bench_e12_10_independent_reflight.py`, `tests/test_e12_10_independent_reflight.py`
- **Builds on:** ADR rendezvous-0002 (TudatPy re-flight, ECLIPJ2000 rotation, crossenv
  ,ADR会合-0003 (E12-07运动,由本任务修改),
  E12-08(封口计划)

## A. 背景和问题

E12-07 measured LEO-RDV-001 under dispersion: 14 of 264 hold-out samples passed.
Every number came from orbitopt grading itself. The TudatPy line was
`NOT_CHECKED`, and its one TudatPy entry point flew the nominal E12-05 plan, not
any perturbed sample. The success test also left out the passive contingency
releases that the nominal verifier checks. A sample could pass while a coast
after a missed gate drifted through the keep-out sphere.

## 决定

1. **Passive contingencies are part of success under E12-10 grading.** The
   `passive_contingency_in_success`放出三张E12-04
   (no burn at t0, gate abort at t1, coast from the Hold Point) on each sample's
   拥有扰动物理学. 进入内部保存空间的释放
   `passive_contingency_s`是一个名为`passive_<kind>`的失败的检查,分类
   `safety_violation`. 包装的竞选活动让旗子关闭,所以E12-07
   文物还在繁殖. E12-10基准开启.
2. **The re-flight selection is a declared rule, not a hand pick.** Every
   hold-out success (cap 16, above the 13 the reference campaign yields), up to 8
   被动- 紧急故障, 首先是被动- 唯一故障, 边界
   每个故障类别样本(最接近其阈值)和
   `planning_infeasible`行记录为跳出. 总上限32, 断开连接
   `(cluster, index)`. 规则,计数 以及是否每个成功
   复出入出入出出出出出入出出出出出出入出出出出出出出出出出出出入出出出出出出出出出出出出出出出出出出出出出出出出出出入出出出出出出出入出出出出出出出出出出出出出出出出出出出出出出入出出出出出出出出出出出出出出入出出出出出出出出出出出入出出出出出出出出出出入出出出出出出出出出出出出出出入出出出出出出出出出出出出出出出出出出入出出出出出出出出出出出出出出出出出出出入出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出出
3. **Each sample is re-flown with its own perturbation.** The spec carries the
   样品的重新规划的门历元, 其已执行的烧伤(及其执行错误),
   它的真理J2及其拖动因子. 谱被消化了 工人拒绝
   检查其任务, 配置 sha 或文摘不匹配 。 tudatpy判决
   来源于`grade_trajectory_checks`,与主用模型的同级生,
   适用于独立飞行的轨迹.
4. **带是绝对的,并且来自测量.** 二 模型飞来.
   同样的每样物理 在同一5的网格, 所以一个剩余测量
   仅限执行。 在23回流样本中,最大的残留物是:
   4.5e-6 m in arrival position, 5.8e-9 m/s in arrival speed, 9.2e-7 m in the
   最小范围的网格,以及 2.3e-6 m 覆盖所有 69 被动保持边距。 乐队
   0.01;1e-5;0.01;0.01; 这至少是1000的两倍
   measured residual and at least 1000 times below the scales the contract
   年级(50;0.2;一个500;保持半径)。
5. **Wording.** The E12-07 conclusion is a **Robustness Characterization**.
   The E12-10 artifact may say **Independently Verified Robustness
   Characterization** only when the re-flight is `checked`, every hold-out
   成功是重来,没有判决的翻转 没有乐队
   违反情况。 这个基准的标签来自这四个事实。 内容
   `outcome`字段表示发现了什么. 标签证明*证据*,而不是
   设计:第一种措辞, "Robust Security Qualification", 改为
   result for a design that succeeds on 4.9 % of the hold-out samples, so it was
   掉下来了 没有宣布成功率要求,所以文物记录
   而不是声称设计是坚固的。

## 第一次运行暴露了两根绳子缺陷

第一次全程报告6判决翻转(8的5成功失败了tudatpy),10到来后余下部分和约150分半程分歧. J2-自由回飞 156仍然不同意 相同脉冲的两个点-质量集成应该同意毫米,所以这些残基是取用bug,而不是物理:

- **Fixed-step RK4 legs overshot their end epoch.** tudat's RK4 stops at the
  第一个网格点通过请求的端。 560.64 s gate 在5 s grade上结束
  在565 s,并燃烧1, 转移腿和站点海岸都开始了
  从那个州。 海岸取样员现在将样品从尾部掉下来
  在它上采取一个部分步骤, 它符合主 模型 的包容性
  `_grid`.
- **图达特测量出从正射线球体的拖曳高度.** 图达特的默认
  地形为6371.0千米球体. 主要 模型 测量高度从
  `EARTH_RE` (6378.137 km). 7.1平方千米为13%密度相差.
  H = 50 km,到达时约11. 拖车模型 现在载`body_radius_m`
  并把它钉上中心身体的形状。

两者均被固定后,每个克普利安,J2和J2+drag变体都同意微米,而完整的选择报告为0翻.

## 成果(参考活动、坚守手臂、E12-10分级)

| | E12-07基线 | E12-10 重新叙级 |
|---|---|---|
| 成绩 | 14 / 264 (5.3 %) | 13 / 264 (4.9 %) |
| 威尔逊 95 % | 3.2 – 8.7 % | 2.9 – 8.2 % |
| 组装靴子 95% | 2.7 – 8.0 % | 2.7 – 7.6 % |
| `safety_violation` | 69 | 87 |
| `arrival_accuracy` | 181 | 164 |

包括被动检查将18样本移入`safety_violation`:1前成功和17前来失败. 安全优先于到达的分类。 每一个被动的失败都是悬点海岸。 74安全被破坏,18单独失效. 独立再飞行包括23样本(13成功,8被动失败,2边界样本),0判决翻转和0频带违规.

## 后果

- 强性结果现在有独立的交叉核对 但设计
  它描述的不是坚固的。 95% 分散样品失败,
  持有点海岸一旦分级,即为主导安全模式。
- 选取是失败的样本,并非全部. 失败
  没有重回的版本 仍然有一个主 - 模型判决, 和文物名称
  重新流动的样本。
- 微米尺度的带会绊倒在改变一个的图达升级上
  集成器或场会. 这就是重点:这种改变必须是:
  重新测量,没有吸收。
