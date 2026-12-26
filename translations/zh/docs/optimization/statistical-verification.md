# Independent statistical verification

`orbitopt.optimization.statistical_verification`对照参考模拟器审核[uncertain problem](uncertainty.md)的候选设计. 它通过构造而独立:它从不打开解子的样品,代位或双重束缚. 一个超常使用自己的代孕者或误读自己的风险估计的解答者正是这个层必须抓住的,[verification guard](verification.md)分级的结果就是它带来的决定性问题,而不是不确定性模型.

## 核查候选人

```python
from orbitopt.optimization import CandidateSolution, StatisticalOptions, SolutionClaims, verify_solution

report = verify_solution(uncertain_problem,
                         CandidateSolution(x={"x": 3.0},
                                           claims=SolutionClaims(expected_objective=4.0,
                                                                 feasibility_probability=0.999)),
                         options=StatisticalOptions(n_samples=512, seed=20261201))
report.status            # "qualified" | "falsified" | "rejected" | "inconclusive" | "not_assessed"
report.certificate_tier  # strongest guarantee the run actually established
report.contract          # fail-closed contract: status, pass_admissible, structured gaps
report.checks            # per-operator and per-claim checks, each with its own status
report.sampling          # sample size, seed, method, evaluation failures, wall time
report.write_artifact("audit.json")     # strict JSON, returns the file digest
```

`verify_solution(uncertain_problem, solution, *, options=None, tools=None)`接受`UncertainProblem`(或它的包装文档)和`CandidateSolution`(或任何结果对象),并在从一个独立的立方体所取出的新情景中评价嵌入式问题本身——当方法并被阴刻所允许时,通过每个被宣布的法律本身的四分法函数转换出;`exponential`定律由同一种制服倒置出. `candidate_from_result`将E16解析结果(或任何显示`x`,`solver_id`,`expected_objective`和`evidence`字段的物件)转换为`CandidateSolution`,只用名字来读取这些字段,所以第三方候选人以相同条件接受审计.

## 判决分类

报告状况是对所检查的最严重的判决(`not_assessed`, 无人做), 不要将`qualified`报告读作证明:每张支票都是在所要求运行的置信度(Clopper-Pearson和Hoeffding的准确性,学生的不对称和靴子间隔)下自行制作的. 任何多重更正都不得跨越检查范围,因此,一份带有`k`决定性统计检查的报告只能由工会在`1 - k * (1 - confidence)`联合进行; Bonferroni联合可行性证书是一份联合声明。 `coverage:`只检查一个操作员的常规名称: 它可以拒绝一个操作员,但从不计算为通过的证据. 判决被选为失败的终结:反驳胜过一切,没有任何决定性因素是`not_assessed`,而不是无罪开释,公开的合同缺口或无人声称的统计封顶了`inconclusive`的判决.

| 状态 | 含义 |
|---|---|
| `falsified` | 数字篡改:一个*观察*情节违反硬约束,使模拟器提升,返回非无限值,或者将目标评分比索赔差超过`objective_rtol`. 一个追踪就足够了 |
| `rejected` | 统计拒绝:一个精确的克洛珀-皮尔逊信心约束会反驳一个机会合同,或者索赔者或风险经营者的间隔会排除所计量的价值. 没有任何一种情况是错的;综艺社说,索赔不能成立。 |
| `qualified` | 每一次评估的检查 都有其内在的耐受性 每一个解答者的要求都得到确认 没有合同漏洞 |
| `inconclusive` | 检查无法在要求的置信度达到约束(样本,`worst_case`轴没有定律),或核查人必须分级的合同不能分级——见下文合同空白。 |
| `not_assessed` | 无所跑:候选人违反可变框,因此模拟器从未被调用,或者审计本身无法运行. |

## 合同失效

通行证只能凭证据予以受理,没有证据的记录,从不解释. 每个报告都包含一个`contract`区块:`status`区(`satisfied`为出道口,`refuted`为出道口,`incomplete`为出道口,`not_assessed`为出道口),`pass_admissible`区,以及`gaps`区列表,各有代码,消息和可选目标:

| 空白代码 | 它记录了什么 |
|---|---|
| `sampling_skipped` | 取样是合同的一部分,但无法绘制独立的立方体;抽样检查没有运行 |
| `operator_not_graded` | a `worst_case`合同从未检查:没有套装,没有套装对手,或没有可行的开始 |
| `operator_not_gradeable` | 光谱要求签订一份合同,该核查人不能约束:`dro_expectation`目标或约束,其构建的定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员 |
| `hard_unscored` | 硬约束无分值 |
| `claim_untestable` | 解答中声称没有执行的检查可以测试的统计数据 |
| `claims_corrupted` | 索赔价值为非无限或错误; 被丢弃并无法运行 |
| `internal_failure` | 审计本身; 没有任何评估 |

`verification_contract_errors(document)`对书面文件坚持同样的规则——`qualified`判决需要一个认证层次,一个满足的合同,没有漏洞,至少一个已执行的检查和没有反驳的检查——它由`write_artifact`和`read_verification_artifact`管理,因此手接的通行证不能往返.

`certificate_tier`分离出一个从最强到最弱的通行证:`ANALYTICAL_DUAL`(保留:这个管线上没有一层记录一个经过证明的双重约束,而且记录的分析从来不是证书),`STATISTICAL_BOUND`(一个停留在被执行的统计证书上的通行证),`EMPIRICAL_CHECK`(一个只停留在被执行的伪造支票上的通行证),`FALSIFIED`(有证据推翻)和`UNVERIFIED`(每一个非通过的判决). 作者在写出字节之前,将报告与包装的`statistical-verification-1.1.json` schema *和*对合同断言进行校正.

对抗性阶段支持弄虚作假,它从未证明:其情景计数(`adversarial_samples`中心被缩放到预算设定半径)是一种预算,而失误证明什么也没有. 将最糟糕的情况记录为`worst_case`与`tier: numerical_falsification`的核对。

## 信任范围

每个统计证书都说明其样本大小和间隔,读者可以重新判定其全部:

* 机会合同和可行性
  **克罗珀-皮尔逊** 以 Bernoulli 侵犯行为为界限,没有正常情况
  相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相相. 可行性证书报告
  满意率 单方认证的下限 信任水平
  样本大小 直接联合全约束 保守派
  Bonferroni 绑起。 合同`P(violate) <= epsilon` 通行证(`ok`)只在
  片面的侵犯上方 清除了`epsilon`; 它失败了(`rejected`).
  只有在单方违反的下限超过它时。 平等尾声
  保留两侧间隔,供查询和索赔。
* 期望证书是该证书平均值的学生- t 间隔
  得分目标,加上样本平均值,加上Hoeffding的间隔
  值范围被宣布。 将索赔与这一间隔期作比较。
  保险金是`objective_rtol`楼
* CVaR 证书(当操作员询问时计算,或何时计算)
  `cvar_alpha`被设定)是独立样本上方的插头尾部平均值.
  以百分位拖放间隔; 当无法形成间隔时,
  间隔为 `null` 与 `bootstrap_status: not_run` ——从没有数字.
  从太少的尾部抽取。
* `worst_case` contracts on a *set* cannot be sampled, so they run against
  上方的盒子/椭圆形/编入预算的对手,而该轴则无`law`
  makes the honest answer `not_run` — recorded, not skipped silently.
* 平均变量证书是插件 `mean + risk_aversion * var`
  以百分位的靴子间隔覆盖独立样本,以及
  平均差异索赔按预期进行额外测试
  间隔: 平原独立下限以下的主张值
  表示不能是这个设计的平均变量值(`rejected`.
* CVaR 证书记录同一样本的VaR;
  `value_at_risk`被测试 在一个靴子的间隔 该等分。
* a `dro_expectation`物品受到法律攻击
  *内部* 所宣称的模棱两可的套件——正框被探测到它
  与 Bonferroni- 紧接t- 中间线的边界( 蒙特卡洛只审计 :
  a QMC或LHS批量建立无平移法),瓦瑟斯坦或
  总变量球完全在其参考原子网格上评价
  (加上封闭式TV移动),和一动一动,限制在
  `interval`支持被两分法探测到
  支持,得分准确: 法律是成员
  引用和无引用网格分数,所以仅使用网格的债权在
  这个 每项索赔以下
  或违反预期超过预期的限制
  根据成形会员法提供的津贴为`falsified`,
  假设是追踪。 索赔从未在名义上得到核实。
* a 已申报的DRO验证边界由自己审计(`dro_scope:`)
  检查 : 每件物品的标记结果索赔来自 IR 和
  证书自己的有效标记, 以及一个超过 模型 的标签
  允许 —— 精确于一个连续体 套叶无限制,经验性超过 a
  参数法,或自相矛盾的证书——是`falsified`,带有
  `dro_scope_overclaim`发现. 宣布无边界的结果是 `not_run`:
  没有权利要求,没有反驳, 外国结果被审计而不是
  重写.

在不确定性部分中宣布的每个客观和约束操作员都会得到`coverage:`检查,以命名审计它的常规. 一个没有独立常规的操作员以`operator_unverified`的发现彻底地不进行审核:核查员从不通过取代名义评价来评定风险合同。

证书中从未包含一个没有状态的号码:一个未测量的数量是`null`,一个状态是`not_run`,从来没有编造的`0`.

## 严格的JSON文物

`write_artifact(path)` 校正了报告与包装的 schema `statistical-verification-1.1.json` 和失败的合同断言,与 `allow_nan=False` (所以是 `NaN` 或 `Infinity`, 曾经滑过升而未腐蚀文件) 并返回 `file_digest(path)`. `read_verification_artifact`在文件"`schemaVersion`"上发文:`1.1`文件根据"计划"和"合同主张"重新验证,`1.0`在"合同"落地前所写的文物("`tests/fixtures/statistical-verification-1.0-legacy.json`"保留了"一")被"`statistical-verification-1.0.json`"进行验证并阅读时没有经过改造的合同字段. 两人在解析时间都拒绝`NaN` /`Infinity`的令牌. 文摘与内容对齐:`problem_digest`将决定性问题命名为"决定";`digest`将整个不确定性意识文档命名为"确定";`write_artifact`将返回的值覆盖了文件. 有效载荷中的每个浮点都是有限度的; 未计量的值为`null`.

## 选项

| 选项 | 默认 | |
|---|---|---|
| `n_samples` | 512 | 得分的蒙特卡洛/QMC情景 |
| `seed` | 20261201 | 流独立立方体种子; 除了 `sampling.wall_time_s`, 同样的选项和问题给出一个字节相同的报告 |
| `confidence` | 0.95 | 机会证书的单面水平, 参考间隔的双面水平 |
| `method` | `monte-carlo` | `monte-carlo` (provenance `IID`) \| `sobol` \| `latin-hypercube`;只有`IID`挣取等分间隔. |
| `scramble` | `True` | 只索博:`True`是随机化的QMC;`False`是定子序列. |
| `rqmc_replicates` | 0 | 为随机化-QMC期望间隔所拼接的索布尔复制(0或至少2) |
| `value_range` | `None` | 已宣布目标几乎确定, 从而允许 Hoeffding 间隔 |
| `bootstrap_replicates` | 2000 | CVaR 间隔重印 |
| `cvar_alpha` | `None` | 强制此尾端的 CVAR 证书 |
| `adversarial_samples` | 32 | 设定中心,每个对峙目标 |
| `traces_max` | 8 | 报告中的伪造痕迹 |
