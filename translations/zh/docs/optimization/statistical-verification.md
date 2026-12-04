# 独立统计验证

`orbitopt.optimization.statistical_verification`对照参考模拟器对[uncertain problem](uncertainty.md)的候选设计进行审计. 它通过构造而独立:它从不打开解子的样本,代位或双重束缚. 而[verification guard](verification.md)的成绩则是针对它带来的决定性问题,而不是针对不确定的模型。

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

`verify_solution(uncertain_problem, solution, *, options=None, tools=None)`接受`UncertainProblem`(或它的包装文档)和`CandidateSolution`(或任何结果对象),并在从独立的立方体提取的新情景中评价嵌入式问题本身——当方法与切片允许时,通过每一个被宣布的定律本身的四元函数转换;`exponential`定律是从同一制服反转的. `candidate_from_result`将一个E16解析结果(或任何显示`x`,`solver_id`,`expected_objective`和`evidence`字段的物件)转换为`CandidateSolution`,只按名称读取这些字段,所以第三方候选人按同样条件审计.

## 判决分类

报告状况是对所检查的最严重的判决(`not_assessed`, 不要将`qualified`报告读作证明:每次检查都是在所要求运行的置信度(Clopper-Pearson和Hoeffding的准确性,学生和靴子间隔的不对称性)上自制的语句. 没有多重更正贯穿检查范围,因此,一份带有`k`决定性统计检查的报告只能由工会联合在`1 - k * (1 - confidence)`进行; Bonferroni联合可行性证书是一份联合声明。 `coverage:`只检查一个操作员的常规名称:它可以拒绝一个操作员,但从不计算为通过的证据. 判决被选为失败终结:反驳胜过一切,没有任何决定性因素是`not_assessed`,而不是无罪开释,公开的合同缺口或无人声称的统计将`inconclusive`的判决封顶.

| 状态 | 含义 |
|---|---|
| `falsified` | 数字篡改:一个*观察*方案违反硬约束,使模拟器提升,返回非无限值,或者将目标评分比索赔差超过`objective_rtol`. 一个痕迹就足够了。 |
| `rejected` | 统计拒绝:精确的Clopper-Pearson信心约束否定了机会合同,或者索赔或风险操作员的间隔排除了测量值. 没有任何一种情况是错的;综艺社说,索赔不能维持。 |
| `qualified` | 每一次评估的检查 都有其内在的耐受性 每一个解答者的要求都得到了确认 没有合同漏洞 |
| `inconclusive` | 在要求的置信度上,检查无法达到约束(样本,`worst_case`轴没有定律),或者核查人必须分级的合同不能分级——见下文合同空白。 |
| `not_assessed` | 无运行:候选人违反变量框,因此模拟器从未被调用,或者审计本身无法运行. |

## 合同失效

通行证只能凭证据予以受理,没有证据的,不予记录,不得解释. 每个报告都包含一个`contract`区块:`status`区(`satisfied`为通行证,`refuted`为反驳,`incomplete`当空隙打开时,`not_assessed`别处),`pass_admissible`区,以及`gaps`区列表,每个列表都有代码,消息和可选目标:

| 空白代码 | 记录了什么 |
|---|---|
| `sampling_skipped` | 抽样是合同的一部分,但无法绘制独立的立方体;抽样检查没有运行 |
| `operator_not_graded` | a `worst_case`合同从未检查:没有设定,没有对手,或者没有可行的开始 |
| `operator_not_gradeable` | 光谱要求签订一份合同,该核查员不能约束:`dro_expectation`目标或约束,其构建的定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员定员 |
| `hard_unscored` | 硬约束没有得分的幅度 |
| `claim_untestable` | 解答中声称没有执行的检查可以测试的统计数据 |
| `claims_corrupted` | 索赔价值是非无限的或错误的; 被丢弃,检查无法运行 |
| `internal_failure` | (a) 审计本身; |

`verification_contract_errors(document)`对书面文件主张同样的规则——`qualified`判决需要一个认证等级,一个满足的合同,没有漏洞,至少一个执行的检查和没有反驳的检查——它由`write_artifact`和`read_verification_artifact`两个操作,所以手写通行证不能往返.

`certificate_tier`将实际的通行证从最强到最弱:`ANALYTICAL_DUAL`(保留:这一管道中没有一层记录证明的双重约束,而且记录的分析从未证明),`STATISTICAL_BOUND`(保留在已执行统计证书上的通行证),`EMPIRICAL_CHECK`(仅保留已执行的伪造支票),`FALSIFIED`(有证据推翻)和`UNVERIFIED`(每个非通过判决)。 作者在写字节前用包装的`statistical-verification-1.1.json` schema *和*验证合同断言.

对抗性阶段支持伪造,它从未证实:其情景计数(`adversarial_samples`中心缩放到预算设定半径)是一种预算,而失误证明什么也没有. 它搜索了预算的不确定因素,以确定违反限制和最大目标的情况,将最坏的情况记录为`worst_case`与`tier: numerical_falsification`的核对。

## 信任范围

每个统计证书都说明其样本大小和间隔,读者可以重新判定其全部内容:

* 机会合同和可行性
  **克洛珀-皮尔逊** 受Bernoulli侵犯,没有正常情况
  近观. 可行性证明报告
  满意率 单面认证下限 信任水平
  样本大小,直接联合所有约束,保守
  邦费罗尼捆绑. 合同`P(violate) <= epsilon`通行证(`ok`)只在
  片面的侵犯上方界限澄清了`epsilon`;它失败了(`rejected`).
  只有在单方侵犯的下限超过它时 平等尾声
  保留两侧间隔,供查询和索赔。
* 期望证书是一个学生- t 的间隔,以表示
  得分目标,加上样本平均值,加上Hoeffding的间隔值
  值范围被宣布。 将索赔与这一间隔期作比较。
  保险金是`objective_rtol`楼
* CVaR 证书( 当操作员询问时计算, 或当
  `cvar_alpha`被设定)是独立样本之上的插件尾部平均值.
  带有百分位拖曳间隔; 当无法形成间隔时,
  间隔为 `null` 与 `bootstrap_status: not_run` ——从没有数字.
  从太少的尾部图画推断出来。
* `worst_case` contracts on a *set* cannot be sampled, so they run against
  上方的框/椭圆形/编入预算的对手,而该轴则无 `law`
  使诚实的回答`not_run`——录制,而不是默默跳过.
* 中间变量证书是插件 `mean + risk_aversion * var`
  以百分位的靴子间隔覆盖独立样本,
  平均变动索赔根据预期进行额外测试
  间隔:平原上的独立下限以下的主张值
  表示不能成为这个设计的平均变量值(`rejected`).
* CVAR 证书记录同一样本的VAR;
  `value_at_risk`被测试 在一个靴子的间隔 的量。
* a `dro_expectation`物品受到法律攻击
  *内部* 宣布的模糊性集——正框被探测到它
  与 Bonferroni 密闭的 T- 间距的边界( 蒙特卡洛只审计 :
  a QMC或LHS批量建立无平移法),瓦瑟斯坦或
  总变量球完全在其参考原子网格上评估
  (加上封闭式的TV移动),以及第一组限制在
  `interval` 支持被两点法 探测到
  该支持,得分准确: 法律是成员 没有样本
  引用和没有引用网格分数,所以仅使用网格的索偿要求在
  这个 每项索赔以下
  或违反预期超过预期的限制因素
  根据成份法提供的津贴为`falsified`,
  假设是追踪。 索赔从未按名义情况加以核实。
* a 已申报的DRO验证边界由自己审计(`dro_scope:`)
  check): the tag a result claims per item is re-derived from the IR and from
  证书本身的有效性旗帜,以及一个声称超过模型的标签
  允许 —— 精确于一个连续体 套叶无限制,经验性超过 a
  参数定律,或自相矛盾的证书是`falsified`,带有
  `dro_scope_overclaim`发现. 宣布无边界的结果是 `not_run` :
  没有任何主张,没有任何反驳, 外国结果审计而不是
  重写.

在不确定性部分中宣布的每个客观和约束操作员都会得到`coverage:`的检查,以命名审计它的常规. 一个没有独立常规的操作员以`operator_unverified`的发现彻底的不进行审计:核查者从不通过取代名义评价来评定风险合同。

证书中从未包含一个没有状态的号码:一个未测量的数量是`null`有状态的`not_run`,从来没有编造的`0`.

## 严格 - JSON文物

`write_artifact(path)`证实报告与包装的Schema `statistical-verification-1.1.json`和未完成的合同断言相对应,用`allow_nan=False`(因此是`NaN`或`Infinity`,曾经滑过抬升而不是腐蚀文件)来写,并将`file_digest(path)`返回. `read_verification_artifact`发件在文件的`schemaVersion`上:`1.1`文件根据Schema和合同断言重新验证,`1.0`文物在合同落地前(`tests/fixtures/statistical-verification-1.0-legacy.json`保存一个)被验证为`statistical-verification-1.0.json`,在不经过改装的合同字段中阅读. 两人在解析时间都拒绝`NaN` /`Infinity`令牌. 文摘与它们涵盖的内容对齐:`problem_digest`命名了决定性问题,`digest`命名了整个意识到不确定性的文档,`write_artifact`返回的值覆盖了文件. 有效载荷中的每个浮点都是有限的;未测量值为`null`.

## 选项

| 选项 | 默认 | |
|---|---|---|
| `n_samples` | 512 | 得分的蒙特卡洛/QMC情景 |
| `seed` | 20261201 | 流独立立方体种子; 除了 `sampling.wall_time_s` 之外, 同样的选项和问题给出一个字节相同的报告 |
| `confidence` | 0.95 | 机会证书的单面水平, 参考间隔的双面水平 |
| `method` | `monte-carlo` | `monte-carlo`(证明`IID`)?| `sobol` \| `latin-hypercube`;只有`IID`挣得即偶数间隔. |
| `scramble` | `True` | 只索博尔:`True`是随机化的QMC,`False`是定型序列. |
| `rqmc_replicates` | 0 | scrambled Sobol replicates (0 or at least 2) for the randomized-QMC expectation interval |
| `value_range` | `None` | 在目标上宣布几乎确定绑定,从而实现Hoeffding间隔 |
| `bootstrap_replicates` | 2000 | CVaR 间隔重印 |
| `cvar_alpha` | `None` | 强制此尾端的 CVAR 证书 |
| `adversarial_samples` | 32 | 每个对抗目标探测的设定中心 |
| `traces_max` | 8 | 报告中的伪造痕迹 |
