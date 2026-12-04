# 代理代理人 模型

一个元模型代表一个模拟器,而有些东西在搜索时会发现:一个巴耶斯选手(E15-05)需要一个告诉它在哪里不确定的模型,一个多真实性计划(E15-06)需要一个它能定价的错误,一个不确定性研究(E15-07)需要一个它能相信的它所宣称的不确定性. `orbitopt.science.surrogates`是这些任务共享的登记册:一个适配和预测接口,一个每模型的评分路径,以及一个报告说明模型的每个错误和校准在同一行.

套件需要`numpy`和`scipy`(`orbitopt[solvers]`外加). 其上方的合同层仅保留标准图书馆;名称是再出口的懒惰,所以`from orbitopt.science import surrogate_study`工作,只有在第一次接触时才进口`scipy`.

## 接口

| 对象 | 作用 |
|---|---|
| `Surrogate` | 超参数输入,`fit(dataset)`出局. 冻结数据类;`label`用它得到的超参数使模型. |
| `FittedSurrogate` | `predict(design)`和`predict_si(inputs_si)`,加上`hyperparameters()`——装配后实际使用什么配体. |
| `Prediction` | `mean`,`std`(预测),模型区分它们的地方,`latent_std`(仅反应表面). `interval(level)`需要`std`. |
| `SURROGATES`, `surrogate(name, **hyper)`, `register_surrogate` | 登记簿,按名称键:`surrogate("gp", kernel="matern32")`. |
| `regression_metrics`, `calibrate`, `cross_validate` | The scoring every model shares, in `base.py`. |

没有任何诚实的不确定性索赔的模型设置了`std=None`. 然后校准报告*未测量*而不是发明宽度:当间隔来自模型时,覆盖栏才值得阅读.

交叉验证居住在`base.py`,而不是每个模型上,因此没有模型可以悄悄地选择更简单的折叠. 研究中的每个模型都安装在同一行,在同一被搁置的行上得分,并按通过顺序报告.

## 数据来自何处

一个代词意味着它只被教过的区域的东西,所以这个区域是数据:`design_window(case, fraction)`围绕合同本身的犬形输入物——半宽`fraction × |canonical|`,或者在犬形值为零的申报范围的`fraction`,夹在申报的界限上. `sample_design`对该盒子内注册的病例进行真正的评价(每点一个`evaluate`,播种拉丁超立方体,墙钟和计算度量精确记录为运行记录),整数输入在案件问询前按申报单位四舍五入,因此没有任何一行要求47.3面板.

```python
import orbitopt.science as sci
from orbitopt.science import cross_validate, design_window, sample_design, surrogate

window = design_window(sci.case("e15.heat-1d-steady"), 0.25)   # L in [0.75, 1.25] m, and so on
data = sample_design(sci.case("e15.heat-1d-steady"), window, n=40, seed=1)
scored = cross_validate(surrogate("gp"), data, folds=5)
scored.pooled.r2, scored.oof.coverage(0.95)
```

Fitting happens in normalised coordinates `[0,1]^d`, so a length scale or a
polynomial coefficient means the same thing for `q` in W/m³ as for `L` in m; the
public boundary is SI in both directions.

## 两次分居,都记录在案

`split_dataset`将主样切入训练池和测试集,并保留每行的*主索引*,因此报告可以说明分离,审查者可以检查:交叉验证只发生在训练池内,测试集没有其他用途——不用于适合,也不用于选择模型. 两者都是外证;只有测试集从未触碰过.

一个诚实的皱纹 研究计数: 不同的行可以携带相同的设计点, 因为一个被取样到少数层次的整数输入会重复。 指数保持不相连,而分割则保持分裂,但重复一个训练分数的测试行并不是独立的证据. `SurrogateStudy.design_duplicates`报告数量,报告在表上如此表示——关于唯一输入为整数网格大小的普瓦松案,所有十个试验行都重复了一个,其试验栏则一言不发.

## 校准

`calibrate`对照搁置的真理得分为模型自己的正常间隔:每个名义水平的经验覆盖度(68%和95%默认),标准化残片`(truth − mean) / std`的平均和标准偏差,最高水平的平均间隔宽度. 单是报道,就会受到偏颇的模型的赞誉,其间隔之广太荒谬了; `z_std`靠近1,`z_mean`靠近0是最重要的读物,宽度就是覆盖成本.

研究还列出了每个模型的装配,并标出需要注意的读数而不是隐藏的读数:一个固定在束缚上的长度尺度(模型读数接近线性,或比设计解数更粗糙),一个像折叠一样多自由度的多音节(其间隔是乐观的,因为适切的插图),一个没有句子的拉索.

## 模型

| 名称 | 这是什么 | 不确定性 |
|---|---|---|
| `gp` | 一个高斯进程,`kernel="rbf"`或`"matern32"`,`length_scale`,`signal_std`和`noise_std`,由L-BFGS-B安装,从随机重启中将边际可能性最大化;通过一个数字将其固定. 在中心,缩放的目标上为零-平均值,所以趋势由常数Kriging平均值加上共变. | 预言`std`和`latent_std`从后or;焦急升级,直到丘洛斯基成功. |
| `poly-ols` | 在完全全度单方形的基础上最小的方形. | `s²(1 + leverage)`:一个训练点的分数优于一个被搁置的分数,模型表示多少. |
| `poly-ridge` | 与`L2`罚相同;`dof`有效计数,`trace((ZᵀZ/n + λI)⁻¹)`. | 如上,随着剩余规模的缩小。 |
| `poly-lasso` | 与`L1`惩罚相同的依据,通过格莱姆矩阵上的坐标归位法安装;`n_active`和`active_terms`记录了幸存下来的. | 上面写着: 一个没有报告坏消息的拉索 |

`default_models()`是默认进行的研究名册:`gp(rbf)`,`gp(matern32)`,`poly-ols(degree=2)`,`poly-ridge(degree=3)`,`poly-lasso(degree=3)`. 模型是一个被冻结的数据类, 上面有`surrogate_name`和`Surrogate`协议, `@register_surrogate`将其放入登记册:

```python
from dataclasses import dataclass
from typing import ClassVar
from orbitopt.science.surrogates import Prediction, register_surrogate

@register_surrogate
@dataclass(frozen=True)
class MedianOfNearest:
    surrogate_name: ClassVar[str] = "median-knn"
    k: int = 5

    @property
    def label(self) -> str:
        return f"median-knn(k={self.k})"

    def fit(self, dataset):
        return _NearestFit(dataset, self.k)     # any FittedSurrogate
```

## 当GP拒绝时

`GaussianProcess.fit`在没有重启时提升`SurrogateFitError`,达到有限的边际可能性. 在紧凑的组合设计上,RBF可能性没有内部最佳的发现,一个静静地返回平坦的模型的配体会比说失败的配体更糟糕. `surrogates.recovery`是竞选圈 与失败。 `fit_with_recovery(dataset, restarts=…, seed=…,
policy=…)` 返回平原 GP 适中, 不变, 只要它成功—— 一个健康的运动不会被现存的层层所扰动—— 在拒绝时, 要么传播错误( `RECOVERY_RAISE`) , 要么代用 `regularized_gp`( `RECOVERY_FALLBACK` , 运动默认): 一个GP , 每个超参数都来自数据 —— 从设计本身的双向分布, 单位信号固定在标准化目标上, 一个5%的噪音底部, 并且没有任何搜索, 这也是它不能失败一个合适的方法的原因 。 无论是哪种方式,它都会返回适配加一个`SurrogateFitEvent`,命名舞台,要求的重启,设计的条件,以及被替换的东西.

倒数计时是故意沉闷和故意不确定的:除了贴合点以外,它的预测点超过了它所提供数据的传播范围,因此,一项收购活动继续支付在那里进行真正观测的费用,而不是相信它从未贴合的表面。 这一事件使得替代物在之后可以审计。 `AutonomousCampaign.surrogate_events`因此进入竞选记录, 以及E15-10报告除了完成率外, 还会显示每件武器回收量。

## 研究报告

`surrogate_study(case)`运行名册结束并返回一个按序排列的`SurrogateStudy`(`to_dict`,`json`,`digest`)和制作的`markdown`. 它是一个文件,刻意不是一种经过计划验证的动脉:`schemaVersion`和`format`随它旅行,`digest`是一个比它数量多的犬科文摘,因此报告可以以内容为主.

除了精确度和校准度外,每模型在合同的条形输入上得到一个参考比较. 模拟器本身的参考漏洞首先被报告,因为一个元模型不能根据一个目标来判断,模型本身错过了——在热例中,65-节点方案与3.1e-12 K的封闭表匹配,所以代号的8.8e-3 K漏洞完全属于它自己的(答案的0.0026%,合同外的代号验证容忍4.4e-6 K,这是代码检查而不是元模型预算). 相对错误报告在绝对错误旁边,因为没有尺度,容忍是毫无意义的。

The numbers for all four E15-01 cases, on the default roster with 40 design
points each, are committed as
[`docs/benchmarks/e15_03_surrogate_registry.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e15_03_surrogate_registry.json)
with the same report as
[markdown](../benchmarks/e15_03_surrogate_registry.md):

```
PYTHONPATH=src python benchmarks/bench_e15_03_surrogate_registry.py --n 40
```

在那次试验中,RBF进程将热病病例复制到`R² = 0.9999`,其测试范围为90%,而标称95%与`z_std = 0.96`%——时间间隔为适当大小。 同一窗口使 Matern 进程过度分散(`z_std = 0.46`, 平均宽度11 K 相对于 1.8 K 测试 RMSE ), 即失败模式校准存在用来曝光而不是用于追逐的bug.

## 优化工作的科学研究

优化工作台中的**图书馆-科学研究**向一个不在终端的读者显示同样的报告:一个拾取器中的四件E15-01案,他们的记分卡和参考比较从`docs/benchmarks/e15_03_surrogate_registry.json`逐字得到,以及一个重播按钮,用其记录的参数和种子重新运行所选研究,并将每个复制的数字与记录进行比较——所测量的次数除外,因为这些是重播不能重复的。 徽章读作*复制记录*或*记录不同*, 文摘线则显示两条散列和它们之间的东西,

Two digests can differ by build noise alone. A replayed number within 1e-8
relative of the record's (`REPLAY_RTOL` in `orbitopt.viz.optimize.science`) is
the record's own value computed on another numpy/BLAS build. Replaying the
committed record on macOS arm64 (numpy 2.5.4) and in the locked CI env
(linux-64, numpy 1.26.4, OpenBLAS) moved every deterministic number, meaning
the simulator's evaluations and the three polynomial fits, by at most 6.3e-11.
When that is all that differs, the badge still reads *reproduced record* and
the line says the digests differ only by build noise. Anything beyond the
tolerance is a real difference, grouped by model. On both of those builds the
real differences sit in the two Gaussian processes. Their marginal-likelihood
optimiser lands on a different optimum from the same data (for
`e15.poisson-unit-square`'s RBF kernel, log marginal likelihood 80.8 in the
record against 105.5 on the Mac), so their scores, coverages and reference
values move by up to tens of percent. A coverage that moves is shown in whole
points, such as 1 of 30.

情节保持了记录的两段分离的可见性. 真正的评价用蓝色绘制——训练设计的填充点,被搁置测试行的空洞点,模拟器自身真实曲线在被扫荡输入上的固态线——代预测是一条带有自己遮蔽的95%间隔的破折绿线,因此模型的意见永远不能被误读为测量. 地块下面的琥珀板预计会比同一片地块改善:装配的模型会问下一个问题,而不是一个观察. (将对其采取行动的主动学习循环仍然是E15-05的工作;标签显示获取,而不是运行一个).

## 限制,说明

* 高斯的过程很密集:Cholesky的`O(n³)`和记忆中的`O(n²)`. A级
  几百个设计点是工作范围,
  需要一个诱因点变量,该变量不在本登记册中。
* 无噪声测定模拟器的边际可能性在
  噪声词,所以`noise_std`坐落在它的下界和预测间隔处.
  反应表面是自己的。 研究在其笔记中说到这一点.
* 在它的边界附近摆动一个长度尺使GP行为像线性模型
  在窗口上,这是数据的一个属性,报告标出它。
* 无异同位素平均函数、无衍生观测、无分批
  多输出 模型,无活动学习循环——获取是E15-05的工作.
* 综合学位为总学位,基础在组合上增长:55
  terms at degree 3 in five inputs, so the penalties are not optional in practice
  并且研究报告了自由的有效程度,而不是该术语的计算。
