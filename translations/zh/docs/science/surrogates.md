# 代办 模型

一个元模型代表一个模拟器,同时搜索一些东西:一个贝叶斯选取器(E15-05)需要一个能告诉它在哪里不确定的模型,一个多真实性方案(E15-06)需要一个它能定价的错误,一个不确定性研究(E15-07)需要一个它能相信的它所宣称的不确定性. `orbitopt.science.surrogates`是这些任务共享的登记册:一个适合和预测的接口,一个每模型的得分路径,以及一个报告,报告每模型的出错和校正在同一行.

该套件需要`numpy`和`scipy`(`orbitopt[solvers]`外加). 其上方的合同层只保留了标准-图书馆;名称被再出口为懒散地,因此`from orbitopt.science import surrogate_study`工作并仅在第一次接触时才进口`scipy`.

## 接口

| 对象 | 作用 |
|---|---|
| `Surrogate` | 超参数输入,`fit(dataset)`出局. 被冻结的数据类;`label`用它得到的超参数使模型. |
| `FittedSurrogate` | `predict(design)`和`predict_si(inputs_si)`,外加`hyperparameters()`——装好后实际使用什么相机. |
| `Prediction` | `mean`,`std` (预测),而模型区别于它们的地方,`latent_std` (单是反应表面). `interval(level)`需要`std`. |
| `SURROGATES`, `surrogate(name, **hyper)`, `register_surrogate` | 登记册,按名:`surrogate("gp", kernel="matern32")`. |
| `regression_metrics`, `calibrate`, `cross_validate` | The scoring every model shares, in `base.py`. |

没有任何诚实的不确定性索赔的模型设置了`std=None`. 然后校正报告*未测量*而不是发明宽度:当间隔来自模型时,覆盖栏才值得阅读.

交叉验证居住在`base.py`,而不是每个模型上,因此没有模型可以悄悄地选择更简单的折叠. 研究中的每个模型都安装在同一行上,在同一被搁置行上得分,并按通过顺序报告.

## 数据来自何处

一个代词意味着它只被教过的区域,所以这个区域是数据:`design_window(case, fraction)`围绕合同本身的犬形输入来构建一个盒子——半宽的`fraction × |canonical|`,或者在犬形值为零的所宣称范围的`fraction`,被夹入所宣称的界限. `sample_design`在该盒子内对已登记的案件进行了真正的评价(每分一个`evaluate`,播种拉丁超立方体,墙钟和计算度量完全记录为运行记录),整数输入在案件问询前在申报单位中四舍五入,因此没有任何一行要求47.3面板.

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

`split_dataset`将主样切入了训练池和测试集,并保留了每行的*主索引*,因此报告可以说明分离,审查者可以检查: 交叉验证只发生在训练池内部,测试集没有其他用途——不是适合,不是选择模型. 两者都是出镜;只有测试集从未被触碰.

一个诚实的皱纹 研究计数: 不同的行可以携带相同的设计点, 因为一个被抽样到少数水平的整数输入会重复自己. 指数保持不相干,而分数则保持分数,但重复被训练出分数的测试行并不是独立的证据. `SurrogateStudy.design_duplicates`上报了多少人,报告在表上也这么说——关于波相生案,他唯一的输入是整数网格大小,所有十个试验行都重复了一个,它的试验栏却一言不发.

## 校正

`calibrate` scores a model's own normal intervals against held-out truth:
empirical coverage at each nominal level (68% and 95% by default), the mean and
standard deviation of the standardized residuals `(truth − mean) / std`, and the
mean interval width at the highest level. Coverage alone can be flattered by a
biased model with absurdly wide intervals; `z_std` near 1 with `z_mean` near 0 is
the reading that matters, and the width is what that coverage cost.

研究还列出了每个模型的装配,并标出需要注意而不是隐藏的读取:一个被绑入的长度尺度(模型读取的输入是近线性,或比设计解析更粗糙),一个与折叠有行一样多自由度的多音节(其间隔是乐观的,因为适切相插),一个没有句子的拉索.

## 模型

| 名称 | 这是什么 | 不确定性 |
|---|---|---|
| `gp` | 一个高斯进程, `kernel="rbf"`或 `"matern32"`, `length_scale`, `signal_std`和 `noise_std`由 L-BFGS-B自随机重启后将边际可能性最大化;通过一个数字来给它打针. 以正中,缩放为标的正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正中正上正上正上正上正上正上正上正上正上正上正上正上正上正上正上正上正上正上正正 | 预想`std`和`latent_std`从后起;焦急会升级到Cholesky成功. |
| `poly-ols` | 在完全全度单相基础上最小平方. | `s²(1 + leverage)`:训练分数优于被搁置的分数,模型表示多少. |
| `poly-ridge` | 与`L2`罚基相同;`dof`为有效计分,`trace((ZᵀZ/n + λI)⁻¹)`. | 如上所出,以收缩残平. |
| `poly-lasso` | 与`L1`惩罚相同的依据,在格莱姆矩阵上安装了坐标回落;`n_active`和`active_terms`记录了幸存下来的情况. | 如上;一个拉索,不报告坏事并说。 |

`default_models()`是默认进行的研究名册:`gp(rbf)`,`gp(matern32)`,`poly-ols(degree=2)`,`poly-ridge(degree=3)`,`poly-lasso(degree=3)`. 模型是一个被冻结的数据类, 其中`surrogate_name`和`Surrogate`协议, `@register_surrogate`将其放入登记册:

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

## 当GP被拒绝时

`GaussianProcess.fit` 在没有重启时会提高`SurrogateFitError`的最小概率. RBF的可能性 无法在内部找到最佳效果 静静返回平地模型 `surrogates.recovery`是竞选圈对失败的原因. `fit_with_recovery(dataset, restarts=…, seed=…,
policy=…)` 返回平原GP适中,不变,只要它成功——健康的运动不会被现存的地层所扰动——在拒绝的情况下,它要么传播错误(`RECOVERY_RAISE`),要么代用`regularized_gp`(`RECOVERY_FALLBACK`,运动默认):一个GP,每个超参数由数据所固定——长度从设计本身的双相相相传播,单位信号被标定在标准化目标上,5%噪声地上——并且没有任何搜索,这就是它不能辜负一个装配得来的方法的原因. 无论是哪种方式,它都返回适配加一个`SurrogateFitEvent`,命名舞台,要求的重启,设计时的调制,以及什么被替换.

倒数计时是故意的沉闷和故意的不确定:除了安装的点外,它的预测积分超过了它得到的数据的传播范围,因此,购买时不断支付在那里进行真正的观测的费用,而不是信任它从未安装过的地表。 这一事件使得替代物在事后可以审计。 `AutonomousCampaign.surrogate_events`因此进入竞选记录, E15-10报告除了完成率外还打印出每件武器回收量。

## 研究报告

`surrogate_study(case)`运行名册结束并返回一个`SurrogateStudy`来序列化(`to_dict`,`json`,`digest`)并生成(`markdown`). 这是一份文件,故意不是经过计划验证的动脉:`schemaVersion`和`format`随同出行,`digest`是一个比其数字还要多的犬形文摘,因此报告可以被内容所支撑.

除了精确度和校正度外,每个模型在合同的条形输入上都得到一个参考比较. 模拟器自己对它参考的漏洞首先被报告,因为一个元模型不能根据一个目标来判断模型本身错过了——在热量个案上,65-节点方案与3.1e-12 K的闭合形式相匹配,所以被替代的8.8e-3 K漏洞完全是它自己的(答案的0.0026%,合同外的代号-验证容忍4.4e-6 K,这是代码检查而不是元模型预算). 相对错误报告在绝对错误旁边,因为没有尺度,容忍是毫无意义的。

The numbers for all four E15-01 cases, on the default roster with 40 design
points each, are committed as
[`docs/benchmarks/e15_03_surrogate_registry.json`](https://github.com/zangjiucheng/orbitopt/blob/main/docs/benchmarks/e15_03_surrogate_registry.json)
with the same report as
[markdown](../benchmarks/e15_03_surrogate_registry.md):

```
PYTHONPATH=src python benchmarks/bench_e15_03_surrogate_registry.py --n 40
```

在这次试验中,RBF进程将热病病例复制到`R² = 0.9999`,其测试范围为90%,而标称95%与`z_std = 0.96`%——这个间隔大约是合适的大小。 同一窗口使得Matern进程过度分散(`z_std = 0.46`,正宽为11 K,对齐为1.8 K测试为RMSE),这是故障模式校正存在去暴露而不是去追逐的bug.

## 优化工作平台的科学研究

**Library → Science studies** in the Optimize workbench shows the same report to a reader who
is not at a terminal: the four E15-01 cases in a picker, their scorecard and
reference comparison rendered verbatim from
`docs/benchmarks/e15_03_surrogate_registry.json`, and a Replay button that
re-runs the selected study with its recorded parameters and seed and compares
every reproduced number against the record — measured times excepted, because
those are what a replay cannot repeat. The badge reads *reproduced record* or
*record differs* and the digest line shows both hashes and what lies between
them, with every differing value in its tooltip, so "the display matches the
experiment record" is something the page demonstrates rather than asserts.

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

剧情保持了记录的两相分明. 真实的评价用蓝色来绘制——训练设计的填充点,被搁置测试行的空心点,模拟器自身真实曲线所覆盖的被扫荡输入的坚固线——而代用预测是一条有自己遮蔽的95%间隔的破折绿线,因此模型的意见永远不能被误读为测量. 地块下方的琥珀板预计会比同一块地块有所改善:装有模型的下一步会要求什么,而不是观察. (将对其采取行动的活性学习循环仍然是E15-05的工作;标签显示获取,它不运行一个).

## 说明的限制

* 高斯的过程是密集的:Cholesky中的`O(n³)`和记忆中的`O(n²)`. A级
  几百个设计点是工作范围,
  需要一个诱导点变量,该变量不在本登记册中。
* 无噪声决定模拟器的边际可能性在
  噪音词,所以`noise_std`坐落在它的下界和预测相间
  反应表面是自己的。 研究在笔记中这样说.
* 相接的长度尺使其GP行为像线性模型.
  在窗口上,这是数据的一个属性,报告标出它。
* 无异同位素平均函数、无衍生观测、无分批
  多输出的模型,没有主动的学习循环——获取是E15-05的工作.
* 综合学位为总学位,基础在组合上增长:55
  terms at degree 3 in five inputs, so the penalties are not optional in practice
  并且研究报告了自由的有效程度,而不是该术语的计算。
