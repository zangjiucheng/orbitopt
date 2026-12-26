# 不确定的量化

`orbitopt.science.uq`回答当一个案例的输入不是单数而是分布,以及输入值值时,它的输出会发生什么. E15-07:Monte Carlo 轨道传播(直接和代用加速),这种差异分化使模型的自身不确定性与投入分开",信任间隔的覆盖范围为*测量*而不是断言,以及一个独立设计和一个闭式表格会不同意的差异分解灵敏度排名(Sobol).

每个函数都说[experiment contract](experiment-contract.md):一个`InputUncertainty`被绑定为模型 id,被抽取的行在评价前都符合合同规定(整体输入四舍五入,域外行被否决),每个报出的数字都标明其单位,种子和成本.

## 输入,不是点

An `InputUncertainty` pairs a case's declared inputs with a distribution each:
`uniform` on an interval, or a `truncated-normal` centred in the window — the
two kinds whose quantiles cannot leave the declared bounds. The helpers
`uniform_window` and `truncated_normal_window` build the whole spec from a
[surrogate design window](surrogates.md), so the region propagated is the region
a metamodel was taught, and `uncertainty_for_case` does it at the default
fraction. Truncated normals are refused on integral inputs: rounding a quantile
would silently change the distribution.

```python
import orbitopt.science as sci
from orbitopt.science.uq import uniform_window, propagate_direct

heat = sci.case("e15.heat-1d-steady")
unc = uniform_window(sci.design_window(heat))
est = propagate_direct(heat, unc, 4096, seed=4)
est.mean, est.standard_error, est.mean_ci          # what the output is
est.quantiles, est.variance_ci                     # how it spreads, and how sure that is
```

`propagate_direct`从光谱中绘制出等分行,对每个光谱的*模型*进行评价,并返回平均值相差(带有靴子间隔),等分子和95%相差. 同样的种子,同样的答案。

## 直接, 或教授元模

`propagate_surrogate`评价一个装配了的元模型,超过更多的样本,成本为零. 其报告按总差异法将产出差异分为:

- **参数差异** – 元模的平面分布于输入上.
  分配:投入的价值;
- **代理差异**-元模自己预测的正方形
  标准偏差: *模型的无知*值多少.

两者分别上报,从未合并. 一个元模型是被安装的物体,而不是甲骨文,所以当直接引用通过时,加速度会得到分数:`bias_in_reference_standard_errors`在参考单位中表示从昂贵的单位中低廉的平均值降落了多远.

## 测量的覆盖范围

`measure_coverage`并不声称它的间隔是正确的:它需要许多小样本(每个太小,无法直接传播),建立每个样本支持的间隔,并算出间隔有多少次捕获了参考平均值. `UQStudy`运行整个报告为一例——设计,两种传播,两种报道分数,两种敏感表——`uq_study(...).markdown()`编成,其内容摘要忽略了时钟.

## 敏感性,交叉检查

`sobol_sensitivity`从一个萨尔特利设计中估计出一等和总的索布尔指数:输入分布的两个即块`A`和`B`(一个相接而成的低差序列*看着*独立行并不是,这偏向了估计者——由于这个原因,这里的设计是统一的),每个输入矩阵在区块之间互换出一列. 设计行的"靴子"重印给每个索引一个间隔.

排名只有在独立的东西重复时才会被接受:同样的设计贯穿了已安装的元模(`sensitivity_surrogate`),而元模与模型自己的表的约定被报告为斯皮尔曼排名关联和最差的指数差距. 对于"石神"案,有第三回检查这个估计器无法被伪造——由函数的ANOVA分解由手取出闭式索布尔表(`orbitopt.science.cases.ishigami.analytic_sobol`;总指数为`x3`(0.2437,单是`x1`-`x3`交互))是手卷估计器被打入的陷阱.

## 追踪证据

该基准宣传每一个已登记的案例,并按参考大小进行石神交叉检查——一个百万样本的蒙特卡洛对照分析时刻,以及16克点的萨尔特利设计,其靴子间隔必须包含封闭式指数:

```
PYTHONPATH=src python benchmarks/bench_e15_07_uncertainty_quantification.py \
    -o docs/benchmarks/e15_07_uncertainty_quantification.json
```

目前运行,每例轨道传播表和所测量的覆盖范围为[docs/benchmarks/e15_07_uncertainty_quantification.md](../benchmarks/e15_07_uncertainty_quantification.md).

## 这是没有声称的

被截断的正常是被截断的*在界限*;因此一个被宣布的界限松散的病例会背负着一个高斯人之前的尾巴;覆盖范围是对照蒙特卡洛参考物来测量的,因此它继承了该参考物的噪声(报告为标准错误,不是隐藏的);一个索博指数只将输入排在被宣布窗口之上——一个不同的窗口是一个不同的实验;而代词差异只是像元模型的不确定性估计那样诚实地支撑它,这就是为什么它被报告在一种被测量的偏差之外而不是自己.
