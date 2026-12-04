# 不确定的量化

`orbitopt.science.uq`解答了当一个案例的输入不是单数而是分布时其输出会发生什么,以及输入的价值. E15-07:Monte Carlo 轨道传播(直接和代用加速),这种差异分裂使得模型的自身不确定性与投入分离",其覆盖范围为*测量*而不是断言的置信间隔,以及一个独立设计和一个闭式表格会不同意的差异分解灵敏度排名(Sobol).

每个函数都说[experiment contract](experiment-contract.md):一个`InputUncertainty`绑着一个模型 id,抽样行在评价前符合合同(整体输入四舍五入,域外行被拒绝),每个报告的数字都标明其单位,种子和成本.

## 输入,不是点

`InputUncertainty`将一个案例的申报输入配对,各配一个分布:一个间隔的`uniform`,或者一个以窗口为中心的`truncated-normal`——两种类型,其数量不能离开申报的界限. `uniform_window`和`truncated_normal_window`从一个[surrogate design window](surrogates.md)建立整个光谱,所以这个被宣传的区域是这个区域被教授了一个元模,`uncertainty_for_case`是用默认分数来完成的. 截断的常态在整体投入上被拒绝:四舍五入会静静地改变分布.

```python
import orbitopt.science as sci
from orbitopt.science.uq import uniform_window, propagate_direct

heat = sci.case("e15.heat-1d-steady")
unc = uniform_window(sci.design_window(heat))
est = propagate_direct(heat, unc, 4096, seed=4)
est.mean, est.standard_error, est.mean_ci          # what the output is
est.quantiles, est.variance_ci                     # how it spreads, and how sure that is
```

`propagate_direct`从光谱中绘制即位数行,对每个光谱的*模型*进行评价,并返回平均差(带有靴子间隔), quantiles和95%的间隔. 同样的种子,同样的答案。

## 直接,或教授元模

`propagate_surrogate`评价一个装配的元模,超过更多的样本,而成本为零. 其报告按总差异法将产出差异分为:

- **参数差异** – 元模的刻度在输入上的传播
  分配:投入的价值;
- **代理差异** — 元模型自身预测的正方形
  标准偏差: *模型的无知*值多少.

两者分别报告,从未合并. 一个元模型是一个装配的物体,而不是甲骨文,所以当一个直接引用通过时,加速度会得分: `bias_in_reference_standard_errors`在参考单位中表示,廉价的平均值从昂贵的单位着陆有多远.

## 测量的覆盖范围

`measure_coverage`并不声称它的间隔是正确的:它需要许多小的样本(每个太小,无法直接传播),构建每个样本支持的间隔,并算出间隔捕获参考平均值的频率. `UQStudy`运行整个报告一个案例——设计,两种传播,两种覆盖评分,两种敏感表——`uq_study(...).markdown()`编成,其内容摘要忽略了时钟.

## 敏感性,交叉检查

`sobol_sensitivity`从一个萨尔特利设计中估算出一阶和总的索布尔指数:两个即输入分布的区块`A`和`B`(一个拼接的低离散序列*看着*独立逐行进行,而不是,这偏向了估计者——由于这个原因,这里的设计是统一的),每个区块之间的输入交换一个混合矩阵. 设计行的bootstrap重印给每个索引一个间隔.

排名只有在独立的东西重复时才会被接受:相同的设计运行在安装的元模(`sensitivity_surrogate`)中,其与模型自己的表的协议被报道为斯皮尔曼排名关联和最差的指数差距. 对于石神案,有第三个检查这个估测器没有执行可以伪造——闭式索博尔表(`orbitopt.science.cases.ishigami.analytic_sobol`),由函数的ANOVA分解而产生;总指数为`x3`(0.2437,单是`x1`-`x3`交互)是手卷估测器掉入的陷阱.

## 调查证据

该基准宣传每个已登记的案例,并按参考大小进行石神交叉检查——一个百万样本的蒙特卡洛对照分析时刻,以及一个16 k点的萨尔特利设计,其靴子间隔必须包含封闭式指数:

```
PYTHONPATH=src python benchmarks/bench_e15_07_uncertainty_quantification.py \
    -o docs/benchmarks/e15_07_uncertainty_quantification.json
```

目前运行中,每例轨道传播表和量测覆盖范围为[docs/benchmarks/e15_07_uncertainty_quantification.md](../benchmarks/e15_07_uncertainty_quantification.md).

## 这一点没有声称

截断的常态是截断的*边界*,因此一个被宣布的界限松散的病例会背负一个高斯人之前的尾巴;覆盖度是对照蒙特卡洛参考物来测量的,因此它继承了该参考物的噪声(报告为标准错误,没有隐藏);一个索博指数只将输入量排在所宣布窗口之上——不同的窗口是一个不同的实验;代位差异只是像元模型的不确定性估计那样诚实地为它提供素材,这就是为什么它被报告在一种测量的偏差之外,而不是自己.
