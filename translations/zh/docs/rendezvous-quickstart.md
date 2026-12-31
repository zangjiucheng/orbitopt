# 快速启动

打开预算的 LEO-RDV-001 运行,然后计算自己的运行.

## 打开预计算运行——无计算堆栈

`examples/runs/leo-rdv-001`是LEO-RDV-001的执著的Mission Studio回放,由克能克密封计划(`examples/runs/leo-rdv-001-sealed-plan.json`)所建. 额外观众就是你们需要的:

```bash
pip install -e '.[viewer]'
orbitopt view examples/runs/leo-rdv-001-scene.json
```

场景携带了地球,目标与追逐者行迹,守住中心和被扣点作为标记,以及时间线上的操纵事件.

要装入Mission Control(`orbitopt-app`)内部的跑道,用`examples/runs/leo-rdv-001`在研究页面上使用**文件夹QQ 添加文件夹...**,选择飞行并点击**在 3 D 打开**. 由于运行目录持有`rendezvous.json`侧车而出现相接面板; 并且它的`plan_digest`与`leo-rdv-001-sealed-plan.json`匹配。

## 打开 E13 闭路回放

```bash
orbitopt gnc studio --leo-rdv-001 -o runs/e13-leo-rdv-001
```

在Mission Control中,选择**运行 – 刷新 – e 13-leo-rdv -001**. **机构**条让你遵循追逐者的真实或估计. **遥测**显示导航错误和不确定性,**GNC**列出回放和验证结果. 默认工作室样本使用自己宣布的导航过程噪声并检查所记录的重力,拖曳和操纵. 独立再飞行需要tudatpy.

## 计算一个计划并核实它

Python出自相机计算堆栈(参见[quickstart](quickstart.md)):

```python
from orbitopt.rendezvous import load_reference_config, canonical_plan, verify_plan
cfg = load_reference_config()
plan = canonical_plan(cfg)          # sealed two-impulse plan, J2-targeted
result = verify_plan(cfg, plan)     # re-propagates; result.passed == all checks
print(plan.total_delta_v_m_s, result.position_error_m)
```

## 以 Flight Lab 重放

```bash
orbitopt rendezvous studio --config src/orbitopt/data/leo_rdv_001.yaml \
    --sealed-plan examples/runs/leo-rdv-001-sealed-plan.json \
    --refly-report docs/benchmarks/e12-05-refly-run/rendezvous-refly-report.json \
    -o runs/leo-rdv-001-studio
```

这写了一个新的运行而不取代承诺的示例 。 重放对照任务配置验证了被封存的计划,并检查独立报告在显示其物理判断之前是否与计划相匹配. 打开 Mission Control的运行或用 `orbitopt flight to-scene runs/leo-rdv-001-studio -o scene.json`导出.

对于新的配置,请省去`--sealed-plan`并使用`--write-sealed-plan PATH`来保存工作室使用的计划. 一旦有独立证据,就提供匹配的`--refly-report`.

## 重新运行独立的再飞行

tudatpy回飞需要跨环境堆栈,而不是这个:

```bash
orbitopt crossenv run --plan src/orbitopt/data/crossenv_e12_05_plan.yaml
```

请参看[verification report](rendezvous-verification-report.md)为每行证据分级进行文摘;[ADR rendezvous-0003](adr/rendezvous-0003-independent-refly-tudatpy.md)为再飞行设计.
