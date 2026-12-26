# 轨道Opt 1.0放行接受(E33-02.

E33-01号货船的离线出入口 从寄存器根中运行 :

```sh
PYTHONPATH=src python3 -m orbitopt release-acceptance -o /tmp/release-acceptance
```

它只在每次检查通过时退出0并写出`release-acceptance.json`(Digest-bound,格式为`orbitopt.release-acceptance/1`)到输出目录. 与`tests/test_e33_02_release_acceptance.py`相同的检查运行;全测试驱动两个真正的解析器运行并需要几分钟.

这五张支票在`orbitopt.acceptance`:

1. **引导工作台流动** — 一个捆绑的例子通过
   编译、确认(人类大门),在
   离线模拟提供商, 到达一个`VERIFIED`芯片, 重放`EQUAL`,
   其科学报告载有独立的警卫判决,
   预算。
2. **地球火星工作流程**-一种表格构建、审查、批准和
   仅对注入的候选人运行工作流程(无评价员,
   宣传器或网络),被封装的捆绑重放`passed`.
3. **最终判决**-未验证的`fc001`例为:
   `UNVERIFIED`和`not_assessed`在报告中的索赔,以及
   `inconclusive` 证据封印 验证但阻断
   资格门。
4. **裁决失败** — 一个未知语句无法编译, 失败
   警卫级别显示为`failed` 和被篡改的密封
   捆绑封住一个`failed` 判断出大门的街区。
5. **封接下线重放**-被冰冻的地球火星捆绑合格
   一份有经证实的封条的干净副本中 被冻结的目录是
   字节相同之后。 兹报告`qualification_reproduced`.
   honestly as `false`: replay re-derives screening and the
   独立参考,而不是评价资格。

升起的检查被记录为因出错而失败,所以一个被中断的工作流程不会隐藏其他的工作流程.
