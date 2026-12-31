---
title: Improve the search method
nav_order: 2.4
description: Let orbitopt evolve a better search program, judge the result and use it in a project.
---

# 改进搜索方法

`solve tour`找到有搜索程序的路线. 内置的就是分化演化. 一个**方法运行**寻找一个更好的程序. 它会改变当前最好的程序,给新版本的训练问题打分,如果做得更好则会保留. 更改为随机编辑,或使用模型语言来写作. 最后,运行的成绩是搜索从未使用过的少数关于被搁置问题的节目。

改进方法,当你的许多问题 搜索有分歧。 对于一个难题,`--effort thorough`成本更低.

## 尝试循环

`demo`套件具有小的测试功能并用秒结束. 它不要求模型.

```bash
orbitopt evolve run --suite demo --programs 20 -o runs/method-demo
```

```text
               program  training  held-out
  baseline          #0    0.3173    0.2645
  best              #7    0.8863    0.8778
  The best program also beats the baseline on the held-out problems.
```

1的分数表示程序符合最有名的答案. 高点更好 被搁置得分决定. 一个只在训练中获胜的节目已经学会了这些问题,而不是更好的搜索方法.

<figure>
  <a href="assets/research-method.png"><img src="assets/research-method.png" alt="A finished method run on the Research page, with the scores of the first and the best program and a chart of the score by program."></a>
  <figcaption>The same run in the app.</figcaption>
</figure>

## 开始真正的运行

`gravity-assist`套间设有14出行训练并8出行. 跑步需要几个小时

In the app, click **New › Improve the method**. Choose the suite and set the caps.
For model proposals, use **Connections…**, select the model in the form and
check both the call and token limits. Click **Start run**.
The chart shows progress. The run continues when you close the app.
Use **Tasks** to return to it. To resume an interrupted environment-based run,
select the original provider and model. Resume uses the remaining budget.
You can also [describe the run in a chat](https://github.com/zangjiucheng/orbitopt/blob/main/docs/guide.md#set-up-work-by-chat). **Run it again** on a finished run
opens the form with the settings of that run.

在命令行上,没有模型:

```bash
orbitopt evolve run --suite gravity-assist --programs 50 -o runs/method-1
```

用模型, 供货商可能会向您收费。 如[Providers](https://github.com/zangjiucheng/orbitopt/blob/main/docs/agent/providers.md#configuration-from-the-environment)所描述的那样,在`.env`文件中设置`LLM_MODEL`,`LLM_BASE_URL`和`LLM_API_KEY`,并设定调用和令牌的上限:

```bash
orbitopt --env-file .env evolve run --suite gravity-assist --provider env \
  --max-calls 60 --max-tokens 400000 --programs 50 -o runs/method-2
```

盖为坚相. 如果跑步提前停止,`orbitopt evolve resume runs/method-2`会在同一封顶内完成. 将密钥出库.

## 判断结果

```bash
orbitopt evolve report runs/method-2
```

使用新程序时, 只有当它比被搁置问题的基线有明显的差值时。 和DeepSeek一起跑一次就得出了这个结果:

| 程序 | 培训 | 被搁置 |
|---|---|---|
| 基线 | 0.7907 | 0.8598 |
| 最佳的60 | 0.8777 | 0.8571 |

最好的方案在训练中获胜,而不是在被搁置的问题上获胜,因此跑步没有找到更好的方法.

## 在工程中使用程序

1. 保存最佳程序的源 :

   ```bash
   orbitopt evolve report runs/method-2 --json \
     | python -c "import json, sys; print(json.load(sys.stdin)['best_source'])" > better.py
   ```

   在应用程序中,**最佳程序**下有同源,在**整个程序**标签上.

2. 再问一个问题:

   ```bash
   orbitopt solve tour runs/mars-2028 --solver better.py -o runs/mars-2028-better
   ```

3. 比较整个delta-v,同意的搜索次数和时间.

上面运行的最好程序从未结束于[Mars project](project.md)的大多数搜索. 那次旅行只有两个变量。 所有搜索点在一个地方相遇,然后程序永远地等待着一个新的. 完成的搜索发现了与内置方法相同的4,045.6 m/s.

新的`gravity-assist`运行拒绝此类程序。 每个节目还必须在两次短途旅行中完成,才能领跑. 分数本身不计时间. 该运行的程序大约需要同一时间,0.4到0.6 s用于每次搜索.

## 自己写套房

写一个套房 当你的问题与内在旅行不同。 一个套房是一对问题集,一个用来训练,一个用来坚守. 加入[`src/orbitopt/evolve/suites.py`](https://github.com/zangjiucheng/orbitopt/blob/main/src/orbitopt/evolve/suites.py):

```python
def _cost(target: float, x: tuple[float, ...]) -> Score:
    return Score(1.0 + sum((value - target) ** 2 for value in x))


def _problem(name: str, target: float) -> Problem:
    return Problem(name, lower=(-5.0, -5.0), upper=(5.0, 5.0), budget=200, score=partial(_cost, target))


def mine() -> tuple[Suite, Suite]:
    """Shown in the app under the name of the suite."""
    train = (_problem("near", 1.0), _problem("far", 4.0))
    holdout = (_problem("other", -2.0),)
    return Suite(train, {"near": 1.0, "far": 1.0}), Suite(holdout, {"other": 1.0})


SUITES = {"demo": demo, "gravity-assist": gravity_assist, "mine": mine}
```

- `lower`和`upper`是每个变量的极限,而`budget`是:
  一个程序可能会要求分数。
- `score`取出变量并返回成本. 低点更好 对于一个破碎的
  限制,返回 `Score(cost, valid=False, reason="...", violations={"name": amount})`。
- 词典给出了每个问题最已知的成本. 达到它的程序
  得分为1. 已知成本不得为零,因为得分与其相对.
- 定义模块顶层的成本, 如这里 。 它在其他过程中运行,
  所以羊肉不起作用。
- 如果人们也会在小的,容易的问题上使用这个方法,加上几个作为
  `Suite(..., must_finish=(...))`. 不及时结束的程序会被否决.
  他们不会改变分数。
- 给两组不同的问题。 如果两者是相同的, 被搁置的分数证明
  没什么

在花上几个小时前,先检查一下套房

```text
orbitopt evolve run --suite mine --programs 10 -o runs/mine-check
```

程序在沙盒中运行,只看到极限,预算和分数. 您的成本功能运行在沙盒外, 所以只使用您信任的代码 。
