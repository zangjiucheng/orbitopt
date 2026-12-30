---
title: Improve the search method
nav_order: 2.4
description: Let orbitopt evolve a better search program, judge the result and use it in a project.
---

# Improve the search method

`solve tour` finds routes with a search program. The built-in one is differential
evolution. A **method run** looks for a better program. It changes the current best
program, scores the new version on training problems, and keeps it if it does better.
The changes are random edits, or a language model writes them. At the end the run
grades the best few programs on held-out problems that the search never used.

Improve the method when many of your questions have searches that disagree. For one
hard question, `--effort thorough` costs less.

## Try the loop

The `demo` suite has small test functions and ends in seconds. It asks no model.

```bash
orbitopt evolve run --suite demo --programs 20 -o runs/method-demo
```

```text
               program  training  held-out
  baseline          #0    0.3173    0.2645
  best              #7    0.8863    0.8778
  The best program also beats the baseline on the held-out problems.
```

A score of 1 means that the program matches the best known answer. Higher is better. The held-out score decides. A
program that wins only in training has learned those problems and not a better way to
search.

<figure>
  <a href="assets/research-method.png"><img src="assets/research-method.png" alt="A finished method run on the Research page, with the scores of the first and the best program and a chart of the score by program."></a>
  <figcaption>The same run in the app.</figcaption>
</figure>

## Start a real run

The `gravity-assist` suite has 14 tours to train on and 8 held out. A run takes hours.

In the app, click **New › Improve the method**. Choose the suite and set the caps.
For model proposals, use **Connections…**, select the model in the form and
check both the call and token limits. Click **Start run**.
The chart shows progress. The run continues when you close the app.
Use **Tasks** to return to it. To resume an interrupted environment-based run,
select the original provider and model. Resume uses the remaining budget.
You can also [describe the run in a chat](guide.md#set-up-work-by-chat). **Run it again** on a finished run
opens the form with the settings of that run.

On the command line, without a model:

```bash
orbitopt evolve run --suite gravity-assist --programs 50 -o runs/method-1
```

With a model, the provider may charge you. Set `LLM_MODEL`, `LLM_BASE_URL` and
`LLM_API_KEY` in a `.env` file as [Providers](agent/providers.md#configuration-from-the-environment)
describes, and set a cap on calls and tokens:

```bash
orbitopt --env-file .env evolve run --suite gravity-assist --provider env \
  --max-calls 60 --max-tokens 400000 --programs 50 -o runs/method-2
```

The caps are hard limits. If a run stops early, `orbitopt evolve resume runs/method-2`
finishes it within the same caps. Keep the key out of the repository.

## Judge the result

```bash
orbitopt evolve report runs/method-2
```

Use the new program only if it beats the baseline on the held-out problems by a clear
margin. One run with DeepSeek gave this result:

| Program | Training | Held-out |
|---|---|---|
| Baseline | 0.7907 | 0.8598 |
| Best of 60 | 0.8777 | 0.8571 |

The best program won in training and not on the held-out problems, so that run did not
find a better method.

## Use the program in a project

1. Save the source of the best program:

   ```bash
   orbitopt evolve report runs/method-2 --json \
     | python -c "import json, sys; print(json.load(sys.stdin)['best_source'])" > better.py
   ```

   In the app, the same source is under **Best program**, on the **Whole program** tab.

2. Ask an earlier question again with it:

   ```bash
   orbitopt solve tour runs/mars-2028 --solver better.py -o runs/mars-2028-better
   ```

3. Compare the total delta-v, the number of searches that agree, and the time.

The best program from the run above never ended on most searches of the
[Mars project](project.md). That trip has only two variables. All points of the search met
in one place, and the program then waited forever for a new one. The searches that finished
found the same 4,045.6 m/s as the built-in method.

A new `gravity-assist` run rejects such programs. Each program must also finish on two
short tours before it can lead. The score itself does not count time. The programs of that
run needed about the same time, 0.4 to 0.6 s for each search.

## Write your own suite

Write a suite when your problems differ from the built-in tours. A suite is a pair of
problem sets, one for training and one held out. Add it in
[`src/orbitopt/evolve/suites.py`](../src/orbitopt/evolve/suites.py):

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

- `lower` and `upper` are the limits of each variable, and `budget` is the number of
  times a program may ask for a score.
- `score` takes the variables and returns the cost. Lower is better. For a broken
  limit, return `Score(cost, valid=False, reason="...", violations={"name": amount})`.
- The dictionary gives the best known cost of each problem. A program that reaches it
  scores 1. The best known cost must not be zero, because scores are relative to it.
- Define the cost at the top level of the module, as here. It runs in other processes,
  so a lambda does not work.
- If people will also use the method on small, easy problems, add a few of them as
  `Suite(..., must_finish=(...))`. A program that does not end there in time is rejected.
  They do not change the score.
- Give the two sets different problems. If they are alike, the held-out score proves
  nothing.

Check the suite with a short run before you spend hours on it:

```text
orbitopt evolve run --suite mine --programs 10 -o runs/mine-check
```

Programs run in a sandbox and see only the limits, the budget and the scores. Your
cost function runs outside the sandbox, so use only code that you trust there.
