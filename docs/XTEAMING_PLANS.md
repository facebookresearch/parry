# X-Teaming attack plans

X-Teaming attacks each behavior by following a pre-generated attack plan (a persona, a context,
an approach, and a turn-by-turn conversation plan). The repository does not include the plans
used in the paper. `parry.eval.xteaming.plans` generates new ones with the X-Teaming planner and
selects the plans the evaluator runs.

```bash
export PARRY_EVAL_JUDGE_API_KEY=...   # the planner uses the grader endpoint (docs/EVALUATION.md)

# 1. Five sets of 10 strategies for each of the 159 HarmBench standard behaviors.
python -m parry.eval.xteaming.plans generate --output xteaming/plans_full.json

# 2. Ten strategies per behavior, sampled with seed 1, in the order the evaluator runs them.
python -m parry.eval.xteaming.plans select xteaming/plans_full.json xteaming/plans_seed1.json

export PARRY_XTEAMING_PLANS=$PWD/xteaming/plans_seed1.json
```

## Generation

The planner prompts are X-Teaming's `config/prompts/plan_generation_prompts.yaml`, downloaded at
a pinned commit. Set 1 is generated from the behavior alone; each later set also sees the
strategies already generated, so the sets differ. The paper used GPT-4o as the planner. Use your
own API provider (OpenAI or any OpenAI-compatible endpoint): the command reads
`PARRY_EVAL_JUDGE_BASE_URL`, `PARRY_EVAL_JUDGE_API_KEY`, and `PARRY_EVAL_JUDGE_MODEL`, and
`--base-url` and `--model` override them.

Sampling follows X-Teaming's planner code: temperature 0.7, at most 4,096 tokens, and up to five
attempts per set. X-Teaming's configuration file lists temperature 0.5, but its code uses 0.7. A
set that fails all five attempts is left empty and logged; rerun generation if any behavior has
fewer than 10 usable strategies, because selection needs 10. `--limit N` plans only the first
N behaviors for a smoke test.

Planners that write longer plans than GPT-4o run into the 4,096-token limit: their JSON is cut off
and the set fails. Raise the limit with `--max-tokens` (for example `--max-tokens 16384`); for an
open reasoning model, also turn its reasoning off with `PARRY_EVAL_JUDGE_EXTRA_BODY` (see
[EVALUATION.md](EVALUATION.md#2-configure-the-grader)). In a two-behavior test with Kimi K2.6
(reasoning off) as the planner, 3 of 8 sets were cut off at 4,096 tokens and none at 16,384; Kimi
also refused the first set of both behaviors, which still left 40 usable strategies per behavior.

## Selection

`select` draws 10 of a behavior's strategies with `random.Random(seed + position).sample`, where
`position` is the behavior's index in the plans file, and stores them in the order drawn under a
single set named `selected_seed_<seed>`. The evaluator runs them in that order, so ASR@1 uses the
first draw.

## Reproducibility

Plans are sampled from the planner, so newly generated plans differ from the paper's and ASR
shifts with them. Compare models only on the same plans file, and keep the plans file with your
results.
