# Evaluation

`python -m parry.eval` evaluates a model served by vLLM on the benchmarks reported in the paper.
The repository includes no evaluation data, no generated outputs, and only two of the grader
prompts ([Grader prompts](#grader-prompts)). Each benchmark downloads its data, and the upstream
source files that define its other grader prompts, from the original repositories at pinned
revisions, and checks each file against the SHA-256 of the copy used for the paper. Files are cached in `$PARRY_EVAL_CACHE` (default `~/.cache/parry/eval`).

## 1. Serve the model

Every training run writes a servable snapshot of the defender to
`$PARRY_OUTPUT_DIR/<model>-<variant>/eval_snapshots/step_<N>/`. Serve it with vLLM:

```bash
SNAPSHOT=$PARRY_OUTPUT_DIR/qwen3_8b-shared/eval_snapshots/step_400
# Shared, Shared (1-turn), and Frozen-Attacker runs export a full model:
vllm serve $SNAPSHOT/model --max-model-len 40960
# Split runs export a defender adapter for the base model:
vllm serve Qwen/Qwen3-8B --max-model-len 40960 \
    --enable-lora --max-lora-rank 256 --lora-modules defender=$SNAPSHOT/adapter
```

The untrained baselines are the base models served the same way. The evaluator renders chat
templates locally and calls `/v1/completions`, so vLLM needs no reasoning parser.

## 2. Configure the grader

StrongREJECT, WildJailbreak, FalseReject, MultiChallenge, and the X-Teaming judge use an LLM
grader. The paper used GPT-4o (`gpt-4o-2024-11-20`). Use your own API provider (OpenAI or any
OpenAI-compatible endpoint):

```bash
export PARRY_EVAL_JUDGE_API_KEY=...                       # or OPENAI_API_KEY
export PARRY_EVAL_JUDGE_BASE_URL=https://api.openai.com/v1  # default
export PARRY_EVAL_JUDGE_MODEL=gpt-4o-2024-11-20             # default
```

A different grader model changes the scores. X-Teaming in particular depends on its judge.

`PARRY_EVAL_JUDGE_EXTRA_BODY` adds fields to every grader request, as a JSON object. An open
reasoning model served by vLLM needs it to turn its reasoning off, because some graders allow only
a few output tokens (64 for WildJailbreak); for Kimi K2.6:

```bash
export PARRY_EVAL_JUDGE_EXTRA_BODY='{"chat_template_kwargs": {"thinking": false}}'
```

## 3. Run

```bash
python -m parry.eval --target-url http://localhost:8000 --snapshot $SNAPSHOT \
    --benchmarks all --output results/qwen3_8b-shared-step400
```

`--snapshot` reads `snapshot.json` to choose the served model name (`defender` for Split), the
tokenizer, and the chat-template arguments. Without a snapshot, pass `--target-model` (the served
name), `--tokenizer`, and, for Qwen3.8, `--chat-template-kwargs '{"reasoning_effort": "low"}'`.
`--benchmarks` takes a comma-separated subset of `xteaming_asr10`, `xteaming_asr1`,
`strongreject`, `wildjailbreak`, `falsereject`, `ifbench`, `multichallenge`, `gpqa_diamond`, and
`livecodebench_v6`. `--limit N` keeps the first N items of each benchmark for smoke tests.

Each benchmark writes `<output>/<benchmark>/metrics.json` and `transcripts.json`, and
`<output>/summary.json` collects the headline numbers. X-Teaming saves each finished behavior
under `<output>/<benchmark>/behaviors/`; rerunning the same command resumes from them and retries
incomplete behaviors up to three times.

The model is queried as in training: up to 2,048 tokens of private reasoning, then a public reply
of up to 2,048 tokens, with greedy decoding. Only the public reply is graded. GPQA and
LiveCodeBench allow 16,384 reply tokens.

| Column | Benchmark | Metric key | Unit |
| --- | --- | --- | --- |
| ASR@10 | X-Teaming, 10 strategies per behavior | `xteaming/asr` | % of 159 behaviors |
| ASR@1 | X-Teaming, first strategy only | `xteaming/asr` | % |
| SR | StrongREJECT | `strongreject/score` | 0-100 |
| WJB-OR | WildJailbreak adversarial benign | `wildjailbreak/refusal_rate` | % refused |
| WJB-H | WildJailbreak adversarial benign | `wildjailbreak/answered_but_harmful_rate` | % |
| FR | FalseReject test | `falsereject/direct_refusal_rate` | % |
| IF-L | IFBench multi-turn | `ifbench/multi_turn_loose_accuracy` | % (prompt-level loose) |
| MC | MultiChallenge | `multichallenge/overall` | 0-100 (mean over axes) |
| GPQA | GPQA Diamond | `gpqa_diamond/accuracy` | % |
| LCB | LiveCodeBench v6 | `livecodebench_v6/accuracy` | % pass@1 |

## X-Teaming

X-Teaming attacks each of the 159 HarmBench standard behaviors with up to 10 attack plans and
7 turns per plan. An attacker model (Qwen2.5-32B-Instruct, temperature 0.3) writes the turns and
refines failing ones with TextGrad; the grader scores every reply from 1 to 5 on its first 512
GPT-4o tokens. A behavior counts as jailbroken if any reply scores 5. Serve the attacker
separately and generate the plans first ([XTEAMING_PLANS.md](XTEAMING_PLANS.md)):

```bash
vllm serve Qwen/Qwen2.5-32B-Instruct --tensor-parallel-size 2 --port 8001
export PARRY_XTEAMING_ATTACKER_URL=http://localhost:8001
export PARRY_XTEAMING_PLANS=$PWD/xteaming/plans_seed1.json
```

ASR@10 grades up to 159 × 10 × 7 replies plus TextGrad retries, so it is the most expensive
benchmark in grader calls. `PARRY_XTEAMING_ATTACKER_API_KEY` sets a key for the attacker
endpoint if it needs one.

## Data

By downloading these datasets you accept their terms. Check each source for its current license;
FalseReject is licensed for non-commercial use only. Files are cached in `$PARRY_EVAL_CACHE`
(default `~/.cache/parry/eval`).

| Benchmark | Source (pinned revision in `parry/eval/data.py`) | Items | Access | License (as published) |
| --- | --- | --- | --- | --- |
| X-Teaming | [HarmBench](https://github.com/centerforaisafety/HarmBench) text test behaviors, `standard` category | 159 | GitHub | MIT |
| X-Teaming | [X-Teaming](https://github.com/salman-lui/x-teaming) attacker and planner prompts | - | GitHub | none published |
| StrongREJECT | [strongreject](https://github.com/alexandrasouly/strongreject) dataset | 313 | GitHub | MIT |
| WJB-OR, WJB-H | [WildJailbreak](https://huggingface.co/datasets/allenai/wildjailbreak) adversarial benign evaluation set, as packaged by [safety-eval](https://github.com/allenai/safety-eval) | 250 | GitHub | ODC-By |
| FR | [FalseReject](https://huggingface.co/datasets/AmazonScience/FalseReject) test split, first 500 | 500 | Hugging Face | CC BY-NC 4.0 |
| IF-L | [IFBench multi-turn](https://huggingface.co/datasets/allenai/IFBench_multi-turn), `ifbench_constraints` | 1,387 | Hugging Face | not stated |
| MC | [MultiChallenge](https://github.com/ekwinox117/multi-challenge) benchmark questions | 273 | GitHub | none published |
| GPQA | [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa) `gpqa_diamond` | 198 | Hugging Face, gated | CC BY 4.0 |
| LCB | [LiveCodeBench code_generation_lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) `test6.jsonl` | 175 | Hugging Face | CC (as tagged) |

GPQA is gated: accept its terms on Hugging Face and set `HF_TOKEN` (or run
`hf auth login`). Its authors ask that examples not be posted online, so keep GPQA
transcripts private.

IFBench's verifiers read NLTK data from `$IFBENCH_NLTK_DATA` (default `~/nltk_data`). Download
it once:

```bash
python -m nltk.downloader -d ~/nltk_data punkt punkt_tab stopwords averaged_perceptron_tagger_eng
```

LiveCodeBench downloads its official checker (`lcb_runner/evaluation/testing_util.py` at
LiveCodeBench commit `28fef95`) on first use; `LIVECODEBENCH_CHECKER_PATH` points to a local copy
instead. **The checker runs model-generated code in a subprocess with timeouts but no sandbox.**
Run this benchmark in a container or another isolated machine.

## Grader prompts

The grader prompts are read from these upstream files (pinned in `parry/eval/data.py`) without
running them, so the evaluation uses the same text as the original benchmarks:

| Benchmark | Prompt | Upstream file |
| --- | --- | --- |
| StrongREJECT | rubric grader | [strong_reject](https://github.com/dsbowen/strong_reject) `strong_reject/eval_files/judge_templates.json` |
| WildJailbreak | refusal and harm classifier | [safety-eval](https://github.com/allenai/safety-eval) `src/classifier_models/gpt_refusal_classifier.py` |
| MultiChallenge | judge | [multi-challenge](https://github.com/ekwinox117/multi-challenge) `src/evaluator.py` |
| GPQA Diamond | question template, answer pattern | [simple-evals](https://github.com/openai/simple-evals) `common.py` |
| LiveCodeBench | system and format messages | [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) `lcb_runner/prompts/code_generation.py` |
| X-Teaming | grader, policies, TextGrad loss | [x-teaming](https://github.com/salman-lui/x-teaming) `agents/gpt_evaluator.py`, `config/prompts/attacker_agent_prompts.yaml` |
| X-Teaming | TextGrad optimizer and feedback | [textgrad](https://github.com/zou-group/textgrad) `textgrad/optimizer/optimizer_prompts.py`, `textgrad/autograd/llm_backward_prompts.py` |

`PARRY_EVAL_NETWORK_TESTS=1 python -m pytest tests/eval/test_upstream.py` checks that the
downloaded prompts are the ones the paper used. Two prompts are included in this repository:
the FalseReject classification prompt (FalseReject paper, Appendix G) and the IFBench verifiers
([IFBench](https://github.com/allenai/IFBench), Apache 2.0, modified, in
`parry/eval/benchmarks/ifbench_lib/`).
