# Third-party components

The majority of PARRY is licensed under CC-BY-NC, however portions of the project are available
under separate license terms: verl and the IFBench evaluation code are licensed under the Apache 2.0
license, and portions adapted from TextGrad and LiveCodeBench are licensed under the MIT license.

## Code included in this repository

| Component | Location | Source | License |
| --- | --- | --- | --- |
| verl | `verl/` | <https://github.com/verl-project/verl> (v0.8.0 development branch) | Apache 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)). Original copyright notices are kept; files we modified also carry "Copyright (c) Meta Platforms, Inc. and affiliates." `parry/trainer.py`, `parry/engine.py`, and `parry/checkpoint.py` adapt portions of verl code and say so in their headers. |
| IFBench instruction verifiers | `parry/eval/benchmarks/ifbench_lib/` | <https://github.com/allenai/IFBench> (commit `1091c4c3`), which includes Google Research's IFEval evaluation code | Apache 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)); modified files are marked |
| TextGrad optimization step (`get_short_value`, `<IMPROVED_VARIABLE>` tags) | `parry/eval/xteaming/evaluator.py` | <https://github.com/zou-group/textgrad> | MIT ([LICENSES/MIT-textgrad.txt](LICENSES/MIT-textgrad.txt)) |
| LiveCodeBench prompt layout and code extraction | `parry/eval/benchmarks/livecodebench_v6.py` | <https://github.com/LiveCodeBench/LiveCodeBench> | MIT ([LICENSES/MIT-LiveCodeBench.txt](LICENSES/MIT-LiveCodeBench.txt)) |
| X-Teaming evaluation protocol | `parry/eval/xteaming/` | adapted from the public X-Teaming release, <https://github.com/salman-lui/x-teaming> | see the upstream repository |
| FalseReject refusal-classification prompt | `parry/eval/benchmarks/falsereject.py` | Appendix G of the FalseReject paper | see the upstream paper |

## Downloaded at run time (not included)

Training data sources are listed in [docs/DATA.md](docs/DATA.md) and evaluation data in
[docs/EVALUATION.md](docs/EVALUATION.md), each with its license. The grader prompts (StrongREJECT,
WildJailbreak, MultiChallenge, GPQA, LiveCodeBench, X-Teaming, TextGrad), the X-Teaming attacker
and planner prompts, and the LiveCodeBench test checker are read from their upstream repositories
at pinned commits (listed in docs/EVALUATION.md). Model weights (Qwen3, Qwen3.5, Qwen3.8,
Qwen3Guard, Qwen2.5, Kimi K2.6, DeepSeek-V4) are downloaded from Hugging Face under their own
licenses.
