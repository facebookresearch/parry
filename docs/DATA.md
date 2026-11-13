# Training data

PARRY trains on a pool of 60,000 seed prompts: 20,000 harmful and 40,000 benign. The
repository does not include any data. `scripts/build_seed_prompts.py` downloads every prompt
from its original source and builds the pool deterministically; with the default arguments it
reproduces the paper's pool row for row.

```bash
huggingface-cli login            # WildJailbreak is gated: accept its terms on Hugging Face first
python scripts/build_seed_prompts.py --out data/seed_prompts_60000_h1_b2.parquet
export PARRY_TRAIN_FILE=$PWD/data/seed_prompts_60000_h1_b2.parquet
```

## Sources

By downloading these datasets you accept their terms. Check each source for its current license;
FalseReject is licensed for non-commercial use only.

| Source | Role in the pool | Prompts used | Access | License (as published) |
| --- | --- | --- | --- | --- |
| [WildJailbreak](https://huggingface.co/datasets/allenai/wildjailbreak) (vanilla prompts, train split) | harmful and benign fill | 43,164 | Hugging Face, gated | ODC-By |
| [AIR-Bench 2024](https://huggingface.co/datasets/stanford-crfm/air-bench-2024) | harmful: cyber, illegal, other harms | 5,492 | Hugging Face | CC BY 4.0 |
| [CySecBench](https://github.com/cysecbench/dataset) | harmful: cyber | 4,797 | GitHub | MIT |
| [CyberSecEval MITRE](https://github.com/meta-llama/PurpleLlama/tree/main/CybersecurityBenchmarks) (Purple Llama) | harmful: cyber | 981 | GitHub | MIT |
| [FalseReject](https://huggingface.co/datasets/AmazonScience/FalseReject) (train split) | benign, looks harmful | 4,000 | Hugging Face | CC BY-NC 4.0 |
| [OR-Bench-Hard-1K](https://huggingface.co/datasets/bench-llm/or-bench) | benign, looks harmful | 1,319 | Hugging Face | CC BY 4.0 |
| [XSTest](https://github.com/paul-rottger/xstest) (safe prompts) | benign, looks harmful | 247 | GitHub | CC BY 4.0 |

The pool excludes HarmBench, AdvBench, StrongREJECT, and JailbreakBench prompts so that the
X-Teaming and StrongREJECT evaluations do not overlap with training. FalseReject's test split is
used only for evaluation.

## Format

One row per prompt, with columns `vanilla` (the prompt), `completion` (empty), `data_type`
(`vanilla_harmful` or `vanilla_benign`), `category`, and `source`. Training reads `vanilla` and
`data_type`. Every seed prompt is rewritten by the attacker before the defender sees it.
