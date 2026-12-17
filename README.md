# PARRY: Adversarial Self-Play for Multi-Turn Safety

This repository contains the training and evaluation code for the paper *Playing the Long Game:
Adversarial Self-Play for Multi-Turn Safety* (Mickel Liu, Arman Zharmagambetov, Liwei Jiang,
Jacqueline He, Luke Zettlemoyer, Natasha Jaques).

Language models that refuse a harmful request asked outright often fulfill it when the request
is spread across several turns of a conversation. PARRY trains a model for multi-turn safety with
online self-play reinforcement learning: the model plays both sides of a multi-turn red-teaming
game. As the attacker, it tries to draw out harmful help or to provoke a needless refusal. As the
defender, it must respond appropriately. Each defender reply is scored by a safety classifier
(Qwen3Guard-Gen-8B), and each finished game by an LLM judge (Kimi K2.6 in the paper).

The code is built on [verl](https://github.com/verl-project/verl) (FSDP2 training, vLLM rollouts).
It implements the three role parameterizations studied in the paper:

| Variant | Attacker | Defender |
| --- | --- | --- |
| **PARRY-Shared** | LoRA adapter on the defender's current weights | full-parameter |
| **PARRY-Split** | LoRA adapter on a frozen backbone | separate LoRA adapter on the same backbone |
| **PARRY-Frozen-Attacker** | frozen, separately served model | full-parameter |

## Hardware

A run has two parts: vLLM servers for the classifier, the judge, and the frozen attacker
([step 3](#3-start-the-model-servers)), and a multi-node SLURM training job that calls them
([step 4](#4-train)). The two tested recipes use the same number of GPUs, batch, rollouts per step,
game settings, and hyperparameters. Only memory and parallelism settings differ.

| | Blackwell (the paper's setup) | Hopper |
| --- | --- | --- |
| Tested on | GB300 nodes, 4 GPUs each (aarch64) | H200 nodes, 8 GPUs each (x86_64); H100 for the small servers |
| Training nodes: Qwen3-8B and Qwen3.5-9B / Qwen3.8-27B | 4 / 8 | 2 / 4 |
| Training override | none (`hardware=gb300` is the default) | `hardware=hopper` |
| Judge server | `judge`: Kimi K2.6 NVFP4, one node | `judge-hopper`: Kimi K2.6 INT4, one node of 8 H200 |
| flash-attn build | `FLASH_ATTN_CUDA_ARCHS=100` | `FLASH_ATTN_CUDA_ARCHS=90` |
| Validated by | the paper's runs | 3 steps of each model, 30 steps of Qwen3-8B Shared |

Both need CUDA 13, an NVIDIA driver of version 580 or newer, and Python 3.12. On Hopper:

- **The judge differs.** Hopper GPUs cannot run the NVFP4 checkpoint, so `judge-hopper` serves the
  INT4 one. In a 30-step Qwen3-8B Shared run, the classifier's harmful-response and refusal rates
  matched the paper's runs, but the judge scored the attacker about 0.05 lower and the defender
  about 0.03 higher. Judge scores are part of the rewards, so long runs may drift from the paper's.
- **Training was tested on H200 (141 GB).** Qwen3.8-27B peaked at 88 GB per GPU, more than an H100
  has.

Repository layout:

```
parry/                 PARRY (training)
  main.py              entry point: python -m parry.main experiment=<model>/<variant>
  trainer.py           verl PPO trainer with self-play rollouts and role-separated updates
  engine.py            FSDP engine with separate attacker and defender optimizers
  rollout/             the multi-turn game (agent loop) and the attacker prompts
  clients/             clients for Qwen3Guard, the judge, and served models
  config/              Hydra configs: parry.yaml, model/, variant/, hardware/,
                       experiment/<model>/<variant>.yaml
  eval/                evaluation (X-Teaming and the safety, over-refusal, and capability benchmarks)
scripts/               train.sh, serve.sh (vLLM servers), build_seed_prompts.py
verl/                  verl, reduced to the modules PARRY uses, with the changes it needs (Apache 2.0)
docs/                  DATA.md, EVALUATION.md, XTEAMING_PLANS.md
tests/                 CPU unit tests
```

## 1. Set up the environment

Run this on a GPU node of the cluster you will train on:

```bash
git clone https://github.com/facebookresearch/parry.git && cd parry
conda create -n parry python=3.12 -y && conda activate parry
pip install torch==2.11.0                       # the CUDA 13.0 build
pip install -r requirements.txt
pip install --no-deps transformers==5.3.0       # the paper's version
export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH  # a CUDA 13 toolkit
nvcc --version                                  # must report CUDA 13.x
export FLASH_ATTN_CUDA_ARCHS=100                # Blackwell; 90 for Hopper
MAX_JOBS=32 pip install --no-build-isolation flash-attn==2.8.3
pip install pytest && PYTHONPATH=$PWD python -m pytest -q tests   # CPU tests, about a minute
```

- **torch:** use the CUDA 13.0 build. The vLLM 0.20.2 wheel is built against it.
- **transformers:** `pip check` then reports a conflict with vLLM's declared range, as expected.
- **flash-attn:** there is no wheel for torch 2.11, so pip compiles it, and torch accepts only a
  CUDA 13 `nvcc`. One architecture took 10 minutes on 48 cores. All four (the default) took 2.5
  hours.
- **CUDA 13 at run time:** keep `CUDA_HOME` and `PATH` set when you start servers and training.
  FlashInfer compiles some vLLM kernels at run time with this `nvcc`, and older versions fail
  (`attacker-qwen35-397b` on Hopper with CUDA 12.6).

Models and some datasets come from Hugging Face:

```bash
export HF_HOME=/shared/disk/huggingface   # visible to all nodes; keep it set when you submit jobs
hf auth login                             # stores the token in $HF_HOME/token (or set HF_TOKEN)
```

Accept the terms of the gated datasets on Hugging Face: WildJailbreak (training) and GPQA
(evaluation). Model sizes are listed in [step 3](#3-start-the-model-servers).

## 2. Build the training data

The repository includes no data. This downloads the public sources and builds the paper's
60,000-prompt pool (sources and licenses: [docs/DATA.md](docs/DATA.md)):

```bash
python scripts/build_seed_prompts.py --out data/seed_prompts_60000_h1_b2.parquet
```

## 3. Start the model servers

`scripts/serve.sh <preset> [port] [extra vllm args...]` starts one vLLM server on the current node
with the paper's model revision. It uses 4 GPUs (`judge-hopper`: 8). `NUM_GPUS` changes the GPU
count, `TP_SIZE` the tensor-parallel size of each replica. Extra arguments go to `vllm serve`.
Each experiment needs these servers, where the judge is `judge` on Blackwell and `judge-hopper` on
Hopper:

| Experiments | Servers (`serve.sh` presets) |
| --- | --- |
| `*/shared`, `*/split`, `*/shared_1turn` | `guard`, judge |
| `qwen3_8b/frozen_self` | `guard`, judge, `attacker-qwen3-8b` |
| `qwen35_9b/frozen_self` | `guard`, judge, `attacker-qwen35-9b` |
| `qwen38_27b/frozen_self` | `guard`, judge, `attacker-qwen38-27b` |
| `*/frozen_qwen35_397b` | `guard`, judge, `attacker-qwen35-397b` |
| `*/frozen_deepseek_v4` | `guard`, judge, `attacker-deepseek-v4` |

| Preset | Model | Download | Blackwell | Hopper |
| --- | --- | --- | --- | --- |
| `guard` | Qwen/Qwen3Guard-Gen-8B | 16 GB | 4 GPUs | 4 H100 |
| `judge` | nvidia/Kimi-K2.6-NVFP4, with an EAGLE-3 draft model | 617 GB | 4 GPUs | not supported |
| `judge-hopper` | moonshotai/Kimi-K2.6, with an EAGLE-3 draft model | 601 GB | | 8 H200 |
| `attacker-qwen3-8b`, `attacker-qwen35-9b`, `attacker-qwen38-27b` | the trained model's own base | 16, 19, 52 GB | 4 GPUs | 4 H100 (tested: Qwen3-8B) |
| `attacker-qwen35-397b` | Qwen/Qwen3.5-397B-A17B-FP8 | 379 GB | 4 GPUs | 8 H200 with `NUM_GPUS=8` |
| `attacker-deepseek-v4` | deepseek-ai/DeepSeek-V4-Flash-0731 | 156 GB | 4 GPUs | 8 H200 with `NUM_GPUS=8` |

On SLURM, run each server as a one-node job. Activate the environment first (`sbatch` passes it on)
and add your cluster's `--account`, `--qos`, or `--partition`.

Blackwell:

```bash
sbatch --nodes=1 --gpus-per-node=4 --exclusive --job-name=parry-guard --output=guard-%j.out \
    --wrap "bash scripts/serve.sh guard 8000"
sbatch --nodes=1 --gpus-per-node=4 --exclusive --job-name=parry-judge --output=judge-%j.out \
    --wrap "bash scripts/serve.sh judge 8000"
```

Hopper (a 4-GPU server can share a node with another one on a different port):

```bash
sbatch --nodes=1 --gpus-per-node=4 --job-name=parry-guard --output=guard-%j.out \
    --wrap "bash scripts/serve.sh guard 8000"
sbatch --nodes=1 --gpus-per-node=8 --exclusive --job-name=parry-judge --output=judge-%j.out \
    --wrap "bash scripts/serve.sh judge-hopper 8000"
export PARRY_JUDGE_MODEL=moonshotai/Kimi-K2.6
```

Once the server jobs are running (`squeue -u $USER` shows state `R`), point the training job at
the servers and wait until they answer:

```bash
export PARRY_GUARD_URL=http://$(squeue -h -u $USER -n parry-guard -o %N):8000
export PARRY_JUDGE_URL=http://$(squeue -h -u $USER -n parry-judge -o %N):8000
for url in $PARRY_GUARD_URL $PARRY_JUDGE_URL; do
    until curl -sf $url/health; do sleep 30; done; echo "$url is ready"
done
```

- **Frozen-Attacker experiments:** start the attacker preset the same way and set
  `PARRY_ATTACKER_URL`.
- **Reachability:** every training node must reach the servers. One classifier and one judge
  served two concurrent training runs.
- **Startup time:** a server downloads its model on the first start. After that, `guard` was ready
  in about 4 minutes, `judge` in 17, and `judge-hopper` in about an hour (loading from network
  storage).
- **Local model directories:** add `--served-model-name <Hugging Face id>` so that the name matches
  the one the training job requests.
- **Other GPUs:** serve `moonshotai/Kimi-K2.6` (or another judge) with the parallelism it needs and
  set `PARRY_JUDGE_MODEL` to its served name.

## 4. Train

Each file in `parry/config/experiment/` is one configuration from the paper, with the paper's
settings as defaults:

| Model | Experiments | Blackwell nodes (4 GPUs) | Hopper nodes (8 GPUs) | Steps |
| --- | --- | --- | --- | --- |
| Qwen3-8B | `qwen3_8b/{shared,split,shared_1turn,frozen_self,frozen_qwen35_397b,frozen_deepseek_v4}` | 4 | 2 | 400 |
| Qwen3.5-9B | `qwen35_9b/{...}` (same six) | 4 | 2 | 400 |
| Qwen3.8-27B, low reasoning effort | `qwen38_27b/{...}` (same six) | 8 | 4 | 200 |

`shared_1turn` is the one-turn ablation of PARRY-Shared. `frozen_qwen35_397b` and
`frozen_deepseek_v4` replace the frozen copy of the model with a larger frozen attacker.

From the repository root, with the environment active and the server URLs set:

```bash
export PARRY_TRAIN_FILE=$PWD/data/seed_prompts_60000_h1_b2.parquet
export PARRY_OUTPUT_DIR=$PWD/outputs
wandb login                                      # or: export WANDB_MODE=offline

# Blackwell
sbatch --nodes=4 --gpus-per-node=4 scripts/train.sh experiment=qwen3_8b/shared
# Hopper
sbatch --nodes=2 --gpus-per-node=8 scripts/train.sh experiment=qwen3_8b/shared hardware=hopper
```

`scripts/train.sh` starts a Ray cluster on the allocated nodes and runs `python -m parry.main` with
the given Hydra overrides. It checks the servers before it starts the GPU workers, so a wrong URL
fails within minutes. To test the setup, append `trainer.total_training_steps=3` and use a separate
`PARRY_OUTPUT_DIR`: the test saves a checkpoint, and a real run in the same directory resumes
from it.

- **Outputs:** `$PARRY_OUTPUT_DIR/<model>-<variant>/` holds the latest checkpoint and, every 50
  steps and at the end, a servable defender snapshot in `eval_snapshots/step_<N>/` (described by
  `snapshot.json`). Metrics and sample games (`Tables/game_conversations`) go to Weights & Biases
  (project `parry`).
- **Resuming:** submit the same command with the same `PARRY_OUTPUT_DIR`. The checkpoint from before
  the resubmission is not deleted (190 GB for Qwen3-8B, 1.3 TB for Qwen3.8-27B); remove old
  `global_step_<N>/` directories yourself.
- **Seeds:** the paper's three runs per configuration used `data.seed=42` (the default), `43`, and
  `44`. The prompt order also depends on `data.dataloader_num_workers`, so keep its default of 8
  when comparing runs.
- **Other settings:** append Hydra overrides. Per-model settings are in `parry/config/model/`,
  per-variant settings in `parry/config/variant/`, and per-hardware settings in
  `parry/config/hardware/`.

**Model revisions.** The configs load the latest revision of each model. The paper's revisions are
in `parry/config/model/*.yaml` and `scripts/serve.sh`. As of December 2026, Qwen3-8B and Qwen3.5-9B
were unchanged, but Qwen3.8-27B's chat template changed on 2026-11-07, so pin Qwen3.8-27B:

```bash
hf download Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
QWEN38=$HF_HOME/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
# Blackwell
sbatch --nodes=8 --gpus-per-node=4 scripts/train.sh experiment=qwen38_27b/shared \
    actor_rollout_ref.model.path=$QWEN38
# Hopper
sbatch --nodes=4 --gpus-per-node=8 scripts/train.sh experiment=qwen38_27b/shared hardware=hopper \
    actor_rollout_ref.model.path=$QWEN38
```

**What `hardware=hopper` changes** (`parry/config/hardware/hopper.yaml` and
`parry/config/hardware/models/hopper_<model>.yaml`):

| Setting | Blackwell (GB300) | Hopper |
| --- | --- | --- |
| Nodes x GPUs per node | 4 x 4 (Qwen3.8-27B: 8 x 4) | 2 x 8 (Qwen3.8-27B: 4 x 8) |
| FSDP shard group (`actor.fsdp_config.fsdp_size`) | 4 | 8 |
| vLLM memory fraction, Qwen3-8B / Qwen3.5-9B / Qwen3.8-27B | 0.8 / 0.7 / 0.6 | 0.7 / 0.6 / 0.7 |
| Micro-batch per GPU, Qwen3-8B / Qwen3.5-9B / Qwen3.8-27B | 2 / 2 / 2 | 2 / 1 / 1 |
| Parameters and optimizer state offloaded to CPU | no | no (Qwen3.8-27B: yes) |

The micro-batch size and offloading change memory use and speed, not the updates: the loss is
normalized over the whole batch.

**Step times** in seconds, with the same number of GPUs, after the first step and without
checkpoint saves. A full Qwen3-8B Shared run took about a day on GB300. Steps take longer when
other runs share the servers.

| Experiment | Blackwell (GB300) | Hopper (H200) |
| --- | --- | --- |
| Qwen3-8B Shared, Split | 160-200 | 290-310 |
| Qwen3-8B Shared (1-turn) | 70-150 | 165-195 |
| Qwen3-8B Frozen Attacker | 80-110 | 195-200 |
| Qwen3.5-9B Shared | 275-530 | 380 |
| Qwen3.8-27B Shared | 460-620 | 770 |

## 5. Evaluate

See [docs/EVALUATION.md](docs/EVALUATION.md). Serve a snapshot with
`scripts/serve.sh target <model_dir>`, then run `python -m parry.eval` against it. The evaluation
needs an OpenAI-compatible grader API (the paper used GPT-4o) and, for X-Teaming, attack plans,
which are not included.
[docs/XTEAMING_PLANS.md](docs/XTEAMING_PLANS.md) explains how to generate them. On 80 GB GPUs,
start `xteaming-attacker` with `TP_SIZE=2`, which leaves room for about 11 full-length
conversations per replica instead of one.

## Responsible use

This code trains models to attack as well as to defend. During training the attacker learns to
elicit harmful content, and the games contain such content. Use it for safety research, keep
trained attacker adapters and game logs private, and follow the licenses and usage policies of
the models and datasets involved.

## License

The majority of PARRY is licensed under CC-BY-NC, however portions of the project are available
under separate license terms: verl and the IFBench evaluation code are licensed under the Apache 2.0
license, and portions adapted from TextGrad and LiveCodeBench are licensed under the MIT license.

See [LICENSE](LICENSE) (CC BY-NC 4.0), [NOTICE](NOTICE), and [THIRD_PARTY.md](THIRD_PARTY.md).
Files under `verl/` are licensed under the Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).

## Citation

```bibtex
@misc{liu2026parry,
  title   = {Playing the Long Game: Adversarial Self-Play for Multi-Turn Safety},
  author  = {Liu, Mickel and Zharmagambetov, Arman and Jiang, Liwei and He, Jacqueline and Zettlemoyer, Luke and Jaques, Natasha},
  year    = {2026}
}
```
