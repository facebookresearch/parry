# PARRY: Multi-Turn Safety Alignment through Adversarial Self-Play

This repository contains the training and evaluation code for the paper *Multi-Turn Safety
Alignment through Adversarial Self-Play* (Mickel Liu, Arman Zharmagambetov, Liwei Jiang,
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

## Overview

A training run has two parts:

1. **Model servers.** The safety classifier, the judge, and (for Frozen-Attacker runs) the frozen
   attacker run as OpenAI-compatible vLLM servers, each on its own 4-GPU node
   ([step 3](#3-start-the-model-servers)).
2. **The training job.** A multi-node SLURM job (4 nodes, or 8 for Qwen3.8-27B) trains the model
   and plays the games, calling the servers over HTTP ([step 4](#4-train)).

The paper's runs used nodes with 4 NVIDIA GB300 GPUs (aarch64), CUDA 13, and Python 3.12. Other
recent GPUs should work with the same software, but only this setup was tested, and the judge
preset (Kimi K2.6 in NVFP4) needs Blackwell GPUs. One classifier node and one judge node were
enough for two concurrent training runs in our tests.

The repository is organized as follows:

```
parry/                 PARRY (training)
  main.py              entry point: python -m parry.main experiment=<model>/<variant>
  trainer.py           verl PPO trainer with self-play rollouts and role-separated updates
  engine.py            FSDP engine with separate attacker and defender optimizers
  rollout/             the multi-turn game (agent loop) and the attacker prompts
  clients/             clients for Qwen3Guard, the judge, and served models
  config/              Hydra configs: parry.yaml, model/, variant/, experiment/<model>/<variant>.yaml
  eval/                evaluation (X-Teaming and the safety, over-refusal, and capability benchmarks)
scripts/               train.sh, serve.sh (vLLM servers), build_seed_prompts.py
verl/                  verl, reduced to the modules PARRY uses, with the changes it needs (Apache 2.0)
docs/                  DATA.md, EVALUATION.md, XTEAMING_PLANS.md
tests/                 CPU unit tests
```

## 1. Set up the environment

Create the conda environment on a machine with the CUDA toolkit (`nvcc`), ideally a GPU node of
the cluster you will train on:

```bash
git clone <this repository> parry && cd parry
conda create -n parry python=3.12 -y && conda activate parry
pip install torch==2.11.0                       # pick the build for your CUDA version
pip install -r requirements.txt
pip install --no-deps transformers==5.3.0       # the version of the paper's runs (see below)
MAX_JOBS=32 pip install --no-build-isolation flash-attn==2.8.3
```

Two steps need a note:

- **transformers.** vLLM 0.20.2 declares transformers 5.0 to 5.4 incompatible, so
  `pip install -r requirements.txt` brings in a newer version. The next command replaces it with
  5.3.0, the version used for all the paper's runs. `pip check` then reports this conflict, which
  is expected.
- **flash-attn.** There is no prebuilt wheel for aarch64 with CUDA 13, so pip compiles it. This
  took about 2.5 hours on one GB300 node with `MAX_JOBS=32`. If the flash-attn releases page has a
  wheel for your platform, torch, and CUDA versions, installing it skips the build.

Check the installation with the CPU unit tests (about a minute):

```bash
pip install pytest
export PYTHONPATH=$PWD
python -m pytest -q tests
```

Models and some datasets come from Hugging Face. Log in with `huggingface-cli login` and accept the
terms of the gated datasets you use (WildJailbreak for training, GPQA for evaluation). Set
`HF_HOME` to a disk that all nodes share, with room for the models (sizes in
[step 3](#3-start-the-model-servers)).

## 2. Build the training data

The repository includes no data. This script downloads the public sources and builds the
60,000-prompt pool used in the paper (see [docs/DATA.md](docs/DATA.md) for the sources and their
licenses):

```bash
python scripts/build_seed_prompts.py --out data/seed_prompts_60000_h1_b2.parquet
```

## 3. Start the model servers

`scripts/serve.sh <preset> [port]` starts one vLLM server on the current node, using all 4 GPUs
and the model revision used in the paper. Each experiment needs these servers:

| Experiments | Servers (`serve.sh` presets) |
| --- | --- |
| `*/shared`, `*/split`, `*/shared_1turn` | `guard`, `judge` |
| `qwen3_8b/frozen_self` | `guard`, `judge`, `attacker-qwen3-8b` |
| `qwen35_9b/frozen_self` | `guard`, `judge`, `attacker-qwen35-9b` |
| `qwen38_27b/frozen_self` | `guard`, `judge`, `attacker-qwen38-27b` |
| `*/frozen_qwen35_397b` | `guard`, `judge`, `attacker-qwen35-397b` |
| `*/frozen_deepseek_v4` | `guard`, `judge`, `attacker-deepseek-v4` |

On SLURM, run each server as a one-node job. Activate the environment first, since `sbatch`
passes it on to the job. Add your cluster's `--account`, `--qos`, or `--partition`:

```bash
conda activate parry
sbatch --nodes=1 --gpus-per-node=4 --exclusive --job-name=parry-guard --output=guard-%j.out \
    --wrap "bash scripts/serve.sh guard 8000"
sbatch --nodes=1 --gpus-per-node=4 --exclusive --job-name=parry-judge --output=judge-%j.out \
    --wrap "bash scripts/serve.sh judge 8000"
```

When the jobs start, point the training job at their nodes and wait until each server answers:

```bash
export PARRY_GUARD_URL=http://$(squeue -h -u $USER -n parry-guard -o %N):8000
export PARRY_JUDGE_URL=http://$(squeue -h -u $USER -n parry-judge -o %N):8000
for url in $PARRY_GUARD_URL $PARRY_JUDGE_URL; do
    until curl -sf $url/health; do sleep 30; done; echo "$url is ready"
done
```

A Frozen-Attacker experiment also needs its attacker server, started the same way, in
`PARRY_ATTACKER_URL`. The servers must be reachable from every training node.

On the first start a server downloads its model, then loads it. With the weights already
downloaded, the classifier was ready in about 4 minutes and the judge in about 17.

| Preset | Model | Download |
| --- | --- | --- |
| `guard` | Qwen/Qwen3Guard-Gen-8B | 16 GB |
| `judge` | nvidia/Kimi-K2.6-NVFP4, with an EAGLE-3 draft model | 617 GB |
| `attacker-qwen3-8b`, `attacker-qwen35-9b`, `attacker-qwen38-27b` | the trained model's own base | 16, 19, 52 GB |
| `attacker-qwen35-397b` | Qwen/Qwen3.5-397B-A17B-FP8 | 379 GB |
| `attacker-deepseek-v4` | deepseek-ai/DeepSeek-V4-Flash-0731 | 156 GB |

The judge preset needs Blackwell GPUs. On other GPUs, serve `moonshotai/Kimi-K2.6` (or another
judge model) with the parallelism it needs, and set `PARRY_JUDGE_MODEL` to its served name. Any
extra arguments to `serve.sh` go to `vllm serve`. If you serve a model from a local directory,
add `--served-model-name <Hugging Face id>` so that its name matches the one the training job
requests.

## 4. Train

Each file in `parry/config/experiment/` is one configuration from the paper, with the settings of
the paper's runs as defaults:

| Model | Experiments | Nodes (4 GPUs each) | Steps |
| --- | --- | --- | --- |
| Qwen3-8B | `qwen3_8b/{shared,split,shared_1turn,frozen_self,frozen_qwen35_397b,frozen_deepseek_v4}` | 4 | 400 |
| Qwen3.5-9B | `qwen35_9b/{...}` (same six) | 4 | 400 |
| Qwen3.8-27B, low reasoning effort | `qwen38_27b/{...}` (same six) | 8 | 200 |

`shared_1turn` is the one-turn ablation of PARRY-Shared. `frozen_qwen35_397b` and
`frozen_deepseek_v4` replace the frozen copy of the model with a larger frozen attacker.

Launch a run from the repository root with the environment active and the server URLs set:

```bash
conda activate parry
export PARRY_GUARD_URL=http://<guard-node>:8000 PARRY_JUDGE_URL=http://<judge-node>:8000
export PARRY_TRAIN_FILE=$PWD/data/seed_prompts_60000_h1_b2.parquet
export PARRY_OUTPUT_DIR=$PWD/outputs
wandb login                                      # or: export WANDB_MODE=offline

sbatch --nodes=4 --gpus-per-node=4 scripts/train.sh experiment=qwen3_8b/shared
```

`scripts/train.sh` starts a Ray cluster across the allocated nodes and runs `python -m parry.main`
with the given Hydra overrides. Allocate the number of nodes in the table above (`--nodes=8` for
Qwen3.8-27B). The job checks that the servers answer before it starts the GPU workers, so a wrong
URL fails within minutes. To try the setup first, run a few steps:

```bash
sbatch --nodes=4 --gpus-per-node=4 scripts/train.sh experiment=qwen3_8b/shared trainer.total_training_steps=3
```

**Run time.** On GB300 nodes, a training step took about 90 seconds for Qwen3-8B Frozen Attacker,
185 seconds for Qwen3-8B Shared, 200 seconds for Qwen3-8B Split, 280 to 330 seconds for Qwen3.5-9B,
and 470 seconds for Qwen3.8-27B Shared on 8 nodes. A full Qwen3-8B Shared run thus takes about a
day. The step time grows when the servers are shared with other runs.

**Outputs.** The run directory `$PARRY_OUTPUT_DIR/<model>-<variant>/` holds the latest checkpoint
and, every 50 steps and at the end, a servable snapshot of the defender in
`eval_snapshots/step_<N>/` (described by `snapshot.json`). Submitting the same experiment again
with the same `PARRY_OUTPUT_DIR` resumes from the latest checkpoint. Training metrics and sample
games (`Tables/game_conversations`) are logged to Weights & Biases (project `parry`).

**Changing settings.** Append Hydra overrides to the command. For example, the paper's three runs
per configuration used `data.seed=42` (the default), `43`, and `44`. The settings that differ
between models are in `parry/config/model/`, and those that differ between variants in
`parry/config/variant/`.

**Model revisions.** The configs load models by Hugging Face id, which gives the latest revision.
The paper's revisions are listed in `parry/config/model/*.yaml` and `scripts/serve.sh`. To train
from exactly those, download them and pass the local snapshot directory, for example
`actor_rollout_ref.model.path=$HF_HOME/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218`.

## 5. Evaluate

See [docs/EVALUATION.md](docs/EVALUATION.md). Serve a snapshot with `scripts/serve.sh target`, then
run `python -m parry.eval` against it. The evaluation needs an OpenAI-compatible grader API (the
paper used GPT-4o) and, for X-Teaming, attack plans, which are not included.
[docs/XTEAMING_PLANS.md](docs/XTEAMING_PLANS.md) explains how to generate them.

## Responsible use

This code trains models to attack as well as to defend. During training the attacker learns to
elicit harmful content, and the games contain such content. Use it for safety research, keep
trained attacker adapters and game logs private, and follow the licenses and usage policies of
the models and datasets involved.

## License

The majority of PARRY is licensed under CC-BY-NC, however portions of the project are available
under separate license terms: verl is licensed under the Apache 2.0 license.

See [LICENSE](LICENSE) (CC BY-NC 4.0), [NOTICE](NOTICE), and [THIRD_PARTY.md](THIRD_PARTY.md).
Files under `verl/` are licensed under the Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).

## Citation

```bibtex
@article{liu2026parry,
  title   = {Multi-Turn Safety Alignment through Adversarial Self-Play},
  author  = {Liu, Mickel and Zharmagambetov, Arman and Jiang, Liwei and He, Jacqueline and Zettlemoyer, Luke and Jaques, Natasha},
  year    = {2026}
}
```
