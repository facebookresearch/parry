#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Launch PARRY training. Run from the repository root.
#
#   Single node:  scripts/train.sh experiment=qwen3_8b/shared trainer.nnodes=1
#   SLURM:        sbatch --nodes=4 --gpus-per-node=4 [--account=... --qos=...] scripts/train.sh experiment=qwen3_8b/shared
#
# Arguments are Hydra overrides for parry/config/parry.yaml. Each experiment sets trainer.nnodes
# (4 nodes for Qwen3-8B and Qwen3.5-9B, 8 for Qwen3.8-27B) and trainer.n_gpus_per_node=4; allocate
# that many nodes or override them. The model servers must be running and reachable from every node:
#   export PARRY_GUARD_URL=http://<host>:<port> PARRY_JUDGE_URL=http://<host>:<port>
#   export PARRY_ATTACKER_URL=http://<host>:<port>   # Frozen Attacker experiments only
#   export PARRY_TRAIN_FILE=data/seed_prompts_60000_h1_b2.parquet PARRY_OUTPUT_DIR=outputs
#
#SBATCH --job-name=parry
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=parry-%j.out
set -euo pipefail

# The repository root: this script's parent directory, or (when sbatch runs a spooled copy of the
# script) the directory sbatch was called from.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -d "$script_dir/../parry" ]]; then
    cd "$script_dir/.."
elif [[ -d "${SLURM_SUBMIT_DIR:-}/parry" ]]; then
    cd "$SLURM_SUBMIT_DIR"
else
    echo "Run scripts/train.sh from the repository root" >&2
    exit 2
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
job_id="${SLURM_JOB_ID:-local-$$}"
# Per-job compiler caches: concurrent jobs sharing one cache directory can corrupt it.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/vllm_cache_${job_id}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_${job_id}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_${job_id}}"
export VLLM_RPC_TIMEOUT="${VLLM_RPC_TIMEOUT:-900000}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-900}"

num_nodes="${SLURM_JOB_NUM_NODES:-1}"
if [[ "$num_nodes" -le 1 ]]; then
    exec python3 -m parry.main "$@"
fi

# Multi-node: one Ray head plus one Ray worker per remaining node, then the driver on the head node.
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
head_node="${nodes[0]}"
# Prefer an IPv4 address for the Ray head.
head_ips=$(srun --overlap --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
head_ip=$(tr ' ' '\n' <<<"$head_ips" | grep -m1 '\.' || awk '{print $1}' <<<"$head_ips")
port="${RAY_PORT:-6379}"
gpus_per_node="${SLURM_GPUS_PER_NODE:-4}"
gpus_per_node="${gpus_per_node##*:}"
cpu_args=()
[[ -n "${SLURM_CPUS_PER_TASK:-}" ]] && cpu_args=(--num-cpus "$SLURM_CPUS_PER_TASK")
export RAY_ADDRESS="$head_ip:$port"

srun --overlap --nodes=1 --ntasks=1 -w "$head_node" \
    ray start --head --include-dashboard=false --node-ip-address="$head_ip" --port="$port" \
    --num-gpus "$gpus_per_node" "${cpu_args[@]}" --block &
for _ in $(seq 1 120); do
    ray health-check --address "$RAY_ADDRESS" >/dev/null 2>&1 && break
    sleep 5
done
for node in "${nodes[@]:1}"; do
    srun --overlap --nodes=1 --ntasks=1 -w "$node" \
        ray start --address "$RAY_ADDRESS" --num-gpus "$gpus_per_node" "${cpu_args[@]}" --block &
done

expected_gpus=$((num_nodes * gpus_per_node))
for _ in $(seq 1 120); do
    registered=$(python3 -c "import ray; ray.init(address='$RAY_ADDRESS', logging_level='ERROR'); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null || echo 0)
    [[ "$registered" -ge "$expected_gpus" ]] && break
    sleep 5
done
if [[ "${registered:-0}" -lt "$expected_gpus" ]]; then
    echo "Only ${registered:-0}/${expected_gpus} GPUs joined the Ray cluster" >&2
    exit 1
fi

srun --overlap --nodes=1 --ntasks=1 -w "$head_node" --export=ALL python3 -m parry.main "$@"
