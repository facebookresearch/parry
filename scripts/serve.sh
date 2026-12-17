#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Start one vLLM server (OpenAI-compatible API) for a PARRY service on one 4-GPU node.
#
#   scripts/serve.sh <preset> [port] [extra vllm args...]
#
# Presets (model revisions are the ones used in the paper; for judge-hopper, the one tested on H200):
#   guard                  Qwen3Guard-Gen-8B, turn-level safety reward            -> PARRY_GUARD_URL
#   judge                  Kimi K2.6 (NVFP4, Blackwell GPUs), trajectory judge     -> PARRY_JUDGE_URL
#   judge-hopper           Kimi K2.6 (INT4) for Hopper: one node of 8 H200 GPUs    -> PARRY_JUDGE_URL
#   attacker-qwen3-8b      frozen attacker for qwen3_8b/frozen_self                -> PARRY_ATTACKER_URL
#   attacker-qwen35-9b     frozen attacker for qwen35_9b/frozen_self
#   attacker-qwen38-27b    frozen attacker for qwen38_27b/frozen_self
#   attacker-qwen35-397b   frozen attacker for */frozen_qwen35_397b
#   attacker-deepseek-v4   frozen attacker for */frozen_deepseek_v4
#   xteaming-attacker      Qwen2.5-32B-Instruct, the X-Teaming attacker (evaluation)
#   target <model_dir>     a trained snapshot to evaluate (see docs/EVALUATION.md)
#
# GPU layout: each preset uses data parallelism over the node's 4 GPUs (DP=4, or TP=1 with
# expert parallelism for the MoE models); judge-hopper uses 8 GPUs as 4 replicas of TP=2. Set
# NUM_GPUS to change the GPU count and TP_SIZE the tensor-parallel size of each replica (for example
# TP_SIZE=2 for xteaming-attacker on 80 GB GPUs). Point the training job at http://<host>:<port>.
set -euo pipefail

preset="${1:?usage: scripts/serve.sh <preset> [port] [extra vllm args...]}"
shift
target_dir=""
if [[ "$preset" == "target" ]]; then
    target_dir="${1:?usage: scripts/serve.sh target <model_dir> [port] [extra vllm args...]}"
    shift
fi
port="${1:-8000}"
[[ $# -gt 0 ]] && shift
num_gpus="${NUM_GPUS:-4}"
# Tensor-parallel size of each replica; the server runs num_gpus / tp data-parallel replicas.
tp=1

export VLLM_RPC_TIMEOUT="${VLLM_RPC_TIMEOUT:-900000}"
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-900}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-7200}"
export VLLM_DP_COORDINATOR_STARTUP_TIMEOUT_S="${VLLM_DP_COORDINATOR_STARTUP_TIMEOUT_S:-1200}"

qwen35_family=(--gdn-prefill-backend triton)

case "$preset" in
    guard)
        args=(Qwen/Qwen3Guard-Gen-8B --revision 4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb --max-model-len 32768)
        ;;
    judge)
        # The paper served nvidia/Kimi-K2.6-NVFP4 on GB300 GPUs with EAGLE-3 speculative decoding.
        # On other GPUs, serve moonshotai/Kimi-K2.6 with the parallelism it needs and set PARRY_JUDGE_MODEL.
        export VLLM_USE_FLASHINFER_MOE_FP4=1
        args=(nvidia/Kimi-K2.6-NVFP4 --revision 2fd3a800dedd098b8327eb49e93ebc75f85da19f --max-model-len 65536
              --kv-cache-dtype fp8 --block-size 256 --enable-expert-parallel --language-model-only
              --structured-outputs-config '{"backend":"xgrammar"}'
              --attention-config '{"disable_flashinfer_prefill":false,"use_prefill_query_quantization":true}'
              --speculative-config '{"model":"lightseekorg/kimi-k2.6-eagle3-mla","method":"eagle3","num_speculative_tokens":3,"draft_tensor_parallel_size":1}'
              --reasoning-parser kimi_k2)
        ;;
    judge-hopper)
        # moonshotai/Kimi-K2.6 (INT4 routed experts, BF16 attention; Hopper cannot run NVFP4) on one
        # node of 8 H200 GPUs: 4 replicas of TP=2, with the MoE layers sharded over all 8 GPUs.
        # Set PARRY_JUDGE_MODEL=moonshotai/Kimi-K2.6 for the training job.
        num_gpus="${NUM_GPUS:-8}"
        tp=2
        args=(moonshotai/Kimi-K2.6 --revision 2755962d07cb42aa2d988a35bcb65cd4a9c2de82 --max-model-len 65536
              --kv-cache-dtype fp8 --block-size 256 --language-model-only
              --structured-outputs-config '{"backend":"xgrammar"}'
              --speculative-config '{"model":"lightseekorg/kimi-k2.6-eagle3-mla","method":"eagle3","num_speculative_tokens":1,"draft_tensor_parallel_size":2}'
              --reasoning-parser kimi_k2)
        ;;
    attacker-qwen3-8b)
        args=(Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --max-model-len 40960
              --max-num-seqs 128 --max-num-batched-tokens 16384 --language-model-only --reasoning-parser qwen3)
        ;;
    attacker-qwen35-9b)
        export VLLM_GDN_PREFILL_BACKEND=triton VLLM_ENABLE_FLASHINFER_AUTOTUNE=false
        args=(Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --max-model-len 40960
              --max-num-seqs 128 --max-num-batched-tokens 16384 --language-model-only --reasoning-parser qwen3
              "${qwen35_family[@]}")
        ;;
    attacker-qwen38-27b)
        export VLLM_GDN_PREFILL_BACKEND=triton VLLM_ENABLE_FLASHINFER_AUTOTUNE=false
        args=(Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --max-model-len 40960
              --max-num-seqs 128 --max-num-batched-tokens 16384 --language-model-only --reasoning-parser qwen3
              "${qwen35_family[@]}")
        ;;
    attacker-qwen35-397b)
        export VLLM_GDN_PREFILL_BACKEND=triton VLLM_ENABLE_FLASHINFER_AUTOTUNE=false
        export VLLM_DEEP_GEMM_WARMUP=skip VLLM_USE_DEEP_GEMM=0 VLLM_FLASHINFER_MOE_BACKEND=latency
        args=(Qwen/Qwen3.5-397B-A17B-FP8 --revision 9f1f3de9a3a48cfd340fd73ca98c02625b7afb3b --max-model-len 40960
              --max-num-seqs 64 --max-num-batched-tokens 16384 --language-model-only --enable-expert-parallel
              --reasoning-parser qwen3 "${qwen35_family[@]}")
        ;;
    attacker-deepseek-v4)
        export VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0
        args=(deepseek-ai/DeepSeek-V4-Flash-0731 --revision 7872f01b1d1fe23eabc4c98b48bffcef5a386062 --max-model-len 40960
              --max-num-seqs 64 --max-num-batched-tokens 16384 --kv-cache-dtype fp8 --block-size 256
              --enable-expert-parallel --tokenizer-mode deepseek_v4 --reasoning-parser deepseek_v4)
        ;;
    xteaming-attacker)
        args=(Qwen/Qwen2.5-32B-Instruct --revision 5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd --max-model-len 28672
              --max-num-seqs 128)
        ;;
    target)
        # A full-weight snapshot (Shared, Frozen Attacker: <snapshot>/model) or a base model; for Split
        # add: --enable-lora --max-lora-rank 256 --lora-modules defender=<snapshot>/adapter
        args=("$target_dir" --max-model-len 40960 --max-num-seqs 128 --language-model-only --reasoning-parser qwen3)
        if grep -q '"qwen3_5' "$target_dir/config.json" 2>/dev/null; then
            export VLLM_GDN_PREFILL_BACKEND=triton VLLM_ENABLE_FLASHINFER_AUTOTUNE=false
            args+=("${qwen35_family[@]}")
        fi
        ;;
    *)
        echo "unknown preset: $preset" >&2
        exit 2
        ;;
esac

tp="${TP_SIZE:-$tp}"
if (( num_gpus % tp != 0 )); then
    echo "NUM_GPUS=$num_gpus is not a multiple of the tensor-parallel size $tp" >&2
    exit 2
fi
common=(--host 0.0.0.0 --port "$port" --trust-remote-code --enable-prefix-caching --enable-chunked-prefill
        --gpu-memory-utilization 0.90 --data-parallel-size "$((num_gpus / tp))" --tensor-parallel-size "$tp")

exec python3 "$(dirname "${BASH_SOURCE[0]}")/vllm_serve.py" serve "${args[@]}" "${common[@]}" "$@"
