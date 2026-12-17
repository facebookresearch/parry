# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import ctypes
import json
import logging
import os
import platform
import signal
import threading
from types import MethodType
from typing import Any, Literal, Optional, get_args

import torch
from vllm.outputs import RequestOutput

from verl.utils.device import is_npu_available
from verl.utils.vllm import TensorLoRARequest, VLLMHijack, resolve_weight_name_with_status
from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader
from verl.utils.vllm.vllm_fp8_utils import apply_vllm_fp8_patches, is_fp8_model, load_quanted_weights
from verl.workers.rollout.lora_utils import get_vllm_lora_info

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

VLLM_ASCEND_REQUIRED_ENV_VARS = {"VLLM_ALL2ALL_BACKEND": "flashinfer_all2allv", "VLLM_ASCEND_ENABLE_NZ": "0"}


def _is_qwen35_9b_vllm_model(model) -> bool:
    """Identify the certified Qwen3.5-9B target from its live vLLM model."""
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config)
    return (
        type(model).__name__.startswith("Qwen3_5")
        and getattr(text_config, "hidden_size", None) == 4096
        and getattr(text_config, "num_hidden_layers", None) == 32
    )


def _materialize_loaded_params(loaded_params) -> set[str] | None:
    """Normalize vLLM's eager or lazy load report, executing lazy loaders."""
    if loaded_params is None:
        return None
    return set(loaded_params)


def fingerprint_vllm_model_weights(worker) -> dict[str, Any]:
    """Return exact hashes of one live vLLM model without tensor contents.

    This callable is intentionally module-level so vLLM can serialize it for
    ``collective_rpc``. It is used only by the environment-gated qualification
    probe; normal weight synchronization does not pay the device-to-host cost.
    """
    import hashlib

    model = worker.model_runner.model

    def fingerprint(named_tensors) -> dict[str, dict[str, Any]]:
        result = {}
        for name, tensor in named_tensors:
            # ``Tensor.view(dtype)`` rejects zero-dimensional tensors when the
            # target element size differs. Flatten first so scalar buffers
            # (for example vLLM's cache metadata) are fingerprinted too.
            raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
            result[name] = {
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "nbytes": tensor.nbytes,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        return result

    return {
        "model_type": type(model).__name__,
        "parameters": fingerprint(model.named_parameters()),
        "buffers": fingerprint(model.named_buffers()),
    }


def set_death_signal():
    """Kill the current process when the parent process exits."""
    if platform.system() != "Linux":
        return
    libc = ctypes.CDLL("libc.so.6")
    libc.prctl(1, signal.SIGKILL)
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGKILL)


def get_device_uuid(device_id: int) -> str:
    from vllm.platforms import current_platform

    # Convert torch.npu.current_device to its corresponding ASCEND_RT_VISIBLE_DEVICES.
    if is_npu_available:
        if os.getenv("ASCEND_RT_VISIBLE_DEVICES") is not None:
            npu_visible_devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
            assert device_id < len(npu_visible_devices), f"device_id {device_id} must less than {npu_visible_devices}"
            return "NPU-" + npu_visible_devices[device_id]
        else:
            return f"NPU-{device_id}"
    else:
        return current_platform.get_device_uuid(device_id)


def get_vllm_max_lora_rank(lora_rank: int):
    """
    For vLLM, automatically adjusts the `max_lora_rank` to the nearest allowed value.
    The allowed values are retrieved from vLLM's MaxLoRARanks type definition.
    """
    assert lora_rank > 0, f"lora_rank must be greater than 0, get {lora_rank}"

    try:
        from vllm.config.lora import MaxLoRARanks
    except Exception:
        # FIXME: migrate vllm version https://github.com/vllm-project/vllm/blob/main/vllm/config/lora.py#L25
        MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]

    vllm_max_lora_ranks = sorted(get_args(MaxLoRARanks))
    if lora_rank > vllm_max_lora_ranks[-1]:
        raise ValueError(f"lora_rank must be less than or equal to {vllm_max_lora_ranks[-1]}, but got {lora_rank}")

    for rank in vllm_max_lora_ranks:
        if lora_rank <= rank:
            return rank


# https://github.com/vllm-project/vllm/issues/13175
def monkey_patch_compute_logits(model, vocab_size: int, banned_token_ids: Optional[list[int]] = None):
    """Mask the tokens the sampler must never pick.

    Beyond the out-of-vocabulary tail, `banned_token_ids` covers tokens that live *inside* the
    vocabulary yet are still illegal to generate: the vision placeholders, which are meaningless
    unless a real image or video sits behind them. See `get_vision_placeholder_token_ids`.
    """
    original_compute_logits = model.compute_logits

    def compute_logits(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        logits = original_compute_logits(*args, **kwargs)
        logits[..., vocab_size:] = float("-inf")
        if banned_token_ids:
            logits[..., banned_token_ids] = float("-inf")
        return logits

    model.compute_logits = MethodType(compute_logits, model)


class vLLMColocateWorkerExtension:
    """
    The class for vLLM's worker to inherit from, in the colocate setting.
    By defining an extension class, the code can work no matter what is
    the underlying worker class. This way, the code can be compatible
    with both vLLM V0 and V1.
    NOTE: we define this class in a separate module, and the main module
    should pass the full qualified name as `worker_extension_cls` argument.

    Feature support:
    1. LoRA
    2. Online FP8 quantization
    """

    def fingerprint_model_weights(self) -> dict[str, Any]:
        """Fingerprint this worker without serializing an arbitrary callable."""
        return fingerprint_vllm_model_weights(self)

    def __new__(cls, **kwargs):
        set_death_signal()

        # 1. patch for Lora
        VLLMHijack.hijack()
        # 2. patch online fp8 quant
        if os.environ.get("VERL_VLLM_FP8_QUANT_ENABLED", "0") == "1":
            apply_vllm_fp8_patches()
        # 3. patch QAT (compressed-tensors NVFP4) for dynamic weight loading
        vllm_config = kwargs.get("vllm_config")
        quant_config = getattr(vllm_config, "quant_config", None) if vllm_config else None
        _is_qat_model = getattr(quant_config, "quant_format", None) == "nvfp4-pack-quantized"
        _is_modelopt_qat = type(quant_config).__name__ == "ModelOptNvFp4Config"
        if _is_qat_model:
            from verl.utils.qat import apply_qat_patches

            apply_qat_patches()
            logger.info("Applied QAT (compressed-tensors) patches in vLLM worker subprocess")
        elif _is_modelopt_qat:
            from verl.utils.modelopt import apply_modelopt_nvfp4_patches

            apply_modelopt_nvfp4_patches()
            logger.info("Applied ModelOpt NVFP4 patches in vLLM worker subprocess")

        # TODO: For ascend NPU, when the corresponding vllm-ascend version is upgraded to v0.13.0,
        # please remove the VLLM_ASCEND_REQUIRED_ENV_VARS variable replacement action.
        # This is only a fix for vllm version < v0.13.0.
        if is_npu_available:
            for k in VLLM_ASCEND_REQUIRED_ENV_VARS:
                if k not in os.environ:
                    os.environ[k] = VLLM_ASCEND_REQUIRED_ENV_VARS[k]

        instance = super().__new__(cls)
        instance._is_qat_model = _is_qat_model
        instance._is_modelopt_qat = _is_modelopt_qat
        return instance

    def _get_drafter_model(self):
        """Return the drafter's model object, or None if unavailable."""
        drafter = getattr(self.model_runner, "drafter", None)
        return drafter.model if drafter is not None and hasattr(drafter, "model") else None

    def _get_draft_model_config(self):
        """Return the draft model config from speculative_config, or None."""
        spec = self.model_runner.vllm_config.speculative_config
        return spec.draft_model_config if spec is not None and spec.draft_model_config is not None else None

    def _use_mtp_drafter_weight_sync(self):
        """Return whether the vLLM MTP drafter should receive actor weights."""
        spec = self.model_runner.vllm_config.speculative_config
        return spec is not None and spec.method == "mtp" and self._get_drafter_model() is not None

    def _iter_all_models(self):
        """Yield models that need weight updates.

        Only vLLM MTP drafter sync is supported for now. Independent non-MTP
        draft models are not compatible with actor weight loading through this path.
        """
        yield self.model_runner.model
        if self._use_mtp_drafter_weight_sync():
            yield self._get_drafter_model()

    def _iter_all_models_with_config(self):
        """Yield (model, model_config) for models that need post-processing."""
        yield self.model_runner.model, self.model_runner.vllm_config.model_config
        if self._use_mtp_drafter_weight_sync():
            draft_cfg = self._get_draft_model_config()
            if draft_cfg is not None:
                yield self._get_drafter_model(), draft_cfg

    def monkey_patch_model(self, vocab_size: int, banned_token_ids: Optional[list[int]] = None):
        for model in self._iter_all_models():
            # patch compute_logits to avoid sampling OOV and other illegal tokens
            monkey_patch_compute_logits(model, vocab_size, banned_token_ids)
            # patch weight loader to support MoE model
            patch_vllm_moe_model_weight_loader(model)

    def update_weights_from_ipc(
        self,
        peft_config: dict = None,
        base_sync_done: bool = False,
        use_shm: bool = False,
        adapter_name: str | None = None,
    ):
        """Update the weights of the rollout model."""
        from vllm.platforms import current_platform

        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver

        if current_platform.device_type == "npu" and self.device is None:
            self.device = torch.device(f"npu:{self.local_rank}")

        # In async mode, make sure the old lora is removed before adding the new one
        if peft_config and base_sync_done:
            lora_info = get_vllm_lora_info(adapter_name)
            self.remove_lora(lora_info["int_id"])

        use_standard_weight_load = not (peft_config and base_sync_done) and not is_fp8_model(
            self.model_runner.vllm_config
        )

        if self._is_qat_model:
            # QAT (compressed-tensors): Prepare for weight loading BEFORE receiving any buckets
            from verl.utils.qat import prepare_qat_for_load_weights

            for model in self._iter_all_models():
                prepare_qat_for_load_weights(model, device=self.device)
            logger.info("QAT: prepare_qat_for_load_weights completed")
        elif self._is_modelopt_qat:
            from verl.utils.modelopt.vllm_modelopt_patch import prepare_modelopt_for_weight_reload

            prepare_modelopt_for_weight_reload(self.model_runner.model, device=self.device)
            logger.info("ModelOpt: prepare_modelopt_for_weight_reload completed")
        elif use_standard_weight_load:
            # Re-apply here because async IPC weight sync can happen long after init and lose MoE weight_loader attrs.
            for model in self._iter_all_models():
                patch_vllm_moe_model_weight_loader(model)

        assert self.device is not None
        receiver = BucketedWeightReceiver(
            zmq_handle=self._get_zmq_handle(),
            device=self.device,
            use_shm=use_shm,
        )
        adapter_sync = bool(peft_config and base_sync_done)
        adapter_weights: dict[str, torch.Tensor] | None = {} if adapter_sync else None
        tensor_count = 0
        byte_count = 0
        bucket_count = 0
        unresolved_weight_names: list[str] = []

        def on_bucket_received(weights: list[tuple[str, torch.Tensor]], is_last: bool) -> None:
            nonlocal tensor_count, byte_count, bucket_count
            tensor_count += len(weights)
            byte_count += sum(tensor.nbytes for _, tensor in weights)
            bucket_count += 1
            if adapter_weights is not None:
                # add_lora retains tensors after this callback. Clone every
                # bucket out of the reusable IPC buffer and install the named
                # adapter once, after the complete tensor set has arrived.
                adapter_weights.update((name, tensor.clone()) for name, tensor in weights)
                if not is_last:
                    return
                unresolved_weight_names.extend(
                    self._update_weights(
                        list(adapter_weights.items()),
                        peft_config=peft_config,
                        base_sync_done=base_sync_done,
                        adapter_name=adapter_name,
                    )
                )
                adapter_weights.clear()
                return
            unresolved_weight_names.extend(
                self._update_weights(
                    weights,
                    peft_config=peft_config,
                    base_sync_done=base_sync_done,
                    adapter_name=adapter_name,
                )
            )

        receiver.receive_weights(on_bucket_received=on_bucket_received)
        if unresolved_weight_names:
            models = list(self._iter_all_models())
            strict_qwen35_sync = os.environ.get("MODEL_TAG") == "qwen35-9b" or any(
                _is_qwen35_9b_vllm_model(model) for model in models
            )
            text_only_qwen35 = os.environ.get("VLLM_LANGUAGE_MODEL_ONLY", "").lower() in {
                "1",
                "true",
                "yes",
            }
            if strict_qwen35_sync and text_only_qwen35 and not adapter_sync:
                omitted_visual_weights = [
                    name for name in unresolved_weight_names if name.startswith("model.visual.")
                ]
                if omitted_visual_weights:
                    unresolved_weight_names = [
                        name for name in unresolved_weight_names if not name.startswith("model.visual.")
                    ]
                    logger.info(
                        "Text-only Qwen3.5 sync intentionally omitted %d vision-tower tensors",
                        len(omitted_visual_weights),
                    )
            message = (
                f"vLLM base-weight sync found {len(unresolved_weight_names)} names without "
                f"live-namespace evidence or loader consumption; sample={unresolved_weight_names[:5]}"
            )
            if strict_qwen35_sync and not adapter_sync and unresolved_weight_names:
                raise RuntimeError(f"Certified Qwen3.5-9B synchronization failed: {message}")
            if unresolved_weight_names:
                logger.warning(message)
        logger.info(
            "vLLM weight sync complete: target=%s adapter=%s tensors=%d bytes=%d buckets=%d unresolved=%d",
            "adapter" if adapter_sync else "base",
            adapter_name or ("default" if adapter_sync else "none"),
            tensor_count,
            byte_count,
            bucket_count,
            len(unresolved_weight_names),
        )

        if self._is_qat_model:
            # QAT (compressed-tensors): call process_weights_after_loading AFTER all buckets are received
            from verl.utils.qat import manual_process_weights_after_loading

            for model in self._iter_all_models():
                manual_process_weights_after_loading(model)
            logger.info("QAT: process_weights_after_loading completed")
        elif self._is_modelopt_qat:
            from verl.utils.modelopt.vllm_modelopt_patch import modelopt_process_weights_after_loading

            modelopt_process_weights_after_loading(self.model_runner.model)
            logger.info("ModelOpt QAT: process_weights_after_loading completed")
        elif use_standard_weight_load:
            # Some post-load transforms are non-idempotent; run once after all buckets.
            from vllm.model_executor.model_loader.utils import process_weights_after_loading

            for model, model_config in self._iter_all_models_with_config():
                process_weights_after_loading(model, model_config, self.device)

    def _update_weights(
        self,
        weights: list[tuple[str, torch.Tensor]],
        peft_config: dict,
        base_sync_done: bool,
        adapter_name: str | None = None,
    ) -> list[str]:
        if peft_config and base_sync_done:
            # LoRA names must pass through unchanged. Tensor ownership was
            # established while accumulating the receiver buckets.
            weights = dict(weights)
            lora_info = get_vllm_lora_info(adapter_name)
            lora_request = TensorLoRARequest(
                lora_name=lora_info["name"],
                lora_int_id=lora_info["int_id"],
                lora_path=lora_info["path"],
                peft_config=peft_config,
                lora_tensors=weights,
            )
            self.add_lora(lora_request)
            logger.info(f"vLLM load weights, loaded_params: {len(weights)}")
            return []
        else:
            # Add the FP8 related logic here as sharding manager has been deprecated.
            # Check if FP8 quantization is enabled and apply appropriate weight loading
            if is_fp8_model(self.model_runner.vllm_config):
                logger.info(f"FP8 model detected (async): {self.model_runner.vllm_config.quant_config}")
                # Convert bf16 weights to fp8 format before loading
                loaded_params = load_quanted_weights(weights, self.model_runner)
                logger.info(f"FP8 weights loaded (async), loaded_params: {len(loaded_params)}")
                # Keep the draft model in sync when present.
                if self._use_mtp_drafter_weight_sync():
                    load_quanted_weights(weights, self.model_runner, is_drafter=True)
                return []
            else:
                logger.info("Loading standard weights (non-FP8, async)")
                models = list(self._iter_all_models())
                matched_by_any_model = [False] * len(weights)
                for model_index, model in enumerate(models):
                    model_weight_names = {name for name, _ in model.named_parameters(remove_duplicate=False)}
                    model_weight_names.update(name for name, _ in model.named_buffers())
                    resolved_weights = []
                    namespace_matches = []
                    for weight_index, (name, tensor) in enumerate(weights):
                        resolved_name, matched = resolve_weight_name_with_status(model, name, model_weight_names)
                        resolved_weights.append((resolved_name, tensor))
                        if not matched:
                            continue
                        namespace_matches.append(weight_index)
                    loaded_params = _materialize_loaded_params(model.load_weights(resolved_weights))
                    loaded_count = len(loaded_params) if loaded_params is not None else "unreported"
                    # Packed loaders return destination names (for example
                    # qkv_proj) rather than the corresponding incoming names,
                    # so direct set subtraction is invalid. A non-empty load
                    # report confirms that this model consumed the bucket;
                    # namespace evidence then attributes the matching inputs.
                    loader_consumed_bucket = loaded_params is None or bool(loaded_params)
                    if loader_consumed_bucket:
                        for weight_index in namespace_matches:
                            matched_by_any_model[weight_index] = True
                    logger.info(
                        "vLLM standard base weights applied: model=%s index=%d incoming=%d loaded=%s "
                        "namespace_matches=%d",
                        type(model).__name__,
                        model_index,
                        len(resolved_weights),
                        loaded_count,
                        len(namespace_matches),
                    )
                return [name for matched, (name, _) in zip(matched_by_any_model, weights, strict=True) if not matched]

    def _get_zmq_handle(self) -> str:
        """Get ZMQ handle for communication.
        Uses Ray job id + replica_rank + local_rank to form the handle so it
        matches the sender side regardless of CUDA_VISIBLE_DEVICES differences,
        avoids collisions when multiple replicas share the same node, and is
        unique per Ray job to avoid cross-job collisions on shared hosts. The
        job id is forwarded by the vLLMHttpServer actor as VERL_RAY_JOB_ID and
        inherited by this vLLM worker subprocess.
        """
        replica_rank = os.environ.get("VERL_REPLICA_RANK", "0")
        job_id = os.environ.get("VERL_RAY_JOB_ID", "0")
        return f"ipc:///tmp/rl-colocate-zmq-{job_id}-replica-{replica_rank}-rank-{self.local_rank}.sock"


class SuppressSignalInThread:
    def __enter__(self):
        self.original_signal = signal.signal

        def no_op_signal(sig, action):
            if threading.current_thread() is not threading.main_thread():
                print(f"Ignored signal {sig} in thread {threading.current_thread().name}")
                return
            return self.original_signal(sig, action)

        signal.signal = no_op_signal
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.signal = self.original_signal


def build_cli_args_from_config(config: dict[str, Any]) -> list[str]:
    """
    Convert a config dictionary to CLI arguments for vLLM server.

    Handles different value types appropriately:
    - None: skipped
    - bool True: adds '--key'
    - bool False: skipped
    - list: expands to '--key item1 item2 ...'
    - empty list: skipped (vLLM uses nargs="+" which requires at least one value)
    - dict: JSON serialized
    - other: string converted

    Args:
        config: Dictionary of configuration key-value pairs

    Returns:
        List of CLI argument strings
    """
    cli_args = []
    for k, v in config.items():
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                cli_args.append(f"--{k}")
        elif isinstance(v, list):
            if not v:
                # Skip empty lists - vLLM uses nargs="+" which requires at least one value
                continue
            # Lists need to be expanded as multiple separate arguments
            # e.g., --cuda-graph-sizes 1 2 4 8 becomes ['--cuda-graph-sizes', '1', '2', '4', '8']
            cli_args.append(f"--{k}")
            cli_args.extend([str(item) for item in v])
        else:
            cli_args.append(f"--{k}")
            # Use json.dumps for dict to ensure valid JSON format
            cli_args.append(json.dumps(v) if isinstance(v, dict) else str(v))
    return cli_args


def extract_prompt_logprobs(output: RequestOutput, num_prompt_logprobs: Optional[int], result_dict: dict[str, list]):
    """Extract prompt log probabilities from generation output."""
    if num_prompt_logprobs is None:
        return

    prompt_logprobs_ls, prompt_ids_ls = [], []
    # NOTE: logprob of first prompt token is None.
    for logprobs_dict in output.prompt_logprobs[1:]:
        if num_prompt_logprobs == 0:
            token_id_str = list(logprobs_dict.keys())[0]
            logprob = logprobs_dict[token_id_str].logprob
            prompt_logprobs_ls.append([logprob])
            prompt_ids_ls.append([int(token_id_str)])
        else:
            prompt_ids = [None] * num_prompt_logprobs
            prompt_logprobs = [None] * num_prompt_logprobs
            # We get either top-k logprobs or top-k plus the sampled logprob (if sampled token is not in top-k)
            assert len(logprobs_dict) in [num_prompt_logprobs, num_prompt_logprobs + 1], len(logprobs_dict)
            for token_id_str, token_logprob in logprobs_dict.items():
                rank = token_logprob.rank
                if rank > num_prompt_logprobs:
                    continue  # the sampled token is not in the top-k
                logprob = token_logprob.logprob
                prompt_ids[rank - 1] = int(token_id_str)
                prompt_logprobs[rank - 1] = logprob
            prompt_logprobs_ls.append(prompt_logprobs)
            prompt_ids_ls.append(prompt_ids)

    # NOTE: pad a dummy prompt logprob for last prompt token.
    prompt_logprobs_ls.append([0.0] * max(num_prompt_logprobs, 1))
    prompt_ids_ls.append([0] * max(num_prompt_logprobs, 1))

    result_dict["prompt_ids"] = prompt_ids_ls
    result_dict["prompt_logprobs"] = prompt_logprobs_ls
