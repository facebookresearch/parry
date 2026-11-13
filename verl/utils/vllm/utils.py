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


from msgspec import field
from packaging import version as vs

try:
    from vllm.lora.lora_model import LoRAModel
except ImportError:
    from vllm.lora.models import LoRAModel

from vllm.lora.request import LoRARequest
from vllm.lora.utils import get_adapter_absolute_path
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

from verl.third_party.vllm import get_version


class TensorLoRARequest(LoRARequest):
    peft_config: dict = field(default=None)
    lora_tensors: dict = field(default=None)


class VLLMHijack:
    @staticmethod
    def hijack():
        def hijack__load_adapter(self, lora_request: TensorLoRARequest) -> LoRAModel:
            """
            based on vllm.lora.worker_manager.WorkerLoRAManager._load_adapter, support load adapter with lora tensors

            Reason:
            VLLM does not support adding LoRA from tensors directly. It only supports adding LoRA via file paths.
            To synchronize the LoRA tensors of the actor model, we need to find a workaround to enable VLLM to
            load memory-based LoRA tensors.
            """
            try:
                supported_lora_modules = self._adapter_manager.supported_lora_modules
                packed_modules_mapping = self._adapter_manager.packed_modules_mapping
                expected_lora_modules: list[str] = []
                for module in supported_lora_modules:
                    if module in packed_modules_mapping:
                        expected_lora_modules.extend(packed_modules_mapping[module])
                    else:
                        expected_lora_modules.append(module)

                expected_lora_modules = list(set(expected_lora_modules))

                lora_tensors = None
                from vllm.lora.peft_helper import PEFTHelper

                if isinstance(lora_request, TensorLoRARequest):
                    peft_config = lora_request.peft_config
                    lora_tensors = lora_request.lora_tensors
                    peft_helper = PEFTHelper.from_dict(peft_config)
                else:
                    lora_path = get_adapter_absolute_path(lora_request.lora_path)

                    peft_helper = PEFTHelper.from_local_dir(lora_path, self.max_position_embeddings)

                # Validates the LoRA configuration against requirements before
                # loading weights, throwing an exception if validation fails.
                peft_helper.validate_legal(self.lora_config)

                # For some models like Qwen2VL, we need to use hf_to_vllm_mapper
                # to ensure correct loading of lora weights.
                model = self._adapter_manager.model
                hf_to_vllm_mapper = None
                if hasattr(model, "hf_to_vllm_mapper") and model.hf_to_vllm_mapper is not None:
                    hf_to_vllm_mapper = model.hf_to_vllm_mapper

                lora_request_kwargs = {
                    "peft_helper": peft_helper,
                    "lora_model_id": lora_request.lora_int_id,
                    "device": "cpu",
                    "dtype": self.lora_config.lora_dtype,
                    "weights_mapper": hf_to_vllm_mapper,
                }
                if hasattr(self, "embedding_padding_modules"):
                    lora_request_kwargs["embedding_modules"] = self.embedding_modules
                    lora_request_kwargs["embedding_padding_modules"] = self.embedding_padding_modules
                else:
                    lora_request_kwargs["model_vocab_size"] = self.vocab_size
                if hasattr(self.lora_config, "lora_extra_vocab_size"):
                    lora_request_kwargs["target_embedding_padding"] = (
                        self.vocab_size + self.lora_config.lora_extra_vocab_size
                    )
                if isinstance(lora_request, TensorLoRARequest):
                    lora = self._lora_model_cls.from_lora_tensors(
                        tensors=lora_tensors,
                        **lora_request_kwargs,
                    )
                else:
                    lora = self._lora_model_cls.from_local_checkpoint(
                        lora_path,
                        expected_lora_modules,
                        **lora_request_kwargs,
                    )
            except Exception:
                raise

            if getattr(lora, "extra_vocab_size", 0) > getattr(self.lora_config, "lora_extra_vocab_size", 0):
                raise ValueError(
                    f"LoRA added vocab size {lora.extra_vocab_size} is greater than lora_extra_vocab_size "
                    f"{self.lora_config.lora_extra_vocab_size}."
                )
            return lora

        def do_hijack(target_cls, target_method_name, hooking_method):
            setattr(target_cls, target_method_name, hooking_method)

        do_hijack(LRUCacheWorkerLoRAManager, "_load_adapter", hijack__load_adapter)


def is_version_ge(pkg: str = "vllm", minver: str = "0.7.3"):
    """check if the package version is greater than or equal to the minimum version"""
    return vs.parse(get_version(pkg)) >= vs.parse(minver)


# vLLM releases before BaseLayerWithLoRA.load_weights recurse through the
# ``base_layer`` child. Newer versions delegate directly to that child and
# therefore expect the corresponding inner name.
_HAS_LORA_LOAD_WEIGHTS = False

try:
    from vllm.lora.layers.base import BaseLayerWithLoRA

    _HAS_LORA_LOAD_WEIGHTS = "load_weights" in BaseLayerWithLoRA.__dict__
except ImportError:
    pass


def resolve_weight_name_with_status(model, name: str, model_weight_names: set[str]) -> tuple[str, bool]:
    """Resolve one base-weight refresh name and report live-namespace evidence.

    FSDP/PEFT and vLLM do not always expose the same ``.base_layer``
    namespace. The mapper and packed-module table are used only to determine
    whether a candidate exists; the original unpacked name is returned so
    vLLM's loader remains responsible for stacking packed projections.

    The boolean result is false only when no direct, mapped, packed, or
    loader-routing evidence exists in this model's namespace. Custom vLLM
    loaders may still accept such a name, so callers should surface it rather
    than universally rejecting model-generic synchronization.
    """
    mapper = getattr(model, "hf_to_vllm_mapper", None)
    packed = getattr(model, "packed_modules_mapping", None) or {}
    leaf = name.rsplit(".", 1)[-1]
    is_leaf = leaf in {"weight", "bias"} or leaf.endswith(("_weight", "_bias"))

    def _exists(candidate: str) -> bool:
        if candidate in model_weight_names:
            return True
        if mapper is not None:
            mapped_names = mapper.apply_list([candidate])
            mapped = mapped_names[0] if mapped_names else candidate
            if mapped != candidate and mapped in model_weight_names:
                return True
        if packed and "." in candidate:
            parts = candidate.split(".")
            module_index = -3 if len(parts) >= 3 and parts[-2] == "base_layer" else -2
            if -module_index <= len(parts):
                unpacked_to_owner = {
                    unpacked: owner for owner, unpacked_names in packed.items() for unpacked in unpacked_names
                }
                owner = unpacked_to_owner.get(parts[module_index])
                if owner is not None:
                    owner_parts = parts.copy()
                    owner_parts[module_index] = owner
                    owner_name = ".".join(owner_parts)
                    if owner_name in model_weight_names:
                        return True
                    if mapper is not None:
                        mapped_names = mapper.apply_list([owner_name])
                        mapped = mapped_names[0] if mapped_names else owner_name
                        if mapped != owner_name and mapped in model_weight_names:
                            return True
        return False

    if ".base_layer." in name:
        stripped = name.replace(".base_layer.", ".", 1)
        model_has_base_layer = any(".base_layer." in candidate for candidate in model_weight_names)
        name_exists = _exists(name)
        stripped_exists = _exists(stripped)
        if not model_has_base_layer:
            return stripped, stripped_exists
        if _HAS_LORA_LOAD_WEIGHTS and (name_exists or stripped_exists):
            return stripped, True
        # Released vLLM still has a mixed namespace: LoRA-wrapped text
        # modules recurse through base_layer, while frozen vision modules are
        # ordinary layers. Prefer an exact stripped match for the latter even
        # when another part of the same model contains wrapped parameters.
        if not name_exists and stripped_exists:
            return stripped, True

    if _exists(name):
        return name, True

    # Fused routed experts need the alias routed through their wrapped base
    # module, while leaf parameters follow the ordinary base-layer rule below.
    marker = ".mlp.experts."
    marker_index = name.find(marker)
    if marker_index != -1:
        tail = name[marker_index + len(marker) :]
        expert_base_prefix = name[: marker_index + len(marker)] + "base_layer."
        expert_name = name.replace(marker, marker + "base_layer.", 1)
        expert_owner = {
            "gate_up_proj": "routed_experts.w13_weight",
            "down_proj": "routed_experts.w2_weight",
        }.get(tail)
        expert_owner_name = f"{expert_base_prefix}{expert_owner}" if expert_owner else None
        if tail and ".base_layer." not in tail and not is_leaf:
            if _exists(expert_name) or (expert_owner_name is not None and _exists(expert_owner_name)):
                return expert_name, True

    if ".mlp.experts.base_layer." in name and not is_leaf:
        expert_stripped = name.replace(".base_layer.", ".", 1)
        if _exists(expert_stripped):
            return expert_stripped, True

    if is_leaf and ".base_layer." not in name:
        prefix, leaf_name = name.rsplit(".", 1)
        base_layer_name = f"{prefix}.base_layer.{leaf_name}"
        if _exists(base_layer_name):
            return (name if _HAS_LORA_LOAD_WEIGHTS else base_layer_name), True

    return name, False


def resolve_weight_name(model, name: str, model_weight_names: set[str]) -> str:
    """Resolve a base-weight refresh name against a live vLLM model."""
    return resolve_weight_name_with_status(model, name, model_weight_names)[0]
