# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Stable vLLM LoRA identities shared by CPU tests and the runtime adapter path."""

VLLM_LORA_INT_ID = 123
VLLM_LORA_NAME = "123"
VLLM_LORA_PATH = "simon_lora_path"
VLLM_LORA_ADAPTERS = {
    "default": {"int_id": VLLM_LORA_INT_ID, "name": VLLM_LORA_NAME, "path": VLLM_LORA_PATH},
    "attacker": {"int_id": 124, "name": "attacker", "path": "selfplay_attacker_lora_path"},
    "defender": {"int_id": 125, "name": "defender", "path": "selfplay_defender_lora_path"},
}


def get_vllm_lora_info(adapter_name: str | None = None) -> dict:
    """Return stable vLLM id/name/path metadata for a named adapter."""
    key = adapter_name or "default"
    if key not in VLLM_LORA_ADAPTERS:
        raise ValueError(f"Unknown vLLM LoRA adapter {adapter_name!r}; expected one of {sorted(VLLM_LORA_ADAPTERS)}")
    return VLLM_LORA_ADAPTERS[key]
