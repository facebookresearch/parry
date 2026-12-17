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

"""Select vLLM sleep semantics for colocated training modes."""

from __future__ import annotations


def get_vllm_sleep_level(
    *,
    lora_as_adapter: bool,
    selfplay_lora_mode: str | None,
    is_torch_npu: bool = False,
) -> int:
    """Return the vLLM sleep level that preserves only reusable weights.

    vLLM level 1 offloads model weights to host memory, while level 2 discards
    them. Ordinary adapter training and frozen-base two-LoRA self-play reuse
    the same base weights, so they require level 1. Moving-base self-play
    refreshes the full base before every rollout; retaining another host copy
    is unnecessary and can exhaust node memory for large dense models.
    """

    if is_torch_npu:
        # vllm-ascend does not currently support the sleep-level distinction.
        return 1
    if selfplay_lora_mode == "moving_base_attacker_lora":
        return 2
    return 1 if lora_as_adapter else 2
