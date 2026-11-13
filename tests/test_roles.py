# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Adapter naming and role-count invariants shared by the engine and the rollout."""

import pytest

from parry.roles import (
    ATTACKER,
    DEFENDER,
    is_adapter_param_name,
    is_lora_param_name,
    validate_distributed_role_counts,
)
from verl.workers.rollout.lora_utils import VLLM_LORA_ADAPTERS, get_vllm_lora_info


def test_adapter_param_names_match_the_named_adapter_only():
    attacker_param = "base_model.model.layers.0.q_proj.lora_A.attacker.weight"
    defender_param = "base_model.model.layers.0.q_proj.lora_A.defender.weight"
    base_param = "base_model.model.layers.0.q_proj.base_layer.weight"
    assert is_lora_param_name(attacker_param)
    assert is_adapter_param_name(attacker_param, ATTACKER)
    assert not is_adapter_param_name(attacker_param, DEFENDER)
    assert is_adapter_param_name(defender_param, DEFENDER)
    assert not is_lora_param_name(base_param)
    assert not is_adapter_param_name("model.attacker.dense.weight", ATTACKER)


def test_vllm_lora_adapter_ids_are_distinct():
    int_ids = [adapter["int_id"] for adapter in VLLM_LORA_ADAPTERS.values()]
    assert len(int_ids) == len(set(int_ids))
    assert get_vllm_lora_info(ATTACKER)["int_id"] != get_vllm_lora_info(DEFENDER)["int_id"]
    assert get_vllm_lora_info(None) is VLLM_LORA_ADAPTERS["default"]
    with pytest.raises(ValueError, match="Unknown vLLM LoRA adapter"):
        get_vllm_lora_info("observer")


def test_distributed_role_counts_require_nonzero_equal_counts_on_every_rank():
    validate_distributed_role_counts((2, 2), [(2, 2), (2, 2)])
    with pytest.raises(RuntimeError, match="nonzero"):
        validate_distributed_role_counts((0, 2), [(0, 2), (0, 2)])
    with pytest.raises(RuntimeError, match="equal attacker and defender"):
        validate_distributed_role_counts((2, 1), [(2, 1), (2, 1)])
    with pytest.raises(RuntimeError, match="identical"):
        validate_distributed_role_counts((2, 2), [(2, 2), (1, 1)])
