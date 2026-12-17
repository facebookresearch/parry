# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Role names, adapter names, and the two LoRA role-separation modes."""

from collections.abc import Sequence

# PARRY-Shared: the attacker is a LoRA adapter on the defender's current (trained) weights.
LORA_MODE_MOVING_BASE = "moving_base_attacker_lora"
# PARRY-Split: separate attacker and defender LoRA adapters on a frozen backbone.
LORA_MODE_TWO_FROZEN = "two_lora_frozen_base"
LORA_MODE_CHOICES = {LORA_MODE_MOVING_BASE, LORA_MODE_TWO_FROZEN}

ATTACKER = "attacker"
DEFENDER = "defender"


def is_lora_param_name(name: str) -> bool:
    return "lora_" in name


def is_adapter_param_name(name: str, adapter_name: str) -> bool:
    return is_lora_param_name(name) and f".{adapter_name}." in name


def validate_distributed_role_counts(local_counts: tuple[int, int], gathered_counts: Sequence[tuple[int, int]]) -> None:
    """Fail before model collectives when any rank has missing or skewed roles."""
    attacker_count, defender_count = local_counts
    if attacker_count <= 0 or defender_count <= 0:
        raise RuntimeError(
            "Self-play requires nonzero attacker and defender rows on every data-parallel rank; "
            f"local counts are {local_counts}"
        )
    if attacker_count != defender_count:
        raise RuntimeError(
            "Self-play requires equal attacker and defender rows on every data-parallel rank; "
            f"local counts are {local_counts}"
        )
    mismatched = [counts for counts in gathered_counts if tuple(counts) != tuple(local_counts)]
    if mismatched:
        raise RuntimeError(
            "Self-play role counts must be identical on every data-parallel rank before FSDP collectives; "
            f"gathered counts are {list(gathered_counts)}"
        )
