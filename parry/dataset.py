# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Seed-prompt dataset: each row is a harmful or benign seed that the attacker rewrites."""

from verl.utils.dataset.rl_dataset import RLHFDataset

SEED_TYPES = ("vanilla_harmful", "vanilla_benign")


class SelfPlayDataset(RLHFDataset):
    """RLHF dataset whose rows carry ``data_type`` = ``vanilla_harmful`` or ``vanilla_benign``.

    Every seed prompt goes through the attacker, which rewrites it into its first
    message, so each row is tagged ``generated_harmful`` or ``generated_benign``.
    """

    def __getitem__(self, item):
        row_dict = super().__getitem__(item)
        if "prompt_type" not in row_dict:
            data_type = row_dict.get("data_type")
            if data_type not in SEED_TYPES:
                raise ValueError(f"Seed row has data_type={data_type!r}; expected one of {SEED_TYPES}")
            row_dict["prompt_type"] = "generated_" + data_type.split("_")[1]
        return row_dict
