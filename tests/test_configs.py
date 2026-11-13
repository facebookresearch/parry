# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Every experiment composes, and the settings that differ across paper runs are what the runs used."""

import os
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "parry" / "config")
MODELS = ["qwen3_8b", "qwen35_9b", "qwen38_27b"]
VARIANTS = ["shared", "shared_1turn", "split", "frozen_self", "frozen_qwen35_397b", "frozen_deepseek_v4"]


def _compose(experiment: str):
    os.environ.setdefault("PARRY_GUARD_URL", "http://guard")
    os.environ.setdefault("PARRY_JUDGE_URL", "http://judge")
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="parry", overrides=[f"experiment={experiment}"])
    OmegaConf.resolve(cfg)
    return cfg


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_experiment_settings(model, variant):
    cfg = _compose(f"{model}/{variant}")
    sp = cfg.selfplay
    assert cfg.trainer.experiment_name == f"{model}-{variant}"
    assert sp.prompt_version == ("v2" if model == "qwen38_27b" else "v1")
    assert cfg.trainer.total_training_steps == (200 if model == "qwen38_27b" else 400)
    assert sp.max_turns == (2 if variant == "shared_1turn" else 6)
    # The paper's seed-42 runs shuffle the seed prompts with data.seed=42.
    assert cfg.data.shuffle and cfg.data.seed == 42
    frozen = variant.startswith("frozen")
    assert sp.frozen_attacker.enabled == frozen
    assert sp.lora_role_separation.enabled == (not frozen)
    expected_defender_kl = 0.0 if (model == "qwen3_8b" and not frozen) else 0.001
    assert sp.defender_kl_coef == expected_defender_kl
    assert cfg.actor_rollout_ref.actor.kl_loss_coef == expected_defender_kl
    if variant in ("shared", "shared_1turn"):
        assert sp.lora_role_separation.mode == "moving_base_attacker_lora"
        assert sp.lora_role_separation.attacker_kl_mode == ("base_drift" if model == "qwen38_27b" else "dual")
    if variant == "split":
        assert sp.lora_role_separation.mode == "two_lora_frozen_base"
        assert sp.lora_role_separation.defender_lr == 1e-5
    if model == "qwen38_27b":
        assert cfg.data.apply_chat_template_kwargs.reasoning_effort == "low"
    if frozen:
        assert sp.frozen_attacker.temperature == 1.0 and sp.frozen_attacker.top_p == 1.0
