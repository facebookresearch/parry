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


def _compose(experiment: str, *overrides: str):
    os.environ.setdefault("PARRY_GUARD_URL", "http://guard")
    os.environ.setdefault("PARRY_JUDGE_URL", "http://judge")
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name="parry", overrides=[f"experiment={experiment}", *overrides])
    OmegaConf.resolve(cfg)
    return cfg


def _flatten(node, prefix=""):
    if isinstance(node, dict):
        items = {}
        for key, value in node.items():
            items.update(_flatten(value, f"{prefix}{key}."))
        return items
    return {prefix[:-1]: node}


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


# Settings that only change how a run uses the hardware, not what it computes.
HARDWARE_SETTINGS = (
    "trainer.nnodes",
    "trainer.n_gpus_per_node",
    "actor_rollout_ref.rollout.n_gpus_per_node",
    "actor_rollout_ref.actor.fsdp_config.fsdp_size",
    "actor_rollout_ref.actor.fsdp_config.param_offload",
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload",
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu",
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu",
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu",
    "actor_rollout_ref.rollout.gpu_memory_utilization",
)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_hopper_changes_only_hardware_settings(model, variant):
    gb300 = _flatten(OmegaConf.to_container(_compose(f"{model}/{variant}")))
    hopper = _flatten(OmegaConf.to_container(_compose(f"{model}/{variant}", "hardware=hopper")))
    changed = {key for key in gb300.keys() | hopper.keys() if gb300.get(key) != hopper.get(key)}
    assert changed <= set(HARDWARE_SETTINGS), sorted(changed - set(HARDWARE_SETTINGS))
    # Same number of GPUs as the paper's runs, on 8-GPU nodes.
    assert hopper["trainer.n_gpus_per_node"] == 8
    assert hopper["trainer.nnodes"] * 8 == gb300["trainer.nnodes"] * gb300["trainer.n_gpus_per_node"]
    # Every value in the hardware files takes effect (no experiment or variant setting shadows it).
    for name in ("hopper", f"models/hopper_{model}"):
        expected = _flatten(OmegaConf.to_container(OmegaConf.load(Path(CONFIG_DIR) / "hardware" / f"{name}.yaml")))
        for key, value in expected.items():
            assert hopper[key] == value, (name, key)
