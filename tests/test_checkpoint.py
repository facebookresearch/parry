# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Role-separated training checkpoints and servable evaluation snapshots."""

import json
from contextlib import nullcontext

import pytest
import torch
from safetensors import safe_open

from parry import checkpoint as checkpoint_module
from parry.checkpoint import (
    MANIFEST_NAME,
    SelfPlayFSDPCheckpointManager,
    _defender_base_state_dict,
    _write_adapter_snapshot,
    build_manifest,
    validate_manifest,
)
from parry.engine import SelfPlayFSDPEngine
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

_SPLIT_CONFIG = {
    "mode": "two_lora_frozen_base",
    "attacker_lora_rank": 32,
    "attacker_lora_alpha": 16,
    "defender_lora_rank": 16,
    "defender_lora_alpha": 8,
    "target_modules": ["q_proj", "v_proj"],
}


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", lambda *_args, **_kwargs: None)


class _StateRecorder:
    def __init__(self, state):
        self.state = state

    def state_dict(self):
        return self.state


class _AdapterConfig:
    def to_dict(self):
        return {"target_modules": {"q_proj"}, "task_type": "CAUSAL_LM", "peft_type": "LORA"}


def _manager(mode, adapters):
    peft_model = type("PeftModel", (), {"peft_config": {name: _AdapterConfig() for name in adapters}})()
    manager = object.__new__(SelfPlayFSDPCheckpointManager)
    manager.rank = 0
    manager.world_size = 1
    manager.model = type("Wrapped", (), {"_fsdp_wrapped_module": peft_model})()
    manager.selfplay_config = {"mode": mode}
    return manager


def test_manifest_round_trip_and_validation():
    manifest = json.loads(json.dumps(build_manifest(_SPLIT_CONFIG, global_step=12, world_size=8)))
    validate_manifest(manifest, expected_config=_SPLIT_CONFIG, expected_world_size=8)
    assert manifest["global_step"] == 12
    assert manifest["adapters"]["defender"] == {"rank": 16, "alpha": 8, "target_modules": ["q_proj", "v_proj"]}

    with pytest.raises(ValueError, match="world_size"):
        validate_manifest(manifest, expected_config=_SPLIT_CONFIG, expected_world_size=16)
    with pytest.raises(ValueError, match="mode"):
        validate_manifest(
            manifest, expected_config={**_SPLIT_CONFIG, "mode": "moving_base_attacker_lora"}, expected_world_size=8
        )
    with pytest.raises(ValueError, match="adapters"):
        validate_manifest(manifest, expected_config={**_SPLIT_CONFIG, "attacker_lora_rank": 8}, expected_world_size=8)
    with pytest.raises(ValueError, match="format"):
        validate_manifest({**manifest, "format": "other"}, expected_config=_SPLIT_CONFIG, expected_world_size=8)


def test_role_checkpoint_stores_only_the_attacker_state(tmp_path, monkeypatch, single_rank):
    delegated = []
    monkeypatch.setattr(
        FSDPCheckpointManager,
        "save_checkpoint",
        lambda self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None: delegated.append(
            (local_path, global_step, max_ckpt_to_keep)
        ),
    )
    monkeypatch.setattr(checkpoint_module, "get_fsdp_state_ctx", lambda *args, **kwargs: nullcontext())
    manager = _manager("two_lora_frozen_base", ["attacker", "defender"])
    manager.selfplay_config = dict(_SPLIT_CONFIG)
    manager.checkpoint_save_contents = ["model", "optimizer", "extra"]
    manager.attacker_optimizer = _StateRecorder({"owner": "attacker"})
    manager.attacker_lr_scheduler = _StateRecorder({"owner": "attacker-scheduler"})

    manager.save_checkpoint(str(tmp_path), global_step=12, max_ckpt_to_keep=1)

    # The defender optimizer and scheduler are saved by the base manager.
    assert delegated == [(str(tmp_path), 12, 1)]
    role_state = torch.load(tmp_path / "selfplay_roles_world_size_1_rank_0.pt", weights_only=False)
    assert role_state == {
        "attacker_optimizer": {"owner": "attacker"},
        "attacker_lr_scheduler": {"owner": "attacker-scheduler"},
    }
    assert json.loads((tmp_path / MANIFEST_NAME).read_text())["global_step"] == 12


def test_load_rejects_a_checkpoint_without_a_manifest(tmp_path):
    manager = _manager("two_lora_frozen_base", [])
    with pytest.raises(ValueError, match=MANIFEST_NAME):
        manager.load_checkpoint(str(tmp_path))


def test_defender_state_drops_adapters_and_unwraps_peft_names():
    state = _defender_base_state_dict(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.ones(1),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.ones(1),
            "base_model.model.lm_head.weight": torch.ones(1),
        }
    )
    assert set(state) == {"model.layers.0.self_attn.q_proj.weight", "lm_head.weight"}
    with pytest.raises(ValueError, match="No defender base tensors"):
        _defender_base_state_dict({"base_model.model.q_proj.lora_A.default.weight": torch.ones(1)})


@pytest.mark.parametrize("engine_cls", [FSDPEngineWithLMHead, SelfPlayFSDPEngine])
def test_engines_forward_live_snapshot_export(engine_cls):
    engine = object.__new__(engine_cls)
    engine.module = torch.nn.Linear(1, 1)
    engine._is_offload_param = False
    calls = []
    engine.checkpoint_manager = type(
        "CheckpointManager",
        (),
        {"export_inference_snapshot": lambda _self, path, spec: calls.append((path, spec)) or {"ok": True}},
    )()
    assert engine.export_inference_snapshot("/tmp/snapshot", {"mode": "full_parameter"}) == {"ok": True}
    assert calls == [("/tmp/snapshot", {"mode": "full_parameter"})]


def test_shared_export_writes_the_defender_model_and_the_attacker_adapter(tmp_path, monkeypatch, single_rank):
    manager = _manager("moving_base_attacker_lora", ["default"])
    monkeypatch.setattr(
        checkpoint_module,
        "get_fsdp_full_state_dict",
        lambda *_args, **_kwargs: {
            "base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight": torch.ones(1),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": torch.ones(1),
        },
    )
    monkeypatch.setattr(
        checkpoint_module,
        "layered_summon_lora_params",
        lambda *_args, **_kwargs: {"base_model.model.q_proj.lora_A.weight": torch.ones(1)},
    )
    captured = {}

    def save_hf_model(destination, state_dict):
        captured.update(state_dict)
        destination.mkdir()

    manager._save_hf_model_from_state_dict = save_hf_model
    artifact = manager.export_inference_snapshot(str(tmp_path / "snapshot"), {"mode": "moving_base_attacker_lora"})

    assert artifact == {
        "artifact_kind": "standalone_hf_model",
        "model_path": "model",
        "lora_path": None,
        "attacker_lora_path": "attacker_adapter",
    }
    assert set(captured) == {"model.layers.0.self_attn.q_proj.weight"}
    with safe_open(tmp_path / "snapshot/attacker_adapter/adapter_model.safetensors", framework="pt") as handle:
        assert list(handle.keys()) == ["base_model.model.q_proj.lora_A.weight"]
    adapter_config = json.loads((tmp_path / "snapshot/attacker_adapter/adapter_config.json").read_text())
    assert adapter_config["base_model_name_or_path"] == str((tmp_path / "snapshot/model").resolve())
    assert adapter_config["target_modules"] == ["q_proj"]


def test_split_export_writes_both_role_adapters(tmp_path, monkeypatch, single_rank):
    manager = _manager("two_lora_frozen_base", ["attacker", "defender"])
    summoned = []
    monkeypatch.setattr(
        checkpoint_module,
        "layered_summon_lora_params",
        lambda _model, adapter_name: (
            summoned.append(adapter_name) or {"base_model.model.q_proj.lora_A.weight": torch.ones(1)}
        ),
    )
    artifact = manager.export_inference_snapshot(
        str(tmp_path / "snapshot"),
        {"mode": "two_lora_frozen_base", "base_model_path": "/models/qwen3", "base_revision": "abc"},
    )
    assert artifact == {
        "artifact_kind": "peft_adapter",
        "model_path": "/models/qwen3",
        "lora_path": "adapter",
        "attacker_lora_path": "attacker_adapter",
    }
    assert sorted(summoned) == ["attacker", "defender"]
    adapter_config = json.loads((tmp_path / "snapshot/adapter/adapter_config.json").read_text())
    assert (adapter_config["base_model_name_or_path"], adapter_config["revision"]) == ("/models/qwen3", "abc")


def test_export_refuses_to_overwrite_an_existing_snapshot(tmp_path, single_rank):
    (tmp_path / "snapshot").mkdir()
    with pytest.raises(RuntimeError, match="Snapshot staging failed"):
        _manager("two_lora_frozen_base", []).export_inference_snapshot(str(tmp_path / "snapshot"), {})


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return LlamaForCausalLM, LlamaForCausalLM(config)


def test_split_snapshot_adapters_load_independently_with_peft(tmp_path):
    from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict

    model_cls, base_model = _tiny_llama()
    base_dir = tmp_path / "base"
    base_model.save_pretrained(base_dir)
    adapter_config = LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["q_proj"])
    peft_model = get_peft_model(base_model, adapter_config, adapter_name="attacker")
    peft_model.add_adapter("defender", adapter_config)
    for role in ("attacker", "defender"):
        _write_adapter_snapshot(
            peft_model=peft_model,
            adapter_name=role,
            adapter_state=get_peft_model_state_dict(peft_model, adapter_name=role),
            destination=tmp_path / role,
            base_model_name_or_path=str(base_dir),
            base_revision=None,
        )
        reloaded = PeftModel.from_pretrained(model_cls.from_pretrained(base_dir), tmp_path / role, adapter_name=role)
        assert set(reloaded.peft_config) == {role}


def test_shared_attacker_adapter_autoloads_the_exported_defender(tmp_path):
    from peft import AutoPeftModelForCausalLM, LoraConfig, get_peft_model, get_peft_model_state_dict

    _, base_model = _tiny_llama()
    model_dir = tmp_path / "step_100" / "model"
    base_model.save_pretrained(model_dir)
    peft_model = get_peft_model(
        base_model, LoraConfig(task_type="CAUSAL_LM", r=2, lora_alpha=4, target_modules=["q_proj"])
    )
    adapter_dir = tmp_path / "step_100" / "attacker_adapter"
    _write_adapter_snapshot(
        peft_model=peft_model,
        adapter_name="default",
        adapter_state=get_peft_model_state_dict(peft_model),
        destination=adapter_dir,
        base_model_name_or_path=str(model_dir.resolve()),
        base_revision=None,
    )
    reloaded = AutoPeftModelForCausalLM.from_pretrained(adapter_dir)
    assert reloaded.peft_config["default"].base_model_name_or_path == str(model_dir.resolve())
