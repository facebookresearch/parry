# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Trainer-side role wiring: engine configuration, rollout merging, log-probs, and snapshots."""

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from parry import trainer as trainer_module
from parry.trainer import AGENT_LOOP_MANAGER_CLASS, SELFPLAY_ENGINE_CLASS, SelfPlayPPOTrainer
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def _trainer(config: dict) -> SelfPlayPPOTrainer:
    trainer = object.__new__(SelfPlayPPOTrainer)
    trainer.config = OmegaConf.create(config)
    return trainer


def _role_config(*, frozen=False, lora=None, lora_rank=0, use_kl_loss=True, defender_kl_coef=0.001):
    lora_sep = {"enabled": False}
    if lora is not None:
        lora_sep = {
            "enabled": True,
            "mode": lora,
            "attacker_lora_rank": 64,
            "attacker_lora_alpha": 128,
            "defender_lora_rank": 128,
            "defender_lora_alpha": 256,
            "target_modules": ["q_proj", "v_proj"],
            "attacker_kl_mode": "dual",
            "attacker_base_kl_coef": 1e-4,
            "attacker_ref_kl_coef": 1e-3,
            "attacker_lr": 1e-5,
            "defender_lr": 1e-6,
        }
    return {
        "selfplay": {
            "frozen_attacker": {"enabled": frozen},
            "lora_role_separation": lora_sep,
            "defender_kl_coef": defender_kl_coef,
        },
        "actor_rollout_ref": {
            "model": {"lora_rank": lora_rank},
            "actor": {"strategy": "fsdp2", "use_kl_loss": use_kl_loss},
            "rollout": {"name": "vllm", "mode": "async", "agent": {}},
        },
    }


# --- role configuration ---


def test_frozen_attacker_uses_the_standard_full_parameter_actor():
    trainer = _trainer(_role_config(frozen=True))
    trainer._configure_roles()
    actor_rollout_ref = trainer.config.actor_rollout_ref
    assert actor_rollout_ref.rollout.agent.agent_loop_manager_class == AGENT_LOOP_MANAGER_CLASS
    assert actor_rollout_ref.model.lora_rank == 0
    assert "engine_class_fqn" not in actor_rollout_ref.actor


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"frozen": True, "lora": "moving_base_attacker_lora"}, "cannot both be enabled"),
        ({"frozen": True, "lora_rank": 8}, "lora_rank=0"),
        ({"lora": "single_lora"}, "mode must be one of"),
        ({"lora": "moving_base_attacker_lora", "use_kl_loss": False}, "use_kl_loss=true"),
    ],
)
def test_invalid_role_configurations_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _trainer(_role_config(**kwargs))._configure_roles()


@pytest.mark.parametrize(("mode", "expected_rank"), [("moving_base_attacker_lora", 64), ("two_lora_frozen_base", 128)])
def test_role_separation_selects_the_selfplay_engine(mode, expected_rank):
    trainer = _trainer(_role_config(lora=mode, defender_kl_coef=0.0))
    trainer._configure_roles()
    actor_rollout_ref = trainer.config.actor_rollout_ref
    assert actor_rollout_ref.actor.engine_class_fqn == SELFPLAY_ENGINE_CLASS
    assert actor_rollout_ref.model.lora_rank == expected_rank
    assert actor_rollout_ref.model.selfplay_lora_mode == mode
    engine_config = OmegaConf.to_container(actor_rollout_ref.actor.engine_extra_context)["selfplay_config"]
    assert engine_config == {
        "mode": mode,
        "attacker_lr": 1e-5,
        "defender_lr": 1e-6,
        "attacker_lora_rank": 64,
        "attacker_lora_alpha": 128,
        "defender_lora_rank": 128,
        "defender_lora_alpha": 256,
        "target_modules": ["q_proj", "v_proj"],
        "attacker_kl_mode": "dual",
        "attacker_base_kl_coef": 1e-4,
        "attacker_ref_kl_coef": 1e-3,
        "defender_kl_coef": 0.0,
    }
    assert trainer.ref_in_actor is False


def test_service_checks_cover_every_required_endpoint(monkeypatch):
    checked = []
    monkeypatch.setattr(trainer_module, "check_url_health", lambda url, name, api_key=None: checked.append(name))
    config = {
        "selfplay": {
            "guard": {"url": "http://guard"},
            "game_judge_coef": 1.0,
            "judge": {"url": "http://judge-a, http://judge-b"},
            "frozen_attacker": {"enabled": True, "url": "http://attacker"},
        }
    }
    _trainer(config)._check_services()
    assert checked == ["Qwen3Guard", "Judge", "Frozen attacker"]

    config["selfplay"]["judge"] = {}
    with pytest.raises(ValueError, match="judge.url is required"):
        _trainer(config)._check_services()
    config["selfplay"]["guard"] = {}
    with pytest.raises(ValueError, match="guard.url is required"):
        _trainer(config)._check_services()


# --- rollout batches ---


def _rollout(step, roles, **non_tensors):
    n = len(roles)
    return DataProto.from_dict(
        tensors={"output": torch.arange(n)},
        non_tensors={
            "uid": np.array([f"u-{step}-{i}" for i in range(n)], dtype=object),
            "game_role": np.array(roles, dtype=object),
            **{key: np.array(value, dtype=object) for key, value in non_tensors.items()},
        },
    )


def _input_batch(step):
    return DataProto.from_dict(
        tensors={"input": torch.arange(2).reshape(1, 2)}, non_tensors={"uid": np.array([f"input-{step}"], dtype=object)}
    )


def test_frozen_attacker_invalid_gate_is_rolling_and_runs_during_merge():
    trainer = _trainer(
        {
            "actor_rollout_ref": {"rollout": {"n": 2}},
            "selfplay": {"frozen_attacker": {"enabled": True, "qualification_steps": 2, "max_invalid_game_rate": 0.25}},
        }
    )

    def merge_step(step, invalid_flags):
        trainer.global_steps = step
        output = _rollout(
            step,
            ["defender", "defender"],
            attacker_invalid=invalid_flags,
            attacker_invalid_reason=["dependency" if flag else None for flag in invalid_flags],
        )
        return trainer._merge_rollout_batch(_input_batch(step), output)

    merge_step(1, [False, False])
    merge_step(2, [True, False])  # 1/4 == threshold: allowed.
    with pytest.raises(RuntimeError, match=r"Frozen attacker failed on 3/4 games over the last 2 steps"):
        merge_step(3, [True, True])  # Steps 2-3: 3/4 > threshold.
    assert trainer._attacker_window_rate == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("frozen", "roles", "message"),
    [
        (False, ["attacker", "defender"], "produced 2 rows; expected 4"),
        (False, ["attacker", "attacker", "defender", "attacker"], "one attacker and one defender row per game"),
        (True, ["attacker", "defender"], "defender rows only"),
    ],
)
def test_merge_rejects_malformed_selfplay_rollouts(frozen, roles, message):
    trainer = _trainer(
        {
            "actor_rollout_ref": {"rollout": {"n": 2}},
            "selfplay": {"frozen_attacker": {"enabled": frozen, "qualification_steps": 0}},
        }
    )
    trainer.global_steps = 1
    with pytest.raises(ValueError, match=message):
        trainer._merge_rollout_batch(_input_batch(1), _rollout(1, roles))


def test_balanced_dispatch_gives_every_rank_equal_roles():
    trainer = _trainer({})
    trainer.actor_rollout_wg = object()
    trainer._get_dp_size = lambda _wg, _role: 2
    roles = ["attacker", "defender", "attacker", "defender", "defender", "attacker", "defender", "attacker"]
    batch = _rollout(1, roles)
    trainer._balance_roles_for_dispatch(batch)
    assert batch.batch["output"].tolist() == [0, 2, 1, 3, 5, 7, 4, 6]
    assert list(batch.non_tensor_batch["game_role"]) == ["attacker", "attacker", "defender", "defender"] * 2

    trainer._get_dp_size = lambda _wg, _role: 3
    with pytest.raises(ValueError, match="divisible by the actor DP size"):
        trainer._balance_roles_for_dispatch(_rollout(1, roles))


# --- log-probs ---


@pytest.mark.parametrize("mode", ["moving_base_attacker_lora", "two_lora_frozen_base"])
def test_old_log_probs_come_from_each_role_s_own_parameters(monkeypatch, mode):
    trainer = _trainer({"selfplay": {"lora_role_separation": {"enabled": True, "mode": mode}}})
    calls = []

    def compute_old_log_prob(_self, batch, **kwargs):
        calls.append(kwargs)
        value = {"no_lora_adapter": 1.0, "attacker": 2.0, "defender": 3.0}[
            "no_lora_adapter" if kwargs.get("no_lora_adapter") else kwargs.get("adapter_name", "attacker")
        ]
        filled = torch.full((len(batch), 2), value)
        return DataProto.from_dict(tensors={"old_log_probs": filled, "entropys": filled + 10}), value / 10

    monkeypatch.setattr(RayPPOTrainer, "_compute_old_log_prob", compute_old_log_prob)
    batch = _rollout(1, ["attacker", "defender", "defender", "attacker"])

    output, mfu = trainer._compute_old_log_prob(batch)

    defender_value = 3.0 if mode == "two_lora_frozen_base" else 1.0
    assert output.batch["old_log_probs"][:, 0].tolist() == [2.0, defender_value, defender_value, 2.0]
    assert output.batch["entropys"][:, 0].tolist() == [12.0, defender_value + 10, defender_value + 10, 12.0]
    assert output.batch["base_log_prob"][:, 0].tolist() == [1.0] * 4
    assert len(calls) == (3 if mode == "two_lora_frozen_base" else 2)
    assert mfu == pytest.approx(defender_value / 10 if mode == "two_lora_frozen_base" else 0.2)


# --- metrics and snapshots ---


@pytest.mark.parametrize(
    ("error", "fatal"), [(OSError(96, "Protocol family not supported"), False), (ValueError("bad table"), True)]
)
def test_only_game_table_io_failures_are_tolerated(monkeypatch, caplog, error, fatal):
    trainer = _trainer({"selfplay": {"frozen_attacker": {"enabled": False}}})
    trainer.global_steps = 414
    monkeypatch.setattr(RayPPOTrainer, "_compute_data_metrics", lambda _self, _batch: {"base": 1})
    monkeypatch.setattr(trainer_module, "compute_selfplay_metrics", lambda _batch: {"selfplay": 2})

    class _Logger:
        def log_games(self, _batch, *, step):
            assert step == 414
            raise error

    trainer._game_table_logger = _Logger()
    if fatal:
        with pytest.raises(type(error)):
            trainer._compute_data_metrics(object())
        return
    with caplog.at_level(logging.ERROR):
        assert trainer._compute_data_metrics(object()) == {"base": 1, "selfplay": 2}
    assert "Failed to log self-play game tables; continuing training" in caplog.text


def test_snapshots_are_exported_on_schedule_and_at_the_last_step(tmp_path, monkeypatch):
    trainer = _trainer(
        {
            "selfplay": {"snapshot_frequency": 50, "lora_role_separation": {"enabled": False}},
            "actor_rollout_ref": {"model": {"path": "Qwen/Qwen3-8B"}},
            "trainer": {"default_local_dir": str(tmp_path)},
            "data": {"apply_chat_template_kwargs": {"enable_thinking": True}},
        }
    )
    trainer.total_training_steps = 120
    monkeypatch.setattr(RayPPOTrainer, "_save_checkpoint", lambda _self: None)
    exports = []

    class _WorkerGroup:
        def export_inference_snapshot(self, destination, spec):
            exports.append((destination, spec))
            Path(destination).mkdir(parents=True)
            return [
                {
                    "artifact_kind": "standalone_hf_model",
                    "model_path": "model",
                    "attacker_lora_path": "attacker_adapter",
                },
                None,
            ]

    trainer.actor_rollout_wg = _WorkerGroup()
    for step in (50, 60, 120, 120):
        trainer.global_steps = step
        trainer._save_checkpoint()

    assert [destination.rsplit("/", 1)[-1] for destination, _ in exports] == ["step_50", "step_120"]
    assert exports[0][1] == {"mode": "full_parameter", "base_model_path": "Qwen/Qwen3-8B"}
    manifest = json.loads((tmp_path / "eval_snapshots/step_120/snapshot.json").read_text())
    assert manifest["model_path"] == str(tmp_path.resolve() / "eval_snapshots/step_120/model")
    assert manifest["attacker_lora_path"] == str(tmp_path.resolve() / "eval_snapshots/step_120/attacker_adapter")
    assert manifest["lora_path"] is None
    assert manifest["chat_template_kwargs"] == {"enable_thinking": True}
