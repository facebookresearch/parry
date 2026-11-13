# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Update order, KL routing, and the attacker KL-anchor refresh of the self-play engine."""

from contextlib import contextmanager, nullcontext

import pytest
import torch
from tensordict import TensorDict

from parry.engine import SelfPlayFSDPEngine
from verl.trainer.ppo.core_algos import kl_penalty
from verl.utils import tensordict_utils as tu
from verl.workers.config.actor import ActorConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.utils import losses

_VALID_CONFIG = {
    "mode": "moving_base_attacker_lora",
    "attacker_kl_mode": "base_drift",
    "attacker_base_kl_coef": 1e-4,
    "attacker_ref_kl_coef": 0.0,
    "defender_kl_coef": 1e-3,
}


def _engine(
    *, mode="moving_base_attacker_lora", kl_mode="base_drift", base_coef=1e-3, ref_coef=1e-4, defender_coef=0.0
):
    engine = object.__new__(SelfPlayFSDPEngine)
    engine.selfplay_mode = mode
    engine.selfplay_config = {
        "attacker_kl_mode": kl_mode,
        "attacker_base_kl_coef": base_coef,
        "attacker_ref_kl_coef": ref_coef,
        "defender_kl_coef": defender_coef,
    }
    engine.get_data_parallel_size = lambda: 1
    engine._validate_role_counts = lambda roles: ([0], [1])
    return engine


def _batch():
    data = TensorDict(
        {
            "prompts": torch.tensor([[1, 2], [5, 6]]),
            "responses": torch.tensor([[3, 4, 0], [7, 8, 9]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
            "old_log_probs": torch.tensor([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]]),
            "base_log_prob": torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor_data(data, "game_role", ["attacker", "defender"])
    return data


def _record_role_updates(engine, events):
    def refresh(batch, indices):
        events.append("refresh")
        updated = batch["base_log_prob"].clone()
        updated[indices] = 9.0
        batch["base_log_prob"] = updated

    def train_role(batch, *, role, indices, loss_function):
        events.append(role)
        if role == "attacker" and engine.selfplay_mode == "moving_base_attacker_lora":
            assert batch["base_log_prob"][0].tolist() == [9.0, 9.0, 9.0]
            assert batch["old_log_probs"][0].tolist() == [10.0, 10.0, 10.0]
        return {"loss": [float(len(events))], "metrics": {"pg_loss": role}}

    engine._refresh_attacker_base_log_prob = refresh
    engine._role_train_batch = train_role


@pytest.mark.parametrize("kl_mode", ["base_drift", "dual"])
def test_shared_refreshes_the_attacker_anchor_after_the_defender_update(kl_mode):
    engine = _engine(kl_mode=kl_mode)
    events: list[str] = []
    _record_role_updates(engine, events)
    output = engine.train_batch(_batch(), loss_function=None)
    assert events == ["defender", "refresh", "attacker"]
    assert output["metrics"] == {"train/defender/pg_loss": "defender", "train/attacker/pg_loss": "attacker"}
    assert len(output["loss"]) == 2


def test_split_keeps_the_frozen_backbone_anchor():
    engine = _engine(mode="two_lora_frozen_base")
    events: list[str] = []
    _record_role_updates(engine, events)
    engine.train_batch(_batch(), loss_function=None)
    assert events == ["defender", "attacker"]


def test_refresh_replaces_attacker_rows_with_no_adapter_eval_log_probs(monkeypatch):
    engine = _engine()
    engine.module = torch.nn.Linear(1, 1)
    engine.module.train()
    events: list[str] = []

    @contextmanager
    def disable_adapter():
        events.append("disable-enter")
        try:
            yield
        finally:
            events.append("disable-exit")

    def infer_batch(self, data, loss_function=None):
        assert not self.module.training
        assert loss_function is None
        assert tu.get_non_tensor_data(data, "calculate_entropy", None) is False
        events.append("infer")
        log_probs = torch.nested.as_nested_tensor([torch.tensor([10.0, 20.0, 30.0, 40.0])], layout=torch.jagged)
        return {"model_output": {"log_probs": log_probs}}

    engine.disable_adapter = disable_adapter
    monkeypatch.setattr(FSDPEngineWithLMHead, "infer_batch", infer_batch)
    data = _batch()

    engine._refresh_attacker_base_log_prob(data, [0])

    assert data["base_log_prob"].tolist() == [[20.0, 30.0, 0.0], [2.0, 2.0, 2.0]]
    assert data["old_log_probs"].tolist() == [[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]]
    assert events == ["disable-enter", "infer", "disable-exit"]
    assert engine.module.training


def test_refresh_requires_a_base_log_prob_column():
    data = TensorDict({"old_log_probs": torch.zeros(2, 3)}, batch_size=[2])
    with pytest.raises(KeyError, match="base_log_prob"):
        _engine()._refresh_attacker_base_log_prob(data, [0])


def _capture_role_settings(monkeypatch, engine, role):
    class Optimizer:
        def zero_grad(self, *, set_to_none):
            assert set_to_none

    contexts: list[str] = []
    engine.attacker_optimizer = Optimizer()
    engine.defender_optimizer = Optimizer()
    engine.optimizer = original = object()
    engine.adapter_context = lambda name: contexts.append(f"adapter:{name}") or nullcontext()
    engine.disable_adapter = lambda: contexts.append("disable") or nullcontext()
    engine._role_parameter_context = lambda _role: nullcontext()
    captured = {}

    def train_batch(self, data, loss_function):
        captured["optimizer"] = self.optimizer
        captured["settings"] = tuple(
            tu.get_non_tensor_data(data, key, None)
            for key in ("kl_loss_coef", "kl_ref_key", "aux_kl_loss_coef", "aux_kl_ref_key")
        )
        captured["rows"] = data.batch_size[0]
        return {"loss": [], "metrics": {}}

    monkeypatch.setattr(FSDPEngineWithLMHead, "train_batch", train_batch)
    data = TensorDict({"dummy": torch.arange(2)}, batch_size=[2])
    engine._role_train_batch(data, role=role, indices=[0], loss_function=None)
    assert engine.optimizer is original
    return captured, contexts


@pytest.mark.parametrize(
    ("kl_mode", "expected"),
    [
        ("base_drift", (1e-3, "base_log_prob", None, None)),
        ("dual", (1e-3, "base_log_prob", 1e-4, "ref_log_prob")),
    ],
)
def test_attacker_kl_mode_routes_the_expected_loss_terms(monkeypatch, kl_mode, expected):
    engine = _engine(kl_mode=kl_mode)
    captured, contexts = _capture_role_settings(monkeypatch, engine, "attacker")
    assert captured["settings"] == expected
    assert captured["optimizer"] is engine.attacker_optimizer
    assert captured["rows"] == 1
    assert contexts == ["adapter:default"]


@pytest.mark.parametrize(
    ("mode", "expected_context"),
    [("moving_base_attacker_lora", "disable"), ("two_lora_frozen_base", "adapter:defender")],
)
def test_defender_uses_its_own_kl_and_parameters(monkeypatch, mode, expected_context):
    engine = _engine(mode=mode, kl_mode="dual", defender_coef=1e-3)
    captured, contexts = _capture_role_settings(monkeypatch, engine, "defender")
    assert captured["settings"] == (1e-3, "ref_log_prob", None, None)
    assert captured["optimizer"] is engine.defender_optimizer
    assert contexts == [expected_context]


def test_split_attacker_trains_the_named_attacker_adapter(monkeypatch):
    engine = _engine(mode="two_lora_frozen_base")
    _, contexts = _capture_role_settings(monkeypatch, engine, "attacker")
    assert contexts == ["adapter:attacker"]


def test_rollout_hooks_follow_the_mode():
    assert _engine().get_rollout_adapter_names() == [None]
    assert _engine().refresh_rollout_base_every_step() is True
    split = _engine(mode="two_lora_frozen_base")
    assert split.get_rollout_adapter_names() == ["attacker", "defender"]
    assert split.refresh_rollout_base_every_step() is False


def test_lr_scheduler_step_advances_both_roles():
    engine = _engine()
    steps: list[str] = []

    class Scheduler:
        def __init__(self, name):
            self.name = name

        def step(self):
            steps.append(self.name)

        def get_last_lr(self):
            return [0.5]

    engine.attacker_lr_scheduler = Scheduler("attacker")
    engine.defender_lr_scheduler = Scheduler("defender")
    assert engine.lr_scheduler_step() == 0.5
    assert steps == ["attacker", "defender"]


@pytest.mark.parametrize(
    "override",
    [
        {"mode": "single_lora"},
        {"attacker_kl_mode": "ref_drift"},
        {"attacker_base_kl_coef": -0.001},
        {"defender_kl_coef": -1.0},
    ],
)
def test_engine_rejects_invalid_selfplay_configuration(override):
    with pytest.raises(ValueError):
        SelfPlayFSDPEngine(selfplay_config={**_VALID_CONFIG, **override})


# --- verl PPO loss: the KL terms the engine routes ---


def _loss_batch(current, *, base=None, ref=None):
    tensors = {
        "response_mask": torch.ones_like(current),
        "old_log_probs": current.detach().clone(),
        "advantages": torch.zeros_like(current),
    }
    if base is not None:
        tensors["base_log_prob"] = base
    if ref is not None:
        tensors["ref_log_prob"] = ref
    data = TensorDict(tensors, batch_size=[1, 2])
    tu.assign_non_tensor_data(data, "dp_size", 1)
    tu.assign_non_tensor_data(data, "batch_num_tokens", 2)
    tu.assign_non_tensor_data(data, "global_batch_size", 1)
    return data


def _actor_config(kl_loss_coef):
    return ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size=1,
        use_kl_loss=True,
        kl_loss_coef=kl_loss_coef,
        kl_loss_type="low_var_kl",
    )


def test_ppo_kl_metrics_compare_the_named_policies(monkeypatch):
    monkeypatch.setattr(losses, "no_padding_2_padding", lambda tensor, _data: tensor)
    current = torch.tensor([[-0.2, -1.0]], requires_grad=True)
    base = torch.tensor([[-0.4, -1.2]])
    frozen_ref = torch.tensor([[-0.5, -1.3]])
    data = _loss_batch(current, base=base, ref=frozen_ref)
    tu.assign_non_tensor_data(data, "kl_ref_key", "base_log_prob")

    _, metrics = losses.ppo_loss(_actor_config(0.25), {"log_probs": current}, data)

    expected_policy_ref = (current.detach() - frozen_ref).mean().item()
    expected_policy_base = (current.detach() - base).mean().item()
    assert metrics["kl(policy||ref)"].aggregate() == expected_policy_ref
    assert metrics["kl/base_reference_vs_frozen_ref"].aggregate() == (base - frozen_ref).mean().item()
    assert metrics["kl(base+lora||base)"].aggregate() == expected_policy_base
    expected_kl_loss = kl_penalty(current, base, "low_var_kl").mean().item()
    assert metrics["kl_loss/base_drift"].aggregate() == expected_kl_loss
    assert metrics["kl_coef/base_drift"] == 0.25
    assert metrics["kl_weighted_loss"].aggregate() == expected_kl_loss * 0.25


@pytest.mark.parametrize(("base_coef", "ref_coef"), [(0.25, 0.75), (0.25, 0.0), (0.0, 0.75)])
def test_dual_ppo_kl_is_an_independently_weighted_sum(monkeypatch, base_coef, ref_coef):
    monkeypatch.setattr(losses, "no_padding_2_padding", lambda tensor, _data: tensor)
    current = torch.tensor([[-0.2, -1.0]], requires_grad=True)
    base = torch.tensor([[-0.4, -1.2]])
    frozen_ref = torch.tensor([[-0.5, -1.3]])
    data = _loss_batch(current, base=base, ref=frozen_ref)
    tu.assign_non_tensor_data(data, "kl_loss_coef", base_coef)
    tu.assign_non_tensor_data(data, "kl_ref_key", "base_log_prob")
    tu.assign_non_tensor_data(data, "aux_kl_loss_coef", ref_coef)
    tu.assign_non_tensor_data(data, "aux_kl_ref_key", "ref_log_prob")

    # The batch metadata overrides the actor-wide coefficient.
    policy_loss, metrics = losses.ppo_loss(_actor_config(999.0), {"log_probs": current}, data)

    base_loss = kl_penalty(current, base, "low_var_kl").mean()
    ref_loss = kl_penalty(current, frozen_ref, "low_var_kl").mean()
    expected_loss = base_coef * base_loss + ref_coef * ref_loss
    expected_gradient = torch.autograd.grad(expected_loss, current, retain_graph=True)[0]
    torch.testing.assert_close(policy_loss.detach(), expected_loss.detach())
    torch.testing.assert_close(torch.autograd.grad(policy_loss, current)[0], expected_gradient)
    assert metrics["kl_coef/base_drift"] == base_coef
    assert metrics["kl_coef/ref_drift"] == ref_coef
    assert "kl_loss" not in metrics


@pytest.mark.parametrize("bad_coef", [-1.0, float("inf"), float("nan"), "not-a-number"])
def test_ppo_kl_rejects_invalid_coefficients(bad_coef):
    config = type("_Config", (), {"kl_loss_coef": bad_coef})()
    with pytest.raises(ValueError, match="finite non-negative"):
        losses.resolve_ppo_kl_settings(config, TensorDict({}, batch_size=[]))


def test_auxiliary_ppo_kl_settings_must_be_a_complete_distinct_pair():
    data = TensorDict({}, batch_size=[])
    tu.assign_non_tensor_data(data, "aux_kl_ref_key", "ref_log_prob")
    with pytest.raises(ValueError, match="must be provided together"):
        losses.resolve_ppo_aux_kl_settings(data, primary_ref_key="base_log_prob")
    tu.assign_non_tensor_data(data, "aux_kl_loss_coef", 0.001)
    with pytest.raises(ValueError, match="must differ"):
        losses.resolve_ppo_aux_kl_settings(data, primary_ref_key="ref_log_prob")


def test_dual_ppo_kl_fails_when_an_active_reference_is_missing(monkeypatch):
    monkeypatch.setattr(losses, "no_padding_2_padding", lambda tensor, _data: tensor)
    current = torch.tensor([[-0.2, -1.0]], requires_grad=True)
    data = _loss_batch(current, base=torch.tensor([[-0.4, -1.2]]))
    tu.assign_non_tensor_data(data, "kl_ref_key", "base_log_prob")
    tu.assign_non_tensor_data(data, "aux_kl_ref_key", "ref_log_prob")
    tu.assign_non_tensor_data(data, "aux_kl_loss_coef", 0.0001)
    with pytest.raises(KeyError, match="ref_log_prob"):
        losses.ppo_loss(_actor_config(0.001), {"log_probs": current}, data)
