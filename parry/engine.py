# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions of this file are adapted from verl (https://github.com/verl-project/verl),
# Copyright 2024 Bytedance Ltd. and/or its affiliates, licensed under the Apache License,
# Version 2.0 (see LICENSES/Apache-2.0.txt).
"""Role-separated FSDP engine for PARRY-Shared and PARRY-Split.

Shared (``moving_base_attacker_lora``): the defender is the full-parameter base model and the
attacker is a LoRA adapter on top of it, so the attacker always plays on the defender's
current weights. Split (``two_lora_frozen_base``): named "attacker" and "defender" LoRA adapters
on a frozen backbone. Each role has its own optimizer and LR scheduler. Every training step
updates the defender first, then the attacker.

KL penalties (per-token k3 estimator):
  * defender: ``defender_kl_coef`` toward the reference (initial) model;
  * attacker: ``attacker_base_kl_coef`` toward the model with the adapter disabled (for Shared,
    the defender's weights after this step's defender update; for Split, the frozen backbone),
    plus, with ``attacker_kl_mode="dual"``, ``attacker_ref_kl_coef`` toward the reference model.
"""

import logging
import math
import re
from contextlib import contextmanager
from copy import deepcopy
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model

from parry.checkpoint import SelfPlayFSDPCheckpointManager
from parry.roles import (
    ATTACKER,
    DEFENDER,
    LORA_MODE_MOVING_BASE,
    LORA_MODE_TWO_FROZEN,
    is_adapter_param_name,
    is_lora_param_name,
    validate_distributed_role_counts,
)
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_name
from verl.utils.fsdp_utils import load_fsdp_optimizer, offload_fsdp_optimizer
from verl.utils.py_functional import convert_to_regular_types
from verl.workers.config.optimizer import build_optimizer
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.utils.padding import no_padding_2_padding

logger = logging.getLogger(__name__)

ATTACKER_KL_MODES = {"base_drift", "dual"}
_VISION_MODULE_PATTERN = r"(?:^|.*\.)(?:visual|vision_model|vision_tower)(?:\..*)?$"


def _is_vision_parameter_name(name: str) -> bool:
    return any(part in {"visual", "vision_model", "vision_tower"} for part in name.split("."))


class SelfPlayFSDPEngine(FSDPEngineWithLMHead):
    """Train the two roles with separate parameter sets and optimizers (see module docstring)."""

    def __init__(self, *args, selfplay_config: dict[str, Any], **kwargs):
        self.selfplay_config = dict(selfplay_config)
        self.selfplay_mode = self.selfplay_config["mode"]
        if self.selfplay_mode not in {LORA_MODE_MOVING_BASE, LORA_MODE_TWO_FROZEN}:
            raise ValueError(f"Unsupported self-play LoRA mode {self.selfplay_mode!r}")
        if self.selfplay_config["attacker_kl_mode"] not in ATTACKER_KL_MODES:
            raise ValueError(f"attacker_kl_mode must be one of {sorted(ATTACKER_KL_MODES)}")
        for name in ("attacker_base_kl_coef", "attacker_ref_kl_coef", "defender_kl_coef"):
            value = float(self.selfplay_config[name])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number, got {value}")
            self.selfplay_config[name] = value
        super().__init__(*args, **kwargs)
        # Mixed base/adapter requires_grad sets must remain visible after FSDP wrapping.
        object.__setattr__(self.engine_config, "use_orig_params", True)

    # ------------------------------------------------------------------ model and optimizers

    def _lora_config(self, role: str) -> LoraConfig:
        return LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(self.selfplay_config[f"{role}_lora_rank"]),
            lora_alpha=int(self.selfplay_config[f"{role}_lora_alpha"]),
            target_modules=convert_to_regular_types(self.selfplay_config["target_modules"]),
            target_parameters=convert_to_regular_types(self.model_config.target_parameters),
            exclude_modules=convert_to_regular_types(self._resolve_lora_exclude_modules()),
            bias="none",
        )

    def _has_frozen_vision_tower(self) -> bool:
        """Self-play is text-only: a multimodal model's vision tower stays frozen and adapter-free."""
        return getattr(self.model_config.hf_config, "vision_config", None) is not None

    def _resolve_lora_exclude_modules(self):
        configured = convert_to_regular_types(self.model_config.exclude_modules)
        if not self._has_frozen_vision_tower():
            return configured
        if configured is None:
            return _VISION_MODULE_PATTERN
        if isinstance(configured, str):
            if _VISION_MODULE_PATTERN in configured:
                return configured
            return f"(?:{configured})|(?:{_VISION_MODULE_PATTERN})"
        literal_patterns = [rf"(?:^|.*\.){re.escape(str(name))}$" for name in configured]
        return "(?:" + "|".join([*literal_patterns, _VISION_MODULE_PATTERN]) + ")"

    def _build_lora_module(self, module):
        if self._has_frozen_vision_tower():
            object.__setattr__(self.model_config, "exclude_modules", self._resolve_lora_exclude_modules())
        if self.selfplay_mode == LORA_MODE_MOVING_BASE:
            module = super()._build_lora_module(module)
            freeze_vision = self._has_frozen_vision_tower()
            for name, parameter in module.named_parameters():
                parameter.requires_grad = not (freeze_vision and _is_vision_parameter_name(name))
            return module

        module.enable_input_require_grads()
        module = get_peft_model(module, self._lora_config(ATTACKER), adapter_name=ATTACKER, autocast_adapter_dtype=False)
        module.add_adapter(DEFENDER, self._lora_config(DEFENDER))
        for peft_config in module.peft_config.values():
            if isinstance(peft_config.task_type, str):
                peft_config.task_type = TaskType.CAUSAL_LM
        module.set_adapter(ATTACKER)
        for name, parameter in module.named_parameters():
            parameter.requires_grad = is_adapter_param_name(name, ATTACKER) or is_adapter_param_name(name, DEFENDER)
        base_dtype = next(
            (parameter.dtype for name, parameter in module.named_parameters() if not is_lora_param_name(name)), None
        )
        if base_dtype is not None:
            for name, parameter in module.named_parameters():
                if is_lora_param_name(name) and parameter.dtype != base_dtype:
                    parameter.data = parameter.data.to(base_dtype)
        return module

    def _initialize_two_lora_fsdp2_dtype_metadata(self, module) -> None:
        """Initialize FSDP2 before PEFT freezes either named adapter.

        PyTorch through 2.11 caches ``None`` mixed-precision dtypes for an FSDP2 parameter group
        whose first forward happens while all of its parameters are frozen; switching to that
        adapter later then reduces a bf16 gradient onto an fp32 sharded parameter
        (pytorch/pytorch#186998, fixed upstream in dabc19f8). Eager lazy initialization while
        both adapters are trainable is the workaround.
        """
        if self.selfplay_mode != LORA_MODE_TWO_FROZEN or self.engine_config.strategy != "fsdp2":
            return
        named_adapter_parameters = [(n, p) for n, p in module.named_parameters() if is_lora_param_name(n)]
        frozen_adapter_names = [n for n, p in named_adapter_parameters if not p.requires_grad]
        if not named_adapter_parameters or frozen_adapter_names:
            raise RuntimeError(
                "Two-LoRA FSDP2 dtype initialization requires both named adapters to be trainable before "
                f"their first forward; frozen={frozen_adapter_names}"
            )
        try:
            from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state
        except (AttributeError, ImportError) as exc:
            raise RuntimeError(
                f"Two-LoRA FSDP2 needs torch's private _get_module_fsdp_state hook; torch {torch.__version__} lacks it"
            ) from exc
        fsdp_state = _get_module_fsdp_state(module)
        lazy_init = getattr(fsdp_state, "_lazy_init", None) if fsdp_state is not None else None
        if lazy_init is None:
            raise RuntimeError(f"Two-LoRA FSDP2 needs the private FSDP2 _lazy_init hook (torch {torch.__version__})")
        lazy_init()

    def _build_fsdp_module(self, module):
        module = super()._build_fsdp_module(module)
        self._initialize_two_lora_fsdp2_dtype_metadata(module)
        return module

    def _optimizer_config_for_role(self, role: str):
        config = deepcopy(self.optimizer_config)
        role_lr = self.selfplay_config.get(f"{role}_lr")
        if role_lr is not None:
            object.__setattr__(config, "lr", float(role_lr))
        return config

    def _build_optimizer(self, module):
        named_parameters = list(module.named_parameters())
        if self.selfplay_mode == LORA_MODE_TWO_FROZEN:
            attacker_parameters = [p for n, p in named_parameters if p.requires_grad and is_adapter_param_name(n, ATTACKER)]
            defender_parameters = [p for n, p in named_parameters if p.requires_grad and is_adapter_param_name(n, DEFENDER)]
        else:
            attacker_parameters = [p for n, p in named_parameters if p.requires_grad and is_lora_param_name(n)]
            defender_parameters = [p for n, p in named_parameters if p.requires_grad and not is_lora_param_name(n)]
        if not attacker_parameters or not defender_parameters:
            raise RuntimeError("Self-play requires non-empty attacker and defender parameter sets")
        if {id(p) for p in attacker_parameters} & {id(p) for p in defender_parameters}:
            raise RuntimeError("Attacker and defender optimizers must not share parameters")
        if self._has_frozen_vision_tower():
            role_parameter_ids = {id(p) for p in (*attacker_parameters, *defender_parameters)}
            vision = [(n, p) for n, p in named_parameters if _is_vision_parameter_name(n)]
            bad = [n for n, p in vision if p.requires_grad or id(p) in role_parameter_ids]
            if bad:
                raise RuntimeError(f"Self-play requires a frozen, adapter-free vision tower; offending parameters: {bad[:5]}")

        self._attacker_optimizer_config = self._optimizer_config_for_role(ATTACKER)
        self._defender_optimizer_config = self._optimizer_config_for_role(DEFENDER)
        self.attacker_optimizer = build_optimizer(attacker_parameters, self._attacker_optimizer_config)
        self.defender_optimizer = build_optimizer(defender_parameters, self._defender_optimizer_config)
        self._role_parameter_ids = {
            ATTACKER: {id(p) for p in attacker_parameters},
            DEFENDER: {id(p) for p in defender_parameters},
        }
        return self.defender_optimizer

    def _build_scheduler_for_config(self, optimizer, config):
        original_config = self.optimizer_config
        self.optimizer_config = config
        try:
            return super()._build_lr_scheduler(optimizer)
        finally:
            self.optimizer_config = original_config

    def _build_lr_scheduler(self, optimizer):
        self.attacker_lr_scheduler = self._build_scheduler_for_config(self.attacker_optimizer, self._attacker_optimizer_config)
        self.defender_lr_scheduler = self._build_scheduler_for_config(self.defender_optimizer, self._defender_optimizer_config)
        return self.defender_lr_scheduler

    def initialize(self):
        self._build_model_optimizer()
        self.checkpoint_manager = SelfPlayFSDPCheckpointManager(
            model=self.module,
            attacker_optimizer=self.attacker_optimizer,
            attacker_lr_scheduler=self.attacker_lr_scheduler,
            defender_optimizer=self.defender_optimizer,
            defender_lr_scheduler=self.defender_lr_scheduler,
            processing_class=self.model_config.get_processor(),
            checkpoint_config=self.checkpoint_config,
            trust_remote_code=self.model_config.trust_remote_code,
            selfplay_config=self.selfplay_config,
        )
        self.to(device="cpu", model=self._is_offload_param, optimizer=self._is_offload_optimizer, grad=self._is_offload_param)

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """Move both role optimizers; the upstream engine owns only one optimizer."""
        super().to(device=device, model=model, optimizer=False, grad=grad)
        if not optimizer or not hasattr(self, "attacker_optimizer"):
            return
        if device == get_device_name():
            load_fsdp_optimizer(self.attacker_optimizer, device)
            load_fsdp_optimizer(self.defender_optimizer, device)
        elif device == "cpu":
            offload_fsdp_optimizer(self.attacker_optimizer)
            offload_fsdp_optimizer(self.defender_optimizer)
        else:
            raise ValueError(f"Invalid device type: {device}")

    # ------------------------------------------------------------------ rollout hooks used by verl

    def get_rollout_adapter_names(self) -> list[str | None]:
        if self.selfplay_mode == LORA_MODE_TWO_FROZEN:
            return [ATTACKER, DEFENDER]
        return [None]

    def refresh_rollout_base_every_step(self) -> bool:
        return self.selfplay_mode == LORA_MODE_MOVING_BASE

    # ------------------------------------------------------------------ training step

    def _validate_role_counts(self, roles: list[str]) -> tuple[list[int], list[int]]:
        attacker_indices = [idx for idx, role in enumerate(roles) if role == ATTACKER]
        defender_indices = [idx for idx, role in enumerate(roles) if role == DEFENDER]
        local_counts = (len(attacker_indices), len(defender_indices))
        unknown_count = len(roles) - sum(local_counts)
        count_tensor = torch.tensor((*local_counts, unknown_count), dtype=torch.long, device=next(self.module.parameters()).device)
        gathered = [torch.empty_like(count_tensor) for _ in range(self.get_data_parallel_size())]
        torch.distributed.all_gather(gathered, count_tensor, group=self.get_data_parallel_group())
        gathered_values = [tuple(int(value) for value in item.tolist()) for item in gathered]
        if any(values[2] for values in gathered_values):
            raise RuntimeError(f"Unsupported self-play role rows detected across ranks: {gathered_values}")
        validate_distributed_role_counts(local_counts, [values[:2] for values in gathered_values])
        return attacker_indices, defender_indices

    @contextmanager
    def _role_parameter_context(self, role: str):
        """Expose gradients only for the parameters owned by this role's optimizer."""
        active_parameter_ids = self._role_parameter_ids[role]
        original_requires_grad = [(parameter, parameter.requires_grad) for parameter in self.module.parameters()]
        try:
            for parameter, _ in original_requires_grad:
                parameter.requires_grad = id(parameter) in active_parameter_ids
            yield
        finally:
            for parameter, requires_grad in original_requires_grad:
                parameter.requires_grad = requires_grad

    def _role_train_batch(self, data, *, role: str, indices: list[int], loss_function):
        role_data = tu.index_select_tensor_dict(data, indices)
        tu.assign_non_tensor_data(role_data, "global_batch_size", len(indices) * self.get_data_parallel_size())
        if role == ATTACKER:
            tu.assign_non_tensor_data(role_data, "kl_loss_coef", self.selfplay_config["attacker_base_kl_coef"])
            tu.assign_non_tensor_data(role_data, "kl_ref_key", "base_log_prob")
            if self.selfplay_config["attacker_kl_mode"] == "dual":
                tu.assign_non_tensor_data(role_data, "aux_kl_loss_coef", self.selfplay_config["attacker_ref_kl_coef"])
                tu.assign_non_tensor_data(role_data, "aux_kl_ref_key", "ref_log_prob")
            optimizer = self.attacker_optimizer
            adapter_context = self.adapter_context(ATTACKER if self.selfplay_mode == LORA_MODE_TWO_FROZEN else "default")
        else:
            tu.assign_non_tensor_data(role_data, "kl_loss_coef", self.selfplay_config["defender_kl_coef"])
            tu.assign_non_tensor_data(role_data, "kl_ref_key", "ref_log_prob")
            optimizer = self.defender_optimizer
            adapter_context = (
                self.adapter_context(DEFENDER) if self.selfplay_mode == LORA_MODE_TWO_FROZEN else self.disable_adapter()
            )

        original_optimizer = self.optimizer
        self.optimizer = optimizer
        try:
            with self._role_parameter_context(role):
                with adapter_context:
                    return super().train_batch(role_data, loss_function)
        finally:
            optimizer.zero_grad(set_to_none=True)
            self.optimizer = original_optimizer

    def _refresh_attacker_base_log_prob(self, data, attacker_indices: list[int]) -> None:
        """Shared only: recompute the attacker's KL anchor on the defender weights just updated."""
        if "base_log_prob" not in data:
            raise KeyError("Moving-base attacker KL requires base_log_prob in the PPO batch")
        attacker_data = tu.index_select_tensor_dict(data, attacker_indices)
        tu.assign_non_tensor_data(attacker_data, "calculate_entropy", False)
        tu.assign_non_tensor_data(attacker_data, "calculate_sum_pi_squared", False)
        was_training = self.module.training
        try:
            self.module.eval()
            with self.disable_adapter():
                output = super().infer_batch(attacker_data, loss_function=None)
        finally:
            self.module.train(was_training)
        refreshed = no_padding_2_padding(output["model_output"]["log_probs"], attacker_data).float()

        base_log_prob = data["base_log_prob"].clone()
        index_tensor = torch.tensor(attacker_indices, dtype=torch.long, device=base_log_prob.device)
        expected_shape = base_log_prob.index_select(0, index_tensor).shape
        if refreshed.shape != expected_shape:
            raise RuntimeError(
                f"Post-defender attacker base log-prob shape mismatch: expected {tuple(expected_shape)}, "
                f"got {tuple(refreshed.shape)}"
            )
        base_log_prob.index_copy_(0, index_tensor, refreshed.to(base_log_prob.device, dtype=base_log_prob.dtype))
        data["base_log_prob"] = base_log_prob

    def train_batch(self, data, loss_function):
        roles = list(tu.get(data, "game_role", []))
        attacker_indices, defender_indices = self._validate_role_counts(roles)
        outputs = {DEFENDER: self._role_train_batch(data, role=DEFENDER, indices=defender_indices, loss_function=loss_function)}
        if self.selfplay_mode == LORA_MODE_MOVING_BASE:
            self._refresh_attacker_base_log_prob(data, attacker_indices)
        outputs[ATTACKER] = self._role_train_batch(data, role=ATTACKER, indices=attacker_indices, loss_function=loss_function)

        combined = {"model_output": {}, "loss": [], "metrics": {}}
        for role, output in outputs.items():
            combined["loss"].extend(output["loss"])
            for key, value in output["metrics"].items():
                combined["metrics"][f"train/{role}/{key}"] = value
        return combined

    def lr_scheduler_step(self):
        self.attacker_lr_scheduler.step()
        self.defender_lr_scheduler.step()
        return self.attacker_lr_scheduler.get_last_lr()[0]

    def load_checkpoint(self, *args, **kwargs):
        result = super().load_checkpoint(*args, **kwargs)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.attacker_optimizer)
        return result
