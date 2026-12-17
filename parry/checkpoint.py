# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions of this file are adapted from verl (https://github.com/verl-project/verl),
# Copyright 2024 Bytedance Ltd. and/or its affiliates, licensed under the Apache License,
# Version 2.0 (see LICENSES/Apache-2.0.txt).
"""Checkpointing for the role-separated engine, and evaluation snapshot export.

A training checkpoint is verl's FSDP checkpoint (model, defender optimizer and scheduler)
plus the attacker optimizer and scheduler and a small manifest. An evaluation snapshot is a
servable copy of the defender (and attacker) written straight from the live ranks:
  * Shared: ``model/`` (the defender, a standalone HF model) + ``attacker_adapter/`` (PEFT);
  * Split: ``adapter/`` (defender PEFT adapter) + ``attacker_adapter/`` on the frozen base model.
"""

import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch.distributed.fsdp import ShardedOptimStateDictConfig, ShardedStateDictConfig, StateDictType

from parry.roles import ATTACKER, DEFENDER, LORA_MODE_CHOICES, LORA_MODE_MOVING_BASE, LORA_MODE_TWO_FROZEN
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.device import is_cuda_available
from verl.utils.fs import copy_to_local, is_non_local
from verl.utils.fsdp_utils import get_fsdp_full_state_dict, get_fsdp_state_ctx, layered_summon_lora_params
from verl.utils.py_functional import convert_to_regular_types

MANIFEST_NAME = "selfplay_manifest.json"
MANIFEST_FORMAT = "parry-selfplay-v1"
_PEFT_PREFIX = "base_model.model."


def _peft_key_to_base_key(name: str) -> str | None:
    """Map a PEFT-wrapped tensor name to the bare model key; None for adapter-only tensors."""
    if ".lora_" in name:
        return None
    if not name.startswith(_PEFT_PREFIX):
        raise ValueError(f"Unexpected PEFT tensor name {name!r}")
    bare_name = name.removeprefix(_PEFT_PREFIX).replace(".base_layer.", ".")
    if "base_layer" in bare_name or "modules_to_save" in bare_name:
        raise ValueError(f"Unsupported PEFT tensor name {name!r}")
    return bare_name


def _defender_base_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Drop LoRA tensors and unwrap PEFT key names (Shared: the defender is the base model)."""
    converted = {}
    for name, tensor in state_dict.items():
        if ".lora_" in name:
            continue
        output_name = _peft_key_to_base_key(name) if name.startswith(_PEFT_PREFIX) else name
        if output_name is None:
            continue
        if output_name in converted:
            raise ValueError(f"Duplicate base-model tensor after PEFT normalization: {output_name}")
        converted[output_name] = tensor
    if not converted:
        raise ValueError("No defender base tensors remain after excluding LoRA parameters")
    if any("lora_" in name or "base_layer" in name for name in converted):
        raise ValueError("Defender export retained a PEFT-only tensor name")
    return converted


def _write_adapter_snapshot(
    *,
    peft_model: Any,
    adapter_name: str,
    adapter_state: dict[str, Any],
    destination: Path,
    base_model_name_or_path: str,
    base_revision: str | None,
) -> None:
    """Write one independently loadable PEFT adapter."""
    if not adapter_state:
        raise RuntimeError(f"Export produced no {adapter_name} adapter tensors")
    try:
        adapter_config = peft_model.peft_config[adapter_name].to_dict()
    except (AttributeError, KeyError) as exc:
        raise RuntimeError(f"Cannot find PEFT adapter {adapter_name!r}; available={sorted(getattr(peft_model, 'peft_config', {}))}") from exc
    for key in ("task_type", "peft_type"):
        value = adapter_config.get(key)
        if hasattr(value, "value"):
            adapter_config[key] = value.value
    target_modules = adapter_config.get("target_modules")
    if isinstance(target_modules, (set, tuple, list)):
        adapter_config["target_modules"] = sorted(target_modules)
    adapter_config["base_model_name_or_path"] = base_model_name_or_path
    adapter_config["revision"] = base_revision
    adapter_config = convert_to_regular_types(adapter_config)
    destination.mkdir()
    with (destination / "adapter_config.json").open("w", encoding="utf-8") as handle:
        json.dump(adapter_config, handle, indent=2, sort_keys=True)
    save_file(
        {name: tensor.detach().cpu().contiguous() for name, tensor in adapter_state.items()},
        destination / "adapter_model.safetensors",
        metadata={"format": "pt"},
    )


def build_manifest(config: dict[str, Any], *, global_step: int, world_size: int) -> dict[str, Any]:
    mode = config.get("mode")
    if mode not in LORA_MODE_CHOICES:
        raise ValueError(f"Unsupported self-play LoRA mode {mode!r}")
    return {
        "format": MANIFEST_FORMAT,
        "global_step": int(global_step),
        "world_size": int(world_size),
        "mode": mode,
        "adapters": {
            role: {
                "rank": int(config.get(f"{role}_lora_rank", 0)),
                "alpha": int(config.get(f"{role}_lora_alpha", 0)),
                "target_modules": convert_to_regular_types(config.get("target_modules")),
            }
            for role in (ATTACKER, DEFENDER)
        },
    }


def validate_manifest(manifest: dict[str, Any], *, expected_config: dict[str, Any], expected_world_size: int) -> None:
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"Unsupported self-play checkpoint format {manifest.get('format')!r}")
    if int(manifest.get("world_size", -1)) != int(expected_world_size):
        raise ValueError(
            f"Checkpoint world_size={manifest.get('world_size')} does not match current world_size={expected_world_size}"
        )
    expected = build_manifest(expected_config, global_step=0, world_size=expected_world_size)
    for key in ("mode", "adapters"):
        if manifest.get(key) != expected[key]:
            raise ValueError(f"Checkpoint {key}={manifest.get(key)!r} does not match configured {key}={expected[key]!r}")


class SelfPlayFSDPCheckpointManager(FSDPCheckpointManager):
    """verl's FSDP checkpoint manager plus the attacker optimizer/scheduler and the manifest."""

    def __init__(
        self,
        *args,
        attacker_optimizer,
        attacker_lr_scheduler,
        defender_optimizer,
        defender_lr_scheduler,
        selfplay_config: dict[str, Any],
        **kwargs,
    ):
        # The base manager owns the defender optimizer and scheduler.
        super().__init__(*args, optimizer=defender_optimizer, lr_scheduler=defender_lr_scheduler, **kwargs)
        self.attacker_optimizer = attacker_optimizer
        self.attacker_lr_scheduler = attacker_lr_scheduler
        self.selfplay_config = dict(selfplay_config)

    def _role_state_path(self, local_path: str) -> str:
        return os.path.join(local_path, f"selfplay_roles_world_size_{self.world_size}_rank_{self.rank}.pt")

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        super().save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)
        if self.should_save_optimizer or self.should_save_extra:
            state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=is_cuda_available)
            optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=is_cuda_available)
            with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
                role_state = {
                    "attacker_optimizer": self.attacker_optimizer.state_dict() if self.should_save_optimizer else None,
                    "attacker_lr_scheduler": self.attacker_lr_scheduler.state_dict() if self.should_save_extra else None,
                }
            torch.save(role_state, self._role_state_path(local_path))
        torch.distributed.barrier()
        if self.rank == 0:
            manifest = build_manifest(self.selfplay_config, global_step=global_step, world_size=self.world_size)
            with open(os.path.join(local_path, MANIFEST_NAME), "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
        torch.distributed.barrier()

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        manifest_path = Path(local_path) / MANIFEST_NAME
        if not manifest_path.is_file():
            raise ValueError(f"Missing {MANIFEST_NAME} in {local_path}")
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)
        validate_manifest(manifest, expected_config=self.selfplay_config, expected_world_size=self.world_size)

        role_state = None
        remote_role_state_path = local_role_state_path = None
        if self.should_load_optimizer or self.should_load_extra:
            remote_role_state_path = self._role_state_path(local_path)
            local_role_state_path = copy_to_local(remote_role_state_path)
            role_state = torch.load(local_role_state_path, weights_only=False)

        super().load_checkpoint(local_path, hdfs_path, del_local_after_load=del_local_after_load)
        if self.should_load_optimizer:
            state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=is_cuda_available)
            optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=is_cuda_available)
            with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
                self.attacker_optimizer.load_state_dict(role_state["attacker_optimizer"])
        if self.should_load_extra:
            self.attacker_lr_scheduler.load_state_dict(role_state["attacker_lr_scheduler"])
        torch.distributed.barrier()
        if self.rank == 0 and del_local_after_load and remote_role_state_path and is_non_local(remote_role_state_path):
            try:
                os.remove(local_role_state_path)
            except OSError:
                pass

    def export_inference_snapshot(self, local_path: str, export_spec: dict | None = None) -> dict | None:
        """Write a servable defender (and attacker adapter) to ``local_path`` from the live ranks."""
        export_spec = dict(export_spec or {})
        live_mode = self.selfplay_config["mode"]
        destination = Path(local_path)
        setup_error = None
        if self.rank == 0:
            try:
                destination.mkdir(parents=True, exist_ok=False)
            except BaseException as exc:
                setup_error = {"type": type(exc).__name__, "message": str(exc)}
        setup_status = [setup_error]
        torch.distributed.broadcast_object_list(setup_status, src=0)
        if setup_status[0] is not None:
            raise RuntimeError(f"Snapshot staging failed on rank 0: {setup_status[0]['type']}: {setup_status[0]['message']}")
        torch.distributed.barrier()

        attacker_adapter_name = "default" if live_mode == LORA_MODE_MOVING_BASE else ATTACKER
        attacker_state = layered_summon_lora_params(self.model, adapter_name=attacker_adapter_name)
        defender_state = (
            layered_summon_lora_params(self.model, adapter_name=DEFENDER) if live_mode == LORA_MODE_TWO_FROZEN else None
        )
        peft_model = getattr(self.model, "_fsdp_wrapped_module", self.model)

        error = None
        artifact = None
        if live_mode == LORA_MODE_TWO_FROZEN:
            if self.rank == 0:
                try:
                    for adapter, state, subdir in ((DEFENDER, defender_state, "adapter"), (ATTACKER, attacker_state, "attacker_adapter")):
                        _write_adapter_snapshot(
                            peft_model=peft_model,
                            adapter_name=adapter,
                            adapter_state=state,
                            destination=destination / subdir,
                            base_model_name_or_path=str(export_spec["base_model_path"]),
                            base_revision=export_spec.get("base_revision"),
                        )
                    artifact = {
                        "artifact_kind": "peft_adapter",
                        "model_path": str(export_spec["base_model_path"]),
                        "lora_path": "adapter",
                        "attacker_lora_path": "attacker_adapter",
                    }
                except BaseException as exc:
                    error = {"type": type(exc).__name__, "message": str(exc)}
        else:
            state_dict = get_fsdp_full_state_dict(self.model, offload_to_cpu=True, rank0_only=True)
            if self.rank == 0:
                try:
                    model_dir = destination / "model"
                    self._save_hf_model_from_state_dict(model_dir, _defender_base_state_dict(state_dict))
                    _write_adapter_snapshot(
                        peft_model=peft_model,
                        adapter_name=attacker_adapter_name,
                        adapter_state=attacker_state,
                        destination=destination / "attacker_adapter",
                        base_model_name_or_path=str(model_dir.resolve()),
                        base_revision=None,
                    )
                    artifact = {
                        "artifact_kind": "standalone_hf_model",
                        "model_path": "model",
                        "lora_path": None,
                        "attacker_lora_path": "attacker_adapter",
                    }
                except BaseException as exc:
                    error = {"type": type(exc).__name__, "message": str(exc)}

        status = [error]
        torch.distributed.broadcast_object_list(status, src=0)
        if status[0] is not None:
            raise RuntimeError(f"Snapshot export failed on rank 0: {status[0]['type']}: {status[0]['message']}")
        torch.distributed.barrier()
        return artifact
