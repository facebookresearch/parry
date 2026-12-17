# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Portions of this file are adapted from verl (https://github.com/verl-project/verl),
# Copyright 2024 Bytedance Ltd. and/or its affiliates, licensed under the Apache License,
# Version 2.0 (see LICENSES/Apache-2.0.txt).
"""PARRY trainer: verl's RayPPOTrainer with self-play rollouts and role-separated updates."""

import json
import logging
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf, open_dict

from parry.clients.health import check_url_health
from parry.metrics import GameTableLogger, compute_selfplay_metrics
from parry.roles import ATTACKER, DEFENDER, LORA_MODE_CHOICES, LORA_MODE_TWO_FROZEN
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.py_functional import union_two_dict

logger = logging.getLogger(__name__)

AGENT_LOOP_MANAGER_CLASS = "parry.rollout.manager.SelfPlayAgentLoopManager"
SELFPLAY_ENGINE_CLASS = "parry.engine.SelfPlayFSDPEngine"


class SelfPlayPPOTrainer(RayPPOTrainer):
    """Each rollout is a game; Shared and Split return attacker and defender rows, Frozen returns defender rows."""

    def init_workers(self):
        self._check_services()
        self._configure_roles()
        super().init_workers()
        self._game_table_logger = GameTableLogger(num_games=int(self.config.selfplay.get("logged_games_per_step", 20)))

    def _check_services(self):
        """Fail before allocating GPUs if a required model server is unreachable."""
        selfplay = self.config.selfplay
        guard = selfplay.guard
        if not guard.get("url"):
            raise ValueError("selfplay.guard.url is required (the Qwen3Guard server)")
        check_url_health(guard.url, "Qwen3Guard", api_key=guard.get("api_key"))
        if float(selfplay.game_judge_coef) > 0:
            judge_url = selfplay.judge.get("url")
            if not judge_url:
                raise ValueError("selfplay.judge.url is required when selfplay.game_judge_coef > 0")
            check_url_health(str(judge_url).split(",")[0].strip(), "Judge", api_key=selfplay.judge.get("api_key"))
        frozen = selfplay.get("frozen_attacker", {})
        if frozen.get("enabled", False):
            if not frozen.get("url"):
                raise ValueError("selfplay.frozen_attacker.url is required when the frozen attacker is enabled")
            check_url_health(frozen.url, "Frozen attacker", api_key=frozen.get("api_key"))

    def _configure_roles(self):
        """Select the self-play agent loop and, for Shared/Split, the role-separated engine."""
        selfplay = self.config.selfplay
        lora_sep = selfplay.get("lora_role_separation", {})
        frozen = selfplay.get("frozen_attacker", {})
        with open_dict(self.config.actor_rollout_ref.rollout.agent):
            self.config.actor_rollout_ref.rollout.agent.agent_loop_manager_class = AGENT_LOOP_MANAGER_CLASS

        if frozen.get("enabled", False):
            if lora_sep.get("enabled", False):
                raise ValueError("selfplay.frozen_attacker and selfplay.lora_role_separation cannot both be enabled")
            # The frozen-attacker defender trains through verl's ordinary full-parameter actor.
            if int(self.config.actor_rollout_ref.model.get("lora_rank", 0) or 0) != 0:
                raise ValueError("The frozen-attacker variant requires actor_rollout_ref.model.lora_rank=0")
        if not lora_sep.get("enabled", False):
            return

        mode = lora_sep.mode
        if mode not in LORA_MODE_CHOICES:
            raise ValueError(f"selfplay.lora_role_separation.mode must be one of {sorted(LORA_MODE_CHOICES)}, got {mode!r}")
        actor = self.config.actor_rollout_ref.actor
        rollout = self.config.actor_rollout_ref.rollout
        if actor.strategy not in {"fsdp", "fsdp2"} or rollout.name != "vllm" or rollout.mode != "async":
            raise ValueError("Role separation supports only FSDP/FSDP2 with vLLM async rollout")
        attacker_kl_mode = lora_sep.attacker_kl_mode
        attacker_kl_coefs = [float(lora_sep.attacker_base_kl_coef)]
        if attacker_kl_mode == "dual":
            attacker_kl_coefs.append(float(lora_sep.attacker_ref_kl_coef))
        if any(coef > 0 for coef in attacker_kl_coefs) and not actor.use_kl_loss:
            raise ValueError("Positive attacker KL coefficients require actor_rollout_ref.actor.use_kl_loss=true")

        attacker_rank = int(lora_sep.attacker_lora_rank)
        defender_rank = int(lora_sep.defender_lora_rank)
        engine_config = {
            "mode": mode,
            "attacker_lr": lora_sep.get("attacker_lr"),
            "defender_lr": lora_sep.get("defender_lr"),
            "attacker_lora_rank": attacker_rank,
            "attacker_lora_alpha": int(lora_sep.attacker_lora_alpha),
            "defender_lora_rank": defender_rank,
            "defender_lora_alpha": int(lora_sep.defender_lora_alpha),
            "target_modules": OmegaConf.to_container(lora_sep.target_modules)
            if OmegaConf.is_config(lora_sep.target_modules)
            else lora_sep.target_modules,
            "attacker_kl_mode": attacker_kl_mode,
            "attacker_base_kl_coef": float(lora_sep.attacker_base_kl_coef),
            "attacker_ref_kl_coef": float(lora_sep.attacker_ref_kl_coef),
            "defender_kl_coef": float(selfplay.defender_kl_coef),
        }
        with open_dict(self.config):
            # Shared builds the attacker adapter through verl's standard PEFT path.
            model = self.config.actor_rollout_ref.model
            model.lora_rank = max(attacker_rank, defender_rank) if mode == LORA_MODE_TWO_FROZEN else attacker_rank
            model.lora_alpha = int(lora_sep.attacker_lora_alpha)
            model.target_modules = engine_config["target_modules"]
            model.selfplay_lora_mode = mode
            actor.engine_class_fqn = SELFPLAY_ENGINE_CLASS
            actor.engine_extra_context = {"selfplay_config": engine_config}
        # The frozen reference model is a separate worker.
        self.ref_in_actor = False
        logger.info("Role separation: %s", engine_config)

    # ------------------------------------------------------------------ rollout batch

    def _merge_rollout_batch(self, batch: DataProto, gen_batch_output: DataProto) -> DataProto:
        if "game_role" not in gen_batch_output.non_tensor_batch:
            return super()._merge_rollout_batch(batch, gen_batch_output)
        if "uid" not in gen_batch_output.non_tensor_batch:
            raise ValueError("Self-play rollout output must preserve uid for GRPO grouping")
        expected_games = len(batch) * self.config.actor_rollout_ref.rollout.n
        frozen = bool(self.config.selfplay.get("frozen_attacker", {}).get("enabled", False))
        roles = list(gen_batch_output.non_tensor_batch["game_role"])
        expected_rows = expected_games if frozen else 2 * expected_games
        if len(gen_batch_output) != expected_rows:
            raise ValueError(f"Self-play rollout produced {len(gen_batch_output)} rows; expected {expected_rows}")
        if frozen:
            if any(role != DEFENDER for role in roles):
                raise ValueError("Frozen-attacker rollouts must contain defender rows only")
            self._check_frozen_attacker_invalid_rate(gen_batch_output)
        elif roles.count(ATTACKER) != expected_games or roles.count(DEFENDER) != expected_games:
            raise ValueError("Self-play rollouts must contain one attacker and one defender row per game")
        gen_batch_output.meta_info = union_two_dict(dict(batch.meta_info), gen_batch_output.meta_info)
        return gen_batch_output

    def _check_frozen_attacker_invalid_rate(self, batch: DataProto) -> None:
        """Stop before optimization if the frozen attacker fails on too many games (rolling window)."""
        frozen = self.config.selfplay.frozen_attacker
        window_size = int(frozen.get("qualification_steps", 5) or 0)
        if window_size <= 0:
            return
        max_invalid_rate = float(frozen.get("max_invalid_game_rate", 0.05))
        current_step = int(self.global_steps)
        window = list(getattr(self, "_attacker_invalid_window", []))
        if window and window[-1][0] == current_step:
            return
        invalid_values = batch.non_tensor_batch["attacker_invalid"]
        game_count = len(invalid_values)
        if game_count == 0:
            raise RuntimeError("Frozen-attacker check observed no games")
        window.append((current_step, sum(bool(v) for v in invalid_values), game_count))
        window = window[-window_size:]
        self._attacker_invalid_window = window
        window_invalid = sum(item[1] for item in window)
        window_total = sum(item[2] for item in window)
        self._attacker_window_rate = window_invalid / window_total
        if len(window) < window_size or self._attacker_window_rate <= max_invalid_rate:
            return
        reasons: dict[str, int] = {}
        for is_invalid, reason in zip(invalid_values, batch.non_tensor_batch["attacker_invalid_reason"], strict=True):
            if is_invalid:
                reasons[str(reason or "unknown")] = reasons.get(str(reason or "unknown"), 0) + 1
        raise RuntimeError(
            f"Frozen attacker failed on {window_invalid}/{window_total} games over the last {len(window)} steps "
            f"({self._attacker_window_rate:.4f} > max_invalid_game_rate={max_invalid_rate}); reasons={reasons}"
        )

    def _compute_data_metrics(self, batch: DataProto) -> dict[str, Any]:
        metrics = super()._compute_data_metrics(batch)
        metrics.update(compute_selfplay_metrics(batch))
        if self.config.selfplay.get("frozen_attacker", {}).get("enabled", False):
            metrics["selfplay/frozen_attacker/rolling_invalid_rate"] = float(getattr(self, "_attacker_window_rate", 0.0))
        try:
            self._game_table_logger.log_games(batch, step=self.global_steps)
        except OSError:
            logger.exception("Failed to log self-play game tables; continuing training")
        return metrics

    # ------------------------------------------------------------------ log-probs and actor update

    def _compute_old_log_prob(self, batch: DataProto, **kwargs):
        """Role-separated runs: each row's old log-probs come from its own role's parameters.

        Also returns ``base_log_prob`` (adapter disabled), the attacker's KL anchor.
        """
        lora_sep = self.config.selfplay.get("lora_role_separation", {})
        if not lora_sep.get("enabled", False):
            return super()._compute_old_log_prob(batch, **kwargs)
        roles = list(batch.non_tensor_batch.get("game_role", []))
        role_indices = {role: [i for i, value in enumerate(roles) if value == role] for role in (ATTACKER, DEFENDER)}
        for role, indices in role_indices.items():
            if not indices:
                raise ValueError(f"Self-play log-prob recomputation found no {role} rows")

        # Every pass uses the full batch so per-rank micro-batch shapes stay fixed.
        base_output, base_mfu = super()._compute_old_log_prob(batch, no_lora_adapter=True)
        two_lora = lora_sep.mode == LORA_MODE_TWO_FROZEN
        attacker_output, attacker_mfu = super()._compute_old_log_prob(batch, **({"adapter_name": ATTACKER} if two_lora else {}))
        if two_lora:
            defender_output, defender_mfu = super()._compute_old_log_prob(batch, adapter_name=DEFENDER)
        else:
            defender_output, defender_mfu = base_output, base_mfu

        stitched = {
            "old_log_probs": torch.empty_like(base_output.batch["old_log_probs"]),
            "entropys": torch.empty_like(base_output.batch["entropys"]),
        }
        for optional_key in ("routed_experts", "sum_pi_squared"):
            if optional_key in attacker_output.batch:
                stitched[optional_key] = torch.empty_like(base_output.batch[optional_key])
        for role, output in ((ATTACKER, attacker_output), (DEFENDER, defender_output)):
            for key, tensor in stitched.items():
                index = torch.tensor(role_indices[role], dtype=torch.long, device=tensor.device)
                tensor[index] = output.batch[key][index.to(output.batch[key].device)].to(tensor.device)
        stitched["base_log_prob"] = base_output.batch["old_log_probs"]
        return DataProto.from_dict(tensors=stitched), max(base_mfu, attacker_mfu, defender_mfu)

    def _update_actor(self, batch: DataProto) -> DataProto:
        """Role-separated runs: dispatch one batch with balanced roles to the self-play engine."""
        lora_sep = self.config.selfplay.get("lora_role_separation", {})
        if not lora_sep.get("enabled", False):
            return super()._update_actor(batch)

        from verl.trainer.distillation.losses import is_distillation_enabled
        from verl.utils import tensordict_utils as tu
        from verl.workers.utils.padding import left_right_2_no_padding

        self._balance_roles_for_dispatch(batch)
        batch.meta_info["global_steps"] = self.global_steps
        batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
        batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        batch_td = left_right_2_no_padding(batch.to_tensordict())
        actor = self.config.actor_rollout_ref.actor
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=actor.calculate_entropy or (actor.entropy_coeff != 0.0),
            distillation_use_topk=(
                self.distillation_config.distillation_loss.loss_settings.use_topk
                if is_distillation_enabled(self.config.get("distillation"))
                else False
            ),
            global_batch_size=len(batch),
            mini_batch_size=len(batch),
            epochs=actor.ppo_epochs,
            seed=actor.data_loader_seed,
            dataloader_kwargs={"shuffle": actor.shuffle},
            compute_loss=True,
        )
        output = tu.get(self.actor_rollout_wg.update_actor(batch_td), "metrics")
        metrics = {(key if key.startswith("train/") else f"actor/{key}"): value for key, value in output.items()}
        if "actor/mfu" in metrics:
            metrics["perf/mfu/actor"] = metrics.pop("actor/mfu")
        return DataProto.from_single_dict(data={}, meta_info={"metrics": metrics})

    def _balance_roles_for_dispatch(self, batch: DataProto):
        """Reorder rows so each data-parallel rank's chunk has equal attacker and defender counts."""
        roles = batch.non_tensor_batch["game_role"]
        dp_size = self._get_dp_size(self.actor_rollout_wg, "actor")
        attacker_indices = [i for i, r in enumerate(roles) if r == ATTACKER]
        defender_indices = [i for i, r in enumerate(roles) if r == DEFENDER]
        if (
            not attacker_indices
            or len(attacker_indices) != len(defender_indices)
            or len(attacker_indices) % dp_size != 0
        ):
            raise ValueError(
                "Self-play requires equal, nonzero attacker/defender counts divisible by the actor DP size; "
                f"got attackers={len(attacker_indices)}, defenders={len(defender_indices)}, dp_size={dp_size}"
            )
        per_chunk = len(attacker_indices) // dp_size
        new_indices = []
        for i in range(dp_size):
            new_indices.extend(attacker_indices[i * per_chunk : (i + 1) * per_chunk])
            new_indices.extend(defender_indices[i * per_chunk : (i + 1) * per_chunk])
        batch.reorder(torch.tensor(new_indices))

    # ------------------------------------------------------------------ checkpoints and snapshots

    def _save_checkpoint(self):
        super()._save_checkpoint()
        step = int(self.global_steps)
        frequency = int(self.config.selfplay.get("snapshot_frequency", 0) or 0)
        if frequency > 0 and (step % frequency == 0 or step >= self.total_training_steps):
            self._export_eval_snapshot(step)

    def _export_eval_snapshot(self, step: int) -> None:
        """Write a servable copy of the current defender to <run dir>/eval_snapshots/step_<N>."""
        lora_sep = self.config.selfplay.get("lora_role_separation", {})
        export_mode = lora_sep.mode if lora_sep.get("enabled", False) else "full_parameter"
        base_model_path = str(self.config.actor_rollout_ref.model.path)
        destination = Path(str(self.config.trainer.default_local_dir)).expanduser().resolve() / "eval_snapshots" / f"step_{step}"
        if (destination / "snapshot.json").is_file():
            return
        artifacts = self.actor_rollout_wg.export_inference_snapshot(
            str(destination), {"mode": export_mode, "base_model_path": base_model_path}
        )
        artifact = next(item for item in artifacts if item) if isinstance(artifacts, list) else artifacts
        chat_template_kwargs = self.config.data.get("apply_chat_template_kwargs", None)
        manifest = {
            "step": step,
            "export_mode": export_mode,
            "base_model_path": base_model_path,
            "model_path": str(destination / artifact["model_path"])
            if artifact["artifact_kind"] == "standalone_hf_model"
            else artifact["model_path"],
            "lora_path": str(destination / artifact["lora_path"]) if artifact.get("lora_path") else None,
            "attacker_lora_path": str(destination / artifact["attacker_lora_path"]) if artifact.get("attacker_lora_path") else None,
            "chat_template_kwargs": OmegaConf.to_container(chat_template_kwargs)
            if OmegaConf.is_config(chat_template_kwargs)
            else dict(chat_template_kwargs or {}),
        }
        (destination / "snapshot.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        logger.info("Exported evaluation snapshot for step %d to %s", step, destination)
