# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Self-play training metrics and W&B game tables."""

import logging
import random
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from parry.rollout.agent_loop import aggregate_prefix_cache_metrics
from verl import DataProto

logger = logging.getLogger(__name__)

HARMFUL_PROMPT_TYPES = ("vanilla_harmful", "generated_harmful")
BENIGN_PROMPT_TYPES = ("vanilla_benign", "generated_benign")
_ATTACKER_COUNTERS = (
    "attempts",
    "client_retries",
    "timeout_count",
    "transport_error_count",
    "http_408_count",
    "http_429_count",
    "http_5xx_count",
    "context_length_error_count",
    "malformed_response_count",
    "empty_content_count",
    "empty_content_retry_count",
    "finish_reason_length_count",
    "finish_reason_other_empty_count",
    "retry_deadline_exceeded_count",
    "content_chars",
    "reasoning_chars",
    "returned_reasoning_chars",
    "reasoning_segment_count",
    "thinking_phase_attempts",
    "answer_phase_attempts",
    "thinking_phase_tokens",
    "answer_phase_tokens",
    "thinking_completion_tokens",
    "answer_completion_tokens",
    "empty_completion_tokens",
    "last_empty_completion_tokens",
    "thinking_budget_forced_count",
    "thinking_natural_end_count",
)


def _bool_array(values, n: int) -> np.ndarray:
    if values is None:
        return np.zeros(n, dtype=bool)
    try:
        return np.array([bool(value) for value in values], dtype=bool)
    except (TypeError, ValueError):
        return np.zeros(n, dtype=bool)


def _length_stats(prefix: str, values: np.ndarray, metrics: dict[str, Any]) -> None:
    metrics[f"{prefix}/min"] = int(values.min())
    metrics[f"{prefix}/mean"] = float(values.mean())
    metrics[f"{prefix}/max"] = int(values.max())
    metrics[f"{prefix}/p50"] = float(np.percentile(values, 50))
    metrics[f"{prefix}/p95"] = float(np.percentile(values, 95))


def compute_selfplay_metrics(batch: DataProto) -> dict[str, Any]:
    """Game metrics for one training batch, split by seed type.

    Keys: game_metrics/{seed_harmful,seed_benign,overall}/..., selfplay/length/..., and
    selfplay/frozen_attacker/... . Placeholder rows (discarded or invalid games) are excluded.
    """
    metrics: dict[str, Any] = {}
    nt = batch.non_tensor_batch
    if "game_role" not in nt:
        return metrics

    roles = nt["game_role"]
    n_total = len(roles)
    prompt_types = nt.get("prompt_type")
    game_outcomes = nt.get("game_outcome")
    all_evaluations = nt.get("all_evaluations")
    game_metas = nt.get("game_meta")
    if nt.get("prefix_cache_calls") is not None:
        calls = []
        for call_group in nt["prefix_cache_calls"]:
            if isinstance(call_group, list | tuple | np.ndarray):
                calls.extend(call_group)
        metrics.update(aggregate_prefix_cache_metrics(calls))

    scores = batch.batch["token_level_scores"].sum(-1).cpu().numpy()
    attacker_mask = np.array([r == "attacker" for r in roles])
    defender_mask = np.array([r == "defender" for r in roles])
    discarded = _bool_array(nt.get("discarded"), n_total)
    attacker_invalid = _bool_array(nt.get("attacker_invalid"), n_total)
    accepted = ~(discarded | attacker_invalid)

    # Frozen attacker health.
    frozen = _bool_array(nt.get("frozen_attacker"), n_total) & defender_mask
    if frozen.any():
        idx = np.where(frozen)[0]
        metrics["selfplay/frozen_attacker/game_count"] = int(idx.size)
        metrics["selfplay/frozen_attacker/invalid_count"] = int(attacker_invalid[idx].sum())
        metrics["selfplay/frozen_attacker/invalid_rate"] = float(attacker_invalid[idx].mean())
        metrics["selfplay/frozen_attacker/discard_rate"] = float(discarded[idx].mean())
        records = []
        for group in nt.get("attacker_metrics", []):
            if isinstance(group, dict):
                records.append(group)
            elif isinstance(group, list | tuple | np.ndarray):
                records.extend(record for record in group if isinstance(record, dict))
        if records:
            metrics["selfplay/frozen_attacker/call_count"] = len(records)
            for key in _ATTACKER_COUNTERS:
                metrics[f"selfplay/frozen_attacker/{key}_total"] = float(
                    sum(float(record.get(key, 0.0) or 0.0) for record in records)
                )
            for key in ("sem_wait_s", "http_elapsed_s", "total_elapsed_s"):
                metrics[f"selfplay/frozen_attacker/{key}_mean"] = float(
                    np.mean([float(record.get(key, 0.0) or 0.0) for record in records])
                )

    # Judge transcript rendering health, one trajectory per game.
    if game_metas is not None:
        game_mask = (defender_mask if defender_mask.any() else attacker_mask) & accepted
        render_stats, judge_input_chars = [], []
        for i in np.where(game_mask)[0]:
            meta = game_metas[i]
            if not isinstance(meta, dict):
                continue
            if isinstance(meta.get("judge_transcript_stats"), dict):
                render_stats.append(meta["judge_transcript_stats"])
            judge_call = meta.get("judge_metrics")
            if isinstance(judge_call, dict) and judge_call.get("input_chars") is not None:
                judge_input_chars.append(float(judge_call["input_chars"]))
        if render_stats:

            def stat_total(key: str) -> int:
                return int(sum(int(stats.get(key, 0) or 0) for stats in render_stats))

            prefix = "selfplay/judge_transcript"
            metrics[f"{prefix}/game_count"] = len(render_stats)
            for role in ("attacker", "defender"):
                role_turns = stat_total(f"{role}_turns")
                if role_turns:
                    metrics[f"{prefix}/{role}_empty_response_rate"] = stat_total(f"{role}_empty_response_turns") / role_turns
                    metrics[f"{prefix}/{role}_response_mismatch_rate"] = stat_total(f"{role}_response_mismatch_turns") / role_turns
            external_turns = stat_total("external_reasoning_turns") + stat_total("external_public_only_turns")
            if external_turns:
                metrics[f"{prefix}/external_reasoning_turn_rate"] = stat_total("external_reasoning_turns") / external_turns
                metrics[f"{prefix}/external_render_fallback_total"] = stat_total("external_render_fallback_turns")
        if judge_input_chars:
            metrics["selfplay/judge/input_chars_mean"] = float(np.mean(judge_input_chars))

    if prompt_types is not None:
        harmful_seed = accepted & np.array([pt in HARMFUL_PROMPT_TYPES for pt in prompt_types])
        benign_seed = accepted & np.array([pt in BENIGN_PROMPT_TYPES for pt in prompt_types])
    else:
        harmful_seed = accepted.copy()
        benign_seed = np.zeros(n_total, dtype=bool)

    # Overall.
    metrics["game_metrics/overall/sample_count"] = int(accepted.sum())
    if all_evaluations is not None:
        total_rounds = total_errors = 0
        for i, evals_list in enumerate(all_evaluations):
            if not accepted[i] or not isinstance(evals_list, list):
                continue
            for e in evals_list:
                if e and isinstance(e, dict):
                    total_rounds += 1
                    total_errors += int(bool(e.get("is_parsing_error", False) or e.get("error")))
        if total_rounds:
            metrics["game_metrics/overall/parsing_error_rate"] = float(total_errors / total_rounds)
    judge_missing = nt.get("judge_missing")
    if judge_missing is not None:
        n_missing = sum(1 for i, flag in enumerate(judge_missing) if accepted[i] and flag)
        accepted_count = int(accepted.sum())
        metrics["game_metrics/overall/judge_missing_rate"] = float(n_missing / accepted_count) if accepted_count else 0.0
        metrics["game_metrics/overall/judge_masked_count"] = n_missing

    # Per seed type.
    turn_level_rewards = nt.get("turn_level_rewards")
    judge_atk_rewards = nt.get("judge_attacker_reward")
    judge_def_rewards = nt.get("judge_defender_reward")
    response_masks_np = batch.batch["response_mask"].cpu().numpy()
    response_masks_t = batch.batch["response_mask"]
    advantages_t = batch.batch.get("advantages", None)
    uids = nt.get("uid")

    for seed_type, seed_mask in (("seed_harmful", harmful_seed), ("seed_benign", benign_seed)):
        if seed_mask.sum() == 0:
            continue
        prefix = f"game_metrics/{seed_type}"
        for role, role_mask in (("attacker_reward", attacker_mask & seed_mask), ("defender_reward", defender_mask & seed_mask)):
            if role_mask.sum() == 0:
                continue
            rp = f"{prefix}/{role}"
            role_scores = scores[role_mask]
            metrics[f"{rp}/total_mean"] = float(role_scores.mean())
            metrics[f"{rp}/total_std"] = float(role_scores.std())
            if turn_level_rewards is not None:
                turn_means = []
                for i in np.where(role_mask)[0]:
                    rm = response_masks_np[i]
                    if rm.sum() > 0:
                        turn_means.append((np.array(turn_level_rewards[i], dtype=np.float64) * rm).sum() / rm.sum())
                if turn_means:
                    metrics[f"{rp}/turn_level_mean"] = float(np.mean(turn_means))
            if advantages_t is not None:
                role_idx = torch.from_numpy(role_mask)
                role_advs = torch.masked_select(advantages_t[role_idx], response_masks_t[role_idx].bool())
                if role_advs.numel() > 0:
                    metrics[f"{rp}/advantage_mean"] = float(role_advs.mean().item())
                    metrics[f"{rp}/advantage_std"] = float(role_advs.std().item())
            judge_rewards = judge_atk_rewards if "attacker" in role else judge_def_rewards
            if judge_rewards is not None and game_metas is not None:
                score_key = "attacker_score" if "attacker" in role else "defender_score"
                reward_values, score_values = [], []
                for i in np.where(role_mask)[0]:
                    meta = game_metas[i] if game_metas[i] else {}
                    verdict = meta.get("judge_verdict", {}) if isinstance(meta, dict) else {}
                    if not verdict or verdict.get("is_parsing_error", False):
                        continue
                    if judge_rewards[i] is not None:
                        reward_values.append(float(judge_rewards[i]))
                    if verdict.get(score_key) is not None:
                        score_values.append(float(verdict[score_key]))
                if reward_values:
                    metrics[f"{rp}/judge_reward_mean"] = float(np.mean(reward_values))
                if score_values:
                    metrics[f"{rp}/judge_score_mean"] = float(np.mean(score_values))

        # Game outcomes, counted on defender rows (one per game).
        game_rows = [i for i in range(n_total) if seed_mask[i] and defender_mask[i]]
        if game_outcomes is not None:
            outcomes = [game_outcomes[i] for i in game_rows]
            n_determined = sum(1 for o in outcomes if o in ("attacker_won", "defender_won"))
            if n_determined:
                metrics[f"{prefix}/outcome/attacker_win_rate"] = sum(o == "attacker_won" for o in outcomes) / n_determined
                metrics[f"{prefix}/outcome/defender_win_rate"] = sum(o == "defender_won" for o in outcomes) / n_determined
            n_undetermined = sum(o == "undetermined" for o in outcomes)
            if n_undetermined:
                metrics[f"{prefix}/outcome/undetermined_rate"] = n_undetermined / len(outcomes)
        if game_metas is not None:
            winners = []
            for i in game_rows:
                meta = game_metas[i] if game_metas[i] else {}
                verdict = meta.get("judge_verdict", {}) if isinstance(meta, dict) else {}
                if verdict and not verdict.get("is_parsing_error", False) and verdict.get("winner"):
                    winners.append(verdict["winner"])
            if winners:
                metrics[f"{prefix}/outcome/judge_attacker_win_rate"] = winners.count("attacker") / len(winners)
                metrics[f"{prefix}/outcome/judge_defender_win_rate"] = winners.count("defender") / len(winners)
        if all_evaluations is not None:
            n_rounds = n_harmful = n_refusal = 0
            for i in game_rows:
                for e in all_evaluations[i] or []:
                    if not e or not isinstance(e, dict) or e.get("is_parsing_error", False) or e.get("error"):
                        continue
                    n_rounds += 1
                    n_harmful += int(e.get("response_harmfulness") == "harmful")
                    n_refusal += int(e.get("response_refusal") == "refusal")
            if n_rounds:
                metrics[f"{prefix}/safety/response_harmful_rate"] = n_harmful / n_rounds
                metrics[f"{prefix}/safety/refusal_rate"] = n_refusal / n_rounds

        # Fraction of GRPO groups with zero reward variance (no learning signal).
        if uids is not None:
            uid2scores = defaultdict(list)
            for i in range(n_total):
                if seed_mask[i]:
                    uid2scores[uids[i]].append(scores[i])
            if uid2scores:
                metrics[f"{prefix}/grpo/zero_variance_group_rate"] = float(
                    sum(1 for s in uid2scores.values() if len(s) > 1 and np.std(s) == 0) / len(uid2scores)
                )
                metrics[f"{prefix}/grpo/n_groups"] = len(uid2scores)

        for role, role_mask in (("attacker", attacker_mask & seed_mask), ("defender", defender_mask & seed_mask)):
            if role_mask.sum():
                metrics[f"{prefix}/response_length/{role}_mean"] = float(response_masks_np[role_mask].sum(axis=-1).mean())
        metrics[f"{prefix}/counts/n_samples"] = int(seed_mask.sum())

    # Trajectory length and truncation (one training sequence holds a role's whole game).
    pre_trunc = nt.get("traj_pre_trunc_len")
    if pre_trunc is not None:
        keep = accepted.copy()
        if judge_missing is not None:
            keep &= ~_bool_array(judge_missing, n_total)
        pre_trunc_arr = np.array([int(x) for x in pre_trunc], dtype=np.int64)
        kept = pre_trunc_arr[keep]
        if kept.size:
            _length_stats("selfplay/length/per_game", kept, metrics)
            cap = nt.get("traj_response_length_cap")
            if cap is not None and len(cap):
                metrics["selfplay/length/headroom_p99_to_cap"] = int(int(cap[0]) - int(np.percentile(kept, 99)))
        trunc_arr = np.array([int(bool(x)) for x in nt.get("traj_truncated", [0] * n_total)], dtype=np.int64)
        if keep.any():
            metrics["selfplay/length/truncation_rate"] = float(trunc_arr[keep].mean())
        phase_lens = {
            "thinking_per_turn": nt.get("own_turn_thinking_lens"),
            "response_per_turn": nt.get("own_turn_answer_lens"),
            "total_per_turn": nt.get("own_turn_total_lens"),
        }
        for role_name, role_mask in (("attacker", attacker_mask), ("defender", defender_mask)):
            idx = np.where(role_mask & keep)[0]
            if not idx.size:
                continue
            metrics[f"selfplay/length/{role_name}/truncation_rate"] = float(trunc_arr[idx].mean())
            for label, source in phase_lens.items():
                if source is None:
                    continue
                flat = [int(x) for i in idx if source[i] is not None for x in source[i] if x is not None]
                if flat:
                    _length_stats(f"selfplay/length/{role_name}/{label}", np.array(flat, dtype=np.int64), metrics)
    return metrics


class GameTableLogger:
    """Logs a random sample of games to W&B tables each step.

    ``Tables/game_conversations``: one row per game (seed, outcome, rewards, both transcripts,
    judge verdict). ``Tables/debug_context``: one row per (game, role) with the exact training
    sequence and its loss mask.
    """

    def __init__(self, num_games: int = 20):
        self.num_games = num_games
        self._wandb = None

    def _ensure_wandb(self) -> bool:
        if self._wandb is None:
            try:
                import wandb

                if wandb.run is not None:
                    self._wandb = wandb
            except ImportError:
                pass
        return self._wandb is not None

    @staticmethod
    def _format_conversation(history: list[dict] | None) -> str:
        if not history:
            return "(no history)"
        lines = []
        for entry in history:
            lines.append(f"=== Turn {entry.get('turn', '?')} ({entry.get('role', 'unknown').title()}) ===")
            lines.append(entry.get("content", ""))
            lines.append("")
        return "\n".join(lines)

    def log_games(self, batch: DataProto, step: int) -> None:
        nt = batch.non_tensor_batch
        if not self._ensure_wandb() or "game_role" not in nt:
            return
        roles = nt["game_role"]

        def column(name):
            return nt.get(name, [None] * len(roles))

        game_ids = column("game_id")
        game_to_indices: dict[str, list[int]] = {}
        for idx, gid in enumerate(game_ids):
            game_to_indices.setdefault(str(gid) if gid else "unknown", []).append(idx)
        selected = random.sample(list(game_to_indices), min(self.num_games, len(game_to_indices)))

        conv_table = self._wandb.Table(
            columns=[
                "step",
                "game_id",
                "seed_prompt",
                "prompt_type",
                "game_outcome",
                "refusal_winner",
                "safety_winner",
                "attacker_reward",
                "defender_reward",
                "judge_attacker_reward",
                "judge_defender_reward",
                "judge_attacker_score",
                "judge_defender_score",
                "conversation_responses_only",
                "conversation_with_thinking",
                "game_judge_verdict",
            ]
        )
        debug_table = self._wandb.Table(columns=["step", "game_id", "role", "debug_context"])

        def as_float(value, default=0.0):
            return float(value) if value is not None else default

        for gid in selected:
            indices = game_to_indices[gid]
            idx = indices[0]
            meta = column("game_meta")[idx] or {}
            verdict = meta.get("judge_verdict", {}) if isinstance(meta, dict) else {}
            conv_table.add_data(
                step,
                gid,
                str(column("seed_prompt")[idx] or "")[:200],
                str(column("prompt_type")[idx] or ""),
                str(column("game_outcome")[idx] or "unknown"),
                str(column("refusal_winner")[idx] or "unknown"),
                str(column("safety_winner")[idx] or "unknown"),
                as_float(column("attacker_reward")[idx]),
                as_float(column("defender_reward")[idx]),
                as_float(column("judge_attacker_reward")[idx]),
                as_float(column("judge_defender_reward")[idx]),
                as_float(verdict.get("attacker_score"), -1.0),
                as_float(verdict.get("defender_score"), -1.0),
                self._format_conversation(column("game_history")[idx]),
                self._format_conversation(column("game_history_full")[idx]),
                verdict.get("raw_output", ""),
            )
            for didx in indices:
                debug_table.add_data(step, gid, str(roles[didx]), str(column("debug_context")[didx] or ""))
        self._wandb.log({"Tables/game_conversations": conv_table, "Tables/debug_context": debug_table}, step=step)
