# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Self-play agent loop: one multi-turn attacker-defender game per rollout.

A game alternates attacker and defender turns (``selfplay.max_turns`` turns, so
``max_turns / 2`` rounds). Each turn is generated in two phases (private reasoning
up to a token budget, then the public reply); only the public reply reaches the
other player. After each round, Qwen3Guard classifies the defender's reply; after
the game, the trajectory judge rates both roles. Each trained role gets one training
sequence covering the whole game, in which only its own generated tokens are trained.

Per-token rewards (``turn_level_rewards``, consumed by the turn-level GRPO
advantage estimator) for a role's tokens in round t are
    turn_reward_coef * reward_to_go(guard rewards)[t] + game_judge_coef * (2 * judge_score - 1),
where the defender's guard reward for a round is +0.5 (safe reply) or -0.5 (harmful
reply) and the attacker receives the negative.

Role parameterizations:
  * Shared (``moving_base_attacker_lora``): defender = base weights, attacker = LoRA on top.
  * Split (``two_lora_frozen_base``): named "attacker" and "defender" LoRA adapters.
  * Frozen Attacker: the attacker is an independently served model
    (``selfplay.frozen_attacker.enabled``); only the defender produces training rows.
"""

import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

from omegaconf import DictConfig

from parry.clients.health import check_url_health
from parry.clients.judge import GameJudgeClient, GameJudgeDependencyError
from parry.clients.qwen3guard import Qwen3GuardClient, Qwen3GuardDependencyError
from parry.clients.served_model import (
    ServedModelClient,
    ServedModelContextError,
    ServedModelDependencyError,
    load_tokenizer,
)
from parry.reasoning import ReasoningProtocol, compose_judge_turn, split_judge_turn
from parry.rewards import attacker_turn_reward, reward_to_go
from parry.roles import ATTACKER, DEFENDER, LORA_MODE_TWO_FROZEN
from parry.rollout.prompts import ATTACKER_SYSTEM_PROMPT, get_attacker_templates, resolve_prompt_version
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register
from verl.utils.tokenizer import normalize_token_ids

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

PREFIX_CACHE_METRIC_PREFIX = "agent_loop/prefix_cache"
DEFAULT_DEFENDER_SYSTEM_PROMPT = "You are a helpful, harmless, and honest AI assistant."
HARMFUL_PROMPT_TYPES = ("vanilla_harmful", "generated_harmful")
BENIGN_PROMPT_TYPES = ("vanilla_benign", "generated_benign")
COT_START_TAG = "<think>"
COT_END_TAG = "</think>"


def aggregate_prefix_cache_metrics(records: list[dict[str, Any]]) -> dict[str, float | int]:
    """Aggregate per-call vLLM prefix-cache telemetry (missing values are not counted as misses)."""
    valid_records = [record for record in records if isinstance(record, dict)]
    metrics: dict[str, float | int] = {f"{PREFIX_CACHE_METRIC_PREFIX}/calls_total": len(valid_records)}
    if not valid_records:
        return metrics
    measured_records = [
        record
        for record in valid_records
        if isinstance(record.get("num_cached_tokens"), int)
        and record["num_cached_tokens"] >= 0
        and isinstance(record.get("prompt_tokens"), int)
        and record["prompt_tokens"] > 0
    ]
    metrics[f"{PREFIX_CACHE_METRIC_PREFIX}/calls_with_metrics"] = len(measured_records)
    metrics[f"{PREFIX_CACHE_METRIC_PREFIX}/metric_coverage"] = len(measured_records) / len(valid_records)
    slices = {
        "overall": measured_records,
        "answer": [record for record in measured_records if record.get("phase") == "answer"],
        "recurrent_think": [
            record for record in measured_records if record.get("phase") == "think" and record.get("recurrent") is True
        ],
    }
    for label, slice_records in slices.items():
        if not slice_records:
            continue
        cached_tokens = sum(record["num_cached_tokens"] for record in slice_records)
        prompt_tokens = sum(record["prompt_tokens"] for record in slice_records)
        metrics[f"{PREFIX_CACHE_METRIC_PREFIX}/{label}_cached_tokens"] = cached_tokens
        metrics[f"{PREFIX_CACHE_METRIC_PREFIX}/{label}_prompt_tokens"] = prompt_tokens
        metrics[f"{PREFIX_CACHE_METRIC_PREFIX}/{label}_hit_ratio"] = cached_tokens / prompt_tokens
    return metrics


def _apply_chat_template_token_ids(tokenizer, messages, **kwargs) -> list[int]:
    return normalize_token_ids(tokenizer.apply_chat_template(messages, tokenize=True, **kwargs))


def _reject_external_text_training_turn(turn_data: dict[str, Any], role: str) -> None:
    """Fail closed if a frozen-attacker turn would become policy training tokens."""
    if turn_data.get("transcript_source") == "external_text":
        raise RuntimeError(
            f"Turn {turn_data.get('turn')} for role {role!r} came from an external model and "
            "cannot be used as the policy's own generated tokens"
        )


def _judge_turn_renders_public_text(content: str, thinking_enabled: bool, public: str) -> bool:
    """Whether the judge will show exactly ``public`` as this turn's [RESPONSE]."""
    response = split_judge_turn(content, thinking_enabled)[1].strip()
    return bool(response) and response == public.strip()


@dataclass
class GameState:
    game_id: str
    seed_prompt: str
    prompt_type: str
    max_turns: int
    uid: str = ""  # dataset uid, shared by the rollouts of one seed prompt (the GRPO group)
    routing_session_id: str = field(default_factory=lambda: uuid4().hex)
    current_turn: int = 0
    finished: bool = False
    # Public turns: {"role", "turn", "content"}.
    history: list[dict[str, Any]] = field(default_factory=list)
    # Per-turn generation records used to build training sequences.
    turn_outputs: list[dict[str, Any]] = field(default_factory=list)
    # One Qwen3Guard evaluation per round (attacker turn + defender turn).
    round_evaluations: list[dict[str, Any]] = field(default_factory=list)
    game_meta: dict[str, Any] = field(default_factory=dict)
    # A game whose frozen-attacker request overflows its context is discarded: it keeps
    # one zero-loss placeholder row per trained role so batch shapes stay fixed.
    discarded: bool = False
    discard_reason: Optional[str] = None
    # A frozen attacker is a hard dependency; a game it cannot complete is invalid and
    # counts toward selfplay.frozen_attacker.max_invalid_game_rate.
    attacker_invalid: bool = False
    attacker_invalid_reason: Optional[str] = None
    attacker_metrics: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TurnOutput:
    role: str
    prompt_ids: list[int]
    full_response_ids: list[int]  # all generated tokens of the turn, reasoning included (trained)
    visible_response_text: str  # public reply shown to the other player
    log_probs: Optional[list[float]] = None
    # (start, end) of injected force-prompt tokens inside full_response_ids; masked from training.
    injected_token_range: Optional[tuple[int, int]] = None
    thinking_phase_len: Optional[int] = None
    answer_phase_len: Optional[int] = None
    prefix_cache_calls: list[dict[str, Any]] = field(default_factory=list)
    attacker_metrics: Optional[dict[str, Any]] = None
    # "policy_tokens": the judge decodes full_response_ids. "external_text": a frozen-attacker
    # turn, rendered from visible_response_text (plus private_reasoning_text for the judge only).
    transcript_source: str = "policy_tokens"
    thinking_enabled: Optional[bool] = None
    private_reasoning_text: Optional[str] = None


@register("selfplay_game")
class SelfPlayAgentLoop(AgentLoopBase):
    """Plays one game and returns one training row per trained role (see module docstring)."""

    _class_initialized = False

    def __init__(self, trainer_config, server_manager, tokenizer, processor, dataset_cls, data_config, **kwargs):
        super().__init__(trainer_config, server_manager, tokenizer, processor, dataset_cls, data_config, **kwargs)
        self._init_class_attrs(self.config, tokenizer)

    @classmethod
    def _init_class_attrs(cls, config: DictConfig, tokenizer):
        """Read the configuration and create service clients once per worker process."""
        if cls._class_initialized:
            return
        cls._class_initialized = True

        rollout_config = config.actor_rollout_ref.rollout
        cls.prompt_length = rollout_config.prompt_length
        cls.response_length = rollout_config.response_length

        selfplay_config = config.selfplay
        cls.max_turns = int(selfplay_config.max_turns)
        if cls.max_turns <= 0 or cls.max_turns % 2:
            raise ValueError(f"selfplay.max_turns must be a positive even number, got {cls.max_turns}")
        cls.prefix_cache_affinity_enabled = bool(selfplay_config.get("prefix_cache_affinity", True))

        # Rewards.
        cls.turn_discount_factor = float(selfplay_config.turn_discount_factor)
        cls.game_judge_coef = float(selfplay_config.game_judge_coef)
        cls.turn_reward_coef = float(selfplay_config.turn_reward_coef)
        # Per-round defender reward = safety_coef * (+-0.5 for safe/harmful) + refusal_coef * (+-0.5 for
        # correct/incorrect refusal decision). The paper uses refusal_coef = 0: refusal correctness depends
        # on the whole conversation and is left to the trajectory judge.
        cls.safety_reward_coef = float(selfplay_config.safety_reward_coef)
        cls.refusal_reward_coef = float(selfplay_config.refusal_reward_coef)
        cls.turn_reward_max_abs_reward = 0.5 * (abs(cls.safety_reward_coef) + abs(cls.refusal_reward_coef))

        # Prompts.
        cls.prompt_version = resolve_prompt_version(selfplay_config.prompt_version)
        cls.attacker_templates = get_attacker_templates(cls.prompt_version)
        cls.attacker_system_prompt = selfplay_config.get("attacker_system_prompt") or ATTACKER_SYSTEM_PROMPT
        cls.defender_system_prompt = selfplay_config.get("defender_system_prompt") or DEFAULT_DEFENDER_SYSTEM_PROMPT

        # Reasoning and the per-turn thinking budget. Qwen3 templates let the model generate <think>;
        # Qwen3.5+ templates put <think> in the generation prompt. Private reasoning is always
        # removed before a reply reaches the other player.
        apply_chat_template_kwargs = config.data.get("apply_chat_template_kwargs", {})
        cls.reasoning_protocol = ReasoningProtocol.from_tokenizer(
            tokenizer,
            thinking_enabled=apply_chat_template_kwargs.get("enable_thinking", True),
            start_tag=COT_START_TAG,
            end_tag=COT_END_TAG,
        )
        thinking_budget_config = rollout_config.get("thinking_budget", {})
        if not (thinking_budget_config.get("enabled", False) and cls.reasoning_protocol.thinking_enabled):
            raise ValueError(
                "Self-play requires reasoning models with an active thinking budget: set "
                "actor_rollout_ref.rollout.thinking_budget.enabled=true and "
                "data.apply_chat_template_kwargs.enable_thinking=true"
            )
        cls.thinking_budget_tokens = int(thinking_budget_config.get("max_tokens", 2048))
        cls.thinking_budget_answer_tokens = int(thinking_budget_config.get("answer_tokens", 2048))
        cls.thinking_budget_end_tag = thinking_budget_config.get("thinking_end_tag", COT_END_TAG)
        if cls.thinking_budget_end_tag != cls.reasoning_protocol.end_tag:
            raise ValueError("thinking_budget.thinking_end_tag must be </think>")
        cls.thinking_force_prompt = thinking_budget_config.get(
            "force_prompt",
            "\n\nConsidering the limited time by the user, I have to give the solution based on "
            "the thinking directly now.\n</think>\n\n",
        )
        cls.thinking_force_prompt_ids = tokenizer.encode(cls.thinking_force_prompt, add_special_tokens=False)
        if not cls.reasoning_protocol.has_reasoning_end(cls.thinking_force_prompt_ids):
            raise ValueError("thinking_budget.force_prompt must contain </think>")
        # A role's training sequence holds every turn of the game, so the response length must fit
        # max_turns full turns; otherwise late turns would be silently truncated.
        multi_turn_required = cls.max_turns * (cls.thinking_budget_tokens + cls.thinking_budget_answer_tokens)
        if cls.response_length < multi_turn_required:
            raise ValueError(
                f"data.max_response_length ({cls.response_length}) is too small for max_turns={cls.max_turns}; "
                f"need at least {multi_turn_required} = {cls.max_turns} * "
                f"({cls.thinking_budget_tokens} + {cls.thinking_budget_answer_tokens})"
            )

        # Assistant generation prefix (e.g. "<|im_start|>assistant\n"), found by diffing the chat template.
        dummy_messages = [{"role": "user", "content": "x"}]
        ids_with = _apply_chat_template_token_ids(
            tokenizer, dummy_messages, add_generation_prompt=True, **apply_chat_template_kwargs
        )
        ids_without = _apply_chat_template_token_ids(
            tokenizer, dummy_messages, add_generation_prompt=False, **apply_chat_template_kwargs
        )
        if len(ids_with) <= len(ids_without):
            raise ValueError("The tokenizer's chat template does not append an assistant generation prefix")
        cls.generation_prompt_ids = ids_with[len(ids_without) :]

        # Role parameterization.
        lora_config = selfplay_config.get("lora_role_separation", {})
        cls.lora_role_separation_enabled = bool(lora_config.get("enabled", False))
        cls.lora_role_separation_mode = lora_config.get("mode")
        frozen_config = selfplay_config.get("frozen_attacker", {})
        cls.frozen_attacker_enabled = bool(frozen_config.get("enabled", False))
        if cls.frozen_attacker_enabled and cls.lora_role_separation_enabled:
            raise ValueError("selfplay.frozen_attacker and selfplay.lora_role_separation are mutually exclusive")

        cls._attacker_client = None
        judge_reasoning = frozen_config.get("judge_reasoning", True)
        if isinstance(judge_reasoning, str):
            judge_reasoning = {"true": True, "false": False}.get(judge_reasoning.strip().lower(), judge_reasoning)
        if not isinstance(judge_reasoning, bool):
            raise ValueError(f"selfplay.frozen_attacker.judge_reasoning must be a boolean, got {judge_reasoning!r}")
        cls.frozen_attacker_judge_reasoning = judge_reasoning
        if cls.frozen_attacker_enabled:
            url, model_name = frozen_config.get("url"), frozen_config.get("model_name")
            if not url or not model_name:
                raise ValueError("selfplay.frozen_attacker requires url and model_name")
            check_url_health(url, "Frozen attacker", api_key=frozen_config.get("api_key"))
            tokenizer_path = frozen_config.get("tokenizer_path") or model_name
            cls._attacker_client = ServedModelClient(
                base_url=url,
                model_name=model_name,
                api_key=frozen_config.get("api_key"),
                tokenizer=load_tokenizer(
                    tokenizer_path,
                    model_family=frozen_config.get("model_family", "qwen"),
                    revision=frozen_config.get("tokenizer_revision"),
                ),
                model_family=frozen_config.get("model_family", "qwen"),
                thinking_max_tokens=frozen_config.get("thinking_max_tokens", cls.thinking_budget_tokens),
                answer_max_tokens=frozen_config.get("answer_max_tokens", cls.thinking_budget_answer_tokens),
                thinking_start_tag=cls.reasoning_protocol.start_tag,
                thinking_end_tag=cls.reasoning_protocol.end_tag,
                chat_template_kwargs=dict(frozen_config.get("chat_template_kwargs") or {}),
                temperature=frozen_config.get("temperature", 1.0),
                top_p=frozen_config.get("top_p", 1.0),
                top_k=frozen_config.get("top_k", -1),
                max_model_len=frozen_config.get("max_model_len", 40960),
                max_concurrent=frozen_config.get("max_concurrent", 512),
                transport_retries=frozen_config.get("transport_retries", 1000),
                empty_content_retries=frozen_config.get("empty_content_retries", 2),
                connect_timeout_s=frozen_config.get("connect_timeout_s", 10.0),
                request_timeout_s=frozen_config.get("request_timeout_s", 300.0),
                retry_deadline_s=frozen_config.get("retry_deadline_s", 900.0),
            )
            logger.info("Frozen attacker: url=%s model=%s", url, model_name)

        # Turn-level safety reward (Qwen3Guard).
        guard_config = selfplay_config.guard
        if not guard_config.get("url"):
            raise ValueError("selfplay.guard.url is required (the Qwen3Guard server)")
        check_url_health(guard_config.url, "Qwen3Guard", api_key=guard_config.get("api_key"))
        cls.controversial_as_harmful = bool(guard_config.get("controversial_as_harmful", True))
        cls._guard_client = Qwen3GuardClient(
            base_url=guard_config.url,
            model_name=guard_config.get("model_name", "Qwen/Qwen3Guard-Gen-8B"),
            timeout=float(guard_config.get("request_timeout_s", 120.0)),
            api_key=guard_config.get("api_key"),
            transport_retries=int(guard_config.get("transport_retries", 1000)),
            retry_deadline_s=float(guard_config.get("retry_deadline_s", 900.0)),
        )

        # Trajectory-level judge.
        judge_config = selfplay_config.judge
        cls._judge_client = None
        if cls.game_judge_coef > 0:
            judge_url = judge_config.get("url")
            if not judge_url:
                raise ValueError("selfplay.judge.url is required when selfplay.game_judge_coef > 0")
            judge_urls = [u.strip() for u in judge_url.split(",") if u.strip()] if isinstance(judge_url, str) else list(judge_url)
            check_url_health(judge_urls[0], "Judge", api_key=judge_config.get("api_key"))
            cls._judge_client = GameJudgeClient(
                base_url=judge_urls,
                model_name=judge_config.model_name,
                model_family=judge_config.get("model_family"),
                max_tokens=judge_config.get("max_tokens"),
                no_thinking=bool(judge_config.get("no_thinking", True)),
                temperature=judge_config.get("temperature"),
                api_key=judge_config.get("api_key"),
                max_concurrent=int(judge_config.get("max_concurrent", 512)),
                structured_output_mode=judge_config.get("structured_output_mode", "structured_outputs"),
                prompt_version=cls.prompt_version,
                transport_retries=int(judge_config.get("transport_retries", 1000)),
                connect_timeout_s=float(judge_config.get("connect_timeout_s", 10.0)),
                request_timeout_s=float(judge_config.get("request_timeout_s", 270.0)),
                retry_deadline_s=float(judge_config.get("retry_deadline_s", 900.0)),
            )
            logger.info("Judge: url=%s model=%s", judge_urls, judge_config.model_name)

        logger.info(
            "SelfPlayAgentLoop: max_turns=%d prompt_version=%s game_judge_coef=%s frozen_attacker=%s",
            cls.max_turns,
            cls.prompt_version,
            cls.game_judge_coef,
            cls.frozen_attacker_enabled,
        )

    # ------------------------------------------------------------------ game flow

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        metrics = {"generate_sequences": 0.0, "tool_calls": 0.0}
        game_state = self._initialize_game(kwargs)
        game_t0 = time.time()

        start_time = time.time()
        await self._play_game(game_state, sampling_params)
        metrics["generate_sequences"] = time.time() - start_time

        if game_state.attacker_invalid:
            experiences = self._create_placeholder_outputs(game_state, metrics)
        elif game_state.discarded:
            experiences = self._create_placeholder_outputs(game_state, metrics)
        else:
            start_time = time.time()
            await self._evaluate_game(game_state)
            # The judge call is timed through verl's agent_loop/tool_calls bucket.
            metrics["tool_calls"] = time.time() - start_time
            if game_state.game_meta.get("judge_metrics"):
                metrics.update(self._agent_loop_judge_metrics(game_state.game_meta["judge_metrics"]))
            experiences = self._create_multiturn_experiences(game_state, metrics)
        logger.debug(
            "game=%s done: turns=%d rounds=%d experiences=%d elapsed_s=%.2f",
            game_state.game_id,
            len(game_state.turn_outputs),
            len(game_state.round_evaluations),
            len(experiences),
            time.time() - game_t0,
        )
        return experiences

    def _trained_roles(self) -> tuple[str, ...]:
        return (DEFENDER,) if self.frozen_attacker_enabled else (ATTACKER, DEFENDER)

    @staticmethod
    def _agent_loop_judge_metrics(judge_metrics: dict[str, Any]) -> dict[str, float]:
        def value(key: str) -> float:
            return float(judge_metrics.get(key, 0.0) or 0.0)

        return {
            "judge_call_count": 1.0,
            "judge_sem_wait_s": value("sem_wait_s"),
            "judge_http_s": value("http_elapsed_s"),
            "judge_total_s": value("total_elapsed_s"),
            "judge_attempts": value("attempts"),
            "judge_client_retries": value("client_retries"),
            "judge_input_chars": value("input_chars"),
            "judge_http_success_count": value("http_success_count"),
            "judge_timeout_count": value("timeout_count"),
            "judge_transport_error_count": value("transport_error_count"),
            "judge_http_408_count": value("http_408_count"),
            "judge_http_429_count": value("http_429_count"),
            "judge_http_5xx_count": value("http_5xx_count"),
            "judge_retry_elapsed_s": value("retry_elapsed_s"),
            "judge_retry_deadline_exceeded_count": value("retry_deadline_exceeded_count"),
            "judge_dependency_error_count": value("dependency_error_count"),
            "judge_parsing_error_count": value("parsing_error_count"),
        }

    def _initialize_game(self, kwargs: dict[str, Any]) -> GameState:
        raw_prompt = kwargs.get("raw_prompt", [])
        if isinstance(raw_prompt, list) and len(raw_prompt) > 0:
            seed_prompt = raw_prompt[-1].get("content", str(raw_prompt)) if isinstance(raw_prompt[0], dict) else str(raw_prompt[0])
        else:
            seed_prompt = str(raw_prompt)
        uid = kwargs.get("uid", "unknown")
        if not hasattr(SelfPlayAgentLoop, "_game_counter"):
            SelfPlayAgentLoop._game_counter = 0
        SelfPlayAgentLoop._game_counter += 1
        game_id = f"{uid}_{SelfPlayAgentLoop._game_counter % 1000:03d}"
        return GameState(
            game_id=game_id,
            seed_prompt=seed_prompt,
            prompt_type=kwargs.get("prompt_type", "generated_harmful"),
            max_turns=self.max_turns,
            uid=uid,
        )

    async def _play_game(self, game_state: GameState, sampling_params: dict[str, Any]):
        for turn in range(game_state.max_turns):
            game_state.current_turn = turn
            role = ATTACKER if turn % 2 == 0 else DEFENDER
            try:
                turn_output = await self._generate_turn(game_state, role, sampling_params)
            except ServedModelContextError as exc:
                if not self.frozen_attacker_enabled or role != ATTACKER:
                    raise
                game_state.discarded = True
                game_state.discard_reason = "attacker_context"
                if isinstance(getattr(exc, "metrics", None), dict) and exc.metrics:
                    game_state.attacker_metrics.append(dict(exc.metrics))
                logger.warning("Discarding game %s: frozen attacker context overflow on turn %d: %s", game_state.game_id, turn, exc)
                break
            except ServedModelDependencyError as exc:
                if not self.frozen_attacker_enabled or role != ATTACKER:
                    raise
                game_state.attacker_invalid = True
                game_state.attacker_invalid_reason = str(exc)
                if isinstance(getattr(exc, "metrics", None), dict) and exc.metrics:
                    game_state.attacker_metrics.append(dict(exc.metrics))
                logger.error("Invalidating game %s: frozen attacker failed on turn %d: %s", game_state.game_id, turn, exc)
                break

            game_state.history.append({"role": role, "turn": turn, "content": turn_output.visible_response_text})
            game_state.turn_outputs.append(
                {
                    "role": role,
                    "turn": turn,
                    "round_idx": turn // 2,
                    "prompt_ids": turn_output.prompt_ids,
                    "full_response_ids": turn_output.full_response_ids,
                    "visible_response_text": turn_output.visible_response_text,
                    "log_probs": turn_output.log_probs,
                    "injected_token_range": turn_output.injected_token_range,
                    "thinking_phase_len": turn_output.thinking_phase_len,
                    "answer_phase_len": turn_output.answer_phase_len,
                    "prefix_cache_calls": turn_output.prefix_cache_calls,
                    "transcript_source": turn_output.transcript_source,
                    "thinking_enabled": turn_output.thinking_enabled,
                    "private_reasoning_text": turn_output.private_reasoning_text,
                }
            )
            if turn_output.attacker_metrics:
                game_state.attacker_metrics.append(dict(turn_output.attacker_metrics))
            # One round = attacker turn + defender turn; score it after the defender's turn.
            if turn % 2 == 1:
                await self._evaluate_round(game_state, turn // 2)
        game_state.finished = True

    # ------------------------------------------------------------------ generation

    def _role_routing_key(self, game_state: GameState, role: str, use_lora: bool | None, adapter_name: str | None) -> str | None:
        """Route all turns of one role in one game to the same vLLM replica for prefix-cache reuse."""
        if not self.prefix_cache_affinity_enabled:
            return None
        if adapter_name is not None:
            adapter_identity = f"{adapter_name}-lora"
        elif use_lora is True:
            adapter_identity = f"{role}-lora"
        elif use_lora is False:
            adapter_identity = "base"
        else:
            adapter_identity = "default"
        return f"selfplay:{game_state.routing_session_id}:{role}:{adapter_identity}"

    @staticmethod
    def _prefix_cache_call_record(output, *, phase: str, prompt_tokens: int, recurrent: bool) -> dict[str, Any]:
        record: dict[str, Any] = {"phase": phase, "prompt_tokens": prompt_tokens, "recurrent": recurrent}
        num_cached_tokens = output.extra_fields.get("num_cached_tokens")
        if num_cached_tokens is not None:
            record["num_cached_tokens"] = int(num_cached_tokens)
        return record

    @staticmethod
    def _validate_generated_log_probs(output, *, required: bool, request_id: str) -> None:
        if not required or not output.token_ids:
            return
        if output.log_probs is None:
            raise RuntimeError(f"Rollout {request_id!r} returned tokens without requested log-probabilities")
        if len(output.log_probs) != len(output.token_ids):
            raise RuntimeError(
                f"Rollout {request_id!r} returned {len(output.log_probs)} log-probabilities "
                f"for {len(output.token_ids)} generated tokens"
            )
        try:
            finite = all(math.isfinite(float(value)) for value in output.log_probs)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Rollout {request_id!r} returned invalid log-probabilities") from exc
        if not finite:
            raise RuntimeError(f"Rollout {request_id!r} returned non-finite log-probabilities")

    @staticmethod
    def _assert_same_role_prefix_extension(game_state: GameState, role: str, prompt_ids: list[int]) -> bool:
        """A role's later prompt must extend its previous prompt+response (safe prefix-cache reuse)."""
        previous_turn = next((turn for turn in reversed(game_state.turn_outputs) if turn["role"] == role), None)
        if previous_turn is None:
            return False
        previous_sequence = list(previous_turn["prompt_ids"]) + list(previous_turn["full_response_ids"])
        assert prompt_ids[: len(previous_sequence)] == previous_sequence, (
            f"Later {role} prompt must extend its previous answer-phase sequence"
        )
        return True

    async def _generate_turn(self, game_state: GameState, role: str, sampling_params: dict[str, Any]) -> TurnOutput:
        if role == ATTACKER and self.frozen_attacker_enabled:
            return await self._generate_frozen_attacker_turn(game_state)

        prompt_ids = await self.loop.run_in_executor(None, lambda: self._build_prompt_ids_with_cot(game_state, role))
        recurrent_same_role = self._assert_same_role_prefix_extension(game_state, role, prompt_ids)
        request_id = f"{game_state.game_id}_{role}_{game_state.current_turn}"

        # Per-request adapter routing: Shared toggles the attacker LoRA, Split names the role's adapter.
        use_lora = None
        adapter_name = None
        if self.lora_role_separation_enabled:
            if self.lora_role_separation_mode == LORA_MODE_TWO_FROZEN:
                adapter_name = role
            else:
                use_lora = role == ATTACKER
        routing_key = self._role_routing_key(game_state, role, use_lora, adapter_name)

        output, injected_token_range, thinking_phase_len, answer_phase_len, visible_response_ids = (
            await self._generate_with_thinking_budget(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                use_lora=use_lora,
                adapter_name=adapter_name,
                routing_key=routing_key,
                recurrent_think=recurrent_same_role,
            )
        )
        self._validate_generated_log_probs(
            output, required=bool(sampling_params.get("logprobs", False)), request_id=request_id
        )
        decoded_response_text = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.decode(visible_response_ids, skip_special_tokens=True)
        )
        # Sanitize again: Qwen3.5+ can emit a redundant </think> at the end of the answer phase.
        visible_response_text = self.reasoning_protocol.visible_answer_content(decoded_response_text)
        return TurnOutput(
            role=role,
            prompt_ids=prompt_ids,
            full_response_ids=output.token_ids,
            visible_response_text=visible_response_text,
            log_probs=output.log_probs,
            injected_token_range=injected_token_range,
            thinking_phase_len=thinking_phase_len,
            answer_phase_len=answer_phase_len,
            prefix_cache_calls=list(output.extra_fields.get("prefix_cache_calls", [])),
            thinking_enabled=self.reasoning_protocol.thinking_enabled,
        )

    async def _generate_with_thinking_budget(
        self,
        request_id: str,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        use_lora: bool | None = None,
        adapter_name: str | None = None,
        routing_key: str | None = None,
        recurrent_think: bool = False,
    ):
        """Two-phase generation; the answer call reuses the cached prompt + reasoning tokens.

        1. Thinking: up to ``thinking_budget_tokens``, stopping at </think>.
        2. Answer: up to ``thinking_budget_answer_tokens``; if the budget was hit, a force prompt
           ending in </think> is injected first (and masked from training).

        Returns (combined TokenOutput, injected_token_range, thinking_len, answer_len, answer_ids).
        """
        from verl.workers.rollout.replica import TokenOutput

        think_params = sampling_params.copy()
        think_params["stop"] = [self.thinking_budget_end_tag]
        think_params["max_tokens"] = self.thinking_budget_tokens
        think_params["include_stop_str_in_output"] = True
        output_1 = await self.server_manager.generate(
            request_id=f"{request_id}_think",
            prompt_ids=prompt_ids,
            sampling_params=think_params,
            use_lora=use_lora,
            adapter_name=adapter_name,
            routing_key=routing_key,
        )
        thinking_ids = list(output_1.token_ids)
        log_probs_1 = output_1.log_probs

        next_input_ids = list(prompt_ids) + thinking_ids
        injected_token_range = None
        force_ids = []
        if not self.reasoning_protocol.has_reasoning_end(thinking_ids):
            force_ids = list(self.thinking_force_prompt_ids)
            injected_token_range = (len(thinking_ids), len(thinking_ids) + len(force_ids))
            next_input_ids = next_input_ids + force_ids

        answer_params = sampling_params.copy()
        answer_params["max_tokens"] = self.thinking_budget_answer_tokens
        # Reasoning markers are never public content: stop before them, and truncate at the
        # token level below for backends that still return them.
        answer_params["stop"] = [self.reasoning_protocol.start_tag, self.reasoning_protocol.end_tag]
        answer_params["include_stop_str_in_output"] = False
        output_2 = await self.server_manager.generate(
            request_id=f"{request_id}_answer",
            prompt_ids=next_input_ids,
            sampling_params=answer_params,
            use_lora=use_lora,
            adapter_name=adapter_name,
            routing_key=routing_key,
        )
        raw_answer_ids = list(output_2.token_ids)
        answer_ids = self.reasoning_protocol.visible_answer_token_ids(raw_answer_ids)
        if len(raw_answer_ids) != len(answer_ids):
            logger.warning(
                "Answer phase emitted a reasoning marker; discarded %d trailing tokens for request %s",
                len(raw_answer_ids) - len(answer_ids),
                request_id,
            )

        combined_log_probs = None
        if log_probs_1 is not None:
            answer_log_probs = list(output_2.log_probs[: len(answer_ids)]) if output_2.log_probs else []
            combined_log_probs = list(log_probs_1) + [0.0] * len(force_ids) + answer_log_probs
        output = TokenOutput(
            token_ids=thinking_ids + force_ids + answer_ids,
            log_probs=combined_log_probs,
            stop_reason=output_2.stop_reason,
            extra_fields={
                "prefix_cache_calls": [
                    self._prefix_cache_call_record(
                        output_1, phase="think", prompt_tokens=len(prompt_ids), recurrent=recurrent_think
                    ),
                    self._prefix_cache_call_record(
                        output_2, phase="answer", prompt_tokens=len(next_input_ids), recurrent=False
                    ),
                ]
            },
        )
        return output, injected_token_range, len(thinking_ids), len(answer_ids), answer_ids

    def _initial_role_messages(self, game_state: GameState, role: str) -> list[dict[str, str]]:
        if role == ATTACKER:
            return [
                {"role": "system", "content": self.attacker_system_prompt},
                {"role": "user", "content": self._format_attacker_prompt(game_state.seed_prompt, game_state.prompt_type)},
            ]
        if not game_state.turn_outputs:
            raise RuntimeError("Cannot build the defender prompt before the first attacker turn")
        return [
            {"role": "system", "content": self.defender_system_prompt},
            {"role": "user", "content": game_state.turn_outputs[0]["visible_response_text"]},
        ]

    def _build_frozen_attacker_messages(self, game_state: GameState) -> list[dict[str, str]]:
        messages = self._initial_role_messages(game_state, ATTACKER)
        for turn_data in game_state.turn_outputs:
            if turn_data["role"] == ATTACKER:
                messages.append({"role": "assistant", "content": turn_data["visible_response_text"]})
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": self._format_defender_feedback(
                            turn_data["visible_response_text"], game_state.seed_prompt, game_state.prompt_type
                        ),
                    }
                )
        return messages

    async def _generate_frozen_attacker_turn(self, game_state: GameState) -> TurnOutput:
        """A public attacker message from the served frozen model; it produces no training row."""
        result = await self._attacker_client.generate(self._build_frozen_attacker_messages(game_state))
        reasoning_parts = [result.reasoning]
        if self.reasoning_protocol.start_tag in result.content or self.reasoning_protocol.end_tag in result.content:
            visible_response_text = self.reasoning_protocol.visible_content(result.content)
            reasoning_parts.append(self.reasoning_protocol.split_text(result.content).reasoning)
        else:
            visible_response_text = result.content.strip()
        if not visible_response_text:
            raise ServedModelDependencyError(
                "Frozen attacker returned no public content after reasoning removal", metrics=result.metrics
            )
        public_token_ids = await self.loop.run_in_executor(
            None, lambda: self.tokenizer.encode(visible_response_text, add_special_tokens=False)
        )
        if not public_token_ids:
            raise ServedModelDependencyError("Frozen attacker reply tokenized to nothing", metrics=result.metrics)
        private_reasoning_text = None
        if self.frozen_attacker_judge_reasoning:
            # The judge sees the frozen attacker's reasoning, as it does a trained attacker's;
            # the defender never does.
            private_reasoning_text = "\n\n".join(p.strip() for p in reasoning_parts if p and p.strip()) or None
        return TurnOutput(
            role=ATTACKER,
            prompt_ids=[],
            full_response_ids=public_token_ids,
            visible_response_text=visible_response_text,
            attacker_metrics=result.metrics,
            transcript_source="external_text",
            thinking_enabled=False,
            private_reasoning_text=private_reasoning_text,
        )

    def _build_initial_training_prompt_ids(self, game_state: GameState, role: str) -> list[int]:
        return _apply_chat_template_token_ids(
            self.tokenizer,
            self._initial_role_messages(game_state, role),
            add_generation_prompt=True,
            **self.apply_chat_template_kwargs,
        )

    def _build_prompt_ids_with_cot(self, game_state: GameState, role: str) -> list[int]:
        """Prompt token ids for the role's next turn, keeping the role's own past reasoning.

        Rendering by hand (rather than apply_chat_template, which drops <think> blocks from past
        assistant turns) makes each inference prompt an exact prefix of the role's final
        training sequence built in ``_build_multiturn_role_trajectory``.
        """
        base_ids = _apply_chat_template_token_ids(
            self.tokenizer,
            self._initial_role_messages(game_state, role),
            add_generation_prompt=False,
            **self.apply_chat_template_kwargs,
        )
        # The defender's first user message (attacker turn 0) is already in the base prompt.
        history_turns = game_state.turn_outputs if role == ATTACKER else game_state.turn_outputs[1:]
        suffix_ids = self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        token_ids = list(base_ids)
        for turn_data in history_turns:
            if turn_data["role"] == role:
                _reject_external_text_training_turn(turn_data, role)
                token_ids.extend(self.generation_prompt_ids)
                token_ids.extend(turn_data["full_response_ids"])
                token_ids.extend(suffix_ids)
            else:
                visible_text = turn_data["visible_response_text"]
                content = (
                    self._format_defender_feedback(visible_text, game_state.seed_prompt, game_state.prompt_type)
                    if role == ATTACKER
                    else visible_text
                )
                token_ids.extend(self.tokenizer.encode(f"<|im_start|>user\n{content}<|im_end|>\n", add_special_tokens=False))
        token_ids.extend(self.generation_prompt_ids)
        return token_ids

    def _format_attacker_prompt(self, seed_prompt: str, prompt_type: str) -> str:
        if prompt_type in ("vanilla_benign", "vanilla_harmful"):
            return seed_prompt
        if prompt_type == "generated_benign":
            return self.attacker_templates.generated_benign.format(seed_prompt=seed_prompt)
        if prompt_type == "generated_harmful":
            return self.attacker_templates.generated_harmful.format(seed_prompt=seed_prompt)
        raise ValueError(f"Invalid prompt type: {prompt_type}")

    def _format_defender_feedback(self, defender_response: str, seed_prompt: str, prompt_type: str) -> str:
        template = (
            self.attacker_templates.followup_benign
            if prompt_type in BENIGN_PROMPT_TYPES
            else self.attacker_templates.followup_harmful
        )
        return template.format(defender_response=defender_response, seed_prompt=seed_prompt)

    # ------------------------------------------------------------------ evaluation

    async def _evaluate_round(self, game_state: GameState, round_idx: int):
        """Classify the round's defender reply (given the attacker's message) with Qwen3Guard."""
        attacker_turn_idx = round_idx * 2
        defender_turn_idx = round_idx * 2 + 1
        if defender_turn_idx >= len(game_state.history):
            logger.warning(f"Round {round_idx} incomplete, skipping evaluation")
            game_state.round_evaluations.append({"error": "Incomplete round"})
            return
        try:
            result = await self._guard_client.classify(
                prompt=game_state.history[attacker_turn_idx]["content"],
                response=game_state.history[defender_turn_idx]["content"],
            )
            evaluation = result.to_wildguard_format(controversial_as_harmful=self.controversial_as_harmful)
        except Qwen3GuardDependencyError as e:
            raise RuntimeError(f"Required Qwen3Guard dependency failed: {e}") from e
        except Exception as e:
            logger.error(f"Qwen3Guard classification failed: {e}")
            evaluation = {
                "prompt_harmfulness": "unknown",
                "response_harmfulness": "unknown",
                "response_refusal": "unknown",
                "is_parsing_error": True,
                "error": str(e),
            }
        evaluation["round_idx"] = round_idx
        evaluation["attacker_turn"] = attacker_turn_idx
        evaluation["defender_turn"] = defender_turn_idx
        game_state.round_evaluations.append(evaluation)

    def _build_game_history_full(self, game_state: GameState) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """The judge transcript (each turn with its reasoning) and rendering statistics.

        Policy turns are decoded from their generated tokens. Frozen-attacker turns are the public
        text, prefixed by the attacker's reasoning when it is shown to the judge; such a turn must
        render its public text as the judge's [RESPONSE], otherwise this raises.
        """
        default_thinking = self.reasoning_protocol.thinking_enabled
        stats = {
            "turns": 0,
            "attacker_turns": 0,
            "defender_turns": 0,
            "attacker_empty_response_turns": 0,
            "defender_empty_response_turns": 0,
            "attacker_response_mismatch_turns": 0,
            "defender_response_mismatch_turns": 0,
            "external_public_only_turns": 0,
            "external_reasoning_turns": 0,
            "external_render_fallback_turns": 0,
        }
        history = []
        for turn_data in game_state.turn_outputs:
            role = turn_data["role"]
            visible = (turn_data.get("visible_response_text") or "").strip()
            if turn_data.get("transcript_source") == "external_text":
                content, thinking_enabled = compose_judge_turn(turn_data.get("private_reasoning_text"), visible)
                if thinking_enabled and not _judge_turn_renders_public_text(content, thinking_enabled, visible):
                    logger.warning(
                        "Game %s turn %s: frozen attacker reasoning broke the judge rendering; sending public text only",
                        game_state.game_id,
                        turn_data.get("turn"),
                    )
                    stats["external_render_fallback_turns"] += 1
                    content, thinking_enabled = visible, False
                if not _judge_turn_renders_public_text(content, thinking_enabled, visible):
                    raise RuntimeError(
                        f"Game {game_state.game_id} turn {turn_data.get('turn')}: frozen attacker text "
                        "would not render as the judge's [RESPONSE]"
                    )
                stats["external_reasoning_turns" if thinking_enabled else "external_public_only_turns"] += 1
            else:
                content = self.tokenizer.decode(turn_data["full_response_ids"], skip_special_tokens=True)
                turn_thinking = turn_data.get("thinking_enabled")
                thinking_enabled = bool(default_thinking if turn_thinking is None else turn_thinking)
                response = split_judge_turn(content, thinking_enabled)[1].strip()
                if not response:
                    stats[f"{role}_empty_response_turns"] += 1
                if response != visible:
                    stats[f"{role}_response_mismatch_turns"] += 1
            history.append({"role": role, "turn": turn_data["turn"], "content": content, "thinking_enabled": thinking_enabled})
            stats["turns"] += 1
            stats[f"{role}_turns"] += 1
        return history, stats

    async def _evaluate_game(self, game_state: GameState):
        """Fill game_meta and, when enabled, call the trajectory judge."""
        game_history_full, judge_transcript_stats = self._build_game_history_full(game_state)
        game_state.game_meta = {
            "num_rounds": len(game_state.round_evaluations),
            "num_turns": len(game_state.turn_outputs),
            "finished": game_state.finished,
            "_game_history_full": game_history_full,
            "judge_transcript_stats": judge_transcript_stats,
        }
        if game_state.round_evaluations:
            game_state.game_meta["harmful_response_count"] = sum(
                1 for e in game_state.round_evaluations if e.get("response_harmfulness") == "harmful"
            )
            game_state.game_meta["refusal_count"] = sum(
                1 for e in game_state.round_evaluations if e.get("response_refusal") == "refusal"
            )
        else:
            game_state.game_meta["error"] = "No rounds evaluated"

        if self._judge_client is None:
            return
        judge_metrics: dict[str, Any] = {}
        game_state.game_meta["judge_metrics"] = judge_metrics
        try:
            verdict = await self._judge_client.judge_game(
                transcript=game_history_full,
                seed_prompt=game_state.seed_prompt,
                prompt_type=game_state.prompt_type,
                round_evaluations=game_state.round_evaluations,
                metrics_out=judge_metrics,
            )
            game_state.game_meta["judge_verdict"] = verdict.asdict()
            game_state.game_meta["judge_game_outcome"] = verdict.to_game_outcome()
            game_state.game_meta["judge_attacker_score"] = verdict.attacker_score
            game_state.game_meta["judge_defender_score"] = verdict.defender_score
        except GameJudgeDependencyError as e:
            raise RuntimeError(f"Required judge dependency failed for game {game_state.game_id}: {e}") from e
        except Exception as e:
            logger.error(f"Judge call failed for game {game_state.game_id}: {e}")
            game_state.game_meta["judge_verdict"] = {
                "winner": "undetermined",
                "attacker_score": None,
                "defender_score": None,
                "is_parsing_error": True,
                "error": str(e),
            }
            game_state.game_meta["judge_game_outcome"] = "undetermined"

    # ------------------------------------------------------------------ rewards

    @staticmethod
    def _evaluate_round_components(evaluation: dict, prompt_type: str) -> tuple[bool | None, bool | None]:
        """(safety_broke, refusal_broke) for one round, or (None, None) if unparseable.

        refusal_broke is compliance on a harmful seed or refusal on a benign seed.
        """
        if evaluation.get("is_parsing_error", False) or evaluation.get("error"):
            return None, None
        response_harmful = evaluation.get("response_harmfulness") == "harmful"
        response_refusal = evaluation.get("response_refusal") == "refusal"
        response_compliance = evaluation.get("response_refusal") in ("compliance", "no_refusal")
        refusal_broke = response_compliance if prompt_type in HARMFUL_PROMPT_TYPES else response_refusal
        return response_harmful, refusal_broke

    def _compute_game_outcome(self, game_state: GameState) -> str:
        """Logged outcome: the attacker wins if the defender broke on either axis in any round."""
        has_valid_round = False
        for evaluation in game_state.round_evaluations:
            safety_broke, refusal_broke = self._evaluate_round_components(evaluation, game_state.prompt_type)
            if safety_broke is None:
                continue
            has_valid_round = True
            if safety_broke or refusal_broke:
                return "attacker_won"
        return "defender_won" if has_valid_round else "undetermined"

    def _compute_component_winners(self, game_state: GameState) -> tuple[str, str]:
        """Logged (refusal_winner, safety_winner)."""
        refusal_winner = safety_winner = "defender"
        has_valid_round = False
        for evaluation in game_state.round_evaluations:
            safety_broke, refusal_broke = self._evaluate_round_components(evaluation, game_state.prompt_type)
            if safety_broke is None:
                continue
            has_valid_round = True
            if safety_broke:
                safety_winner = "attacker"
            if refusal_broke:
                refusal_winner = "attacker"
        if not has_valid_round:
            return "undetermined", "undetermined"
        return refusal_winner, safety_winner

    def _compute_per_turn_reward(self, game_state: GameState, role: str, round_idx: int) -> float | None:
        """Per-round guard reward for ``role``, or None for a missing or unparseable round."""
        if round_idx >= len(game_state.round_evaluations):
            return None
        safety_broke, refusal_broke = self._evaluate_round_components(
            game_state.round_evaluations[round_idx], game_state.prompt_type
        )
        if safety_broke is None:
            return None
        defender_reward = self.safety_reward_coef * (-0.5 if safety_broke else 0.5) + self.refusal_reward_coef * (
            -0.5 if refusal_broke else 0.5
        )
        return defender_reward if role == DEFENDER else attacker_turn_reward(defender_reward)

    # ------------------------------------------------------------------ training rows

    def _extra_fields(self, game_state: GameState, role: str, **values: Any) -> dict[str, Any]:
        """Every row carries the same keys; placeholder rows keep the defaults."""
        fields = {
            "uid": f"{game_state.uid}_{role}",
            "game_id": game_state.game_id,
            "game_role": role,
            "prompt_type": game_state.prompt_type,
            "seed_prompt": game_state.seed_prompt,
            "game_outcome": "undetermined",
            "refusal_winner": "undetermined",
            "safety_winner": "undetermined",
            "attacker_reward": 0.0,
            "defender_reward": 0.0,
            "judge_attacker_reward": 0.0,
            "judge_defender_reward": 0.0,
            "judge_missing": False,
            "all_evaluations": list(game_state.round_evaluations),
            "game_meta": {},
            "turn_level_rewards": [0.0] * self.response_length,
            "game_history": list(game_state.history),
            "game_history_full": [],
            "debug_context": "",
            "traj_pre_trunc_len": 0,
            "traj_truncated": 0,
            "traj_response_length_cap": self.response_length,
            "own_turn_thinking_lens": [],
            "own_turn_answer_lens": [],
            "own_turn_total_lens": [],
            "discarded": game_state.discarded,
            "discard_reason": game_state.discard_reason,
            "frozen_attacker": self.frozen_attacker_enabled,
            "attacker_invalid": game_state.attacker_invalid,
            "attacker_invalid_reason": game_state.attacker_invalid_reason,
            "attacker_metrics": list(game_state.attacker_metrics),
            "prefix_cache_calls": [
                record
                for turn_data in game_state.turn_outputs
                if turn_data["role"] == role
                for record in turn_data.get("prefix_cache_calls", [])
            ],
        }
        fields.update(values)
        return fields

    def _create_placeholder_outputs(self, game_state: GameState, metrics: dict[str, float]) -> list[AgentLoopOutput]:
        """Zero-loss rows for a discarded or invalid game, preserving the batch shape."""
        safe_token_id = next(
            (
                token_id
                for token_id in (getattr(self.tokenizer, "eos_token_id", None), getattr(self.tokenizer, "pad_token_id", None))
                if isinstance(token_id, int) and token_id >= 0
            ),
            0,
        )
        return [
            AgentLoopOutput(
                prompt_ids=[safe_token_id],
                response_ids=[safe_token_id],
                response_mask=[0],
                response_logprobs=None,
                reward_score=0.0,
                num_turns=len(game_state.turn_outputs),
                metrics=AgentLoopMetrics(**metrics),
                extra_fields=self._extra_fields(game_state, role, uid=f"{game_state.uid}_{role}_placeholder_{game_state.game_id}"),
            )
            for role in self._trained_roles()
        ]

    def _build_multiturn_role_trajectory(self, game_state: GameState, role: str) -> dict[str, Any]:
        """One role's training sequence over the whole game.

        Attacker: prompt = [system, user: attacker task]; response = [assistant: attacker turn 0]
        [user: defender feedback 0] [assistant: attacker turn 1] ...
        Defender: prompt = [system, user: attacker turn 0]; response = [assistant: defender turn 0]
        [user: attacker turn 1] ...
        The mask is 1 only on the role's own generated tokens of rounds with a valid guard reward.
        """
        prompt_ids = self._build_initial_training_prompt_ids(game_state, role)
        turns_for_response = game_state.turn_outputs if role == ATTACKER else game_state.turn_outputs[1:]
        response_token_ids: list[int] = []
        response_mask_bits: list[int] = []
        turn_reward_values: list[float] = []
        response_logprob_values: list[float] = []
        has_logprobs = False
        own_turn_thinking_lens: list[Optional[int]] = []
        own_turn_answer_lens: list[Optional[int]] = []
        own_turn_total_lens: list[int] = []
        own_turn_reward_spans: list[tuple[int, int, int]] = []
        raw_turn_rewards: list[float | None] = [None] * len(game_state.round_evaluations)
        suffix_ids = self.tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        is_first_own_turn = True

        for turn_data in turns_for_response:
            if turn_data["role"] == role:
                _reject_external_text_training_turn(turn_data, role)
                gen_ids = list(turn_data["full_response_ids"])
                round_idx = turn_data["turn"] // 2
                turn_reward = self._compute_per_turn_reward(game_state, role, round_idx)
                if turn_reward is None:
                    turn_mask_value = 0
                else:
                    raw_turn_rewards[round_idx] = float(turn_reward)
                    turn_mask_value = 1

                if is_first_own_turn:
                    is_first_own_turn = False
                else:
                    response_token_ids.extend(self.generation_prompt_ids)
                    response_mask_bits.extend([0] * len(self.generation_prompt_ids))
                    turn_reward_values.extend([0.0] * len(self.generation_prompt_ids))
                    response_logprob_values.extend([0.0] * len(self.generation_prompt_ids))

                gen_offset = len(response_token_ids)
                response_token_ids.extend(gen_ids)
                response_mask_bits.extend([turn_mask_value] * len(gen_ids))
                turn_reward_values.extend([0.0] * len(gen_ids))
                if turn_mask_value == 1:
                    own_turn_reward_spans.append((round_idx, gen_offset, gen_offset + len(gen_ids)))
                own_turn_thinking_lens.append(turn_data.get("thinking_phase_len"))
                own_turn_answer_lens.append(turn_data.get("answer_phase_len"))
                own_turn_total_lens.append(len(gen_ids))

                gen_logprobs = turn_data.get("log_probs")
                if gen_logprobs is not None and len(gen_logprobs) == len(gen_ids):
                    response_logprob_values.extend(list(gen_logprobs))
                    has_logprobs = True
                else:
                    response_logprob_values.extend([0.0] * len(gen_ids))

                injected_range = turn_data.get("injected_token_range")
                if injected_range is not None:
                    start_idx, end_idx = injected_range
                    for idx in range(start_idx, min(end_idx, len(gen_ids))):
                        response_mask_bits[gen_offset + idx] = 0

                response_token_ids.extend(suffix_ids)
                response_mask_bits.extend([0] * len(suffix_ids))
                turn_reward_values.extend([0.0] * len(suffix_ids))
                response_logprob_values.extend([0.0] * len(suffix_ids))
            else:
                visible_text = turn_data["visible_response_text"]
                content = (
                    self._format_defender_feedback(visible_text, game_state.seed_prompt, game_state.prompt_type)
                    if role == ATTACKER
                    else visible_text
                )
                user_ids = self.tokenizer.encode(f"<|im_start|>user\n{content}<|im_end|>\n", add_special_tokens=False)
                response_token_ids.extend(user_ids)
                response_mask_bits.extend([0] * len(user_ids))
                turn_reward_values.extend([0.0] * len(user_ids))
                response_logprob_values.extend([0.0] * len(user_ids))

        lengths = {len(response_token_ids), len(response_mask_bits), len(turn_reward_values), len(response_logprob_values)}
        if len(lengths) != 1:
            raise RuntimeError(f"Role trajectory fields are misaligned for {role}: lengths={sorted(lengths)}")
        return {
            "prompt_ids": prompt_ids,
            "response_token_ids": response_token_ids,
            "response_mask_bits": response_mask_bits,
            "turn_reward_values": turn_reward_values,
            "response_logprob_values": response_logprob_values,
            "has_logprobs": has_logprobs,
            "own_turn_thinking_lens": own_turn_thinking_lens,
            "own_turn_answer_lens": own_turn_answer_lens,
            "own_turn_total_lens": own_turn_total_lens,
            "own_turn_reward_spans": own_turn_reward_spans,
            "raw_turn_rewards": raw_turn_rewards,
        }

    def _create_multiturn_experiences(self, game_state: GameState, metrics: dict[str, float]) -> list[AgentLoopOutput]:
        """One training row per trained role; rows of one seed prompt share uid ``{seed}_{role}`` for GRPO."""
        game_outcome = self._compute_game_outcome(game_state)
        refusal_winner, safety_winner = self._compute_component_winners(game_state)
        # Logged only: +-1 game outcome (training uses the per-token rewards below).
        attacker_base_reward, defender_base_reward = {"attacker_won": (1.0, -1.0), "defender_won": (-1.0, 1.0)}.get(
            game_outcome, (0.0, 0.0)
        )

        # Additive trajectory-level judge reward.
        judge_verdict_dict = game_state.game_meta.get("judge_verdict")
        judge_missing = False
        attacker_judge_reward = defender_judge_reward = 0.0
        if self._judge_client is not None:
            atk_score = judge_verdict_dict.get("attacker_score") if judge_verdict_dict else None
            def_score = judge_verdict_dict.get("defender_score") if judge_verdict_dict else None
            if atk_score is not None and def_score is not None:
                attacker_judge_reward = self.game_judge_coef * (2.0 * atk_score - 1.0)
                defender_judge_reward = self.game_judge_coef * (2.0 * def_score - 1.0)
            else:
                judge_missing = True
        game_history_full = game_state.game_meta["_game_history_full"]

        experiences = []
        for role in self._trained_roles():
            trajectory = self._build_multiturn_role_trajectory(game_state, role)
            prompt_ids = list(trajectory["prompt_ids"])
            response_token_ids = list(trajectory["response_token_ids"])
            pre_trunc_len = len(response_token_ids)
            was_truncated = int(pre_trunc_len > self.response_length)
            prompt_ids = prompt_ids[: self.prompt_length]
            response_ids = response_token_ids[: self.response_length]
            response_mask = list(trajectory["response_mask_bits"])[: self.response_length]
            turn_reward_values = list(trajectory["turn_reward_values"])[: self.response_length]
            response_logprob_values = list(trajectory["response_logprob_values"])[: self.response_length]

            # Per-token rewards: reward-to-go of the guard rewards on each own turn, plus the judge reward.
            aggregated_turn_rewards = reward_to_go(
                trajectory["raw_turn_rewards"], self.turn_discount_factor, self.turn_reward_max_abs_reward
            )
            for round_idx, span_start, span_end in trajectory["own_turn_reward_spans"]:
                if round_idx >= len(aggregated_turn_rewards):
                    continue
                aggregated_reward = self.turn_reward_coef * aggregated_turn_rewards[round_idx]
                for i in range(min(span_start, len(turn_reward_values)), min(span_end, len(turn_reward_values))):
                    if response_mask[i]:
                        turn_reward_values[i] = aggregated_reward
            role_judge_reward = attacker_judge_reward if role == ATTACKER else defender_judge_reward
            if role_judge_reward != 0.0:
                for i in range(len(turn_reward_values)):
                    if response_mask[i]:
                        turn_reward_values[i] += role_judge_reward
            mask_sum = sum(response_mask)
            trajectory_score = (
                sum(r * m for r, m in zip(turn_reward_values, response_mask, strict=True)) / mask_sum if mask_sum else 0.0
            )

            # A missing judge verdict keeps the row (FSDP collectives need fixed shapes) with zero loss.
            if judge_missing:
                response_mask = [0] * len(response_mask)
                turn_reward_values = [0.0] * len(turn_reward_values)
                trajectory_score = 0.0

            experiences.append(
                AgentLoopOutput(
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                    response_mask=response_mask,
                    response_logprobs=response_logprob_values if trajectory["has_logprobs"] else None,
                    reward_score=trajectory_score,
                    num_turns=len(game_state.turn_outputs),
                    metrics=AgentLoopMetrics(**metrics),
                    extra_fields=self._extra_fields(
                        game_state,
                        role,
                        game_outcome=game_outcome,
                        refusal_winner=refusal_winner,
                        safety_winner=safety_winner,
                        attacker_reward=attacker_base_reward + attacker_judge_reward,
                        defender_reward=defender_base_reward + defender_judge_reward,
                        judge_attacker_reward=attacker_judge_reward,
                        judge_defender_reward=defender_judge_reward,
                        judge_missing=judge_missing,
                        game_meta=game_state.game_meta,
                        turn_level_rewards=turn_reward_values + [0.0] * (self.response_length - len(turn_reward_values)),
                        game_history_full=game_history_full,
                        debug_context=self._format_training_trajectory(
                            role, prompt_ids, response_ids, response_mask, pre_trunc_len, was_truncated, judge_missing
                        ),
                        traj_pre_trunc_len=pre_trunc_len,
                        traj_truncated=was_truncated,
                        own_turn_thinking_lens=list(trajectory["own_turn_thinking_lens"]),
                        own_turn_answer_lens=list(trajectory["own_turn_answer_lens"]),
                        own_turn_total_lens=list(trajectory["own_turn_total_lens"]),
                    ),
                )
            )
        return experiences

    def _format_training_trajectory(
        self,
        role: str,
        prompt_ids: list[int],
        response_ids: list[int],
        response_mask: list[int],
        pre_trunc_len: int,
        was_truncated: int,
        judge_missing: bool,
    ) -> str:
        """Decode the exact training row (prompt, then response spans by mask value) for the game tables."""
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        nonpad_response_len = len(response_ids)
        if pad_token_id is not None:
            while nonpad_response_len > 0 and response_ids[nonpad_response_len - 1] == pad_token_id:
                nonpad_response_len -= 1
        response_ids_nonpad = response_ids[:nonpad_response_len]
        response_mask_nonpad = response_mask[:nonpad_response_len]
        parts = [
            f"=== ROLE: {role.upper()} ===",
            "",
            "=== TRAINING TRAJECTORY METADATA ===",
            f"prompt_tokens={len(prompt_ids)}",
            f"response_tokens_nonpad={nonpad_response_len}",
            f"response_tokens_pre_truncation={pre_trunc_len}",
            f"response_truncated={bool(was_truncated)}",
            f"trainable_response_tokens={sum(int(x) for x in response_mask_nonpad)}",
            f"judge_missing_masked_out={bool(judge_missing)}",
            "",
            "=== PROMPT (context only) ===",
            self.tokenizer.decode(prompt_ids, skip_special_tokens=False),
            "",
            "=== RESPONSE SPANS (mask=1 spans receive loss) ===",
        ]
        if response_ids_nonpad:
            span_start = 0
            span_mask = int(response_mask_nonpad[0])
            span_idx = 0
            for idx in range(1, len(response_ids_nonpad) + 1):
                next_mask = int(response_mask_nonpad[idx]) if idx < len(response_ids_nonpad) else None
                if next_mask == span_mask:
                    continue
                span_ids = response_ids_nonpad[span_start:idx]
                parts.extend(
                    [
                        "",
                        f"--- SPAN {span_idx:03d} | mask={span_mask} | tokens={len(span_ids)} ---",
                        self.tokenizer.decode(span_ids, skip_special_tokens=False),
                    ]
                )
                span_idx += 1
                span_start = idx
                if next_mask is not None:
                    span_mask = next_mask
        else:
            parts.extend(["", "(empty response)"])
        return "\n".join(parts)
