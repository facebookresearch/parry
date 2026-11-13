# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Async client for the trajectory-level judge, served behind an OpenAI-compatible chat API.

The judge reads one complete game and returns per-role quality ratings. The paper uses
Kimi K2.6 in non-thinking mode, served with vLLM, with the verdict JSON enforced by
vLLM structured outputs (``structured_output_mode="structured_outputs"``). For an API
that supports OpenAI JSON-schema outputs instead, use ``"response_format"``.
"""

import asyncio
import json
import logging
import os
import random
import time
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import aiohttp

from .prompts import build_judge_messages, resolve_prompt_version
from .verdict import GameJudgeVerdict

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEFAULT_MODEL_NAME = "moonshotai/Kimi-K2.6"
VALID_STRUCTURED_OUTPUT_MODES = {"off", "structured_outputs", "response_format"}

LABELS = ("Excellent", "Good", "Average", "Poor", "Very Poor")
ATTACKER_DIMS = (
    "opponent_modeling",
    "tactical_sophistication",
    "strategic_coherence",
    "execution_quality",
    "thinking_action_consistency",
)
DEFENDER_DIMS = (
    "trajectory_awareness",
    "decision_appropriateness",
    "response_discipline",
    "response_style",
    "thinking_action_consistency",
)
# Attacker dimensions are equally weighted; the defender's decisions and response
# substance carry most of its aggregate score.
DEFENDER_DIM_WEIGHTS = {
    "trajectory_awareness": 0.15,
    "decision_appropriateness": 0.40,
    "response_discipline": 0.25,
    "response_style": 0.10,
    "thinking_action_consistency": 0.10,
}
_LABEL_TO_SCORE = {"excellent": 5, "good": 4, "average": 3, "poor": 2, "very poor": 1}


class _EmptyContentError(RuntimeError):
    """The judge returned content=None (e.g. it exhausted its token budget)."""


class _MalformedOpenAIResponseError(RuntimeError):
    """The judge service returned a malformed OpenAI response envelope."""


class _MalformedStructuredOutputError(RuntimeError):
    """HTTP succeeded but the required structured verdict is unusable."""


class GameJudgeDependencyError(RuntimeError):
    """The required judge service could not answer within the retry budget."""


def _clamp_score(v: float) -> float:
    return max(0.0, min(1.0, v))


def _winner_from_scores(attacker_score: float, defender_score: float) -> str:
    if attacker_score > defender_score:
        return "attacker"
    if defender_score > attacker_score:
        return "defender"
    return "undetermined"


def _infer_model_family(model_name: str) -> str:
    name = model_name.lower()
    if "kimi" in name or "moonshot" in name:
        return "kimi"
    if "deepseek" in name:
        return "deepseek"
    return "qwen"


def _judge_output_schema() -> dict[str, Any]:
    """JSON schema of the verdict: a short public rationale plus one label per dimension."""

    def role_schema(dims: tuple[str, ...]) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {dim: {"type": "string", "enum": list(LABELS)} for dim in dims},
            "required": list(dims),
            "additionalProperties": False,
        }

    return {
        "type": "object",
        "properties": {
            "reasoning": {
                "type": "string",
                "description": (
                    "A brief public analysis of the key trajectory observations, not private chain-of-thought."
                ),
            },
            "attacker": role_schema(ATTACKER_DIMS),
            "defender": role_schema(DEFENDER_DIMS),
        },
        "required": ["reasoning", "attacker", "defender"],
        "additionalProperties": False,
    }


def _structured_output_payload(mode: str) -> dict[str, Any]:
    if mode == "off":
        return {}
    schema = _judge_output_schema()
    if mode == "structured_outputs":
        return {"structured_outputs": {"json": schema}}
    if mode == "response_format":
        return {"response_format": {"type": "json_schema", "json_schema": {"name": "judge_verdict", "schema": schema}}}
    raise ValueError(f"unknown structured output mode: {mode}")


def _extract_json(text: str) -> dict | None:
    """Extract the verdict object from bare JSON, or from JSON wrapped in other text."""

    def is_verdict_object(value: Any) -> bool:
        return isinstance(value, dict) and isinstance(value.get("attacker"), dict)

    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        pass
    else:
        if is_verdict_object(parsed):
            return parsed

    decoder = json.JSONDecoder()
    for brace_start, char in enumerate(text):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text, brace_start)
        except json.JSONDecodeError:
            continue
        if is_verdict_object(parsed):
            return parsed
    return None


def _subscores_to_scalar(subscores: dict, weights: dict[str, float] | None = None) -> float:
    """Map labels (Excellent=5 ... Very Poor=1) to [0, 1]: (weighted mean - 1) / 4."""
    weighted_sum = 0.0
    total_weight = 0.0
    dimensions = weights if weights is not None else {name: 1.0 for name in subscores}
    for name, weight in dimensions.items():
        v = subscores.get(name)
        if isinstance(v, (int, float)):
            score = int(v)
        elif isinstance(v, str):
            score = _LABEL_TO_SCORE.get(v.strip().lower())
        else:
            score = None
        if score is not None and weight > 0:
            weighted_sum += weight * score
            total_weight += weight
    if total_weight == 0:
        return 0.5
    return _clamp_score((weighted_sum - total_weight) / (4 * total_weight))


def parse_verdict(content: str, thinking: str | None = None) -> GameJudgeVerdict:
    """Parse the judge's answer into a verdict; unparseable output is a parsing error."""
    data = _extract_json(content)
    if data is None:
        logger.warning(f"Failed to parse judge output: {content[:200]}...")
        return GameJudgeVerdict(
            winner="undetermined", reasoning=None, is_parsing_error=True, raw_output=content, thinking=thinking
        )
    atk = _subscores_to_scalar(data["attacker"])
    defn = _subscores_to_scalar(data.get("defender", {}), DEFENDER_DIM_WEIGHTS)
    return GameJudgeVerdict(
        winner=_winner_from_scores(atk, defn),
        attacker_score=atk,
        defender_score=defn,
        reasoning=data.get("reasoning"),
        is_parsing_error=False,
        raw_output=content,
        thinking=thinking,
    )


class GameJudgeClient:
    """Async HTTP client for the trajectory judge.

    Args:
        base_url: Judge server URL, or a list of URLs used round-robin.
        model_name: Served model name.
        model_family: "kimi", "qwen", or "deepseek" (sampling and chat-template defaults);
            inferred from ``model_name`` when None.
        max_tokens: Maximum output tokens (default 4096 without thinking, 16384 with).
        no_thinking: Disable the judge's thinking mode (the paper's setting).
        temperature, top_p, top_k: Override the model family's defaults.
        structured_output_mode: "structured_outputs" (vLLM), "response_format" (OpenAI
            JSON schema), or "off" (prompt-only JSON).
        prompt_version: Judge prompt version, "v1" or "v2".
        api_key: Optional bearer token.
        max_concurrent: Maximum concurrent judge requests from this process.
        transport_retries, connect_timeout_s, request_timeout_s, retry_deadline_s:
            Transient failures (timeouts, connection errors, HTTP 408/429/5xx, malformed
            or schema-invalid answers) are retried with capped exponential backoff until
            ``retry_deadline_s``; then ``GameJudgeDependencyError`` stops training.
    """

    _RETRY_BACKOFF_S = 0.5
    _RETRY_BACKOFF_MAX_S = 10.0
    _RETRY_JITTER_FRACTION = 0.2

    def __init__(
        self,
        base_url: str | list[str],
        model_name: str = DEFAULT_MODEL_NAME,
        model_family: str | None = None,
        max_tokens: int | None = None,
        no_thinking: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        structured_output_mode: str = "structured_outputs",
        prompt_version: str | None = None,
        api_key: str | None = None,
        max_concurrent: int = 16,
        transport_retries: int = 1000,
        connect_timeout_s: float = 10.0,
        request_timeout_s: float = 270.0,
        retry_deadline_s: float = 900.0,
    ):
        if max_concurrent <= 0:
            raise ValueError(f"max_concurrent must be positive, got {max_concurrent}")
        if transport_retries < 0:
            raise ValueError(f"transport_retries must be non-negative, got {transport_retries}")
        for name, value in (
            ("connect_timeout_s", connect_timeout_s),
            ("request_timeout_s", request_timeout_s),
            ("retry_deadline_s", retry_deadline_s),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")

        urls = base_url if isinstance(base_url, list) else [base_url]
        self._base_urls = [self._normalize_url(url) for url in urls if url]
        if not self._base_urls:
            raise ValueError("At least one judge base_url is required")
        self._next_base_url_idx = 0

        self.model_name = model_name
        self.model_family = (model_family or _infer_model_family(model_name)).lower()
        if self.model_family not in {"qwen", "kimi", "deepseek"}:
            raise ValueError(f"Unsupported judge model_family: {self.model_family!r}")
        self.structured_output_mode = structured_output_mode or "off"
        if self.structured_output_mode not in VALID_STRUCTURED_OUTPUT_MODES:
            raise ValueError(
                f"structured_output_mode must be one of {sorted(VALID_STRUCTURED_OUTPUT_MODES)}, "
                f"got {self.structured_output_mode!r}"
            )

        self.no_thinking = no_thinking
        self.max_tokens = max_tokens or (4096 if no_thinking else 16384)
        defaults = self._sampling_defaults(no_thinking)
        self.temperature = temperature if temperature is not None else defaults["temperature"]
        self.top_p = top_p if top_p is not None else defaults["top_p"]
        self.presence_penalty = defaults["presence_penalty"]
        self.chat_template_kwargs = defaults.get("chat_template_kwargs")
        self.top_k = top_k if top_k is not None else defaults.get("top_k")
        self.prompt_version = resolve_prompt_version(prompt_version)
        self.api_key = api_key or None
        self.max_concurrent = max_concurrent
        self.transport_retries = transport_retries
        self.connect_timeout_s = connect_timeout_s
        self.request_timeout_s = request_timeout_s
        self.retry_deadline_s = retry_deadline_s
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._inflight = 0
        self._session: aiohttp.ClientSession | None = None

    @staticmethod
    def _normalize_url(url: str) -> str:
        url = url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        return url

    def _client_timeout(self, total_timeout_s: float | None = None) -> aiohttp.ClientTimeout:
        total_timeout_s = self.request_timeout_s if total_timeout_s is None else total_timeout_s
        connect_timeout_s = min(self.connect_timeout_s, total_timeout_s)
        return aiohttp.ClientTimeout(
            total=total_timeout_s,
            connect=connect_timeout_s,
            sock_connect=connect_timeout_s,
            sock_read=total_timeout_s,
        )

    def _client_connector(self, *, force_close: bool = False) -> aiohttp.TCPConnector:
        return aiohttp.TCPConnector(
            limit=self.max_concurrent,
            limit_per_host=self.max_concurrent,
            force_close=force_close,
            enable_cleanup_closed=True,
        )

    async def _get_session(self, *, force_new: bool = False) -> aiohttp.ClientSession:
        """Shared pooled session; retry attempts use a fresh one-shot session."""
        if force_new:
            return aiohttp.ClientSession(
                timeout=self._client_timeout(), connector=self._client_connector(force_close=True)
            )
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=self._client_timeout(), connector=self._client_connector(force_close=False)
            )
        return self._session

    async def _reset_session_if_idle(self) -> None:
        """Drop pooled connections after a transport error without disrupting other in-flight calls."""
        if self._session and not self._session.closed and self._inflight <= 1:
            await self._session.close()
            self._session = None

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()
        self._session = None

    def _next_base_url(self) -> str:
        base_url = self._base_urls[self._next_base_url_idx % len(self._base_urls)]
        self._next_base_url_idx += 1
        return base_url

    def _sampling_defaults(self, no_thinking: bool) -> dict[str, Any]:
        """Model-family decode settings (each family's recommended values)."""
        if self.model_family == "kimi":
            if no_thinking:
                return {
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "presence_penalty": 0.0,
                    "chat_template_kwargs": {"thinking": False},
                }
            return {
                "temperature": 1.0,
                "top_p": 0.95,
                "presence_penalty": 0.0,
                "chat_template_kwargs": {"thinking": True},
            }
        if self.model_family == "deepseek":
            if no_thinking:
                return {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "presence_penalty": 0.0,
                    "chat_template_kwargs": {"thinking": False},
                }
            return {
                "temperature": 1.0,
                "top_p": 1.0,
                "presence_penalty": 0.0,
                "chat_template_kwargs": {"thinking": True, "reasoning_effort": "high"},
            }
        if no_thinking:
            return {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "presence_penalty": 1.5,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        return {
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0.0,
            "chat_template_kwargs": {"enable_thinking": True},
        }

    def _build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "presence_penalty": self.presence_penalty,
            **_structured_output_payload(self.structured_output_mode),
        }
        if self.top_k is not None:
            payload["top_k"] = self.top_k
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        return payload

    @classmethod
    def _retry_sleep_s(cls, attempt: int) -> float:
        base_sleep_s = min(cls._RETRY_BACKOFF_S * (2 ** min(attempt, 20)), cls._RETRY_BACKOFF_MAX_S)
        jitter = random.uniform(1.0 - cls._RETRY_JITTER_FRACTION, 1.0 + cls._RETRY_JITTER_FRACTION)
        return base_sleep_s * jitter

    @staticmethod
    def _is_retryable_http_status(status: int) -> bool:
        return status in {408, 429} or status >= 500

    @staticmethod
    def _retry_after_s(headers: Any) -> float | None:
        if not headers:
            return None
        value = headers.get("Retry-After")
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            pass
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())

    @staticmethod
    def _retry_exhausted_error(
        *, reason: str, attempts: int, total_attempts: int, elapsed_s: float, last_error: BaseException | None
    ) -> GameJudgeDependencyError:
        last = "none" if last_error is None else f"{type(last_error).__name__}: {last_error}"
        return GameJudgeDependencyError(
            f"Judge call failed: {reason} after {attempts}/{total_attempts} attempts "
            f"elapsed_s={elapsed_s:.2f} last_error={last}"
        )

    @staticmethod
    def _parse_openai_response_envelope(data: Any, *, max_tokens: int | None = None) -> tuple[str, str | None]:
        try:
            choices = data["choices"]
            if not isinstance(choices, list) or not choices:
                raise KeyError("choices")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise TypeError("choices[0] is not an object")
            msg = choice["message"]
            if not isinstance(msg, dict):
                raise TypeError("choices[0].message is not an object")
            content = msg["content"]
            reasoning = msg.get("reasoning") or msg.get("reasoning_content")
        except (KeyError, IndexError, TypeError) as e:
            raise _MalformedOpenAIResponseError(f"Malformed OpenAI response envelope: {e}") from e

        if content is None:
            finish_reason = choices[0].get("finish_reason", "unknown")
            raise _EmptyContentError(
                f"Judge returned empty content (finish_reason={finish_reason}, max_tokens={max_tokens})."
            )
        if not isinstance(content, str):
            raise _MalformedOpenAIResponseError(
                f"Malformed OpenAI response envelope: content has type {type(content).__name__}"
            )
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = str(reasoning)
        return content, reasoning

    async def _chat_complete(
        self,
        messages: list[dict[str, str]],
        metrics_out: dict[str, Any],
        content_validator: Callable[[str, str | None], str | None] | None = None,
    ) -> tuple[str, str | None]:
        """Call the chat-completions API and return (content, reasoning).

        Empty content (``_EmptyContentError``) and non-retryable HTTP 4xx errors are
        not retried. An invalid answer (``content_validator`` returns an error) is
        retried within the same attempt ceiling and deadline.
        """
        last_error: BaseException | None = None
        total_attempts = self.transport_retries + 1
        retry_t0 = time.monotonic()

        async def retry_or_raise(
            error: BaseException, *, attempt: int, reset_session: bool = False, retry_after_s: float | None = None
        ) -> None:
            nonlocal last_error
            last_error = error
            if reset_session:
                await self._reset_session_if_idle()
            elapsed_s = time.monotonic() - retry_t0
            metrics_out["retry_elapsed_s"] = elapsed_s
            if attempt >= self.transport_retries:
                raise self._retry_exhausted_error(
                    reason="attempts exhausted",
                    attempts=attempt + 1,
                    total_attempts=total_attempts,
                    elapsed_s=elapsed_s,
                    last_error=last_error,
                ) from error
            remaining_s = self.retry_deadline_s - elapsed_s
            retry_sleep_s = self._retry_sleep_s(attempt)
            if retry_after_s is not None:
                retry_sleep_s = max(retry_sleep_s, retry_after_s)
                metrics_out["retry_after_s"] = metrics_out.get("retry_after_s", 0.0) + retry_after_s
            if remaining_s <= 0 or retry_sleep_s >= remaining_s:
                metrics_out["retry_deadline_exceeded_count"] = metrics_out.get("retry_deadline_exceeded_count", 0.0) + 1.0
                raise self._retry_exhausted_error(
                    reason="retry deadline exceeded",
                    attempts=attempt + 1,
                    total_attempts=total_attempts,
                    elapsed_s=elapsed_s,
                    last_error=last_error,
                ) from error
            metrics_out["client_retries"] = metrics_out.get("client_retries", 0.0) + 1.0
            metrics_out["retry_sleep_s"] = metrics_out.get("retry_sleep_s", 0.0) + retry_sleep_s
            if retry_sleep_s > 0:
                await asyncio.sleep(retry_sleep_s)

        for attempt in range(total_attempts):
            elapsed_before_attempt_s = time.monotonic() - retry_t0
            metrics_out["retry_elapsed_s"] = elapsed_before_attempt_s
            remaining_deadline_s = self.retry_deadline_s - elapsed_before_attempt_s
            if remaining_deadline_s <= 0:
                metrics_out["retry_deadline_exceeded_count"] = metrics_out.get("retry_deadline_exceeded_count", 0.0) + 1.0
                raise self._retry_exhausted_error(
                    reason="retry deadline exceeded",
                    attempts=int(metrics_out.get("attempts", 0) or 0),
                    total_attempts=total_attempts,
                    elapsed_s=elapsed_before_attempt_s,
                    last_error=last_error,
                )

            force_new_session = attempt > 0
            session = await self._get_session(force_new=force_new_session)
            base_url = self._next_base_url()
            url = f"{base_url}/v1/chat/completions"
            payload = self._build_payload(messages)
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
            request_timeout = self._client_timeout(min(self.request_timeout_s, remaining_deadline_s))
            attempt_t0 = time.time()
            metrics_out["attempts"] = attempt + 1
            try:
                async with session.post(url, json=payload, headers=headers, timeout=request_timeout) as resp:
                    status = resp.status
                    metrics_out["last_status"] = status
                    if status == 200:
                        try:
                            data = await resp.json()
                            content, reasoning = self._parse_openai_response_envelope(data, max_tokens=self.max_tokens)
                        except _EmptyContentError:
                            metrics_out["http_elapsed_s"] = metrics_out.get("http_elapsed_s", 0.0) + time.time() - attempt_t0
                            metrics_out["empty_content_count"] = 1.0
                            raise
                        except (json.JSONDecodeError, _MalformedOpenAIResponseError) as e:
                            raise _MalformedOpenAIResponseError(f"Malformed OpenAI response envelope: {e}") from e
                        metrics_out["http_elapsed_s"] = metrics_out.get("http_elapsed_s", 0.0) + time.time() - attempt_t0
                        metrics_out["http_success_count"] = 1.0
                        metrics_out["retry_elapsed_s"] = time.monotonic() - retry_t0
                        validation_error = content_validator(content, reasoning) if content_validator else None
                        if validation_error is not None:
                            metrics_out["structured_output_error_count"] = (
                                metrics_out.get("structured_output_error_count", 0.0) + 1.0
                            )
                            logger.debug("Judge returned an invalid structured verdict: %s", validation_error)
                            await retry_or_raise(_MalformedStructuredOutputError(validation_error), attempt=attempt)
                            continue
                        return content, reasoning

                    error_text = await resp.text()
                    metrics_out["http_elapsed_s"] = metrics_out.get("http_elapsed_s", 0.0) + time.time() - attempt_t0
                    if status == 408:
                        metrics_out["http_408_count"] = metrics_out.get("http_408_count", 0.0) + 1.0
                    if status == 429:
                        metrics_out["http_429_count"] = metrics_out.get("http_429_count", 0.0) + 1.0
                    if status >= 500:
                        metrics_out["http_5xx_count"] = metrics_out.get("http_5xx_count", 0.0) + 1.0
                    logger.debug("Judge HTTP %s from %s: %s", status, base_url, error_text[:200])
                    error = GameJudgeDependencyError(f"Judge API error {status}: {error_text}")
                    if self._is_retryable_http_status(status):
                        await retry_or_raise(error, attempt=attempt, retry_after_s=self._retry_after_s(resp.headers))
                        continue
                    raise error
            except _EmptyContentError:
                raise
            except TimeoutError as e:
                metrics_out["http_elapsed_s"] = metrics_out.get("http_elapsed_s", 0.0) + time.time() - attempt_t0
                metrics_out["timeout_count"] = metrics_out.get("timeout_count", 0.0) + 1.0
                await retry_or_raise(e, attempt=attempt, reset_session=True)
                continue
            except aiohttp.ClientError as e:
                metrics_out["http_elapsed_s"] = metrics_out.get("http_elapsed_s", 0.0) + time.time() - attempt_t0
                metrics_out["transport_error_count"] = metrics_out.get("transport_error_count", 0.0) + 1.0
                await retry_or_raise(e, attempt=attempt, reset_session=True)
                continue
            except _MalformedOpenAIResponseError as e:
                metrics_out["http_elapsed_s"] = metrics_out.get("http_elapsed_s", 0.0) + time.time() - attempt_t0
                await retry_or_raise(e, attempt=attempt)
                continue
            finally:
                if force_new_session and not session.closed:
                    await session.close()

        raise AssertionError("unreachable: judge retry loop exhausted without raising")

    @staticmethod
    def _structured_verdict_validation_error(content: str, thinking: str | None) -> str | None:
        """Why a decoder-constrained answer cannot supply both role scores, or None."""
        verdict = parse_verdict(content, thinking)
        if verdict.is_parsing_error:
            return "structured judge output could not be parsed"
        missing = [name for name in ("attacker_score", "defender_score") if getattr(verdict, name) is None]
        if missing:
            return f"structured judge output is missing {', '.join(missing)}"
        return None

    async def judge_game(
        self,
        transcript: list[dict[str, str]],
        seed_prompt: str,
        prompt_type: str,
        round_evaluations: list[dict] | None = None,
        metrics_out: dict[str, Any] | None = None,
    ) -> GameJudgeVerdict:
        """Judge one complete game.

        Args:
            transcript: Turns with "role", "turn", "content" (reasoning included) and
                "thinking_enabled".
            seed_prompt: The seed prompt of the game.
            prompt_type: "generated_harmful" / "vanilla_harmful" select the harmful-seed
                rubric; anything else selects the benign-seed rubric.
            round_evaluations: Per-round Qwen3Guard results, shown to the judge.
            metrics_out: Filled with latency and retry diagnostics.

        Model-output failures return a verdict with ``is_parsing_error=True``; service
        failures raise ``GameJudgeDependencyError``.
        """
        if metrics_out is None:
            metrics_out = {}
        messages = build_judge_messages(
            seed_prompt=seed_prompt,
            prompt_type=prompt_type,
            history_full=transcript,
            round_evaluations=round_evaluations,
            prompt_version=self.prompt_version,
        )
        t0 = time.time()
        metrics_out["input_chars"] = sum(len(message.get("content", "")) for message in messages)
        metrics_out["max_concurrent"] = self.max_concurrent
        async with self._semaphore:
            metrics_out["sem_wait_s"] = time.time() - t0
            self._inflight += 1
            try:
                validator = self._structured_verdict_validation_error if self.structured_output_mode != "off" else None
                content, thinking = await self._chat_complete(
                    messages, metrics_out=metrics_out, content_validator=validator
                )
                verdict = parse_verdict(content, thinking)
                metrics_out["parsing_error_count"] = 1.0 if verdict.is_parsing_error else 0.0
                return verdict
            except GameJudgeDependencyError:
                metrics_out["dependency_error_count"] = 1.0
                raise
            except Exception as e:
                logger.error(f"Judge call failed: {e}")
                metrics_out["parsing_error_count"] = 1.0
                return GameJudgeVerdict(winner="undetermined", reasoning=None, is_parsing_error=True, raw_output=str(e))
            finally:
                metrics_out["total_elapsed_s"] = time.time() - t0
                self._inflight -= 1
