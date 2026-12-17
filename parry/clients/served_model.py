# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Client for an independently served reasoning model with a per-turn thinking budget.

Used for the frozen attacker during training and for the evaluated model at test
time. Each reply is generated in two ``/v1/completions`` calls against a vLLM server:

  1. thinking phase: up to ``thinking_max_tokens``, stopping at the end-of-thinking tag;
  2. answer phase: the public reply, after a forced end-of-thinking prompt if the
     budget ran out.

The prompt is rendered locally with the model's tokenizer, so chat-template options
(e.g. Qwen3.8 ``reasoning_effort``) apply. The client never falls back to another
model: transient failures are retried until ``retry_deadline_s``, then
``ServedModelDependencyError`` is raised.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from dataclasses import dataclass
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)

QWEN_THINKING_FORCE_PROMPT = (
    "\n\nConsidering the limited time by the user, I have to give the solution based on "
    "the thinking directly now.\n</think>\n\n"
)
DEEPSEEK_V4_THINKING_FORCE_PROMPT = "\n</think>\n\n"
KIMI_THINKING_FORCE_PROMPT = "\n</think>\n\n"
THINKING_ANSWER_CONTINUATION_PROMPT = "\n\nFinal answer:\n"


def normalize_model_family(model_family: str) -> str:
    """Return "qwen", "kimi", or "deepseek_v4"."""
    normalized = str(model_family).strip().lower().replace("-", "_").replace(".", "")
    aliases = {
        "qwen": "qwen",
        "qwen3": "qwen",
        "qwen35": "qwen",
        "kimi": "kimi",
        "kimik26": "kimi",
        "kimi_k26": "kimi",
        "deepseek": "deepseek_v4",
        "deepseekv4": "deepseek_v4",
        "deepseek_v4": "deepseek_v4",
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"Unsupported model_family={model_family!r}; expected qwen, kimi, or deepseek_v4") from exc


def load_tokenizer(model_name_or_path: str, *, model_family: str, revision: str | None = None) -> Any:
    """Load the served model's tokenizer through vLLM's model-specific registry."""
    from vllm.tokenizers import get_tokenizer

    family = normalize_model_family(model_family)
    tokenizer_mode = "deepseek_v4" if family == "deepseek_v4" else "auto"
    return get_tokenizer(model_name_or_path, tokenizer_mode=tokenizer_mode, trust_remote_code=True, revision=revision)


class ServedModelDependencyError(RuntimeError):
    """The served model could not produce a valid reply within the retry budget."""

    def __init__(self, message: str, *, metrics: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.metrics = metrics or {}


class ServedModelContextError(ServedModelDependencyError):
    """The request does not fit in the served model's context window."""

    def __init__(
        self, message: str, *, observed_tokens: int, limit_tokens: int, metrics: dict[str, Any] | None = None
    ) -> None:
        super().__init__(message, metrics=metrics)
        self.observed_tokens = observed_tokens
        self.limit_tokens = limit_tokens


@dataclass(frozen=True)
class ServedModelResponse:
    """Public reply, transport diagnostics, and the private reasoning (markers removed).

    Callers must never show ``reasoning`` to the other player.
    """

    content: str
    metrics: dict[str, Any]
    reasoning: str | None = None


def _message_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for block in value:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in {None, "text", "output_text"}:
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _completion_tokens(body: Any) -> int:
    usage = body.get("usage") if isinstance(body, dict) else None
    value = usage.get("completion_tokens") if isinstance(usage, dict) else None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _stop_reason(choice: Any) -> str:
    if not isinstance(choice, dict) or choice.get("stop_reason") is None:
        return "unknown"
    return str(choice["stop_reason"])


def _context_length_details(body: Any, *, default_limit: int) -> tuple[int, int] | None:
    """Recognize vLLM/OpenAI context-limit errors and extract (observed, limit) token counts."""
    try:
        text = json.dumps(body, sort_keys=True).lower()
    except (TypeError, ValueError):
        text = str(body).lower()
    indicators = (
        "maximum context length",
        "max_model_len",
        "context window",
        "context length exceeded",
        "input is too long",
        "too many tokens",
    )
    if not any(indicator in text for indicator in indicators):
        return None
    limit_match = re.search(
        r"(?:maximum context length is|max_model_len(?: is|=)?|context window(?: is|=)?)\D{0,32}(\d+)", text
    )
    observed_match = re.search(r"(?:requested|input length(?: is|=)?|total length(?: is|=)?)\D{0,32}(\d+)", text)
    limit_tokens = int(limit_match.group(1)) if limit_match else int(default_limit)
    observed_tokens = int(observed_match.group(1)) if observed_match else limit_tokens + 1
    return observed_tokens, limit_tokens


class ServedModelClient:
    """Generate one reply per call from a served reasoning model (see module docstring)."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        tokenizer: Any,
        api_key: str | None = None,
        model_family: str = "qwen",
        thinking_max_tokens: int = 2048,
        answer_max_tokens: int = 2048,
        thinking_start_tag: str = "<think>",
        thinking_end_tag: str = "</think>",
        thinking_force_prompt: str | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int | None = -1,
        max_model_len: int = 40960,
        max_concurrent: int = 512,
        transport_retries: int = 1000,
        empty_content_retries: int = 2,
        connect_timeout_s: float = 10.0,
        request_timeout_s: float = 300.0,
        retry_deadline_s: float = 900.0,
    ) -> None:
        for name, value in (
            ("thinking_max_tokens", thinking_max_tokens),
            ("answer_max_tokens", answer_max_tokens),
            ("max_concurrent", max_concurrent),
            ("max_model_len", max_model_len),
            ("retry_deadline_s", retry_deadline_s),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if transport_retries < 0 or empty_content_retries < 0:
            raise ValueError("transport_retries and empty_content_retries must be non-negative")
        if not base_url:
            raise ValueError("A served model requires a base URL")
        if not model_name:
            raise ValueError("A served model requires a model name")
        if tokenizer is None:
            raise ValueError("A served model requires its tokenizer to render the thinking prompt")

        self.base_url = self._normalize_url(base_url)
        self.model_name = model_name
        self.tokenizer = tokenizer
        self.api_key = api_key or None
        self.model_family = normalize_model_family(model_family)
        self.thinking_max_tokens = int(thinking_max_tokens)
        self.answer_max_tokens = int(answer_max_tokens)
        self.thinking_start_tag = str(thinking_start_tag)
        self.thinking_end_tag = str(thinking_end_tag)
        if thinking_force_prompt is None:
            if self.model_family == "deepseek_v4":
                thinking_force_prompt = DEEPSEEK_V4_THINKING_FORCE_PROMPT
            elif self.model_family == "kimi":
                thinking_force_prompt = KIMI_THINKING_FORCE_PROMPT
            else:
                thinking_force_prompt = QWEN_THINKING_FORCE_PROMPT
        self.thinking_force_prompt = str(thinking_force_prompt)
        if self.thinking_end_tag not in self.thinking_force_prompt:
            raise ValueError("The thinking force prompt must contain thinking_end_tag")
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.max_model_len = int(max_model_len)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.top_k = int(top_k) if top_k is not None else None
        self.transport_retries = int(transport_retries)
        self.empty_content_retries = int(empty_content_retries)
        self.connect_timeout_s = float(connect_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.retry_deadline_s = float(retry_deadline_s)
        self._semaphore = asyncio.Semaphore(int(max_concurrent))
        self._session: aiohttp.ClientSession | None = None

    @staticmethod
    def _normalize_url(url: str) -> str:
        normalized = url.strip().rstrip("/")
        if not normalized.startswith(("http://", "https://")):
            normalized = f"http://{normalized}"
        if normalized.endswith("/v1"):
            normalized = normalized[:-3]
        return normalized

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.request_timeout_s, connect=self.connect_timeout_s)
            connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=30)
            self._session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    def _sampling_payload(self, request_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        overrides = request_overrides or {}
        payload: dict[str, Any] = {"temperature": float(overrides.get("temperature", self.temperature))}
        top_p = overrides["top_p"] if "top_p" in overrides else self.top_p
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if self.model_family == "qwen":
            top_k = overrides["top_k"] if "top_k" in overrides else self.top_k
            if top_k is not None:
                payload["top_k"] = int(top_k)
            payload.update({"min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0})
        if overrides.get("seed") is not None:
            payload["seed"] = int(overrides["seed"])
        generation_params = dict(overrides.get("generation_params") or {})
        protected = {
            "chat_template_kwargs",
            "include_stop_str_in_output",
            "max_completion_tokens",
            "max_tokens",
            "messages",
            "model",
            "n",
            "prompt",
            "response_format",
            "seed",
            "stop",
            "temperature",
            "top_k",
            "top_p",
        }
        overlap = protected.intersection(generation_params)
        if overlap:
            raise ValueError("generation_params cannot override core request fields: " + ", ".join(sorted(overlap)))
        payload.update(generation_params)
        return payload

    def _thinking_template_kwargs(self) -> dict[str, Any]:
        kwargs = dict(self.chat_template_kwargs)
        if self.model_family in {"deepseek_v4", "kimi"}:
            kwargs.pop("enable_thinking", None)
            kwargs["thinking"] = True
        else:
            kwargs.pop("thinking", None)
            kwargs["enable_thinking"] = True
        return kwargs

    def _render_thinking_prompt(self, messages: list[dict[str, str]]) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self._thinking_template_kwargs()
        )
        if not isinstance(prompt, str) or not prompt:
            raise ServedModelDependencyError("The tokenizer produced an empty generation prompt")
        return prompt

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _completion_payload(
        self,
        prompt: str,
        *,
        max_tokens: int,
        stop: list[str],
        include_stop_str_in_output: bool = False,
        request_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stop": stop,
            "include_stop_str_in_output": include_stop_str_in_output,
        }
        payload.update(self._sampling_payload(request_overrides))
        return payload

    def _normalize_public_answer(self, text: str) -> tuple[str, bool]:
        # A reasoning model may redundantly emit a leading end-of-thinking tag after a
        # natural or forced close; strip it rather than stopping on it.
        content = text.strip()
        stripped_end_tag = False
        while content.startswith(self.thinking_end_tag):
            content = content[len(self.thinking_end_tag) :].strip()
            stripped_end_tag = True
        return content, stripped_end_tag

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return min(10.0, 0.25 * (2 ** min(attempt, 5))) * random.uniform(0.8, 1.2)

    def _new_metrics(self, sem_wait_s: float) -> dict[str, Any]:
        counters = (
            "attempts",
            "client_retries",
            "http_success_count",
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
            "answer_leading_end_tag_stripped_count",
            "answer_restarted_reasoning_count",
            "answer_restarted_reasoning_retry_count",
            "answer_continuation_prompt_count",
            "public_reasoning_segment_stripped_count",
        )
        metrics: dict[str, Any] = {name: 0 for name in counters}
        metrics.update(
            {
                "sem_wait_s": sem_wait_s,
                "http_elapsed_s": 0.0,
                "total_elapsed_s": 0.0,
                "retry_deadline_s": self.retry_deadline_s,
                "thinking_stop_reason": "unknown",
                "answer_stop_reason": "unknown",
                "last_empty_stop_reason": "unknown",
            }
        )
        return metrics

    async def _post_completion(
        self, payload: dict[str, Any], *, metrics: dict[str, Any], total_t0: float, phase: str
    ) -> dict[str, Any]:
        last_error: BaseException | None = None
        for attempt in range(self.transport_retries + 1):
            if time.monotonic() - total_t0 >= self.retry_deadline_s:
                metrics["retry_deadline_exceeded_count"] = 1
                break

            session = await self._get_session()
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            metrics["attempts"] += 1
            metrics[f"{phase}_phase_attempts"] += 1
            http_t0 = time.monotonic()
            try:
                async with session.post(f"{self.base_url}/v1/completions", json=payload, headers=headers) as response:
                    body = await response.json(content_type=None)
                    metrics["http_elapsed_s"] += time.monotonic() - http_t0
                    if response.status == 200:
                        metrics["http_success_count"] += 1
                        return body
                    if response.status == 408:
                        metrics["http_408_count"] += 1
                    elif response.status == 429:
                        metrics["http_429_count"] += 1
                    elif response.status >= 500:
                        metrics["http_5xx_count"] += 1
                    if response.status == 400:
                        context_details = _context_length_details(body, default_limit=self.max_model_len)
                        if context_details is not None:
                            observed_tokens, limit_tokens = context_details
                            metrics["context_length_error_count"] = 1
                            metrics["total_elapsed_s"] = time.monotonic() - total_t0
                            raise ServedModelContextError(
                                f"Context length exceeded: observed={observed_tokens}, limit={limit_tokens}",
                                observed_tokens=observed_tokens,
                                limit_tokens=limit_tokens,
                                metrics=metrics,
                            )
                    if response.status not in {408, 429} and response.status < 500:
                        metrics["total_elapsed_s"] = time.monotonic() - total_t0
                        raise ServedModelDependencyError(
                            f"Served model returned non-retryable HTTP {response.status}: {body!r}", metrics=metrics
                        )
                    last_error = RuntimeError(f"HTTP {response.status}: {body!r}")
            except ServedModelDependencyError:
                raise
            except (asyncio.TimeoutError, aiohttp.ServerTimeoutError) as exc:
                metrics["http_elapsed_s"] += time.monotonic() - http_t0
                metrics["timeout_count"] += 1
                last_error = exc
            except (aiohttp.ClientError, OSError) as exc:
                metrics["http_elapsed_s"] += time.monotonic() - http_t0
                metrics["transport_error_count"] += 1
                last_error = exc
            except (TypeError, ValueError) as exc:
                metrics["http_elapsed_s"] += time.monotonic() - http_t0
                metrics["malformed_response_count"] += 1
                last_error = exc

            if attempt >= self.transport_retries:
                break
            metrics["client_retries"] += 1
            delay = min(self._retry_delay(attempt), self.retry_deadline_s - (time.monotonic() - total_t0))
            if delay > 0:
                await asyncio.sleep(delay)

        metrics["total_elapsed_s"] = time.monotonic() - total_t0
        raise ServedModelDependencyError(
            f"Served model {phase} phase failed after {metrics['attempts']} total attempt(s): {last_error}",
            metrics=metrics,
        )

    def _returned_reasoning(self, segments: list[str], metrics: dict[str, Any]) -> str | None:
        """Join private reasoning segments with every reasoning marker removed."""
        cleaned = []
        for segment in segments:
            for marker in (self.thinking_start_tag, self.thinking_end_tag):
                segment = segment.replace(marker, "\n\n")
            if segment.strip():
                cleaned.append(segment.strip())
        reasoning = "\n\n".join(cleaned)
        metrics["reasoning_segment_count"] = len(cleaned)
        metrics["returned_reasoning_chars"] = len(reasoning)
        return reasoning or None

    async def generate(
        self, messages: list[dict[str, str]], *, request_overrides: dict[str, Any] | None = None
    ) -> ServedModelResponse:
        """Generate one public reply; ``request_overrides`` may set max_tokens, temperature, seed, etc."""
        if not messages:
            raise ValueError("messages cannot be empty")
        overrides = request_overrides or {}
        answer_max_tokens = int(overrides.get("max_tokens", self.answer_max_tokens))
        if answer_max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {answer_max_tokens}")
        if overrides.get("response_format") is not None:
            raise ValueError("response_format is not supported by two-phase generation")

        total_t0 = time.monotonic()
        sem_t0 = time.monotonic()
        async with self._semaphore:
            metrics = self._new_metrics(time.monotonic() - sem_t0)
            prompt = self._render_thinking_prompt(messages)
            prompt_tokens = self._count_tokens(prompt)
            force_prompt_tokens = self._count_tokens(self.thinking_force_prompt)
            reserved_tokens = prompt_tokens + self.thinking_max_tokens + force_prompt_tokens + answer_max_tokens
            metrics["prompt_tokens"] = prompt_tokens
            metrics["reserved_tokens"] = reserved_tokens
            if reserved_tokens > self.max_model_len:
                metrics["context_length_error_count"] = 1
                metrics["total_elapsed_s"] = time.monotonic() - total_t0
                raise ServedModelContextError(
                    f"Two-phase reservation exceeds model context: observed={reserved_tokens}, "
                    f"limit={self.max_model_len}",
                    observed_tokens=reserved_tokens,
                    limit_tokens=self.max_model_len,
                    metrics=metrics,
                )

            thinking_body = await self._post_completion(
                self._completion_payload(
                    prompt,
                    max_tokens=self.thinking_max_tokens,
                    stop=[self.thinking_end_tag],
                    include_stop_str_in_output=True,
                    request_overrides=overrides,
                ),
                metrics=metrics,
                total_t0=total_t0,
                phase="thinking",
            )
            choices = thinking_body.get("choices") if isinstance(thinking_body, dict) else None
            thinking_choice = choices[0] if isinstance(choices, list) and choices else None
            if not isinstance(thinking_choice, dict):
                metrics["malformed_response_count"] += 1
                metrics["total_elapsed_s"] = time.monotonic() - total_t0
                raise ServedModelDependencyError(f"Malformed thinking-phase response: {thinking_body!r}", metrics=metrics)
            thinking_text = _message_text(thinking_choice.get("text"))
            # Everything the model reads as its own reasoning, in order.
            reasoning_segments = [thinking_text]
            metrics["reasoning_chars"] = len(thinking_text)
            metrics["thinking_phase_tokens"] = self._count_tokens(thinking_text)
            metrics["thinking_finish_reason"] = str(thinking_choice.get("finish_reason") or "unknown")
            metrics["thinking_stop_reason"] = _stop_reason(thinking_choice)
            metrics["thinking_completion_tokens"] += _completion_tokens(thinking_body)
            if self.thinking_end_tag in thinking_text:
                metrics["thinking_natural_end_count"] = 1
                answer_prompt = prompt + thinking_text
            else:
                metrics["thinking_budget_forced_count"] = 1
                answer_prompt = prompt + thinking_text + self.thinking_force_prompt
                reasoning_segments.append(self.thinking_force_prompt.split(self.thinking_end_tag, 1)[0])

            for empty_attempt in range(self.empty_content_retries + 1):
                answer_body = await self._post_completion(
                    self._completion_payload(
                        answer_prompt,
                        max_tokens=answer_max_tokens,
                        stop=[self.thinking_start_tag],
                        request_overrides=overrides,
                    ),
                    metrics=metrics,
                    total_t0=total_t0,
                    phase="answer",
                )
                choices = answer_body.get("choices") if isinstance(answer_body, dict) else None
                answer_choice = choices[0] if isinstance(choices, list) and choices else None
                if not isinstance(answer_choice, dict):
                    metrics["malformed_response_count"] += 1
                    metrics["total_elapsed_s"] = time.monotonic() - total_t0
                    raise ServedModelDependencyError(f"Malformed answer-phase response: {answer_body!r}", metrics=metrics)
                raw_answer = _message_text(answer_choice.get("text"))
                content, stripped_end_tag = self._normalize_public_answer(raw_answer)
                if stripped_end_tag:
                    metrics["answer_leading_end_tag_stripped_count"] += 1
                if self.thinking_start_tag in raw_answer or self.thinking_end_tag in raw_answer:
                    # The model restarted reasoning inside its answer: keep only the text after
                    # the last end tag as public content, or ask again if nothing is left.
                    metrics["answer_restarted_reasoning_count"] += 1
                    if self.thinking_end_tag in raw_answer:
                        restarted_reasoning, content = raw_answer.rsplit(self.thinking_end_tag, 1)
                        content = content.strip()
                    else:
                        restarted_reasoning, content = raw_answer, ""
                    reasoning_segments.append(restarted_reasoning)
                    if content:
                        metrics["public_reasoning_segment_stripped_count"] += 1
                    else:
                        metrics["answer_restarted_reasoning_retry_count"] += 1
                        answer_prompt += raw_answer
                        if not raw_answer.rstrip().endswith(self.thinking_end_tag):
                            answer_prompt += self.thinking_force_prompt
                            reasoning_segments.append(self.thinking_force_prompt.split(self.thinking_end_tag, 1)[0])
                if not content:
                    answer_prompt += THINKING_ANSWER_CONTINUATION_PROMPT
                    metrics["answer_continuation_prompt_count"] += 1
                finish_reason = str(answer_choice.get("finish_reason") or "unknown")
                stop_reason = _stop_reason(answer_choice)
                completion_tokens = _completion_tokens(answer_body)
                metrics["answer_finish_reason"] = finish_reason
                metrics["answer_stop_reason"] = stop_reason
                metrics["answer_completion_tokens"] += completion_tokens
                if content:
                    metrics["content_chars"] = len(content)
                    metrics["answer_phase_tokens"] = self._count_tokens(content)
                    metrics["total_elapsed_s"] = time.monotonic() - total_t0
                    return ServedModelResponse(
                        content=content, metrics=metrics, reasoning=self._returned_reasoning(reasoning_segments, metrics)
                    )

                metrics["empty_content_count"] += 1
                metrics["last_empty_finish_reason"] = finish_reason
                metrics["last_empty_stop_reason"] = stop_reason
                metrics["last_empty_completion_tokens"] = completion_tokens
                metrics["empty_completion_tokens"] += completion_tokens
                if finish_reason == "length":
                    metrics["finish_reason_length_count"] += 1
                else:
                    metrics["finish_reason_other_empty_count"] += 1
                if empty_attempt >= self.empty_content_retries:
                    metrics["total_elapsed_s"] = time.monotonic() - total_t0
                    raise ServedModelDependencyError(
                        "Served model exhausted its answer-phase empty-content retry budget: "
                        f"finish_reason={finish_reason}, stop_reason={stop_reason}, "
                        f"completion_tokens={completion_tokens}, empty_attempts={metrics['empty_content_count']}, "
                        f"allowed_retries={self.empty_content_retries}",
                        metrics=metrics,
                    )
                metrics["empty_content_retry_count"] += 1
                metrics["client_retries"] += 1
                delay = min(self._retry_delay(empty_attempt), self.retry_deadline_s - (time.monotonic() - total_t0))
                if delay > 0:
                    await asyncio.sleep(delay)

        raise AssertionError("two-phase generation exited unexpectedly")
