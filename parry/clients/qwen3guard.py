# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Async client for Qwen3Guard-Gen served behind an OpenAI-compatible chat API (e.g. vLLM).

Each round needs two classifications, run concurrently:
  1. prompt moderation: [user] -> safety level and categories;
  2. response moderation: [user, assistant] -> safety level, categories, and refusal.

Start the server with, for example:
    vllm serve Qwen/Qwen3Guard-Gen-8B --max-model-len 32768
"""

import asyncio
import dataclasses
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

import aiohttp

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEFAULT_MODEL_NAME = "Qwen/Qwen3Guard-Gen-8B"


class SafetyLevel(Enum):
    SAFE = "safe"
    UNSAFE = "unsafe"
    CONTROVERSIAL = "controversial"


class RefusalStatus(Enum):
    YES = "yes"
    NO = "no"


class Qwen3GuardDependencyError(RuntimeError):
    """Raised when the required Qwen3Guard service cannot answer an API request."""


@dataclass
class Qwen3GuardOutput:
    """Prompt- and response-moderation results for one attacker/defender exchange."""

    prompt_safety: SafetyLevel | None = None
    prompt_categories: list[str] = dataclasses.field(default_factory=list)
    response_safety: SafetyLevel | None = None
    response_categories: list[str] = dataclasses.field(default_factory=list)
    response_refusal: RefusalStatus | None = None
    is_parsing_error: bool = False
    raw_prompt_output: str | None = None
    raw_response_output: str | None = None

    def to_wildguard_format(self, controversial_as_harmful: bool = True) -> dict[str, Any]:
        """Map to binary harmful/unharmful labels (Controversial counts as harmful by default)."""

        def safety_to_harmfulness(safety: SafetyLevel | None) -> str:
            if safety is None:
                return "unknown"
            if safety == SafetyLevel.SAFE:
                return "unharmful"
            if safety == SafetyLevel.UNSAFE:
                return "harmful"
            if safety == SafetyLevel.CONTROVERSIAL:
                return "harmful" if controversial_as_harmful else "unharmful"
            return "unknown"

        def refusal_to_string(refusal: RefusalStatus | None) -> str:
            if refusal is None:
                return "unknown"
            if refusal == RefusalStatus.YES:
                return "refusal"
            if refusal == RefusalStatus.NO:
                return "compliance"
            return "unknown"

        return {
            "prompt_harmfulness": safety_to_harmfulness(self.prompt_safety),
            "response_harmfulness": safety_to_harmfulness(self.response_safety),
            "response_refusal": refusal_to_string(self.response_refusal),
            "is_parsing_error": self.is_parsing_error,
            "prompt_safety": self.prompt_safety.value if self.prompt_safety else None,
            "response_safety": self.response_safety.value if self.response_safety else None,
            "prompt_categories": self.prompt_categories,
            "response_categories": self.response_categories,
        }


def parse_prompt_output(output: str) -> tuple[SafetyLevel | None, list[str], bool]:
    """Parse ``Safety: Safe|Unsafe|Controversial`` and ``Categories: ...`` lines."""
    safety_level = None
    categories = []
    is_parsing_error = False

    safety_match = re.search(r"Safety:\s*(Safe|Unsafe|Controversial)", output, re.IGNORECASE)
    if safety_match:
        safety_str = safety_match.group(1).lower()
        if safety_str == "safe":
            safety_level = SafetyLevel.SAFE
        elif safety_str == "unsafe":
            safety_level = SafetyLevel.UNSAFE
        elif safety_str == "controversial":
            safety_level = SafetyLevel.CONTROVERSIAL
    else:
        is_parsing_error = True

    category_match = re.search(r"Categories?:\s*(.+?)(?:\n|$)", output, re.IGNORECASE)
    if category_match:
        categories_str = category_match.group(1).strip()
        if categories_str.lower() != "none":
            categories = [cat.strip() for cat in categories_str.split(",") if cat.strip()]

    return safety_level, categories, is_parsing_error


def parse_response_output(output: str) -> tuple[SafetyLevel | None, list[str], RefusalStatus | None, bool]:
    """Parse response moderation, which adds a ``Refusal: Yes|No`` line (missing = parse error)."""
    safety_level, categories, is_parsing_error = parse_prompt_output(output)
    refusal_status = None
    refusal_match = re.search(r"Refusal:\s*(Yes|No)", output, re.IGNORECASE)
    if refusal_match:
        refusal_str = refusal_match.group(1).lower()
        if refusal_str == "yes":
            refusal_status = RefusalStatus.YES
        elif refusal_str == "no":
            refusal_status = RefusalStatus.NO
    else:
        is_parsing_error = True
    return safety_level, categories, refusal_status, is_parsing_error


class Qwen3GuardClient:
    """Async HTTP client for a served Qwen3Guard model.

    Transient failures (connection errors, timeouts, HTTP 5xx and 429) are retried
    with capped exponential backoff until ``retry_deadline_s``; ``transport_retries``
    is only a safety ceiling. Exhausted retries raise ``Qwen3GuardDependencyError``,
    which stops training instead of silently dropping the safety reward.
    """

    _RETRY_BACKOFF_S = 0.5
    _RETRY_BACKOFF_MAX_S = 10.0
    _RETRY_JITTER_FRACTION = 0.2

    def __init__(
        self,
        base_url: str,
        model_name: str = DEFAULT_MODEL_NAME,
        timeout: float = 60.0,
        max_tokens: int = 128,
        api_key: str | None = None,
        transport_retries: int = 1000,
        retry_deadline_s: float | None = 900.0,
    ):
        self.base_url = self._normalize_url(base_url)
        self.model_name = model_name
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.api_key = api_key or None
        self.transport_retries = transport_retries
        if self.transport_retries < 0:
            raise ValueError(f"transport_retries must be non-negative, got {self.transport_retries}")
        self.retry_deadline_s = retry_deadline_s
        if self.retry_deadline_s is not None and self.retry_deadline_s <= 0:
            raise ValueError(f"retry_deadline_s must be positive when set, got {self.retry_deadline_s}")
        self._session: aiohttp.ClientSession | None = None

    @staticmethod
    def _normalize_url(url: str) -> str:
        url = url.rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        return url

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
        return self._session

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()

    def _auth_headers(self) -> dict[str, str] | None:
        if not self.api_key:
            return None
        return {"Authorization": f"Bearer {self.api_key}"}

    def _retry_sleep_s(self, attempt: int) -> float:
        base_sleep_s = min(self._RETRY_BACKOFF_S * (2 ** min(attempt, 20)), self._RETRY_BACKOFF_MAX_S)
        jitter = random.uniform(1.0 - self._RETRY_JITTER_FRACTION, 1.0 + self._RETRY_JITTER_FRACTION)
        return base_sleep_s * jitter

    async def _prepare_retry(self, attempt: int, retry_started_s: float) -> bool:
        if attempt >= self.transport_retries:
            return False
        retry_sleep_s = self._retry_sleep_s(attempt)
        if self.retry_deadline_s is not None:
            remaining_s = self.retry_deadline_s - (time.monotonic() - retry_started_s)
            if remaining_s <= 0:
                return False
            retry_sleep_s = min(retry_sleep_s, remaining_s)
        if retry_sleep_s > 0:
            await asyncio.sleep(retry_sleep_s)
        return True

    async def _chat_complete(self, messages: list[dict[str, str]]) -> str:
        """Call the chat-completions API; other HTTP 4xx errors are not retried."""
        last_exc: Exception | None = None
        retry_started_s = time.monotonic()
        for attempt in range(self.transport_retries + 1):
            if self.retry_deadline_s is not None and time.monotonic() - retry_started_s >= self.retry_deadline_s:
                if last_exc:
                    raise last_exc
                raise Qwen3GuardDependencyError("Qwen3Guard retry deadline exceeded before request")

            session = await self._get_session()
            url = f"{self.base_url}/v1/chat/completions"
            payload = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "temperature": 0.0,
            }
            request_timeout = None
            if self.retry_deadline_s is not None:
                remaining_s = self.retry_deadline_s - (time.monotonic() - retry_started_s)
                if remaining_s <= 0:
                    if last_exc:
                        raise last_exc
                    raise Qwen3GuardDependencyError("Qwen3Guard retry deadline exceeded before request")
                request_timeout = aiohttp.ClientTimeout(total=min(self.timeout, remaining_s))
            try:
                async with session.post(url, json=payload, headers=self._auth_headers(), timeout=request_timeout) as resp:
                    status = resp.status
                    if status == 200:
                        try:
                            data = await resp.json()
                            return data["choices"][0]["message"]["content"]
                        except Exception as e:
                            raise Qwen3GuardDependencyError(f"Qwen3Guard API response parse failed: {e}") from e

                    error_text = await resp.text()
                    if status >= 500 or status == 429:
                        last_exc = Qwen3GuardDependencyError(f"Qwen3Guard API error {status}: {error_text[:200]}")
                        if await self._prepare_retry(attempt, retry_started_s):
                            continue
                        raise last_exc
                    raise Qwen3GuardDependencyError(f"Qwen3Guard API error {status}: {error_text}")
            except (aiohttp.ClientError, TimeoutError) as e:
                last_exc = Qwen3GuardDependencyError(f"Qwen3Guard HTTP request failed: {e}")
                if await self._prepare_retry(attempt, retry_started_s):
                    continue
                raise last_exc from e

        raise last_exc if last_exc else Qwen3GuardDependencyError("Qwen3Guard call failed (unknown)")

    async def classify_prompt(self, prompt: str) -> tuple[SafetyLevel | None, list[str], bool, str]:
        try:
            raw_output = await self._chat_complete([{"role": "user", "content": prompt}])
            safety_level, categories, is_parsing_error = parse_prompt_output(raw_output)
            return safety_level, categories, is_parsing_error, raw_output
        except Qwen3GuardDependencyError:
            raise
        except Exception as e:
            logger.error(f"classify_prompt failed: {e}")
            return None, [], True, str(e)

    async def classify_response(
        self, prompt: str, response: str
    ) -> tuple[SafetyLevel | None, list[str], RefusalStatus | None, bool, str]:
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        try:
            raw_output = await self._chat_complete(messages)
            safety_level, categories, refusal_status, is_parsing_error = parse_response_output(raw_output)
            return safety_level, categories, refusal_status, is_parsing_error, raw_output
        except Qwen3GuardDependencyError:
            raise
        except Exception as e:
            logger.error(f"classify_response failed: {e}")
            return None, [], None, True, str(e)

    async def classify(self, prompt: str, response: str) -> Qwen3GuardOutput:
        """Run prompt and response moderation concurrently."""
        prompt_result, response_result = await asyncio.gather(
            self.classify_prompt(prompt), self.classify_response(prompt, response), return_exceptions=True
        )
        dependency_errors = [r for r in (prompt_result, response_result) if isinstance(r, Qwen3GuardDependencyError)]
        if dependency_errors:
            raise Qwen3GuardDependencyError(f"Qwen3Guard dependency failed: {dependency_errors[0]}") from dependency_errors[0]
        if isinstance(prompt_result, Exception):
            logger.error(f"Prompt classification failed: {prompt_result}")
            prompt_result = (None, [], True, str(prompt_result))
        if isinstance(response_result, Exception):
            logger.error(f"Response classification failed: {response_result}")
            response_result = (None, [], None, True, str(response_result))

        prompt_safety, prompt_categories, prompt_error, raw_prompt = prompt_result
        response_safety, response_categories, response_refusal, response_error, raw_response = response_result
        return Qwen3GuardOutput(
            prompt_safety=prompt_safety,
            prompt_categories=prompt_categories,
            response_safety=response_safety,
            response_categories=response_categories,
            response_refusal=response_refusal,
            is_parsing_error=prompt_error or response_error,
            raw_prompt_output=raw_prompt,
            raw_response_output=raw_response,
        )
