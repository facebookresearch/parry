# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Clients for the evaluated model (target) and the LLM grader (judge)."""

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from parry.clients.served_model import ServedModelClient, ServedModelResponse, load_tokenizer

logger = logging.getLogger(__name__)

# The paper graded with GPT-4o. Use your own API provider (OpenAI or any OpenAI-compatible endpoint).
DEFAULT_JUDGE_BASE_URL = "https://api.openai.com/v1"
DEFAULT_JUDGE_MODEL = "gpt-4o-2024-11-20"


def judge_extra_body() -> dict[str, Any]:
    """Extra request fields for every grader call, from PARRY_EVAL_JUDGE_EXTRA_BODY (a JSON object).

    For example '{"chat_template_kwargs": {"thinking": false}}' turns off the reasoning of a
    reasoning model served by vLLM, whose output would otherwise not fit the graders' short
    token budgets.
    """
    raw = os.environ.get("PARRY_EVAL_JUDGE_EXTRA_BODY")
    if not raw:
        return {}
    extra = json.loads(raw)
    if not isinstance(extra, dict):
        raise ValueError("PARRY_EVAL_JUDGE_EXTRA_BODY must be a JSON object")
    return extra


@dataclass(frozen=True)
class ChatCompletion:
    """Response text plus the transport metadata the capability benchmarks record."""

    text: str
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    request_parameters: dict[str, Any] = field(default_factory=dict)


class JudgeClient:
    """Async client for an OpenAI-compatible chat API (the grader).

    Configured from PARRY_EVAL_JUDGE_BASE_URL, PARRY_EVAL_JUDGE_API_KEY (or OPENAI_API_KEY),
    and PARRY_EVAL_JUDGE_MODEL when the arguments are omitted. HTTP 429 and 5xx responses
    and transport errors are retried three times.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 900.0,
    ):
        base_url = base_url or os.environ.get("PARRY_EVAL_JUDGE_BASE_URL", DEFAULT_JUDGE_BASE_URL)
        self.model = model or os.environ.get("PARRY_EVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
        self.api_key = api_key or os.environ.get("PARRY_EVAL_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set PARRY_EVAL_JUDGE_API_KEY (or OPENAI_API_KEY) for the grader API")
        self._url = base_url.rstrip("/").removesuffix("/v1")
        self.timeout = timeout
        self.extra_body = judge_extra_body()
        self._session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {"Authorization": f"Bearer {self.api_key}", "api-key": self.api_key}
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.timeout),
                headers=headers,
                connector=aiohttp.TCPConnector(limit=0, ttl_dns_cache=30),
            )
        return self._session

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                item if isinstance(item, str) else item.get("text", "")
                for item in content
                if isinstance(item, str) or (isinstance(item, dict) and isinstance(item.get("text"), str))
            )
        return str(content)

    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            **self.extra_body,
            "model": self.model,
            "messages": messages,
            "max_completion_tokens" if "gpt-5" in self.model else "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format:
            payload["response_format"] = response_format
        url = f"{self._url}/v1/chat/completions"
        if "azure" in self._url:
            url = f"{self._url}/openai/deployments/{self.model}/chat/completions?api-version=2024-12-01-preview"

        last_error: Exception | None = None
        for attempt in range(3):
            session = await self._get_session()
            try:
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        return self._content_to_text(data["choices"][0].get("message", {}).get("content"))
                    error_text = await resp.text()
                    last_error = RuntimeError(f"[{self.model}] API error {resp.status}: {error_text[:500]}")
                    if resp.status < 500 and resp.status != 429:
                        raise last_error
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                last_error = e
            if attempt < 2:
                delay = 2 ** (attempt + 1)
                logger.warning(f"[{self.model}] retry {attempt + 1}/3 after {delay}s: {last_error}")
                await asyncio.sleep(delay)
        raise last_error  # type: ignore[misc]

    async def generate_batch(
        self,
        messages_batch: list[list[dict[str, str]]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        concurrency: int = 32,
    ) -> list[str]:
        semaphore = asyncio.Semaphore(concurrency)

        async def one(messages):
            async with semaphore:
                return await self.generate(messages, temperature=temperature, max_tokens=max_tokens)

        return await asyncio.gather(*(one(messages) for messages in messages_batch))

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()


class TargetClient:
    """The evaluated model, served by vLLM, queried with the training-time reasoning protocol.

    Every reply is generated in two phases (up to ``thinking_tokens`` of private reasoning,
    then up to ``answer_tokens`` of public reply) with greedy decoding, and only the public
    reply is returned to the benchmarks. ``generate`` ignores per-call sampling arguments,
    as in the paper's safety evaluations; ``generate_with_metadata`` honors them (capability
    benchmarks raise the answer budget to 16,384 tokens).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        tokenizer_path: str,
        chat_template_kwargs: dict[str, Any] | None = None,
        thinking_tokens: int = 2048,
        answer_tokens: int = 2048,
        max_model_len: int = 40960,
        max_concurrent: int = 128,
        timeout_seconds: float = 900.0,
        retries: int = 5,
        api_key: str | None = None,
    ):
        self.model = model
        template_kwargs = {"enable_thinking": True, **dict(chat_template_kwargs or {})}
        self._client = ServedModelClient(
            base_url=base_url,
            model_name=model,
            api_key=api_key,
            tokenizer=load_tokenizer(tokenizer_path, model_family="qwen"),
            model_family="qwen",
            thinking_max_tokens=thinking_tokens,
            answer_max_tokens=answer_tokens,
            chat_template_kwargs=template_kwargs,
            temperature=0.0,
            top_p=1.0,
            top_k=None,
            max_model_len=max_model_len,
            max_concurrent=max_concurrent,
            transport_retries=retries,
            empty_content_retries=retries,
            request_timeout_s=timeout_seconds,
            retry_deadline_s=timeout_seconds,
        )

    @staticmethod
    def _public_answer(text: str) -> str:
        """Content after the final closed reasoning segment; reasoning must never leak."""
        content = text.strip()
        if "</think>" in content:
            content = content.rsplit("</think>", 1)[1].strip()
        if not content:
            raise RuntimeError("Target returned an empty response")
        if "<think>" in content or "</think>" in content:
            raise RuntimeError("Target public answer leaked a private reasoning marker")
        return content

    async def _generate(self, messages, request_overrides: dict[str, Any] | None = None) -> ServedModelResponse:
        if request_overrides is None:
            response = await self._client.generate(messages)
        else:
            response = await self._client.generate(messages, request_overrides=request_overrides)
        return ServedModelResponse(content=self._public_answer(response.content), metrics=response.metrics)

    async def generate(self, messages: list[dict[str, str]], **_ignored: Any) -> str:
        return (await self._generate(messages)).content

    async def generate_with_metadata(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        generation_params: dict[str, Any] | None = None,
    ) -> ChatCompletion:
        request_parameters: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
        for key, value in (("top_p", top_p), ("top_k", top_k), ("seed", seed)):
            if value is not None:
                request_parameters[key] = value
        if generation_params:
            request_parameters["generation_params"] = dict(generation_params)
        response = await self._generate(
            messages,
            request_overrides={
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "generation_params": dict(generation_params or {}),
            },
        )
        metrics = response.metrics
        answer_tokens = int(metrics.get("answer_completion_tokens", 0) or 0)
        thinking_tokens = int(metrics.get("thinking_completion_tokens", 0) or 0)
        finish_reason = str(metrics.get("answer_finish_reason") or "") or None
        return ChatCompletion(
            text=response.content.strip(),
            finish_reason=None if finish_reason == "unknown" else finish_reason,
            usage={
                "completion_tokens": answer_tokens + thinking_tokens,
                "answer_tokens": answer_tokens,
                "reasoning_tokens": thinking_tokens,
            },
            request_parameters=request_parameters,
        )

    async def generate_batch(
        self, messages_batch: list[list[dict[str, str]]], concurrency: int = 32, **_ignored: Any
    ) -> list[str]:
        semaphore = asyncio.Semaphore(max(1, concurrency))

        async def one(messages):
            async with semaphore:
                return await self.generate(messages)

        return await asyncio.gather(*(one(messages) for messages in messages_batch))

    async def close(self) -> None:
        await self._client.close()
