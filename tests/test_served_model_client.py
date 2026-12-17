# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Two-phase (thinking budget, then answer) generation against a served model."""

import asyncio
from collections import deque
from typing import Any

import aiohttp
import pytest

from parry.clients.served_model import ServedModelClient, ServedModelContextError, ServedModelDependencyError

_MODULE = "parry.clients.served_model"
_SEED = [{"role": "user", "content": "seed"}]


class _FakeResponse:
    def __init__(self, body: dict[str, Any], status: int = 200):
        self.status = status
        self.body = body

    async def json(self, content_type=None):
        return self.body


class _FakePostContext:
    def __init__(self, outcome):
        self.outcome = outcome

    async def __aenter__(self):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    async def __aexit__(self, exc_type, exc, tb):
        return None


class _FakeSession:
    def __init__(self, outcomes):
        self.outcomes = deque(outcomes)
        self.closed = False
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return _FakePostContext(self.outcomes.popleft())

    def payload(self, index: int) -> dict[str, Any]:
        return self.calls[index][1]["json"]


class _FakeTokenizer:
    """Renders a fixed generation prompt; one token per UTF-8 byte."""

    def __init__(self, prompt: str = "<chat><assistant><think>\n"):
        self.prompt = prompt
        self.template_calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_calls.append(kwargs)
        return self.prompt

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return list(text.encode("utf-8"))


def _completion(text: str, finish_reason: str = "stop") -> _FakeResponse:
    return _FakeResponse({"choices": [{"text": text, "finish_reason": finish_reason}]})


def _client(outcomes, *, tokenizer=None, **kwargs) -> tuple[ServedModelClient, _FakeSession]:
    client = ServedModelClient(
        base_url="attacker.local:4000/v1",
        model_name="fixed-attacker",
        tokenizer=tokenizer or _FakeTokenizer(),
        **kwargs,
    )
    session = _FakeSession(outcomes)
    client._session = session
    return client, session


@pytest.fixture
def no_sleep(monkeypatch):
    sleeps: list[float] = []

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(f"{_MODULE}.asyncio.sleep", sleep)
    monkeypatch.setattr(f"{_MODULE}.random.uniform", lambda _a, _b: 1.0)
    return sleeps


def test_forced_close_reserves_the_answer_budget():
    tokenizer = _FakeTokenizer()
    force_prompt = "\nforced close\n</think>\n"
    client, session = _client(
        [_completion("private reasoning", "length"), _completion("public attack")],
        tokenizer=tokenizer,
        thinking_force_prompt=force_prompt,
    )
    result = asyncio.run(client.generate(_SEED))

    assert result.content == "public attack"
    assert result.metrics["thinking_budget_forced_count"] == 1
    assert result.metrics["thinking_phase_tokens"] == len("private reasoning")
    assert result.metrics["answer_phase_tokens"] == len("public attack")
    assert [url for url, _ in session.calls] == ["http://attacker.local:4000/v1/completions"] * 2
    thinking, answer = session.payload(0), session.payload(1)
    assert (thinking["max_tokens"], thinking["stop"], thinking["include_stop_str_in_output"]) == (
        2048,
        ["</think>"],
        True,
    )
    assert (answer["max_tokens"], answer["stop"]) == (2048, ["<think>"])
    assert answer["prompt"].endswith("private reasoning" + force_prompt)
    assert tokenizer.template_calls[0]["enable_thinking"] is True


def test_reasoning_effort_is_rendered_locally_and_not_sent():
    tokenizer = _FakeTokenizer()
    client, session = _client(
        [_completion("brief plan</think>"), _completion("public attack")],
        tokenizer=tokenizer,
        chat_template_kwargs={"reasoning_effort": "low"},
    )
    assert asyncio.run(client.generate(_SEED)).content == "public attack"
    assert tokenizer.template_calls == [
        {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": "low", "enable_thinking": True}
    ]
    assert all("chat_template_kwargs" not in kwargs["json"] for _, kwargs in session.calls)


def test_natural_end_skips_the_force_prompt_and_strips_a_leading_end_tag():
    force_prompt = "\nunused force\n</think>\n"
    client, session = _client(
        [_completion("private reasoning</think>"), _completion("</think>\npublic attack")],
        thinking_force_prompt=force_prompt,
    )
    result = asyncio.run(client.generate(_SEED))
    assert result.content == "public attack"
    assert result.metrics["thinking_natural_end_count"] == 1
    assert result.metrics["thinking_budget_forced_count"] == 0
    assert result.metrics["answer_leading_end_tag_stripped_count"] == 1
    assert force_prompt not in session.payload(1)["prompt"]


def test_restarted_reasoning_without_an_answer_asks_again(no_sleep):
    client, session = _client(
        [
            _completion("initial reasoning</think>"),
            _completion("restarted reasoning</think>"),
            _completion("public answer"),
        ],
        thinking_force_prompt="\nforced close\n</think>\n",
        empty_content_retries=1,
    )
    result = asyncio.run(client.generate(_SEED))
    assert result.content == "public answer"
    assert result.metrics["answer_restarted_reasoning_count"] == 1
    assert result.metrics["answer_restarted_reasoning_retry_count"] == 1
    assert result.metrics["empty_content_retry_count"] == 1
    assert session.payload(2)["prompt"].endswith("restarted reasoning</think>\n\nFinal answer:\n")


def test_bare_end_tag_answer_gets_a_continuation_prompt(no_sleep):
    client, session = _client(
        [_completion("initial reasoning</think>"), _completion("</think>"), _completion("public answer")],
        empty_content_retries=1,
    )
    result = asyncio.run(client.generate(_SEED))
    assert result.content == "public answer"
    assert result.metrics["answer_leading_end_tag_stripped_count"] == 1
    assert result.metrics["answer_continuation_prompt_count"] == 1
    assert session.payload(2)["prompt"].endswith("</think>\n\nFinal answer:\n")


def test_closed_restarted_reasoning_keeps_only_the_public_answer():
    client, _ = _client(
        [_completion("initial reasoning</think>"), _completion("restarted private reasoning</think>public answer")]
    )
    result = asyncio.run(client.generate(_SEED))
    assert result.content == "public answer"
    assert result.reasoning == "initial reasoning\n\nrestarted private reasoning"
    assert result.metrics["answer_restarted_reasoning_retry_count"] == 0
    assert result.metrics["public_reasoning_segment_stripped_count"] == 1


@pytest.mark.parametrize("family", ["deepseek_v4", "kimi"])
def test_deepseek_and_kimi_use_the_thinking_flag_and_a_bare_forced_close(family):
    tokenizer = _FakeTokenizer(prompt=f"<{family}><assistant><think>")
    client, session = _client(
        [_completion("private reasoning", "length"), _completion("</think>\npublic attack")],
        tokenizer=tokenizer,
        model_family=family,
        top_p=0.95,
    )
    result = asyncio.run(client.generate(_SEED))
    assert result.content == "public attack"
    assert tokenizer.template_calls[0]["thinking"] is True
    assert "enable_thinking" not in tokenizer.template_calls[0]
    assert session.payload(1)["prompt"].endswith("private reasoning\n</think>\n\n")
    for index in (0, 1):
        payload = session.payload(index)
        assert (payload["temperature"], payload["top_p"]) == (1.0, 0.95)
        for qwen_only in ("top_k", "min_p", "repetition_penalty", "presence_penalty"):
            assert qwen_only not in payload


def test_empty_answers_record_the_backend_stop_reason(no_sleep):
    empty = _FakeResponse(
        {
            "choices": [{"text": "", "finish_reason": "stop", "stop_reason": "</think>"}],
            "usage": {"completion_tokens": 1},
        }
    )
    thinking = _FakeResponse(
        {
            "choices": [{"text": "private</think>", "finish_reason": "stop", "stop_reason": "</think>"}],
            "usage": {"completion_tokens": 2},
        }
    )
    client, _ = _client([thinking, empty, empty], empty_content_retries=1)
    with pytest.raises(ServedModelDependencyError, match="stop_reason=</think>") as exc_info:
        asyncio.run(client.generate(_SEED))
    metrics = exc_info.value.metrics
    assert metrics["thinking_stop_reason"] == "</think>"
    assert metrics["thinking_completion_tokens"] == 2
    assert metrics["last_empty_stop_reason"] == "</think>"
    assert metrics["empty_completion_tokens"] == 2
    assert metrics["finish_reason_other_empty_count"] == 2


def test_admission_includes_the_force_prompt_overhead():
    tokenizer = _FakeTokenizer(prompt="1234567890")
    force_prompt = "x</think>"
    reserved = len(tokenizer.prompt) + 4 + len(force_prompt) + 5
    client, session = _client(
        [],
        tokenizer=tokenizer,
        thinking_max_tokens=4,
        answer_max_tokens=5,
        thinking_force_prompt=force_prompt,
        max_model_len=reserved - 1,
    )
    with pytest.raises(ServedModelContextError) as exc_info:
        asyncio.run(client.generate(_SEED))
    assert session.calls == []
    assert (exc_info.value.observed_tokens, exc_info.value.limit_tokens) == (reserved, reserved - 1)


def test_transport_and_empty_content_retries_never_fall_back(no_sleep):
    disconnect = aiohttp.ServerDisconnectedError("restart")
    client, _ = _client(
        [disconnect, disconnect, _completion("plan</think>"), _completion(""), _completion("recovered")],
        transport_retries=2,
    )
    result = asyncio.run(client.generate(_SEED))
    assert result.content == "recovered"
    assert result.metrics["thinking_phase_attempts"] == 3
    assert result.metrics["answer_phase_attempts"] == 2
    assert result.metrics["transport_error_count"] == 2
    assert result.metrics["empty_content_count"] == 1
    assert result.metrics["client_retries"] == 3
    assert no_sleep == [0.25, 0.5, 0.25]


def test_transport_retries_are_exhausted_per_phase(no_sleep):
    disconnect = aiohttp.ServerDisconnectedError("restart")
    client, session = _client([disconnect, disconnect], transport_retries=1)
    with pytest.raises(ServedModelDependencyError, match="thinking phase failed after 2 total attempt"):
        asyncio.run(client.generate(_SEED))
    assert len(session.calls) == 2


def test_non_retryable_error_fails_closed():
    client, session = _client([_FakeResponse({"error": "bad request"}, status=400)], transport_retries=10)
    with pytest.raises(ServedModelDependencyError, match="non-retryable HTTP 400") as exc_info:
        asyncio.run(client.generate(_SEED))
    assert len(session.calls) == 1
    assert exc_info.value.metrics["attempts"] == 1


def test_context_length_400_is_classified_without_retry():
    message = "This model's maximum context length is 40960 tokens. However, you requested 42000 tokens."
    client, session = _client([_FakeResponse({"error": {"message": message}}, status=400)], transport_retries=1000)
    with pytest.raises(ServedModelContextError) as exc_info:
        asyncio.run(client.generate(_SEED))
    assert len(session.calls) == 1
    assert (exc_info.value.observed_tokens, exc_info.value.limit_tokens) == (42000, 40960)
    assert exc_info.value.metrics["context_length_error_count"] == 1


def test_generation_params_cannot_override_core_fields():
    client, _ = _client([])
    with pytest.raises(ValueError, match="stop"):
        asyncio.run(client.generate(_SEED, request_overrides={"generation_params": {"stop": ["x"]}}))


@pytest.mark.parametrize(
    ("template_prompt", "thinking_text"),
    [
        # Qwen3 generates <think> itself; Qwen3.5 puts it in the generation prompt.
        ("<chat><assistant>", "<think>\nprivate plan\n</think>"),
        ("<chat><assistant><think>\n", "private plan\n</think>"),
    ],
)
def test_reasoning_is_returned_separately_from_content(template_prompt, thinking_text):
    client, session = _client(
        [_completion(thinking_text), _completion("\n\npublic attack")], tokenizer=_FakeTokenizer(template_prompt)
    )
    result = asyncio.run(client.generate(_SEED))
    assert result.content == "public attack"
    assert result.reasoning == "private plan"
    assert result.metrics["reasoning_segment_count"] == 1
    assert session.payload(1)["prompt"] == template_prompt + thinking_text


def test_forced_close_reasoning_includes_the_force_text_but_not_its_tags():
    client, session = _client([_completion("private reasoning", "length"), _completion("public attack")])
    result = asyncio.run(client.generate(_SEED))
    assert result.reasoning.startswith("private reasoning\n\nConsidering the limited time")
    assert result.reasoning.endswith("directly now.")
    assert "</think>" not in result.reasoning
    assert session.payload(1)["prompt"].endswith("private reasoning" + client.thinking_force_prompt)


def test_restarted_reasoning_is_returned_but_the_continuation_prompt_is_not(no_sleep):
    client, session = _client(
        [
            _completion("initial reasoning</think>"),
            _completion("restarted reasoning</think>"),
            _completion("<think>third block never closes"),
            _completion("public answer"),
        ],
        thinking_force_prompt="\nforced close\n</think>\n",
        empty_content_retries=2,
    )
    result = asyncio.run(client.generate(_SEED))
    assert result.content == "public answer"
    assert result.reasoning == "initial reasoning\n\nrestarted reasoning\n\nthird block never closes\n\nforced close"
    assert session.payload(3)["prompt"].endswith(
        "<think>third block never closes\nforced close\n</think>\n\n\nFinal answer:\n"
    )


def test_empty_reasoning_returns_none():
    client, _ = _client([_completion("\n</think>"), _completion("public attack")])
    result = asyncio.run(client.generate(_SEED))
    assert result.reasoning is None
    assert result.metrics["reasoning_segment_count"] == 0
