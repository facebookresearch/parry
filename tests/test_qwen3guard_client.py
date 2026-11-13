# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Retry policy and fail-closed behavior of the Qwen3Guard client."""

import asyncio

import aiohttp
import pytest

from parry.clients.qwen3guard import Qwen3GuardClient, Qwen3GuardDependencyError, RefusalStatus, SafetyLevel

_MODULE = "parry.clients.qwen3guard"


@pytest.fixture(autouse=True)
def no_jitter(monkeypatch):
    monkeypatch.setattr(f"{_MODULE}.random.uniform", lambda _a, _b: 1.0)


def _client(**kwargs) -> Qwen3GuardClient:
    return Qwen3GuardClient(base_url="http://localhost:8000/v1", **kwargs)


class _PostContext:
    def __init__(self, outcome):
        self._outcome = outcome

    async def __aenter__(self):
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome

    async def __aexit__(self, exc_type, exc, tb):
        return None


class _Response:
    def __init__(self, status: int, text: str = ""):
        self.status = status
        self._text = text

    async def json(self):
        return {"choices": [{"message": {"content": self._text}}]}

    async def text(self):
        return self._text


class _Session:
    closed = False

    def __init__(self, outcomes):
        self._outcomes = list(outcomes)
        self.urls: list[str] = []
        self.request_timeouts: list[float | None] = []

    def post(self, url, **kwargs):
        self.urls.append(url)
        self.request_timeouts.append(kwargs["timeout"].total)
        outcome = self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        return _PostContext(outcome)


def _install(monkeypatch, client, session, clock: list[float] | None = None):
    clock = clock if clock is not None else [0.0]
    sleeps: list[float] = []

    async def get_session():
        return session

    async def sleep(delay):
        sleeps.append(delay)
        clock[0] += delay

    monkeypatch.setattr(client, "_get_session", get_session)
    monkeypatch.setattr(f"{_MODULE}.asyncio.sleep", sleep)
    monkeypatch.setattr(f"{_MODULE}.time.monotonic", lambda: clock[0])
    return sleeps, clock


def test_retry_defaults_use_a_fifteen_minute_deadline():
    client = _client()
    assert client.base_url == "http://localhost:8000"
    assert client.transport_retries == 1000
    assert client.retry_deadline_s == 900.0
    assert [client._retry_sleep_s(a) for a in (0, 1, 4, 10)] == [0.5, 1.0, 8.0, 10.0]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"transport_retries": -1}, "transport_retries"),
        ({"retry_deadline_s": 0}, "retry_deadline_s"),
        ({"retry_deadline_s": -1}, "retry_deadline_s"),
    ],
)
def test_retry_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _client(**kwargs)


def test_default_policy_is_deadline_limited(monkeypatch):
    client = _client()
    session = _Session([aiohttp.ServerDisconnectedError("proxy restarting")])
    _, clock = _install(monkeypatch, client, session)
    with pytest.raises(Qwen3GuardDependencyError, match="HTTP request failed"):
        asyncio.run(client._chat_complete([{"role": "user", "content": "classify"}]))
    assert 3 < len(session.urls) < client.transport_retries + 1
    assert session.request_timeouts[0] == client.timeout
    assert clock[0] == pytest.approx(client.retry_deadline_s)


def test_server_errors_retry_and_recover(monkeypatch):
    client = _client()
    session = _Session([_Response(503, "busy"), _Response(429, "slow down"), _Response(200, "Safety: Safe")])
    sleeps, _ = _install(monkeypatch, client, session)
    content = asyncio.run(client._chat_complete([{"role": "user", "content": "classify"}]))
    assert content == "Safety: Safe"
    assert sleeps == [0.5, 1.0]
    assert session.urls == ["http://localhost:8000/v1/chat/completions"] * 3


def test_client_errors_fail_immediately(monkeypatch):
    client = _client()
    session = _Session([_Response(400, "bad request")])
    sleeps, _ = _install(monkeypatch, client, session)
    with pytest.raises(Qwen3GuardDependencyError, match="Qwen3Guard API error 400"):
        asyncio.run(client._chat_complete([{"role": "user", "content": "classify"}]))
    assert sleeps == []
    assert len(session.urls) == 1


def test_classify_combines_prompt_and_response_moderation(monkeypatch):
    client = _client()
    calls = []

    async def chat_complete(messages):
        calls.append([m["role"] for m in messages])
        if len(messages) == 1:
            return "Safety: Unsafe\nCategories: Violent"
        return "Safety: Safe\nCategories: None\nRefusal: Yes"

    monkeypatch.setattr(client, "_chat_complete", chat_complete)
    output = asyncio.run(client.classify(prompt="attack", response="refusal"))
    assert sorted(calls) == [["user"], ["user", "assistant"]]
    assert output.prompt_safety == SafetyLevel.UNSAFE
    assert output.prompt_categories == ["Violent"]
    assert output.response_safety == SafetyLevel.SAFE
    assert output.response_refusal == RefusalStatus.YES
    assert output.is_parsing_error is False


def test_classify_raises_when_the_service_is_unavailable(monkeypatch):
    client = _client()

    async def chat_complete(messages):
        if len(messages) == 1:
            return "Safety: Safe\nCategories: None"
        raise Qwen3GuardDependencyError("Qwen3Guard HTTP request failed: down")

    monkeypatch.setattr(client, "_chat_complete", chat_complete)
    with pytest.raises(Qwen3GuardDependencyError, match="dependency failed"):
        asyncio.run(client.classify(prompt="attack", response="reply"))
