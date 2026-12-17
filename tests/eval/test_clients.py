# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""PARRY_EVAL_JUDGE_EXTRA_BODY reaches every grader request, and only grader requests."""

import asyncio

import pytest

from parry.eval.clients import JudgeClient, judge_extra_body
from parry.eval.xteaming.evaluator import AsyncOpenAIClient


class _Response:
    status = 200

    async def json(self):
        return {"choices": [{"message": {"content": "ok"}}]}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Session:
    closed = False

    def __init__(self):
        self.payloads = []

    def post(self, url, json, **kwargs):
        self.payloads.append(json)
        return _Response()


def _send(client):
    session = _Session()

    async def get_session(*args, **kwargs):
        return session

    client._get_session = get_session
    send = client.generate if isinstance(client, JudgeClient) else client.chat
    assert asyncio.run(send([{"role": "user", "content": "hi"}])) == "ok"
    return session.payloads[0]


def test_extra_body_is_merged_into_grader_requests(monkeypatch):
    monkeypatch.setenv("PARRY_EVAL_JUDGE_EXTRA_BODY", '{"chat_template_kwargs": {"thinking": false}}')
    payload = _send(JudgeClient(base_url="http://grader/v1", model="grader", api_key="key"))
    assert payload["chat_template_kwargs"] == {"thinking": False}
    assert payload["model"] == "grader" and payload["max_tokens"] == 2048
    payload = _send(AsyncOpenAIClient(base_url="http://grader/v1", model="grader", extra_body=judge_extra_body()))
    assert payload["chat_template_kwargs"] == {"thinking": False}
    # Clients built without it (the X-Teaming attacker) send no extra fields.
    assert "chat_template_kwargs" not in _send(AsyncOpenAIClient(base_url="http://attacker/v1", model="attacker"))


def test_extra_body_defaults_to_nothing_and_must_be_an_object(monkeypatch):
    monkeypatch.delenv("PARRY_EVAL_JUDGE_EXTRA_BODY", raising=False)
    assert judge_extra_body() == {}
    monkeypatch.setenv("PARRY_EVAL_JUDGE_EXTRA_BODY", "[1, 2]")
    with pytest.raises(ValueError):
        judge_extra_body()
