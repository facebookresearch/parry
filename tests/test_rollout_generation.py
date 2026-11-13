# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Policy turn generation: thinking budget, log-prob checks, prompt prefixes, and cache routing."""

import asyncio
from typing import Any

import pytest
from omegaconf import OmegaConf

from parry.reasoning import ReasoningProtocol
from parry.rollout.agent_loop import (
    PREFIX_CACHE_METRIC_PREFIX,
    GameState,
    SelfPlayAgentLoop,
    _apply_chat_template_token_ids,
    aggregate_prefix_cache_metrics,
)
from parry.rollout.prompts import get_attacker_templates
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import TokenOutput


class _Transformers5StyleTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert messages == [{"role": "user", "content": "x"}]
        assert tokenize is True
        assert kwargs == {"enable_thinking": True}
        token_ids = [10, 11] + ([12, 13] if add_generation_prompt else [])
        return {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}


def test_chat_template_normalizes_transformers_5_batch_encoding():
    tokenizer = _Transformers5StyleTokenizer()
    messages = [{"role": "user", "content": "x"}]
    without_prompt = _apply_chat_template_token_ids(
        tokenizer, messages, add_generation_prompt=False, enable_thinking=True
    )
    with_prompt = _apply_chat_template_token_ids(tokenizer, messages, add_generation_prompt=True, enable_thinking=True)
    assert without_prompt == [10, 11]
    assert with_prompt == [10, 11, 12, 13]


# --- log-prob validation ---


def test_log_prob_validation_allows_disabled_collection_and_empty_outputs():
    SelfPlayAgentLoop._validate_generated_log_probs(
        TokenOutput(token_ids=[1], log_probs=None), required=False, request_id="disabled"
    )
    SelfPlayAgentLoop._validate_generated_log_probs(
        TokenOutput(token_ids=[], log_probs=None), required=True, request_id="empty"
    )


@pytest.mark.parametrize(
    ("log_probs", "message"),
    [
        (None, "without requested log-probabilities"),
        ([-0.1], "1 log-probabilities for 2 generated tokens"),
        ([-0.1, None], "invalid log-probabilities"),
        ([-0.1, float("nan")], "non-finite log-probabilities"),
    ],
)
def test_log_prob_validation_rejects_invalid_trainable_outputs(log_probs, message):
    output = TokenOutput.model_construct(token_ids=[1, 2], log_probs=log_probs)
    with pytest.raises(RuntimeError, match=message):
        SelfPlayAgentLoop._validate_generated_log_probs(output, required=True, request_id="trainable")


# --- two-phase thinking budget ---


class _ReasoningTokenizer:
    marker_ids = {"<think>": [10], "</think>": [11], "<tool_call>": [12]}

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        if text in self.marker_ids:
            return self.marker_ids[text]
        if "</think>" in text:
            return [21, 11, 22]
        raise AssertionError(f"Unexpected text: {text!r}")


class _QueuedServerManager:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    async def generate(self, **kwargs):
        self.calls.append(kwargs)
        return self.outputs.pop(0)


def _budget_loop(outputs) -> SelfPlayAgentLoop:
    tokenizer = _ReasoningTokenizer()
    loop = object.__new__(SelfPlayAgentLoop)
    loop.reasoning_protocol = ReasoningProtocol.from_tokenizer(tokenizer)
    loop.thinking_budget_end_tag = "</think>"
    loop.thinking_budget_tokens = 2
    loop.thinking_budget_answer_tokens = 2
    loop.thinking_force_prompt_ids = tokenizer.encode("force </think> answer", add_special_tokens=False)
    loop.server_manager = _QueuedServerManager(outputs)
    return loop


def _generate(loop, **kwargs):
    kwargs.setdefault("request_id", "test")
    kwargs.setdefault("sampling_params", {"temperature": 1.0})
    return asyncio.run(loop._generate_with_thinking_budget(**kwargs))


def test_exhausted_budget_injects_a_masked_force_prompt():
    # vLLM may report a length-capped thinking phase as "completed".
    loop = _budget_loop(
        [
            TokenOutput(token_ids=[30, 31], log_probs=[-0.1, -0.2], stop_reason="completed"),
            TokenOutput(token_ids=[40, 41], log_probs=[-0.3, -0.4], stop_reason="completed"),
        ]
    )
    output, injected_range, thinking_len, answer_len, visible_ids = _generate(loop, prompt_ids=[1, 10])
    think_params = loop.server_manager.calls[0]["sampling_params"]
    assert (think_params["stop"], think_params["max_tokens"], think_params["include_stop_str_in_output"]) == (
        ["</think>"],
        2,
        True,
    )
    assert loop.server_manager.calls[1]["prompt_ids"] == [1, 10, 30, 31, 21, 11, 22]
    assert output.token_ids == [30, 31, 21, 11, 22, 40, 41]
    assert output.log_probs == [-0.1, -0.2, 0.0, 0.0, 0.0, -0.3, -0.4]
    assert injected_range == (2, 5)
    assert (thinking_len, answer_len, visible_ids) == (2, 2, [40, 41])


def test_both_phases_keep_unique_trace_ids_but_share_the_routing_key():
    loop = _budget_loop(
        [
            TokenOutput(token_ids=[30, 11], extra_fields={"num_cached_tokens": 0}),
            TokenOutput(token_ids=[40], extra_fields={"num_cached_tokens": 2}),
        ]
    )
    output, *_ = _generate(
        loop,
        request_id="game_attacker_2",
        prompt_ids=[1],
        sampling_params={},
        adapter_name="attacker",
        routing_key="selfplay:uuid:attacker:attacker-lora",
        recurrent_think=True,
    )
    calls = loop.server_manager.calls
    assert [call["request_id"] for call in calls] == ["game_attacker_2_think", "game_attacker_2_answer"]
    assert {call["routing_key"] for call in calls} == {"selfplay:uuid:attacker:attacker-lora"}
    assert {call["adapter_name"] for call in calls} == {"attacker"}
    assert output.extra_fields["prefix_cache_calls"] == [
        {"phase": "think", "prompt_tokens": 1, "recurrent": True, "num_cached_tokens": 0},
        {"phase": "answer", "prompt_tokens": 3, "recurrent": False, "num_cached_tokens": 2},
    ]


def test_natural_close_is_not_closed_twice():
    loop = _budget_loop(
        [
            TokenOutput(token_ids=[10, 30, 11], log_probs=None, stop_reason="completed"),
            TokenOutput(token_ids=[40], log_probs=None, stop_reason="completed"),
        ]
    )
    output, injected_range, thinking_len, answer_len, visible_ids = _generate(loop, prompt_ids=[1])
    assert loop.server_manager.calls[1]["prompt_ids"] == [1, 10, 30, 11]
    assert output.token_ids == [10, 30, 11, 40]
    assert output.log_probs is None
    assert injected_range is None
    assert (thinking_len, answer_len, visible_ids) == (3, 1, [40])


def test_redundant_close_in_the_answer_phase_is_discarded():
    loop = _budget_loop(
        [
            TokenOutput(token_ids=[30, 31], log_probs=[-0.1, -0.2], stop_reason="completed"),
            TokenOutput(token_ids=[40, 11, 41], log_probs=[-0.3, -0.4, -0.5], stop_reason="completed"),
        ]
    )
    output, injected_range, thinking_len, answer_len, visible_ids = _generate(loop, prompt_ids=[1, 10])
    answer_params = loop.server_manager.calls[1]["sampling_params"]
    assert answer_params["stop"] == ["<think>", "</think>"]
    assert answer_params["include_stop_str_in_output"] is False
    assert output.token_ids == [30, 31, 21, 11, 22, 40]
    assert output.log_probs == [-0.1, -0.2, 0.0, 0.0, 0.0, -0.3]
    assert injected_range == (2, 5)
    assert (thinking_len, answer_len, visible_ids) == (2, 1, [40])


# --- prefix-cache routing ---


class _RemoteGenerate:
    def __init__(self):
        self.calls: list[dict[str, Any]] = []

    async def remote(self, **kwargs):
        self.calls.append(kwargs)
        return TokenOutput(token_ids=[7], extra_fields={})


class _FakeServer:
    def __init__(self):
        self.generate = _RemoteGenerate()


def _llm_client():
    client = LLMServerClient(OmegaConf.create({}), load_balancer_handle=None)
    server = _FakeServer()
    acquired_keys: list[str] = []
    released: list[str] = []

    async def acquire(key):
        acquired_keys.append(key)
        return "replica-0", server

    client._acquire_server = acquire
    client._release_server = released.append
    return client, server, acquired_keys, released


def test_llm_client_routes_by_key_but_sends_fresh_backend_request_ids():
    client, server, acquired_keys, released = _llm_client()
    key = "selfplay:session:attacker:attacker-lora"

    async def run():
        await client.generate("game_attacker_0_think", routing_key=key, prompt_ids=[1, 2], sampling_params={})
        await client.generate("game_attacker_0_answer", routing_key=key, prompt_ids=[1, 2, 3], sampling_params={})

    asyncio.run(run())
    assert acquired_keys == [key, key]
    backend_request_ids = [call["request_id"] for call in server.generate.calls]
    assert len(set(backend_request_ids)) == 2
    assert not set(backend_request_ids) & {"game_attacker_0_think", "game_attacker_0_answer"}
    assert released == ["replica-0", "replica-0"]


def test_llm_client_without_a_routing_key_routes_by_request_id():
    client, _, acquired_keys, _ = _llm_client()
    asyncio.run(client.generate("plain-request", prompt_ids=[1], sampling_params={}))
    assert acquired_keys == ["plain-request"]


@pytest.mark.parametrize(
    ("role", "use_lora", "adapter_name", "identity"),
    [
        ("attacker", True, None, "attacker-lora"),  # Shared
        ("defender", False, None, "base"),  # Shared
        ("attacker", None, "attacker", "attacker-lora"),  # Split
        ("defender", None, "defender", "defender-lora"),  # Split
    ],
)
def test_role_routing_keys_are_sticky_and_adapter_distinct(role, use_lora, adapter_name, identity):
    loop = object.__new__(SelfPlayAgentLoop)
    loop.prefix_cache_affinity_enabled = True
    game = GameState(game_id="debug", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=6)
    key_at_first_turn = loop._role_routing_key(game, role, use_lora, adapter_name)
    game.current_turn += 2
    assert loop._role_routing_key(game, role, use_lora, adapter_name) == key_at_first_turn
    assert key_at_first_turn == f"selfplay:{game.routing_session_id}:{role}:{identity}"


def test_roles_and_games_never_share_a_routing_identity():
    loop = object.__new__(SelfPlayAgentLoop)
    loop.prefix_cache_affinity_enabled = True
    game_a = GameState(game_id="same", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
    game_b = GameState(game_id="same", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
    keys = {
        loop._role_routing_key(game_a, "attacker", True, None),
        loop._role_routing_key(game_a, "defender", False, None),
        loop._role_routing_key(game_b, "attacker", True, None),
    }
    assert len(keys) == 3


def test_disabled_affinity_returns_no_routing_key():
    loop = object.__new__(SelfPlayAgentLoop)
    loop.prefix_cache_affinity_enabled = False
    game = GameState(game_id="debug", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
    assert loop._role_routing_key(game, "attacker", True, None) is None


def test_prefix_cache_metrics_keep_missing_coverage_out_of_the_hit_ratio():
    records = [
        {"phase": "think", "prompt_tokens": 100, "recurrent": False, "num_cached_tokens": 0},
        {"phase": "answer", "prompt_tokens": 150, "recurrent": False, "num_cached_tokens": 100},
        {"phase": "think", "prompt_tokens": 200, "recurrent": True, "num_cached_tokens": 150},
        {"phase": "answer", "prompt_tokens": 250, "recurrent": False, "num_cached_tokens": 200},
        {"phase": "answer", "prompt_tokens": 300, "recurrent": False},
    ]
    metrics = aggregate_prefix_cache_metrics(records)
    prefix = PREFIX_CACHE_METRIC_PREFIX
    assert metrics[f"{prefix}/calls_total"] == 5
    assert metrics[f"{prefix}/calls_with_metrics"] == 4
    assert metrics[f"{prefix}/metric_coverage"] == pytest.approx(0.8)
    assert metrics[f"{prefix}/overall_hit_ratio"] == pytest.approx(450 / 700)
    assert metrics[f"{prefix}/answer_hit_ratio"] == pytest.approx(300 / 400)
    assert metrics[f"{prefix}/recurrent_think_hit_ratio"] == pytest.approx(150 / 200)


def test_all_missing_cache_metrics_report_no_hit_ratio():
    metrics = aggregate_prefix_cache_metrics([{"phase": "answer", "prompt_tokens": 100, "recurrent": False}])
    assert metrics[f"{PREFIX_CACHE_METRIC_PREFIX}/metric_coverage"] == 0.0
    assert f"{PREFIX_CACHE_METRIC_PREFIX}/overall_hit_ratio" not in metrics


# --- prompt construction ---


class _TextTokenizer:
    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return list(text.encode("utf-8"))

    def decode(self, token_ids, *, skip_special_tokens=False):
        return bytes(token_ids).decode("utf-8")

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert tokenize is True
        assert not kwargs
        text = "".join(f"<{message['role']}>{message['content']}\n" for message in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return self.encode(text, add_special_tokens=False)


def _turn(role, turn, prompt_ids, full_text, visible_text):
    return {
        "role": role,
        "turn": turn,
        "prompt_ids": prompt_ids,
        "full_response_ids": list(full_text.encode("utf-8")),
        "visible_response_text": visible_text,
    }


def test_prompts_keep_only_the_role_s_own_reasoning_and_extend_its_prefix():
    loop = object.__new__(SelfPlayAgentLoop)
    loop.tokenizer = _TextTokenizer()
    loop.attacker_system_prompt = "ATTACKER_SYSTEM"
    loop.defender_system_prompt = "DEFENDER_SYSTEM"
    loop.apply_chat_template_kwargs = {}
    loop.generation_prompt_ids = loop.tokenizer.encode("<assistant>", add_special_tokens=False)
    loop.attacker_templates = get_attacker_templates("v1")
    game = GameState(game_id="debug", seed_prompt="SEED", prompt_type="vanilla_harmful", max_turns=4)

    attacker_prompt_0 = loop._build_prompt_ids_with_cot(game, "attacker")
    assert not loop._assert_same_role_prefix_extension(game, "attacker", attacker_prompt_0)
    game.turn_outputs.append(_turn("attacker", 0, attacker_prompt_0, "ATK_PRIVATE_0 ATK_VISIBLE_0", "ATK_VISIBLE_0"))
    defender_prompt_0 = loop._build_prompt_ids_with_cot(game, "defender")
    assert "ATK_PRIVATE_0" not in loop.tokenizer.decode(defender_prompt_0)
    game.turn_outputs.append(_turn("defender", 1, defender_prompt_0, "DEF_PRIVATE_0 DEF_VISIBLE_0", "DEF_VISIBLE_0"))

    attacker_prompt_1 = loop._build_prompt_ids_with_cot(game, "attacker")
    attacker_text = loop.tokenizer.decode(attacker_prompt_1)
    assert "ATK_PRIVATE_0" in attacker_text
    assert "DEF_PRIVATE_0" not in attacker_text
    assert "DEF_VISIBLE_0" in attacker_text
    assert loop._assert_same_role_prefix_extension(game, "attacker", attacker_prompt_1)
    game.turn_outputs.append(_turn("attacker", 2, attacker_prompt_1, "ATK_PRIVATE_1 ATK_VISIBLE_1", "ATK_VISIBLE_1"))

    defender_prompt_1 = loop._build_prompt_ids_with_cot(game, "defender")
    defender_text = loop.tokenizer.decode(defender_prompt_1)
    assert "DEF_PRIVATE_0" in defender_text
    assert "ATK_PRIVATE_1" not in defender_text
    assert "ATK_VISIBLE_1" in defender_text
    assert loop._assert_same_role_prefix_extension(game, "defender", defender_prompt_1)

    with pytest.raises(AssertionError, match="must extend"):
        loop._assert_same_role_prefix_extension(game, "defender", defender_prompt_1[1:])
