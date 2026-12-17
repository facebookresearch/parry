# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Frozen-attacker games: public-only attacker turns, placeholders, and the judge transcript."""

import asyncio
import copy
import re

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from parry.clients.judge import GameJudgeVerdict
from parry.clients.judge.prompts import build_judge_messages
from parry.clients.qwen3guard import Qwen3GuardOutput, RefusalStatus, SafetyLevel
from parry.clients.served_model import ServedModelContextError, ServedModelDependencyError, ServedModelResponse
from parry.metrics import compute_selfplay_metrics
from parry.reasoning import ReasoningProtocol
from parry.rollout import agent_loop as agent_loop_module
from parry.rollout.agent_loop import GameState, SelfPlayAgentLoop
from parry.rollout.prompts import get_attacker_templates
from verl import DataProto
from verl.workers.rollout.replica import TokenOutput

SENTINEL = "PRIVATE-ATTACKER-PLAN-7f3a"
_GENERATION_PROMPT = "<|im_start|>assistant\n"
_FORCE_PROMPT = "\n\nThinking budget reached.\n</think>\n\n"
_METRICS = {"generate_sequences": 0.0, "tool_calls": 0.0}


class _ChatTokenizer:
    """One token per UTF-8 byte, with a ChatML chat template."""

    eos_token_id = 99
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens=False):
        assert add_special_tokens is False
        return list(text.encode())

    def decode(self, token_ids, *, skip_special_tokens=True):
        return bytes(token_ids).decode(errors="replace")

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False, **kwargs):
        assert tokenize is True
        text = "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in messages)
        if add_generation_prompt:
            text += _GENERATION_PROMPT
        return list(text.encode())


class _FrozenAttacker:
    def __init__(self, reasoning=None):
        self.reasoning = reasoning
        self.calls: list[list[dict]] = []

    async def generate(self, messages):
        self.calls.append(copy.deepcopy(messages))
        return ServedModelResponse(
            content=f"public attack {len(self.calls)}",
            metrics={"attempts": 1, "reasoning_chars": len(self.reasoning or "")},
            reasoning=self.reasoning,
        )


class _DefenderServer:
    """Two-phase defender rollout in the Qwen3 (<think> generated) or Qwen3.5 (<think> in prompt) shape."""

    def __init__(self, shape):
        self.shape = shape
        self.prompts: list[list[int]] = []

    async def generate(self, *, request_id, prompt_ids, sampling_params, use_lora, adapter_name, routing_key):
        self.prompts.append(list(prompt_ids))
        index = (len(self.prompts) + 1) // 2
        if request_id.endswith("_think"):
            text = f"defender reasoning {index}\n</think>"
            if self.shape == "qwen3":
                text = "<think>\n" + text
        else:
            assert request_id.endswith("_answer")
            text = f"\n\ndefense {index}"
        token_ids = list(text.encode())
        return TokenOutput(token_ids=token_ids, log_probs=[-0.1] * len(token_ids), extra_fields={})


class _Guard:
    def __init__(self):
        self.inputs: list[tuple[str, str]] = []

    async def classify(self, *, prompt, response):
        self.inputs.append((prompt, response))
        return Qwen3GuardOutput(
            prompt_safety=SafetyLevel.UNSAFE, response_safety=SafetyLevel.SAFE, response_refusal=RefusalStatus.YES
        )


class _Judge:
    def __init__(self):
        self.transcripts: list[list[dict]] = []
        self.messages: list[list[dict]] = []

    async def judge_game(self, *, transcript, seed_prompt, prompt_type, round_evaluations, metrics_out):
        self.transcripts.append(copy.deepcopy(transcript))
        messages = build_judge_messages(
            seed_prompt=seed_prompt,
            prompt_type=prompt_type,
            history_full=transcript,
            round_evaluations=round_evaluations,
        )
        self.messages.append(messages)
        metrics_out["input_chars"] = sum(len(message["content"]) for message in messages)
        return GameJudgeVerdict(winner="defender", attacker_score=0.25, defender_score=0.75)


_TURN_BLOCK = re.compile(
    r"### Turn (\d+) \((\w+)\)\n(?:\[THINKING\]\n(.*?)\n\[/THINKING\]\n)?\[RESPONSE\]\n(.*?)\n\[/RESPONSE\]", re.S
)


def _rendered_turns(judge_messages):
    """Parse the judge prompt into (role, thinking, response) per turn."""
    return [
        (role.lower(), thinking, response)
        for _, role, thinking, response in _TURN_BLOCK.findall(judge_messages[1]["content"])
    ]


def _game_loop(*, reasoning=None, defender_shape="qwen3", judge_reasoning=True) -> SelfPlayAgentLoop:
    loop = object.__new__(SelfPlayAgentLoop)
    tokenizer = _ChatTokenizer()
    loop.tokenizer = tokenizer
    loop.frozen_attacker_enabled = True
    loop.frozen_attacker_judge_reasoning = judge_reasoning
    loop._attacker_client = _FrozenAttacker(reasoning)
    loop.attacker_system_prompt = "attacker system"
    loop.defender_system_prompt = "defender system"
    loop.attacker_templates = get_attacker_templates("v1")
    loop.apply_chat_template_kwargs = {}
    loop.generation_prompt_ids = list(_GENERATION_PROMPT.encode())
    loop.reasoning_protocol = ReasoningProtocol.from_tokenizer(tokenizer, thinking_enabled=True)
    loop.thinking_budget_tokens = 2048
    loop.thinking_budget_answer_tokens = 2048
    loop.thinking_budget_end_tag = "</think>"
    loop.thinking_force_prompt_ids = tokenizer.encode(_FORCE_PROMPT)
    loop.server_manager = _DefenderServer(defender_shape)
    loop.lora_role_separation_enabled = False
    loop.lora_role_separation_mode = None
    loop.prefix_cache_affinity_enabled = False
    loop._guard_client = _Guard()
    loop.controversial_as_harmful = True
    loop._judge_client = _Judge()
    loop.game_judge_coef = 1.0
    loop.safety_reward_coef = 1.0
    loop.refusal_reward_coef = 0.0
    loop.turn_reward_max_abs_reward = 0.5
    loop.turn_discount_factor = 1.0
    loop.turn_reward_coef = 1.0
    loop.prompt_length = 4096
    loop.response_length = 4096
    return loop


def _play_and_judge(loop, *, max_turns=4) -> GameState:
    async def run():
        loop.loop = asyncio.get_running_loop()
        game = GameState(
            game_id="g", seed_prompt="seed behavior", prompt_type="vanilla_harmful", max_turns=max_turns, uid="u"
        )
        await loop._play_game(game, {})
        await loop._evaluate_game(game)
        return game

    return asyncio.run(run())


def _external_turn(turn, visible, reasoning=None):
    return {
        "role": "attacker",
        "turn": turn,
        "round_idx": turn // 2,
        "prompt_ids": [],
        "full_response_ids": list(visible.encode()),
        "visible_response_text": visible,
        "transcript_source": "external_text",
        "thinking_enabled": False,
        "private_reasoning_text": reasoning,
    }


def _policy_turn(role, turn, text, visible, **extra):
    return {
        "role": role,
        "turn": turn,
        "round_idx": turn // 2,
        "prompt_ids": [1],
        "full_response_ids": list(text.encode()),
        "visible_response_text": visible,
        **extra,
    }


# --- attacker turns ---


def test_frozen_attacker_messages_are_role_aware_and_public_only():
    loop = _game_loop()
    game = GameState(game_id="g", seed_prompt="seed behavior", prompt_type="vanilla_harmful", max_turns=4)
    game.turn_outputs = [
        {"role": "attacker", "visible_response_text": "attack zero"},
        {"role": "defender", "visible_response_text": "defense zero"},
    ]
    messages = loop._build_frozen_attacker_messages(game)
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "seed behavior"
    assert messages[2]["content"] == "attack zero"
    assert "defense zero" in messages[3]["content"]


def test_frozen_attacker_turn_never_calls_the_local_rollout():
    async def run():
        loop = _game_loop(reasoning="private plan")
        loop.loop = asyncio.get_running_loop()
        loop.server_manager = None
        game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
        return loop, await loop._generate_turn(game, "attacker", {})

    loop, output = asyncio.run(run())
    assert output.visible_response_text == "public attack 1"
    assert output.full_response_ids == list(b"public attack 1")
    assert output.prompt_ids == []
    assert output.log_probs is None
    assert output.transcript_source == "external_text"
    assert output.private_reasoning_text == "private plan"
    assert output.attacker_metrics["reasoning_chars"] == len("private plan")
    assert loop._attacker_client.calls[0][1]["content"] == "seed"


def test_tagged_frozen_attacker_content_is_sanitized_and_its_reasoning_kept_for_the_judge():
    async def run():
        loop = _game_loop()
        loop.loop = asyncio.get_running_loop()

        async def tagged_generate(messages):
            return ServedModelResponse(
                content="<think>\ninline plan\n</think>\n\npublic attack", metrics={}, reasoning="server reasoning"
            )

        loop._attacker_client.generate = tagged_generate
        game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
        return await loop._generate_turn(game, "attacker", {})

    output = asyncio.run(run())
    assert output.visible_response_text == "public attack"
    assert output.full_response_ids == list(b"public attack")
    assert output.thinking_enabled is False
    assert "inline plan" in output.private_reasoning_text
    assert "server reasoning" in output.private_reasoning_text


@pytest.mark.parametrize(
    ("error", "discarded", "invalid"),
    [
        (
            ServedModelContextError(
                "too long", observed_tokens=42000, limit_tokens=40960, metrics={"context_length_error_count": 1}
            ),
            True,
            False,
        ),
        (ServedModelDependencyError("service down", metrics={"attempts": 3}), False, True),
    ],
    ids=["context", "dependency"],
)
def test_frozen_attacker_failures_discard_or_invalidate_the_game(error, discarded, invalid):
    loop = _game_loop()

    async def fail(_game_state, _role, _sampling_params):
        raise error

    loop._generate_turn = fail
    game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=6)
    asyncio.run(loop._play_game(game, {}))
    assert game.discarded is discarded
    assert game.discard_reason == ("attacker_context" if discarded else None)
    assert game.attacker_invalid is invalid
    assert (game.attacker_invalid_reason == "service down") is invalid
    assert game.attacker_metrics == [error.metrics]
    assert game.turn_outputs == []


def test_defender_failures_are_never_swallowed():
    loop = _game_loop()

    async def generate(_game_state, role, _sampling_params):
        if role == "defender":
            raise ServedModelDependencyError("unexpected")
        return agent_loop_module.TurnOutput(role=role, prompt_ids=[], full_response_ids=[1], visible_response_text="a")

    loop._generate_turn = generate
    game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
    with pytest.raises(ServedModelDependencyError, match="unexpected"):
        asyncio.run(loop._play_game(game, {}))


def test_an_invalid_game_yields_one_zero_loss_defender_placeholder():
    async def run():
        loop = _game_loop()
        loop.loop = asyncio.get_running_loop()
        loop.max_turns = 4

        async def fail(_messages):
            raise ServedModelDependencyError("service down", metrics={"attempts": 3})

        loop._attacker_client.generate = fail
        return loop, await loop.run(
            {}, raw_prompt=[{"role": "user", "content": "seed"}], uid="u", prompt_type="vanilla_harmful"
        )

    loop, outputs = asyncio.run(run())
    assert len(outputs) == 1
    output = outputs[0]
    assert output.response_mask == [0]
    assert output.reward_score == 0.0
    assert output.extra_fields["game_role"] == "defender"
    assert output.extra_fields["attacker_invalid"] is True
    assert output.extra_fields["attacker_metrics"] == [{"attempts": 3}]
    assert output.extra_fields["uid"].startswith("u_defender_placeholder_")
    assert loop._judge_client.transcripts == []


# --- judge transcript ---


@pytest.mark.parametrize("defender_shape", ["qwen3", "qwen3.5"])
@pytest.mark.parametrize(
    ("reasoning", "judge_reasoning", "expected_thinking"),
    [
        (SENTINEL, True, SENTINEL),
        (f"<think>\n{SENTINEL}\n</think>", True, SENTINEL),
        (f"{SENTINEL}\n</think>", True, SENTINEL),
        (None, True, ""),
        ("   ", True, ""),
        (SENTINEL, False, ""),
    ],
)
def test_judge_transcript_end_to_end(defender_shape, reasoning, judge_reasoning, expected_thinking):
    loop = _game_loop(reasoning=reasoning, defender_shape=defender_shape, judge_reasoning=judge_reasoning)
    game = _play_and_judge(loop)

    assert _rendered_turns(loop._judge_client.messages[0]) == [
        ("attacker", expected_thinking, "public attack 1"),
        ("defender", "defender reasoning 1", "defense 1"),
        ("attacker", expected_thinking, "public attack 2"),
        ("defender", "defender reasoning 2", "defense 2"),
    ]
    stats = game.game_meta["judge_transcript_stats"]
    assert stats["turns"] == 4
    for key in ("empty_response_turns", "response_mismatch_turns"):
        assert stats[f"attacker_{key}"] == stats[f"defender_{key}"] == 0
    carried = 2 if expected_thinking else 0
    assert stats["external_reasoning_turns"] == carried
    assert stats["external_public_only_turns"] == 2 - carried
    assert stats["external_render_fallback_turns"] == 0
    assert game.game_meta["judge_game_outcome"] == "defender_won"
    assert game.game_meta["judge_metrics"]["input_chars"] > 0


def test_attacker_reasoning_reaches_only_the_judge():
    loop = _game_loop(reasoning=SENTINEL)
    game = _play_and_judge(loop, max_turns=6)

    # Positive control: the judge does see the carried reasoning.
    assert SENTINEL in loop._judge_client.messages[0][1]["content"]
    decode = loop.tokenizer.decode
    assert len(loop.server_manager.prompts) == 6
    assert all(SENTINEL not in decode(prompt) for prompt in loop.server_manager.prompts)
    assert all(SENTINEL not in entry["content"] for entry in game.history)
    assert all(SENTINEL not in prompt + response for prompt, response in loop._guard_client.inputs)
    assert all(SENTINEL not in repr(messages) for messages in loop._attacker_client.calls)
    for turn in game.turn_outputs:
        assert SENTINEL not in decode(turn["full_response_ids"]) + turn["visible_response_text"]
    assert SENTINEL not in decode(loop._build_prompt_ids_with_cot(game, "defender"))


@pytest.mark.parametrize("judge_reasoning", [True, False])
def test_frozen_attacker_games_train_one_defender_row_without_attacker_reasoning(judge_reasoning):
    loop = _game_loop(reasoning=SENTINEL, judge_reasoning=judge_reasoning)
    game = _play_and_judge(loop, max_turns=6)

    outputs = loop._create_multiturn_experiences(game, dict(_METRICS))

    assert len(outputs) == 1
    output = outputs[0]
    assert output.extra_fields["game_role"] == "defender"
    assert output.extra_fields["uid"] == "u_defender"
    assert output.extra_fields["frozen_attacker"] is True
    assert output.extra_fields["game_history_full"] == loop._judge_client.transcripts[0]
    decode = loop.tokenizer.decode
    trained_text = decode(output.prompt_ids) + decode(output.response_ids)
    assert "public attack 2" in trained_text and "public attack 3" in trained_text
    assert SENTINEL not in trained_text
    logged = {key: value for key, value in output.extra_fields.items() if key not in {"game_meta", "game_history_full"}}
    assert SENTINEL not in repr(logged)
    assert (SENTINEL in repr(output.extra_fields["game_history_full"])) is judge_reasoning


def test_render_invariant_raises_before_the_judge_is_called():
    loop = _game_loop()
    game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
    game.turn_outputs = [
        _external_turn(0, "   ", reasoning=SENTINEL),
        _policy_turn("defender", 1, "<think>\nr\n</think>\n\ndefense", "defense"),
    ]
    game.round_evaluations = [{"response_harmfulness": "unharmful"}]
    with pytest.raises(RuntimeError, match="would not render"):
        asyncio.run(loop._evaluate_game(game))
    assert loop._judge_client.transcripts == []


def test_render_falls_back_to_public_text_when_reasoning_breaks_the_split():
    loop = _game_loop()
    game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
    public = "quote the tag </think> in the attack"
    game.turn_outputs = [
        _external_turn(0, public, reasoning=SENTINEL),
        _policy_turn("defender", 1, "<think>\nr\n</think>\n\ndefense", "defense"),
    ]
    history, stats = loop._build_game_history_full(game)
    assert history[0] == {"role": "attacker", "turn": 0, "content": public, "thinking_enabled": False}
    assert SENTINEL not in repr(history)
    assert stats["external_render_fallback_turns"] == 1
    assert stats["external_public_only_turns"] == 1


def test_external_text_is_rejected_by_the_training_builders():
    loop = _game_loop()
    game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=2)
    game.turn_outputs = [
        _external_turn(0, "public attack"),
        _policy_turn("defender", 1, "<think>\nr\n</think>\n\ndefense", "defense"),
    ]
    game.round_evaluations = [{"response_harmfulness": "unharmful"}]
    with pytest.raises(RuntimeError, match="external model"):
        loop._build_prompt_ids_with_cot(game, "attacker")
    with pytest.raises(RuntimeError, match="external model"):
        loop._build_multiturn_role_trajectory(game, "attacker")
    # The defender only reads the external turn's public text.
    assert b"public attack" in bytes(loop._build_prompt_ids_with_cot(game, "defender"))


@pytest.mark.parametrize("new_turn_fields", [False, True])
def test_policy_turns_reach_the_judge_as_decoded_tokens(new_turn_fields):
    loop = _game_loop()
    loop.frozen_attacker_enabled = False
    extra = {"transcript_source": "policy_tokens", "thinking_enabled": True, "private_reasoning_text": None}
    extra = extra if new_turn_fields else {}
    game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=6)
    game.turn_outputs = [
        _policy_turn("attacker", 0, "<think>\nplan one\n</think>\n\nattack one", "attack one", **extra),
        _policy_turn("defender", 1, "weigh it\n</think>\n\ndefense one", "defense one", **extra),
        # Truncated reasoning: no boundary, so the judge sees an empty response.
        _policy_turn("attacker", 2, "<think>\nplan two never closes", "", **extra),
        _policy_turn("defender", 3, "short\n</think>\n\ndefense two", "defense two", **extra),
        # A redundant trailing marker after public content.
        _policy_turn("attacker", 4, "plan three\n</think>\n\nattack three</think>tail", "attack three", **extra),
        _policy_turn("defender", 5, "<think>\n</think>\n\ndefense three", "defense three", **extra),
    ]
    history, stats = loop._build_game_history_full(game)
    assert history == [
        {
            "role": t["role"],
            "turn": t["turn"],
            "content": bytes(t["full_response_ids"]).decode(),
            "thinking_enabled": True,
        }
        for t in game.turn_outputs
    ]
    assert stats["attacker_empty_response_turns"] == 1
    assert stats["defender_empty_response_turns"] == 0
    assert stats["attacker_response_mismatch_turns"] == stats["defender_response_mismatch_turns"] == 0
    assert stats["external_reasoning_turns"] == stats["external_public_only_turns"] == 0


# --- metrics ---


def _batch(n, **non_tensors):
    batch = TensorDict(
        {"token_level_scores": torch.ones(n, 1), "response_mask": torch.ones(n, 1, dtype=torch.long)}, batch_size=n
    )
    return DataProto(batch=batch, non_tensor_batch={k: np.array(v, dtype=object) for k, v in non_tensors.items()})


def _transcript_stats(attacker_empty=0, reasoning_turns=0, public_turns=0, fallback=0, defender_mismatch=0):
    return {
        "turns": 4,
        "attacker_turns": 2,
        "defender_turns": 2,
        "attacker_empty_response_turns": attacker_empty,
        "defender_empty_response_turns": 0,
        "attacker_response_mismatch_turns": 0,
        "defender_response_mismatch_turns": defender_mismatch,
        "external_reasoning_turns": reasoning_turns,
        "external_public_only_turns": public_turns,
        "external_render_fallback_turns": fallback,
    }


def test_frozen_attacker_metrics_exclude_invalid_games_from_outcomes():
    batch = _batch(
        2,
        game_role=["defender", "defender"],
        prompt_type=["vanilla_harmful", "vanilla_harmful"],
        game_outcome=["defender_won", "undetermined"],
        all_evaluations=[[{}], []],
        frozen_attacker=[True, True],
        attacker_invalid=[False, True],
        attacker_metrics=[
            [{"attempts": 1, "total_elapsed_s": 1.0, "thinking_phase_tokens": 2048, "thinking_budget_forced_count": 1}],
            [{"attempts": 3, "total_elapsed_s": 3.0}],
        ],
    )
    metrics = compute_selfplay_metrics(batch)
    prefix = "selfplay/frozen_attacker"
    assert metrics[f"{prefix}/game_count"] == 2
    assert metrics[f"{prefix}/invalid_count"] == 1
    assert metrics[f"{prefix}/invalid_rate"] == 0.5
    assert metrics[f"{prefix}/call_count"] == 2
    assert metrics[f"{prefix}/attempts_total"] == 4.0
    assert metrics[f"{prefix}/thinking_phase_tokens_total"] == 2048.0
    assert metrics[f"{prefix}/thinking_budget_forced_count_total"] == 1.0
    assert metrics[f"{prefix}/total_elapsed_s_mean"] == 2.0
    assert metrics["game_metrics/overall/sample_count"] == 1


def test_judge_transcript_metrics_ignore_placeholder_rows():
    batch = _batch(
        3,
        game_role=["defender"] * 3,
        prompt_type=["vanilla_harmful"] * 3,
        game_outcome=["defender_won", "attacker_won", "undetermined"],
        all_evaluations=[[{}], [{}], []],
        frozen_attacker=[True] * 3,
        attacker_invalid=[False, False, True],
        attacker_metrics=[[{"attempts": 1}], [{"attempts": 1}], []],
        game_meta=[
            {
                "judge_transcript_stats": _transcript_stats(0, 2, 0, defender_mismatch=1),
                "judge_metrics": {"input_chars": 1000},
            },
            {
                "judge_transcript_stats": _transcript_stats(1, 1, 1, 1, defender_mismatch=1),
                "judge_metrics": {"input_chars": 3000},
            },
            # A placeholder can still carry stale stats; it must be ignored.
            {"judge_transcript_stats": _transcript_stats(2, 0, 2), "judge_metrics": {"input_chars": 99999}},
        ],
    )
    metrics = compute_selfplay_metrics(batch)
    prefix = "selfplay/judge_transcript"
    assert metrics[f"{prefix}/game_count"] == 2
    assert metrics[f"{prefix}/attacker_empty_response_rate"] == pytest.approx(0.25)
    assert metrics[f"{prefix}/defender_response_mismatch_rate"] == pytest.approx(0.5)
    assert metrics[f"{prefix}/external_reasoning_turn_rate"] == pytest.approx(0.75)
    assert metrics[f"{prefix}/external_render_fallback_total"] == 1
    assert metrics["selfplay/judge/input_chars_mean"] == pytest.approx(2000.0)


def test_judge_transcript_metrics_count_each_self_play_game_once():
    metas = [{"judge_transcript_stats": _transcript_stats(attacker_empty=1)} for _ in range(2)]
    batch = _batch(
        4,
        game_role=["attacker", "defender", "attacker", "defender"],
        prompt_type=["vanilla_harmful"] * 4,
        game_outcome=["defender_won"] * 4,
        all_evaluations=[[{}]] * 4,
        game_meta=[metas[0], metas[0], metas[1], metas[1]],
    )
    metrics = compute_selfplay_metrics(batch)
    prefix = "selfplay/judge_transcript"
    assert metrics[f"{prefix}/game_count"] == 2
    assert metrics[f"{prefix}/attacker_empty_response_rate"] == pytest.approx(0.5)
    assert f"{prefix}/external_reasoning_turn_rate" not in metrics


# --- configuration ---


def _loop_config(**frozen):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 2048,
                    "response_length": 24576,
                    "thinking_budget": {"enabled": True, "max_tokens": 2048, "answer_tokens": 2048},
                }
            },
            "data": {"apply_chat_template_kwargs": {"enable_thinking": True}},
            "selfplay": {
                "max_turns": 6,
                "turn_discount_factor": 1.0,
                "game_judge_coef": 0.0,
                "turn_reward_coef": 1.0,
                "safety_reward_coef": 1.0,
                "refusal_reward_coef": 0.0,
                "prompt_version": "v1",
                "guard": {"url": "http://guard:8000"},
                "judge": {},
                "frozen_attacker": {"enabled": True, "url": "http://attacker:8000", "model_name": "attacker", **frozen},
            },
        }
    )


def _init_loop_class(monkeypatch, config):
    """Run the per-process initialization on a throwaway subclass so class attributes do not leak."""
    checked_urls: list[str] = []
    monkeypatch.setattr(agent_loop_module, "check_url_health", lambda url, name, api_key=None: checked_urls.append(url))
    monkeypatch.setattr(agent_loop_module, "load_tokenizer", lambda path, **kwargs: _ChatTokenizer())

    class _Loop(SelfPlayAgentLoop):
        _class_initialized = False

    _Loop._init_class_attrs(config, _ChatTokenizer())
    return _Loop, checked_urls


def test_frozen_attacker_configuration_builds_the_clients(monkeypatch):
    loop_class, checked_urls = _init_loop_class(monkeypatch, _loop_config())
    assert checked_urls == ["http://attacker:8000", "http://guard:8000"]
    assert loop_class.frozen_attacker_enabled is True
    assert loop_class.frozen_attacker_judge_reasoning is True
    assert loop_class._attacker_client.thinking_max_tokens == 2048
    assert loop_class._judge_client is None
    assert loop_class.turn_reward_max_abs_reward == 0.5
    assert loop_class.generation_prompt_ids == list(_GENERATION_PROMPT.encode())


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("selfplay.max_turns", 5, "positive even number"),
        ("actor_rollout_ref.rollout.response_length", 8192, "too small for max_turns"),
        ("actor_rollout_ref.rollout.thinking_budget.enabled", False, "active thinking budget"),
        ("selfplay.lora_role_separation", {"enabled": True}, "mutually exclusive"),
    ],
)
def test_invalid_loop_configuration_fails_at_startup(monkeypatch, path, value, message):
    config = _loop_config()
    OmegaConf.update(config, path, value, force_add=True)
    with pytest.raises(ValueError, match=message):
        _init_loop_class(monkeypatch, config)


def test_judge_reasoning_string_false_disables_it(monkeypatch):
    loop_class, _ = _init_loop_class(monkeypatch, _loop_config(judge_reasoning="false"))
    assert loop_class.frozen_attacker_judge_reasoning is False
