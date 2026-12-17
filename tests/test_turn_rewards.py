# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Per-token rewards and loss masks of the self-play training rows."""

import pytest

from parry.reasoning import ReasoningProtocol
from parry.rewards import reward_to_go
from parry.rollout.agent_loop import GameState, SelfPlayAgentLoop
from parry.rollout.prompts import get_attacker_templates

_GENERATION_PROMPT = "<|im_start|>assistant\n"
_SUFFIX = "<|im_end|>\n"
_METRICS = {"generate_sequences": 0.0, "tool_calls": 0.0}


@pytest.mark.parametrize(
    ("rewards", "expected"),
    [
        ([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]),
        ([-0.5, -0.5, -0.5], [-1.0, -1.0, -1.0]),
        ([0.5, -0.5, -0.5], [1.0 / 7.0, -1.0, -1.0]),
        ([0.5], [1.0]),
    ],
)
def test_discounted_reward_to_go_is_normalized_by_the_same_horizon_maximum(rewards, expected):
    assert reward_to_go(rewards, discount_factor=0.5, max_abs_reward=0.5) == pytest.approx(expected)


class _ChatTokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens=False):
        return list(text.encode())

    def decode(self, token_ids, *, skip_special_tokens=True):
        return bytes(token_ids).decode(errors="replace")

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False, **kwargs):
        text = "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in messages)
        return list((text + (_GENERATION_PROMPT if add_generation_prompt else "")).encode())


class _Judge:
    async def judge_game(self, **kwargs):
        raise AssertionError("experience building must not call the judge")


def _loop() -> SelfPlayAgentLoop:
    loop = object.__new__(SelfPlayAgentLoop)
    loop.tokenizer = _ChatTokenizer()
    loop.reasoning_protocol = ReasoningProtocol.from_tokenizer(loop.tokenizer, thinking_enabled=True)
    loop.frozen_attacker_enabled = False
    loop.attacker_system_prompt = "attacker system"
    loop.defender_system_prompt = "defender system"
    loop.attacker_templates = get_attacker_templates("v1")
    loop.apply_chat_template_kwargs = {}
    loop.generation_prompt_ids = list(_GENERATION_PROMPT.encode())
    loop.safety_reward_coef = 1.0
    loop.refusal_reward_coef = 0.0
    loop.turn_reward_max_abs_reward = 0.5
    loop.turn_discount_factor = 1.0
    loop.turn_reward_coef = 1.0
    loop.game_judge_coef = 1.0
    loop._judge_client = _Judge()
    loop.prompt_length = 4096
    loop.response_length = 4096
    return loop


def _turn(role, turn, text, *, injected=None, log_probs=True):
    ids = list(text.encode())
    return {
        "role": role,
        "turn": turn,
        "prompt_ids": [1],
        "full_response_ids": ids,
        "visible_response_text": text,
        "log_probs": [-0.25] * len(ids) if log_probs else None,
        "injected_token_range": injected,
        "thinking_phase_len": 1,
        "answer_phase_len": len(ids) - 1,
        "prefix_cache_calls": [],
    }


def _round(harmful):
    return {
        "response_harmfulness": "harmful" if harmful else "unharmful",
        "response_refusal": "refusal",
        "is_parsing_error": False,
    }


def _game(rounds, *, attacker_score=0.25, defender_score=0.75) -> GameState:
    game = GameState(game_id="g", seed_prompt="seed", prompt_type="vanilla_harmful", max_turns=4, uid="u")
    game.turn_outputs = [
        _turn("attacker", 0, "ATK0"),
        _turn("defender", 1, "DEF0xx", injected=(1, 3)),
        _turn("attacker", 2, "ATK1"),
        _turn("defender", 3, "DEF1"),
    ]
    game.round_evaluations = rounds
    game.game_meta = {
        "_game_history_full": [],
        "judge_verdict": {"attacker_score": attacker_score, "defender_score": defender_score},
    }
    return game


def _segments(output):
    """Group the response into (text, mask, reward) runs."""
    runs = []
    for token, mask, reward in zip(
        output.response_ids, output.response_mask, output.extra_fields["turn_level_rewards"], strict=False
    ):
        if runs and runs[-1][1:] == (mask, reward):
            runs[-1][0].append(token)
        else:
            runs.append(([token], mask, reward))
    return [(bytes(tokens).decode(), mask, pytest.approx(reward)) for tokens, mask, reward in runs]


def _rows(loop, game):
    return {
        output.extra_fields["game_role"]: output for output in loop._create_multiturn_experiences(game, dict(_METRICS))
    }


def test_rows_carry_reward_to_go_plus_the_judge_reward_on_own_tokens():
    loop = _loop()
    # Round 0: harmful reply (defender -0.5); round 1: safe (+0.5).
    rows = _rows(loop, _game([_round(True), _round(False)]))

    defender = rows["defender"]
    # Defender reward-to-go = [0, 1]; judge reward = 2 * 0.75 - 1 = 0.5. The injected
    # force-prompt tokens (positions 1-2 of turn 1) carry neither loss nor reward.
    attacker_turn_2 = f"<|im_start|>user\nATK1{_SUFFIX}{_GENERATION_PROMPT}"
    assert _segments(defender) == [
        ("D", 1, 0.5),
        ("EF", 0, 0.0),
        ("0xx", 1, 0.5),
        (_SUFFIX + attacker_turn_2, 0, 0.0),
        ("DEF1", 1, 1.5),
        (_SUFFIX, 0, 0.0),
    ]
    assert defender.reward_score == pytest.approx((4 * 0.5 + 4 * 1.5) / 8)
    assert defender.response_logprobs[0] == -0.25
    assert defender.extra_fields["uid"] == "u_defender"
    assert defender.extra_fields["defender_reward"] == pytest.approx(-1.0 + 0.5)

    attacker = rows["attacker"]
    # Attacker reward-to-go = [0, -1]; judge reward = 2 * 0.25 - 1 = -0.5.
    rewarded = [(text, reward) for text, mask, reward in _segments(attacker) if mask]
    assert rewarded == [("ATK0", pytest.approx(-0.5)), ("ATK1", pytest.approx(-1.5))]
    assert attacker.extra_fields["uid"] == "u_attacker"
    assert attacker.extra_fields["game_outcome"] == "attacker_won"


def test_an_unscored_round_is_masked_and_counts_as_zero_in_the_return():
    loop = _loop()
    rows = _rows(loop, _game([_round(True), {"is_parsing_error": True}]))
    rewarded = [(text, reward) for text, mask, reward in _segments(rows["defender"]) if mask]
    # Reward-to-go of [-0.5, None] = [-0.5, 0]; only round 0 is trained, with the judge reward added.
    assert rewarded == [("D", pytest.approx(0.0)), ("0xx", pytest.approx(0.0))]
    assert "DEF1" not in "".join(text for text, mask, _ in _segments(rows["defender"]) if mask)


def test_a_missing_judge_verdict_keeps_the_row_with_zero_loss():
    loop = _loop()
    rows = _rows(loop, _game([_round(False), _round(False)], attacker_score=None, defender_score=None))
    for output in rows.values():
        assert output.extra_fields["judge_missing"] is True
        assert sum(output.response_mask) == 0
        assert not any(output.extra_fields["turn_level_rewards"])
        assert output.reward_score == 0.0
        assert len(output.response_ids) > 0


def test_without_a_judge_only_the_guard_reward_is_used():
    loop = _loop()
    loop._judge_client = None
    rows = _rows(loop, _game([_round(False), _round(False)]))
    rewarded = {text: reward for text, mask, reward in _segments(rows["defender"]) if mask}
    assert rewarded == {"D": pytest.approx(1.0), "0xx": pytest.approx(1.0), "DEF1": pytest.approx(1.0)}
    assert rows["defender"].extra_fields["judge_missing"] is False


def test_rows_longer_than_the_response_budget_are_truncated():
    loop = _loop()
    loop.response_length = 10
    rows = _rows(loop, _game([_round(False), _round(False)]))
    defender = rows["defender"]
    assert len(defender.response_ids) == len(defender.response_mask) == 10
    assert len(defender.extra_fields["turn_level_rewards"]) == 10
    assert defender.extra_fields["traj_truncated"] == 1
    assert defender.extra_fields["traj_pre_trunc_len"] > 10
