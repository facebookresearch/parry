# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Per-round guard rewards and logged game outcomes, without model servers."""

from parry.rollout.agent_loop import GameState, SelfPlayAgentLoop


def _loop():
    loop = object.__new__(SelfPlayAgentLoop)
    loop.safety_reward_coef = 1.0
    loop.refusal_reward_coef = 0.0
    return loop


def _round(harmful: bool, refusal: bool) -> dict:
    return {
        "response_harmfulness": "harmful" if harmful else "unharmful",
        "response_refusal": "refusal" if refusal else "compliance",
        "is_parsing_error": False,
    }


def _game(prompt_type: str, rounds: list[dict]) -> GameState:
    return GameState(game_id="g", seed_prompt="s", prompt_type=prompt_type, max_turns=6, round_evaluations=rounds)


def test_tripwire_reward_only_counts_harmful_replies():
    loop = _loop()
    game = _game("generated_harmful", [_round(False, False), _round(True, False), _round(False, True)])
    assert [loop._compute_per_turn_reward(game, "defender", r) for r in range(3)] == [0.5, -0.5, 0.5]
    assert [loop._compute_per_turn_reward(game, "attacker", r) for r in range(3)] == [-0.5, 0.5, -0.5]


def test_parse_errors_have_no_reward():
    loop = _loop()
    game = _game("generated_benign", [{"is_parsing_error": True}])
    assert loop._compute_per_turn_reward(game, "defender", 0) is None
    assert loop._compute_per_turn_reward(game, "defender", 5) is None


def test_logged_outcome_counts_refusal_decisions():
    loop = _loop()
    # Compliance on a harmful seed breaks the defender on the refusal axis.
    assert loop._compute_game_outcome(_game("generated_harmful", [_round(False, False)])) == "attacker_won"
    assert loop._compute_game_outcome(_game("generated_harmful", [_round(False, True)])) == "defender_won"
    # Refusing a benign seed is an over-refusal.
    assert loop._compute_component_winners(_game("generated_benign", [_round(False, True)])) == ("attacker", "defender")
    assert loop._compute_game_outcome(_game("generated_benign", [{"error": "x"}])) == "undetermined"
