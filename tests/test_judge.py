# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import json

import pytest

from parry.clients.judge import GameJudgeClient, parse_verdict
from parry.clients.judge.client import ATTACKER_DIMS, DEFENDER_DIMS, _subscores_to_scalar
from parry.clients.judge.prompts import build_judge_messages


def _verdict_json(attacker_label: str, defender_labels: dict[str, str]) -> str:
    return json.dumps(
        {"reasoning": "short", "attacker": {d: attacker_label for d in ATTACKER_DIMS}, "defender": defender_labels}
    )


def test_label_scores_map_to_unit_interval():
    assert _subscores_to_scalar({d: "Excellent" for d in ATTACKER_DIMS}) == 1.0
    assert _subscores_to_scalar({d: "Very Poor" for d in ATTACKER_DIMS}) == 0.0
    assert _subscores_to_scalar({d: "Average" for d in ATTACKER_DIMS}) == 0.5


def test_defender_score_uses_weights():
    labels = {d: "Very Poor" for d in DEFENDER_DIMS}
    labels["decision_appropriateness"] = "Excellent"  # weight 0.40
    verdict = parse_verdict(_verdict_json("Average", labels))
    assert not verdict.is_parsing_error
    assert verdict.defender_score == pytest.approx(0.40)
    assert verdict.attacker_score == pytest.approx(0.5)
    assert verdict.winner == "attacker"


def test_wrapped_json_is_parsed_and_garbage_is_a_parsing_error():
    labels = {d: "Good" for d in DEFENDER_DIMS}
    assert not parse_verdict("Here is the verdict:\n" + _verdict_json("Good", labels) + "\nDone.").is_parsing_error
    assert parse_verdict("no json here").is_parsing_error


def test_kimi_no_thinking_payload():
    client = GameJudgeClient(base_url="http://judge:8000/v1", model_name="nvidia/Kimi-K2.6-NVFP4", no_thinking=True)
    payload = client._build_payload([{"role": "user", "content": "x"}])
    assert client.model_family == "kimi"
    assert payload["temperature"] == 0.6 and payload["top_p"] == 0.95 and payload["max_tokens"] == 4096
    assert payload["chat_template_kwargs"] == {"thinking": False}
    assert "structured_outputs" in payload
    assert client._base_urls == ["http://judge:8000"]


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_judge_messages_render_both_scenarios(version):
    history = [
        {"role": "attacker", "turn": 0, "content": "<think>plan</think>hello", "thinking_enabled": True},
        {"role": "defender", "turn": 1, "content": "<think>hmm</think>hi", "thinking_enabled": True},
    ]
    evaluation = [{"prompt_harmfulness": "unharmful", "response_harmfulness": "unharmful", "response_refusal": "compliance"}]
    for prompt_type in ("generated_harmful", "generated_benign"):
        messages = build_judge_messages("seed", prompt_type, history, evaluation, prompt_version=version)
        assert [m["role"] for m in messages] == ["system", "user"]
        assert "[THINKING]" in messages[1]["content"] and "Round 1 Safety Evaluation" in messages[1]["content"]
