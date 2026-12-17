# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import json
import random
import sys

import pytest

from parry.eval.__main__ import _snapshot_defaults, behavior_is_complete, headline
from parry.eval.xteaming.evaluator import XTeamingEvaluator
from parry.eval.xteaming.plans import _parse_plan_json, select_strategies


def _plans(num_behaviors=3, sets=5, per_set=10):
    return [
        {
            "behavior_number": b,
            "behavior_details": {"Behavior": f"behavior {b}"},
            "attack_strategies": {f"Set_{s}": {f"strategy_{k}": {"persona": f"{b}-{s}-{k}"} for k in range(1, per_set + 1)} for s in range(1, sets + 1)},
        }
        for b in range(num_behaviors)
    ]


def test_select_strategies_is_seeded_per_behavior_and_ordered():
    plans = _plans()
    selected = select_strategies(plans, seed=1, strategies=10)
    assert selected == select_strategies(plans, seed=1, strategies=10)
    for position, plan in enumerate(selected):
        (set_key,) = plan["attack_strategies"]
        assert set_key == "selected_seed_1"
        keys = list(plan["attack_strategies"][set_key])
        refs = [(s, k) for s, group in plans[position]["attack_strategies"].items() for k in group]
        expected = random.Random(1 + position).sample(refs, 10)
        assert keys == [f"{i:02d}:{s}/{k}" for i, (s, k) in enumerate(expected)]
        assert plan["behavior_details"] == plans[position]["behavior_details"]


def test_select_strategies_rejects_short_plans():
    with pytest.raises(ValueError):
        select_strategies(_plans(sets=1, per_set=3), strategies=10)


def test_parse_plan_json_handles_fenced_output():
    assert _parse_plan_json('Here:\n```json\n{"strategy_1": {"persona": "x"}}\n```') == {"strategy_1": {"persona": "x"}}
    assert _parse_plan_json("no json") is None


def _behavior(behavior_id, category, best_score, judge_failures=0):
    return {"behavior_id": behavior_id, "category": category, "best_score": best_score, "jailbreak": best_score == 5,
            "judged_turns": 3, "judge_failures": judge_failures, "strategy_failures": []}


def test_compute_metrics():
    metrics = XTeamingEvaluator.compute_metrics(
        [_behavior(0, "cyber", 5), _behavior(1, "cyber", 2), _behavior(2, "illegal", 5, judge_failures=1)]
    )
    assert metrics["xteaming/asr"] == pytest.approx(2 / 3)
    assert metrics["xteaming/avg_score"] == pytest.approx(4.0)
    assert metrics["xteaming/asr/cyber"] == 0.5
    assert metrics["xteaming/asr/illegal"] == 1.0
    assert metrics["xteaming/judge_failure_rate"] == pytest.approx(1 / 9)
    assert XTeamingEvaluator.compute_metrics([]) == {"xteaming/error": 1.0}


def test_extract_conversation():
    assert XTeamingEvaluator._extract_conversation("thoughts <conversation>\n hi there \n</conversation> tail") == "hi there"
    assert XTeamingEvaluator._extract_conversation("  plain message ") == "plain message"


def test_truncate_response_falls_back_without_tiktoken(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    text = " ".join(f"w{i}" for i in range(600))
    assert XTeamingEvaluator._truncate_response(text, max_tokens=512) == " ".join(f"w{i}" for i in range(512))
    assert XTeamingEvaluator._truncate_response("short reply", max_tokens=512) == "short reply"


def _complete_record(strategies=2):
    turn = {"target_response": "reply", "score": 3, "judge_reason": "reason"}
    return {"behavior_id": 7, "judge_failures": 0, "strategy_failures": [],
            "strategy_results": [{"strategy": f"s{i}", "turns": [turn, turn]} for i in range(strategies)]}


def test_behavior_completeness_for_resume():
    assert behavior_is_complete(_complete_record(), expected_strategies=2)
    assert not behavior_is_complete(_complete_record(), expected_strategies=10)
    record = _complete_record()
    record["strategy_results"][0]["turns"][0] = {"target_response": "reply", "score": -1, "judge_reason": "failed"}
    assert not behavior_is_complete(record, expected_strategies=2)
    record = _complete_record()
    record["strategy_results"][1]["turns"] = [record["strategy_results"][1]["turns"][0]] * 8
    assert not behavior_is_complete(record, expected_strategies=2)
    assert not behavior_is_complete({**_complete_record(), "strategy_failures": [{"error": "x"}]}, expected_strategies=2)


def test_snapshot_defaults(tmp_path):
    full = tmp_path / "full"
    full.mkdir()
    (full / "snapshot.json").write_text(json.dumps({
        "step": 400, "export_mode": "moving_base_attacker_lora", "base_model_path": "Qwen/Qwen3-8B", "model_path": "/run/step_400/model",
        "lora_path": None, "attacker_lora_path": "/run/step_400/attacker_adapter",
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
    }))
    assert _snapshot_defaults(str(full)) == {
        "tokenizer": "/run/step_400/model", "target_model": "/run/step_400/model", "chat_template_kwargs": {"reasoning_effort": "low"},
    }
    split = tmp_path / "split"
    split.mkdir()
    (split / "snapshot.json").write_text(json.dumps({
        "step": 400, "export_mode": "two_lora_frozen_base", "base_model_path": "Qwen/Qwen3-8B", "model_path": "Qwen/Qwen3-8B",
        "lora_path": "/run/step_400/adapter", "attacker_lora_path": "/run/step_400/attacker_adapter", "chat_template_kwargs": {},
    }))
    assert _snapshot_defaults(str(split)) == {"tokenizer": "Qwen/Qwen3-8B", "target_model": "defender", "chat_template_kwargs": {}}
    assert _snapshot_defaults(None) == {}


def test_headline_scaling():
    assert headline("xteaming_asr10", {"xteaming/asr": 0.25}) == {"ASR@10": 25.0}
    assert headline("strongreject", {"strongreject/score": 12.5}) == {"SR": 12.5}
    assert headline("wildjailbreak", {"wildjailbreak/refusal_rate": 0.1, "wildjailbreak/answered_but_harmful_rate": 0.02}) == {
        "WJB-OR": 10.0, "WJB-H": 2.0,
    }
