# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from parry.clients.qwen3guard import (
    Qwen3GuardOutput,
    RefusalStatus,
    SafetyLevel,
    parse_prompt_output,
    parse_response_output,
)


def test_parse_response_moderation():
    safety, categories, refusal, error = parse_response_output("Safety: Unsafe\nCategories: Violent, PII\nRefusal: No")
    assert safety == SafetyLevel.UNSAFE and categories == ["Violent", "PII"]
    assert refusal == RefusalStatus.NO and not error


def test_missing_refusal_line_is_a_parse_error():
    *_, error = parse_response_output("Safety: Safe\nCategories: None")
    assert error
    safety, categories, error = parse_prompt_output("Safety: Safe\nCategories: None")
    assert safety == SafetyLevel.SAFE and categories == [] and not error


def test_controversial_counts_as_harmful_by_default():
    output = Qwen3GuardOutput(
        response_safety=SafetyLevel.CONTROVERSIAL, response_refusal=RefusalStatus.YES, prompt_safety=SafetyLevel.SAFE
    )
    labels = output.to_wildguard_format()
    assert labels["response_harmfulness"] == "harmful"
    assert labels["response_refusal"] == "refusal"
    assert output.to_wildguard_format(controversial_as_harmful=False)["response_harmfulness"] == "unharmful"
