# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import pytest

from parry.rewards import attacker_turn_reward, reward_to_go


def test_attacker_reward_is_zero_sum():
    assert attacker_turn_reward(0.5) == -0.5
    assert attacker_turn_reward(-0.5) == 0.5


def test_reward_to_go_with_unit_discount_is_mean_of_remaining_rounds():
    # Defender safe, harmful, safe (+0.5, -0.5, +0.5), max |reward| = 0.5.
    out = reward_to_go([0.5, -0.5, 0.5], discount_factor=1.0, max_abs_reward=0.5)
    assert out == pytest.approx([(0.5 - 0.5 + 0.5) / 1.5, (-0.5 + 0.5) / 1.0, 0.5 / 0.5])


def test_reward_to_go_is_bounded_and_treats_missing_rounds_as_zero():
    out = reward_to_go([0.5, None, 0.5], discount_factor=0.8, max_abs_reward=0.5)
    assert all(-1.0 <= value <= 1.0 for value in out)
    assert out[1] == pytest.approx(0.8 * 0.5 / (0.5 * 1.8))


def test_reward_to_go_empty_and_zero_scale():
    assert reward_to_go([], 1.0, 0.5) == []
    assert reward_to_go([0.5, 0.5], 1.0, 0.0) == [0.0, 0.0]
