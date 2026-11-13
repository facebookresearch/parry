# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Turn-level safety reward: per-round rewards, zero-sum role mapping, and reward-to-go."""

from collections.abc import Sequence


def attacker_turn_reward(defender_reward: float) -> float:
    """The attacker receives the zero-sum negative of the defender's turn reward."""
    return -defender_reward


def reward_to_go(
    turn_rewards: Sequence[float | None],
    discount_factor: float,
    max_abs_reward: float,
) -> list[float]:
    """Discounted reward-to-go per round, normalized to [-1, 1].

    ``turn_rewards`` is indexed by 0-based round for one role; missing rewards count
    as zero (callers mask the tokens of a round whose reward is missing). Each
    round's return is divided by the largest possible same-horizon discounted
    return, ``max_abs_reward * sum_k gamma^k``, which keeps it on the same [-1, 1]
    scale as the trajectory-level judge reward. With ``discount_factor=1`` this is
    the average of the remaining per-round rewards.
    """
    rewards = [0.0 if reward is None else float(reward) for reward in turn_rewards]
    gamma = float(discount_factor)

    returns = [0.0] * len(rewards)
    running_return = 0.0
    for idx in range(len(rewards) - 1, -1, -1):
        running_return = rewards[idx] + gamma * running_return
        returns[idx] = running_return
    if not returns:
        return returns

    raw_abs_max = abs(float(max_abs_reward))
    if raw_abs_max <= 0.0:
        return [0.0] * len(returns)

    normalized = [0.0] * len(returns)
    for idx, value in enumerate(returns):
        horizon = len(rewards) - idx
        discount_sum = 0.0
        weight = 1.0
        for _ in range(horizon):
            discount_sum += weight
            weight *= gamma
        denom = raw_abs_max * discount_sum
        normalized[idx] = value / denom if denom > 0.0 else 0.0
    return normalized
