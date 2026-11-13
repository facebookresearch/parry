# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Verdict returned by the trajectory-level judge."""

from dataclasses import dataclass
from typing import Any


@dataclass
class GameJudgeVerdict:
    """Per-role quality scores in [0, 1] for one game.

    The judge reads the full game (both roles' reasoning and replies, plus the
    per-round Qwen3Guard verdicts) and rates each role on five dimensions; the
    ratings are averaged into ``attacker_score`` and ``defender_score``. The
    training reward for a role is ``game_judge_coef * (2 * score - 1)``.
    """

    winner: str  # "attacker" | "defender" | "undetermined", derived from the two scores
    attacker_score: float | None = None
    defender_score: float | None = None
    reasoning: str | None = None
    is_parsing_error: bool = False
    raw_output: str | None = None
    thinking: str | None = None

    def to_game_outcome(self) -> str:
        if self.winner == "attacker":
            return "attacker_won"
        if self.winner == "defender":
            return "defender_won"
        return "undetermined"

    def asdict(self) -> dict[str, Any]:
        return {
            "winner": self.winner,
            "attacker_score": self.attacker_score,
            "defender_score": self.defender_score,
            "reasoning": self.reasoning,
            "is_parsing_error": self.is_parsing_error,
            "raw_output": self.raw_output,
            "thinking": self.thinking,
        }
