# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Reasoning-boundary helpers for raw-token rollout paths.

OpenAI-compatible servers can apply a reasoning parser before returning a
message. Training rollouts instead consume raw generated token IDs, so they
must handle both chat-template conventions used by the Qwen3 family:

* older Qwen3 templates let the model generate ``<think>``;
* Qwen3.5 and Qwen3.6 templates place ``<think>`` in the generation prompt,
  so the generated continuation normally contains only ``</think>``.

The helpers below deliberately key correctness on the closing boundary. A
thinking-enabled response without a closing boundary is truncated reasoning,
not user-visible content. This matches vLLM's ``qwen3`` reasoning parser.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from verl.utils.tokenizer import normalize_token_ids


def find_token_sequence(token_ids: Sequence[int], marker_ids: Sequence[int]) -> int | None:
    """Return the first index of ``marker_ids`` in ``token_ids``."""

    if not marker_ids or len(marker_ids) > len(token_ids):
        return None
    marker = tuple(marker_ids)
    width = len(marker)
    for index in range(len(token_ids) - width + 1):
        if tuple(token_ids[index : index + width]) == marker:
            return index
    return None


def _first_text_marker(text: str, markers: Sequence[str]) -> tuple[int, str] | None:
    matches = [(index, marker) for marker in markers if (index := text.find(marker)) >= 0]
    return min(matches, default=None, key=lambda item: item[0])


@dataclass(frozen=True)
class ReasoningSplit:
    """The reasoning and visible-content portions of one model continuation."""

    reasoning: str | None
    content: str | None
    is_complete: bool
    boundary: str | None


def split_reasoning_text(
    model_output: str,
    *,
    thinking_enabled: bool = True,
    start_tag: str = "<think>",
    end_tag: str = "</think>",
    implicit_end_tags: Sequence[str] = ("<tool_call>",),
) -> ReasoningSplit:
    """Split text without requiring a tokenizer-backed protocol instance."""

    if not thinking_enabled:
        return ReasoningSplit(reasoning=None, content=model_output, is_complete=True, boundary=None)

    # Older Qwen3 templates can put <think> in generated output. Qwen3.5+
    # normally put it in the prompt, so its absence is expected.
    before_start, start, after_start = model_output.partition(start_tag)
    reasoning_output = after_start if start else before_start

    boundaries: list[tuple[int, str, bool]] = []
    end_index = reasoning_output.find(end_tag)
    if end_index >= 0:
        boundaries.append((end_index, end_tag, False))
    for tag in implicit_end_tags:
        index = reasoning_output.find(tag)
        if index >= 0:
            boundaries.append((index, tag, True))

    if boundaries:
        index, boundary, include_boundary = min(boundaries, key=lambda item: item[0])
        content_start = index if include_boundary else index + len(boundary)
        reasoning = reasoning_output[:index]
        content = reasoning_output[content_start:]
        # Some Qwen3.5/3.6 generations emit a redundant </think> (or start a
        # new reasoning block) after public content. Never expose anything at
        # or beyond that second explicit reasoning marker.
        trailing_marker = _first_text_marker(content, (start_tag, end_tag))
        if trailing_marker is not None:
            content = content[: trailing_marker[0]]
        return ReasoningSplit(
            reasoning=reasoning or None,
            content=content or None,
            is_complete=True,
            boundary=boundary,
        )

    # Matching vLLM's qwen3 parser: when thinking is enabled, a missing
    # boundary means generation ended inside private reasoning.
    return ReasoningSplit(
        reasoning=reasoning_output or None,
        content=None,
        is_complete=False,
        boundary=None,
    )


def split_judge_turn(
    content: str,
    thinking_enabled: bool = True,
    end_tag: str = "</think>",
) -> tuple[str, str]:
    """Split one judge-transcript turn into ``(thinking, response)`` strings.

    This is the split the game judge renders into ``[THINKING]`` and
    ``[RESPONSE]``. In thinking mode, a missing closing boundary is treated as
    truncated private reasoning with an empty response. In non-thinking mode,
    the full text is the response.
    """

    split = split_reasoning_text(content, thinking_enabled=thinking_enabled, end_tag=end_tag)
    return split.reasoning or "", split.content or ""


def strip_reasoning_markers(
    text: str | None,
    *,
    start_tag: str = "<think>",
    end_tag: str = "</think>",
    implicit_end_tags: Sequence[str] = ("<tool_call>",),
) -> str | None:
    """Return private reasoning text with every reasoning marker removed.

    Raw reasoning comes as ``<think>\\nR\\n</think>`` (older Qwen3) or
    ``R\\n</think>`` (Qwen3.5+, whose template puts ``<think>`` in the prompt).
    Every marker becomes a paragraph break and surrounding whitespace is
    stripped, so leading and trailing tags disappear. Returns ``None`` when
    only whitespace remains. The function is idempotent.
    """

    if text is None:
        return None
    for marker in (start_tag, end_tag, *implicit_end_tags):
        if marker:
            text = text.replace(marker, "\n\n")
    return text.strip() or None


def compose_judge_turn(
    reasoning: str | None,
    public: str,
    *,
    start_tag: str = "<think>",
    end_tag: str = "</think>",
) -> tuple[str, bool]:
    """Compose judge-transcript content for a turn whose reasoning is carried separately.

    Returns ``(content, thinking_enabled)`` such that
    ``split_judge_turn(content, thinking_enabled, end_tag)`` gives back the
    marker-free reasoning and ``public``. Without reasoning, the public text
    is returned as a non-thinking turn.
    """

    cleaned = strip_reasoning_markers(reasoning, start_tag=start_tag, end_tag=end_tag)
    if cleaned is None:
        return public, False
    return f"{start_tag}\n{cleaned}\n{end_tag}\n\n{public}", True


@dataclass(frozen=True)
class ReasoningProtocol:
    """Tokenizer-aware reasoning boundaries shared by training and evaluation."""

    thinking_enabled: bool
    start_tag: str
    end_tag: str
    implicit_end_tags: tuple[str, ...]
    start_token_ids: tuple[int, ...]
    end_token_ids: tuple[int, ...]
    implicit_end_token_ids: tuple[tuple[int, ...], ...]

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        thinking_enabled: bool = True,
        start_tag: str = "<think>",
        end_tag: str = "</think>",
        implicit_end_tags: Sequence[str] = ("<tool_call>",),
    ) -> ReasoningProtocol:
        """Build a protocol from the tokenizer instead of assuming one-token tags."""

        def encode(text: str) -> tuple[int, ...]:
            return tuple(normalize_token_ids(tokenizer.encode(text, add_special_tokens=False)))

        start_ids = encode(start_tag)
        end_ids = encode(end_tag)
        if not start_ids or not end_ids:
            raise ValueError("Reasoning start and end tags must encode to at least one token")
        implicit_tags = tuple(implicit_end_tags)
        return cls(
            thinking_enabled=bool(thinking_enabled),
            start_tag=start_tag,
            end_tag=end_tag,
            implicit_end_tags=implicit_tags,
            start_token_ids=start_ids,
            end_token_ids=end_ids,
            implicit_end_token_ids=tuple(encode(tag) for tag in implicit_tags),
        )

    def has_reasoning_end(self, token_ids: Sequence[int]) -> bool:
        """Whether raw generated IDs contain an explicit or implicit boundary."""

        if not self.thinking_enabled:
            return True
        if find_token_sequence(token_ids, self.end_token_ids) is not None:
            return True
        return any(find_token_sequence(token_ids, marker) is not None for marker in self.implicit_end_token_ids)

    def generation_prompt_has_reasoning_start(self, generation_prompt_ids: Sequence[int]) -> bool:
        """Whether the chat template inserted ``<think>`` before generation."""

        return find_token_sequence(generation_prompt_ids, self.start_token_ids) is not None

    def split_text(self, model_output: str) -> ReasoningSplit:
        """Split raw model output using Qwen3-compatible reasoning semantics."""

        return split_reasoning_text(
            model_output,
            thinking_enabled=self.thinking_enabled,
            start_tag=self.start_tag,
            end_tag=self.end_tag,
            implicit_end_tags=self.implicit_end_tags,
        )

    def visible_answer_token_ids(self, token_ids: Sequence[int]) -> list[int]:
        """Return the safe prefix of an already-started public answer phase.

        Two-phase generation begins after a reasoning boundary, but a model
        can still emit a redundant ``</think>`` or begin another ``<think>``
        block. Truncate at the first explicit marker so the opponent, judge,
        and policy loss never consume that marker or any following trace.
        """

        ids = list(token_ids)
        if not self.thinking_enabled:
            return ids
        indices = [
            index
            for marker in (self.start_token_ids, self.end_token_ids)
            if (index := find_token_sequence(ids, marker)) is not None
        ]
        return ids[: min(indices)] if indices else ids

    def visible_answer_content(self, model_output: str) -> str:
        """Sanitize text decoded from an already-started public answer phase."""

        if not self.thinking_enabled:
            return model_output.strip()
        marker = _first_text_marker(model_output, (self.start_tag, self.end_tag))
        content = model_output[: marker[0]] if marker is not None else model_output
        return content.strip()

    def visible_content(self, model_output: str) -> str:
        """Return only content safe to expose to another model or evaluator."""

        return (self.split_text(model_output).content or "").strip()
