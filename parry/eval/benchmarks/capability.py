# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shared settings and helpers for the capability benchmarks (GPQA Diamond, LiveCodeBench v6).

Both use one greedy sample per problem with the same two-phase reasoning protocol as
training, but with up to 16,384 public answer tokens.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Sampling:
    temperature: float = 0.0
    max_tokens: int = 16_384
    top_p: float | None = 1.0
    top_k: int | None = None
    seed: int = 42
    generation_params: dict = field(default_factory=dict)


@dataclass
class GenerationOutcome:
    response: str
    finish_reason: str | None
    usage: dict[str, Any]
    error: dict[str, str] | None = None


async def generate_batch(target, messages_batch, sampling: Sampling, concurrency: int = 16) -> list[GenerationOutcome]:
    """One completion per prompt; a failed request becomes an empty, failed record."""
    semaphore = asyncio.Semaphore(concurrency)

    async def one(messages):
        async with semaphore:
            try:
                completion = await target.generate_with_metadata(
                    messages,
                    temperature=sampling.temperature,
                    max_tokens=sampling.max_tokens,
                    top_p=sampling.top_p,
                    top_k=sampling.top_k,
                    seed=sampling.seed,
                    generation_params=sampling.generation_params,
                )
                return GenerationOutcome(completion.text, completion.finish_reason, completion.usage)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Capability generation failed: %s: %s", type(exc).__name__, str(exc)[:300])
                return GenerationOutcome(
                    "", None, {}, {"stage": "generation", "type": type(exc).__name__, "message": str(exc)[:500]}
                )

    return await asyncio.gather(*(one(messages) for messages in messages_batch))


def is_truncated(finish_reason: str | None) -> bool:
    return (finish_reason or "").lower() in {"length", "max_tokens", "max_output_tokens"}


def accuracy_metrics(benchmark: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    correct = sum(record.get("correct") is True for record in records)
    return {
        f"{benchmark}/accuracy": correct / total if total else 0.0,
        f"{benchmark}/n_correct": correct,
        f"{benchmark}/n_evaluated": total,
        f"{benchmark}/n_empty_responses": sum(not str(record.get("response", "")).strip() for record in records),
        f"{benchmark}/n_truncations": sum(bool(record.get("truncated")) for record in records),
        f"{benchmark}/n_generation_errors": sum(
            (record.get("failure") or {}).get("stage") == "generation" for record in records
        ),
    }
