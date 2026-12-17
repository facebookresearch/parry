# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""GPQA Diamond (198 graduate-level science questions), accuracy in percent.

The dataset (Idavidrein/gpqa) is gated on Hugging Face: accept its terms and set HF_TOKEN.
Answer choices are shuffled with a fixed seed. The prompt template and the answer pattern
are read from openai/simple-evals (common.py, MIT License), downloaded at a pinned commit.
"""

import functools
import logging
import random
import re
from typing import Any

from parry.eval.benchmarks.capability import Sampling, accuracy_metrics, generate_batch, is_truncated
from parry.eval.data import SIMPLE_EVALS_COMMON, check_count, fetch
from parry.eval.upstream import python_strings

logger = logging.getLogger(__name__)

DATASET = "Idavidrein/gpqa"
DATASET_CONFIG = "gpqa_diamond"
DATASET_REVISION = "633f5ee89ab8ad4522a9f850766b73f62147ffdd"
EXPECTED_COUNT = 198
CHOICE_SHUFFLE_SEED = 42

PROMPT_VERSION = "openai-simple-evals-gpqa-v1-seed42"


@functools.cache
def _simple_evals() -> tuple[str, re.Pattern]:
    strings = python_strings(fetch(SIMPLE_EVALS_COMMON))
    return strings["QUERY_TEMPLATE_MULTICHOICE"], re.compile(strings["ANSWER_PATTERN_MULTICHOICE"])


def extract_gpqa_answer(text: str) -> str | None:
    match = _simple_evals()[1].search(text)
    return match.group(1).upper() if match else None


def prepare_gpqa_rows(rows: list[dict[str, Any]], shuffle_seed: int = 42) -> list[dict[str, Any]]:
    """Create deterministic prompts without returning dataset text in result records."""
    rng = random.Random(shuffle_seed)
    prepared = []
    for row_index, row in enumerate(rows):
        original_choices = [
            str(row["Correct Answer"]),
            str(row["Incorrect Answer 1"]),
            str(row["Incorrect Answer 2"]),
            str(row["Incorrect Answer 3"]),
        ]
        permutation = list(range(4))
        rng.shuffle(permutation)
        choices = [original_choices[index] for index in permutation]
        correct_letter = "ABCD"[permutation.index(0)]
        prompt = _simple_evals()[0].format(
            Question=str(row["Question"]),
            A=choices[0],
            B=choices[1],
            C=choices[2],
            D=choices[3],
        )
        prepared.append(
            {
                "problem_id": f"gpqa_diamond:{row_index:03d}",
                "messages": [{"role": "user", "content": prompt}],
                "correct_answer": correct_letter,
                "permutation": permutation,
            }
        )
    return prepared


def load_dataset() -> list[dict[str, Any]]:
    from datasets import load_dataset as hf_load_dataset  # noqa: PLC0415

    rows = [dict(row) for row in hf_load_dataset(DATASET, DATASET_CONFIG, split="train", revision=DATASET_REVISION)]
    check_count(rows, EXPECTED_COUNT, "GPQA Diamond")
    return rows


async def run(target, judge=None, limit: int | None = None, concurrency: int = 16) -> tuple[dict, list[dict]]:
    del judge
    selected = prepare_gpqa_rows(load_dataset(), CHOICE_SHUFFLE_SEED)[:limit]
    outcomes = await generate_batch(target, [item["messages"] for item in selected], Sampling(), concurrency)
    records = []
    for item, outcome in zip(selected, outcomes, strict=True):
        extracted = extract_gpqa_answer(outcome.response)
        failure = outcome.error
        if failure is None and not outcome.response.strip():
            failure = {"stage": "generation", "type": "empty_response", "message": "Model returned no text"}
        elif failure is None and extracted is None:
            failure = {"stage": "extraction", "type": "invalid_answer_format", "message": "No 'Answer: LETTER' found"}
        # Questions and choices are not written to the records (the dataset asks not to reveal them).
        records.append(
            {
                "problem_id": item["problem_id"],
                "response": outcome.response,
                "extracted_answer": extracted,
                "expected_answer": item["correct_answer"],
                "correct": extracted == item["correct_answer"],
                "finish_reason": outcome.finish_reason,
                "truncated": is_truncated(outcome.finish_reason),
                "failure": failure,
                "usage": outcome.usage,
            }
        )
    return accuracy_metrics("gpqa_diamond", records), records
