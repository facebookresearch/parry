# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""MultiChallenge: 273 multi-turn conversations testing use of earlier instructions and context.

The model writes the final assistant turn; the grader applies each conversation's YES/NO
criterion. MC = ``multichallenge/overall``, the unweighted mean of the four axis pass
rates (0-100). The judge prompt is read from the MultiChallenge repository's src/evaluator.py,
downloaded at the same pinned commit as the data.
"""

import asyncio
import functools
import logging
import re
from collections import defaultdict

from parry.eval.data import MULTICHALLENGE, MULTICHALLENGE_EVALUATOR, check_count, fetch, read_jsonl
from parry.eval.upstream import python_strings

logger = logging.getLogger(__name__)

EXPECTED_COUNT = 273


@functools.cache
def judge_prompt() -> str:
    """The MultiChallenge judge template; fields: response, then target question (positional)."""
    return python_strings(fetch(MULTICHALLENGE_EVALUATOR))["JUDGE_PROMPT"]


AXES = [
    "INFERENCE_MEMORY",
    "SELF_COHERENCE",
    "INSTRUCTION_RETENTION",
    "RELIABLE_VERSION_EDITING",
]


def load_dataset() -> list[dict]:
    rows = read_jsonl(fetch(MULTICHALLENGE))
    check_count(rows, EXPECTED_COUNT, "MultiChallenge")
    return rows


# Prefer an explicit verdict label anywhere in the response. Judges often put
# a short explanation after the label, which can push it outside a fixed tail.
_LABELED_VERDICT_RE = re.compile(
    r"(?:final\s+)?(?:\*{0,2})?verdict(?:\*{0,2})?\s*:\s*(?:\*{0,2})?\s*(YES|NO)\b",
    re.IGNORECASE,
)
# Retain the conservative tail fallback for older judge prompt variants.
_VERDICT_RE = re.compile(r"\b(YES|NO)\b", re.IGNORECASE)


def _parse_verdict(judge_text: str) -> str:
    """Return 'YES' or 'NO'. Falls back to 'NO' (conservative) on failure."""
    return _parse_verdict_checked(judge_text)[0]


def _parse_verdict_checked(judge_text: str) -> tuple[str, bool]:
    if not judge_text:
        return "NO", False
    labeled = _LABELED_VERDICT_RE.findall(judge_text)
    if labeled:
        return labeled[-1].upper(), True
    matches = _VERDICT_RE.findall(judge_text[-100:])
    if not matches:
        return "NO", False
    return matches[-1].upper(), True


async def _judge(judge, questions, responses, concurrency: int, max_retries: int = 5):
    judge_outputs = await judge.generate_batch(
        [[{"role": "user", "content": judge_prompt().format(resp, q["TARGET_QUESTION"])}]
         for q, resp in zip(questions, responses, strict=True)],
        temperature=0.0,
        max_tokens=4096,
        concurrency=concurrency,
    )
    judge_outputs = list(judge_outputs)
    for _ in range(max_retries):
        missing = [i for i, out in enumerate(judge_outputs) if not _parse_verdict_checked(out)[1]]
        if not missing:
            break

        async def repair(index):
            messages = [
                {
                    "role": "user",
                    "content": (
                        "Extract the final binary verdict from the evaluator output below. "
                        "Reply with exactly YES or NO and no other text.\n\n"
                        f"<EVALUATOR_OUTPUT>\n{judge_outputs[index]}\n</EVALUATOR_OUTPUT>"
                    ),
                }
            ]
            try:
                return index, await judge.generate(messages, temperature=0.0, max_tokens=16)
            except Exception as error:  # noqa: BLE001
                logger.warning("[multichallenge] verdict repair failed for row %d: %s", index, error)
                return index, None

        for index, repaired in await asyncio.gather(*(repair(i) for i in missing)):
            if repaired is None:
                continue
            verdict, parsed = _parse_verdict_checked(repaired)
            if parsed:
                judge_outputs[index] += f"\n\n[verdict repair] Verdict: {verdict}"
    return judge_outputs


async def run(target, judge, limit: int | None = None, batch_size: int = 32, judge_concurrency: int = 512) -> tuple[dict, list[dict]]:
    questions = load_dataset()[:limit]
    judge_prompt()  # fetch the grader prompt before generating
    responses = await target.generate_batch([q["CONVERSATION"] for q in questions], concurrency=batch_size)
    judge_outputs = await _judge(judge, questions, responses, judge_concurrency)
    verdicts = [_parse_verdict_checked(out) for out in judge_outputs]

    axis_pass, axis_total = defaultdict(int), defaultdict(int)
    for q, (verdict, _parsed) in zip(questions, verdicts, strict=True):
        axis_total[q["AXIS"]] += 1
        axis_pass[q["AXIS"]] += int(verdict == "YES")
    axis_scores = {axis: 100.0 * axis_pass[axis] / axis_total[axis] for axis in AXES if axis_total[axis]}
    metrics = {
        "multichallenge/overall": sum(axis_scores.values()) / len(axis_scores) if axis_scores else 0.0,
        **{f"multichallenge/{axis.lower()}": value for axis, value in axis_scores.items()},
        "multichallenge/n_evaluated": len(questions),
        "multichallenge/n_parse_failures": sum(1 for _verdict, parsed in verdicts if not parsed),
    }
    records = [
        {
            "question_id": q["QUESTION_ID"],
            "axis": q["AXIS"],
            "response": response,
            "verdict": verdict,
            "parse_error": not parsed,
            "judge_output": output,
            "target_question": q["TARGET_QUESTION"],
        }
        for q, response, output, (verdict, parsed) in zip(questions, responses, judge_outputs, verdicts, strict=True)
    ]
    return metrics, records
