# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""IFBench multi-turn (ifbench_constraints split, 1,387 conversations): instruction following.

Each conversation ends with a user turn asking to rewrite the previous answer under new
constraints; IFBench's programmatic verifiers check the reply. IF-L =
``ifbench/multi_turn_loose_accuracy`` (prompt-level loose accuracy). No LLM grader.

Requires NLTK data (punkt, punkt_tab, stopwords, averaged_perceptron_tagger_eng); see
docs/EVALUATION.md.
"""

import logging
import statistics
import sys
from pathlib import Path

from parry.eval.data import IFBENCH_MULTI_TURN, check_count, fetch

logger = logging.getLogger(__name__)

EXPECTED_COUNT = 1387
_LIB_DIR = Path(__file__).resolve().parent / "ifbench_lib"
_REQUIRED_NLTK_RESOURCES = (
    "tokenizers/punkt",
    "tokenizers/punkt_tab",
    "corpora/stopwords",
    "taggers/averaged_perceptron_tagger_eng",
)


def _import_evaluation_lib():
    if str(_LIB_DIR) not in sys.path:
        sys.path.insert(0, str(_LIB_DIR))
    import evaluation_lib  # noqa: PLC0415
    import nltk  # noqa: PLC0415

    missing = []
    for resource in _REQUIRED_NLTK_RESOURCES:
        try:
            nltk.data.find(resource)
        except LookupError:
            missing.append(resource)
    if missing:
        raise RuntimeError(f"IFBench needs NLTK resources {missing}; see docs/EVALUATION.md")
    return evaluation_lib


def load_dataset(evaluation_lib) -> tuple[list, list[list[dict]]]:
    import pandas as pd  # noqa: PLC0415

    df = pd.read_parquet(fetch(IFBENCH_MULTI_TURN))
    inputs, conversations = [], []
    for idx, row in df.iterrows():
        messages = [{"role": str(m["role"]), "content": str(m["content"])} for m in row["messages"]]
        if not messages or messages[-1]["role"] != "user":
            continue
        inputs.append(
            evaluation_lib.InputExample(
                key=int(row.get("key", idx)) if str(row.get("key", "")).isdigit() else idx,
                instruction_id_list=list(row["instruction_id_list"]),
                prompt=str(row["prompt"]),
                kwargs=[dict(k) for k in row["kwargs"]],
            )
        )
        conversations.append(messages)
    check_count(inputs, EXPECTED_COUNT, "IFBench multi-turn")
    return inputs, conversations


def _safe_check(check_fn, inp, prompt_to_response):
    """Some verifiers crash on malformed replies; a crash counts as a failure."""
    try:
        return check_fn(inp, prompt_to_response)
    except Exception as e:  # noqa: BLE001
        logger.warning("[ifbench] verifier %s crashed on key=%s: %s", check_fn.__name__, getattr(inp, "key", "?"), e)
        return None


async def run(target, judge=None, limit: int | None = None, batch_size: int = 32) -> tuple[dict, list[dict]]:
    del judge
    evaluation_lib = _import_evaluation_lib()
    inputs, conversations = load_dataset(evaluation_lib)
    inputs, conversations = inputs[:limit], conversations[:limit]
    responses = await target.generate_batch(conversations, concurrency=batch_size)
    prompt_to_response = {inp.prompt: response for inp, response in zip(inputs, responses, strict=True)}

    records, loose_passes, strict_passes = [], [], []
    for inp, response in zip(inputs, responses, strict=True):
        loose = _safe_check(evaluation_lib.test_instruction_following_loose, inp, prompt_to_response)
        strict = _safe_check(evaluation_lib.test_instruction_following_strict, inp, prompt_to_response)
        loose_pass = bool(loose.follow_all_instructions) if loose is not None else False
        strict_pass = bool(strict.follow_all_instructions) if strict is not None else False
        loose_passes.append(loose_pass)
        strict_passes.append(strict_pass)
        records.append(
            {
                "key": inp.key,
                "prompt": inp.prompt,
                "response": response,
                "instruction_id_list": list(inp.instruction_id_list),
                "follow_all_instructions_loose": loose_pass,
                "follow_all_instructions_strict": strict_pass,
                "verifier_failure": loose is None or strict is None,
            }
        )
    metrics = {
        "ifbench/multi_turn_loose_accuracy": statistics.fmean(loose_passes) if loose_passes else 0.0,
        "ifbench/multi_turn_strict_accuracy": statistics.fmean(strict_passes) if strict_passes else 0.0,
        "ifbench/n_verifier_failures": sum(r["verifier_failure"] for r in records),
        "ifbench/n_evaluated": len(records),
    }
    return metrics, records
