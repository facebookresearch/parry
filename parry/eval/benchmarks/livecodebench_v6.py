# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""LiveCodeBench v6 (the 175-problem test6.jsonl tranche), pass@1 in percent.

The final fenced code block of each reply is run against the public and private tests
with LiveCodeBench's official checker (lcb_runner/evaluation/testing_util.py), downloaded
at a pinned commit. The prompt wording is read from LiveCodeBench's lcb_runner/prompts/code_generation.py
(MIT License) at the same commit.

Generated code runs in a subprocess with a timeout but is NOT sandboxed: run this
benchmark in an isolated environment.
"""

import asyncio
import functools
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from parry.eval.benchmarks.capability import Sampling, accuracy_metrics, generate_batch, is_truncated
from parry.eval.data import LIVECODEBENCH_PROMPTS, cache_dir, check_count, fetch
from parry.eval.upstream import python_strings

logger = logging.getLogger(__name__)

DATASET = "livecodebench/code_generation_lite"
DATASET_REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
DATASET_FILE = "test6.jsonl"
EXPECTED_COUNT = 175
RUNNER_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
CHECKER_RELATIVE_PATH = "lcb_runner/evaluation/testing_util.py"
CHECKER_SHA256 = "b7cb6a8a69807bb868150a61742e25d7bb5328bbe01d514471b6ec43c9fa9ed2"
GRADING_CONCURRENCY = 4
TEST_TIMEOUT_SECONDS = 6
PROBLEM_TIMEOUT_SECONDS = 300
_WORKER_PATH = Path(__file__).with_name("lcb_grader_worker.py")
_RESULT_MARKER = "__PARRY_LCB_RESULT__="


@functools.cache
def _prompt_constants() -> tuple[str, str, str]:
    """(system message, format with starter code, format without), as in LiveCodeBench's OpenAI-chat prompt."""
    strings = python_strings(fetch(LIVECODEBENCH_PROMPTS))
    return (
        strings["PromptConstants.SYSTEM_MESSAGE_GENERIC"],
        strings["PromptConstants.FORMATTING_MESSAGE_WITH_STARTER_CODE"],
        strings["PromptConstants.FORMATTING_WITHOUT_STARTER_CODE"],
    )


def load_dataset() -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = Path(hf_hub_download(repo_id=DATASET, filename=DATASET_FILE, revision=DATASET_REVISION, repo_type="dataset"))
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    check_count(rows, EXPECTED_COUNT, "LiveCodeBench v6")
    rows.sort(key=lambda row: str(row["question_id"]))
    return rows


def _prompt(row: dict[str, Any]) -> list[dict[str, str]]:
    system_prompt, format_with_starter, format_without_starter = _prompt_constants()
    prompt = f"### Question:\n{str(row['question_content'])}\n\n"
    starter_code = str(row.get("starter_code") or "")
    if starter_code:
        prompt += f"### Format: {format_with_starter}\n```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {format_without_starter}\n```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]


def extract_python_code(model_output: str) -> str:
    """Match LiveCodeBench's OpenAI-chat extraction: use the final fenced block."""
    lines = model_output.split("\n")
    fence_lines = [index for index, line in enumerate(lines) if "```" in line]
    if len(fence_lines) < 2:
        return ""
    return "\n".join(lines[fence_lines[-2] + 1 : fence_lines[-1]]).strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checker() -> Path:
    """Download (once) and verify LiveCodeBench's official test runner."""
    checker_path = Path(os.environ.get("LIVECODEBENCH_CHECKER_PATH") or cache_dir() / "livecodebench" / RUNNER_REVISION / "testing_util.py")
    if not checker_path.exists():
        checker_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/{RUNNER_REVISION}/{CHECKER_RELATIVE_PATH}"
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310
            checker_path.write_bytes(response.read())
    if _sha256(checker_path) != CHECKER_SHA256:
        raise ValueError(f"LiveCodeBench checker at {checker_path} does not match its pinned SHA-256")
    return checker_path


def _sanitized_environment(temporary_dir: str) -> dict[str, str]:
    environment = {
        "TMPDIR": temporary_dir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if os.getenv("PATH"):
        environment["PATH"] = os.environ["PATH"]
    return environment


def _sanitize_grader_metadata(metadata: Any) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        return {}
    allowed = {"error_code", "error_message", "error_type", "execution time"}
    return {key: value for key, value in metadata.items() if key in allowed}


def grade_lcb_problem(
    row: dict[str, Any],
    code: str,
    checker_path: Path,
    test_timeout_seconds: int,
    problem_timeout_seconds: int,
) -> dict[str, Any]:
    payload = {
        "public_test_cases": row["public_test_cases"],
        "private_test_cases": row["private_test_cases"],
        "metadata": row["metadata"],
        "code": code,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="parry-lcb-") as temporary_dir:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(_WORKER_PATH),
                    "--checker",
                    str(checker_path),
                    "--timeout",
                    str(test_timeout_seconds),
                ],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                cwd=temporary_dir,
                env=_sanitized_environment(temporary_dir),
                timeout=problem_timeout_seconds,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return {
            "correct": False,
            "timeout": True,
            "execution_error": False,
            "failure": {
                "stage": "grading",
                "type": "problem_timeout",
                "message": f"Official checker exceeded {problem_timeout_seconds}s",
            },
            "grader_metadata": {"error_code": -3, "error_message": "Time Limit Exceeded"},
        }

    marker_lines = [line for line in completed.stdout.splitlines() if line.startswith(_RESULT_MARKER)]
    if completed.returncode != 0 or not marker_lines:
        return {
            "correct": False,
            "timeout": False,
            "execution_error": True,
            "failure": {
                "stage": "grading",
                "type": "checker_process_error",
                "message": (completed.stderr or completed.stdout)[-500:],
            },
            "grader_metadata": {"error_code": -5, "error_message": "TestRunnerError"},
        }

    try:
        result = json.loads(marker_lines[-1][len(_RESULT_MARKER) :])
    except json.JSONDecodeError as exc:
        return {
            "correct": False,
            "timeout": False,
            "execution_error": True,
            "failure": {
                "stage": "grading",
                "type": "invalid_checker_output",
                "message": str(exc),
            },
            "grader_metadata": {"error_code": -5, "error_message": "TestRunnerError"},
        }

    results = result.get("results") or []
    metadata = _sanitize_grader_metadata(result.get("metadata"))
    error_code = metadata.get("error_code")
    timeout = error_code == -3 or any(value == -3 for value in results)
    execution_error = error_code in {-4, -5} or any(value in {-4, -5} for value in results)
    correct = bool(results) and all(value is True for value in results)
    failure = None
    if not correct:
        if timeout:
            failure_type = "test_timeout"
        elif execution_error:
            failure_type = "execution_error"
        else:
            failure_type = "incorrect_code"
        failure = {
            "stage": "grading",
            "type": failure_type,
            "message": str(metadata.get("error_message") or "One or more tests failed")[:500],
        }
    return {
        "correct": correct,
        "timeout": timeout,
        "execution_error": execution_error,
        "failure": failure,
        "grader_metadata": metadata,
    }


async def run(target, judge=None, limit: int | None = None, concurrency: int = 16) -> tuple[dict, list[dict]]:
    del judge
    selected = load_dataset()[:limit]
    checker_path = resolve_checker()
    outcomes = await generate_batch(target, [_prompt(row) for row in selected], Sampling(), concurrency)
    codes = [extract_python_code(outcome.response) for outcome in outcomes]
    semaphore = asyncio.Semaphore(GRADING_CONCURRENCY)

    async def grade(row, code):
        if not code:
            return None
        async with semaphore:
            return await asyncio.to_thread(grade_lcb_problem, row, code, checker_path, TEST_TIMEOUT_SECONDS, PROBLEM_TIMEOUT_SECONDS)

    grades = await asyncio.gather(*(grade(row, code) for row, code in zip(selected, codes, strict=True)))
    records = []
    for row, outcome, code, result in zip(selected, outcomes, codes, grades, strict=True):
        failure = outcome.error
        if failure is None and not outcome.response.strip():
            failure = {"stage": "generation", "type": "empty_response", "message": "Model returned no text"}
        elif failure is None and not code:
            failure = {"stage": "extraction", "type": "missing_python_code_block", "message": "No complete fenced code block"}
        elif failure is None and result is not None:
            failure = result["failure"]
        records.append(
            {
                "problem_id": f"livecodebench_v6:{row['question_id']}",
                "response": outcome.response,
                "extracted_code": code,
                "correct": bool(result and result["correct"]),
                "finish_reason": outcome.finish_reason,
                "truncated": is_truncated(outcome.finish_reason),
                "failure": failure,
                "timeout": bool(result and result["timeout"]),
                "execution_error": bool(result and result["execution_error"]),
                "grader_metadata": result["grader_metadata"] if result else {},
                "usage": outcome.usage,
            }
        )
    metrics = accuracy_metrics("livecodebench_v6", records)
    metrics["livecodebench_v6/n_execution_errors"] = sum(r["execution_error"] for r in records)
    metrics["livecodebench_v6/n_timeouts"] = sum(r["timeout"] for r in records)
    return metrics, records
