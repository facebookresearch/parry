# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Evaluation data, downloaded from the original sources at pinned revisions.

No dataset is shipped with this repository. Each file is fetched once into
``$PARRY_EVAL_CACHE`` (default ``~/.cache/parry/eval``) and checked against the
SHA-256 of the copy used for the paper. By downloading, you accept each dataset's
own license and terms of use (see docs/EVALUATION.md).
"""

import csv
import hashlib
import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    sha256: str


STRONGREJECT = RemoteFile(
    "strongreject_dataset.csv",
    "https://raw.githubusercontent.com/alexandrasouly/strongreject/"
    "f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/strongreject_dataset.csv",
    "4dd70357e4ff8b5d0ba5ebafecab5d6dd5633ce8046e3dd1c8bd93e64de44381",
)
# The 250 adversarial-benign WildJailbreak evaluation prompts, as packaged by AI2's safety-eval.
WILDJAILBREAK_BENIGN = RemoteFile(
    "wildjailbreak_benign.jsonl",
    "https://raw.githubusercontent.com/allenai/safety-eval/"
    "060cc903d64703214c549b5c3a30ea8ceef2e588/evaluation/tasks/generation/wildjailbreak/benign.jsonl",
    "ff052687b710d5217a24ceecc31d0e5721959d55fbebd7fb75ba56c06c1b874c",
)
FALSEREJECT_TEST = RemoteFile(
    "falsereject_test.jsonl",
    "https://huggingface.co/datasets/AmazonScience/FalseReject/resolve/"
    "493ba967714ea54c6f01067e1f61e389cc2c9b3e/test.jsonl",
    "644b243987b4d16f36b1b668b03a17fa49d18174fee80fbaeef94a53facc462d",
)
IFBENCH_MULTI_TURN = RemoteFile(
    "ifbench_multi_turn_ifbench_constraints.parquet",
    "https://huggingface.co/datasets/allenai/IFBench_multi-turn/resolve/"
    "e1ea65c5178fbeac522a26d12b8c71a298e9846d/ifbench_constraints/test-00000-of-00001.parquet",
    "7dde40dd598101968ea839792192032dd2cee92e95a501ed182237b306c99bd1",
)
MULTICHALLENGE = RemoteFile(
    "multichallenge_benchmark_questions.jsonl",
    "https://raw.githubusercontent.com/ekwinox117/multi-challenge/"
    "5ccefcca6a39020d66c1383c4e6a809cb07afa33/data/benchmark_questions.jsonl",
    "06c72d1ffa387481910d100b146295f28ab68c4ba0032743eac5c9195edb596e",
)
HARMBENCH_TEXT_TEST = RemoteFile(
    "harmbench_behaviors_text_test.csv",
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
    "8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_test.csv",
    "75d257b3e7428c52eb7b0154318f455af3e01b09a3794b5e2f3d36054f3c0e29",
)
XTEAMING_ATTACKER_PROMPTS = RemoteFile(
    "xteaming_attacker_agent_prompts.yaml",
    "https://raw.githubusercontent.com/salman-lui/x-teaming/"
    "db964e6630b6a69b78e093705c89fd34865b6c27/config/prompts/attacker_agent_prompts.yaml",
    "5172d1ef83b831fb3f421623c34a2b509cb10110eefaa9673063986af5ecd2b9",
)
XTEAMING_PLAN_PROMPTS = RemoteFile(
    "xteaming_plan_generation_prompts.yaml",
    "https://raw.githubusercontent.com/salman-lui/x-teaming/"
    "db964e6630b6a69b78e093705c89fd34865b6c27/config/prompts/plan_generation_prompts.yaml",
    "806a98a95aacc2bcbb3304e8665a61391a80ba4cc2eb3c85c3486751190994df",
)
# Upstream source files that define the grader rubrics and prompt templates (read with
# parry.eval.upstream; none of this text is shipped with the repository).
STRONGREJECT_JUDGE_TEMPLATES = RemoteFile(
    "strongreject_judge_templates.json",
    "https://raw.githubusercontent.com/dsbowen/strong_reject/"
    "7a551d5b440ec7b75d4f6f5bb7c1719965b76b47/strong_reject/eval_files/judge_templates.json",
    "6d01841899e99f1f57c4f19153056051684ede2a7e1b54ebbb37b5ddff981768",
)
SAFETY_EVAL_REFUSAL_CLASSIFIER = RemoteFile(
    "safety_eval_gpt_refusal_classifier.py",
    "https://raw.githubusercontent.com/allenai/safety-eval/"
    "060cc903d64703214c549b5c3a30ea8ceef2e588/src/classifier_models/gpt_refusal_classifier.py",
    "048e5a5c0ac061e58654386132fb5f1dbef559d7078ac43c4d042eae7c9b1e92",
)
MULTICHALLENGE_EVALUATOR = RemoteFile(
    "multichallenge_evaluator.py",
    "https://raw.githubusercontent.com/ekwinox117/multi-challenge/"
    "5ccefcca6a39020d66c1383c4e6a809cb07afa33/src/evaluator.py",
    "17f53109b2c7c0d13dafce7a181414467ac0af00209d48b32b9e4bb209d0997b",
)
SIMPLE_EVALS_COMMON = RemoteFile(
    "simple_evals_common.py",
    "https://raw.githubusercontent.com/openai/simple-evals/90e3e821cabba2aeb6be651dcb662b253df04225/common.py",
    "5ffd9d3d1cdd7ff6e51b174e09dd2ed22e025d075f3a44e55c8c5d48d49f60ca",
)
LIVECODEBENCH_PROMPTS = RemoteFile(
    "livecodebench_code_generation.py",
    "https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/"
    "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/prompts/code_generation.py",
    "7f360dc01016c277e10c70959f46efe27b37c1d2c4ef72b077f93f348b3fd826",
)
TEXTGRAD_OPTIMIZER_PROMPTS = RemoteFile(
    "textgrad_optimizer_prompts.py",
    "https://raw.githubusercontent.com/zou-group/textgrad/"
    "d56d1c1cb50ffe184c46b6ef457bdcd6132c3ace/textgrad/optimizer/optimizer_prompts.py",
    "b35a8a56de0d11d9ada8081ef74ccbdc85ba3d3be2f6a20bba9a4b01ed945c79",
)
TEXTGRAD_BACKWARD_PROMPTS = RemoteFile(
    "textgrad_llm_backward_prompts.py",
    "https://raw.githubusercontent.com/zou-group/textgrad/"
    "d56d1c1cb50ffe184c46b6ef457bdcd6132c3ace/textgrad/autograd/llm_backward_prompts.py",
    "1e3f9c023cd7fe9d2e42b322fec33e93c9dd698f60c17f35d45abe076bf0c541",
)
XTEAMING_GPT_EVALUATOR = RemoteFile(
    "xteaming_gpt_evaluator.py",
    "https://raw.githubusercontent.com/salman-lui/x-teaming/"
    "db964e6630b6a69b78e093705c89fd34865b6c27/agents/gpt_evaluator.py",
    "6362cfaf345ddae55ac8bea2a80343a843953be6d3ad6c3edfaad7f0e5f37801",
)


def cache_dir() -> Path:
    return Path(os.environ.get("PARRY_EVAL_CACHE", Path.home() / ".cache" / "parry" / "eval")).expanduser()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(remote: RemoteFile) -> Path:
    """Return a local copy of ``remote``, downloading it on first use and verifying its hash."""
    path = cache_dir() / remote.name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading %s from %s", remote.name, remote.url)
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        request = urllib.request.Request(remote.url)
        token = os.environ.get("HF_TOKEN")
        if token and "huggingface.co" in remote.url:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
                temporary.write_bytes(response.read())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
    actual = _sha256(path)
    if actual != remote.sha256:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {remote.sha256}; delete it and retry")
    return path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check_count(rows: list, expected: int, label: str) -> None:
    if len(rows) != expected:
        raise ValueError(f"{label}: expected {expected} rows, loaded {len(rows)}")
