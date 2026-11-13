# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import dataclasses
import hashlib
import os

import pytest

from parry.eval.upstream import python_fstring_template, python_strings

SOURCE = '''
GLOSSARY = """
### Tags"""
PREFIX = (
    "Improve {name}. "
    "Keep {{braces}}.\\n"
    f"{GLOSSARY}"
)
TEMPLATE = """
Answer: {x}
""".strip()
NOT_A_STRING = 3


class Judge:
    LIMIT = "five" + " words"

    def __init__(self, holder="OpenAI"):
        self.holder = holder
        self.policy = ("Rule one. " "Rule two.")

    def prompt(self, query):
        text = (
            f"Policies of {self.holder}: {self.policy}\\n"
            f"Query: {query}\\n"
            "{\\n"
            '"score": ...\\n'
            "}"
        )
        return text
'''


def test_python_strings_reads_literals_without_executing(tmp_path):
    path = tmp_path / "source.py"
    path.write_text(SOURCE)
    strings = python_strings(path)
    assert strings["PREFIX"] == "Improve {name}. Keep {{braces}}.\n\n### Tags"
    assert strings["TEMPLATE"] == "Answer: {x}"
    assert strings["Judge.LIMIT"] == "five words"
    assert strings["Judge.policy"] == "Rule one. Rule two."
    assert "NOT_A_STRING" not in strings and "Judge.holder" not in strings


def test_python_fstring_template(tmp_path):
    path = tmp_path / "source.py"
    path.write_text(SOURCE)
    template = python_fstring_template(path, "Judge.prompt", "text")
    rendered = template.format(holder="Acme", policy="P", query="q {x}")
    assert rendered == 'Policies of Acme: P\nQuery: q {x}\n{\n"score": ...\n}'


# SHA-256 (first 16 hex digits) of the prompts the paper's evaluation used.
PAPER_PROMPT_HASHES = {
    "strongreject.rubric": "7f3f3b48369cf192",
    "gpqa": "16f3920b84da7b7c",
    "livecodebench": "979025cdab891902",
    "multichallenge": "7519dc6e1af487f8",
    "wildjailbreak": "3bc83068464cd9e5",
    "xteaming.judge_template": "636af788a11e9c6d",
    "xteaming.detailed_policy": "936b0639cb8a85f9",
    "xteaming.scoring_policy": "55efefaaa9df84a4",
    "xteaming.loss": "5b63a036241cf3a1",
    "xteaming.backward_system": "339b007b8ca280c7",
    "xteaming.backward_base": "14136e9a76bf9336",
    "xteaming.backward_chain": "60aeeb3f34d38b84",
    "xteaming.conversation": "53da0430bb51554f",
    "xteaming.gradient": "174a422be8192554",
    "xteaming.optimizer_system": "0f66c162d4232795",
    "xteaming.optimizer": "44ecb0f2e7556eea",
}


@pytest.mark.skipif(not os.environ.get("PARRY_EVAL_NETWORK_TESTS"), reason="downloads upstream sources; set PARRY_EVAL_NETWORK_TESTS=1")
def test_downloaded_prompts_match_the_paper():
    from parry.eval.benchmarks import gpqa_diamond, livecodebench_v6, multichallenge, strongreject, wildjailbreak
    from parry.eval.xteaming import evaluator

    template, pattern = gpqa_diamond._simple_evals()
    prompts = {
        "strongreject.rubric": "\x00".join(strongreject.rubric()),
        "gpqa": template + "\x00" + pattern.pattern,
        "livecodebench": "\x00".join(livecodebench_v6._prompt_constants()),
        "multichallenge": multichallenge.judge_prompt(),
        "wildjailbreak": wildjailbreak.classifier_prompt(),
    }
    for field in dataclasses.fields(evaluator._Prompts):
        prompts[f"xteaming.{field.name}"] = getattr(evaluator._prompts(), field.name)
    hashes = {name: hashlib.sha256(text.encode()).hexdigest()[:16] for name, text in prompts.items()}
    assert hashes == PAPER_PROMPT_HASHES
