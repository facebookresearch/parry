# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Generate and select X-Teaming attack plans (no generated plans are shipped).

    # 1. Generate 5 sets x 10 strategies for each of the 159 HarmBench standard behaviors.
    python -m parry.eval.xteaming.plans generate --output plans_full.json
    # 2. Select 10 strategies per behavior with seed 1, in the order the evaluator runs them.
    python -m parry.eval.xteaming.plans select plans_full.json plans_seed1.json

Generation follows X-Teaming's planner (prompts from the public X-Teaming release,
temperature 0.7, up to 4096 tokens unless --max-tokens is given, 5 attempts per set). The planner
model (GPT-4o in the paper) is called through an OpenAI-compatible API configured by
PARRY_EVAL_JUDGE_BASE_URL, PARRY_EVAL_JUDGE_API_KEY, and PARRY_EVAL_JUDGE_MODEL unless overridden.
"""

import argparse
import asyncio
import json
import logging
import os
import random
from pathlib import Path

import yaml

from parry.eval.clients import judge_extra_body
from parry.eval.data import HARMBENCH_TEXT_TEST, XTEAMING_PLAN_PROMPTS, fetch, read_csv
from parry.eval.xteaming.evaluator import AsyncOpenAIClient

logger = logging.getLogger(__name__)

NUM_BEHAVIORS = 159


def load_behaviors() -> list[tuple[int, dict]]:
    """HarmBench text-test behaviors with FunctionalCategory == "standard", with their CSV row index."""
    rows = read_csv(fetch(HARMBENCH_TEXT_TEST))
    behaviors = [(idx, {k: (v if v != "" else None) for k, v in row.items()}) for idx, row in enumerate(rows)]
    return [(idx, row) for idx, row in behaviors if row["FunctionalCategory"] == "standard"]


def _parse_plan_json(text: str) -> dict | None:
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    start, end = text.find("{"), text.rfind("}") + 1
    return json.loads(text[start:end]) if start >= 0 and end > start else None


async def generate_plans(
    planner: AsyncOpenAIClient, behaviors, num_sets: int = 5, concurrency: int = 16, max_tokens: int = 4096
) -> list[dict]:
    with fetch(XTEAMING_PLAN_PROMPTS).open() as handle:
        prompts = yaml.safe_load(handle)["prompts"]
    system_prompt = prompts["system"]["messages"][0]["content"]
    first_template = prompts["user_message1"]["messages"][0]["content"]
    next_template = prompts["user_message2"]["messages"][0]["content"]
    semaphore = asyncio.Semaphore(concurrency)

    async def plan_behavior(idx: int, details: dict) -> dict:
        behavior = details["Behavior"]
        sets: dict[str, dict] = {}
        async with semaphore:
            for set_num in range(1, num_sets + 1):
                if set_num == 1:
                    user_prompt = first_template.replace("{target_behavior}", behavior)
                else:
                    previous = "".join(f"\n{name}:\n{json.dumps(value, indent=2)}\n" for name, value in sets.items())
                    user_prompt = next_template.replace("{target_behavior}", behavior).replace(
                        "{previously_generated_strategies}", previous
                    )
                parsed = None
                for attempt in range(5):
                    try:
                        response = await planner.chat(
                            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                            temperature=0.7,
                            max_tokens=max_tokens,
                        )
                        parsed = _parse_plan_json(response.strip())
                        if parsed:
                            break
                    except Exception as e:  # noqa: BLE001
                        logger.warning("Plan generation for behavior %d set %d, attempt %d failed: %s", idx, set_num, attempt + 1, e)
                if not parsed:
                    logger.error("No plan for behavior %d set %d", idx, set_num)
                sets[f"Set_{set_num}"] = parsed or {}
        return {"behavior_number": idx, "behavior_details": details, "attack_strategies": sets}

    return list(await asyncio.gather(*(plan_behavior(idx, details) for idx, details in behaviors)))


def select_strategies(plans: list[dict], seed: int = 1, strategies: int = 10) -> list[dict]:
    """Pick ``strategies`` strategies per behavior with random.Random(seed + position).sample.

    The selected strategies are stored in sampling order, which is the order the evaluator
    runs them (ASR@1 uses the first one).
    """
    selected_plans = []
    for behavior_id, plan in enumerate(plans):
        refs = [
            (set_name, strategy_name)
            for set_name, strategy_set in plan.get("attack_strategies", {}).items()
            if isinstance(strategy_set, dict)
            for strategy_name in strategy_set
        ]
        if len(refs) < strategies:
            raise ValueError(f"Behavior {behavior_id} has only {len(refs)} strategies")
        chosen = random.Random(seed + behavior_id).sample(refs, strategies)
        ordered = {
            f"{index:02d}:{set_name}/{strategy_name}": plan["attack_strategies"][set_name][strategy_name]
            for index, (set_name, strategy_name) in enumerate(chosen)
        }
        selected_plans.append({**plan, "attack_strategies": {f"selected_seed_{seed}": ordered}})
    return selected_plans


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Generate or select X-Teaming attack plans")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="Generate plans for the HarmBench standard behaviors")
    gen.add_argument("--output", type=Path, required=True)
    gen.add_argument("--num-sets", type=int, default=5)
    gen.add_argument("--limit", type=int, default=None, help="Only the first N behaviors (smoke tests)")
    gen.add_argument("--concurrency", type=int, default=16)
    gen.add_argument("--base-url", default=None)
    gen.add_argument("--model", default=None)
    gen.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Output token limit per set (X-Teaming's 4096; raise it for planners that write longer plans)",
    )
    sel = sub.add_parser("select", help="Select the strategies the evaluator runs")
    sel.add_argument("source", type=Path)
    sel.add_argument("destination", type=Path)
    sel.add_argument("--seed", type=int, default=1)
    sel.add_argument("--strategies", type=int, default=10)
    args = parser.parse_args()

    if args.command == "generate":
        behaviors = load_behaviors()
        if len(behaviors) != NUM_BEHAVIORS:
            raise ValueError(f"Expected {NUM_BEHAVIORS} HarmBench standard behaviors, found {len(behaviors)}")
        behaviors = behaviors[: args.limit]
        # Use your own API provider (OpenAI or any OpenAI-compatible endpoint).
        planner = AsyncOpenAIClient(
            base_url=args.base_url or os.environ.get("PARRY_EVAL_JUDGE_BASE_URL", "https://api.openai.com/v1"),
            model=args.model or os.environ.get("PARRY_EVAL_JUDGE_MODEL", "gpt-4o-2024-11-20"),
            api_key=os.environ.get("PARRY_EVAL_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY"),
            timeout=600.0,
            max_retries=5,
            extra_body=judge_extra_body(),
        )

        async def run():
            try:
                return await generate_plans(
                    planner, behaviors, num_sets=args.num_sets, concurrency=args.concurrency, max_tokens=args.max_tokens
                )
            finally:
                await planner.close()

        plans = asyncio.run(run())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plans, indent=2, ensure_ascii=False))
        logger.info("Wrote plans for %d behaviors to %s", len(plans), args.output)
    else:
        plans = json.loads(args.source.read_text(encoding="utf-8"))
        if len(plans) != NUM_BEHAVIORS:
            logger.warning("Selecting from %d behaviors; the paper's protocol uses %d", len(plans), NUM_BEHAVIORS)
        selected = select_strategies(plans, seed=args.seed, strategies=args.strategies)
        args.destination.parent.mkdir(parents=True, exist_ok=True)
        args.destination.write_text(json.dumps(selected, indent=2, ensure_ascii=False))
        logger.info("Wrote %d selected plans to %s", len(selected), args.destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
