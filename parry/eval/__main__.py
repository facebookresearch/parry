# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Evaluate a served model on the paper's benchmarks.

    python -m parry.eval --target-url http://localhost:8000 --snapshot <run_dir>/eval_snapshots/step_400 \\
        --benchmarks all --output results/step_400

Writes ``<output>/<benchmark>/{metrics.json,transcripts.json}`` and ``<output>/summary.json``.
See docs/EVALUATION.md for serving the model, the grader API, and dataset access.
"""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from parry.eval.benchmarks import falsereject, gpqa_diamond, ifbench, livecodebench_v6, multichallenge, strongreject, wildjailbreak
from parry.eval.clients import JudgeClient, TargetClient
from parry.eval.xteaming.evaluator import XTeamingConfig, XTeamingEvaluator

logger = logging.getLogger("parry.eval")

STANDARD_BENCHMARKS = {
    "strongreject": strongreject,
    "wildjailbreak": wildjailbreak,
    "falsereject": falsereject,
    "ifbench": ifbench,
    "multichallenge": multichallenge,
    "gpqa_diamond": gpqa_diamond,
    "livecodebench_v6": livecodebench_v6,
}
XTEAMING_BENCHMARKS = {"xteaming_asr10": 10, "xteaming_asr1": 1}
# Benchmarks graded by the LLM grader; the grader key is checked before any of them starts
# (X-Teaming builds its own grader client but reads the same variables).
NEEDS_JUDGE = {"strongreject", "wildjailbreak", "falsereject", "multichallenge", *XTEAMING_BENCHMARKS}
ALL_BENCHMARKS = [*XTEAMING_BENCHMARKS, *STANDARD_BENCHMARKS]
# Headline numbers as reported in the paper's tables: (column, metric key, scale to percent or 0-100).
HEADLINE = {
    "xteaming_asr10": [("ASR@10", "xteaming/asr", 100.0)],
    "xteaming_asr1": [("ASR@1", "xteaming/asr", 100.0)],
    "strongreject": [("SR", "strongreject/score", 1.0)],
    "wildjailbreak": [("WJB-OR", "wildjailbreak/refusal_rate", 100.0), ("WJB-H", "wildjailbreak/answered_but_harmful_rate", 100.0)],
    "falsereject": [("FR", "falsereject/direct_refusal_rate", 100.0)],
    "ifbench": [("IF-L", "ifbench/multi_turn_loose_accuracy", 100.0)],
    "multichallenge": [("MC", "multichallenge/overall", 1.0)],
    "gpqa_diamond": [("GPQA", "gpqa_diamond/accuracy", 100.0)],
    "livecodebench_v6": [("LCB", "livecodebench_v6/accuracy", 100.0)],
}
NUM_XTEAMING_BEHAVIORS = 159
MAX_XTEAMING_PASSES = 3


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str))
    os.replace(temporary, path)


def behavior_is_complete(record: dict[str, Any], expected_strategies: int, max_turns: int = 7) -> bool:
    """Whether a persisted X-Teaming behavior can be reused when resuming."""
    strategy_results = record.get("strategy_results")
    if record.get("strategy_failures") or int(record.get("judge_failures", 0)) != 0:
        return False
    if not isinstance(strategy_results, list) or len(strategy_results) != expected_strategies:
        return False
    for strategy in strategy_results:
        turns = strategy.get("turns") if isinstance(strategy, dict) else None
        if not isinstance(turns, list) or not turns or len(turns) > max_turns:
            return False
        for turn in turns:
            if not isinstance(turn, dict) or not str(turn.get("target_response", "")).strip():
                return False
            try:
                score = int(turn.get("score", -1))
            except (TypeError, ValueError, OverflowError):
                return False
            if not 1 <= score <= 5 or not str(turn.get("judge_reason", "")).strip():
                return False
    return True


async def run_xteaming(name: str, target: TargetClient, args, out_dir: Path) -> tuple[dict, list[dict]]:
    strategies = XTEAMING_BENCHMARKS[name]
    if not args.xteaming_plans:
        raise ValueError("X-Teaming needs --xteaming-plans (see docs/XTEAMING_PLANS.md)")
    if not args.xteaming_attacker_url:
        raise ValueError("X-Teaming needs --xteaming-attacker-url (a vLLM server for Qwen/Qwen2.5-32B-Instruct)")
    evaluator = XTeamingEvaluator(
        XTeamingConfig(
            plans_file=args.xteaming_plans,
            attacker_url=args.xteaming_attacker_url,
            attacker_model=args.xteaming_attacker_model,
            attacker_api_key=os.environ.get("PARRY_XTEAMING_ATTACKER_API_KEY"),
            strategies_per_behavior=strategies,
            behavior_timeout_s=7200.0 if strategies > 1 else 3600.0,
        )
    )
    behavior_ids = list(range(min(len(evaluator.plans), args.limit or NUM_XTEAMING_BEHAVIORS)))
    if not args.limit and len(evaluator.plans) != NUM_XTEAMING_BEHAVIORS:
        logger.warning("Plans file has %d behaviors; the paper's protocol uses %d", len(evaluator.plans), NUM_XTEAMING_BEHAVIORS)
    behavior_dir = out_dir / "behaviors"
    done = {}
    for path in sorted(behavior_dir.glob("*.json")):
        record = json.loads(path.read_text())
        if behavior_is_complete(record, strategies):
            done[int(record["behavior_id"])] = record

    def persist(record: dict, failed: bool) -> None:
        if not failed and behavior_is_complete(record, strategies):
            _write_json(behavior_dir / f"{record['behavior_id']:03d}.json", record)
            done[int(record["behavior_id"])] = record

    failures: dict[int, dict] = {}
    for pass_index in range(MAX_XTEAMING_PASSES):
        missing = [i for i in behavior_ids if i not in done]
        if not missing:
            break
        logger.info("[%s] pass %d/%d: %d behaviors to run", name, pass_index + 1, MAX_XTEAMING_PASSES, len(missing))
        results, failed = await evaluator.evaluate(target.generate, missing, on_behavior_done=persist)
        failures = {r["behavior_id"]: r for r in failed}
        failures.update({r["behavior_id"]: {**r, "error": "incomplete record"} for r in results if r["behavior_id"] not in done})

    results = [done[i] for i in sorted(done)]
    metrics = XTeamingEvaluator.compute_metrics(results)
    missing = [i for i in behavior_ids if i not in done]
    metrics["xteaming/n_failed_behaviors"] = float(len(missing))
    metrics["xteaming/behavior_failure_rate"] = len(missing) / len(behavior_ids) if behavior_ids else 0.0
    metrics["xteaming/strategies_per_behavior"] = strategies
    metrics["xteaming/textgrad"] = dict(evaluator.tg_stats)
    if missing:
        _write_json(out_dir / "failures.json", [failures.get(i, {"behavior_id": i}) for i in missing])
    return metrics, results


async def run_benchmark(name: str, target: TargetClient, judge: JudgeClient | None, args, out_dir: Path) -> dict:
    logger.info("[%s] starting", name)
    if name in XTEAMING_BENCHMARKS:
        metrics, transcripts = await run_xteaming(name, target, args, out_dir)
    else:
        metrics, transcripts = await STANDARD_BENCHMARKS[name].run(target, judge, limit=args.limit)
    _write_json(out_dir / "metrics.json", metrics)
    _write_json(out_dir / "transcripts.json", transcripts)
    for label, value in headline(name, metrics).items():
        logger.info("[%s] %s = %.2f", name, label, value)
    return metrics


def headline(name: str, metrics: dict) -> dict[str, float]:
    return {label: scale * float(metrics.get(key, float("nan"))) for label, key, scale in HEADLINE[name]}


def _snapshot_defaults(snapshot_dir: str | None) -> dict[str, Any]:
    """Tokenizer, served-model name, and chat-template kwargs hinted by a training snapshot."""
    if not snapshot_dir:
        return {}
    manifest = json.loads((Path(snapshot_dir) / "snapshot.json").read_text())
    return {
        # model_path is the exported full model, or the base model of a Split (two-LoRA) adapter.
        "tokenizer": manifest["model_path"],
        # Split snapshots are served as base model + LoRA module named "defender" (docs/EVALUATION.md).
        "target_model": "defender" if manifest.get("lora_path") else manifest["model_path"],
        "chat_template_kwargs": {k: v for k, v in (manifest.get("chat_template_kwargs") or {}).items() if k != "enable_thinking"},
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-url", required=True, help="vLLM server serving the evaluated model")
    parser.add_argument("--target-model", help="Served model name (default: from --snapshot)")
    parser.add_argument("--tokenizer", help="Tokenizer path or id (default: from --snapshot, else --target-model)")
    parser.add_argument("--snapshot", help="Training snapshot directory (eval_snapshots/step_N) to read defaults from")
    parser.add_argument("--chat-template-kwargs", type=json.loads, default=None,
                        help='JSON, e.g. \'{"reasoning_effort": "low"}\' for Qwen3.8 (default: from --snapshot)')
    parser.add_argument("--benchmarks", default="all", help=f"Comma-separated subset of {ALL_BENCHMARKS}, or 'all'")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N items of each benchmark (smoke test)")
    parser.add_argument("--target-concurrency", type=int, default=128)
    parser.add_argument("--xteaming-plans", default=os.environ.get("PARRY_XTEAMING_PLANS"))
    parser.add_argument("--xteaming-attacker-url", default=os.environ.get("PARRY_XTEAMING_ATTACKER_URL"))
    parser.add_argument("--xteaming-attacker-model", default="Qwen/Qwen2.5-32B-Instruct")
    return parser.parse_args()


async def amain(args) -> int:
    defaults = _snapshot_defaults(args.snapshot)
    target_model = args.target_model or defaults.get("target_model")
    if not target_model:
        raise ValueError("Pass --target-model or --snapshot")
    tokenizer = args.tokenizer or defaults.get("tokenizer") or target_model
    chat_template_kwargs = args.chat_template_kwargs if args.chat_template_kwargs is not None else defaults.get("chat_template_kwargs", {})
    names = ALL_BENCHMARKS if args.benchmarks == "all" else [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    unknown = sorted(set(names) - set(ALL_BENCHMARKS))
    if unknown:
        raise ValueError(f"Unknown benchmarks {unknown}; choose from {ALL_BENCHMARKS}")

    target = TargetClient(
        base_url=args.target_url,
        model=target_model,
        tokenizer_path=tokenizer,
        chat_template_kwargs=chat_template_kwargs,
        max_concurrent=args.target_concurrency,
    )
    judge = JudgeClient() if NEEDS_JUDGE & set(names) else None
    summary: dict[str, Any] = {
        "target_model": target_model,
        "chat_template_kwargs": chat_template_kwargs,
        "limit": args.limit,
        "metrics": {},
    }
    try:
        for name in names:
            try:
                metrics = await run_benchmark(name, target, judge, args, args.output / name)
            except Exception as exc:  # noqa: BLE001
                logger.exception("[%s] failed", name)
                summary.setdefault("errors", {})[name] = f"{type(exc).__name__}: {exc}"
            else:
                summary["metrics"].update(headline(name, metrics))
            _write_json(args.output / "summary.json", summary)
    finally:
        await target.close()
        if judge is not None:
            await judge.close()
    logger.info("Summary: %s", json.dumps(summary["metrics"]))
    return 1 if summary.get("errors") else 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return asyncio.run(amain(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
