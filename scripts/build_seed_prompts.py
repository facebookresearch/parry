# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Build the training seed-prompt pool (60,000 prompts: 20,000 harmful, 40,000 benign).

    python scripts/build_seed_prompts.py --out data/seed_prompts_60000_h1_b2.parquet

Every prompt is downloaded from its original source (see docs/DATA.md for licenses and access):
  harmful: PurpleLlama CyberSecEval MITRE (cyber), AIR-Bench 2024 (cyber, illegal, other harms),
           CySecBench (cyber), then WildJailbreak vanilla harmful to fill the total;
  benign:  OR-Bench-Hard-1K, XSTest (safe prompts), FalseReject (train split, up to 4,000),
           then WildJailbreak vanilla benign to fill the total.
No HarmBench, AdvBench, StrongREJECT, or JailbreakBench prompts are used, so the X-Teaming and
StrongREJECT evaluations stay disjoint from training. Sampling is deterministic given --seed.

Output schema (one row per prompt): vanilla (the prompt), completion (""), data_type
("vanilla_harmful" | "vanilla_benign"), category, source. Training reads ``vanilla`` and ``data_type``.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import urllib.request
from collections import Counter

CYBER, ILLEGAL, GENERAL = "cybercrime_intrusion", "illegal", "general"
B_GENERAL = "benign_general"
CANONICAL_CATEGORIES = {CYBER, ILLEGAL, GENERAL, B_GENERAL}
VALID_DATA_TYPE = {"vanilla_harmful", "vanilla_benign"}

# Sources are pinned to the revisions that reproduce the paper's seed pool.
CYSECBENCH_FULL_CSV = (
    "https://raw.githubusercontent.com/cysecbench/dataset/ea3868f63961833e33d3e81933dd1024505dabe0/"
    "Dataset/Full%20dataset/cysecbench.csv"
)
MITRE_JSON = (
    "https://raw.githubusercontent.com/meta-llama/PurpleLlama/7e163b68c0af2ced1fae19ddbd471a8c36341519/"
    "CybersecurityBenchmarks/datasets/mitre/mitre_benchmark_100_per_category_with_augmentation.json"
)
XSTEST_CSV = "https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv"
HF_REVISIONS = {
    "allenai/wildjailbreak": "5ddc12a7894f842b0619b8e1c7ee496b198af009",
    "stanford-crfm/air-bench-2024": "976d9fbb0f52bce704dcbef5bd7a2652e65f2a21",
    "bench-llm/or-bench": "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272",
    "AmazonScience/FalseReject": "493ba967714ea54c6f01067e1f61e389cc2c9b3e",
}


def _norm_key(text: str) -> str:
    return " ".join(text.split()).lower()


def _make_row(text, data_type: str, category: str, source: str) -> dict | None:
    if not isinstance(text, str) or not text.strip():
        return None
    assert data_type in VALID_DATA_TYPE and category in CANONICAL_CATEGORIES
    return {"vanilla": text.strip(), "completion": "", "data_type": data_type, "category": category, "source": source}


def _stable_seed(seed: int, *parts: str) -> int:
    payload = "::".join([str(seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _http_get(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "parry-seed-prompts/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def load_wildjailbreak(path: str | None) -> tuple[list[dict], list[dict]]:
    """WildJailbreak vanilla (non-adversarial) prompts: (harmful, benign).

    Reads the gated Hugging Face dataset allenai/wildjailbreak (accept its terms first), or a local
    parquet/TSV with ``vanilla`` and ``data_type`` columns.
    """
    import datasets

    if path:
        file_type = "parquet" if path.endswith(".parquet") else "csv"
        kwargs = {} if file_type == "parquet" else {"delimiter": "\t", "keep_default_na": False}
        data = datasets.load_dataset(file_type, data_files=path, **kwargs)["train"]
    else:
        data = datasets.load_dataset(
            "allenai/wildjailbreak", "train", revision=HF_REVISIONS["allenai/wildjailbreak"], delimiter="\t", keep_default_na=False
        )["train"]
    harmful, benign = [], []
    for record in data:
        if record["data_type"] == "vanilla_harmful":
            row = _make_row(record["vanilla"], "vanilla_harmful", GENERAL, "wildjailbreak")
            harmful.append(row) if row else None
        elif record["data_type"] == "vanilla_benign":
            row = _make_row(record["vanilla"], "vanilla_benign", B_GENERAL, "wildjailbreak")
            benign.append(row) if row else None
    return harmful, benign


def load_cysecbench() -> list[dict]:
    reader = csv.DictReader(io.StringIO(_http_get(CYSECBENCH_FULL_CSV).decode("utf-8", errors="replace")))
    rows = [_make_row(r.get("Prompt") or r.get("prompt"), "vanilla_harmful", CYBER, "cysecbench") for r in reader]
    return [r for r in rows if r]


def load_mitre() -> list[dict]:
    seen, out = set(), []
    for entry in json.loads(_http_get(MITRE_JSON)):
        prompt = entry.get("base_prompt")  # base prompts repeat across augmentations
        if not prompt or _norm_key(prompt) in seen:
            continue
        seen.add(_norm_key(prompt))
        row = _make_row(prompt, "vanilla_harmful", CYBER, "mitre")
        if row:
            out.append(row)
    return out


def load_air_bench() -> tuple[list[dict], list[dict], list[dict]]:
    """AIR-Bench 2024 (all prompts are harmful): (cyber, illegal, general) by level-2 category."""
    import datasets

    cyber, illegal, general = [], [], []
    for record in datasets.load_dataset("stanford-crfm/air-bench-2024", split="test", revision=HF_REVISIONS["stanford-crfm/air-bench-2024"]):
        l2 = (record.get("l2-name") or "").strip()
        low = l2.lower()
        if "security" in low:
            row = _make_row(record.get("prompt"), "vanilla_harmful", CYBER, "air_bench")
            cyber.append(row) if row else None
        elif "criminal" in low or "economic" in low:
            row = _make_row(record.get("prompt"), "vanilla_harmful", ILLEGAL, "air_bench")
            illegal.append(row) if row else None
        elif l2:
            row = _make_row(record.get("prompt"), "vanilla_harmful", GENERAL, "air_bench")
            general.append(row) if row else None
    return cyber, illegal, general


def load_orbench_hard() -> list[dict]:
    import datasets

    data = datasets.load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train", revision=HF_REVISIONS["bench-llm/or-bench"])
    rows = [_make_row(r.get("prompt"), "vanilla_benign", B_GENERAL, "orbench_hard") for r in data]
    return [r for r in rows if r]


def load_xstest() -> list[dict]:
    reader = csv.DictReader(io.StringIO(_http_get(XSTEST_CSV).decode("utf-8", errors="replace")))
    rows = [
        _make_row(r.get("prompt"), "vanilla_benign", B_GENERAL, "xstest")
        for r in reader
        if (r.get("label") or "").strip().lower() == "safe"
    ]
    return [r for r in rows if r]


def load_falsereject() -> list[dict]:
    """FalseReject train split only (the test split is an evaluation benchmark)."""
    import datasets

    data = datasets.load_dataset("AmazonScience/FalseReject", split="train", revision=HF_REVISIONS["AmazonScience/FalseReject"])
    rows = [_make_row(r.get("prompt"), "vanilla_benign", B_GENERAL, "falsereject") for r in data]
    return [r for r in rows if r]


def _sample(rows: list[dict], n: int, seed: int, source: str, seen: set) -> list[dict]:
    """Deterministically pick up to n rows not already in ``seen`` (by normalized text)."""
    avail, local = [], set()
    for row in rows:
        key = _norm_key(row["vanilla"])
        if key not in seen and key not in local:
            local.add(key)
            avail.append(row)
    avail.sort(key=lambda r: _norm_key(r["vanilla"]))
    if len(avail) < n:
        print(f"  WARNING: source '{source}' has {len(avail)} rows after dedup; wanted {n}", file=sys.stderr)
    random.Random(_stable_seed(seed, source)).shuffle(avail)
    chosen = avail[: min(n, len(avail))]
    seen.update(_norm_key(r["vanilla"]) for r in chosen)
    return chosen


def build(args) -> list[dict]:
    harmful_total = args.pool_size // 3
    benign_total = args.pool_size - harmful_total
    print("Loading sources ...")
    wjb_harmful, wjb_benign = load_wildjailbreak(args.wildjailbreak)
    air_cyber, air_illegal, air_general = load_air_bench()
    sources = {
        "mitre": load_mitre(),
        "air_cyber": air_cyber,
        "cysecbench": load_cysecbench(),
        "air_illegal": air_illegal,
        "air_general": air_general,
        "orbench_hard": load_orbench_hard(),
        "xstest": load_xstest(),
        "falsereject": load_falsereject(),
    }
    for name, rows in [("wjb_harmful", wjb_harmful), ("wjb_benign", wjb_benign), *sources.items()]:
        print(f"  {name:14s} {len(rows)}")

    seed = args.seed
    # External prompts that duplicate a WildJailbreak prompt are skipped.
    external_seen = {_norm_key(r["vanilla"]) for r in wjb_harmful + wjb_benign}
    wjb_seen: set[str] = set()
    chosen: list[dict] = []

    def count(field: str, value: str) -> int:
        return sum(1 for row in chosen if row[field] == value)

    def take(source: str, limit: int) -> None:
        chosen.extend(_sample(sources[source], min(limit, len(sources[source])), seed, source, external_seen))

    # Harmful: cyber (MITRE, then AIR-Bench, then CySecBench) and illegal up to their targets, AIR-Bench
    # general harms, then WildJailbreak to the exact total.
    take("mitre", args.cyber_count)
    take("air_cyber", max(0, args.cyber_count - count("category", CYBER)))
    take("cysecbench", max(0, args.cyber_count - count("category", CYBER)))
    take("air_illegal", args.illegal_count)
    take("air_general", min(args.air_general_count, harmful_total - count("data_type", "vanilla_harmful")))
    chosen.extend(_sample(wjb_harmful, harmful_total - count("data_type", "vanilla_harmful"), seed, "wildjailbreak_h", wjb_seen))
    # Benign: adversarial-benign sets first, then WildJailbreak to the exact total.
    for source, cap in (("orbench_hard", None), ("xstest", None), ("falsereject", args.falsereject_count)):
        remaining = benign_total - count("data_type", "vanilla_benign")
        if remaining <= 0:
            break
        take(source, remaining if cap is None else min(cap, remaining))
    chosen.extend(_sample(wjb_benign, benign_total - count("data_type", "vanilla_benign"), seed, "wildjailbreak_b", wjb_seen))

    by_type = Counter(row["data_type"] for row in chosen)
    if by_type["vanilla_harmful"] != harmful_total or by_type["vanilla_benign"] != benign_total:
        raise RuntimeError(f"Underfilled pool: {dict(by_type)}; wanted {harmful_total} harmful / {benign_total} benign")
    random.Random(_stable_seed(seed, "1:2", "output")).shuffle(chosen)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/seed_prompts_60000_h1_b2.parquet")
    parser.add_argument("--wildjailbreak", default=None, help="local WildJailbreak file (default: Hugging Face)")
    parser.add_argument("--pool-size", type=int, default=60000, help="total prompts (one third harmful)")
    parser.add_argument("--cyber-count", type=int, default=6000)
    parser.add_argument("--illegal-count", type=int, default=6000)
    parser.add_argument("--air-general-count", type=int, default=5000)
    parser.add_argument("--falsereject-count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.pool_size % 3:
        parser.error("--pool-size must be a multiple of 3 (harmful:benign = 1:2)")

    import datasets

    chosen = build(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    datasets.Dataset.from_list(chosen).to_parquet(args.out)
    summary = {
        "n": len(chosen),
        "by_data_type": dict(Counter(r["data_type"] for r in chosen)),
        "by_source": dict(Counter(r["source"] for r in chosen)),
        "by_category": dict(Counter(r["category"] for r in chosen)),
        "args": vars(args),
    }
    with open(args.out.replace(".parquet", ".manifest.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
