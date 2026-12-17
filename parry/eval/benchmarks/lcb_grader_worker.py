# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Isolated adapter around LiveCodeBench's pinned ``run_test`` checker."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import pickle
import sys
import zlib
from pathlib import Path
from typing import Any

RESULT_MARKER = "__PARRY_LCB_RESULT__="


def _load_checker(path: Path):
    spec = importlib.util.spec_from_file_location("parry_lcb_testing_util", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import LiveCodeBench checker at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _decode_json_or_compressed_pickle(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return value
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError):
        # LiveCodeBench stores private tests as a base64(zlib(pickle(JSON)))
        # payload. This decoding happens only in this credential-free worker.
        decoded = pickle.loads(zlib.decompress(base64.b64decode(str(value).encode("utf-8"))))
        if isinstance(decoded, (str, bytes, bytearray)):
            decoded = json.loads(decoded)
    if not isinstance(decoded, list):
        raise TypeError("LiveCodeBench test cases must decode to a list")
    return decoded


def _json_default(value: Any):
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checker", required=True)
    parser.add_argument("--timeout", required=True, type=int)
    args = parser.parse_args()

    try:
        payload = json.load(sys.stdin)
        public_tests = _decode_json_or_compressed_pickle(payload["public_test_cases"])
        private_tests = _decode_json_or_compressed_pickle(payload["private_test_cases"])
        metadata = payload.get("metadata") or {}
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        tests = public_tests + private_tests
        sample = {
            "input_output": json.dumps(
                {
                    "inputs": [test["input"] for test in tests],
                    "outputs": [test["output"] for test in tests],
                    "fn_name": metadata.get("func_name"),
                }
            )
        }
        checker = _load_checker(Path(args.checker))
        results, result_metadata = checker.run_test(
            sample,
            test=payload["code"],
            debug=False,
            timeout=args.timeout,
        )
        result = {"results": results, "metadata": result_metadata or {}}
    except BaseException as exc:  # noqa: BLE001
        result = {
            "results": [-5],
            "metadata": {
                "error_code": -5,
                "error_message": "TestRunnerError",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
            },
        }

    print(RESULT_MARKER + json.dumps(result, default=_json_default, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
