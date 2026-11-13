# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Run the vLLM CLI with a longer data-parallel coordinator startup timeout.

vLLM waits a fixed, short time for its data-parallel coordinator process to start; large models
on a shared filesystem can miss it. Set VLLM_DP_COORDINATOR_STARTUP_TIMEOUT_S (seconds) to wait
longer. Usage is the same as ``vllm``:  python scripts/vllm_serve.py serve <model> [args...]
"""

import multiprocessing.connection
import os
from typing import Any


def _patch_dp_coordinator_timeout() -> None:
    raw_timeout = os.environ.get("VLLM_DP_COORDINATOR_STARTUP_TIMEOUT_S")
    if raw_timeout is None:
        return
    timeout = float(raw_timeout)
    if timeout <= 0:
        raise RuntimeError("VLLM_DP_COORDINATOR_STARTUP_TIMEOUT_S must be a positive number")

    from vllm.v1.engine.coordinator import DPCoordinator

    def wait_for_zmq_addrs(self: Any, zmq_addr_pipe: Any) -> tuple[str, str, str]:
        try:
            ready = multiprocessing.connection.wait([zmq_addr_pipe, self.proc.sentinel], timeout=timeout)
            if not ready:
                raise RuntimeError(f"DP Coordinator process failed to report ZMQ addresses within {timeout:g}s.")
            try:
                return zmq_addr_pipe.recv()
            except EOFError:
                raise RuntimeError("DP Coordinator process failed during startup.") from None
        finally:
            zmq_addr_pipe.close()

    DPCoordinator._wait_for_zmq_addrs = wait_for_zmq_addrs


def main() -> None:
    _patch_dp_coordinator_timeout()
    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
