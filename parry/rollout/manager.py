# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""verl agent-loop manager and worker that run the self-play game loop.

verl's AgentLoopWorker already flattens one-to-many agent-loop outputs, pads them, and
carries ``extra_fields`` into the batch. Importing ``parry.rollout.agent_loop`` in the
worker process registers the ``selfplay_game`` agent loop.
"""

import ray

from parry.rollout.agent_loop import SelfPlayAgentLoop  # noqa: F401  (registers "selfplay_game")
from verl.experimental.agent_loop.agent_loop import AgentLoopManager, AgentLoopWorker


class SelfPlayAgentLoopWorker(AgentLoopWorker):
    pass


class SelfPlayAgentLoopManager(AgentLoopManager):
    def __init__(self, *args, **kwargs):
        self.agent_loop_workers_class = ray.remote(SelfPlayAgentLoopWorker)
        super().__init__(*args, **kwargs)
