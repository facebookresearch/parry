# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""PARRY training entry point.

    python -m parry.main experiment=qwen3_8b/shared [hydra overrides...]

Experiments are under ``parry/config/experiment/<model>/<variant>.yaml``.
"""

import hydra
import ray
from omegaconf import DictConfig, OmegaConf

from parry.trainer import SelfPlayPPOTrainer
from verl.trainer.main_ppo import TaskRunner


class SelfPlayTaskRunner(TaskRunner):
    def create_trainer(self, **kwargs):
        return SelfPlayPPOTrainer(**kwargs)


@hydra.main(config_path="config", config_name="parry", version_base=None)
def main(config: DictConfig):
    from verl.experimental.reward_loop import migrate_legacy_reward_impl
    from verl.trainer.main_ppo import run_ppo

    # Resolve the service endpoints (${oc.env:...}) here, in the launching shell's environment.
    OmegaConf.resolve(config.selfplay)
    config = migrate_legacy_reward_impl(config)
    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(SelfPlayTaskRunner))


if __name__ == "__main__":
    main()
