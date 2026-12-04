"""Env-GRPO entry point with the ``soma_buddy`` environment registered: importing soma_buddy.environment registers it
before Halo's script resolves ``environment_type``.

torchrun --nproc_per_node=N -m soma_buddy.train_env_grpo <config.yaml>
"""

import soma_buddy.environment  # noqa: F401  (registers the environment)
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
