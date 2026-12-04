"""Parse each training config through the dataclasses its Halo script parses into, with no GPU and no model load:
unknown keys, bad types and the configs' own field checks fail here. ``use_cpu`` is forced on only so the host's
missing GPU passes TrainingArguments' bf16 check; the GPU run re-parses the file as written.

python -m soma_buddy.config_check soma_buddy/configs/*.yaml
"""

import sys
from pathlib import Path

import yaml
from trl import DPOConfig, GRPOConfig, SFTConfig

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.preference import DPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.environments.registry import build_environment
from soma_buddy.environment import ENVIRONMENT_TYPE  # importing it registers soma_buddy

DATACLASSES = {
    "sft": (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments),
    "dpo": (DPOScriptArguments, DPOConfig, ModelArguments, ParallelismArguments),
    "offline-grpo": (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments),
    "env-grpo": (EnvironmentalGRPOScriptArguments, EnvironmentConfig, AsyncRolloutConfig, GRPOConfig, ModelArguments,
                 ParallelismArguments),
}  # fmt: skip


def method_of(path: Path) -> str:
    return next(m for m in sorted(DATACLASSES, key=len, reverse=True) if path.stem.endswith(m))


def check(path: Path) -> str:
    parser = HaloArgumentParser(DATACLASSES[method_of(path)])
    values = {**yaml.safe_load(path.read_text()), "use_cpu": True}
    output = parser.parse_dict(values)
    for obj in output:
        if isinstance(obj, EnvironmentConfig) and obj.environment_type == ENVIRONMENT_TYPE:
            build_environment(obj.environment_type, obj.to_env_config())
    return f"ok {path.name}: {', '.join(type(o).__name__ for o in output)}"


def main() -> None:
    for arg in sys.argv[1:]:
        sys.stdout.write(check(Path(arg)) + "\n")


if __name__ == "__main__":
    main()
