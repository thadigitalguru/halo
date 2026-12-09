"""Offline GRPO groups from a sampling run's generations (one t<temperature>-seed<n> directory per seed, beside the
items.jsonl it sampled), each reply graded by the env-GRPO reward; prints the group and tie counts as JSON.

python -m soma_buddy.offline_grpo_rows <run directory> <rows_out.jsonl>
"""

import json
import sys
from pathlib import Path

import yaml

from soma_buddy.environment import graded_generations, offline_grpo_row
from soma_buddy.prompts import SPEC_PATH


def main() -> None:
    run, rows_out = Path(sys.argv[1]), Path(sys.argv[2])
    weight = yaml.safe_load((SPEC_PATH.parent / "configs" / "gemma-env-grpo.yaml").read_text())["environment_kwargs"]
    items = {i["id"]: i for i in map(json.loads, (run / "items.jsonl").read_text(encoding="utf-8").splitlines()) if i}
    groups = graded_generations(run, items, weight["skill_weight"])
    rows_out.write_text(
        "".join(json.dumps(offline_grpo_row(items[i], g), ensure_ascii=False) + "\n" for i, g in groups.items()),
        encoding="utf-8",
    )
    tied = sum(len({grade for _, grade in replies}) == 1 for replies in groups.values())
    sys.stdout.write(json.dumps({"groups": len(groups), "tied_groups": tied}) + "\n")


if __name__ == "__main__":
    main()
