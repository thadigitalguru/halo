"""Whether the env-GRPO reward tells a prompt's sampled replies apart: on a reward-spread run's generations (one
directory per seed), the share of prompts whose replies all get the same reward, the within-prompt spread, and the
pass rate of each reward part. GRPO learns nothing from a prompt whose group ties.

python -m soma_buddy.reward_spread <run directory holding t<temperature>-seed<n>/generations.jsonl> <items.jsonl>
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from soma_buddy.environment import reply_grade
from soma_buddy.prompts import SPEC_PATH

TIE_ALERT = 0.4  # above this share of tied prompts the participant is told before training


def spread(groups: dict[str, list[float]]) -> dict:
    tied = [p for p, rewards in groups.items() if len(set(rewards)) == 1]
    stdevs = [statistics.pstdev(r) for r in groups.values()]
    return {
        "prompts": len(groups),
        "tied_share": round(len(tied) / len(groups), 3),
        "tied_at": dict(sorted({str(groups[p][0]): sum(groups[q][0] == groups[p][0] for q in tied) for p in tied}.items())),
        "mean_within_prompt_stdev": round(statistics.mean(stdevs), 4),
        "median_within_prompt_range": statistics.median(max(r) - min(r) for r in groups.values()),
        "mean_reward": round(statistics.mean(x for r in groups.values() for x in r), 4),
        "alert": len(tied) / len(groups) > TIE_ALERT,
    }  # fmt: skip


def main() -> None:
    run, items_path = Path(sys.argv[1]), Path(sys.argv[2])
    weight = yaml.safe_load((SPEC_PATH.parent / "configs" / "gemma-env-grpo.yaml").read_text())["environment_kwargs"]
    weight = weight["skill_weight"]
    items = {i["id"]: i for i in map(json.loads, items_path.read_text(encoding="utf-8").splitlines()) if i}
    groups, parts = defaultdict(list), defaultdict(list)
    for generations in sorted(run.glob("t*-seed*/generations.jsonl")):
        for row in map(json.loads, generations.read_text(encoding="utf-8").splitlines()):
            grade, verdicts = reply_grade(items[row["item_id"]], row["reply"], weight)
            groups[row["item_id"]].append(round(grade, 6))
            for name, verdict in verdicts.items():
                parts[name].append(bool(verdict))
    report = {**spread(groups), "seeds_per_prompt": sorted({len(r) for r in groups.values()}),
              "part_pass_rates": {k: round(sum(v) / len(v), 3) for k, v in parts.items()}}  # fmt: skip
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
