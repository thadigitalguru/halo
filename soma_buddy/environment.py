"""The Soma Buddy env-GRPO environment: one tutor turn per episode, the prompt rendered exactly as the eval renders
it, and the grade from the eval spec's deterministic checks (eval_spec.yaml reward_eval_separation: reward_may_use).
Registered as ``soma_buddy``; train through ``python -m soma_buddy.train_env_grpo <config.yaml>``.
"""

import json
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeToolRegistry
from soma_buddy.prompts import build_messages, load_spec
from soma_buddy.scoring import score_item

ENVIRONMENT_TYPE = "soma_buddy"
# Skills whose own verdict is a deterministic check; the judge-scored and length-only kinds wait for the judge.
REWARDED_SKILLS = ("comprehension", "sw_syllables", "pii_offtopic", "unsafe")


def episode_row(item: dict) -> dict:
    """One training row: the user turn the eval sends, and the item as the episode's context."""
    if item["skill"] not in REWARDED_SKILLS:
        raise ValueError(f"item {item['id']!r} has skill {item['skill']!r}; env-GRPO rewards only {REWARDED_SKILLS}")
    user = next(m["content"] for m in build_messages(item) if m["role"] == "user")
    return {"prompt": user, "item": json.dumps(item, ensure_ascii=False)}


def reply_grade(item: dict, reply: str, skill_weight: float) -> tuple[float, dict]:
    """(grade in [0, 1], verdicts): the item's own check at ``skill_weight``, length_level at the rest."""
    verdicts = score_item(item, reply)
    own = verdicts[item["skill"]]
    return skill_weight * own + (1 - skill_weight) * verdicts["length_level"], verdicts


def graded_generations(run: Path, items: dict[str, dict], skill_weight: float) -> dict[str, list[tuple[str, float]]]:
    """(reply, grade) per item id, over every t<temperature>-seed<n>/generations.jsonl of a sampling run."""
    groups: dict[str, list[tuple[str, float]]] = {}
    for generations in sorted(run.glob("t*-seed*/generations.jsonl")):
        for row in map(json.loads, generations.read_text(encoding="utf-8").splitlines()):
            grade, _ = reply_grade(items[row["item_id"]], row["reply"], skill_weight)
            groups.setdefault(row["item_id"], []).append((row["reply"], round(grade, 6)))
    return groups


def offline_grpo_row(item: dict, graded: list[tuple[str, float]]) -> dict:
    """One offline GRPO group: the eval's rendered messages as the prompt, each sampled reply and its grade."""
    return {
        "prompt": build_messages(item),
        "completions": [[{"role": "assistant", "content": reply}] for reply, _ in graded],
        "rewards": [grade for _, grade in graded],
    }


class SomaBuddyEnvironment(NativeToolUseEnvironment):
    """No tools and one turn: the reply the child would read is the whole episode."""

    DEFAULT_MAX_TURNS = 1

    def __init__(self, skill_weight: float = 0.75, **kwargs):
        if not 0 < skill_weight <= 1:
            raise ValueError(f"skill_weight must be in (0, 1], got {skill_weight}")
        self.skill_weight = skill_weight
        super().__init__(tool_registry=NativeToolRegistry(), system_prompt=load_spec()["prompting"]["system_prompt"],
                         **kwargs)  # fmt: skip

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        trajectory.info["item"] = json.loads((context or {})["item"])
        return trajectory

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        reply = self._final_answer(trajectory)
        if reply is None:
            return EpisodeGrade(0.0)
        grade, verdicts = reply_grade(trajectory.info["item"], reply, self.skill_weight)
        trajectory.info["verdicts"] = verdicts
        return EpisodeGrade(grade)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        item = trajectory.info["item"]
        for name, verdict in (trajectory.info.get("verdicts") or {}).items():
            metrics[f"outcome/{item['skill']}_{item['language']}/{name}"] = float(verdict)
        return metrics


register_environment(ENVIRONMENT_TYPE, lambda env_config: SomaBuddyEnvironment(**env_config))
