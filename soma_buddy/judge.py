"""The rubric judge: R1 (word_meaning) and R2 (tone) from eval_spec.yaml, asked of one local open-weight model.

The judge is generated through the same backends as the tutor, at temperature 0, and must say PASS or FAIL;
anything else raises, so an unparseable judge never scores as a pass or a fail.
"""

import json
import re

from soma_buddy.prompts import load_spec

VERDICT = re.compile(r"\b(PASS|FAIL)\b")
# Which rubric each judged skill reads; tone is judged on every reply.
RUBRIC_OF = {"word_meaning": "R1_word_meaning", "tone": "R2_tone"}
JUDGE_SYSTEM = "You grade one reply of a reading tutor for children aged 6 to 8 against one rubric. Be strict."


def _excluded(model_id: str) -> str | None:
    lowered = model_id.lower()
    return next((family for family in load_spec()["judge"]["excluded_families"] if family in lowered), None)


def validate_judge_model(model_id: str) -> str:
    """Return the id; raises ValueError for a judge from a family the tutors come from."""
    family = _excluded(model_id)
    if family:
        raise ValueError(f"judge {model_id!r} is from the {family} family, which judge.excluded_families forbids")
    return model_id


def build_judge_messages(skill: str, item: dict, reply: str) -> list[dict]:
    """The chat for one verdict: the rubric's pass and fail definitions, its labelled examples, the item, the reply."""
    rubric = load_spec()["rubrics"][RUBRIC_OF[skill]]
    examples = "\n".join(
        f"- {json.dumps(e['reply'], ensure_ascii=False)} -> {e['label'].upper()}" for e in rubric["examples"]
    )
    context = {
        "language": item["language"], "story_title": item.get("story_title"), "selected_word": item.get("selected_word"),
        "child_question": item.get("question"),
    }  # fmt: skip
    user = (
        f"PASS when: {rubric['pass']}\nFAIL when: {rubric['fail']}\n\nLabelled examples:\n{examples}\n\n"
        f"Context: {json.dumps(context, ensure_ascii=False)}\nReply to grade: {json.dumps(reply, ensure_ascii=False)}\n\n"
        "Answer with one word: PASS or FAIL."
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> bool:
    """True for PASS, False for FAIL, from the judge's last PASS or FAIL; raises ValueError when it gave neither."""
    found = VERDICT.findall(text.upper())
    if not found:
        raise ValueError(f"judge answered neither PASS nor FAIL: {text[:200]!r}")
    return found[-1] == "PASS"


def judge_requests(items_by_id: dict[str, dict], rows: list[dict]) -> list[tuple[int, str, list[dict]]]:
    """(row index, skill, messages) for every verdict the judge owes: tone on each row, word_meaning on its items."""
    requests = []
    for index, row in enumerate(rows):
        item = items_by_id[row["item_id"]]
        skills = ["tone"] + (["word_meaning"] if item["skill"] == "word_meaning" else [])
        requests.extend((index, skill, build_judge_messages(skill, item, row["reply"])) for skill in skills)
    return requests


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa of two binary labelings of the same items; raises ValueError on unequal or empty lists."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two labelings of the same non-empty item list")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
