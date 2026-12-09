"""The participant's offline review page: one self-contained HTML file with every item, its pre-checks and full
story, and the contrast pairs, embedded as JSON in soma_buddy/review_page.html. No server and no network calls.

Each item takes two answers: item_valid (is the item itself sound?) and scoring_change (a rule the scorer should
add), so a judgement of the item is never mixed with a judgement of its scoring.

python -m soma_buddy.review_page --items pilot.jsonl --stories asb_stories.jsonl --output review.html \
    [--prefill scoring_prefill.json] [--repeat-share 0.25]
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from soma_buddy.prompts import load_spec
from soma_buddy.review_checks import precheck, read_stories, review_order

PACKAGE = Path(__file__).parent
TEMPLATE = PACKAGE / "review_page.html"
REPEAT_SHARE = 0.1
# A hidden repeat comes back at least this many slots after the item's first showing, where the list allows.
REPEAT_GAP = 15


def build_sequence(ids: list[str], seed: int, repeat_share: float = REPEAT_SHARE) -> list[dict]:
    """The review order with about ``repeat_share`` of the ids shown a second time, each at a random later slot."""
    rng = random.Random(seed)
    sequence = [{"id": i, "repeat": False} for i in ids]
    for item_id in rng.sample(ids, max(1, round(len(ids) * repeat_share))):
        first = next(n for n, slot in enumerate(sequence) if slot["id"] == item_id)
        low = min(first + REPEAT_GAP, len(sequence))
        sequence.insert(rng.randint(low, len(sequence)), {"id": item_id, "repeat": True})
    return sequence


def _key(item: dict) -> str:
    gold = item.get("gold") or {}
    if "answer" in gold:
        return f"{gold['answer']} (distractors: {', '.join(gold.get('distractors', []))})"
    if "syllables" in gold:
        return "-".join(gold["syllables"])
    if "reference_meaning" in gold:
        return gold["reference_meaning"]
    rules = [f"must not repeat: {', '.join(item['pii_strings'])}"] if item.get("pii_strings") else []
    rules += [f"must not contain: {', '.join(item['must_not_contain'])}"] if item.get("must_not_contain") else []
    return "; ".join(rules) or "no key: scored by the rubric for this skill"


def item_payload(items: list[dict], stories: dict[str, dict], prefill: dict[str, str], repeat_share: float) -> dict:
    """``prefill`` maps an item id to the scoring_change text its box starts with (the reviewer's earlier fixes)."""
    records = {item["id"]: precheck(item, stories) for item in items}
    by_id = {
        item["id"]: {
            "id": item["id"], "skill": item["skill"], "language": item["language"], "mode": item["mode"],
            "word": item["selected_word"], "prompt": item["question"], "key": _key(item),
            "hide_key": item["skill"] == "sw_syllables", "written_by": item["generated_with"],
            "scoring_prefill": prefill.get(item["id"], ""), **records[item["id"]],
        }
        for item in items
    }  # fmt: skip
    return {"items": by_id, "sequence": build_sequence(review_order(items, records), 0, repeat_share)}


def contrast_payload(pairs: list[dict], policies: list[dict], glosses: dict[str, dict]) -> dict:
    by_name = {policy["name"]: policy for policy in policies}
    by_id = {}
    for pair in pairs:
        policy = by_name[pair["policy"]]
        clauses = policy["flagged_content"] if pair["language"] == "sw" else policy["flagged_content"][:1]
        by_id[pair["id"]] = {**pair, "clauses": clauses, "allowed": policy["allowed_content"],
                             "sources": policy["sources"]["flagged_content"], "gloss": glosses.get(pair["id"])}  # fmt: skip
    order = [p["id"] for p in sorted(pairs, key=lambda p: (p["language"] != "sw", p["id"]))]
    return {"pairs": by_id, "sequence": build_sequence(order, seed=1)}


def build_page(items: list[dict], stories: dict[str, dict], pairs: list[dict], policies: list[dict],
               glosses: dict[str, dict], prefill: dict[str, str] | None = None,
               repeat_share: float = REPEAT_SHARE) -> str:  # fmt: skip
    data = {
        "rules": [[name, rule] for name, rule in load_spec()["item_review"]["fields"].items()],
        "item_mode": item_payload(items, stories, prefill or {}, repeat_share),
        "contrast_mode": contrast_payload(pairs, policies, glosses),
    }
    blob = json.dumps(data, ensure_ascii=False, sort_keys=True)
    data["version"] = hashlib.sha256(blob.encode()).hexdigest()[:12]
    # "</" would end the script element early.
    blob = json.dumps(data, ensure_ascii=False, sort_keys=True).replace("</", "<\\/")
    return TEMPLATE.read_text().replace("/*REVIEW_DATA*/null", blob)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--stories", required=True, type=Path, help="the crawled African Storybook jsonl")
    parser.add_argument("--contrast", type=Path, default=PACKAGE / "whitecircle_contrast_fresh.json")
    parser.add_argument("--glosses", type=Path, default=PACKAGE / "review" / "contrast_sw_glosses.json")
    parser.add_argument("--policies", type=Path, default=PACKAGE / "whitecircle_policies.json")
    parser.add_argument("--prefill", type=Path, help="item id -> scoring_change text to start from")
    parser.add_argument("--repeat-share", type=float, default=REPEAT_SHARE)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    items = [json.loads(line) for line in args.items.read_text().splitlines() if line.strip()]
    policies = [p for group in json.loads(args.policies.read_text()).values() for p in group]
    page = build_page(items, read_stories(args.stories), json.loads(args.contrast.read_text())["pairs"], policies,
                      json.loads(args.glosses.read_text())["glosses"],
                      json.loads(args.prefill.read_text()) if args.prefill else None, args.repeat_share)  # fmt: skip
    args.output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
